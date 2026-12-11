"""Nuemec Acquisition: live view, signal-quality monitor and .rhs recorder for the RHS headstage
read by a Pico 2 (intan_record firmware) over USB. 16 channels (one RHS2116) or 32 (two), as the
device reports; the sample rate is chosen by the firmware or set in the window."""
import json
import os
import sys
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import signal

from . import __version__
from .analysis import SpikeDetector, rising_edges
from .filters import FilterBox
from .panels import ISI, PSTH, NumBox, SpikeScope, Spectrum
from .proc_window import ProcessingWindow
from .quality import Quality
from .rhs import RhsWriter
from .sources import (FIFO, MULTI, SIM16, SIM32, WIFI, FifoSource, MultiSource, PicoSource, SimSource, WifiSource,
                      find_devices, upper_cutoff)

UV = 0.195
MAX_WINDOW_S = 10
STATE_COLOURS = {'OK': '#2e7d32', 'NOISY': '#ef6c00', 'MAINS': '#f9a825', 'SATURATED': '#c62828',
                 'FLAT': '#6a1b9a'}
RATES = {'20 kHz': 20000, '15 kHz': 15000, '10 kHz': 10000}


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'Nuemec Acquisition {__version__}')
        self.resize(1400, 900)
        self.source = None
        self.writer = None
        self.rec_path = None
        self.rec_t0 = 0.0
        self.settings = QtCore.QSettings('Nuemec', 'Acquisition')
        self.folder = self.settings.value('folder', os.path.join(os.path.expanduser('~'), 'Documents'))
        self.nch = self.fs = None
        self.curves = []
        self.det = None
        self.sos = self.zi = None
        self.channel = 0
        self.events = {0: [], 1: [], 'manual': []}
        self.now = 0
        self._build_ui()
        self.refresh_devices()
        self.timer = QtCore.QTimer(self, interval=33, timeout=self.tick)
        self.timer.start()
        self.qtimer = QtCore.QTimer(self, interval=1000, timeout=self.update_quality)
        self.qtimer.start()
        self.atimer = QtCore.QTimer(self, interval=250, timeout=self.update_analysis)
        self.atimer.start()

    # ---------- UI ----------
    def _build_ui(self):
        tb = self.addToolBar('main')
        tb.setMovable(False)
        tb.addWidget(QtWidgets.QLabel(' Device: '))
        self.devices = QtWidgets.QComboBox(minimumWidth=260)
        tb.addWidget(self.devices)
        tb.addAction('↻', self.refresh_devices).setToolTip('Look for devices again')
        tb.addWidget(QtWidgets.QLabel('  Rate: '))
        self.cb_rate = QtWidgets.QComboBox()
        self.cb_rate.addItems(list(RATES))
        self.cb_rate.setToolTip('32 ch x 20 kHz (1.28 MB/s) exceeds the Pico\'s full-speed USB (1.216 MB/s):\n'
                                'expect dropped packets / gaps; 15 kHz fits. Through the UM232H all rates fit.')
        tb.addWidget(self.cb_rate)
        self.btn_connect = QtWidgets.QPushButton('Connect', checkable=True)
        self.btn_connect.toggled.connect(self.toggle_connect)
        tb.addWidget(self.btn_connect)
        tb.addSeparator()
        self.btn_rec = QtWidgets.QPushButton('●  Record', checkable=True, enabled=False)
        self.btn_rec.setStyleSheet('QPushButton:checked { background: #c62828; color: white; }')
        self.btn_rec.toggled.connect(self.toggle_record)
        tb.addWidget(self.btn_rec)
        self.cb_save = QtWidgets.QComboBox()
        self.cb_save.addItems(['raw', 'filtered'])
        self.cb_save.setToolTip('raw: the amplifier signal as received (default)\n'
                                'filtered: through the display filter set on the right (causal, as on screen)')
        tb.addWidget(QtWidgets.QLabel(' Save: '))
        tb.addWidget(self.cb_save)
        tb.addSeparator()
        btn = QtWidgets.QPushButton('Data Processing…')
        btn.setToolTip('Neural GUI pipeline online: filter, referencing, spike detection, clustering,\n'
                       'ISI heat map, raster, spatial correlation and propagation index')
        btn.clicked.connect(self.open_processing)
        tb.addWidget(btn)
        self.lbl_rec = QtWidgets.QLabel()
        tb.addWidget(self.lbl_rec)
        self.proc = None

        split = QtWidgets.QSplitter()
        self.setCentralWidget(split)

        pg.setConfigOptions(antialias=False, background='k', foreground='#ccc')
        self.plot = pg.PlotWidget()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.setLabel('bottom', 'time', 's')
        split.addWidget(self.plot)

        side = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(side)
        self.lbl_cfg = QtWidgets.QLabel('not connected')
        self.lbl_cfg.setStyleSheet('font-weight: bold')
        form.addRow('Headstage', self.lbl_cfg)
        # Any value: type it, scroll or drag the box, or scroll over the traces (Shift + scroll: spacing)
        self.sb_window = NumBox(0.002, MAX_WINDOW_S, 1, 3, ' s')
        form.addRow('Time window', self.sb_window)
        self.sb_scale = NumBox(1, 50000, 2000, 0, ' µV')
        form.addRow('Channel spacing', self.sb_scale)
        self.plot.viewport().installEventFilter(self)
        self.plot.setToolTip('Scroll: time window · Shift + scroll: channel spacing')
        self.ed_show = QtWidgets.QLineEdit('all')
        self.ed_show.setToolTip('Channels to show, e.g. "24, 26" or "20-27" or "all"')
        form.addRow('Show channels', self.ed_show)
        self.filterbox = FilterBox()
        self.fspec = self.filterbox.spec()
        self.filterbox.changed.connect(self._filter_changed)
        form.addRow(self.filterbox)

        self.cb_chan = QtWidgets.QComboBox()
        self.cb_chan.currentIndexChanged.connect(self.channel_changed)
        form.addRow('Analysis channel', self.cb_chan)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['300–5k Hz\nµV rms', '50 Hz\nµV rms', 'wide\nµV rms', 'state'])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setMinimumWidth(200)
        quality = QtWidgets.QWidget()
        ql = QtWidgets.QVBoxLayout(quality)
        ql.setContentsMargins(4, 4, 4, 4)
        hint = QtWidgets.QLabel('Last 1 s; 50 Hz removed for the 300–5k column. Click a row to analyse it. '
                                      'The lab notebook\'s channel quality (MAD, RMS, P99−P1, extreme and flat fractions) '
                                      'is in Data Processing → Neural Check.')
        hint.setWordWrap(True)      # a long one-line label would set the minimum width of the whole side panel
        ql.addWidget(hint)
        ql.addWidget(self.table)
        self.table.cellClicked.connect(lambda r, _: self.cb_chan.setCurrentIndex(r))
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(quality, 'Quality')
        self.panels = [SpikeScope(self), ISI(self), PSTH(self), Spectrum(self)]
        for pnl, title in zip(self.panels, ['Spike Scope', 'ISI', 'PSTH', 'Spectrum']):
            self.tabs.addTab(pnl, title)
        self.tabs.currentChanged.connect(lambda _: self.update_analysis())
        form.addRow(self.tabs)
        for cb in side.findChildren(QtWidgets.QComboBox):      # let drop-downs shrink to the panel instead of their text
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
        side_scroll = QtWidgets.QScrollArea()       # the side panel scrolls instead of forcing a large minimum width,
        side_scroll.setWidget(side)                 # so the splitter can be dragged smoothly
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        side_scroll.setMinimumWidth(260)
        split.addWidget(side_scroll)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(8)
        split.setSizes([900, 520])

        sb = self.statusBar()
        self.lbl_link = QtWidgets.QLabel()
        self.lbl_msg = QtWidgets.QLabel()
        sb.addWidget(self.lbl_link)
        sb.addWidget(self.lbl_msg, 1)

    def refresh_devices(self):
        cur = self.devices.currentData()
        self.devices.clear()
        for name, port in find_devices():
            self.devices.addItem(name, port)
        i = self.devices.findData(cur)
        if i >= 0:
            self.devices.setCurrentIndex(i)

    def open_processing(self):
        if self.proc is None:
            self.proc = ProcessingWindow(self)
        self.proc.show()
        self.proc.raise_()
        self.proc.activateWindow()

    def ask_record_path(self):
        """Ask where to save the recording (starts in the last folder used); None if cancelled."""
        name = os.path.join(self.folder, time.strftime('rec_%y%m%d_%H%M%S.rhs'))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save recording as', name, 'Intan RHS (*.rhs)')
        if not path:
            return None
        if not path.lower().endswith('.rhs'):
            path += '.rhs'
        self.folder = os.path.dirname(path)
        self.settings.setValue('folder', self.folder)
        return path

    # ---------- channel layout (set when the device reports channels and rate) ----------
    def configure(self, nch, fs):
        if self.writer:
            self.btn_rec.setChecked(False)  # the file's layout can't change mid-recording
        self.nch, self.fs = nch, fs
        self.quality = Quality(fs)
        self.disp = np.zeros((MAX_WINDOW_S * fs, nch), np.float32)  # filtered µV, newest at the end
        self.raw1s = np.full((fs, nch), 32768, np.uint16)           # last second, for quality checks
        self.received = 0
        for cv in self.curves + getattr(self, 'din_curves', []):
            self.plot.removeItem(cv)
        self.curves = [self.plot.plot(pen=pg.mkPen(pg.intColor(c % 16, 16, maxValue=230), width=1))
                       for c in range(nch)]
        self.table.setRowCount(nch)
        self.table.setVerticalHeaderLabels([f'A-{c:03d}' for c in range(nch)])
        self.rawbuf = np.zeros((MAX_WINDOW_S * fs, nch), np.float32)  # unfiltered µV, for spectra
        self.dinbuf = np.zeros(MAX_WINDOW_S * fs, np.uint8)
        self.din_prev = [0, 0]
        self.events = {0: [], 1: [], 'manual': []}
        self.now = 0
        self.det = SpikeDetector(nch, fs)
        self.panels[0].apply()
        self.din_curves = [self.plot.plot(pen=pg.mkPen(col, width=1.5)) for col in ('#ffd54f', '#ff8a65')]
        keep = self.cb_chan.currentIndex()
        self.cb_chan.blockSignals(True)
        self.cb_chan.clear()
        self.cb_chan.addItems([f'A-{c:03d}' for c in range(nch)])
        self.cb_chan.setCurrentIndex(min(max(keep, 0), nch - 1))
        self.cb_chan.blockSignals(False)
        self.channel = self.cb_chan.currentIndex()
        self.filterbox.fs = fs  # validity checks at this sample rate
        self._rebuild_filter()
        chips = 'two RHS2116' if nch == 32 else 'one RHS2116'
        ports = getattr(self.source, 'ports', None)
        if ports:  # several boards
            chips = f'{len(ports)} boards: ' + ' + '.join(f'{p} ch' for p in ports)
        self.lbl_cfg.setText(f'{nch} ch ({chips}) @ {fs / 1000:g} kHz, upper cutoff {upper_cutoff(fs) / 1000:g} kHz')
        if self.proc is not None and self.proc.isVisible():
            self.proc.configure(nch, fs)

    # ---------- connection / recording ----------
    def toggle_connect(self, on):
        if on:
            port = self.devices.currentData()
            rate = RATES[self.cb_rate.currentText()]
            if port in (SIM16, SIM32):
                self.source = SimSource(16 if port == SIM16 else 32, rate)
            elif port == WIFI:
                self.source = WifiSource(rate)
            elif port.startswith(MULTI):
                self.source = MultiSource([FifoSource(sn, rate) for sn in port[len(MULTI):].split(',')])
            elif port.startswith(FIFO):
                self.source = FifoSource(port[len(FIFO):], rate)
            else:
                self.source = PicoSource(port, rate)
            self.source_name = self.devices.currentText()
            self.nch = self.fs = None
            self.lbl_cfg.setText('connecting…')
            self.source.start()
            self.btn_connect.setText('Disconnect')
            self.btn_rec.setEnabled(True)
            self.devices.setEnabled(False)
            self.cb_rate.setEnabled(False)
        else:
            if self.btn_rec.isChecked():
                self.btn_rec.setChecked(False)
            if self.source:
                self.source.stop()
            self.source = None
            self.btn_connect.setText('Connect')
            self.btn_rec.setEnabled(False)
            self.devices.setEnabled(True)
            self.cb_rate.setEnabled(True)

    def toggle_record(self, on):
        if on:
            if not self.nch:
                self.btn_rec.setChecked(False)
                return
            path = self.ask_record_path()
            if not path:
                self.btn_rec.setChecked(False)
                return
            self.rec_path = path
            self.rec_filtered = self.cb_save.currentText() == 'filtered'
            self.rec_filters = [self.fspec.describe()] if self.rec_filtered else []
            note = (f'Nuemec Acquisition {__version__}, source: {self.source_name}'
                    + (f', filtered: {self.rec_filters[0]}' if self.rec_filtered else ''))
            self.writer = RhsWriter(self.rec_path, self.fs, self.nch, note, upper_cutoff(self.fs),
                                    getattr(self.source, 'ndin', 2))
            self.rec_t0 = time.time()
            self.rec_gaps0 = self.source.stats['gaps']
            self.rec_err0 = self.source.stats['link_errors']
            self.rec_wifi0 = time.time()
            self.btn_rec.setText('■  Stop')
            self.cb_save.setEnabled(False)
        elif self.writer:
            n = self.writer.close()
            st = self.source.stats if self.source else {}
            meta = dict(file=os.path.basename(self.rec_path), source=self.source_name, fs=self.fs,
                        channels=self.nch, upper_cutoff_hz=upper_cutoff(self.fs), samples=n,
                        seconds=n / self.fs,
                        started=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.rec_t0)),
                        gaps_filled_64_samples=st.get('gaps', 0) - self.rec_gaps0,
                        link_errors=st.get('link_errors', 0) - self.rec_err0, app_version=__version__,
                        saved='filtered' if self.rec_filtered else 'raw')
            if getattr(self.source, 'ports', None):  # several boards: which channels and TTL inputs are whose
                a, meta['boards'] = 0, []
                for k, (sn, n_ch) in enumerate(zip(self.source.names, self.source.ports)):
                    meta['boards'].append(dict(serial=sn, channels=f'A-{a:03d} to A-{a + n_ch - 1:03d}',
                                               ttl=f'DIGITAL-IN-{2 * k + 1:02d}, DIGITAL-IN-{2 * k + 2:02d}'))
                    a += n_ch
                meta['boards_note'] = ('boards matched by sample count from a common start; not sample-synchronous '
                                       '(own crystals: start a few ms apart, drift tens of ppm); realign with a TTL '
                                       'pulse wired to every board')
            if self.rec_filtered:  # causal filter as on screen; every filter used, in order
                meta['filter'] = self.rec_filters
            if 'stall_log' in st:  # Wi-Fi: pauses of the live stream (> 0.2 s) during the recording
                log = [g for t, g in st['stall_log'] if t >= self.rec_wifi0]
                meta.update(wifi_resent=st['resent'], wifi_lost=st['lost'], wifi_pauses=len(log),
                            wifi_longest_pause_s=max(log, default=0.0), wifi_pause_s_total=round(sum(log), 2),
                            wifi_longest_radio_silence_s=round(st['longest_silence'], 3))
            with open(self.rec_path[:-4] + '.json', 'w') as f:
                json.dump(meta, f, indent=2)
            self.lbl_rec.setText(f'  saved {os.path.basename(self.rec_path)} ({n / self.fs:.1f} s)')
            self.writer = None
            self.btn_rec.setText('●  Record')
            self.cb_save.setEnabled(True)

    # ---------- data ----------
    def _filter_changed(self, spec):
        self.fspec = spec
        if self.writer and self.rec_filtered:
            self.rec_filters.append(spec.describe())
        self._rebuild_filter()

    def _rebuild_filter(self, *_):
        if not self.fs:
            return
        self.sos = self.fspec.sos(self.fs)
        self.zi = None  # initialised from the next sample (no start-up transient)
        self.disp[:] = 0
        for p in self.panels:
            if hasattr(p, 'filter_changed'):
                p.filter_changed()

    def tick(self):
        if self.source:
            if self.source.nch and (self.source.nch, self.source.fs) != (self.nch, self.fs):
                self.configure(self.source.nch, self.source.fs)
            raw, din = self.source.read()
            if self.nch and len(raw) and raw.shape[1] == self.nch:
                if self.writer and not self.rec_filtered:
                    self.writer.write(raw, din)
                start = self.now
                x = (raw.astype(np.float32) - 32768) * UV
                if self.sos is not None:
                    if self.zi is None:
                        self.zi = signal.sosfilt_zi(self.sos)[:, :, None] * x[0][None, None, :]
                    x, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
                    x = x.astype(np.float32)
                if self.writer and self.rec_filtered:  # back to ADC units for the .rhs file
                    self.writer.write(np.clip(np.rint(x / UV) + 32768, 0, 65535).astype(np.uint16), din)
                if self.panels[0].on_display_filter():
                    self.det.process_uv(x, start)  # Spike Scope / ISI / PSTH see the filtered signal
                else:
                    self.det.process(raw, start)   # detector's own 300-6000 Hz band
                for bit in (0, 1):
                    ev, self.din_prev[bit] = rising_edges(din, bit, start, self.din_prev[bit])
                    self.events[bit] += ev
                if self.proc is not None:
                    self.proc.feed(raw, start)
                self.now += len(raw)
                self.received += len(raw)
                k = min(len(raw), len(self.rawbuf))
                self.rawbuf = np.roll(self.rawbuf, -k, 0)
                self.rawbuf[-k:] = (raw[-k:].astype(np.float32) - 32768) * UV
                self.dinbuf = np.roll(self.dinbuf, -k)
                self.dinbuf[-k:] = din[-k:]
                self.disp = np.roll(self.disp, -k, 0)
                self.disp[-k:] = x[-k:]
                k = min(len(raw), self.fs)
                self.raw1s = np.roll(self.raw1s, -k, 0)
                self.raw1s[-k:] = raw[-k:]
                self.draw()
            if not self.source.alive and self.btn_connect.isChecked():
                self.lbl_msg.setText(self.source.stats['message'] or 'device disconnected')
                self.btn_connect.setChecked(False)
                return
            st = self.source.stats
            self.lbl_link.setText(f'{st["mbps"]:.2f} Mbps (lossless ×{st["ratio"]:.2f})  |  link errors {st["link_errors"]}  |  '
                                  f'dropped on device {st["dropped"]}  |  gaps {st["gaps"]}  |  CRC fails {st["crc_fail"]}'
                                  + (f'  |  Wi-Fi resent {st["resent"]}, lost {st["lost"]}, pauses {st["stalls"]} '
                                     f'(longest {st["longest_stall"]:.1f} s, radio silent {st["longest_silence"]:.1f} s)'
                                     if 'resent' in st else '') + '   ')
            self.lbl_msg.setText(st['message'])
        if self.writer:
            self.lbl_rec.setText(f'  REC {time.time() - self.rec_t0:6.1f} s  →  {os.path.basename(self.rec_path)}')

    def shown_channels(self):
        """Channels picked in 'Show channels' ("all", "24, 26", "20-27"); all if the text doesn't parse."""
        out = []
        try:
            for part in self.ed_show.text().replace(' ', '').split(','):
                if part in ('', 'all'):
                    continue
                a, _, b = part.partition('-')
                out += range(int(a), int(b or a) + 1)
        except ValueError:
            out = []
        out = sorted({c for c in out if 0 <= c < self.nch})
        return out or list(range(self.nch))

    def eventFilter(self, obj, ev):
        if obj is self.plot.viewport() and ev.type() == QtCore.QEvent.Wheel:
            d = ev.angleDelta()
            steps = (d.y() or d.x()) / 120  # Shift turns the wheel sideways on macOS
            if ev.modifiers() & QtCore.Qt.ShiftModifier:
                self.sb_scale.setValue(self.sb_scale.value() * 1.15 ** -steps)
            else:
                self.sb_window.setValue(self.sb_window.value() * 1.15 ** -steps)
            return True
        return super().eventFilter(obj, ev)

    def draw(self):
        win = self.sb_window.value()
        spacing = self.sb_scale.value()
        n = int(win * self.fs)
        y = self.disp[-n:]
        bins = 1500
        if n > 2 * bins:  # min/max decimation keeps spikes visible
            per = n // bins
            yy = y[-bins * per:].reshape(bins, per, self.nch)
            y = np.stack([yy.min(1), yy.max(1)], 1).reshape(2 * bins, self.nch)
        t = np.linspace(0, win, len(y), endpoint=False)
        show = self.shown_channels()
        row = {c: i for i, c in enumerate(show)}
        for c, cv in enumerate(self.curves):
            if c in row:
                cv.setData(t, y[:, c] - row[c] * spacing)
            else:
                cv.setData([], [])
        dg = self.dinbuf[-n:]
        if len(dg) > 2 * bins:
            per = len(dg) // bins
            dg = dg[-bins * per:].reshape(bins, per).max(1).repeat(2)
        td = np.linspace(0, win, len(dg), endpoint=False)
        rows = []
        for b, cv in enumerate(self.din_curves):
            base = -(len(show) + b) * spacing
            cv.setData(td, base + ((dg >> b) & 1) * 0.7 * spacing)
            rows.append((base, f'TTL {b + 1}'))
        self.plot.setXRange(0, win, padding=0)
        self.plot.setYRange(-(len(show) + 1.5) * spacing, 0.5 * spacing, padding=0)
        step = 1 if len(show) <= 16 else 2
        self.plot.getAxis('left').setTicks([[(-i * spacing, f'A-{c:03d}') for i, c in enumerate(show)][::step] + rows])

    # ---------- analysis ----------
    def channel_changed(self, i):
        self.channel = max(i, 0)
        self.panels[0].channel_changed()
        self.update_analysis()

    def recent_uv(self, c, seconds, filtered=True):
        """Last `seconds` of channel c in µV: through the user's filter, or raw."""
        buf = self.disp if filtered else self.rawbuf
        n = min(int(seconds * self.fs), self.now, len(buf))
        return buf[len(buf) - n:, c].astype(np.float64)

    def update_analysis(self):
        w = self.tabs.currentWidget()
        if w in self.panels and self.det is not None:
            w.refresh()

    def update_quality(self):
        if not self.source or not self.nch or self.received < self.fs:
            return
        for c, q in enumerate(self.quality.assess(self.raw1s)):
            vals = [f'{q["spike"]:.1f}', f'{q["mains"]:.0f}', f'{q["wide"]:.0f}', q['state']]
            for j, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(v)
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if j == 3:
                    item.setBackground(QtGui.QColor(STATE_COLOURS[v]))
                    item.setForeground(QtGui.QColor('white'))
                self.table.setItem(c, j, item)

    def closeEvent(self, e):
        if self.btn_connect.isChecked():
            self.btn_connect.setChecked(False)
        super().closeEvent(e)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName('Nuemec Acquisition')
    from . import workers
    app.aboutToQuit.connect(workers.shutdown_all)  # v0.9.16-17: quitting stops the detectors' worker processes
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
