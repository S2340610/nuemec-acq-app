"""Analysis tabs like Intan RHX: Spike Scope, ISI histogram, PSTH, Spectrum/Spectrogram.

Each tab reads from the main window (`ctx`): ctx.det (SpikeDetector), ctx.fs, ctx.nch, ctx.channel
(analysis channel), ctx.now (absolute sample index), ctx.events (trigger lists), ctx.recent_uv(c, s)
(the last s seconds of channel c, µV, unfiltered). refresh() is called a few times per second while the
tab is visible. Export… saves the tab's data as MATLAB (.mat) or CSV, or the tab as a PNG image.
"""
import csv
import os
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import io as sio

from . import analysis


def _spin(lo, hi, val, step, decimals=1, suffix=''):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


class NumBox(QtWidgets.QDoubleSpinBox):
    """A number to type, scroll, or drag: click and drag up/down to scale it (logarithmic unless `linear`).
    currentText() gives the bare number, so it reads like the combo boxes it replaced."""

    def __init__(self, lo, hi, val, decimals=1, suffix='', linear=False):
        super().__init__()
        self.setRange(lo, hi)
        self.setDecimals(decimals)
        self.setValue(val)
        self.setSuffix(suffix)
        self.setKeyboardTracking(False)  # apply a typed number on Enter, not at every keystroke
        self.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
        if linear:
            self.setSingleStep(1)
        self.linear = linear
        self._drag = None
        self.lineEdit().installEventFilter(self)
        self.setToolTip('Type a value, scroll, or drag up/down')

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QtCore.QEvent.MouseButtonPress and ev.button() == QtCore.Qt.LeftButton:
            self._drag = (ev.globalPosition().y(), self.value(), False)
        elif t == QtCore.QEvent.MouseMove and self._drag:
            y0, v0, moving = self._drag
            dy = y0 - ev.globalPosition().y()
            if moving or abs(dy) > 4:  # below that it is a click to type
                self._drag = (y0, v0, True)
                self.lineEdit().setCursor(QtCore.Qt.SizeVerCursor)
                v = v0 + dy / 10 if self.linear else v0 * 10 ** (dy / 150)  # 150 px = x10
                self.setValue(v)
                return True
        elif t == QtCore.QEvent.MouseButtonRelease and self._drag:
            moving = self._drag[2]
            self._drag = None
            self.lineEdit().unsetCursor()
            if moving:
                return True
        return super().eventFilter(obj, ev)

    @property
    def currentIndexChanged(self):  # code written for combo boxes connects to these
        return self.valueChanged

    currentTextChanged = currentIndexChanged

    def currentText(self):
        return f'{self.value():g}'

    def setCurrentText(self, s):
        self.setValue(float(s))


def _num(lo, hi, val, decimals=1, suffix='', linear=False):
    return NumBox(lo, hi, val, decimals, suffix, linear)


def _combo(items, current=None):
    c = QtWidgets.QComboBox()
    c.addItems([str(i) for i in items])
    if current is not None:
        c.setCurrentText(str(current))
    return c


class FlowGrid(QtWidgets.QLayout):
    """The control rows above the plots of a tab. It takes the same calls as a QGridLayout
    (addWidget(widget, row, col, rowspan, colspan)) but lays the controls out as a flow: a label and its control stay
    together and the pairs wrap onto as many lines as the width needs, so the panel can be narrow without cutting
    anything off, and the plots below it take the rest of the height."""

    def __init__(self, hspace=14, vspace=4):
        super().__init__()
        self._items = []                       # (row, col, QLayoutItem)
        self._h, self._v, self._pair = hspace, vspace, 4

    # --- QLayout interface
    def addWidget(self, w, row=0, col=0, rowspan=1, colspan=1, *_):
        self.addChildWidget(w)
        self._items.append((row, col, QtWidgets.QWidgetItem(w)))
        self.invalidate()

    def addItem(self, item):
        self._items.append((len(self._items), 0, item))
        self.invalidate()

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i][2] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        if 0 <= i < len(self._items):
            it = self._items.pop(i)[2]
            self.invalidate()
            return it
        return None

    def expandingDirections(self):
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def _units(self):
        items = [t for t in sorted(self._items, key=lambda t: (t[0], t[1])) if not t[2].isEmpty()]
        units, i = [], 0
        while i < len(items):
            a = items[i][2].widget()
            if (i + 1 < len(items) and items[i][0] == items[i + 1][0] and isinstance(a, QtWidgets.QLabel)
                    and not isinstance(items[i + 1][2].widget(), QtWidgets.QLabel)):
                units.append([items[i][2], items[i + 1][2]])
                i += 2
            else:
                units.append([items[i][2]])
                i += 1
        return units

    def _unit_w(self, u, minimum=False):
        f = (lambda it: it.minimumSize().width()) if minimum else (lambda it: it.sizeHint().width())
        return sum(f(it) for it in u) + self._pair * (len(u) - 1)

    def _flow(self, width, rect=None):
        x = y = line_h = 0
        for u in self._units():
            w = self._unit_w(u)
            h = max(it.sizeHint().height() for it in u)
            if x > 0 and x + w > width:
                x, y, line_h = 0, y + line_h + self._v, 0
            if rect is not None:
                ix = x
                room = max(width - x, 1)
                scale = min(1.0, room / w) if w else 1.0       # one unit wider than the panel: shrink it
                for it in u:
                    iw = max(int(it.sizeHint().width() * scale), 1)
                    ih = it.sizeHint().height()
                    it.setGeometry(QtCore.QRect(rect.x() + ix, rect.y() + y + (h - ih) // 2, iw, ih))
                    ix += iw + self._pair
            x += w + self._h
            line_h = max(line_h, h)
        return y + line_h

    def heightForWidth(self, width):
        m = self.contentsMargins()
        return self._flow(max(width - m.left() - m.right(), 1)) + m.top() + m.bottom()

    def setGeometry(self, rect):
        super().setGeometry(rect)
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        self._flow(max(r.width(), 1), r)

    def sizeHint(self):
        us = self._units()
        m = self.contentsMargins()
        w = sum(self._unit_w(u) + self._h for u in us)
        h = max((it.sizeHint().height() for u in us for it in u), default=0)
        return QtCore.QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):
        us = self._units()
        m = self.contentsMargins()
        w = max((self._unit_w(u, True) for u in us), default=0)
        h = max((it.minimumSize().height() for u in us for it in u), default=0)
        return QtCore.QSize(w + m.left() + m.right(), h + m.top() + m.bottom())


class Tab(QtWidgets.QWidget):
    name = 'analysis'

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(4, 4, 4, 4)
        self.form = FlowGrid()
        self.lay.addLayout(self.form)
        self.stats = QtWidgets.QLabel()
        self.stats.setWordWrap(True)

    def finish(self, *plots):
        self.auto = QtWidgets.QCheckBox('Auto-scale')
        self.auto.setChecked(True)
        self.auto.setToolTip('Zooming or panning a plot (wheel / drag) turns this off so your view stays;\n'
                             'tick it to go back to automatic scaling')
        for p in plots:
            self.lay.addWidget(p, 1)
            p.getViewBox().sigRangeChangedManually.connect(lambda *_: self.auto.setChecked(False))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.stats, 1)
        row.addWidget(self.auto)
        b = QtWidgets.QPushButton('Export…')
        b.clicked.connect(self.export)
        row.addWidget(b)
        self.lay.addLayout(row)

    def ready(self):
        return self.ctx.nch is not None and self.ctx.det is not None

    def rng(self, plot, axis, lo, hi):
        """Set an axis range only while auto-scaling, so a user's zoom is kept."""
        if self.auto.isChecked():
            (plot.setXRange if axis == 'x' else plot.setYRange)(lo, hi, padding=0)

    # ----- export -----
    def data(self):
        return {}

    def csv_rows(self):
        """(header, rows) for the CSV export."""
        return [], []

    def export(self):
        if not self.ready():
            return
        ch = f'A-{self.ctx.channel:03d}'
        base = os.path.join(self.ctx.folder, f'{self.name}_{ch}_{time.strftime("%y%m%d_%H%M%S")}')
        path, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, f'Export {self.name}', base, 'MATLAB (*.mat);;CSV spreadsheet (*.csv);;PNG image (*.png)')
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        if ext not in ('.mat', '.csv', '.png'):
            ext = '.mat' if 'MATLAB' in flt else '.csv' if 'CSV' in flt else '.png'
            path += ext
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if ext == '.png':
            self.grab().save(path)
        elif ext == '.mat':
            d = dict(channel=ch, fs=float(self.ctx.fs))
            d.update(self.data())
            sio.savemat(path, d, do_compression=True, oned_as='column')
        else:
            header, rows = self.csv_rows()
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        self.ctx.statusBar().showMessage(f'exported {path}', 5000)


class SpikeScope(Tab):
    name = 'spike_scope'

    def __init__(self, ctx):
        super().__init__(ctx)
        f = self.form
        self.mode = _combo(['Auto: −k·σ (all channels)', 'Manual µV (this channel)'])
        self.k = _spin(2, 20, 4.5, 0.5, 1, ' σ')
        self.manual = _spin(-3000, 3000, -70, 5, 0, ' µV')
        self.pol = _combo(['Negative', 'Positive', 'Both'])
        self.reject = _spin(0, 20000, 500, 50, 0, ' µV')
        self.reject.setToolTip('Artefact rejection: discard events whose waveform exceeds ±this (0 = off)')
        self.dead = _spin(0.2, 10, 1.5, 0.1, 1, ' ms')
        self.dead.setToolTip('Minimum time between two detected spikes on a channel')
        self.shown = _num(1, 2000, 50, 0, linear=True)
        self.source = _combo(['Filter above', 'Own 300–6000 Hz band'])
        self.source.setToolTip('Signal used for spike detection (and so for ISI and PSTH):\n'
                               'the filter set above, or the detector\'s fixed 300–6000 Hz band-pass')
        self.source.currentIndexChanged.connect(lambda _: self.ctx.det.reset() if self.ctx.det else None)
        clear = QtWidgets.QPushButton('Clear')
        clear.clicked.connect(lambda: self.ctx.det.reset() if self.ctx.det else None)
        for i, (lab, w) in enumerate([('Threshold', self.mode), ('k', self.k), ('Manual', self.manual),
                                      ('Polarity', self.pol), ('Artefact reject', self.reject),
                                      ('Dead time', self.dead), ('Waveforms', self.shown), ('Detect on', self.source)]):
            f.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            f.addWidget(w, i // 2, 2 * (i % 2) + 1)
        f.addWidget(clear, 4, 1)
        for w in (self.mode, self.pol, self.shown):
            w.currentIndexChanged.connect(self.apply)
        for w in (self.k, self.manual, self.reject, self.dead):
            w.valueChanged.connect(self.apply)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'time from threshold crossing', 'ms')
        self.plot.setLabel('left', 'µV')
        self.curve = self.plot.plot(pen=pg.mkPen((90, 200, 255, 90), width=1), connect='finite')
        self.mean = self.plot.plot(pen=pg.mkPen('w', width=2))
        self.thr = pg.InfiniteLine(angle=0, pen=pg.mkPen('#ff5252', style=QtCore.Qt.DashLine))
        self.rej = [pg.InfiniteLine(angle=0, pen=pg.mkPen('#ffb74d', style=QtCore.Qt.DotLine)) for _ in range(2)]
        for l in [self.thr] + self.rej:
            self.plot.addItem(l)
        self.finish(self.plot)

    def on_display_filter(self):
        return self.source.currentIndex() == 0

    def filter_changed(self):
        if self.ctx.det is not None and self.on_display_filter():
            self.ctx.det.reset()  # waveforms from the old filter would mislead

    def channel_changed(self):
        if self.ready():
            c = self.ctx.channel
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(1 if c in self.ctx.det.manual else 0)
            if c in self.ctx.det.manual:
                self.manual.setValue(self.ctx.det.manual[c])
            self.mode.blockSignals(False)

    def apply(self, *_):
        d = self.ctx.det
        if d is None:
            return
        d.k = self.k.value()
        d.polarity = ['neg', 'pos', 'both'][self.pol.currentIndex()]
        d.reject_uv = self.reject.value()
        d.dead = int(round(self.dead.value() * 1e-3 * self.ctx.fs))
        if self.mode.currentIndex() == 1:
            d.manual[self.ctx.channel] = self.manual.value()
        else:
            d.manual.pop(self.ctx.channel, None)

    def waves(self):
        d, c = self.ctx.det, self.ctx.channel
        w = list(d.waves[c])[-int(self.shown.currentText()):]
        return np.array(w) if w else np.zeros((0, d.pre + d.post))

    def refresh(self):
        if not self.ready():
            return
        d, c, fs = self.ctx.det, self.ctx.channel, self.ctx.fs
        w = self.waves()
        t = (np.arange(-d.pre, d.post)) / fs * 1e3
        if len(w):
            xs = np.tile(np.r_[t, np.nan], len(w))
            ys = np.hstack([w, np.full((len(w), 1), np.nan)]).ravel()
            self.curve.setData(xs, ys)
            self.mean.setData(t, w.mean(0))
        else:
            self.curve.setData([], [])
            self.mean.setData([], [])
        thr = d.threshold(c)
        self.thr.setPos(thr)
        for l, sgn in zip(self.rej, (1, -1)):
            l.setPos(sgn * d.reject_uv)
            l.setVisible(bool(d.reject_uv))
        lim = max(3 * abs(thr), np.abs(w).max() * 1.1 if len(w) else 0, 50)
        self.rng(self.plot, 'y', -lim, lim)
        self.rng(self.plot, 'x', t[0], t[-1])
        n = len(d.times[c])
        sig = self.ctx.fspec.describe() if self.on_display_filter() else '300–6000 Hz band-pass'
        self.plot.setLabel('left', f'µV ({sig})')
        self.stats.setText(f'A-{c:03d}: {n} spikes, {d.rate(c, self.ctx.now):.1f} /s (last 10 s), '
                           f'threshold {thr:.1f} µV, noise σ {d.sigma[c]:.1f} µV, rejected {d.rejected[c]}')

    def data(self):
        d, c = self.ctx.det, self.ctx.channel
        all_times = np.empty(d.nch, object)
        for k in range(d.nch):
            all_times[k] = np.asarray(d.times[k], float) / self.ctx.fs
        return dict(waveforms_uV=self.waves(), t_ms=np.arange(-d.pre, d.post) / self.ctx.fs * 1e3,
                    spike_times_s=np.asarray(d.times[c], float) / self.ctx.fs, threshold_uV=d.threshold(c),
                    noise_sigma_uV=d.sigma[c], all_channels_spike_times_s=all_times,
                    channel_names=np.array([f'A-{k:03d}' for k in range(d.nch)], object))

    def csv_rows(self):
        d = self.ctx.det
        rows = [(f'A-{k:03d}', f'{t / self.ctx.fs:.6f}') for k in range(d.nch) for t in d.times[k]]
        return ['channel', 'spike_time_s'], rows


class ISI(Tab):
    name = 'isi'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.max_ms = _num(1, 10000, 100, 1)
        self.bin_ms = _num(0.05, 1000, 1, 2)
        self.logy = QtWidgets.QCheckBox('log counts')
        for i, (lab, w) in enumerate([('Range (ms)', self.max_ms), ('Bin (ms)', self.bin_ms)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.form.addWidget(self.logy, 0, 4)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'inter-spike interval', 'ms')
        self.plot.setLabel('left', 'count')
        self.bars = pg.BarGraphItem(x=[], height=[], width=1, brush='#4fc3f7')
        self.plot.addItem(self.bars)
        self.finish(self.plot)

    def compute(self):
        return analysis.isi_histogram(self.ctx.det.times[self.ctx.channel], self.ctx.fs,
                                      float(self.max_ms.currentText()), float(self.bin_ms.currentText()))

    def refresh(self):
        if not self.ready():
            return
        edges, counts, isi, st = self.compute()
        h = np.log10(counts + 1) if self.logy.isChecked() else counts
        self.bars.setOpts(x=(edges[:-1] + edges[1:]) / 2, height=h, width=edges[1] - edges[0])
        self.plot.setLabel('left', 'log10(count + 1)' if self.logy.isChecked() else 'count')
        self.rng(self.plot, 'x', 0, edges[-1])
        self.stats.setText(f'A-{self.ctx.channel:03d}: {st["n_spikes"]} spikes, mean rate {st["mean_rate"]:.2f} /s, '
                           f'median ISI {st["median_isi_ms"]:.1f} ms, ISI < 2 ms: {100 * st["refractory_violations"]:.2f}%')

    def data(self):
        edges, counts, isi, st = self.compute()
        return dict(bin_edges_ms=edges, counts=counts, isi_ms=isi, **{k: float(v) for k, v in st.items()})

    def csv_rows(self):
        edges, counts, _, _ = self.compute()
        return ['bin_start_ms', 'bin_end_ms', 'count'], [(a, b, int(c)) for a, b, c in zip(edges[:-1], edges[1:], counts)]


class PSTH(Tab):
    name = 'psth'
    SOURCES = ['TTL in 1 (rising edge)', 'TTL in 2 (rising edge)', 'Manual marks']

    def __init__(self, ctx):
        super().__init__(ctx)
        self.source = _combo(self.SOURCES)
        self.pre = _spin(0, 5000, 100, 10, 0, ' ms')
        self.post = _spin(10, 10000, 400, 10, 0, ' ms')
        self.bin_ms = _num(0.1, 1000, 5, 1)
        mark = QtWidgets.QPushButton('Mark event  (M)')
        mark.setShortcut(QtGui.QKeySequence('M'))
        mark.clicked.connect(lambda: self.ctx.events['manual'].append(self.ctx.now) if self.ready() else None)
        clear = QtWidgets.QPushButton('Clear events')
        clear.clicked.connect(lambda: [v.clear() for v in self.ctx.events.values()])
        for i, (lab, w) in enumerate([('Trigger', self.source), ('Before', self.pre), ('After', self.post),
                                      ('Bin (ms)', self.bin_ms)]):
            self.form.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            self.form.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.form.addWidget(mark, 2, 1)
        self.form.addWidget(clear, 2, 3)
        self.raster = pg.PlotWidget()
        self.raster.setLabel('left', 'trial')
        self.dots = pg.ScatterPlotItem(size=3, pen=None, brush='#e0e0e0', symbol='s')
        self.raster.addItem(self.dots)
        self.hist = pg.PlotWidget()
        self.hist.setLabel('bottom', 'time from trigger', 'ms')
        self.hist.setLabel('left', 'rate (spikes/s)')
        self.bars = pg.BarGraphItem(x=[], height=[], width=1, brush='#81c784')
        self.hist.addItem(self.bars)
        self.raster.setXLink(self.hist)
        for p in (self.raster, self.hist):
            p.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('#ff5252')))
        self.finish(self.raster, self.hist)

    def events(self):
        key = [0, 1, 'manual'][self.source.currentIndex()]
        post = self.post.value() * self.ctx.fs / 1e3
        return [e for e in self.ctx.events[key] if e + post <= self.ctx.now]  # only complete trials

    def compute(self):
        return analysis.psth(self.ctx.det.times[self.ctx.channel], self.events(), self.ctx.fs,
                             self.pre.value(), self.post.value(), float(self.bin_ms.currentText()))

    def refresh(self):
        if not self.ready():
            return
        edges, counts, rate, rt, rk = self.compute()
        self.dots.setData(rt, rk)
        self.bars.setOpts(x=(edges[:-1] + edges[1:]) / 2, height=rate, width=edges[1] - edges[0])
        self.rng(self.hist, 'x', edges[0], edges[-1])
        n = len(self.events())
        self.rng(self.raster, 'y', -0.5, max(n, 1) - 0.5)
        self.stats.setText(f'A-{self.ctx.channel:03d}: {n} trials ({self.source.currentText()}), '
                           f'{int(counts.sum())} spikes in window, peak {rate.max() if len(rate) else 0:.1f} spikes/s')

    def data(self):
        edges, counts, rate, rt, rk = self.compute()
        return dict(bin_edges_ms=edges, counts=counts, rate_hz=rate, trigger=self.source.currentText(),
                    event_times_s=np.asarray(self.events(), float) / self.ctx.fs, raster_time_ms=rt, raster_trial=rk)

    def csv_rows(self):
        edges, counts, rate, _, _ = self.compute()
        return ['bin_start_ms', 'bin_end_ms', 'count', 'rate_spikes_per_s'], \
            [(a, b, int(c), r) for a, b, c, r in zip(edges[:-1], edges[1:], counts, rate)]


class Spectrum(Tab):
    name = 'spectrum'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.span = _num(0.2, 10, 10, 1)
        self.fmax = _num(10, 10000, 5000, 0)
        self.signal = _combo(['Filtered (filter above)', 'Raw (unfiltered)'])
        for i, (lab, w) in enumerate([('Spectrogram (s)', self.span), ('Max frequency (Hz)', self.fmax),
                                      ('Signal', self.signal)]):
            self.form.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            self.form.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.psd = pg.PlotWidget()
        self.psd.setLogMode(x=True, y=True)
        self.psd.setLabel('bottom', 'frequency', 'Hz')
        self.psd.setLabel('left', 'µV/√Hz')
        self.psd_curve = self.psd.plot(pen=pg.mkPen('#4fc3f7', width=1.5))
        self.spec = pg.PlotWidget()
        self.spec.setLabel('bottom', 'time (s, now = right edge)')
        self.spec.setLabel('left', 'frequency', 'Hz')
        self.img = pg.ImageItem()
        self.img.setColorMap(pg.colormap.get('viridis'))
        self.spec.addItem(self.img)
        self.finish(self.psd, self.spec)
        self._last = None

    def compute(self):
        c, fs = self.ctx.channel, self.ctx.fs
        filt = self.signal.currentIndex() == 0
        x2 = self.ctx.recent_uv(c, 2, filt)
        f, p = analysis.spectrum(x2, fs)
        xs = self.ctx.recent_uv(c, float(self.span.currentText()), filt)
        sf, st, sdb = analysis.spectrogram(xs, fs, nper=1024 if fs >= 15000 else 512)
        return f, p, sf, st, sdb

    def refresh(self):
        if not self.ready():
            return
        f, p, sf, st, sdb = self._last = self.compute()
        fmax = float(self.fmax.currentText())
        if len(f) > 1:
            m = (f > 0) & (f <= fmax) & (p > 0)  # log axes: no zeros
            self.psd_curve.setData(f[m], np.sqrt(p[m]))
        if sdb.size:
            m = sf <= fmax
            img = sdb[m].T  # (time, freq)
            self.img.setImage(img, autoLevels=False, levels=(np.percentile(img, 5), np.percentile(img, 99.5)))
            span = float(self.span.currentText())
            self.img.setRect(QtCore.QRectF(-span, 0, span, sf[m][-1]))
            self.rng(self.spec, 'x', -span, 0)
            self.rng(self.spec, 'y', 0, sf[m][-1])
        if len(f) > 1:
            k = np.argmin(np.abs(f - 50))
            sig = self.ctx.fspec.describe() if self.signal.currentIndex() == 0 else 'raw'
            self.stats.setText(f'A-{self.ctx.channel:03d} ({sig}): last 2 s; 50 Hz line {np.sqrt(p[k]):.1f} µV/√Hz, '
                               f'broadband 300–5000 Hz {np.sqrt(np.mean(p[(f > 300) & (f < 5000)])):.2f} µV/√Hz')

    def data(self):
        f, p, sf, st, sdb = self._last or self.compute()
        return dict(signal=self.ctx.fspec.describe() if self.signal.currentIndex() == 0 else 'raw',
                    psd_freq_hz=f, psd_uV2_per_hz=p, spectrogram_freq_hz=sf, spectrogram_time_s=st - st[-1] if len(st) else st,
                    spectrogram_db=sdb)

    def csv_rows(self):
        f, p, *_ = self._last or self.compute()
        return ['frequency_hz', 'psd_uV2_per_hz', 'asd_uV_per_sqrt_hz'], [(a, b, np.sqrt(b)) for a, b in zip(f, p)]
