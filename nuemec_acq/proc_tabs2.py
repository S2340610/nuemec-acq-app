"""Data Processing tabs from the lab notebook (Neural_check&analysis_Oct2026.ipynb): Neural check, Firing rate,
Clustering (notebook), Multichannel events, Cross-correlation and Propagation (notebook).

They read the pipeline's history (Pipeline.out: referenced, Pipeline.fring: filtered, hist_s seconds long), so
the same tab works on the live stream (the last `Window` seconds) and on an offline recording (the whole
window, or the part up to the playhead). The calculations are in methods.py and neural_check.py. Each tab has
Export… (MATLAB / CSV / PNG) like the others.
"""
import itertools
import json

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import signal

from . import methods as M
from . import neural_check as NC
from . import processing as P
from .panels import _combo, _num
from .proc_window import ProcTab, cluster_method_box, colour, partial_title, prop_method_box

CMAP = pg.colormap.get('viridis')


def _grid(tab, items, row=0):
    """Put (label, widget) pairs in the tab's form row."""
    for i, (lab, w) in enumerate(items):
        tab.form.addWidget(QtWidgets.QLabel(lab), row, 2 * i)
        tab.form.addWidget(w, row, 2 * i + 1)


class NBTab(ProcTab):
    """A notebook tab: has an analysis window and reads matrices from the pipeline history."""
    heavy = True

    def window_widget(self, default=20):
        self.win = _num(0, 3600, default, 0, ' s')
        self.win.setToolTip('Seconds of history to analyse (0 = everything kept). Offline: the whole recording window.')
        return self.win

    def seconds(self):
        w = float(self.win.currentText())
        h = self.ctx.pipe.out.count / self.ctx.fs
        return h if w <= 0 else min(w, h)

    def matrices(self):
        """(referenced, filtered, labels) of the analysis window, ending at the pipeline's 'now' (the playhead)."""
        p = self.ctx.pipe
        n = int(self.seconds() * self.ctx.fs)
        return p.view(n).astype(np.float64), p.fring.window(n, p.view_back).astype(np.float64)

    def t_axis(self, n):
        p = self.ctx.pipe
        return (p.vnow - n + np.arange(n)) / self.ctx.fs

    def ready(self):
        p = self.ctx.pipe
        return p is not None and p.nout > 1 and p.out.count > self.ctx.fs


def _label_brush(label):
    return pg.mkBrush(NC.LABEL_COLOURS.get(label, '#9e9e9e'))


class ThresholdDialog(QtWidgets.QDialog):
    """Edit the neural checker's thresholds. Defaults are the lab notebook's values; values can be saved to / loaded
    from a JSON file (for example the values the lab agrees on)."""

    def __init__(self, parent, title, defaults, current, skip=('minute_length_s',)):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 640)
        self.defaults = dict(defaults)
        self.boxes = {}
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel('Defaults are the values from the lab notebook (checker v3, 300–5000 Hz, 30/07/2026). '
                                'Change any value to try other thresholds; "Reset" returns to the notebook value. '
                                'The window length ("Minute") is set by the box on the tab. Highlighted = changed.')
        note.setWordWrap(True)
        lay.addWidget(note)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(inner)
        r = 0
        for key, dv in self.defaults.items():
            if key in skip:
                continue
            integer = float(dv).is_integer() and abs(dv) >= 1
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(0, 1e6)
            box.setDecimals(0 if integer else 4)
            box.setSingleStep(1 if integer else 0.005 if abs(dv) < 1 else 0.5)
            box.setValue(float(current.get(key, dv)))
            box.valueChanged.connect(self._mark)
            self.boxes[key] = box
            grid.addWidget(QtWidgets.QLabel(key), r, 0)
            grid.addWidget(box, r, 1)
            grid.addWidget(QtWidgets.QLabel(f'default {dv:g}'), r, 2)
            r += 1
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (('Reset all to notebook values', self.reset), ('Save…', self.save), ('Load…', self.load)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        lay.addLayout(row)
        self._mark()

    def _mark(self):
        for k, b in self.boxes.items():
            b.setStyleSheet('background: #5a4a00;' if abs(b.value() - float(self.defaults[k])) > 1e-12 else '')

    def values(self):
        out = dict(self.defaults)
        for k, b in self.boxes.items():
            v = b.value()
            out[k] = int(round(v)) if float(self.defaults[k]).is_integer() and abs(self.defaults[k]) >= 1 and b.decimals() == 0 else v
        return out

    def reset(self):
        for k, b in self.boxes.items():
            b.setValue(float(self.defaults[k]))

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save thresholds', 'neural_check_thresholds.json',
                                                        'JSON (*.json)')
        if path:
            with open(path, 'w') as f:
                json.dump(self.values(), f, indent=2)

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load thresholds', '', 'JSON (*.json)')
        if not path:
            return
        try:
            with open(path) as f:
                d = json.load(f)
            for k, v in d.items():
                if k in self.boxes:
                    self.boxes[k].setValue(float(v))
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Load thresholds', f'Could not read the file: {e}')


# =================================================================== Neural check
class NeuralCheckTab(NBTab):
    """Noise checker v3 (multichannel) and the bipolar activity checker."""
    name = 'neural_check'
    pdf_views = ('qc_view', (2, 3, 4, 5))         # the PDF gets one more page per minute-level plot (cell 46)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.minute = _num(5, 600, 30, 0, ' s')
        self.minute.setToolTip('The notebook uses 60 s "minutes". Online the history may be shorter: this is capped to it.')
        self.mode = _combo(['Multichannel (all selected channels)', 'Bipolar pair (on / off)'])
        self.on_a, self.on_b = _num(1, 64, 1, 0, linear=True), _num(1, 64, 2, 0, linear=True)
        self.off_a, self.off_b = _num(1, 64, 3, 0, linear=True), _num(1, 64, 4, 0, linear=True)
        _grid(self, [('Window', self.window_widget(60)), ('"Minute"', self.minute), ('Check', self.mode)])
        _grid(self, [('On pair E', self.on_a), ('to E', self.on_b), ('Off pair E', self.off_a), ('to E', self.off_b)], 1)
        self.prm = dict(NC.PARAMS)              # thresholds in use: the notebook's values unless the user edits them
        self.prm_bi = dict(NC.PARAMS_BIPOLAR)
        self.btn_thr = QtWidgets.QPushButton()
        self.btn_thr.clicked.connect(self.edit_thresholds)
        self.form.addWidget(self.btn_thr, 0, 6, 1, 2)
        self.mode.currentIndexChanged.connect(self._thr_text)
        self._thr_text()
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'time', 's')
        self.plot.setLabel('left', 'neurality score (multichannel) / activity score (bipolar)')
        self.sc = pg.ScatterPlotItem(size=5, pen=None)
        self.plot.addItem(self.sc)
        self.qc = pg.PlotWidget()
        self.qc.setLabel('left', 'Relative scale')
        self.qc.addLegend(offset=(-10, 10))
        self.qc_view = _combo(['Relative to the median channel (notebook)', 'Absolute: RMS and MAD (µV)'])
        self.qc_view.addItems(['Neurality per minute (notebook)', 'Minute activity: RMS power and peak (notebook)',
                               'Minute structural features (notebook)', 'Minute-level interpretation (notebook)'])
        self.qc_view.setToolTip('The notebook plots every channel-quality measure divided by its median over the channels '
                                '("Channel quality"); the absolute RMS and MAD in µV are also available. The last four '
                                'are the minute-level plots of the notebook\'s noise checker (cell 46), multichannel only.')
        self.qc_view.currentIndexChanged.connect(self.draw_qc)
        self.interp = pg.GraphicsLayoutWidget()     # cell 46 plot_minute_interpretation: four panels, shared time axis
        self.interp.setMinimumSize(60, 40)
        self.ip = [self.interp.addPlot(row=i, col=0) for i in range(4)]
        for i, pl in enumerate(self.ip):              # series names in a legend: rotated y labels do not fit 4 panels
            pl.showGrid(x=True, y=True, alpha=0.4)
            pl.getAxis('left').setWidth(125)
            for ax in ('left', 'bottom'):
                pl.getAxis(ax).enableAutoSIPrefix(False)
            if i < 3:                                  # one time axis, under the last panel
                pl.addLegend(offset=(-10, 2))
                pl.getAxis('bottom').setStyle(showValues=False)
                pl.getAxis('bottom').setHeight(4)
            self.interp.ci.layout.setRowStretchFactor(i, 1)     # notebook 1.2:1.2:1.2:0.8; the labels need the room
            if i:
                pl.setXLink(self.ip[0])
        self.ip[3].setLabel('bottom', 'Time, min')
        self.ip[3].getAxis('left').setTicks([list(enumerate(['Quiet/ not reliable', 'Active but uncertain', 'Artifact',
                                                             'Neural likely', 'Neural strong']))])
        self.interp.setVisible(False)
        self.form.addWidget(QtWidgets.QLabel('Lower plot'), 2, 0)
        self.form.addWidget(self.qc_view, 2, 1, 1, 5)
        self.table = QtWidgets.QTableWidget()
        self.qctable = QtWidgets.QTableWidget()
        self.qctable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.bottom = QtWidgets.QTabWidget()
        self.bottom.setMaximumHeight(150)
        self.bottom.addTab(self.table, 'Minutes')
        self.bottom.addTab(self.qctable, 'Channel quality')
        self.qc_hint = QtWidgets.QLabel(
            'Channel quality (notebook): a good channel has moderate MAD, RMS and P99−P1, low extreme fraction and low flat '
            'fraction; a noisy channel has all of them high; a flat or dead channel has very low MAD/RMS with a high flat fraction.')
        self.qc_hint.setWordWrap(True)
        self.qc_hint.setStyleSheet('color: gray')
        self.qc_hint.setVisible(False)             # the same text is the tooltip of the plot and the table: more room for the plots
        self._qcrows = []
        self.finish(self.plot)
        self.lay.insertWidget(self.lay.count() - 1, self.qc, 1)
        self.lay.insertWidget(self.lay.count() - 1, self.interp, 2)
        self.lay.insertWidget(self.lay.count() - 1, self.bottom)
        self.lay.insertWidget(self.lay.count() - 1, self.qc_hint)
        for w_ in (self.qc, self.qctable, self.qc_view):
            w_.setToolTip(self.qc_hint.text())
        for vb in [self.qc.getViewBox()] + [pl.getViewBox() for pl in self.ip]:   # zooming keeps the view, as in finish()
            vb.sigRangeChangedManually.connect(lambda *_: self.auto.setChecked(False))
        self.res = None
        self._last = None

    def _current(self):
        bi = self.mode.currentIndex() == 1
        return (self.prm_bi, NC.PARAMS_BIPOLAR) if bi else (self.prm, NC.PARAMS)

    def _thr_text(self):
        cur, dflt = self._current()
        n = sum(1 for k, v in cur.items() if k != 'minute_length_s' and abs(float(v) - float(dflt[k])) > 1e-12)
        self.btn_thr.setText('Thresholds… (notebook values)' if n == 0 else f'Thresholds… ({n} changed)')

    def edit_thresholds(self):
        cur, dflt = self._current()
        bi = self.mode.currentIndex() == 1
        dlg = ThresholdDialog(self, 'Neural checker thresholds: ' + ('bipolar' if bi else 'multichannel'), dflt, cur)
        if dlg.exec():
            cur.update(dlg.values())
            self._thr_text()
            self._last = None
            self.ctx.refresh(force_heavy=True)

    def job(self):
        p, fs = self.ctx.pipe, self.ctx.fs
        if getattr(self.ctx, 'long', False):
            # Long recording: every minute was analysed while the file streamed (ProcessingWindow._nc_minutes),
            # with the settings in use when Run was pressed
            return self.ctx.long_nc_result(self.mode.currentIndex() == 1)
        ref, filt = self.matrices()
        if self._last is not None and p.now - self._last < 5 * fs and p.view_back == 0 and self.mode_is_live():
            return 'wait'
        self._last = p.now
        prm = dict(self.prm)
        prm['minute_length_s'] = min(float(self.minute.currentText()), self.seconds())
        order = list(range(ref.shape[1]))
        if self.mode.currentIndex() == 0:
            minute, short, qc = NC.check_multichannel(ref, fs, p.keys if len(p.keys) == ref.shape[1] else order, prm)
            return dict(kind='multi', minute=minute, short=short, qc=qc, t0=(p.vnow - len(ref)) / fs, prm=prm)
        pb = dict(self.prm_bi)
        pb['minute_length_s'] = prm['minute_length_s']
        n = ref.shape[1]
        out = {}
        for tag, a, b in (('on', self.on_a, self.on_b), ('off', self.off_a, self.off_b)):
            i, j = int(a.currentText()) - 1, int(b.currentText()) - 1
            if not (0 <= i < n and 0 <= j < n and i != j):
                return dict(kind='error', msg=f'{tag} pair: electrodes must be different and between 1 and {n}')
            out[tag] = NC.check_bipolar(NC.make_bipolar(ref, i, j), fs, pb, label=tag)
        return dict(kind='bi', on=out['on'], off=out['off'], t0=(p.vnow - len(ref)) / fs)

    def mode_is_live(self):
        return self.ctx.live

    def show(self, r):
        if r == 'wait':
            return
        if r is None or r.get('kind') == 'error':
            self.stats.setText(r['msg'] if r else 'waiting for data…')
            return
        self.res = r
        t0 = r['t0']
        self.table.clear()
        if r['kind'] == 'multi':
            short, minute = r['short'], r['minute']
            t = np.array([s['short_start_s'] for s in short]) + t0
            self.sc.setData(t, [s['neurality_score'] for s in short],
                            brush=[_label_brush({'neural_like_window': 'neural_minute', 'artifact_like_window': 'artifact_dominated_minute',
                                                 'quiet_window': 'quiet_or_no_reliable_activity',
                                                 'uncertain_window': 'uncertain_minute'}[s['short_label']]) for s in short])
            cols = ['minute', 'start s', 'label', 'windows', 'neural %', 'artifact %', 'q90 neurality', 'q90 synchrony']
            self.table.setColumnCount(len(cols))
            self.table.setHorizontalHeaderLabels(cols)
            self.table.setRowCount(len(minute))
            for i, m in enumerate(minute):
                vals = [m['minute_index'], f"{m['minute_start_s'] + t0:.0f}", m['minute_label'], m.get('n_short_windows', 0),
                        f"{100 * m.get('neural_window_fraction', 0):.0f}", f"{100 * m.get('artifact_window_fraction', 0):.0f}",
                        f"{m.get('q90_neurality_score', np.nan):.4f}", f"{m.get('q90_synchrony_score', np.nan):.2f}"]
                for j, v in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(str(v))
                    if j == 2:
                        it.setForeground(QtGui.QBrush(QtGui.QColor(NC.LABEL_COLOURS.get(m['minute_label'], '#888'))))
                    self.table.setItem(i, j, it)
            self._qcrows = r['qc']
            self.draw_qc()
            self.stats.setText('minutes: ' + ', '.join(f'{k} ×{v}' for k, v in NC.summarise(minute).items())
                               + f'  ·  {len(short)} short windows  ·  channel quality: see the lower plot and its table')
        else:
            on, off = r['on'], r['off']
            for rows, off_y in ((on[1], 0.0), (off[1], 0.0)):
                pass
            t_on = np.array([s['short_start_s'] for s in on[1]]) + t0
            t_off = np.array([s['short_start_s'] for s in off[1]]) + t0
            self.sc.setData(np.concatenate([t_on, t_off]),
                            np.concatenate([[s['activity_score'] for s in on[1]], [s['activity_score'] for s in off[1]]]),
                            brush=[pg.mkBrush('#2e7d32')] * len(t_on) + [pg.mkBrush('#e53935')] * len(t_off))
            cols = ['minute', 'on label', 'on q95 activity', 'off label', 'off q95 activity']
            self.table.setColumnCount(len(cols))
            self.table.setHorizontalHeaderLabels(cols)
            cmp_ = NC.compare_on_off(on[0], off[0])
            self.table.setRowCount(len(cmp_))
            for i, c in enumerate(cmp_):
                for j, v in enumerate([c['minute_index'], c['on'], f"{c['q95_activity_on']:.3f}", c['off'], f"{c['q95_activity_off']:.3f}"]):
                    self.table.setItem(i, j, QtWidgets.QTableWidgetItem(str(v)))
            self._qcrows = []
            self.draw_qc()
            self.stats.setText('on-nerve pair (green) vs off-nerve pair (red): similar activity on both suggests the signal is not neural')
        self.table.resizeColumnsToContents()

    QC_SERIES = [('mad', 'MAD / median', '#ffb74d'), ('rms', 'RMS / median', '#4fc3f7'),
                 ('p99_minus_p1', 'P99−P1 / median', '#81c784'),
                 ('flat_frac', 'saturation proxy (flat fraction) / median', '#ba68c8'),
                 ('extreme_frac_abs_z_gt_8', 'fraction of samples in extreme tails / median', '#e57373')]

    def draw_qc(self, *_):
        """Channel quality as in the notebook (cell 78): every measure divided by its median over the channels,
        and the table of the measures (qc_df). Second view: absolute RMS and MAD in µV."""
        q = self._qcrows
        view = self.qc_view.currentIndex()
        self.qc.setVisible(view != 5)
        self.interp.setVisible(view == 5)
        self.qc.clear()
        self.qc.addLegend(offset=(-10, 10))
        self.qc.showGrid(x=view >= 2, y=view >= 2, alpha=0.4)
        if self.auto.isChecked():
            self.qc.enableAutoRange()
        self.qctable.clear()
        self.qctable.setRowCount(len(q))
        cols = ['plot_idx', 'record_ch', 'median (µV)', 'mad (µV)', 'rms (µV)', 'p99_minus_p1 (µV)',
                'extreme_frac_abs_z_gt_8', 'flat_frac']
        self.qctable.setColumnCount(len(cols))
        self.qctable.setHorizontalHeaderLabels(cols)
        if view >= 2:
            self.draw_minutes(view)
        else:
            self.qc.setTitle(None)
        if not q:
            return
        x = np.arange(len(q))
        if view == 0:
            for key, name, col in self.QC_SERIES:
                v = np.array([c[key] for c in q], float)
                d = np.nanmedian(v)
                if np.isfinite(d) and d > 0:
                    self.qc.plot(x, v / d, pen=pg.mkPen(col, width=1.5), symbol='o', symbolSize=6, symbolBrush=col,
                                 name=name)
            self.qc.addItem(pg.InfiniteLine(pos=1, angle=0, pen=pg.mkPen('#aaaaaa', style=QtCore.Qt.DotLine)))
            self.qc.setLabel('left', 'Relative scale')
        elif view == 1:
            self.qc.addItem(pg.BarGraphItem(x=x - 0.2, height=[c['rms'] for c in q], width=0.35, brush='#4fc3f7'))
            self.qc.addItem(pg.BarGraphItem(x=x + 0.2, height=[c['mad'] for c in q], width=0.35, brush='#ffb74d'))
            self.qc.setLabel('left', 'RMS (blue) / MAD (orange), µV')
        if view < 2:
            self.qc.setLabel('bottom', 'Channel')
            self.qc.getAxis('bottom').setTicks([[(i, f"A-{c['record_ch']:03d}") for i, c in enumerate(q)][::max(1, len(q) // 16)]])
        for i, c in enumerate(q):
            vals = [c['plot_idx'], f"A-{c['record_ch']:03d}", f"{c.get('median', np.nan):.2f}", f"{c['mad']:.2f}",
                    f"{c['rms']:.2f}", f"{c['p99_minus_p1']:.2f}", f"{c['extreme_frac_abs_z_gt_8']:.4f}",
                    f"{c['flat_frac']:.4f}"]
            for j, v in enumerate(vals):
                self.qctable.setItem(i, j, QtWidgets.QTableWidgetItem(str(v)))
        self.qctable.resizeColumnsToContents()

    # notebook cell 46: plot_minute_neurality, plot_power_and_peak, plot_structure_features (title, y label, y limits,
    # series); plot_minute_interpretation is drawn in self.interp
    MINUTE_PLOTS = {2: ('Non-spike-based neurality per minute', 'Neurality score', (0, 0.2),
                        [('median_neurality_score', 'Median neurality'), ('q95_neurality_score', 'Q95 neurality')]),
                    3: ('Minute activity: RMS power and peak amplitude', 'Robust z', None,
                        [('max_power_z', 'Max RMS power z'), ('max_peak_z', 'Max peak z')]),
                    4: ('Minute structural features', 'Feature value', (0, 1),
                        [('q90_focality', 'Q90 focality'), ('q90_common_mode_fraction', 'Q90 common mode'),
                         ('q90_adjacent_specificity', 'Q90 adjacent specificity'), ('q90_synchrony_score', 'Q90 synchrony')])}
    MINUTE_COLOURS = ('#4fc3f7', '#ffb74d', '#81c784', '#ba68c8')
    LABEL_Y = {"quiet_or_no_reliable_activity": 0, "uncertain_minute": 1, "artifact_dominated_minute": 2,
               "neural_possible_minute": 3, "neural_minute": 4}

    def draw_minutes(self, v):
        """The notebook's minute-level noise-checker plots (cell 46), from the minute table; time in minutes.
        The notebook's fixed y limits are kept, but stretched when a value is above them (it would be off the plot)."""
        r = self.res or {}
        mins = r['minute'] if r.get('kind') == 'multi' else []
        t = np.array([m['minute_start_s'] + r['t0'] for m in mins], float) / 60
        note = '  (multichannel check only)' if r.get('kind') == 'bi' else ''

        def col(k):
            return np.array([m.get(k, np.nan) for m in mins], float)

        def top(keys, lim):
            vals = np.concatenate([col(k) for k in keys] + [[np.nan]])
            return max(lim, 1.05 * np.nanmax(vals)) if np.isfinite(vals).any() else lim

        def line(pl, k, name, c):
            pl.plot(t, col(k), pen=pg.mkPen(c, width=1), symbol='o', symbolSize=6, symbolBrush=c, symbolPen=None,
                    name=name, connect='finite')

        if v == 5:
            prm = r.get('prm', self.prm)
            for pl in self.ip:
                pl.clear()
                if self.auto.isChecked():
                    pl.enableAutoRange()
            self.rng(self.ip[0], 'y', 0, top(['q95_neurality_score'], 0.2))
            self.rng(self.ip[2], 'y', 0, top(['q90_synchrony_score'], 1))
            self.rng(self.ip[3], 'y', -0.7, 4.7)
            self.ip[0].setTitle('Minute-level neurality interpretation' + note)
            for pl, k, name, c in zip(self.ip, ('q95_neurality_score', 'q90_adjacent_specificity', 'q90_synchrony_score'),
                                      ('Q95 neurality', 'Q90 adjacent specificity', 'Q90 synchrony'), self.MINUTE_COLOURS):
                line(pl, k, name, c)
            dot = pg.mkPen('#aaaaaa', style=QtCore.Qt.DotLine)
            for pl, key, name, a in ((self.ip[1], 'minute_min_q90_adjacent_specificity_weak',
                                      'Weak neural adjacent specificity limit', (0, 1)),
                                     (self.ip[2], 'minute_max_q90_synchrony_for_neural', 'Neural synchrony limit', (0, 0))):
                pl.addItem(pg.InfiniteLine(pos=prm[key], angle=0, pen=dot, label=f'{name} ({prm[key]:g})',
                                           labelOpts=dict(position=0.01, anchors=[a, a], color='#aaaaaa')))
            if mins:
                self.ip[3].addItem(pg.ScatterPlotItem(t, [self.LABEL_Y.get(m['minute_label'], np.nan) for m in mins],
                                                      size=8, pen=None, brush=[_label_brush(m['minute_label']) for m in mins]))
            return
        title, ylab, ylim, series = self.MINUTE_PLOTS[v]
        self.qc.setTitle(title + note)
        self.qc.setLabel('left', ylab)
        self.qc.setLabel('bottom', 'Time, min')
        self.qc.getAxis('bottom').setTicks(None)
        for (k, name), c in zip(series, self.MINUTE_COLOURS):
            line(self.qc, k, name, c)
        if ylim:
            self.rng(self.qc, 'y', ylim[0], top([k for k, _ in series], ylim[1]))

    def data(self):
        r = self.res or {}
        if r.get('kind') == 'multi':
            return dict(threshold_names=np.array(list(self.prm), object), threshold_values=[float(v) for v in self.prm.values()],
                        minute_label=np.array([m['minute_label'] for m in r['minute']], object),
                        minute_start_s=[m['minute_start_s'] for m in r['minute']],
                        qc_record_ch=[c['record_ch'] for c in r['qc']], qc_mad_uV=[c['mad'] for c in r['qc']],
                        qc_rms_uV=[c['rms'] for c in r['qc']], qc_p99_minus_p1_uV=[c['p99_minus_p1'] for c in r['qc']],
                        qc_extreme_frac=[c['extreme_frac_abs_z_gt_8'] for c in r['qc']],
                        qc_flat_frac=[c['flat_frac'] for c in r['qc']], qc_median_uV=[c.get('median', np.nan) for c in r['qc']],
                        window_start_s=[s['short_start_s'] for s in r['short']],
                        window_label=np.array([s['short_label'] for s in r['short']], object),
                        neurality_score=[s['neurality_score'] for s in r['short']],
                        synchrony=[s['synchrony_score'] for s in r['short']],
                        common_mode_fraction=[s['common_mode_fraction'] for s in r['short']])
        return {}

    def csv_rows(self):
        r = self.res or {}
        if r.get('kind') == 'multi':
            keys = list(r['minute'][0].keys()) if r['minute'] else []
            return keys, [[m.get(k, '') for k in keys] for m in r['minute']]
        return ['minute', 'on', 'off'], []


# =================================================================== Firing rate
class FiringTab(NBTab):
    """Firing rate with linear fits, signal PSD and ISI statistics (notebook cells 109, 112, 123)."""
    name = 'firing_rate'
    summary_plots = ('rate', 'isi')

    def __init__(self, ctx):
        super().__init__(ctx)
        self.bin = _num(0.5, 600, 10, 1, ' s')
        self.breaks = QtWidgets.QLineEdit()
        self.breaks.setPlaceholderText('breakpoints in s, e.g. 480, 660 (piecewise fits)')
        _grid(self, [('Window', self.window_widget(0)), ('Bin', self.bin), ('Fit breaks', self.breaks)])
        self.rate = pg.PlotWidget()
        self.rate.setLabel('bottom', 'time', 's')
        self.rate.setLabel('left', 'firing rate', 'spikes/s')
        self.rate.addLegend(offset=(-10, 10))
        self.psd = pg.PlotWidget()
        self.psd.setLogMode(x=True, y=True)
        self.psd.setLabel('bottom', 'frequency', 'Hz')
        self.psd.setLabel('left', 'PSD')
        self.isi = pg.PlotWidget()
        self.isi.setLabel('bottom', 'ISI', 'ms')
        self.isi.setLabel('left', 'count')
        self.finish(self.rate)
        row = QtWidgets.QSplitter()
        row.addWidget(self.psd)
        row.addWidget(self.isi)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        self.res = None

    def ready(self):
        p = self.ctx.pipe
        return p is not None and p.nout > 0 and p.out.count > self.ctx.fs

    def job(self):
        p, fs, k = self.ctx.pipe, self.ctx.fs, self.k()
        t = (p.times(k)[:p.n_before(k, p.cut)] - p.t0) / fs
        end = p.cut_s()
        bs = float(self.bin.currentText())
        tc, rate = M.rate_series(t, bs, end)
        brk = []
        for v in self.breaks.text().replace(';', ',').split(','):
            try:
                brk.append(float(v))
            except ValueError:
                pass
        fits = M.piecewise_fits(tc, rate, brk) if brk else []
        sl, ic = M.linear_fit(tc, rate)
        x = p.view(int(min(self.seconds(), 30) * fs))[:, k].astype(float)
        f, s = signal.welch(x, fs, nperseg=min(512, max(8, len(x)))) if len(x) > 8 else (np.array([]), np.array([]))
        isi = np.diff(t) * 1000
        ks = M.poisson_ks(isi)
        return dict(tc=tc, rate=rate, slope=sl, icpt=ic, fits=fits, f=f, s=s, isi=isi, ks=ks, label=p.labels[k], n=len(t))

    def show(self, r):
        if r is None:
            return
        self.res = r
        self.rate.clear()
        self.rate.addLegend(offset=(-10, 10))
        self.rate.plot(r['tc'], r['rate'], pen=pg.mkPen('#4fc3f7', width=1.5), name=r['label'])
        if len(r['tc']) > 1:
            self.rate.plot(r['tc'], r['slope'] * r['tc'] + r['icpt'], pen=pg.mkPen('#ff5252', style=QtCore.Qt.DashLine),
                           name=f"linear fit, slope {r['slope']:.3f} /s²")
        for a, b, s, i in r['fits']:
            tt = np.array([a, b])
            self.rate.plot(tt, s * tt + i, pen=pg.mkPen('#ffd54f', width=2, style=QtCore.Qt.DashLine), name=f'{a:g}-{b:g} s: slope {s:.3f}')
        self.psd.clear()
        m = (r['f'] > 0) & (r['s'] > 0)
        self.psd.plot(r['f'][m], r['s'][m], pen=pg.mkPen('#81c784'))
        self.isi.clear()
        if len(r['isi']):
            h, e = np.histogram(r['isi'], np.arange(0, 51, 1))
            self.isi.plot(e, h, stepMode='center', pen=pg.mkPen('#ba68c8', width=1.5))
        ks, pv = r['ks']
        verdict = ('not Poisson (p < 0.05: bursting / structured)' if pv < 0.05 else 'consistent with Poisson') if np.isfinite(pv) else 'too few spikes'
        self.stats.setText(f"{r['label']}: {r['n']} spikes · KS test of the ISIs against Poisson: D {ks:.3f}, p {pv:.3g} → {verdict}")

    def data(self):
        r = self.res or {}
        return dict(bin_centre_s=r.get('tc', []), rate_per_s=r.get('rate', []), slope=r.get('slope', np.nan),
                    intercept=r.get('icpt', np.nan), psd_f=r.get('f', []), psd=r.get('s', []), isi_ms=r.get('isi', []),
                    ks_stat=(r.get('ks') or (np.nan, np.nan))[0], ks_p=(r.get('ks') or (np.nan, np.nan))[1])

    def csv_rows(self):
        r = self.res or {}
        return ['bin_centre_s', 'rate_per_s'], [(f'{a:.3f}', f'{b:.4f}') for a, b in zip(r.get('tc', []), r.get('rate', []))]


# =================================================================== Clustering (notebook)
class ClusterNBTab(NBTab):
    """K-means (raw features), GMM, HDBSCAN on the spike waveforms; embedding, quality, cluster firing rates."""
    name = 'clustering_notebook'
    summary_plots = ('scat', 'wave', 'rates', 'recon')
    METHODS = ['K-means (notebook: raw features)', 'K-means (Neural GUI: standardised)', 'Gaussian mixture', 'HDBSCAN']

    def __init__(self, ctx):
        super().__init__(ctx)
        self.method = _combo(self.METHODS)
        self.nc = _num(2, 20, 4, 0, linear=True)
        self.nmax = _num(20, 20000, 2000, 0)
        self.embed = _combo(['PCA', 'UMAP (if installed)', 'peak-to-peak vs energy'])
        self.keep = QtWidgets.QLineEdit()
        self.keep.setPlaceholderText('clusters to keep, e.g. 1, 3')
        self.pmethod = cluster_method_box()
        self.form.addWidget(QtWidgets.QLabel('Method'), 0, -2)
        self.form.addWidget(self.pmethod, 0, -1)
        _grid(self, [('Algorithm', self.method), ('Clusters', self.nc), ('Latest spikes', self.nmax)])
        _grid(self, [('View', self.embed), ('Keep', self.keep), ('', QtWidgets.QLabel(''))], 1)
        self.scat = pg.PlotWidget()
        self.dots = pg.ScatterPlotItem(size=4, pen=None)
        self.scat.addItem(self.dots)
        self.wave = pg.PlotWidget()
        self.wave.setLabel('bottom', 'time from peak', 'ms')
        self.wave.setLabel('left', 'µV')
        self.wave.addLegend(offset=(-10, 10))
        self.rates = pg.PlotWidget()
        self.rates.setLabel('bottom', 'time', 's')
        self.rates.setLabel('left', 'cluster rate', 'spikes/s')
        self.recon = pg.PlotWidget()
        self.recon.setLabel('bottom', 'kept clusters, spikes concatenated')
        row = QtWidgets.QSplitter()
        row.addWidget(self.wave)
        row.addWidget(self.rates)
        row.addWidget(self.recon)
        self.finish(self.scat)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        self.res = None

    def ready(self):
        p = self.ctx.pipe
        return p is not None and p.nout > 0

    def job(self):
        p, k, fs = self.ctx.pipe, self.k(), self.ctx.fs
        w, wt = p.waveforms(k, int(self.nmax.currentText()), end=p.cut)
        nc = int(self.nc.currentText())
        if len(w) < max(nc + 1, 8):
            return None
        w = w.astype(float)
        m = self.method.currentIndex()
        if m == 0:
            lab, feat = M.cluster_kmeans_raw(w, nc)
        elif m == 1:
            r0 = P.kmeans_cluster(w, (wt - p.t0) / fs, nc)
            lab, feat = np.asarray(r0['labels']), r0['features']
        elif m == 2:
            lab, feat = M.cluster_gmm(w, nc)
        else:
            lab, feat = M.cluster_hdbscan(w, 5)
        v = self.embed.currentIndex()
        if v == 2:
            xy, name = feat[:, :2], 'features'
        else:
            xy, name = M.embed(w, 'UMAP' if v == 1 else 'PCA', 2)
        t = (wt - p.t0) / fs
        tc, rates = M.cluster_rates(t, lab, 10.0, p.cut_s())
        keep = [int(x) for x in self.keep.text().replace(';', ',').split(',') if x.strip().lstrip('-').isdigit()]
        kept = [c - 1 for c in keep] if keep else sorted(set(lab.tolist()) - {-1})   # empty Keep: every cluster
        recon = M.reconstruct_with_nan(w, lab, kept)
        return dict(w=w, lab=lab, feat=feat, xy=xy, name=name, t=t, tc=tc, rates=rates, recon=recon, keep_all=not keep,
                    q=M.quality(feat, lab), x=(np.arange(w.shape[1]) - p.half) / fs * 1e3, label=p.labels[k])

    def show(self, r):
        if r is None:
            self.stats.setText('waiting for spikes…')
            return
        self.res = r
        lab = r['lab']
        self.dots.setData(r['xy'][:, 0], r['xy'][:, 1], brush=[pg.mkBrush('#777777' if l < 0 else colour(l)) for l in lab])
        self.scat.setLabel('bottom', r['name'] + ' 1')
        self.scat.setLabel('left', r['name'] + ' 2')
        self.wave.clear()
        self.wave.addLegend(offset=(-10, 10))
        self.rates.clear()
        for c in sorted(set(lab.tolist())):
            m = lab == c
            nm = 'unclustered' if c < 0 else f'cluster {c + 1}'
            col = '#777777' if c < 0 else colour(c)
            self.wave.plot(r['x'], r['w'][m].mean(0), pen=pg.mkPen(col, width=2), name=f'{nm} ({int(m.sum())})')
            if c in r['rates']:
                self.rates.plot(r['tc'], r['rates'][c], pen=pg.mkPen(col, width=1.5))
        self.recon.clear()
        self.recon.setLabel('bottom', 'all clusters (Keep empty), concatenated' if r.get('keep_all')
                            else 'kept clusters, spikes concatenated')
        if len(r['recon']):
            self.recon.plot(r['recon'], pen=pg.mkPen('#4fc3f7'), connect='finite')
        q = r['q']
        self.stats.setText(f"{r['label']}: {len(lab)} spikes, {len(set(lab.tolist()) - {-1})} clusters"
                           f" · silhouette {q['silhouette']:.2f} (higher better) · Davies-Bouldin {q['davies_bouldin']:.2f} (lower better)"
                           f" · Calinski-Harabasz {q['calinski_harabasz']:.0f}")

    def data(self):
        r = self.res or {}
        return dict(labels=r.get('lab', []), features=r.get('feat', []), embedding=r.get('xy', []),
                    waveforms_uV=r.get('w', []), spike_times_s=r.get('t', []))

    def csv_rows(self):
        r = self.res or {}
        return ['cluster', 'spike_time_s'], [(int(l) + 1, f'{t:.6f}') for l, t in zip(r.get('lab', []), r.get('t', []))]


# =================================================================== Multichannel events
class EventsTab(NBTab):
    """Events found on the referenced signal, snippets on all channels, GMM clusters and their spatial footprint."""
    name = 'multichannel_events'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.thr = _num(0.5, 50, 4.0, 1, ' z')
        self.dist = _num(0.1, 20, 1.0, 1, ' ms')
        self.merge = _num(0.1, 20, 1.0, 1, ' ms')
        self.pol = _combo(['positive', 'negative', 'both'])
        self.pre = _num(0.2, 10, 2.5, 1, ' ms')
        self.post = _num(0.2, 10, 2.5, 1, ' ms')
        self.kmax = _num(2, 12, 6, 0, linear=True)
        _grid(self, [('Window', self.window_widget(20)), ('Threshold', self.thr), ('Min distance', self.dist), ('Merge', self.merge),
                     ('Polarity', self.pol)])
        _grid(self, [('Before', self.pre), ('After', self.post), ('Max clusters', self.kmax)], 1)
        self.foot = pg.PlotWidget()
        self.foot.setLabel('bottom', 'electrode')
        self.foot.setLabel('left', 'mean peak amplitude', 'µV')
        self.foot.addLegend(offset=(-10, 10))
        self.bic = pg.PlotWidget()
        self.bic.setLabel('bottom', 'clusters')
        self.bic.setLabel('left', 'BIC')
        self.met = QtWidgets.QTableWidget()
        self.met.setMaximumHeight(160)
        self.finish(self.foot)
        self.lay.insertWidget(self.lay.count() - 1, self.bic, 1)
        self.lay.insertWidget(self.lay.count() - 1, self.met)
        self.res = None

    def job(self):
        p, fs = self.ctx.pipe, self.ctx.fs
        ref, filt = self.matrices()
        if ref.shape[1] != filt.shape[1]:
            return dict(error='this tab needs a referencing that keeps all the selected channels (not Bipolar / Tripolar)')
        es, ec = M.detect_events_multichannel(ref, fs, float(self.thr.currentText()), float(self.dist.currentText()),
                                              float(self.merge.currentText()), self.pol.currentText())
        pre, post = float(self.pre.currentText()), float(self.post.currentText())
        rs, ev = M.snippets(filt, es, fs, pre, post)
        if len(ev) < 10:
            return dict(error=f'{len(es)} events, {len(ev)} usable: lower the threshold or take a longer window')
        rs = M.realign(rs, fs, 1.0)
        bs, _ = M.snippets(M.local_bipolar(filt), es, fs, pre, post)
        bs = M.realign(bs, fs, 1.0) if len(bs) else None
        X, names = M.event_features(rs, bs, fs)
        cl = M.cluster_events_gmm(X, range(2, int(self.kmax.currentText()) + 1))
        met = M.footprint_metrics(rs, cl['labels'])
        return dict(n_events=len(es), n_used=len(ev), cl=cl, met=met, snips=rs, ev=ev, ec=ec, X=X, names=names, fs=fs,
                    labels=list(p.labels))

    def show(self, r):
        if r is None:
            return
        if 'error' in r:
            self.stats.setText(r['error'])
            return
        self.res = r
        self.foot.clear()
        self.foot.addLegend(offset=(-10, 10))
        for m in r['met']:
            self.foot.plot(np.arange(1, len(m['mean_profile']) + 1), m['mean_profile'], pen=pg.mkPen(colour(m['cluster']), width=2),
                           symbol='o', symbolSize=5, name=f"cluster {m['cluster'] + 1} ({m['n_events']})")
        self.bic.clear()
        cl = r['cl']
        self.bic.plot(cl['ks'], cl['bics'], pen=pg.mkPen('#ffd54f', width=2), symbol='o')
        cols = ['cluster', 'events', 'dominant electrode', 'adjacency', 'chance', 'spatial focus', 'roughness (median)']
        self.met.setColumnCount(len(cols))
        self.met.setHorizontalHeaderLabels(cols)
        self.met.setRowCount(len(r['met']))
        for i, m in enumerate(r['met']):
            for j, v in enumerate([m['cluster'] + 1, m['n_events'], m['dominant_channel'] + 1, f"{m['adjacency_fraction']:.2f}",
                                   f"{m['chance_adjacency']:.2f}", f"{m['median_spatial_focus']:.2f}", f"{m['median_spatial_roughness']:.2f}"]):
                self.met.setItem(i, j, QtWidgets.QTableWidgetItem(str(v)))
        self.met.resizeColumnsToContents()
        self.stats.setText(f"{r['n_events']} events ({r['n_used']} usable), best model {cl['k']} clusters by BIC · adjacency above 'chance' "
                           f"means the two largest channels are neighbours more often than random (nerve-like); metrics are defined in methods.footprint_metrics")

    def data(self):
        r = self.res or {}
        if not r:
            return {}
        return dict(event_sample=r['ev'], cluster=r['cl']['labels'], features=r['X'], feature_names=np.array(r['names'], object))

    def csv_rows(self):
        r = self.res or {}
        if not r:
            return ['cluster'], []
        return ['event_sample', 'cluster'], list(zip(r['ev'], r['cl']['labels'][:len(r['ev'])]))


# =================================================================== Cross-correlation
class CrossCorrTab(NBTab):
    """Rolling cross-correlation of two channels, a snapshot with its lead/lag asymmetry, velocity axis, and the
    detectable velocity range of the electrode spacing."""
    name = 'cross_correlation'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.a = _num(1, 64, 1, 0, linear=True)
        self.b = _num(1, 64, 2, 0, linear=True)
        self.lag = _num(0.1, 50, 6, 1, ' ms')
        self.wsz = _num(0.05, 60, 1, 2, ' s')
        self.step = _num(0.01, 60, 0.5, 2, ' s')
        self.snap = _num(0, 3600, 0, 1, ' s')
        self.maxd = _num(0.5, 50, 5, 1, ' ms')
        _grid(self, [('Window', self.window_widget(20)), ('Distal E', self.a), ('Proximal E', self.b), ('± lag', self.lag)])
        _grid(self, [('Corr. window', self.wsz), ('Step', self.step), ('Snapshot at', self.snap), ('Max delay', self.maxd)], 1)
        self.heat = pg.PlotWidget()
        self.heat.setLabel('bottom', 'time', 's')
        self.heat.setLabel('left', 'lead / lag', 'ms')
        self.img = pg.ImageItem()
        self.img.setColorMap(CMAP)
        self.heat.addItem(self.img)
        self.snapw = pg.PlotWidget()
        self.snapw.setLabel('bottom', 'lag', 'ms')
        self.snapw.setLabel('left', 'cross-correlation')
        self.vel = pg.PlotWidget()
        self.vel.setLabel('bottom', 'electrode gap', 'mm')
        self.vel.setLabel('left', 'detectable velocity', 'm/s')
        self.vel.setLogMode(y=True)
        self.vel.setTitle('electrode spacing only (no recording data, does not follow the playhead)', color='#9e9e9e', size='9pt')
        self.vel.addLegend(offset=(-10, 10))
        self.finish(self.heat)
        row = QtWidgets.QSplitter()
        row.addWidget(self.snapw)
        row.addWidget(self.vel)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        self.res = None

    def job(self):
        p, fs = self.ctx.pipe, self.ctx.fs
        ref, filt = self.matrices()
        n = ref.shape[1]
        i, j = int(self.a.currentText()) - 1, int(self.b.currentText()) - 1
        if not (0 <= i < n and 0 <= j < n and i != j):
            return dict(error=f'electrodes must be different and between 1 and {n}')
        ws, st = float(self.wsz.currentText()), float(self.step.currentText())
        if len(ref) < ws * fs * 1.2:
            return dict(error='the window is shorter than the correlation window')
        t, lag, cc = M.rolling_crosscorr(ref[:, i], ref[:, j], fs, float(self.lag.currentText()), ws, st)
        pos = p.positions_mm()
        dist = abs(pos.get(p.keys[i], i * 0.0) - pos.get(p.keys[j], j * 0.0)) if len(p.keys) == n else 0.0
        k = min(int(float(self.snap.currentText()) / st), cc.shape[1] - 1) if float(self.snap.currentText()) > 0 else cc.shape[1] // 2
        sc = M.snapshot_scores(cc[:, k])
        det = M.detectable_velocities(len(p.order), p.c2c_mm, fs, float(self.maxd.currentText()))
        return dict(t=t, lag=lag, cc=cc, snap=k, sc=sc, dist=dist, det=det, labels=(p.labels[i], p.labels[j]))

    def show(self, r):
        if r is None:
            return
        if 'error' in r:
            self.stats.setText(r['error'])
            return
        self.res = r
        cc, t, lag = r['cc'], r['t'], r['lag']
        z = np.nan_to_num(cc.T)
        self.img.setImage(z, autoLevels=True)
        self.img.setRect(QtCore.QRectF(t[0], lag[0], max(t[-1] - t[0], 1e-6) + (t[1] - t[0] if len(t) > 1 else 1), lag[-1] - lag[0]))
        self.snapw.clear()
        self.snapw.plot(lag, cc[:, r['snap']], pen=pg.mkPen('#4fc3f7', width=1.5))
        self.snapw.addItem(pg.InfiniteLine(0, angle=90, pen=pg.mkPen('#9e9e9e', style=QtCore.Qt.DashLine)))
        self.vel.clear()
        self.vel.addLegend(offset=(-10, 10))
        d = r['det']
        g = [x['distance_mm'] for x in d]
        self.vel.plot(g, [x['v_max'] for x in d], pen=pg.mkPen('#4fc3f7', width=2), symbol='o', name='fastest resolvable (1 sample)')
        self.vel.plot(g, [x['v_min'] for x in d], pen=pg.mkPen('#ffb74d', width=2), symbol='o', name='slowest (max delay)')
        pk = lag[int(np.argmax(cc[:, r['snap']]))]
        v = M.lag_velocity(pk, r['dist'])
        sc = r['sc']
        self.stats.setText(f"{r['labels'][0]} → {r['labels'][1]}: {r['dist']:.2f} mm apart · snapshot at {t[r['snap']]:.1f} s: peak at {pk:.2f} ms"
                           f" ({'-' if not np.isfinite(v) else f'{abs(v):.1f} m/s'}) · asymmetry {sc['symmetry']:.2f}, combined score {sc['combined']:.2f}"
                           f" · fibres: " + ', '.join(f'{k} {a}-{b} m/s' for k, (a, b) in M.FIBRES.items()))

    def data(self):
        r = self.res or {}
        return dict(time_s=r.get('t', []), lag_ms=r.get('lag', []), cross_correlation=r.get('cc', np.zeros((0, 0))))

    def csv_rows(self):
        r = self.res or {}
        if not r:
            return ['lag_ms'], []
        return ['lag_ms'] + [f'{x:.2f}s' for x in r['t']], [[f'{l:.3f}'] + [f'{v:.4g}' for v in row] for l, row in zip(r['lag'], r['cc'])]


# =================================================================== Propagation (notebook)
class PropNBTab(NBTab):
    """Notebook propagation index (peak vs zero lag), lead/lag directionality per period, delay distribution and the
    jitter control."""
    name = 'propagation_notebook'
    summary_plots = ('pi', 'dl', 'dir')

    def __init__(self, ctx):
        super().__init__(ctx)
        self.wmin = _num(0.05, 60, 1, 2, ' min')
        self.smin = _num(0.05, 60, 1, 2, ' min')
        self.maxd = _num(0.2, 50, 7, 1, ' ms')
        self.binw = _num(0.01, 2, 0.1, 2, ' ms')
        self.jit = _num(0, 20, 0, 2, ' ms')
        self.jit.setToolTip('Control: move every spike randomly by ± this much (notebook: 0.1 ms) and compare')
        self.pair = QtWidgets.QComboBox()
        self.pmethod = prop_method_box()
        self.form.addWidget(QtWidgets.QLabel('Method'), 0, -2)
        self.form.addWidget(self.pmethod, 0, -1)
        _grid(self, [('Window', self.window_widget(0)), ('PI window', self.wmin), ('Step', self.smin), ('Max delay', self.maxd)])
        _grid(self, [('Bin', self.binw), ('Jitter control', self.jit), ('Pair', self.pair)], 1)
        self.pi = pg.PlotWidget()
        self.pi.setLabel('bottom', 'window start', 'min')
        self.pi.setLabel('left', 'propagation index')
        self.pi.setYRange(0, 1)
        self.dl = pg.PlotWidget()
        self.dl.setLabel('bottom', 'delay (second channel − first)', 'ms')
        self.dl.setLabel('left', 'count')
        self.dir = pg.PlotWidget()
        self.dir.setLabel('bottom', 'electrode distance', 'mm')
        self.dir.setLabel('left', 'lead / lag counts')
        self.dir.addLegend(offset=(-10, 10))
        self.finish(self.pi)
        row = QtWidgets.QSplitter()
        row.addWidget(self.dl)
        row.addWidget(self.dir)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        self.res = None

    def ready(self):
        p = self.ctx.pipe
        return p is not None and p.nout > 1

    def job(self):
        p, fs = self.ctx.pipe, self.ctx.fs
        sp = p.spike_ms(p.t0, p.cut)
        if sum(len(v) for v in sp.values()) < 20:
            return None
        order = [c for c in p.order if c in sp]
        pos = p.positions_mm()
        jit = float(self.jit.currentText())
        if jit > 0:
            sp = {c: M.jitter_times(v, jit, seed=1) for c, v in sp.items()}
        md, bw = float(self.maxd.currentText()), float(self.binw.currentText())
        starts, pi = M.notebook_pi(sp, order, pos, float(self.wmin.currentText()), float(self.smin.currentText()), md, (-md, md), bw)
        counts, delays = M.directionality_by_period(sp, order, pos, md, float(self.wmin.currentText()), None)
        part = None
        if not starts:        # no complete window fits yet: one provisional from the first spike to the cut
            ps, pl, pv = M.notebook_pi_partial(sp, order, p.cut_s() * 1e3, md, (-md, md), bw)
            part = dict(start=ps, len_s=pl / 1e3, pi=pv) if pv else None
        return dict(starts=starts, pi=pi, counts=counts, delays=delays, md=md, bw=bw, jit=jit, order=order,
                    partial=part, wmin=float(self.wmin.currentText()))

    def show(self, r):
        if r is None:
            self.stats.setText('waiting for spikes on at least two channels…')
            return
        self.res = r
        pairs = list(r['pi'].keys())
        cur = self.pair.currentData()
        self.pair.blockSignals(True)
        self.pair.clear()
        for a, b in pairs:
            self.pair.addItem(f'A-{a:03d} → A-{b:03d}', (a, b))
        i = self.pair.findData(cur)
        self.pair.setCurrentIndex(i if i >= 0 else 0)
        self.pair.blockSignals(False)
        self.pi.clear()
        pos = self.ctx.pipe.positions_mm()
        dmax = max([abs(pos[a] - pos[b]) for a, b in pairs] + [1e-9])
        for (a, b), v in r['pi'].items():
            d = abs(pos[a] - pos[b])
            self.pi.plot(r['starts'], v, pen=pg.mkPen(pg.mkColor(CMAP.map(d / dmax, mode='qcolor')), width=1.2))
        part, shown = r.get('partial'), 0
        for (a, b), v in (part['pi'].items() if part else []):    # hollow points: the provisional window
            if np.isfinite(v):
                d = abs(pos[a] - pos[b])
                self.pi.plot([part['start']], [v], pen=None, symbol='o', symbolSize=7, symbolBrush=None,
                             symbolPen=pg.mkPen(pg.mkColor(CMAP.map(d / dmax, mode='qcolor')), width=1.5))
                shown += 1
        partial_title(self.ctx, self.pi, f"partial window: {part['len_s']:.0f} s of {r['wmin'] * 60:g} s, not comparable"
                      if shown else None)
        self.dl.clear()
        pr = self.pair.currentData()
        if pr is not None and r['delays']:
            d = np.concatenate([np.asarray(w.get(pr, [])) for w in r['delays']])
            if len(d):
                h, e = np.histogram(d, np.arange(-r['md'], r['md'] + r['bw'], r['bw']))
                self.dl.plot(e, h, stepMode='center', pen=pg.mkPen('#4fc3f7', width=1.5))
        self.dir.clear()
        self.dir.addLegend(offset=(-10, 10))
        tot = {}
        for c in r['counts']:
            for dist, (pp, nn) in c.items():
                a, b = tot.get(dist, (0, 0))
                tot[dist] = (a + pp, b + nn)
        ds = sorted(tot)
        self.dir.addItem(pg.BarGraphItem(x=np.array(ds) - 0.05, height=[tot[d][0] for d in ds], width=0.08, brush='#4fc3f7'))
        self.dir.addItem(pg.BarGraphItem(x=np.array(ds) + 0.05, height=[tot[d][1] for d in ds], width=0.08, brush='#ff8a65'))
        valid = [x for v in r['pi'].values() for x in v if np.isfinite(x)]
        if not r['starts']:
            self.stats.setText('no complete window: the recording / history is shorter than the PI window; lower "PI window" (minutes)'
                               + ('; hollow points: partial window from the first spike, not comparable' if shown else ''))
            if shown:
                return
            (x0, x1), (y0, y1) = self.pi.viewRange()
            note = pg.TextItem('no complete PI window: the spikes span less than "PI window";\nlower "PI window" '
                               '(the notebook needs a whole window between the first and the last spike)',
                               color='#ffb74d', anchor=(0.5, 0.5))
            note.setPos((x0 + x1) / 2, (y0 + y1) / 2)
            self.pi.addItem(note)
            return
        self.stats.setText(f"{len(pairs)} pairs, {len(r['starts'])} windows, mean PI {np.mean(valid) if valid else float('nan'):.2f}"
                           + (f" (spikes jittered ±{r['jit']:g} ms: the PI of a propagating signal should drop)" if r['jit'] > 0 else '')
                           + ' · blue = second channel after the first, orange = before · colour of the PI lines: electrode distance')

    def data(self):
        r = self.res or {}
        return dict(window_start_min=r.get('starts', []),
                    pair=np.array([f'{a}-{b}' for a, b in r.get('pi', {})], object),
                    propagation_index=np.array([v for v in r.get('pi', {}).values()]) if r.get('pi') else [])

    def csv_rows(self):
        r = self.res or {}
        if not r.get('pi'):
            return ['window_start_min'], []
        keys = list(r['pi'])
        return ['window_start_min'] + [f'A-{a:03d}->A-{b:03d}' for a, b in keys], \
            [[f'{s:.3f}'] + [f'{r["pi"][k][i]:.4f}' for k in keys] for i, s in enumerate(r['starts'])]


NOTEBOOK_TABS = [(NeuralCheckTab, 'Neural Check'), (FiringTab, 'Firing Rate'), (ClusterNBTab, 'Clustering (notebook)'),
                 (EventsTab, 'Multichannel Events'), (CrossCorrTab, 'Cross-correlation'), (PropNBTab, 'Propagation (notebook)')]
