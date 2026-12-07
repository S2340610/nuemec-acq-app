"""Data Processing window: the lab's Neural GUI pipeline (filter -> referencing -> spike detection ->
single- and multi-channel analysis), running online on the live stream. See processing.py.

Opened from the main window's toolbar. Three modes: Online (it is fed every chunk the main window receives while
it is open), Offline (a recording is loaded and processed as a whole, like the Neural GUI; a playhead moves the
view) and Long recording (a recording is read in chunks and fed through the same online processing, so memory
does not grow with its length; the Neural Check is computed minute by minute while it streams). The tabs after Propagation are the lab notebook's methods (proc_tabs2.py, methods.py, neural_check.py) and
work in both modes. Each tab has Export… (MATLAB / CSV / PNG) like the main analysis tabs.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import processing as P
from .panels import Tab, _combo, _num, _spin
from .rhs_read import ParquetFile, RhsFile
from . import neural_check as NC

UV = 0.195
STREAM_CHUNK_S = 2.0      # Long recording: seconds read from the file and processed per step
from . import mapdet as MD  # noqa: E402
MAP_BACKLOG = max(3, MD.WORKERS)   # Long recording, map methods: pause reading while this many pieces are being
                                   # computed (v0.9.16: one per worker process; was 3)
OFFLINE_BYTES_PER_SAMPLE = 45   # Offline: measured peak memory per sample per channel of run_offline (plus the tabs)
COLOURS = ['#4fc3f7', '#ff8a65', '#81c784', '#ba68c8', '#ffd54f', '#e57373', '#4db6ac', '#f06292', '#aed581',
           '#7986cb']


def colour(i):
    return COLOURS[int(i) % len(COLOURS)]


_CMAP = pg.colormap.get('viridis')


def scale_colour(v, vmax):
    """Near (dark blue) to far (yellow)."""
    return _CMAP.map(float(v) / vmax if vmax > 0 else 0.0, mode='qcolor')


class ProcTab(Tab):
    """A tab of the processing window; ctx is the ProcessingWindow."""
    heavy = False  # recomputed in the background, less often

    def ready(self):
        return self.ctx.pipe is not None and self.ctx.pipe.nout > 0

    def k(self):
        return self.ctx.out_index()


PROP_METHODS = ['Rolling propagation index |R − L| / (R + L)', 'Peak vs zero lag']


def prop_method_box():
    """Method box of the two propagation pages (one Analysis entry); the window switches page on a change."""
    cb = _combo(PROP_METHODS)
    cb.setToolTip('Neural GUI (rolling_propagation_index): how lopsided the lead / lag counts of a pair are.\n'
                  'Notebook (cell 88): whether the peak of the delay histogram is away from zero lag.\n'
                  'Two different numbers; both kept.')
    return cb


CLUSTER_METHODS = ['K-means on peak-to-peak and energy', 'K-means, Gaussian mixture or HDBSCAN']


def cluster_method_box():
    """Method box of the two clustering pages (one Analysis entry); the window switches page on a change."""
    cb = _combo(CLUSTER_METHODS)
    cb.setToolTip('Neural GUI (cluster_spike_waveforms): K-means on the standardised peak-to-peak and energy.\n'
                  'Notebook: K-means on raw features, Gaussian mixture or HDBSCAN (its Algorithm box),\n'
                  'with PCA / UMAP, cluster quality and cluster firing rates.')
    return cb


def partial_title(ctx, plot, extra=None):
    """Title a summary plot: "whole recording" while it ignores the playhead, plus an optional note."""
    parts = (['whole recording'] if ctx.whole_on() else []) + ([extra] if extra else [])
    plot.setTitle(' · '.join(parts) if parts else None, color='#ffb74d', size='9pt')


# ---------- tabs ----------
class SignalTab(ProcTab):
    name = 'processed_signal'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.win = _num(0.01, 10, 1, 2)
        self.spacing = _num(1, 20000, 100, 0)
        self.fmax = _num(10, 10000, 5000, 0)
        for i, (lab, w) in enumerate([('Window (s)', self.win), ('Spacing (µV)', self.spacing),
                                      ('PSD max (Hz)', self.fmax)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.traces = pg.PlotWidget()
        self.traces.setLabel('bottom', 'time (s, now = right edge)')
        self.traces.setMouseEnabled(x=False, y=False)
        self.curves, self.ticks = [], pg.ScatterPlotItem(size=6, pen=None, brush='#ff5252', symbol='t')
        self.traces.addItem(self.ticks, ignoreBounds=True)
        self.psd = pg.PlotWidget()
        self.psd.setLogMode(x=True, y=True)
        self.psd.setLabel('bottom', 'frequency', 'Hz')
        self.psd.setLabel('left', 'µV/√Hz')
        self.psd.addLegend(offset=(-10, 10))
        self.c_raw = self.psd.plot(pen=pg.mkPen('#9e9e9e', width=1), name='raw')
        self.c_out = self.psd.plot(pen=pg.mkPen('#4fc3f7', width=1.5), name='processed')
        self.band = [pg.InfiniteLine(angle=90, pen=pg.mkPen('#ffd54f', style=QtCore.Qt.DashLine)) for _ in range(2)]
        for l in self.band:
            self.psd.addItem(l)
        self.finish(self.traces, self.psd)

    def refresh(self):
        if not self.ready():
            return
        p, fs = self.ctx.pipe, self.ctx.fs
        win, sp = float(self.win.currentText()), float(self.spacing.currentText())
        n = int(win * fs)
        y = p.view(n)
        while len(self.curves) < p.nout:
            self.curves.append(self.traces.plot(pen=pg.mkPen(pg.intColor(len(self.curves) % 16, 16, maxValue=230))))
        for cv in self.curves[p.nout:]:
            cv.setData([], [])
        bins = 1500
        if len(y) > 2 * bins:
            per = len(y) // bins
            yy = y[-bins * per:].reshape(bins, per, -1)
            yd = np.stack([yy.min(1), yy.max(1)], 1).reshape(2 * bins, -1)
        else:
            yd = y
        t = np.linspace(-len(y) / fs, 0, len(yd), endpoint=False)
        for k in range(p.nout):
            self.curves[k].setData(t, yd[:, k] - k * sp)
        xs, ys = [], []
        for k in range(p.nout):
            tt = p.times(k)
            tt = tt[(tt > p.vnow - n) & (tt <= p.vnow)]
            xs.append((tt - p.vnow) / fs)
            ys.append(np.full(len(tt), -k * sp + 0.6 * sp))
        self.ticks.setData(np.concatenate(xs) if xs else [], np.concatenate(ys) if ys else [])
        self.traces.setXRange(-win, 0, padding=0)
        self.traces.setLabel('bottom', 'time (s, now = right edge)' if not p.view_back else f'time (s) before the playhead')
        self.traces.setYRange(-(p.nout - 0.5) * sp, sp, padding=0)
        step = 1 if p.nout <= 16 else 2
        self.traces.getAxis('left').setTicks([[(-k * sp, p.labels[k]) for k in range(0, p.nout, step)]])
        # PSD of the analysis channel: raw (its Intan channel) vs processed
        k = self.k()
        key = p.keys[k]
        from scipy import signal
        raw = p.raw.last(2 * fs)[:, key] if key < p.nch and not p.view_back else np.zeros(0)
        out = p.view(2 * fs)[:, k]
        fmax = float(self.fmax.currentText())
        for x, cv in ((raw, self.c_raw), (out, self.c_out)):
            if len(x) >= 256:
                f, s = signal.welch(x - x.mean(), fs, nperseg=min(len(x), fs))
                m = (f > 0) & (f <= fmax) & (s > 0)
                cv.setData(f[m], np.sqrt(s[m]))
        lo, hi = self.ctx.band_of(key)
        for l, v in zip(self.band, (lo, hi)):
            l.setVisible(v is not None)
            if v:
                l.setPos(np.log10(v))
        self.stats.setText(f'{p.labels[k]}: {self.ctx.describe()}  ·  σ {p.sigma[k]:.1f} µV  ·  '
                           f'{p.n_before(k, p.vnow)} spikes' + (' before the playhead' if p.view_back else '')
                           + f', {p.rate(k, end=p.vnow):.1f} /s (last 10 s)')

    def data(self):
        p = self.ctx.pipe
        return dict(signal_uV=p.view(int(float(self.win.currentText()) * self.ctx.fs)),
                    channel_labels=np.array(p.labels, object), processing=self.ctx.describe())

    def csv_rows(self):
        p = self.ctx.pipe
        y = p.view(int(float(self.win.currentText()) * self.ctx.fs))
        t = (np.arange(len(y)) - len(y)) / self.ctx.fs
        return ['time_s'] + p.labels, [[f'{a:.6f}'] + [f'{v:.2f}' for v in row] for a, row in zip(t, y)]


class SpectrogramTab(ProcTab):
    """Time-frequency view (spectrogram) of the processed signal of the analysis channel, with the PSD of the same
    window below it. Live: the last `Window` seconds; offline: the `Window` seconds before the playhead."""
    name = 'spectrogram'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.win = _num(0.5, 120, 10, 1)
        self.fmax = _num(10, 10000, 5000, 0)
        self.seg = _num(2, 1000, 50, 0)
        self.seg.setToolTip('Length of each short-time segment: shorter = better time resolution, '
                            'longer = better frequency resolution (resolution = 1 / segment).')
        for i, (lab, w) in enumerate([('Window (s)', self.win), ('Max frequency (Hz)', self.fmax),
                                      ('Segment (ms)', self.seg)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.spec = pg.PlotWidget()
        self.spec.setLabel('bottom', 'time (s, now = right edge)')
        self.spec.setLabel('left', 'frequency', 'Hz')
        self.img = pg.ImageItem()
        self.img.setColorMap(pg.colormap.get('viridis'))
        self.spec.addItem(self.img)
        self.psd = pg.PlotWidget()
        self.psd.setLogMode(x=True, y=True)
        self.psd.setLabel('bottom', 'frequency', 'Hz')
        self.psd.setLabel('left', 'µV/√Hz')
        self.psd_curve = self.psd.plot(pen=pg.mkPen('#4fc3f7', width=1.5))
        self.finish(self.spec, self.psd)
        self.lay.setStretch(0, 0)
        self._last = None

    def compute(self):
        from scipy import signal
        p, fs = self.ctx.pipe, self.ctx.fs
        x = p.view(int(float(self.win.currentText()) * fs))[:, self.k()].astype(np.float64)
        nper = max(16, int(float(self.seg.currentText()) * 1e-3 * fs))
        if len(x) < 2 * nper:
            e = np.zeros(0)
            return e, e, np.zeros((0, 0)), e, e, len(x)
        x = x - x.mean()
        hop = min(nper, max(nper // 2, len(x) // 1500))   # at most ~1500 columns for long windows
        f, t, sxx = signal.spectrogram(x, fs, nperseg=nper, noverlap=nper - hop)
        pf, ps = signal.welch(x, fs, nperseg=min(len(x), int(fs)))
        return f, t, 10 * np.log10(sxx + 1e-12), pf, ps, len(x)

    def refresh(self):
        if not self.ready():
            return
        p, fs = self.ctx.pipe, self.ctx.fs
        f, t, sdb, pf, ps, n = self._last = self.compute()
        self.spec.setLabel('bottom', 'time (s, now = right edge)' if not p.view_back
                           else 'time (s) before the playhead')
        if not sdb.size:
            self.stats.setText('not enough data yet for this window / segment length')
            return
        fmax = min(float(self.fmax.currentText()), fs / 2)
        m = f <= fmax
        img = sdb[m].T                                   # (time, frequency)
        self.img.setImage(img, autoLevels=False, levels=(np.percentile(img, 5), np.percentile(img, 99.5)))
        span = n / fs
        self.img.setRect(QtCore.QRectF(-span, 0, span, f[m][-1]))
        self.rng(self.spec, 'x', -span, 0)
        self.rng(self.spec, 'y', 0, f[m][-1])
        mm = (pf > 0) & (pf <= fmax) & (ps > 0)
        self.psd_curve.setData(pf[mm], np.sqrt(ps[mm]))
        seg_ms = float(self.seg.currentText())
        self.stats.setText(f'{p.labels[self.k()]}: {self.ctx.describe()}  ·  colour = power in dB (µV²/Hz)  ·  '
                           f'frequency resolution {1000 / seg_ms:.0f} Hz, time step {1000 * (t[1] - t[0]) if len(t) > 1 else 0:.0f} ms')

    def data(self):
        f, t, sdb, pf, ps, n = self._last or self.compute()
        return dict(spectrogram_freq_hz=f, spectrogram_time_s=t - n / self.ctx.fs, spectrogram_db=sdb,
                    psd_freq_hz=pf, psd_uV2_per_hz=ps, processing=self.ctx.describe())

    def csv_rows(self):
        f, t, sdb, pf, ps, n = self._last or self.compute()
        return ['frequency_hz', 'psd_uV2_per_hz', 'asd_uV_per_sqrt_hz'], [(a, b, np.sqrt(b)) for a, b in zip(pf, ps)]


class SpikeTab(ProcTab):
    """Single Channel Spike Detection: detected spikes on the trace, average waveform ± std, ISI histogram."""
    name = 'spike_detection'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.win = _num(0.01, 10, 2, 2)
        self.nshow = _num(1, 2000, 100, 0, linear=True)
        self.isi_bin = _num(0.05, 100, 1, 2)
        self.isi_max = _num(1, 10000, 200, 0)
        for i, (lab, w) in enumerate([('Trace (s)', self.win), ('Waveforms shown', self.nshow),
                                      ('ISI bin (ms)', self.isi_bin), ('ISI max (ms)', self.isi_max)]):
            self.form.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            self.form.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.trace = pg.PlotWidget()
        self.trace.setLabel('bottom', 'time (s, now = right edge)')
        self.trace.setLabel('left', 'µV')
        self.c_trace = self.trace.plot(pen=pg.mkPen('#bdbdbd', width=1))
        self.c_peaks = pg.ScatterPlotItem(size=7, pen=None, brush='#ff5252')
        self.trace.addItem(self.c_peaks)
        self.thr = [pg.InfiniteLine(angle=0, pen=pg.mkPen(c, style=QtCore.Qt.DashLine)) for c in ('#ff5252', '#ffb74d')]
        for l in self.thr:
            self.trace.addItem(l)
        self.wave = pg.PlotWidget()
        self.wave.setLabel('bottom', 'time from peak', 'ms')
        self.wave.setLabel('left', 'µV')
        self.c_all = self.wave.plot(pen=pg.mkPen((90, 200, 255, 60), width=1), connect='finite')
        self.c_mean = self.wave.plot(pen=pg.mkPen('w', width=2))
        self.c_hi = self.wave.plot(pen=pg.mkPen('w', width=1, style=QtCore.Qt.DashLine))
        self.c_lo = self.wave.plot(pen=pg.mkPen('w', width=1, style=QtCore.Qt.DashLine))
        self.isi = pg.PlotWidget()
        self.isi.setLabel('bottom', 'inter-spike interval', 'ms')
        self.isi.setLabel('left', 'count')
        self.bars = pg.BarGraphItem(x=[], height=[], width=1, brush='#4fc3f7')
        self.isi.addItem(self.bars)
        row = QtWidgets.QSplitter()
        row.addWidget(self.wave)
        row.addWidget(self.isi)
        self.finish(self.trace)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        for p in (self.wave, self.isi):
            p.getViewBox().sigRangeChangedManually.connect(lambda *_: self.auto.setChecked(False))

    summary_plots = ('wave', 'isi')     # spikes before the playhead, or the whole recording (titled)

    def compute(self):
        p, k = self.ctx.pipe, self.k()
        w, wt = p.waveforms(k, end=p.cut)
        t = p.times(k)[:p.n_before(k, p.cut)]
        edges, counts, isi = P.isi_histogram((t - p.t0) / self.ctx.fs, float(self.isi_max.currentText()),
                                             float(self.isi_bin.currentText()))
        return w, wt, t, edges, counts, isi

    def refresh(self):
        if not self.ready():
            return
        p, k, fs = self.ctx.pipe, self.k(), self.ctx.fs
        self.trace.setLabel('bottom', 'time (s, now = right edge)' if not p.view_back
                            else 'time (s before the playhead = right edge)')
        win = float(self.win.currentText())
        y = p.view(int(win * fs))[:, k]
        tt = np.arange(-len(y), 0) / fs
        self.c_trace.setData(tt, y)
        t_all = p.times(k)
        m = (t_all >= p.vnow - len(y)) & (t_all <= p.vnow)
        t = t_all[m]
        amp = p.amplitudes(k)[m]
        self.c_peaks.setData((t - p.vnow) / fs, amp)
        lo, hi = p.threshold(k)
        sgn = -1 if p.det['polarity'] == P.POLARITIES[1] else 1
        for l, v in zip(self.thr, (lo, hi)):
            l.setVisible(bool(np.isfinite(v)))
            if np.isfinite(v):
                l.setPos(sgn * v)
        self.rng(self.trace, 'x', -win, 0)
        w, wt, tc, edges, counts, isi = self.compute()
        x = (np.arange(w.shape[1]) - p.half) / fs * 1e3
        ws = w[-int(self.nshow.currentText()):]
        if len(ws):
            self.c_all.setData(np.tile(np.r_[x, np.nan], len(ws)),
                               np.hstack([ws, np.full((len(ws), 1), np.nan)]).ravel())
            m, s = w.mean(0), w.std(0)
            self.c_mean.setData(x, m)
            self.c_hi.setData(x, m + s)
            self.c_lo.setData(x, m - s)
        else:
            for c in (self.c_all, self.c_mean, self.c_hi, self.c_lo):
                c.setData([], [])
        self.bars.setOpts(x=(edges[:-1] + edges[1:]) / 2, height=counts, width=edges[1] - edges[0])
        self.rng(self.isi, 'x', 0, edges[-1])
        dur = P.spike_durations(w) / fs * 1e3
        self.stats.setText(f'{p.labels[k]}: {len(tc)} spikes in {p.cut_s():.0f} s, '
                           f'{p.rate(k, end=p.cut):.1f} /s (last 10 s), threshold {lo:.1f}–{hi:.1f} µV (σ {p.sigma[k]:.1f}), '
                           f'median ISI {np.median(isi) if len(isi) else np.nan:.1f} ms, '
                           f'duration {np.median(dur) if len(dur) else np.nan:.2f} ms')

    def data(self):
        p, k = self.ctx.pipe, self.k()
        w, wt, t, edges, counts, isi = self.compute()
        return dict(channel_label=p.labels[k], spike_times_s=(t - p.t0) / self.ctx.fs,
                    peaks_uV=p.amplitudes(k)[:len(t)], waveforms_uV=w, waveform_times_s=(wt - p.t0) / self.ctx.fs,
                    mean_waveform_uV=w.mean(0) if len(w) else w, std_waveform_uV=w.std(0) if len(w) else w,
                    waveform_t_ms=(np.arange(w.shape[1]) - p.half) / self.ctx.fs * 1e3,
                    durations_ms=P.spike_durations(w) / self.ctx.fs * 1e3, isi_ms=isi, isi_bin_edges_ms=edges,
                    isi_counts=counts, processing=self.ctx.describe())

    def csv_rows(self):
        p, k = self.ctx.pipe, self.k()
        n = p.n_before(k, p.cut)
        t = (p.times(k)[:n] - p.t0) / self.ctx.fs
        return ['spike_time_s', 'peak_uV'], [(f'{a:.6f}', f'{b:.2f}') for a, b in zip(t, p.amplitudes(k)[:n])]


class ClusterTab(ProcTab):
    """Clustering of Spikes: K-means on (peak-to-peak, energy) of the recent waveforms."""
    name = 'spike_clustering'
    heavy = True
    summary_plots = ('feat', 'wave', 'isi')

    def __init__(self, ctx):
        super().__init__(ctx)
        self.nc = _num(2, 12, 2, 0, linear=True)
        self.nmax = _num(20, 20000, 1000, 0)
        self.pmethod = cluster_method_box()
        self.form.addWidget(QtWidgets.QLabel('Method'), 0, -2)
        self.form.addWidget(self.pmethod, 0, -1)
        for i, (lab, w) in enumerate([('Clusters', self.nc), ('Latest spikes', self.nmax)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.feat = pg.PlotWidget()
        self.feat.setLabel('bottom', 'peak-to-peak (standardised)')
        self.feat.setLabel('left', 'energy (standardised)')
        self.dots = pg.ScatterPlotItem(size=4, pen=None)
        self.feat.addItem(self.dots)
        self.wave = pg.PlotWidget()
        self.wave.setLabel('bottom', 'time from peak', 'ms')
        self.wave.setLabel('left', 'µV')
        self.wave.addLegend(offset=(-10, 10))
        self.isi = pg.PlotWidget()
        self.isi.setLabel('bottom', 'ISI', 'ms')
        self.isi.setLabel('left', 'count')
        row = QtWidgets.QSplitter()
        row.addWidget(self.wave)
        row.addWidget(self.isi)
        self.finish(self.feat)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        self.res = None

    def job(self):
        p, k, fs = self.ctx.pipe, self.k(), self.ctx.fs
        w, wt = p.waveforms(k, int(self.nmax.currentText()), end=p.cut)
        if len(w) < int(self.nc.currentText()) + 1:
            return None
        r = P.kmeans_cluster(w.astype(float), (wt - p.t0) / fs, int(self.nc.currentText()))
        r.update(waves=w, x=(np.arange(w.shape[1]) - p.half) / fs * 1e3, label=p.labels[k])
        return r

    def show(self, r):
        self.res = r
        if r is None:
            self.stats.setText('waiting for spikes…')
            return
        self.dots.setData(r['features'][:, 0], r['features'][:, 1],
                          brush=[pg.mkBrush(colour(l)) for l in r['labels']])
        self.wave.clear()
        self.wave.addLegend(offset=(-10, 10))
        self.isi.clear()
        for i, m in enumerate(r['cluster_means']):
            if m is None:
                continue
            self.wave.plot(r['x'], m, pen=pg.mkPen(colour(i), width=2), name=f'cluster {i + 1} ({r["counts"][i]})')
            isi = r['cluster_isi'][i]
            if len(isi):
                h, e = np.histogram(isi, np.arange(0, 201, 5))
                self.isi.plot(e, h, stepMode='center', pen=pg.mkPen(colour(i), width=1.5))
        self.stats.setText(f'{r["label"]}: {len(r["labels"])} spikes, {r["n_clusters"]} clusters: '
                           + ', '.join(f'{c} spikes' for c in r['counts']))

    def data(self):
        r = self.res or {}
        return dict(labels=r.get('labels', []), features=r.get('features', np.zeros((0, 2))),
                    waveforms_uV=r.get('waves', []),
                    cluster_means_uV=np.array([m for m in r.get('cluster_means', []) if m is not None]),
                    waveform_t_ms=r.get('x', []))

    def csv_rows(self):
        r = self.res
        if not r:
            return ['cluster', 'ptp_std', 'energy_std'], []
        return ['cluster', 'ptp_std', 'energy_std'], [(int(l) + 1, f'{a:.4f}', f'{b:.4f}')
                                                      for l, (a, b) in zip(r['labels'], r['features'])]


class ISIMapTab(ProcTab):
    """ISI distribution over time: one ISI histogram per window, as a heat map."""
    name = 'isi_heatmap'
    summary_plots = ('plot',)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.window = _num(0.1, 3600, 10, 1)
        self.range = _num(1, 10000, 200, 0)
        self.bin = _num(0.05, 1000, 10, 2)
        for i, (lab, w) in enumerate([('Window (s)', self.window), ('ISI range (ms)', self.range),
                                      ('Bin (ms)', self.bin)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'time since processing started', 's')
        self.plot.setLabel('left', 'ISI', 'ms')
        self.img = pg.ImageItem()
        self.img.setColorMap(pg.colormap.get('CET-L1'))
        self.plot.addItem(self.img)
        self.finish(self.plot)
        self._last = None

    def compute(self):
        p, k = self.ctx.pipe, self.k()
        t = (p.times(k)[:p.n_before(k, p.cut)] - p.t0) / self.ctx.fs
        return P.isi_over_time(t, float(self.window.currentText()), float(self.range.currentText()),
                               float(self.bin.currentText()), t_end_s=p.cut_s())

    def refresh(self):
        if not self.ready():
            return
        c, bins, mat, norm = self._last = self.compute()
        win = float(self.window.currentText())
        if len(c):
            self.img.setImage(norm, autoLevels=False, levels=(0, 1))
            self.img.setRect(QtCore.QRectF(0, 0, len(c) * win, bins[-1]))
            self.rng(self.plot, 'x', 0, len(c) * win)
            self.rng(self.plot, 'y', 0, bins[-1])
        p, k = self.ctx.pipe, self.k()
        self.stats.setText(f'{p.labels[k]}: {len(c)} windows of {win:g} s; brightness = ISI count / maximum')

    def data(self):
        c, bins, mat, norm = self._last or self.compute()
        return dict(window_centres_s=c, isi_bin_edges_ms=bins, isi_counts=mat, isi_normalised=norm)

    def csv_rows(self):
        c, bins, mat, _ = self._last or self.compute()
        return ['window_centre_s'] + [f'{a:g}-{b:g} ms' for a, b in zip(bins[:-1], bins[1:])], \
            [[f'{t:.2f}'] + [int(v) for v in row] for t, row in zip(c, mat)]


class RasterTab(ProcTab):
    """Multi-Channel Spike Raster with the firing rate of every channel."""
    name = 'spike_raster'

    def __init__(self, ctx):
        super().__init__(ctx)
        self.win = _num(0.1, 3600, 10, 1)
        self.form.addWidget(QtWidgets.QLabel('Window (s)'), 0, 0)
        self.form.addWidget(self.win, 0, 1)
        self.raster = pg.PlotWidget()
        self.raster.setLabel('bottom', 'time (s, now = right edge)')
        self.dots = pg.ScatterPlotItem(size=5, pen=None, brush='#e0e0e0', symbol='s')
        self.raster.addItem(self.dots)
        self.rates = pg.PlotWidget()
        self.rates.setLabel('bottom', 'channel (electrode order)')
        self.rates.setLabel('left', 'rate (spikes/s)')
        self.bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush='#81c784')
        self.rates.addItem(self.bars)
        self.finish(self.raster, self.rates)
        self.lay.setStretch(1, 3)

    def refresh(self):
        if not self.ready():
            return
        p, fs = self.ctx.pipe, self.ctx.fs
        self.raster.setLabel('bottom', 'time (s, now = right edge)' if not p.view_back
                             else 'time (s before the playhead = right edge)')
        win = float(self.win.currentText())
        xs, ys, rates = [], [], []
        span = min(win, max((p.vnow - p.t0) / fs, 1e-9))
        for k in range(p.nout):
            t = p.times(k)
            t = t[(t > p.vnow - win * fs) & (t <= p.vnow)]
            xs.append((t - p.vnow) / fs)
            ys.append(np.full(len(t), k))
            rates.append(len(t) / span)
        self.dots.setData(np.concatenate(xs), np.concatenate(ys))
        self.raster.getAxis('left').setTicks([[(k, p.labels[k]) for k in range(0, p.nout, 1 if p.nout <= 16 else 2)]])
        self.rng(self.raster, 'x', -win, 0)
        self.rng(self.raster, 'y', -0.5, p.nout - 0.5)
        self.bars.setOpts(x=np.arange(p.nout), height=rates)
        self.rates.getAxis('bottom').setTicks([[(k, p.labels[k].split('−')[0]) for k in range(0, p.nout, 2 if p.nout <= 16 else 4)]])
        self.stats.setText(f'{p.nout} channels, mean rate {np.mean(rates):.1f} /s over the last {span:.0f} s')

    def data(self):
        p = self.ctx.pipe
        times = np.empty(p.nout, object)
        for k in range(p.nout):
            times[k] = (p.times(k) - p.t0) / self.ctx.fs
        return dict(channel_labels=np.array(p.labels, object), spike_times_s=times)

    def csv_rows(self):
        p = self.ctx.pipe
        return ['channel', 'spike_time_s'], [(p.labels[k], f'{(t - p.t0) / self.ctx.fs:.6f}')
                                             for k in range(p.nout) for t in p.times(k)]


class CorrelationTab(ProcTab):
    """Spatial Spike Correlation: peak normalised cross-correlation of every pair vs electrode distance."""
    name = 'spatial_correlation'
    heavy = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.win = _num(1, 3600, 60, 0)
        self.bin = _num(0.05, 100, 1, 2)
        for i, (lab, w) in enumerate([('Last (s)', self.win), ('Bin (ms)', self.bin)]):
            self.form.addWidget(QtWidgets.QLabel(lab), 0, 2 * i)
            self.form.addWidget(w, 0, 2 * i + 1)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'electrode distance', 'mm')
        self.plot.setLabel('left', 'peak cross-correlation (normalised)')
        self.dots = pg.ScatterPlotItem(size=7, pen=None)
        self.plot.addItem(self.dots)
        self.fit = self.plot.plot(pen=pg.mkPen('#ff5252', width=2))
        self.finish(self.plot)
        self.res = None

    def job(self):
        p = self.ctx.pipe
        win = float(self.win.currentText())
        t_to = p.vnow
        t_from = max(p.t0, t_to - int(win * self.ctx.fs))
        sm = p.spike_ms(t_from, t_to)
        a, b = (t_from - p.t0) / self.ctx.fs * 1e3, (t_to - p.t0) / self.ctx.fs * 1e3
        return P.spatial_correlation(sm, p.order, p.positions_mm(), a, b, float(self.bin.currentText()))

    def show(self, r):
        self.res = r
        if r is None or not len(r['distances']):
            self.stats.setText('needs at least 2 channels with spikes')
            return
        dmax = r['distances'].max()
        self.dots.setData(r['distances'], r['correlations'],
                          brush=[pg.mkBrush(scale_colour(d, dmax)) for d in r['distances']])
        if np.isfinite(r['slope']):
            x = np.array([r['distances'].min(), dmax])
            self.fit.setData(x, r['slope'] * x + r['intercept'])
        if not np.isfinite(r['p']):
            trend = 'no variation to fit'
        elif r['p'] < 0.05 and r['slope'] < 0:
            trend = 'falls with distance, as expected for neural signals'
        elif r['p'] < 0.05:
            trend = 'rises with distance (not neural-like)'
        else:
            trend = 'no significant trend with distance (common noise, or too few spikes)'
        self.stats.setText(f'{len(r["pairs"])} pairs: slope {r["slope"]:.4f} /mm, r = {r["r"]:.2f}, '
                           f'p = {r["p"]:.2g}: correlation {trend}.')

    def data(self):
        r = self.res or {}
        return {k: r.get(k, []) for k in ('distances', 'correlations', 'pairs', 'slope', 'intercept', 'r', 'p')}

    def csv_rows(self):
        r = self.res
        if not r:
            return ['pair', 'distance_mm', 'correlation'], []
        return ['pair', 'distance_mm', 'correlation'], [(n, f'{d:.4f}', f'{c:.5f}') for n, d, c in
                                                       zip(r['pairs'], r['distances'], r['correlations'])]


class PropagationTab(ProcTab):
    """Propagation: rolling propagation index per pair (coloured by distance) and the forward/reverse
    directionality counts against distance."""
    name = 'propagation'
    heavy = True
    summary_plots = ('pi', 'pid')      # the directionality plot is always the PI window before the playhead

    def __init__(self, ctx):
        super().__init__(ctx)
        self.window = _num(1, 3600, 60, 0)
        self.step = _num(0.5, 3600, 10, 1)
        self.delay = _spin(1, 100, 30, 1, 0, ' ms')
        self.minsp = _spin(1, 1000, 10, 1, 0)
        self.mode = _combo(['Mean per distance', 'Every pair'])
        self.dir_delay = _spin(1, 50, 7, 1, 0, ' ms')
        self.pmethod = prop_method_box()
        self.form.addWidget(QtWidgets.QLabel('Method'), 0, -2)
        self.form.addWidget(self.pmethod, 0, -1)
        for i, (lab, w) in enumerate([('PI window (s)', self.window), ('PI step (s)', self.step),
                                      ('PI max delay', self.delay), ('PI min spike pairs', self.minsp),
                                      ('Show', self.mode), ('Directionality delay', self.dir_delay)]):
            self.form.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            self.form.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.pi = pg.PlotWidget()
        self.pi.setLabel('bottom', 'window start (s since processing started)')
        self.pi.setLabel('left', 'propagation index')
        self.pi.addLegend(offset=(-10, 10))
        self.dir = pg.PlotWidget()
        self.dir.setLabel('bottom', 'electrode distance', 'mm')
        self.dir.setLabel('left', 'spike pairs')
        self.dir.addLegend(offset=(-10, 10))
        self.c_fwd = self.dir.plot(pen=pg.mkPen('#4fc3f7', width=2), symbol='o', symbolSize=5, name='forward')
        self.c_rev = self.dir.plot(pen=pg.mkPen('#ff8a65', width=2), symbol='o', symbolSize=5, name='reverse')
        self.pid = pg.PlotWidget()
        self.pid.setLabel('bottom', 'electrode distance', 'mm')
        self.pid.setLabel('left', 'PI (mean over windows)')
        self.pid_dots = pg.ScatterPlotItem(size=5, pen=None, brush=(200, 200, 200, 120))
        self.pid.addItem(self.pid_dots)
        self.pid_mean = self.pid.plot(pen=pg.mkPen('#ff5252', width=2), symbol='o', symbolSize=6,
                                      symbolBrush='#ff5252')
        self.finish(self.pi)
        row = QtWidgets.QSplitter()
        row.addWidget(self.pid)
        row.addWidget(self.dir)
        self.lay.insertWidget(self.lay.count() - 1, row, 1)
        for p in (self.pid, self.dir):
            p.getViewBox().sigRangeChangedManually.connect(lambda *_: self.auto.setChecked(False))
        self.roller = P.RollingPI()
        self.res = None

    def job(self):
        p = self.ctx.pipe
        sm = p.spike_ms()
        pos = p.positions_mm()
        pi = self.roller.update(sm, p.order, pos, p.elapsed_s() * 1e3, float(self.window.currentText()),
                                float(self.step.currentText()), self.delay.value(), int(self.minsp.value()),
                                p.version)
        win = float(self.window.currentText())
        keep = pi['starts_s'] + win <= p.cut_s() + 1e-9      # finished windows stay cached; show those before the cut
        if len(keep) and not keep.all():
            pi = dict(pi, starts_s=pi['starts_s'][keep], pi={pr: v[keep[:len(v)]] for pr, v in pi['pi'].items()})
        recent = p.spike_ms(max(p.t0, p.vnow - int(win * self.ctx.fs)), p.vnow)
        part = None
        if not len(pi['starts_s']) and p.cut_s() > 0:    # no complete window yet: one provisional from 0 to the cut
            part = P.partial_pi(sm, p.order, p.cut_s() * 1e3, self.delay.value(), int(self.minsp.value()))
        return dict(pi=pi, dir=P.directionality(recent, p.order, pos, self.dir_delay.value()), partial=part,
                    partial_s=p.cut_s(), win=win)

    def show(self, r):
        self.res = r
        if r is None:
            return
        pi, d = r['pi'], r['dir']
        self.pi.clear()
        dists = sorted(set(pi['distances'].values()))
        dmax = max(dists) if dists else 1.0
        few = len(dists) <= 8
        if few:
            self.pi.addLegend(offset=(-10, 10))
        x = pi['starts_s']
        pd, pv = [], []
        if len(x):
            for dd in dists:
                rows = [pi['pi'][pr] for pr in pi['pairs'] if pi['distances'][pr] == dd and len(pi['pi'][pr])]
                if not rows:
                    continue
                col = scale_colour(dd, dmax)
                mat = np.vstack(rows)
                with _quiet():
                    m = np.nanmean(mat, 0)
                    pd += [dd] * len(rows)
                    pv += list(np.nanmean(mat, 1))
                if self.mode.currentIndex() == 0:
                    self.pi.plot(x, m, pen=pg.mkPen(col, width=2), symbol='o', symbolSize=4, symbolBrush=col,
                                 name=f'{dd:.2f} mm' if few else None, connect='finite')
                else:
                    for row in rows:
                        self.pi.plot(x, row, pen=pg.mkPen(col, width=1), connect='finite')
            self.rng(self.pi, 'y', 0, 1.05)
        part = r.get('partial')
        if not len(x) and part:      # hollow points at x = 0: the provisional window 0 .. cut
            for dd in dists:
                vals = [part[pr] for pr in pi['pairs'] if pi['distances'][pr] == dd]
                col = scale_colour(dd, dmax)
                pd += [dd] * len(vals)
                pv += vals
                with _quiet():
                    ys = [np.nanmean(vals)] if self.mode.currentIndex() == 0 and vals else vals
                ys = [v for v in ys if np.isfinite(v)]
                if ys:
                    self.pi.plot([0.0] * len(ys), ys, pen=None, symbol='o', symbolSize=8, symbolBrush=None,
                                 symbolPen=pg.mkPen(col, width=1.5),
                                 name=f'{dd:.2f} mm' if few and self.mode.currentIndex() == 0 else None)
            self.rng(self.pi, 'y', 0, 1.05)
        note = (f'partial window: {r["partial_s"]:.0f} s of {r["win"]:g} s, not comparable'
                if not len(x) and part else None)
        partial_title(self.ctx, self.pi, note)
        partial_title(self.ctx, self.pid, note)
        pd, pv = np.asarray(pd), np.asarray(pv)
        ok = np.isfinite(pv)
        self.pid_dots.setData(pd[ok], pv[ok], brush=None if note else (200, 200, 200, 120),
                              pen=pg.mkPen((200, 200, 200), width=1) if note else None)
        self.pid_mean.setSymbolBrush(None if note else '#ff5252')
        if ok.any():
            ud = np.unique(pd[ok])
            self.pid_mean.setData(ud, [pv[ok][pd[ok] == u].mean() for u in ud])
        else:
            self.pid_mean.setData([], [])
        self.c_fwd.setData(d['distances'], d['forward'])
        self.c_rev.setData(d['distances'], d['reverse'])
        need = float(self.window.currentText())
        msg = (f'{len(x)} windows, {len(pi["pairs"])} pairs; colour dark → yellow = near → far. PI near 0 = '
               f'zero-lag / symmetric (common noise); PI rising with distance = propagation (neural).') if len(x) else \
            f'first PI value after {need:g} s of spikes ({self.ctx.pipe.cut_s():.0f} s so far)' + (
                '; hollow points: partial window from 0 s, not comparable with complete windows' if note else '')
        self.stats.setText(msg)

    def data(self):
        r = self.res
        if not r:
            return {}
        pi = r['pi']
        names = np.array([f'A-{a:03d}/A-{b:03d}' for a, b in pi['pairs']], object)
        mat = np.array([pi['pi'][pr] for pr in pi['pairs']]) if pi['pairs'] else np.zeros((0, 0))
        return dict(window_starts_s=pi['starts_s'], pair_names=names, pi=mat,
                    pair_distance_mm=np.array([pi['distances'][pr] for pr in pi['pairs']]),
                    directionality_distance_mm=r['dir']['distances'], forward=r['dir']['forward'],
                    reverse=r['dir']['reverse'])

    def csv_rows(self):
        r = self.res
        if not r:
            return ['pair', 'distance_mm'], []
        pi = r['pi']
        return ['pair', 'distance_mm'] + [f'{s:g} s' for s in pi['starts_s']], \
            [[f'A-{a:03d}/A-{b:03d}', pi['distances'][(a, b)]] + [f'{v:.4f}' for v in pi['pi'][(a, b)]]
             for a, b in pi['pairs']]


class _quiet:
    """Silences numpy's 'mean of empty slice' warning for all-NaN columns."""

    def __enter__(self):
        import warnings
        self.w = warnings.catch_warnings()
        self.w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *a):
        self.w.__exit__(*a)


# ---------- window ----------
class ProcessingWindow(QtWidgets.QMainWindow):
    def __init__(self, main):
        super().__init__(main)
        self.setWindowFlag(QtCore.Qt.Window)
        self.setWindowTitle('Data Processing — online')
        self.resize(1360, 900)
        self.main = main
        self.pipe = None
        self.live = True                # Online (the main window's stream) or Offline (a loaded recording)
        self.long = False               # Long recording: the file is streamed through the online processing
        self.nc_pool = ThreadPoolExecutor(1)     # Long recording: Neural Check of each finished minute
        self.stream_timer = QtCore.QTimer(self, interval=0, timeout=self._stream_step)
        self.nc_acc = None
        self.go_timer = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._long_goto)   # Long recording playhead
        self.rf = None                  # the recording opened in Offline mode
        self.nch = self.fs = None
        self.channel = 0  # Intan channel of the analysis channel (used for export file names)
        self.pool = ThreadPoolExecutor(1)
        self.future = None
        self._build()
        self.timer = QtCore.QTimer(self, interval=400, timeout=self.refresh)
        self.htimer = QtCore.QTimer(self, interval=2000, timeout=self.refresh_heavy)
        self.apply_timer = QtCore.QTimer(self, singleShot=True, interval=300, timeout=self.apply)

    @property
    def folder(self):
        return self.main.folder

    @property
    def det(self):  # Tab.ready() in panels.py
        return self.pipe

    # ----- UI -----
    def _build(self):
        side = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(4, 4, 4, 4)

        g = QtWidgets.QGroupBox('0  Source')
        f = QtWidgets.QGridLayout(g)
        self.mode = _combo(['Online (live stream)', 'Offline (recording file)', 'Long recording (streamed from file)'])
        self.mode.setToolTip('Online: the signal of the main window, processed as it arrives.\n'
                             'Offline: open a recording and process it as a whole, like the Neural GUI\n'
                             '(memory grows with the length: for a few minutes).\n'
                             'Long recording: the file is read in short chunks and processed exactly as online\n'
                             '(causal filter, σ over the last seconds); memory stays the same for any length.')
        f.addWidget(QtWidgets.QLabel('Mode'), 0, 0)
        f.addWidget(self.mode, 0, 1)
        self.src_on = QtWidgets.QWidget()
        a = QtWidgets.QGridLayout(self.src_on)
        a.setContentsMargins(0, 0, 0, 0)
        self.hist = _spin(5, 600, 30, 5, 0, ' s')
        self.hist.setToolTip('Seconds of filtered / referenced signal kept for the notebook tabs (memory: about\n'
                             '1.2 MB per second at 32 channels and 20 kHz, twice). Changing it restarts the spike history.')
        a.addWidget(QtWidgets.QLabel('History kept'), 0, 0)
        a.addWidget(self.hist, 0, 1)
        f.addWidget(self.src_on, 1, 0, 1, 2)
        self.src_off = QtWidgets.QWidget()
        o = QtWidgets.QGridLayout(self.src_off)
        o.setContentsMargins(0, 0, 0, 0)
        b_open = QtWidgets.QPushButton('Open recording…')
        b_open.clicked.connect(self.open_recording)
        self.file_lbl = QtWidgets.QLabel('no file')
        self.file_lbl.setWordWrap(True)
        self.file_lbl.setStyleSheet('color: gray')
        self.o_start = _spin(0, 1e6, 0, 10, 1, ' s')
        self.o_dur = _spin(1, 1e6, 60, 10, 1, ' s')
        self.o_dur.setToolTip('Seconds to process from Start. Memory: about 5 MB per second at 32 channels and 20 kHz.')
        b_run = QtWidgets.QPushButton('Run')
        b_run.clicked.connect(self.run_offline)
        o.addWidget(b_open, 0, 0, 1, 2)
        o.addWidget(self.file_lbl, 1, 0, 1, 2)
        o.addWidget(QtWidgets.QLabel('Start'), 2, 0)
        o.addWidget(self.o_start, 2, 1)
        o.addWidget(QtWidgets.QLabel('Duration'), 3, 0)
        o.addWidget(self.o_dur, 3, 1)
        b_stop = QtWidgets.QPushButton('Stop')
        b_stop.setToolTip('Long recording: stop reading the file (the results so far stay)')
        b_stop.clicked.connect(self._stop_stream)
        self.b_stop = b_stop
        self.long_lbl = QtWidgets.QLabel()
        self.long_lbl.setWordWrap(True)
        self.long_lbl.setStyleSheet('color: gray')
        o.addWidget(b_run, 5, 0, 1, 2)
        o.addWidget(b_stop, 7, 0, 1, 2)
        o.addWidget(self.long_lbl, 8, 0, 1, 2)
        b_pdf = QtWidgets.QPushButton('Export all plots (PDF)…')
        b_pdf.setToolTip('Every tab of the processed recording as a vector PDF, one page per tab; you choose where to save it')
        b_pdf.clicked.connect(self.export_pdf)
        o.addWidget(b_pdf, 6, 0, 1, 2)
        f.addWidget(self.src_off, 2, 0, 1, 2)    # row 2: Long recording shows it under 'History kept'
        self.src_off.setVisible(False)
        sl.addWidget(g)

        g = QtWidgets.QGroupBox('1  Filter')
        f = QtWidgets.QGridLayout(g)
        self.f_kind = _combo(P.FILTERS, P.FILTERS[3])
        self.f_lo = _spin(0.1, 10000, 300, 10, 1, ' Hz')
        self.f_hi = _spin(1, 15000, 3000, 100, 0, ' Hz')
        self.f_order = _combo([1, 2, 3, 4, 5, 6, 8], 4)
        rows = [('Type', self.f_kind), ('Low cut', self.f_lo), ('High cut', self.f_hi), ('Order', self.f_order)]
        for i, (lab, w) in enumerate(rows):
            f.addWidget(QtWidgets.QLabel(lab), i, 0)
            f.addWidget(w, i, 1)
        self.a_db = _spin(0.5, 40, 6, 0.5, 1, ' dB')
        self.a_db.setToolTip('A frequency is "signal" when its PSD is this far above the median PSD')
        self.a_minlo = _spin(0, 1000, 5, 1, 0, ' Hz')
        self.a_minbw = _spin(1, 5000, 50, 10, 0, ' Hz')
        self.a_line = _combo(['50', '60'], '50')
        self.a_harm = _combo([1, 2, 3, 4, 6, 8, 10], 4)
        self.a_q = _spin(0.5, 100, 3, 0.5, 1)
        self.a_learn = QtWidgets.QPushButton('Learn from last 10 s')
        self.a_learn.clicked.connect(self.learn_auto)
        self.a_box = QtWidgets.QWidget()
        af = QtWidgets.QGridLayout(self.a_box)
        af.setContentsMargins(0, 0, 0, 0)
        for i, (lab, w) in enumerate([('Above noise', self.a_db), ('Min low cut', self.a_minlo),
                                      ('Min bandwidth', self.a_minbw), ('Mains (Hz)', self.a_line),
                                      ('Harmonics', self.a_harm), ('Notch Q', self.a_q)]):
            af.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            af.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.a_fb = QtWidgets.QCheckBox('No band: use band-pass above')
        self.a_fb.setChecked(True)
        self.a_fb.setToolTip('The Neural GUI leaves such channels unfiltered (untick for that)')
        self.a_fb.toggled.connect(self.changed)
        af.addWidget(self.a_fb, 3, 0, 1, 4)
        af.addWidget(self.a_learn, 5, 0, 1, 4)
        self.a_status = QtWidgets.QLabel()
        self.a_status.setWordWrap(True)
        self.a_status.setStyleSheet('color: gray')
        af.addWidget(self.a_status, 6, 0, 1, 4)
        f.addWidget(self.a_box, 4, 0, 1, 2)
        self.n_hz = _combo(['50', '60'], '50')
        self.n_harm = _combo([1, 2, 3, 4, 5, 6], 1)
        self.n_q = _spin(1, 200, 30, 5, 0)
        self.fir_n = _combo([1, 2, 3, 4, 6, 8, 12], 4)
        self.n_box = QtWidgets.QWidget()
        nf = QtWidgets.QGridLayout(self.n_box)
        nf.setContentsMargins(0, 0, 0, 0)
        for i, (lab, w) in enumerate([('Notch (Hz)', self.n_hz), ('Harmonics', self.n_harm), ('Notch Q', self.n_q),
                                      ('FIR order n', self.fir_n)]):
            nf.addWidget(QtWidgets.QLabel(lab), i // 2, 2 * (i % 2))
            nf.addWidget(w, i // 2, 2 * (i % 2) + 1)
        f.addWidget(self.n_box, 6, 0, 1, 2)
        note = QtWidgets.QLabel('Causal in every mode, as online. The Neural GUI filters offline with zero phase.')
        note.setWordWrap(True)
        note.setStyleSheet('color: gray')
        f.addWidget(note, 5, 0, 1, 2)
        sl.addWidget(g)

        g = QtWidgets.QGroupBox('2  Referencing')
        f = QtWidgets.QGridLayout(g)
        self.ref = _combo(P.REFERENCES)
        f.addWidget(self.ref, 0, 0, 1, 2)
        self.map_lbl = QtWidgets.QLabel('map: linear')
        btn = QtWidgets.QPushButton('Electrode map…')
        btn.setToolTip('CSV with the Intan channel of electrode 1, 2, … (as the Neural GUI\'s map_linear.csv)')
        btn.clicked.connect(self.load_map)
        f.addWidget(btn, 1, 0)
        f.addWidget(self.map_lbl, 1, 1)
        self.ref_el = _spin(1, 64, 1, 1, 0)
        self.ref_el.setToolTip('Electrode (1 = first selected) subtracted from all channels for "Single channel"')
        f.addWidget(QtWidgets.QLabel('Reference electrode'), 6, 0)
        f.addWidget(self.ref_el, 6, 1)
        self.c2c = _spin(0.01, 100, 4.5, 0.1, 2, ' mm')
        self.c2c.setToolTip('First-to-last electrode distance (Neural GUI c2c_mm); spacing = c2c / (electrodes − 1)')
        f.addWidget(QtWidgets.QLabel('Electrode span'), 2, 0)
        f.addWidget(self.c2c, 2, 1)
        self.chlist = QtWidgets.QListWidget()
        self.chlist.setMaximumHeight(150)
        f.addWidget(QtWidgets.QLabel('Channels (electrode order)'), 3, 0, 1, 2)
        f.addWidget(self.chlist, 4, 0, 1, 2)
        b_all, b_none = QtWidgets.QPushButton('All'), QtWidgets.QPushButton('None')
        b_all.clicked.connect(lambda: self._check_all(True))
        b_none.clicked.connect(lambda: self._check_all(False))
        f.addWidget(b_all, 5, 0)
        f.addWidget(b_none, 5, 1)
        sl.addWidget(g)

        g = QtWidgets.QGroupBox('3  Spike detection')
        f = QtWidgets.QGridLayout(g)
        self.d_h = _spin(0.5, 50, 4.0, 0.1, 1, ' σ')
        self.d_max = _spin(1, 200, 10.0, 0.5, 1, ' σ')
        self.d_dist = _spin(0.1, 200, 1.5, 0.1, 1, ' ms')
        self.d_width = _spin(0.05, 5, 0.5, 0.05, 2, ' ms')
        self.d_prom = _spin(0, 20, 1.0, 0.1, 1, ' σ')
        self.d_pol = _combo(P.POLARITIES)
        self.d_sig = _combo(P.SIGMAS)
        self.d_sigs = _spin(1, 10, 5, 1, 0, ' s')
        self.d_wf = _spin(0.5, 10, 2, 0.5, 1, ' ms')
        self.d_method = _combo(P.DETECTORS)
        self.d_cap = _spin(0.1, 20, 0.5, 0.1, 1, ' σ')
        self.d_capd = _spin(0.1, 50, 1.0, 0.1, 1, ' ms')
        self.d_art = _spin(0, 100000, 300, 50, 0, ' µV')
        self.d_art.setToolTip('Notebook detector: samples beyond this are ignored (artefacts); 0 = no limit')
        self.d_pcd = _spin(0.3, 0.99, 0.48, 0.01, 2)
        self.d_pcd.setToolTip('Propagation coherence: 1 = identical waveform on every electrode with the travel delays, '
                              '≈ 1/N for noise. No σ. 0.48 with a 2 ms window and 0.6 m/s gave at most 0.1 false '
                              'detections/s on the cut nerve of R11 and R53 (semi-synthetic report, online setting; '
                              '8 electrodes over 4.5 mm, 300–3000 Hz, median reference). The app used 0.6 with a 1 ms '
                              'window and 1 m/s before. Electrodes must be in map order along the nerve.')
        self.d_pcdw = _spin(0.25, 5, 2.0, 0.25, 2, ' ms')
        self.d_pcdw.setToolTip('Length of the window the coherence is measured over. The next detection comes at least '
                               'one window (and 2 ms) later, so one spike is not counted twice. A new window needs a '
                               'new threshold.')
        self.d_pcdv = _spin(0.2, 50, 0.6, 0.1, 1, ' m/s')
        self.d_pcdv.setToolTip('Slowest travel speed searched (propagation coherence and the map methods; maps: '
                               'slowness up to 1 / this, rows 0.01 s/m apart); the speed uses the electrode span above')
        # map methods of the velocity report (mapdet.py); thresholds are robust z of each piece's map
        ztip = ('Robust z of the map: (value − median) / (1.4826 × MAD) of the same piece. The default gave at most '
                '0.1 false detections/s on the cut nerve of R11 and R53 (semi-synthetic report, online setting; '
                '8 electrodes over 4.5 mm, 300–3000 Hz, median reference). Another window needs a new threshold.')
        self.d_xcw = _spin(1, 100, 10.0, 1, 1, ' ms')
        self.d_xcw.setToolTip('Cross-correlation window (1 ms steps); every electrode pair is correlated in it')
        self.d_xct = _spin(1, 500, 6.75, 0.05, 2, ' z')
        self.d_xct.setToolTip(ztip)
        self.d_gcw = _spin(1, 100, 20.0, 1, 1, ' ms')
        self.d_gcw.setToolTip('GCC-PHAT window (1 ms steps, Hann). As the report\'s code, GCC-PHAT first applies its '
                              'own causal 300–5000 Hz filter to each piece.')
        self.d_gct = _spin(1, 500, 7.01, 0.05, 2, ' z')
        self.d_gct.setToolTip(ztip)
        self.d_gcz = _spin(0, 2, 0.15, 0.05, 2, ' ms')
        self.d_gcz.setToolTip('Lags shorter than this are tapered to 0 (cosine). The report\'s code default, 0.3 ms, '
                              'would remove every speed above 2 m/s between neighbouring electrodes of a 4.5 mm cuff.')
        self.d_bfb = _spin(0.05, 10, 0.5, 0.05, 2, ' ms')
        self.d_bfb.setToolTip('Beamforming: the delay-and-sum signal is averaged in bins of this length')
        self.d_bfs = _spin(0, 10, 0.5, 0.05, 2, ' ms')
        self.d_bfs.setToolTip('Beamforming: Gaussian smoothing (SD) of the energy over time')
        self.d_bft = _spin(1, 5000, 27.1, 0.1, 1, ' z')
        self.d_bft.setToolTip(ztip)
        self.d_msep = _spin(0.5, 50, 4.0, 0.5, 1, ' ms')
        self.d_msep.setToolTip('Map methods: at most one detection in this time, over all speeds (the velocity '
                               'report uses 10 ms)')
        self.d_mpiece = _spin(1, 30, 5.0, 1, 0, ' s')
        self.d_mpiece.setToolTip('Map methods: the signal is analysed in pieces of this length (plus 0.2 s on each '
                                 'side); each map is rescaled within its piece. Online, detections appear one piece '
                                 'later. Each piece is computed in the background.')
        rows = [('Method', self.d_method), ('Threshold', self.d_h), ('Maximum', self.d_max), ('Min distance', self.d_dist),
                ('Min width', self.d_width), ('Prominence', self.d_prom), ('Polarity', self.d_pol),
                ('σ', self.d_sig), ('σ over last', self.d_sigs), ('Waveform window', self.d_wf),
                ('CAP threshold', self.d_cap), ('CAP min distance', self.d_capd), ('Artefact limit', self.d_art),
                ('Coherence threshold', self.d_pcd), ('Coherence window', self.d_pcdw), ('Slowest speed', self.d_pcdv),
                ('Correlation window', self.d_xcw), ('Map threshold', self.d_xct),
                ('GCC-PHAT window', self.d_gcw), ('Map threshold', self.d_gct), ('Zero-lag taper', self.d_gcz),
                ('Beam bin', self.d_bfb), ('Beam smoothing', self.d_bfs), ('Map threshold', self.d_bft),
                ('Min time between', self.d_msep), ('Piece length', self.d_mpiece)]
        self.d_rows = []
        for i, (lab, w) in enumerate(rows):
            lb = QtWidgets.QLabel(lab)
            f.addWidget(lb, i, 0)
            f.addWidget(w, i, 1)
            self.d_rows.append((lb, w))
        reset = QtWidgets.QPushButton('Clear spikes')
        reset.clicked.connect(lambda: (self.pipe.reset_spikes(), self.refresh()) if self.pipe else None)
        f.addWidget(reset, len(rows), 0, 1, 2)
        sl.addWidget(g)
        sl.addStretch(1)
        self.d_max.setToolTip('Peaks above this are treated as artefacts and ignored')

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        for cb in side.findChildren(QtWidgets.QComboBox):   # drop-downs may shrink to the panel instead of their text
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
        self.left_scroll, self.left_side = scroll, side
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel('Channel'))
        self.cb_chan = QtWidgets.QComboBox(minimumWidth=160)
        self.cb_chan.currentIndexChanged.connect(lambda _: self.refresh(force_heavy=True))
        top.addWidget(self.cb_chan)
        self.lbl_state = QtWidgets.QLabel()
        self.lbl_state.setStyleSheet('color: gray')
        self.lbl_state.setWordWrap(True)      # a long one-line status would set the minimum width of the whole right side
        top.addWidget(self.lbl_state, 1)
        rl.addLayout(top)
        self.tabs = QtWidgets.QTabWidget()
        self.panels = [SignalTab(self), SpectrogramTab(self), SpikeTab(self), ClusterTab(self), ISIMapTab(self), RasterTab(self),
                       CorrelationTab(self), PropagationTab(self)]
        for pnl, title in zip(self.panels, ['Signal', 'Spectrogram', 'Spike Detection', 'Clustering', 'ISI Heatmap',
                                            'Spike Raster', 'Spatial Correlation', 'Propagation']):
            self.tabs.addTab(pnl, title)
        from .proc_tabs2 import NOTEBOOK_TABS  # imported here: proc_tabs2 imports this module
        for cls, title in NOTEBOOK_TABS:
            pnl = cls(self)
            self.panels.append(pnl)
            self.tabs.addTab(pnl, title)
        for pw in self.tabs.findChildren(pg.PlotWidget):    # plots zoom by themselves: let them shrink with the window
            pw.setMinimumSize(60, 40)                       # (they keep their axes and labels at any size)
            for ax in ('left', 'bottom'):
                if pw.getAxis(ax).labelUnits in ('', 'min'):  # no units: SI scaling only printed "(x0.001)";
                    pw.getAxis(ax).enableAutoSIPrefix(False)    # minutes would become "mmin
        for tw in self.tabs.findChildren(QtWidgets.QTableWidget):
            tw.setMinimumHeight(40)
        self.tabs.currentChanged.connect(lambda _: self.refresh(force_heavy=True))
        # the tab bar is replaced by a centred drop-down (14 tab titles never fit in a row)
        self.tabs.tabBar().hide()
        self.cb_tab = QtWidgets.QComboBox()
        self.cb_tab.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        names = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        # Neural GUI page + notebook page of the same analysis share one entry; their Method box picks the page
        self.groups = [[names.index('Clustering'), names.index('Clustering: K-means, GMM or HDBSCAN')],
                       [names.index('Propagation'), names.index('Propagation: peak vs zero lag')]]
        for i, nm in enumerate(names):
            if i not in [g[1] for g in self.groups]:
                self.cb_tab.addItem(nm, i)
        for g in self.groups:
            for j, i in enumerate(g):
                self.panels[i].pmethod.setCurrentIndex(j)
                self.panels[i].pmethod.currentIndexChanged.connect(lambda m, g=g, j=j: self._group_method(g, j, m))
        self.cb_tab.setMinimumWidth(200)
        self.cb_tab.setToolTip('Choose the analysis shown below')
        self.cb_tab.currentIndexChanged.connect(lambda j: self.tabs.setCurrentIndex(self.cb_tab.itemData(j)))
        def _sync_tab_combo(i):
            j = self.cb_tab.findData(i)
            for g in self.groups:
                if j < 0 and i in g:                    # the entry now opens the method last shown
                    j = next(k for k in range(self.cb_tab.count()) if self.cb_tab.itemData(k) in g)
                    self.cb_tab.setItemData(j, i)
            self.cb_tab.blockSignals(True)
            self.cb_tab.setCurrentIndex(j)
            self.cb_tab.blockSignals(False)
        self.tabs.currentChanged.connect(_sync_tab_combo)
        pick = QtWidgets.QHBoxLayout()
        pick.addStretch(1)
        pick.addWidget(QtWidgets.QLabel('Analysis'))
        pick.addWidget(self.cb_tab)
        pick.addStretch(1)
        rl.addLayout(pick)
        # Long recording: which part of the file the analysis shown below uses (not every tab sees the whole file)
        self.scope_lbl = QtWidgets.QLabel()
        self.scope_lbl.setWordWrap(True)
        self.scope_lbl.setStyleSheet('color: #b26a00; font-weight: bold')
        self.scope_lbl.setVisible(False)
        rl.addWidget(self.scope_lbl)
        rl.addWidget(self.tabs, 1)
        # playhead (Offline): which part of the recording the Signal / Spike / Raster tabs show
        self.play = QtWidgets.QWidget()
        pl = QtWidgets.QHBoxLayout(self.play)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(QtWidgets.QLabel('Playhead'))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(1000)
        self.slider.valueChanged.connect(self.moved)
        pl.addWidget(self.slider, 1)
        self.play_lbl = QtWidgets.QLabel()
        pl.addWidget(self.play_lbl)
        self.cb_whole = QtWidgets.QCheckBox('Summaries: whole recording')
        self.cb_whole.setToolTip('Unticked: waveforms, clustering, ISI, firing rate and propagation index use the spikes\n'
                                 'before the playhead (what you would have seen live at that moment).\n'
                                 'Ticked: they use the whole recording and those plots are titled "whole recording".')
        self.cb_whole.toggled.connect(self._whole_toggled)
        pl.addWidget(self.cb_whole)
        rl.addWidget(self.play)
        self.play.setVisible(False)

        split = QtWidgets.QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(8)
        split.setSizes([400, 900])
        self.split = split
        self.setCentralWidget(split)

        for w in (self.f_kind, self.f_order, self.ref, self.d_pol, self.d_sig, self.a_line, self.a_harm, self.n_hz,
                  self.n_harm, self.fir_n, self.d_method):
            w.currentIndexChanged.connect(self.changed)
        for w in (self.f_lo, self.f_hi, self.c2c, self.d_h, self.d_max, self.d_dist, self.d_width, self.d_prom,
                  self.d_sigs, self.d_wf, self.a_db, self.a_minlo, self.a_minbw, self.a_q, self.n_q, self.ref_el,
                  self.d_cap, self.d_capd, self.d_art, self.hist, self.d_pcd, self.d_pcdw, self.d_pcdv,
                  self.d_xcw, self.d_xct, self.d_gcw, self.d_gct, self.d_gcz, self.d_bfb, self.d_bfs, self.d_bft,
                  self.d_msep, self.d_mpiece):
            w.valueChanged.connect(self.changed)
        self.mode.currentIndexChanged.connect(self.set_mode)
        self.chlist.itemChanged.connect(self.changed)
        self._update_visibility()

    def _update_visibility(self):
        kind = self.f_kind.currentText()
        fb = kind == P.FILTERS[4] and self.a_fb.isChecked()
        self.f_lo.setEnabled(kind in (P.FILTERS[2], P.FILTERS[3]) or fb)
        self.f_hi.setEnabled(kind in (P.FILTERS[1], P.FILTERS[3]) or fb)
        self.f_order.setEnabled(kind in P.FILTERS[1:4] or fb)
        self.a_box.setVisible(kind == P.FILTERS[4])
        self.n_box.setVisible(kind in (P.FILTERS[5], P.FILTERS[6]))
        self.b_stop.setVisible(self.long)
        self.long_lbl.setVisible(self.long)
        cap = self.d_method.currentText() == P.DETECTORS[1]
        pcd = self.d_method.currentText() == P.DETECTORS[2]
        gui_only = (self.d_h, self.d_max, self.d_dist, self.d_width, self.d_prom)
        cap_only = (self.d_cap, self.d_capd, self.d_art)
        pcd_only = (self.d_pcd, self.d_pcdw, self.d_pcdv)
        mmeth = P.MAP_DETECTORS.get(self.d_method.currentText())
        map_rows = {'xcorr': (self.d_xcw, self.d_xct), 'gcc': (self.d_gcw, self.d_gct, self.d_gcz),
                    'beam': (self.d_bfb, self.d_bfs, self.d_bft)}
        map_all = sum(map_rows.values(), (self.d_msep, self.d_mpiece))
        for lb, w in self.d_rows:           # Method decides which detector settings exist; σ over last is online only
            show = cap if w in cap_only else (not cap) if w in gui_only else (self.live or self.long) if w is self.d_sigs else True
            if pcd:                         # the propagation detector has no σ, polarity or amplitude threshold
                show = w in pcd_only or w in (self.d_method, self.d_wf)
            elif mmeth:                     # map methods: their own rows, the slowest speed and the waveform window
                show = w in map_rows[mmeth] or w in (self.d_method, self.d_wf, self.d_pcdv, self.d_msep, self.d_mpiece)
            elif w in pcd_only:
                show = False
            if w in map_all and not mmeth:
                show = False
            lb.setVisible(show)
            w.setVisible(show)

        self.left_scroll.setMinimumWidth(self.left_side.minimumSizeHint().width() + 18)   # never narrower than its content

    def _check_all(self, on):
        self.chlist.blockSignals(True)
        for i in range(self.chlist.count()):
            self.chlist.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.chlist.blockSignals(False)
        self.changed()

    def _fill_channels(self):
        p = self.pipe
        self.chlist.blockSignals(True)
        self.chlist.clear()
        for e, c in enumerate(p.order):
            if 0 <= c < p.nch:
                it = QtWidgets.QListWidgetItem(f'E{e + 1}: A-{c:03d}')
                it.setData(QtCore.Qt.UserRole, c)
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Checked if c in p.selected else QtCore.Qt.Unchecked)
                self.chlist.addItem(it)
        self.chlist.blockSignals(False)

    def load_map(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Electrode map', self.folder, 'CSV (*.csv);;All (*)')
        if not path or self.pipe is None:
            return
        try:
            order = P.read_map(path)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, 'Electrode map', str(e))
            return
        order = [c for c in order if 0 <= c < self.pipe.nch]
        if len(order) < 2:
            QtWidgets.QMessageBox.warning(self, 'Electrode map', 'needs at least 2 valid channel numbers')
            return
        self.pipe.order = order
        self.map_lbl.setText(f'map: {os.path.basename(path)} ({len(order)} electrodes)')
        self._fill_channels()
        self.apply()

    # ----- settings -> pipeline -----
    def changed(self, *_):
        self._update_visibility()
        self.apply_timer.start()

    def apply(self):
        p = self.pipe
        if p is None:
            return
        p.filt = dict(kind=self.f_kind.currentText(), lo=self.f_lo.value(), hi=self.f_hi.value(),
                      order=int(self.f_order.currentText()), notch_hz=float(self.n_hz.currentText()),
                      notch_harm=int(self.n_harm.currentText()), notch_q=self.n_q.value(),
                      fir_n=int(self.fir_n.currentText()))
        p.summary_whole = self.whole_on()
        p.ref_channel = int(self.ref_el.value()) - 1
        if self.live or self.long:
            p.hist_s = self.hist.value()
        p.auto_params = dict(noise_db=self.a_db.value(), min_low_hz=self.a_minlo.value(),
                             min_bw_hz=self.a_minbw.value(), line_hz=float(self.a_line.currentText()),
                             harmonics=int(self.a_harm.currentText()), q=self.a_q.value())
        p.auto_fallback = self.a_fb.isChecked()
        p.ref = self.ref.currentText()
        p.c2c_mm = self.c2c.value()
        p.det = dict(height_std=self.d_h.value(), max_std=self.d_max.value(), min_distance_ms=self.d_dist.value(),
                     width_ms=self.d_width.value(), prominence_std=self.d_prom.value(),
                     polarity=self.d_pol.currentText(), sigma=self.d_sig.currentText(), sigma_s=self.d_sigs.value(),
                     waveform_ms=self.d_wf.value(), method=self.d_method.currentText(), cap_low=self.d_cap.value(),
                     cap_dist_ms=self.d_capd.value(), artifact_uv=self.d_art.value(),
                     pcd_theta=self.d_pcd.value(), pcd_win_ms=self.d_pcdw.value(), pcd_vmin=self.d_pcdv.value(),
                     xc_win_ms=self.d_xcw.value(), xc_thr=self.d_xct.value(), gc_win_ms=self.d_gcw.value(),
                     gc_thr=self.d_gct.value(), gc_zl_ms=self.d_gcz.value(), bf_bin_ms=self.d_bfb.value(),
                     bf_smooth_ms=self.d_bfs.value(), bf_thr=self.d_bft.value(), map_sep_ms=self.d_msep.value(),
                     map_piece_s=self.d_mpiece.value())
        p.selected = {self.chlist.item(i).data(QtCore.Qt.UserRole) for i in range(self.chlist.count())
                      if self.chlist.item(i).checkState() == QtCore.Qt.Checked}
        if self.live:
            p.rebuild()
        elif self.long and self.rf is not None:
            self._start_stream()
        elif self.rf is not None:
            self._process_offline()
        else:
            p.rebuild()
        keep = self.cb_chan.currentText()
        self.cb_chan.blockSignals(True)
        self.cb_chan.clear()
        self.cb_chan.addItems(p.labels)
        i = self.cb_chan.findText(keep)
        self.cb_chan.setCurrentIndex(i if i >= 0 else 0)
        self.cb_chan.blockSignals(False)
        if p.filt['kind'] == P.FILTERS[4] and not p.auto:
            self.a_status.setText('Press "Learn" once a few seconds of signal have arrived.')
        self.refresh(force_heavy=True)

    def learn_auto(self):
        p = self.pipe
        if p is None or p.raw.count < 2 * p.fs:
            self.a_status.setText('Needs at least 2 s of signal first.')
            return
        res = p.learn_auto()
        ok = [m for _, m in res.values() if m.get('status') == 'ok']
        lines = [f'{len(ok)}/{len(res)} channels filtered.']
        if ok:
            lo = np.median([m['band'][0] for m in ok])
            hi = np.median([m['band'][1] for m in ok])
            notch = sorted({f for m in ok for f in m['notches']})
            lines.append(f'Median band {lo:.0f}–{hi:.0f} Hz; notches: {", ".join(f"{f:g}" for f in notch) or "none"}.')
        bad = [f'A-{c:03d} {m["status"]}' for c, (_, m) in res.items() if m.get('status') != 'ok']
        if bad:
            lines.append(('Band-pass instead: ' if self.a_fb.isChecked() else 'Unfiltered: ') + ', '.join(bad[:6])
                         + (' …' if len(bad) > 6 else ''))
        self.a_status.setText(' '.join(lines))
        self.apply()

    def band_of(self, key):
        p = self.pipe
        kind = p.filt['kind']
        if kind == P.FILTERS[4]:
            m = p.auto.get(key, (None, {}))[1] or {}
            return m.get('band', (None, None))
        return (p.filt['lo'] if kind in (P.FILTERS[2], P.FILTERS[3]) else None,
                p.filt['hi'] if kind in (P.FILTERS[1], P.FILTERS[3]) else None)

    def describe(self):
        p = self.pipe
        f = p.filt
        k = f['kind']
        if k == P.FILTERS[3]:
            s = f'band-pass {f["lo"]:g}–{f["hi"]:g} Hz (order {f["order"]})'
        elif k == P.FILTERS[1]:
            s = f'low-pass {f["hi"]:g} Hz (order {f["order"]})'
        elif k == P.FILTERS[2]:
            s = f'high-pass {f["lo"]:g} Hz (order {f["order"]})'
        elif k == P.FILTERS[4]:
            s = 'automatic filter' + ('' if p.auto else ' (not learnt yet: unfiltered)')
        else:
            s = 'unfiltered'
        if p.filter_error:
            s += f' [filter error: {p.filter_error}]'
        return f'{s}, {p.ref.lower()}'

    def out_index(self):
        i = self.cb_chan.currentIndex()
        return min(max(i, 0), self.pipe.nout - 1)

    # ----- data from the main window -----
    def configure(self, nch, fs, _force=False):
        if not self.live and not _force:
            return  # the main window's device is irrelevant while a recording is being processed
        self.nch, self.fs = nch, fs
        old = self.pipe
        self.pipe = P.Pipeline(nch, fs)
        if old is not None and old.nch == nch:
            self.pipe.order = old.order
        self.pipe.selected = set(range(nch))
        self._fill_channels()
        for pnl in self.panels:
            if hasattr(pnl, 'roller'):
                pnl.roller = P.RollingPI()
        self.apply()

    # ----- Online / Offline -----
    def set_mode(self, i):
        self._stop_stream()
        self.live = i == 0
        self.long = i == 2
        self.src_on.setVisible(self.live or self.long)      # 'History kept': what the tabs can look back on
        self.src_off.setVisible(not self.live)
        self.play.setVisible(not self.live and not self.long)    # Long recording: shown when the file has been streamed
        self.cb_whole.setVisible(not self.long)
        if self.long:
            self.d_sigs.setValue(10)                         # σ (background noise) over the last 10 s
            if self.rf is not None:
                self.o_dur.setValue(self.rf.duration - self.o_start.value())
        self._mark_whole()
        self.setWindowTitle('Data Processing — '
                            + ('online' if self.live else 'long recording' if self.long else 'offline'))
        self._update_visibility()
        if self.live:
            self.pipe = None
            if self.main.nch:
                self.configure(self.main.nch, self.main.fs)
            else:
                self.refresh()
        else:
            self.pipe = None
            if self.rf is not None:
                self.configure(len(self.rf.names), int(self.rf.fs), _force=True)
            else:
                self.cb_chan.clear()
                self.refresh()

    def open_recording(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open recording', self.folder, 'Recordings (*.rhs *.parquet);;Intan RHS (*.rhs);;Parquet (*.parquet);;All (*)')
        if not path:
            return
        try:
            rf = ParquetFile(path) if path.lower().endswith('.parquet') else RhsFile(path)
        except (OSError, ValueError, KeyError, ImportError) as e:
            QtWidgets.QMessageBox.warning(self, 'Open recording', f'{os.path.basename(path)}: {e}')
            return
        self.rf = rf
        self.file_lbl.setText(f'{os.path.basename(path)} · {len(rf.names)} ch · {rf.fs:g} Hz · {rf.duration:.0f} s')
        self.o_start.setMaximum(max(rf.duration - 1, 0))
        self.o_dur.setValue(rf.duration if self.long else min(60.0, rf.duration))
        self.configure(len(rf.names), int(rf.fs), _force=True)

    def run_offline(self):
        if self.rf is None:
            QtWidgets.QMessageBox.information(self, 'Offline', 'Open a recording first.')
            return
        self.apply()

    def _process_offline(self):
        p, rf = self.pipe, self.rf
        start, dur = self.o_start.value(), self.o_dur.value()
        need = min(dur, rf.duration - start) * rf.fs * len(rf.names) * OFFLINE_BYTES_PER_SAMPLE
        try:
            ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        except (ValueError, OSError, AttributeError):
            ram = 16e9
        if need > 0.4 * ram:
            b = QtWidgets.QMessageBox.question(
                self, 'Offline', f'Processing {dur:.0f} s of {len(rf.names)} channels as a whole needs about '
                f'{need / 1e9:.0f} GB of memory ({ram / 1e9:.0f} GB in this computer).\n\nUse "Long recording" mode '
                'for long files (constant memory). Process anyway?')
            if b != QtWidgets.QMessageBox.Yes:
                return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            x = rf.read(start, dur)
            if not len(x):
                return
            p.run_offline(x, start=int(start * rf.fs), background=True)   # heavy detectors finish in the background
            self.win_s = len(x) / rf.fs
            self.slider.blockSignals(True)
            self.slider.setValue(1000)
            self.slider.blockSignals(False)
            self.moved()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._map_drain()

    # tabs whose plot depends on the analysis channel: with "all channels" they get one page per channel
    PER_CHANNEL = ('processed_signal', 'spectrogram', 'spike_detection', 'spike_clustering', 'isi_heatmap', 'firing_rate',
                   'clustering_notebook')

    # tab title -> what it analyses in Long recording mode
    SCOPE_WHOLE_MINUTES = ('Neural Check',)
    SCOPE_ALL_SPIKES = ('ISI Heatmap', 'Spike Raster', 'Spatial Correlation', 'Propagation', 'Propagation: peak vs zero lag',
                        'Firing Rate')
    SCOPE_WAVES = ('Clustering', 'Clustering: K-means, GMM or HDBSCAN', 'Spike Detection')
    SCOPE_SIGNAL = ('Signal', 'Spectrogram', 'Multichannel Events', 'Cross-correlation')

    def _scope(self):
        """Long recording: say which part of the file the current tab analyses."""
        if not self.long or self.pipe is None:
            self.scope_lbl.setVisible(False)
            return
        p, fs = self.pipe, self.fs
        a = p.t0 / fs
        b = p.now / fs
        h = min(p.out.count / fs, b - a)
        title = self.tabs.tabText(self.tabs.currentIndex())
        if title in self.SCOPE_WHOLE_MINUTES:
            m = self.nc_acc['minute_s'] if self.nc_acc else 60
            txt = (f'Scope: {a:.0f}–{self.s_end / fs:.0f} s of the file (everything streamed; the playhead does not change it), '
                   f'analysed in segments of {m:g} s; channel quality = median over the segments. Settings as when Run was pressed.')
        elif title in self.SCOPE_ALL_SPIKES:
            txt = f'Scope: all spikes from {a:.0f} s to the playhead ({b:.0f} s) of the file.'
        elif title in self.SCOPE_WAVES:
            if p.now >= self.s_end:      # playhead at the end of the file: the stored latest spikes
                txt = (f'Scope: spike counts from {a:.0f} to {b:.0f} s; waveforms and clustering use only the latest '
                       f'{P.WAVES_KEPT} spikes of each channel; the signal trace comes from the last {h:.0f} s kept ({b - h:.0f}–{b:.0f} s).')
            else:
                txt = (f'Scope: spike counts from {a:.0f} s to the playhead ({b:.0f} s); waveforms and clustering use only the spikes '
                       f'of the last {h:.0f} s before the playhead ({b - h:.0f}–{b:.0f} s), at most {P.WAVES_KEPT} per channel.')
        elif title in self.SCOPE_SIGNAL:
            tab = self.tabs.currentWidget()
            try:                         # the tab's own Window, capped to the signal kept
                u = tab.seconds() if hasattr(tab, 'seconds') else min(float(tab.win.currentText()), h)
            except (AttributeError, ValueError):
                u = h
            u = h if u <= 0 else min(u, h)
            txt = (f'Scope: {u:.0f} s of the file, {b - u:.0f}–{b:.0f} s (ending at the playhead). Move the playhead to look '
                   f'at another time; at most "History kept" = {h:.0f} s is read at once.')
        else:
            txt = f'Scope: {a:.0f}–{b:.0f} s streamed; signal kept: last {h:.0f} s.'
        self.scope_lbl.setText(txt)
        self.scope_lbl.setVisible(True)

    # ----- Long recording: the file streamed through the online processing -----
    def _nc_tab(self):
        from .proc_tabs2 import NeuralCheckTab
        return next(t for t in self.panels if isinstance(t, NeuralCheckTab))

    def _start_stream(self):
        """Read the file in STREAM_CHUNK_S chunks and feed them to Pipeline.process(), the online path: causal
        filter carried across chunks, σ over the last 'σ over last' seconds, spikes kept for the whole file,
        signal kept only for 'History kept' seconds. Each finished Neural Check minute is analysed on the side."""
        self._stop_stream()
        p, rf, fs = self.pipe, self.rf, self.fs
        tab = self._nc_tab()
        minute_s = float(tab.minute.currentText())
        p.hist_s = max(self.hist.value(), minute_s + 2 * STREAM_CHUNK_S + 1)   # a whole minute must still be in memory
        self.s_pos = int(self.o_start.value() * fs)
        self.s_end = min(rf.n_samples, self.s_pos + int(self.o_dur.value() * fs))
        p.now = self.s_pos
        p.rebuild()                   # restarts filters and spikes; t0 = the first sample read
        p.view_back = 0
        pairs = [(int(a.currentText()) - 1, int(b.currentText()) - 1)
                 for a, b in ((tab.on_a, tab.on_b), (tab.off_a, tab.off_b))]
        self.nc_acc = dict(pos=self.s_pos, n=0, futures=[], minute=[], short=[], qc=[], on=([], []), off=([], []),
                           minute_s=minute_s, prm=dict(tab.prm, minute_length_s=minute_s),
                           prm_bi=dict(tab.prm_bi, minute_length_s=minute_s), pairs=pairs, keys=list(p.keys),
                           version=p.version, t_start=time.time())
        self.win_s = 0.0
        self.play.setVisible(False)
        self.stream_timer.start()

    # ----- Long recording: playhead over the whole file -----
    def _long_T(self):
        """Absolute sample under the slider (at least 2 s after the start, so there is signal to show)."""
        p, fs = self.pipe, self.fs
        t = p.t0 + self.slider.value() / 1000 * (self.s_end - p.t0)
        return int(min(self.s_end, max(t, p.t0 + 2 * fs)))

    def _long_label(self):
        self.play_lbl.setText(f'{self._long_T() / self.fs:.1f} s of {self.rf.duration:.1f} s')

    def _long_play_ready(self):
        """The file has been streamed: show the playhead at the far right (the end of the streamed part)."""
        self.slider.blockSignals(True)
        self.slider.setValue(1000)
        self.slider.blockSignals(False)
        self._long_label()
        self.play.setVisible(True)

    def _long_goto(self):
        """Move the view to the playhead: read the part of the file before it, filter + reference it with the current
        settings and make it the signal history; the spikes of the whole file stay (see Pipeline.load_segment)."""
        p, rf, fs = self.pipe, self.rf, self.fs
        if not self.long or p is None or rf is None or self.stream_timer.isActive():
            return
        T = self._long_T()
        a = max(p.t0, T - int((p.hist_s + 2) * fs))        # the history plus 2 s for the filter to settle
        x = rf.read_samples(a, T)
        if len(x) < fs:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            p.load_segment(x, T)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.refresh(force_heavy=True)

    def _stop_stream(self):
        if self.stream_timer.isActive():
            self.stream_timer.stop()
            self.long_lbl.setText(self.long_lbl.text() + ' · stopped')
            if self.long and self.pipe is not None:
                self.s_end = self.pipe.now          # the playhead covers what was streamed
                self._long_play_ready()
                self.pipe.flush_detector()          # map methods: what was streamed, up to the stop
                self._map_drain()

    def _stream_step(self):
        p, rf = self.pipe, self.rf
        if p is None or rf is None or not self.long:
            self.stream_timer.stop()
            return
        fs = self.fs
        if p.map_backlog() >= MAP_BACKLOG:   # map pieces still being computed: wait a little instead of reading on
            p.poll_detector(timeout=0.05)
            self._long_status()
            return
        n = min(int(STREAM_CHUNK_S * fs), self.s_end - self.s_pos)
        if n > 0:
            p.process(rf.read_samples(self.s_pos, self.s_pos + n), self.s_pos)
            self.s_pos += n
            self.win_s = (p.now - p.t0) / fs
        done = self.s_pos >= self.s_end
        self._nc_minutes(final=done)
        self._long_status()
        if done:
            self.stream_timer.stop()
            self._long_play_ready()
            p.flush_detector()               # map methods: the last, shorter piece
            self._map_drain()
            self.refresh(force_heavy=True)

    def _map_drain(self):
        """After the stream ends, or after Offline Run: collect the map pieces (or the propagation coherence run) still
        being computed in the background, then refresh once more. The window stays usable meanwhile."""
        p = self.pipe
        if p is None or not p.map_backlog():
            return
        if not self.long:
            self.statusBar().showMessage(f'Detecting in the background: {p.detector_progress()}')
        if p.poll_detector(timeout=0.02):
            QtCore.QTimer.singleShot(200, self._map_drain)
        else:
            if not self.long:
                self.statusBar().showMessage('Detection finished', 3000)
            self.refresh(force_heavy=True)
        self._long_status()

    def _map_summary(self, d, p):
        m = P.MAP_DETECTORS[d['method']]
        s = ({'xcorr': f'window {d["xc_win_ms"]:g} ms, threshold {d["xc_thr"]:g} z',
              'gcc': f'window {d["gc_win_ms"]:g} ms, zero-lag taper {d["gc_zl_ms"]:g} ms, threshold {d["gc_thr"]:g} z',
              'beam': f'bins {d["bf_bin_ms"]:g} ms, smoothing {d["bf_smooth_ms"]:g} ms, threshold {d["bf_thr"]:g} z'}[m])
        return (f'{s} (robust z per {d["map_piece_s"]:g} s piece), at most one per {d["map_sep_ms"]:g} ms, slowest '
                f'speed {d["pcd_vmin"]:g} m/s, span {p.c2c_mm:g} mm, {len(p.map_events)} propagating events')

    def _nc_minutes(self, final=False):
        """Hand every finished Neural Check minute to the side thread; collect the finished ones in order.
        A minute is analysed on its own (robust z within the minute), so the result is the same as the
        notebook's check run on the whole recording at once (channel quality is the median over the minutes)."""
        p, acc, fs = self.pipe, self.nc_acc, self.fs
        if acc is None or acc['version'] != p.version:
            return
        mlen = int(acc['minute_s'] * fs)
        while p.now - acc['pos'] >= mlen or (final and p.now > acc['pos']):
            m = min(mlen, p.now - acc['pos'])
            seg = p.out.window(m, p.now - acc['pos'] - m).astype(np.float64)
            off = (acc['pos'] - p.t0) / fs
            acc['futures'].append(self.nc_pool.submit(_nc_minute, seg, fs, acc, acc['n'], off))
            acc['pos'] += m
            acc['n'] += 1
        while acc['futures'] and acc['futures'][0].done():
            try:
                r = acc['futures'].pop(0).result()
            except Exception as e:   # keep streaming; show what went wrong
                self.long_lbl.setText(f'Neural Check error: {e}')
                continue
            if r is None:
                continue
            acc['minute'] += r['minute']
            acc['short'] += r['short']
            acc['qc'].append(r['qc'])
            for tag in ('on', 'off'):
                if r.get(tag):
                    acc[tag][0].extend(r[tag][0])
                    acc[tag][1].extend(r[tag][1])
        if final and acc['futures']:
            QtCore.QTimer.singleShot(200, lambda: (self._nc_minutes(final=True), self._long_status(),
                                                   self.refresh(force_heavy=True)))

    def _long_status(self):
        p, acc = self.pipe, self.nc_acc
        if p is None or acc is None:
            return
        total = (self.s_end - p.t0) / self.fs
        speed = self.win_s / max(time.time() - acc['t_start'], 1e-6)
        busy = ' (more being analysed)' if acc['futures'] else ''
        mp = ''
        if p.mapdet is not None:
            mp = f' · map pieces being computed: {p.map_backlog()}' if p.map_backlog() else ''
            if p.mapdet.error:
                mp += f' · map error: {p.mapdet.error}'
        self.long_lbl.setText(f'{self.win_s:.0f} of {total:.0f} s streamed ({speed:.1f}× real time) · '
                              f'Neural Check: {len(acc["minute"])} minutes{busy}{mp}')

    def long_nc_result(self, bipolar):
        """What the Neural Check tab shows in Long recording mode: the minutes analysed so far."""
        acc, p = self.nc_acc, self.pipe
        if acc is None or not acc['minute']:
            return None
        t0 = p.t0 / self.fs
        if bipolar:
            if not acc['on'][0]:
                return dict(kind='error', msg='bipolar pairs not valid when Run was pressed')
            return dict(kind='bi', on=acc['on'], off=acc['off'], t0=t0)
        qc = []
        for i in range(len(acc['qc'][0])):            # median over the minutes, channel by channel
            row = dict(acc['qc'][0][i])
            for k, v in row.items():
                if isinstance(v, (float, np.floating)) and not isinstance(v, bool):
                    row[k] = float(np.nanmedian([q[i][k] for q in acc['qc'] if i < len(q)]))
            qc.append(row)
        return dict(kind='multi', minute=acc['minute'], short=acc['short'], qc=qc, t0=t0, prm=acc['prm'])

    def export_pdf(self):
        """All tabs of the offline recording as a vector PDF (one page per tab) at a place the user chooses."""
        p = self.pipe
        if self.rf is None or p is None or not p.nout or not hasattr(self, 'win_s'):
            QtWidgets.QMessageBox.information(self, 'Export all plots', 'Open a recording and press Run first.')
            return
        base = os.path.splitext(os.path.basename(self.rf.path))[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export all plots', os.path.join(self.folder, f'{base}_processing_{time.strftime("%y%m%d_%H%M%S")}.pdf'),
            'PDF (*.pdf)')
        if not path:
            return
        if not path.lower().endswith('.pdf'):
            path += '.pdf'
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle('Export all plots')
        box.setText(f'Per-channel tabs (Signal, Spike Detection, both Clustering pages, ISI Heatmap, Firing Rate): '
                    f'the current channel only, or one page for each of the {p.nout} channels?')
        b_one = box.addButton('Current channel', QtWidgets.QMessageBox.AcceptRole)
        b_all = box.addButton('All channels', QtWidgets.QMessageBox.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() not in (b_one, b_all):
            return
        try:
            n = self._write_pdf(path, box.clickedButton() is b_all)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, 'Export all plots', f'cannot write {path}: {e}')
            return
        if n:
            self.statusBar().showMessage(f'exported {n} pages to {path}', 8000)

    def _write_pdf(self, path, all_channels):
        p = self.pipe
        keep = (self.tabs.currentIndex(), self.cb_chan.currentIndex(), p.view_back)
        p.view_back = 0
        jobs = []                                   # (tab index, output channel index or None)
        for i, t in enumerate(self.panels):
            if all_channels and t.name in self.PER_CHANNEL:
                jobs += [(i, k) for k in range(p.nout)]
            else:
                jobs.append((i, None))
        prog = QtWidgets.QProgressDialog('Rendering the plots…', 'Cancel', 0, len(jobs) + 1, self)
        prog.setWindowModality(QtCore.Qt.WindowModal)
        prog.setMinimumDuration(0)
        w = QtGui.QPdfWriter(path)
        w.setResolution(96)                         # 1 painter unit = 1/96 inch; the content stays vector
        w.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
        w.setPageOrientation(QtGui.QPageLayout.Landscape)
        w.setTitle(f'Data Processing: {os.path.basename(self.rf.path)}')
        w.setCreator('Nuemec Acquisition')
        painter = QtGui.QPainter(w)
        page = w.pageLayout().paintRectPixels(96)
        done = 0
        try:
            self._summary_page(painter, page)
            for n, (i, k) in enumerate(jobs):
                prog.setValue(n + 1)
                if prog.wasCanceled():
                    break
                t = self.panels[i]
                self.tabs.setCurrentIndex(i)
                if k is not None:
                    self.cb_chan.setCurrentIndex(k)
                else:
                    self.cb_chan.setCurrentIndex(keep[1])
                QtWidgets.QApplication.processEvents()
                try:
                    if t.heavy:
                        if t.ready():
                            t.show(t.job())
                    else:
                        t.refresh()
                except Exception as e:            # a tab that cannot be computed still gets its page
                    t.stats.setText(f'error: {e}')
                for _ in range(3):
                    QtWidgets.QApplication.processEvents()
                w.newPage()
                self._tab_page(painter, page, t, self.tabs.tabText(i), p.labels[self.out_index()] if p.nout else '')
                done += 1
                name, extra = getattr(t, 'pdf_views', (None, ()))
                if name:                            # a switchable plot: one more page for each of its other views
                    cb = getattr(t, name)
                    cur = cb.currentIndex()
                    for v in extra:
                        if v != cur:
                            cb.setCurrentIndex(v)
                            for _ in range(3):
                                QtWidgets.QApplication.processEvents()
                            w.newPage()
                            self._tab_page(painter, page, t, f'{self.tabs.tabText(i)}: {cb.currentText()}', '')
                            done += 1
                    cb.setCurrentIndex(cur)
        finally:
            painter.end()
            prog.setValue(len(jobs) + 1)
            self.tabs.setCurrentIndex(keep[0])
            self.cb_chan.setCurrentIndex(keep[1])
            p.view_back = keep[2]
            self.refresh(force_heavy=True)
        return done + 1

    def _summary_page(self, g, page):
        p, rf = self.pipe, self.rf
        f = QtGui.QFont('Helvetica', 16, QtGui.QFont.Bold)
        g.setFont(f)
        g.drawText(page.left() + 20, page.top() + 40, 'Data Processing: offline recording')
        g.setFont(QtGui.QFont('Helvetica', 10))
        d = p.det
        lines = [f'File: {rf.path}',
                 f'Window: {self.o_start.value():g} s to {self.o_start.value() + self.win_s:g} s of {rf.duration:.0f} s '
                 f'({self.win_s:.1f} s), {rf.fs:g} Hz, {p.nout} output channels',
                 f'Processing: {self.describe()}, causal' + (', long recording (streamed)' if self.long else ''),
                 f'Detection: {d["method"]}; ' + (
                     f'CAP threshold {d["cap_low"]:g} σ, min distance {d["cap_dist_ms"]:g} ms, artefact limit '
                     f'{d["artifact_uv"]:g} µV' if d['method'] == P.DETECTORS[1] else
                     f'coherence threshold {d["pcd_theta"]:g}, window {d["pcd_win_ms"]:g} ms, slowest speed '
                     f'{d["pcd_vmin"]:g} m/s, span {p.c2c_mm:g} mm, {len(p.pcd_events)} propagating events'
                     if d['method'] == P.DETECTORS[2] else self._map_summary(d, p)
                     if d['method'] in P.MAP_DETECTORS else
                     f'threshold {d["height_std"]:g} σ (max {d["max_std"]:g}), min distance {d["min_distance_ms"]:g} ms')
                 + ('' if d['method'] == P.DETECTORS[2] or d['method'] in P.MAP_DETECTORS
                    else f', polarity {d["polarity"]}, σ {d["sigma"]}'),
                 f'Exported {time.strftime("%Y-%m-%d %H:%M:%S")} by Nuemec Acquisition, one page per tab.', '',
                 'Spikes per channel (count, rate):']
        y = page.top() + 80
        for ln in lines:
            g.drawText(page.left() + 20, y, ln)
            y += 18
        cols = 4
        per = -(-p.nout // cols)
        for k in range(p.nout):
            x = page.left() + 20 + (k // per) * 240
            yy = y + (k % per) * 16
            g.drawText(x, yy, f'{p.labels[k]}: {len(p.times(k))}  ({len(p.times(k)) / max(p.elapsed_s(), 1e-9):.1f} /s)')

    def _tab_page(self, g, page, tab, title, chan):
        g.setFont(QtGui.QFont('Helvetica', 12, QtGui.QFont.Bold))
        head = f'{title}' + (f'  -  {chan}' if tab.name in self.PER_CHANNEL else '')
        g.drawText(page.left() + 10, page.top() + 22, head)
        top = page.top() + 34
        sx = (page.width() - 20) / tab.width()
        sy = (page.height() - (top - page.top()) - 10) / tab.height()
        sc = min(sx, sy)
        # scatter markers are cached bitmaps by default; drawn as paths they stay vector in the PDF
        sc_items = [it for pw in tab.findChildren(pg.GraphicsView) for it in pw.scene().items()
                    if isinstance(it, pg.ScatterPlotItem)]
        was = [it.opts.get('useCache', True) for it in sc_items]
        for it in sc_items:
            it.opts['useCache'] = False
        g.save()
        g.translate(page.left() + 10, top)
        g.scale(sc, sc)
        tab.render(g, QtCore.QPoint(0, 0))
        g.restore()
        for it, w0 in zip(sc_items, was):
            it.opts['useCache'] = w0

    def whole_on(self):
        if self.long:
            return True          # long recording: the summaries use every spike streamed so far
        return (not self.live) and self.cb_whole.isChecked()

    def _mark_whole(self):
        """Title the summary plots "whole recording" while they do not follow the playhead."""
        for t in self.panels:
            for name in getattr(t, 'summary_plots', ()):
                partial_title(self, getattr(t, name))

    def _group_method(self, g, j, m):
        """Method box of page g[j]: show page g[m] (each page's box keeps its own method)."""
        if m == j:
            return
        cb = self.panels[g[j]].pmethod
        cb.blockSignals(True)
        cb.setCurrentIndex(j)
        cb.blockSignals(False)
        self.tabs.setCurrentIndex(g[m])

    def _whole_toggled(self, on):
        if self.pipe is not None:
            self.pipe.summary_whole = self.whole_on()
        self._mark_whole()
        self.refresh(force_heavy=True)

    def moved(self, *_):
        """Playhead: the right edge of what the tabs show (summaries too unless 'whole recording' is ticked)."""
        p = self.pipe
        if self.long:
            self._long_label()
            self.go_timer.start()           # read the part of the file once the slider has stopped
            return
        if p is None or not hasattr(self, 'win_s'):
            return
        pos = self.slider.value() / 1000 * self.win_s
        p.view_back = int((self.win_s - pos) * self.fs)
        self.play_lbl.setText(f'{pos + self.o_start.value():.1f} s of {self.rf.duration:.0f} s')
        self.refresh(force_heavy=True)

    def feed(self, raw, start):
        if not self.live:
            return
        if self.pipe is None or not self.isVisible():
            return
        self.pipe.process((raw.astype(np.float32) - 32768) * UV, start)

    def showEvent(self, e):
        super().showEvent(e)
        if not self.live:
            pass
        elif self.main.nch and (self.pipe is None or (self.pipe.nch, self.pipe.fs) != (self.main.nch, self.main.fs)):
            self.configure(self.main.nch, self.main.fs)
        elif self.pipe is not None:
            self.pipe.reset_spikes()  # nothing was processed while closed
        self.timer.start()
        self.htimer.start()

    def closeEvent(self, e):
        self._stop_stream()
        self.timer.stop()
        self.htimer.stop()
        super().closeEvent(e)

    # ----- refresh -----
    def refresh(self, force_heavy=False):
        if self.pipe is None:
            self.lbl_state.setText('connect a device (or the simulator) in the main window' if self.live
                                   else 'open a recording, set Start / Duration and press Run')
            return
        p = self.pipe
        if p.nout:
            self.channel = p.keys[self.out_index()]
        n = sum(p.n_before(k, p.now) if self.long else len(p.t_list[k]) for k in range(p.nout))   # long: up to the playhead
        self._scope()
        self.lbl_state.setText(f'{p.nout} channels · {self.describe()} · {n} spikes in {p.elapsed_s():.0f} s')
        w = self.tabs.currentWidget()
        if w.heavy:
            if force_heavy:
                self.refresh_heavy()
        elif self.isVisible():
            w.refresh()

    def refresh_heavy(self):
        w = self.tabs.currentWidget()
        if not w.heavy or not w.ready():
            return
        if self.future is not None and not self.future.done():
            return
        self.future = self.pool.submit(w.job)
        self._fut_tab = w
        QtCore.QTimer.singleShot(50, self._poll)

    def _poll(self):
        f = self.future
        if f is None:
            return
        if not f.done():
            QtCore.QTimer.singleShot(50, self._poll)
            return
        try:
            r = f.result()
        except Exception as e:  # keep the window alive; show what went wrong
            self._fut_tab.stats.setText(f'error: {e}')
            return
        if self.pipe is None:   # the mode changed while the job ran
            return
        try:
            self._fut_tab.show(r)
        except Exception as e:
            self._fut_tab.stats.setText(f'error: {e}')


def _nc_minute(seg, fs, acc, idx, off):
    """Neural Check of one minute of the long recording (runs in the side thread). Times are shifted from the
    minute to the stream: off = seconds from the first sample read."""
    if len(seg) < int(acc['prm']['short_window_ms'] / 1000 * fs):
        return None

    def shift(rows):
        for r in rows:
            r['minute_index'] = idx
            for k in ('minute_start_s', 'minute_end_s', 'short_start_s', 'short_end_s'):
                if k in r:
                    r[k] += off
        return rows
    keys = acc['keys'] if len(acc['keys']) == seg.shape[1] else list(range(seg.shape[1]))
    minute, short, qc = NC.check_multichannel(seg, fs, keys, dict(acc['prm']))
    out = dict(minute=shift(minute), short=shift(short), qc=qc)
    n = seg.shape[1]
    for tag, (i, j) in zip(('on', 'off'), acc['pairs']):
        if 0 <= i < n and 0 <= j < n and i != j:
            m, sh = NC.check_bipolar(NC.make_bipolar(seg, i, j), fs, dict(acc['prm_bi']), label=tag)
            out[tag] = (shift(m), shift(sh))
    return out
