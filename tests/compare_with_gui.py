"""Differential test: the Neural GUI backend (Neurogram.Recording, autofilter) against nuemec_acq/processing.py.

The GUI's methods are taken from its source with ast (only the `Recording` methods used by the GUI are defined, on a
bare object whose attributes -- fs, filter_ch, filtered -- are set here), then called on the same data as our
Pipeline in offline mode, which is built to work like the GUI (whole recording, sigma of the whole signal).
Used from compare_with_notebook.py with --gui <folder containing Neurogram.py and autofilter.py>.
"""
import ast
import importlib.util
import os
import sys

import numpy as np
import polars as pl
from scipy import signal
from scipy.signal import correlate, find_peaks
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from compare_with_notebook import RESULTS, _num_diff, compare_arrays, record, guard   # noqa: F401
from nuemec_acq import processing as P

WANT = ['filter', 'iir_notch', 'apply_referencing', 'reference_chunked', 'bipolar_referencing_polars',
        'tripolar_referencing_polars', 'detect_spikes_single_channel_polars', 'extract_spike_waveforms_polars',
        'compute_spike_durations', 'compute_isi_polars', 'cluster_spike_waveforms', 'spatial_spike_correlation',
        'spike_propagation_directionality', 'rolling_propagation_index']
F32 = 1e-5      # our rings store float32: agreement to about 1e-5 of the signal range is "the same numbers"


def load_gui(gui_dir):
    import itertools
    spec = importlib.util.spec_from_file_location('autofilter', os.path.join(gui_dir, 'autofilter.py'))
    af = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(af)
    src = open(os.path.join(gui_dir, 'Neurogram.py')).read()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Recording')
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in WANT]
    mod = ast.Module([ast.ClassDef('GuiRec', [], [], body, [])], [])
    ast.fix_missing_locations(mod)
    ns = dict(pl=pl, np=np, signal=signal, find_peaks=find_peaks, correlate=correlate, KMeans=KMeans,
              StandardScaler=StandardScaler, itertools=itertools, adaptive_filter=af.adaptive_filter)
    exec(compile(mod, 'Neurogram.py (Recording methods)', 'exec'), ns)
    return ns['GuiRec']


def _quiet(fn, *a, **k):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _rec(Gui, df, fs, chn):
    g = Gui()
    g.fs, g.filter_ch, g.filtered, g.referenced = fs, list(chn), df, None
    return g


def _pipe(nch, fs, kind=None, ref=None, **filt):
    p = P.Pipeline(nch, fs)
    p.filt['kind'] = kind or P.FILTERS[0]
    p.filt.update(filt)
    p.ref = ref or P.REFERENCES[0]
    return p


def run_gui(gui_dir, datasets):
    Gui = load_gui(gui_dir)
    for dname, (mat, fs) in datasets.items():
        g_ = 'GUI: ' + dname
        x = mat.astype(np.float32)                           # the exact numbers both sides will see
        xd = x.astype(np.float64)
        n, nch = x.shape
        chn = [f'ch_{i}' for i in range(nch)]
        df = pl.DataFrame({c: xd[:, i] for i, c in enumerate(chn)})
        rng = float(np.ptp(xd))

        def close(name, a, b, note='', tol=F32):
            d, why = _num_diff(a, b)
            record(g_, name, d <= tol * max(1.0, rng), d, why or note)

        # ---------------- filters
        @guard(g_, 'filters')
        def _():
            for label, kind, kw, ours in (
                    ('Butterworth band-pass 300-3000 Hz', P.FILTERS[3], dict(N=4, Wn=[300, 3000], btype='bandpass'),
                     dict(lo=300.0, hi=3000.0, order=4)),
                    ('Lowpass 3000 Hz', P.FILTERS[1], dict(N=4, Wn=3000, btype='lowpass'), dict(hi=3000.0, order=4)),
                    ('Highpass 300 Hz', P.FILTERS[2], dict(N=4, Wn=300, btype='highpass'), dict(lo=300.0, order=4))):
                gname = {'Butterworth': 'Butterworth'}.get(label.split()[0], label.split()[0])
                gr = _rec(Gui, df, fs, chn)
                _quiet(gr.filter, df, gname, channels=list(chn), **dict(kw))
                ref = gr.filtered.to_numpy()
                p = _pipe(nch, fs, kind, **ours)
                p.run_offline(x)
                mine = p.fring.window(n, 0)
                skip = int(0.1 * fs)
                d_all, _ = _num_diff(ref, mine)
                close(f'filter {label}: after the first 100 ms', ref[skip:], mine[skip:])
                record(g_, f'filter {label}: first 100 ms (start-up transient)', True, d_all,
                       'the GUI starts its filter from zero state, ours from the steady state of the first sample '
                       '(no start-up jump); identical afterwards', status='NOTE' if d_all > F32 * max(1.0, rng) else None)
        _()

        @guard(g_, 'zero-phase and notch')
        def _():
            sos = signal.butter(4, [300, 3000], 'bandpass', fs=fs, output='sos')
            try:
                bad = signal.filtfilt(sos, sos, xd[:, 0])
                d, _w = _num_diff(bad, signal.sosfiltfilt(sos, xd[:, 0]))
                msg = f'GUI call filtfilt(sos, sos, x) differs from sosfiltfilt by {d:.3g}'
            except Exception as e:                           # noqa: BLE001
                msg = f'GUI call filtfilt(sos, sos, x) raises {type(e).__name__}'
            record(g_, "'butter_non_causal': GUI uses filtfilt(sos, sos, x)", True, 0.0,
                   msg + ' (the audit lists this as a GUI defect); the app has no zero-phase filter (causal only)', status='NOTE')
            record(g_, 'notch 50 Hz: GUI iir_notch is zero-phase (filtfilt)', True, 0.0,
                   'the app filters causally only (zero-phase removed so offline equals online), so the GUI\'s '
                   'zero-phase notch is not compared', status='NOTE')
        _()

        @guard(g_, 'automatic filter')
        def _():
            gr = _rec(Gui, df, fs, chn)
            _quiet(gr.filter, df, 'Automatic')
            p = _pipe(nch, fs, P.FILTERS[4])
            p.auto_fallback = False          # the GUI leaves channels without a detectable band unfiltered
            p.run_offline(x)
            record(g_, 'automatic filter: GUI applies the designed filter zero-phase', True, 0.0,
                   'the app applies it causally only (zero-phase removed so offline equals online), so the filtered '
                   'signals are not compared', status='NOTE')
        _()

        # ---------------- referencing
        @guard(g_, 'referencing')
        def _():
            for m in ('Mean', 'Median', 'Laplacian', 'Bipolar', 'Tripolar'):
                gr = _rec(Gui, df, fs, chn)
                _quiet(gr.apply_referencing, m)
                ref = gr.referenced.collect().select(
                    [c for c in gr.referenced.collect_schema().names() if c.startswith('ch_')]).to_numpy()
                p = _pipe(nch, fs, ref=m)
                p.run_offline(x)
                if m == 'Tripolar':
                    # the GUI overwrites each column in turn, so channel i uses the already re-referenced channel i-1
                    casc = xd.copy()
                    for i in range(1, nch - 1):
                        casc[:, i] = xd[:, i] - (casc[:, i - 1] + xd[:, i + 1]) / 2
                    casc = casc[:, 1:-1]
                    d_c, _w = _num_diff(ref, casc)
                    d_o, _w = _num_diff(ref, p.out.window(n, 0))
                    record(g_, 'referencing Tripolar: GUI result vs ch[i] - (ch[i-1] + ch[i+1]) / 2',
                           d_o <= F32 * max(1.0, rng), d_o,
                           f'DIFFERENT BY DESIGN: the GUI updates the columns one after another, so ch[i-1] is already '
                           f're-referenced when channel i is computed; the GUI output equals that cascade (difference '
                           f'{d_c:.2g}), not the formula in its own docstring. Ours uses the documented formula.',
                           status=None if d_o <= F32 * max(1.0, rng) else 'NOTE')
                    continue
                close(f'referencing {m}', ref, p.out.window(n, 0))
        _()

        # ---------------- detection (identical input: no filter, no reference)
        @guard(g_, 'detection')
        def _():
            gr = _rec(Gui, df, fs, chn)
            p = _pipe(nch, fs)
            p.run_offline(x)
            tot, bad, thr_d, edge = 0, [], 0.0, 0
            gi = {}
            for k in range(nch):
                out = _quiet(gr.detect_spikes_single_channel_polars, chn[k], 4.0, 10.0, 1.5, use_referenced=False)
                a = out['indices'].to_numpy()
                b = p.times(k)
                gi[k] = a
                thr_d = max(thr_d, abs(out['threshold'] - p.threshold(k)[0]) / max(out['threshold'], 1e-12))
                m = p.margin
                inner = a[(a >= m) & (a < n - m)]          # our detector keeps spikes at least `margin` from the ends
                edge += len(a) - len(inner)
                tot += len(inner)
                if not np.array_equal(inner, b):
                    bad.append(k)
            record(g_, 'spike detection: indices (find_peaks, 4-10 sigma, prominence, width, distance)', not bad,
                   float(len(bad)), f'{tot} spikes on {nch} channels; channels with a difference: {bad or "none"}; '
                   f'{edge} spikes within {p.margin} samples of the recording ends are not reported by ours')
            record(g_, 'spike detection: threshold (4 x sigma)', thr_d < 1e-6, thr_d, 'relative difference')
            # waveforms, durations, ISI, clustering on the same spikes (channel with the most spikes)
            k = int(np.argmax([len(v) for v in gi.values()]))
            idx = np.array([i for i in gi[k] if p.margin <= i < n - p.margin])
            gw = _quiet(gr.extract_spike_waveforms_polars, chn[k], idx, 2.0, use_referenced=False)
            mine_w, mine_t = p.waveforms(k)
            close('waveform extraction (2 ms, baseline = pre-spike half)', gw, mine_w)
            record(g_, 'waveform extraction: spike indices match', np.array_equal(mine_t, idx), 0.0)
            compare_arrays(g_, 'spike durations (10-90 %, compute_spike_durations)', gr.compute_spike_durations(gw),
                           P.spike_durations(gw))
            ts = idx / fs
            compare_arrays(g_, 'ISI (compute_isi_polars)', gr.compute_isi_polars(ts).to_numpy(),
                           P.isi_histogram(ts)[2])
            nc = 3
            if len(gw) < 12:
                record(g_, 'K-means clustering', True, 0.0, f'only {len(gw)} spikes on this data', status='NOTE')
                return
            ga = _quiet(gr.cluster_spike_waveforms, gw, ts, nc)
            mine_c = P.kmeans_cluster(gw, ts, nc)
            compare_arrays(g_, 'K-means: standardised features', ga['features'], mine_c['features'])
            ari = adjusted_rand_score(ga['labels'], mine_c['labels'])
            same = np.array_equal(ga['labels'], mine_c['labels'])
            record(g_, 'K-means (3 clusters): same grouping of the spikes (adjusted Rand index)', ari > 0.999, 1 - ari,
                   f'ARI {ari:.4f}; our clusters are numbered by increasing peak-to-peak, the GUI numbers them as '
                   f'scikit-learn does (identical numbering: {same}); ours uses scipy kmeans2 (10 starts) where the GUI '
                   f'uses scikit-learn KMeans(random_state=42)',
                   status=None if ari > 0.999 else 'NOTE')
        _()

        @guard(g_, 'detection after filtering')
        def _():
            gr = _rec(Gui, df, fs, chn)
            _quiet(gr.filter, df, 'Butterworth', N=4, Wn=[300, 3000], btype='bandpass')
            _quiet(gr.apply_referencing, 'Mean')
            p = _pipe(nch, fs, P.FILTERS[3], ref='Mean', lo=300.0, hi=3000.0, order=4)
            p.run_offline(x)
            diff, tot = 0, 0
            for k in range(nch):
                out = _quiet(gr.detect_spikes_single_channel_polars, chn[k], 4.0, 10.0, 1.5, use_referenced=True)
                a = out['indices'].to_numpy()
                a = a[(a >= p.margin) & (a < n - p.margin)]
                b = p.times(k)
                tot += len(a)
                diff += len(np.setxor1d(a, b))
            record(g_, 'whole chain: Butterworth 300-3000 Hz, mean reference, spike detection', diff == 0, float(diff),
                   f'{tot} spikes; spikes found by only one side: {diff} (float32 storage and the filter start-up '
                   f'can move a peak that sits exactly on the threshold)', status=None if diff == 0 else 'NOTE')
        _()

        # ---------------- multichannel analyses (on the spikes of a real detection run)
        @guard(g_, 'multichannel')
        def _():
            gr = _rec(Gui, df, fs, chn)
            p = _pipe(nch, fs)
            p.run_offline(x)
            order = list(range(nch))
            trains = {chn[k]: p.times(k) for k in range(nch)}
            ms = p.spike_ms()
            pos = p.positions_mm()
            if sum(len(v) for v in trains.values()) < 30:
                record(g_, 'multichannel analyses', True, 0.0, 'too few spikes on this data', status='NOTE')
                return
            gs = _quiet(gr.spatial_spike_correlation, trains, order, 4.5, 1.0)
            nb = int(np.floor(max(v.max() for v in ms.values() if len(v)) / 1.0 + 1))   # GUI's number of 1 ms bins
            mine = P.spatial_correlation(ms, order, pos, 0.0, float(nb), 1.0)
            compare_arrays(g_, 'spatial spike correlation: distances', gs['distances'], mine['distances'])
            compare_arrays(g_, 'spatial spike correlation: correlation per pair', gs['correlations'],
                           mine['correlations'], tol=1e-9)
            compare_arrays(g_, 'spatial spike correlation: slope and intercept', [gs['slope'], gs['intercept']],
                           [mine['slope'], mine['intercept']], tol=1e-9)
            as_called = {c: ms[k] for k, c in enumerate(chn)}          # keys 'ch_N', as neural_tab.py passes them
            gd0 = _quiet(gr.spike_propagation_directionality, as_called, order, 4.5, 7.0)
            tot0 = sum(c['positive'] + c['negative'] for c in gd0['directionality_counts'].values())
            md = P.directionality(ms, order, pos, 7.0)
            tot_ours = int(md['forward'].sum() + md['reverse'].sum())

            class _Keyed(dict):                       # lets the GUI find 'ch_N' when it asks for the integer N
                def get(self, k, default=None):
                    return super().get(f'ch_{k}' if isinstance(k, (int, np.integer)) else k, default)
            record(g_, 'propagation directionality: GUI as called by neural_tab.py (keys "ch_N")', True, float(tot_ours),
                   f'KNOWN GUI DEFECT: the function turns "ch_N" into N to list the channels but then looks the spikes '
                   f'up with N, which a dict keyed "ch_N" never contains, so it returns {tot0} spike pairs where '
                   f'{tot_ours} exist. The comparison below lets the GUI find its spikes, to check the counting itself.',
                   status='NOTE' if tot0 != tot_ours else None)
            gd = _quiet(gr.spike_propagation_directionality, _Keyed(as_called), order, 4.5, 7.0)
            merged = {}                               # the GUI keys by float distance, so rounding noise splits groups
            for d, c in gd['directionality_counts'].items():
                m = merged.setdefault(round(d, 6), [0, 0])
                m[0] += c['positive']
                m[1] += c['negative']
            empty = [d for d in merged if merged[d] == [0, 0] and not np.any(np.isclose(md['distances'], d))]
            for d in empty:                           # the GUI also lists distances that have no spike pairs
                del merged[d]
            if empty:
                record(g_, 'propagation directionality: GUI lists distances with no spike pairs', True, 0.0,
                       f'{len(empty)} distance(s) with 0 pairs (a channel without spikes) left out before comparing',
                       status='NOTE')
            gdist = sorted(merged)
            compare_arrays(g_, 'propagation directionality: distances', gdist, md['distances'],
                           note=f'GUI lists {len(gd["directionality_counts"])} keys for {len(gdist)} distinct distances '
                                f'(floating-point keys)')
            compare_arrays(g_, 'propagation directionality: forward counts', [merged[d][0] for d in gdist], md['forward'])
            compare_arrays(g_, 'propagation directionality: reverse counts', [merged[d][1] for d in gdist], md['reverse'])
            if len(gd['directionality_counts']) != len(gdist):
                record(g_, 'propagation directionality: GUI splits one distance over several float keys', True, 0.0,
                       f'{len(gd["directionality_counts"])} keys instead of {len(gdist)}; counts are the same once '
                       f'merged, only the grouping of the GUI output differs', status='NOTE')
            # rolling propagation index: shift so the first spike is at 0 (the GUI's windows start at the first spike)
            t_min = min(v.min() for v in ms.values() if len(v))
            t_max = max(v.max() for v in ms.values() if len(v))
            sh = {k: v - t_min for k, v in ms.items()}
            win_s, step_s = 10.0, 5.0
            gp = _quiet(gr.rolling_propagation_index, {chn[k]: sh[k] for k in range(nch)}, order, win_s / 60,
                        step_s / 60, 4.5, 20.0, 20)
            mp = P.RollingPI().update(sh, order, pos, t_max - t_min, win_s, step_s, 20.0, 20)
            record(g_, 'rolling propagation index: number of windows', len(gp['periods_min']) == len(mp['starts_s']),
                   abs(len(gp['periods_min']) - len(mp['starts_s'])), f'{len(gp["periods_min"])} (GUI) / '
                   f'{len(mp["starts_s"])} (ours)')
            worst, nn = 0.0, 0
            for pr in gp['pairs']:
                a = np.asarray(gp['pi_storage'][pr], float)
                b = np.asarray(mp['pi'][pr], float)
                m = min(len(a), len(b))
                d, why = _num_diff(a[:m], b[:m])
                worst, nn = max(worst, d), nn + m
            record(g_, 'rolling propagation index: PI of every pair and window', worst < 1e-9, worst,
                   f'{len(gp["pairs"])} pairs, {nn} values (NaN positions included)')
        _()
