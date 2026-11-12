"""Differential test: the lab notebook's own functions against the Nuemec Acquisition ports.

The notebook's functions are taken from the .ipynb itself (ast: only the `def` and `import` statements of the named
cells are executed, so none of its analysis code runs), called on the same inputs as the ported functions in
nuemec_acq/methods.py and nuemec_acq/neural_check.py, and the outputs are compared number by number.

Run with a Python that has numpy, scipy, scikit-learn, pandas and matplotlib (pandas is only needed because the
notebook returns DataFrames):

    python tests/compare_with_notebook.py [path/to/notebook.ipynb] [--gui folder/with/Neurogram.py] [--rhs rec.rhs]
                                           [--out report.md]

With --gui the Neural GUI backend (github.com/kyrill-borz/neural-processing-utils: Neurogram.py, autofilter.py) is
compared as well (tests/compare_with_gui.py); that needs polars.

Writes a Markdown report (default: tests/report_<date>.md) and prints a summary. Exit code 1 if any test fails.
The notebook is the lab's confidential code: keep the report local.
"""
import argparse
import ast
import contextlib
import datetime
import io
import json
import os
import sys
import time
import types
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
warnings.filterwarnings('ignore')

import pandas as pd                                   # noqa: E402
from nuemec_acq import methods as M                   # noqa: E402
from nuemec_acq import neural_check as NC             # noqa: E402

DEFAULT_NB = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'Neural_check&analysis_Oct2026.ipynb')
RESULTS = []          # (group, name, status, max_abs_diff, note)


# ------------------------------------------------------------------ notebook loader
class _Stub(types.ModuleType):
    def __getattr__(self, k):
        raise ImportError(f'{self.__name__} is not installed (stub)')


def _shim_modules():
    """The notebook imports umap and hdbscan; use scikit-learn's HDBSCAN for the latter when it is missing."""
    try:
        import hdbscan                                 # noqa: F401
        shim = None
    except ImportError:
        from sklearn.cluster import HDBSCAN
        m = types.ModuleType('hdbscan')
        m.HDBSCAN = HDBSCAN
        sys.modules['hdbscan'] = m
        shim = 'scikit-learn HDBSCAN stands in for the hdbscan package'
    try:
        import umap                                    # noqa: F401
    except ImportError:
        sys.modules['umap'] = _Stub('umap')
    return shim


class Notebook:
    def __init__(self, path):
        with open(path) as f:
            self.cells = json.load(f)['cells']
        self.ns = {'np': np, 'pd': pd, '__name__': 'notebook'}
        self.hdbscan_shim = _shim_modules()
        import itertools
        from scipy.signal import find_peaks
        from scipy.stats import zscore
        from scipy.interpolate import CubicSpline
        self.ns.update(itertools=itertools, find_peaks=find_peaks, zscore=zscore, CubicSpline=CubicSpline, time=time)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            self.ns['plt'] = plt
        except Exception:
            pass

    def load(self, *cell_ids):
        """Execute the imports and function definitions of these cells (in order, later cells win)."""
        for ci in cell_ids:
            src = ''.join(self.cells[ci]['source'])
            src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith(('%', '!')))
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
                    try:
                        exec(compile(ast.Module([node], []), f'<cell {ci}>', 'exec'), self.ns)
                    except ImportError:
                        pass
        return self.ns

    def call(self, name, *a, **k):
        with contextlib.redirect_stdout(io.StringIO()):     # the notebook prints a lot
            return self.ns[name](*a, **k)


# ------------------------------------------------------------------ comparison helpers
def _num_diff(a, b):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    if a.shape != b.shape:
        return np.inf, f'shape {a.shape} vs {b.shape}'
    if a.size == 0:
        return 0.0, ''
    both_nan = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) != np.isnan(b)):
        return np.inf, 'NaN positions differ'
    d = np.abs(a - b)
    d[both_nan] = 0
    scale = np.maximum(1.0, np.abs(b[~both_nan]).max() if (~both_nan).any() else 1.0)
    return float(d.max()), ''


def record(group, name, ok, diff=0.0, note='', status=None):
    """status 'NOTE' = a difference that is known and by design (explained in the note), not counted as a failure."""
    RESULTS.append((group, name, status or ('PASS' if ok else 'FAIL'), float(diff), note))


def compare_arrays(group, name, nb, ours, tol=1e-9, note=''):
    d, why = _num_diff(nb, ours)
    record(group, name, d <= tol * max(1.0, float(np.nanmax(np.abs(np.asarray(nb, float)))) if np.size(nb) else 1.0),
           d, why or note)


def compare_tables(group, name, nb_df, ours_rows, tol=1e-9, skip=()):
    """nb_df: DataFrame; ours_rows: list of dicts. Compare every column present in both."""
    ours = pd.DataFrame(ours_rows)
    if len(nb_df) != len(ours):
        record(group, name, False, np.inf, f'{len(nb_df)} rows in the notebook, {len(ours)} in ours')
        return
    worst, bad, n = 0.0, [], 0
    only_nb = [c for c in nb_df.columns if c not in ours.columns and c not in skip]
    for c in nb_df.columns:
        if c in skip or c not in ours.columns:
            continue
        n += 1
        a, b = nb_df[c].to_numpy(), ours[c].to_numpy()
        if a.dtype.kind in 'OUSb' or b.dtype.kind in 'OUSb':
            if not all(str(x) == str(y) for x, y in zip(a, b)):
                bad.append(c)
        else:
            d, why = _num_diff(a, b)
            worst = max(worst, d)
            if d > tol * max(1.0, float(np.nanmax(np.abs(a.astype(float)))) if len(a) else 1.0):
                bad.append(c)
    note = f'{n} columns compared'
    if only_nb:
        note += f'; only in notebook: {", ".join(only_nb)}'
    if bad:
        note += f'; DIFFERENT: {", ".join(bad)}'
    record(group, name, not bad, worst, note)


def guard(group, name):
    """Decorator: a test that raises counts as a failure with the error text."""
    def deco(fn):
        def run(*a, **k):
            try:
                fn(*a, **k)
            except Exception as e:                             # noqa: BLE001
                record(group, name, False, np.inf, f'error: {type(e).__name__}: {e}')
        return run
    return deco


# ------------------------------------------------------------------ test data
def synth(fs=20000, secs=40.0, nch=8, seed=1):
    """Noise with a shared component, neural-like spikes on neighbouring channels, and a few synchronous artefacts."""
    rng = np.random.default_rng(seed)
    n = int(fs * secs)
    common = rng.normal(0, 3, n)
    x = rng.normal(0, 5, (n, nch)) + 0.6 * common[:, None]
    wave = np.hanning(30) * np.sin(np.linspace(0, 2 * np.pi, 30))
    for t in rng.integers(100, n - 100, int(secs * 6)):
        c = int(rng.integers(0, nch - 1))
        a = rng.uniform(40, 90)
        x[t:t + 30, c] += a * wave
        x[t:t + 30, c + 1] += 0.5 * a * wave
    for t in rng.integers(100, n - 3000, 3):
        x[t:t + 400, :] += rng.normal(0, 150, (400, 1))
    return x


def real_recording(path, secs=20.0):
    from nuemec_acq.rhs_read import RhsFile
    rf = RhsFile(path)
    x = rf.read(0, min(secs, rf.duration)).astype(float)
    x = (x - 32768) * 0.195 if x.max() > 1000 else x
    return x - np.median(x, axis=0), int(rf.fs)


# ------------------------------------------------------------------ the tests
def run_all(nb, datasets):
    nb.load(46, 78, 93, 105, 114, 120, 129, 131)
    P = dict(NC.PARAMS)
    for dname, (mat, fs) in datasets.items():
        g = dname
        nch = mat.shape[1]
        chans = list(range(nch))
        rec = types.SimpleNamespace(fs=fs, channels=chans, path='.')
        refdf = pd.DataFrame({f'ch_{c}': list(mat[:, i]) for i, c in enumerate(chans)})
        prm = dict(P, minute_length_s=max(2, int(mat.shape[0] / fs / 4)))

        # ---- small numeric helpers
        @guard(g, 'robust_z (cell 46) / robust_zscore (cell 129)')
        def _():
            x = mat[:, 0]
            compare_arrays(g, 'robust_z (cell 46)', nb.call('robust_z', x), NC.robust_z(x))
            compare_arrays(g, 'robust_zscore (cell 129)', nb.call('robust_zscore', x), M.robust_zscore(x))
        _()

        @guard(g, 'channel QC')
        def _():
            a = nb.call('channel_qc', mat, fs, channels=chans)
            b = NC.channel_qc(mat, chans)
            compare_tables(g, 'channel_qc (cell 78): MAD, RMS, P99-P1, extreme, flat', a, b, skip=('plot_idx',))
            a2 = nb.call('compute_channel_qc', mat, chans)
            compare_tables(g, 'compute_channel_qc (cell 46)', a2, b, skip=('plot_idx',))
        _()

        @guard(g, 'fast_corr_matrix')
        def _():
            z = np.apply_along_axis(nb.ns['robust_z'], 0, mat[: int(0.25 * fs)])
            compare_arrays(g, 'fast_corr_matrix (cell 46)', nb.call('fast_corr_matrix', z), NC.fast_corr_matrix(z))
        _()

        @guard(g, 'short window features')
        def _():
            n = int(0.25 * fs)
            worst, bad, cnt = 0.0, [], 0
            for s in range(0, mat.shape[0] - n, int(0.9 * fs)):
                z = np.apply_along_axis(nb.ns['robust_z'], 0, mat[s:s + n])
                a, b = nb.call('short_window_features', z, P), NC.short_window_features(z, P)
                if a is None or b is None:
                    if (a is None) != (b is None):
                        bad.append('None mismatch')
                    continue
                for k, v in a.items():
                    cnt += 1
                    if isinstance(v, (str, bool, np.bool_)):
                        if str(v) != str(b[k]):
                            bad.append(k)
                    else:
                        d, _ = _num_diff(v, b[k])
                        worst = max(worst, d)
                        if d > 1e-9 * max(1.0, abs(float(v))):
                            bad.append(k)
            record(g, 'short_window_features (cell 46), many windows', not bad, worst,
                   f'{cnt} values' + (f'; DIFFERENT: {sorted(set(bad))}' if bad else ''))
        _()

        # ---- neural checker, multichannel (the whole pipeline)
        @guard(g, 'neural checker v3')
        def _():
            minute_df, short_df, qc_df, sm, chs = nb.call('run_non_spike_single_port_pipeline', refdf, rec, chans, prm)
            minute, short, qc = NC.check_multichannel(mat, fs, chans, prm)
            compare_tables(g, 'noise checker v3: short windows (cell 46)', short_df, short)
            compare_tables(g, 'noise checker v3: minutes (cell 46)', minute_df, minute)
            compare_tables(g, 'noise checker v3: channel QC (cell 46)', qc_df, qc, skip=('plot_idx',))
        _()

        # ---- bipolar checker
        @guard(g, 'bipolar checker')
        def _():
            if nch < 4:
                return
            sig_on = nb.call('make_bipolar_from_df', refdf, chans[0], chans[1])
            sig_off = nb.call('make_bipolar_from_df', refdf, chans[2], chans[3])
            compare_arrays(g, 'make_bipolar_from_df (cell 93)', sig_on, NC.make_bipolar(mat, 0, 1))
            pb = dict(NC.PARAMS_BIPOLAR, minute_length_s=prm['minute_length_s'])
            mdf_on, sdf_on = nb.call('run_bipolar_activity_pipeline', sig_on, fs, pb, label='on')
            mdf_off, sdf_off = nb.call('run_bipolar_activity_pipeline', sig_off, fs, pb, label='off')
            m_on, s_on = NC.check_bipolar(NC.make_bipolar(mat, 0, 1), fs, pb, label='on')
            m_off, s_off = NC.check_bipolar(NC.make_bipolar(mat, 2, 3), fs, pb, label='off')
            compare_tables(g, 'bipolar checker: short windows (cell 93)', sdf_on, s_on)
            compare_tables(g, 'bipolar checker: minutes (cell 93)', mdf_on, m_on)
            comp = nb.call('compare_on_off_bipolar', mdf_on, mdf_off)
            ours_cmp = pd.DataFrame(NC.compare_on_off(m_on, m_off)).rename(columns={
                'on': 'on_minute_label', 'off': 'off_minute_label', 'q95_activity_on': 'on_q95_activity_score',
                'q95_activity_off': 'off_q95_activity_score'})
            compare_tables(g, 'compare_on_off_bipolar (cell 93): minute labels and q95 activity score',
                           pd.DataFrame(comp), ours_cmp.to_dict('records'))
        _()

        # ---- detection
        @guard(g, 'detection')
        def _():
            x = mat[:, 0]
            for lo, md in ((0.5, 30), (1.0, 20), (3.0, 40)):
                a = nb.call('detect_CAPs', x, lo, 2, md)
                b = M.detect_cap_zscore(x, lo, md, artifact_uv=None)
                compare_arrays(g, f'detect_CAPs (cell 105), threshold {lo} SD, distance {md}', a, b)
            for pol in ('positive', 'negative', 'both'):
                a = nb.call('detect_events_multichannel', mat, fs, 4.0, 1.0, 1.0, pol)
                b = M.detect_events_multichannel(mat, fs, 4.0, 1.0, 1.0, pol)
                compare_arrays(g, f'detect_events_multichannel (cell 129), {pol}: sample indices', a[0], b[0])
                compare_arrays(g, f'detect_events_multichannel (cell 129), {pol}: channels', a[1], b[1])
        _()

        # ---- snippets, features, event clustering
        @guard(g, 'events')
        def _():
            thr = 4.0
            ev, _ch = M.detect_events_multichannel(mat, fs, thr, 1.0, 1.0, 'positive')
            if len(ev) < 12:                      # a quiet recording: lower the threshold so there is something to compare
                thr = 2.5
                ev, _ch = M.detect_events_multichannel(mat, fs, thr, 1.0, 1.0, 'positive')
            sn_a, ev_a = nb.call('extract_multichannel_snippets', mat, ev, fs, 1.5, 2.5)
            sn_b, ev_b = M.snippets(mat, ev, fs, 1.5, 2.5)
            compare_arrays(g, 'extract_multichannel_snippets (cell 131): snippets', sn_a, sn_b)
            compare_arrays(g, 'extract_multichannel_snippets (cell 131): valid events', ev_a, ev_b)
            if len(sn_a) == 0:
                record(g, 'event functions', True, 0.0, 'no events on this data', status='NOTE')
                return
            compare_arrays(g, 'make_local_bipolar (cell 131)', nb.call('make_local_bipolar', mat), M.local_bipolar(mat))
            al_a = nb.call('realign_snippets_to_raw_peak', sn_a, fs, 1.0)
            al_b = M.realign(sn_b, fs, 1.0)
            compare_arrays(g, 'realign_snippets_to_raw_peak (cell 131)', al_a, al_b)
            w_a = [nb.call('waveform_width_ms', sn_a[i, :, 0], fs) for i in range(min(50, len(sn_a)))]
            w_b = [M.width_ms(sn_b[i, :, 0], fs) for i in range(min(50, len(sn_b)))]
            compare_arrays(g, 'waveform_width_ms (cell 131)', w_a, w_b)
            bip_a, bip_b = nb.call('make_local_bipolar', al_a), M.local_bipolar(al_b)
            Xa, na = nb.call('extract_event_features', al_a, bip_a, fs)
            Xb, nb_ = M.event_features(al_b, bip_b, fs)
            compare_arrays(g, 'extract_event_features (cell 131): feature matrix', Xa, Xb)
            record(g, 'extract_event_features (cell 131): feature names', list(na) == list(nb_), 0.0)
            if len(Xa) >= 12:
                ra = nb.call('cluster_events_gmm', Xa)
                rb = M.cluster_events_gmm(Xb)
                compare_arrays(g, 'cluster_events_gmm (cell 131): labels', ra['labels'], rb['labels'])
                compare_arrays(g, 'cluster_events_gmm (cell 131): BIC per k', ra['bics'], rb['bics'], tol=1e-8)
        _()

        # ---- spike waveform clustering
        @guard(g, 'clustering')
        def _():
            ev = nb.call('detect_CAPs', mat[:, 0], 1.0, 2, 30)
            wv = np.array([mat[i - 20:i + 40, 0] for i in ev if 20 <= i < mat.shape[0] - 40])
            if len(wv) < 12:
                record(g, 'clustering', False, np.inf, 'fewer than 12 waveforms')
                return
            la, fa = nb.call('classify_spikes_kmeans', wv, 3)
            lb, fb = M.cluster_kmeans_raw(wv, 3)
            compare_arrays(g, 'classify_spikes_kmeans (cell 114): labels', la, lb)
            compare_arrays(g, 'classify_spikes_kmeans (cell 114): features', fa, fb)
            la, fa = nb.call('classify_spikes_gmm', wv, 3)
            lb, fb = M.cluster_gmm(wv, 3)
            compare_arrays(g, 'classify_spikes_gmm (cell 114): labels', la, lb)
            compare_arrays(g, 'classify_spikes_gmm (cell 114): features', fa, fb)
            la, fa = nb.call('classify_spikes_hdbscan', wv)
            lb, fb = M.cluster_hdbscan(wv)
            note = nb.hdbscan_shim or ''
            d, why = _num_diff(la, lb)
            record(g, 'classify_spikes_hdbscan (cell 114): labels', d == 0, d, note)
            compare_arrays(g, 'classify_spikes_hdbscan (cell 114): features', fa, fb)
            keep = [0, 1]
            ra = nb.call('reconstruct_signal_with_nan', wv, la, keep)
            rb = M.reconstruct_with_nan(wv, la, keep)
            compare_arrays(g, 'reconstruct_signal_with_nan (cell 120)', ra, rb)
        _()


def run_propagation(nb):
    """Cells 82 and 88 (lead/lag directionality, propagation index) on synthetic spike trains: volleys that travel
    along 8 electrodes plus background spikes, 3 minutes."""
    nb.load(82, 88)
    g = 'Propagation (cells 82, 88), synthetic spikes'
    rng = np.random.default_rng(3)
    order = list(range(8))
    pos = {c: c * 4.5 / 7 for c in order}
    dist = {(a, b): abs(pos[a] - pos[b]) for a in order for b in order if a < b}
    sp = {c: [] for c in order}
    for t in rng.uniform(0, 180000, 500):
        for c in order:
            sp[c].append(round(t + c * 0.8 + rng.normal(0, 0.1), 3))
    for c in order:
        sp[c] += list(np.round(rng.uniform(0, 180000, 200), 3))
        sp[c] = sorted(sp[c])

    @guard(g, 'directionality')
    def _():
        counts, _delays = nb.call('split_and_compute_directionality', {c: list(v) for c, v in sp.items()}, pos, dist,
                                  [0, 1, 2], 1, 7)
        mine, _d = M.directionality_by_period({c: np.asarray(v) for c, v in sp.items()}, order, pos, 7.0, 1.0, 3)
        ok, tot = True, 0
        for a, b in zip(counts, mine):
            ma, mb = {}, {}
            for d, v in a.items():
                x = ma.setdefault(round(d, 6), [0, 0])
                x[0] += v['positive']
                x[1] += v['negative']
            for d, v in b.items():
                x = mb.setdefault(round(d, 6), [0, 0])
                x[0] += v[0]
                x[1] += v[1]
            ok &= ma == mb
            tot += sum(sum(v) for v in ma.values())
        record(g, 'split_and_compute_directionality (cell 82): lead / lag counts per distance and period', ok, 0.0,
               f'3 periods, {tot} spike pairs')
    _()

    @guard(g, 'propagation index')
    def _():
        per_a, pi_a = nb.call('compute_rolling_pi', {c: list(v) for c, v in sp.items()}, pos, dist,
                              window_length_min=1, step_size_min=1, max_delay=2, bin_range=(-2, 2), bin_width=0.002)
        per_b, pi_b = M.notebook_pi({c: np.asarray(v) for c, v in sp.items()}, order, pos, 1.0, 1.0, 2.0, (-2.0, 2.0),
                                    0.002)
        worst = 0.0
        for pair, v in pi_a.items():
            d, why = _num_diff(v, pi_b[pair])
            worst = max(worst, d)
        record(g, 'compute_rolling_pi (cell 88): window starts', np.allclose(per_a, per_b), 0.0, f'{len(per_a)} windows')
        record(g, 'compute_rolling_pi (cell 88): PI of every pair and window', worst < 1e-12, worst,
               f'{len(pi_a)} pairs x {len(per_a)} windows')
    _()


def write_report(path, nb_path, datasets, extra=()):
    n_pass = sum(1 for r in RESULTS if r[2] == 'PASS')
    n_note = sum(1 for r in RESULTS if r[2] == 'NOTE')
    n_fail = sum(1 for r in RESULTS if r[2] == 'FAIL')
    lines = [f'# Notebook vs Nuemec Acquisition: differential test report',
             '',
             f'Date: {datetime.datetime.now():%Y-%m-%d %H:%M}  ',
             f'Notebook: `{os.path.basename(nb_path)}`  ',
             'Method: each function is taken from the notebook (only its `def`/`import` statements are executed), called '
             'on the same input as the ported function, and the outputs are compared number by number '
             '(relative tolerance 1e-9).  ',
             'Datasets: ' + '; '.join(f'**{k}** ({v[0].shape[0] / v[1]:.0f} s, {v[0].shape[1]} channels, {v[1]} Hz)'
                                      for k, v in datasets.items()) + '.',
             *extra,
             '', f'**Result: {n_pass} of {len(RESULTS)} comparisons identical, {n_fail} different, {n_note} noted '
             f'(known differences, explained in the table).**', '']
    groups = []
    for r in RESULTS:
        if r[0] not in groups:
            groups.append(r[0])
    for g in groups:
        lines += [f'## {g}', '', '| Comparison | Result | Largest difference | Note |', '|---|---|---|---|']
        for gg, name, st, d, note in RESULTS:
            if gg == g:
                lines.append(f'| {name} | {st} | {"0" if d == 0 else f"{d:.2e}"} | {note} |')
        lines.append('')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return n_pass, len(RESULTS), n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook', nargs='?', default=DEFAULT_NB)
    ap.add_argument('--rhs', default=os.path.join(os.path.dirname(os.path.dirname(HERE)), 'recordings',
                                                   '2026-10-27_c5_direct', '20k_wired.rhs'))
    ap.add_argument('--gui', default='', help='folder with the Neural GUI backend (Neurogram.py, autofilter.py) '
                    'to compare the processing pipeline as well')
    ap.add_argument('--out', default=os.path.join(HERE, f'report_{datetime.date.today():%Y%m%d}.md'))
    a = ap.parse_args()
    nb = Notebook(a.notebook)
    datasets = {'Synthetic (8 ch, spikes + artefacts)': (synth(), 20000)}
    if os.path.exists(a.rhs):
        datasets['Real recording ' + os.path.basename(a.rhs)] = real_recording(a.rhs)
    run_all(nb, datasets)
    run_propagation(nb)
    if a.gui and os.path.exists(os.path.join(a.gui, 'Neurogram.py')):
        import compare_with_gui
        compare_with_gui.run_gui(a.gui, datasets)
    extra = []
    if a.gui and any(r[0].startswith('GUI: ') for r in RESULTS):
        import subprocess
        try:
            rev = subprocess.run(['git', '-C', a.gui, 'log', '-1', '--format=%h, %ad'], capture_output=True, text=True,
                                 timeout=10).stdout.strip()
        except Exception:                                   # noqa: BLE001
            rev = ''
        extra = ['', '**Neural GUI part ("GUI:" sections).** The backend (`Neurogram.py`, `autofilter.py` of '
                 'neural-processing-utils' + (f', commit {rev}' if rev else '') + ') is called on the same data as '
                 '`nuemec_acq/processing.py` in offline mode. Numbers agree to 1e-5 of the signal range because our '
                 'filtered and referenced signals are stored as float32. NOTE rows are differences that are known and '
                 'explained (some are defects of the GUI code, see the notes); they are not counted as failures.']
    p, n, nfail = write_report(a.out, a.notebook, datasets, extra)
    for g, name, st, d, note in RESULTS:
        print(f'{st:4}  {g[:22]:22}  {name}  [{d:.1e}] {note}')
    print(f'\n{p}/{n} identical, {nfail} different; report: {a.out}')
    sys.exit(0 if nfail == 0 else 1)


if __name__ == '__main__':
    # run through the importable module so that compare_with_gui shares this module's RESULTS list
    import compare_with_notebook
    compare_with_notebook.main()
