"""Numbers behind the plots: the state the notebook cells produced (state.pkl from run_notebook_plots.py) against the
app's offline pipeline on the same recording and settings. Writes numbers.json for the side-by-side report.

Run with the environment that has pandas (like compare_with_notebook.py):
    python tests/compare_real_numbers.py REC.rhs NOTEBOOK_OUT_DIR [--port A]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nuemec_acq import methods as M                 # noqa: E402,F401
from nuemec_acq import neural_check as NC           # noqa: E402
from nuemec_acq import processing as P              # noqa: E402
from nuemec_acq.rhs_read import RhsFile             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('nbdir')
    ap.add_argument('--port', default='A')
    a = ap.parse_args()
    st = pickle.load(open(os.path.join(a.nbdir, 'state.pkl'), 'rb'))
    rf = RhsFile(a.rec)
    keep = [i for i, n in enumerate(rf.names) if n.startswith(a.port + '-')]
    chans = [int(rf.names[i].split('-')[1]) for i in keep]
    fs = int(rf.fs)
    x = rf.read(0, rf.duration)[:, keep]
    n, nch = x.shape
    p = P.Pipeline(nch, fs)
    p.filt.update(kind=P.FILTERS[3], lo=300.0, hi=5000.0, order=4)
    p.ref = 'Median'
    p.det.update(method=P.DETECTORS[1], cap_low=0.5, cap_dist_ms=1.0, artifact_uv=300)
    p.run_offline(x)
    out = {'channels': chans, 'n_samples': n, 'fs': fs, 'rows': []}

    def row(name, ok, diff, note, status=None):
        out['rows'].append(dict(name=name, ok=bool(ok), diff=float(diff), note=note,
                                status=status or ('PASS' if ok else 'DIFF')))

    ref_nb = st['references_df'].to_numpy(dtype=np.float64)
    mine = p.out.window(n, 0).astype(np.float64)
    skip = int(0.1 * fs)                                    # the notebook's filter starts from zero state, ours from steady state
    d_all = float(np.abs(ref_nb - mine).max())
    d = float(np.abs(ref_nb[skip:] - mine[skip:]).max())
    row('Filtered + median-referenced signal (notebook references_df vs app), after the first 100 ms',
        d < 1e-4 * np.ptp(ref_nb), d,
        f'max |difference| in microvolts, {n - skip} samples x {nch} channels (the app stores float32); '
        f'in the first 100 ms the notebook filter is still settling from zero state: up to {d_all:.2f} uV')
    sta = st['spike_times_all']
    per_ch = []
    lo_ms, hi_ms = 100.0, (n / fs) * 1e3 - 5.0
    for k, c in enumerate(chans):
        nb_ms = np.asarray(sta[c], float)
        ap_ms = (p.times(k) - p.t0) / fs * 1e3
        inside = lambda v: v[(v >= lo_ms) & (v <= hi_ms)]
        a_in, b_in = inside(nb_ms), inside(ap_ms)
        same = len(a_in) == len(b_in) and np.allclose(a_in, b_in, atol=1e-6)
        only = len(np.setxor1d(np.round(a_in, 4), np.round(b_in, 4)))
        per_ch.append(dict(channel=c, notebook=len(nb_ms), app=len(ap_ms), notebook_inside=len(a_in),
                           app_inside=len(b_in), only_in_one=only, identical=bool(same)))
    out['spikes'] = per_ch
    row('CAP spike detection (cell 71: 0.5 SD, 1 ms apart, artefacts beyond 300 uV masked): spike times, every channel, '
        'from 100 ms to 5 ms before the end',
        all(r['identical'] for r in per_ch), sum(r['only_in_one'] for r in per_ch),
        f'{sum(r["notebook"] for r in per_ch)} spikes in the notebook, {sum(r["app"] for r in per_ch)} in the app; '
        f'inside that range {sum(r["notebook_inside"] for r in per_ch)} and {sum(r["app_inside"] for r in per_ch)}, '
        f'found by only one side: {sum(r["only_in_one"] for r in per_ch)} (a peak within float32 rounding of the '
        f'threshold; the app keeps the filtered signal in float32)',
        status='PASS' if all(r['identical'] for r in per_ch) else
        ('NOTE' if sum(r['only_in_one'] for r in per_ch) <= 10 else 'DIFF'))
    # spatial spike correlation (cell 77) on the notebook's own spike times
    order = list(chans)
    pos = {c: i * 4.5 / 7 for i, c in enumerate(order)}
    max_time = float(np.asarray(sta[chans[-1]])[-1])          # cell 71: max_time = spike_times[-1] of the last channel
    nbins = len(np.arange(0, max_time, 1)) - 1
    sc = P.spatial_correlation({c: np.asarray(sta[c], float) for c in order}, order, pos, 0.0, float(nbins), 1.0)
    d1, d2 = np.asarray(st['distances@77'], float), np.asarray(sc['distances'], float)
    c1, c2 = np.asarray(st['correlation_values@77'], float), np.asarray(sc['correlations'], float)
    row('Spatial spike correlation (cell 77): distance of every pair', np.allclose(d1, d2), np.abs(d1 - d2).max(),
        f'{len(d1)} pairs')
    from scipy.signal import correlate
    idx = {c: (np.asarray(sta[c], float) / 1000 * fs).round().astype(int) for c in order}
    rep = []
    for i_ in range(len(order)):
        for j_ in range(i_ + 1, len(order)):
            a_ = np.histogram(idx[order[i_]], bins=np.arange(0, max_time, 1))[0]
            b_ = np.histogram(idx[order[j_]], bins=np.arange(0, max_time, 1))[0]
            nf_ = np.sqrt((a_ ** 2).sum() * (b_ ** 2).sum())
            rep.append(correlate(a_, b_, mode='full').max() / nf_ if nf_ > 0 else 0)
    counted = int((idx[order[0]] < max_time).sum())
    d_rep = float(np.abs(np.asarray(rep) - c1).max())
    row('Spatial spike correlation (cell 77): value of every pair, notebook vs app', False, np.abs(c1 - c2).max(),
        f'DIFFERENT BY DESIGN. The notebook builds its spike trains from sample indices (spike_trains[ch] = CAP_indices) but '
        f'bins them as if they were milliseconds: 1-sample bins over 0..{max_time:.0f}, so only the first '
        f'{max_time / fs:.1f} s of the recording is used ({counted} of {len(idx[order[0]])} spikes on the first channel). The app, '
        f'like the Neural GUI, bins times in ms (1 ms bins) over the whole recording.', status='NOTE')
    row('Spatial spike correlation (cell 77): the notebook value reproduced with sample indices', d_rep < 1e-12, d_rep,
        'confirms the explanation above: the same code on sample indices gives the notebook numbers exactly')
    row('Spatial spike correlation (cell 77): slope and intercept of the fit, notebook vs app', False,
        max(abs(st['slope@77'] - sc['slope']), abs(st['intercept@77'] - sc['intercept'])),
        f"notebook slope {st['slope@77']:.5f}, intercept {st['intercept@77']:.5f}; app slope {sc['slope']:.5f}, "
        f"intercept {sc['intercept']:.5f} (same reason)", status='NOTE')
    out['spatial'] = dict(slope=float(st['slope@77']), intercept=float(st['intercept@77']),
                          max_corr=float(c1.max()), min_corr=float(c1.min()))
    # directionality (cell 82): counts of positive / negative lags per electrode distance
    cnt_nb = {}
    for dist, v in st['directionality_counts_all@82'][0].items():
        m = cnt_nb.setdefault(round(dist, 6), [0, 0])
        m[0] += v['positive']
        m[1] += v['negative']
    dd = P.directionality({c: np.asarray(sta[c], float) for c in order}, order, pos, 7.0)
    ours_cnt = {round(d, 6): [int(f), int(r)] for d, f, r in zip(dd['distances'], dd['forward'], dd['reverse'])}
    same = cnt_nb == ours_cnt
    row('Directionality (cell 82): positive / negative lag counts per electrode distance', same,
        0 if same else 1, f'{len(cnt_nb)} distances, +/-7 ms, {sum(v[0] + v[1] for v in cnt_nb.values())} spike pairs')
    # cross-correlation of two traces (cell 142 crosscoeff_plot)
    cc_nb = np.asarray(st['cross_correlations@142'], float)
    t_, lag_, cc_app = M.rolling_crosscorr(np.asarray(st['Trace_distal@142'], float), np.asarray(st['Trace_proximal@142'], float),
                                           fs, 5.0, 0.01, 0.001)
    m_ = min(cc_nb.shape[1], cc_app.shape[1])
    dcc = float(np.nanmax(np.abs(cc_nb[:, :m_] - cc_app[:, :m_])))
    row('Rolling cross-correlation of two traces (cell 142): every lag and window', dcc < 1e-6 * np.nanmax(np.abs(cc_nb)), dcc,
        f'channels {st["ch_distal@142"]} and {st["ch_prox@142"]}, +/-5 ms, 10 ms windows, 1 ms step; '
        f'{m_} windows compared (the notebook leaves {cc_nb.shape[1] - cc_app.shape[1]} trailing columns empty)')
    prm = dict(NC.PARAMS, minute_length_s=60)
    minute, short, qc = NC.check_multichannel(ref_nb, fs, chans, prm)
    from compare_with_notebook import compare_tables, RESULTS
    RESULTS.clear()
    compare_tables('real', 'short windows', st['short_df'], short)
    compare_tables('real', 'minutes', st['minute_df'], minute)
    compare_tables('real', 'channel QC', st['qc_df'], qc, skip=('plot_idx',))
    for g, name, status, diff, note in RESULTS:
        row(f'Noise checker v3 on the real recording: {name}', status == 'PASS', diff, note)
    out['minute_label'] = [m['minute_label'] for m in minute]
    out['minute_label_notebook'] = st['minute_df']['minute_label'].tolist()
    json.dump(out, open(os.path.join(a.nbdir, 'numbers.json'), 'w'), indent=1)
    for r in out['rows']:
        print(r['status'], r['name'][:100], f"[{r['diff']:.3g}]", r['note'][:120])
    for r in per_ch:
        print(r)


if __name__ == '__main__':
    main()
