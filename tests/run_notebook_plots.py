"""Run the lab notebook's own plotting cells on a recording and save every figure they draw.

The notebook is a chain of cells that share variables (record, references_df, spike_times_all, ...). This builds the
state the first cells would produce (the recording filtered as the notebook does: 4th-order Butterworth band-pass
300-5000 Hz, then median reference), then executes the chosen cells in order with plt.show() replaced by "save the
figure as PNG". Cells that fail are reported, not hidden. The notebook is confidential: keep the output local.

Run with an environment that has numpy, scipy, scikit-learn, pandas, matplotlib, seaborn:
    python tests/run_notebook_plots.py REC.rhs OUT_DIR [--port A]
"""
import argparse
import ast
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
import types
import warnings

import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import matplotlib                                  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                    # noqa: E402
import pandas as pd                                # noqa: E402
from scipy import signal as sg                     # noqa: E402

from nuemec_acq.rhs_read import RhsFile            # noqa: E402

NB = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'Neural_check&analysis_Oct2026.ipynb')
# cells that draw something, in notebook order (raw cells 107-111, 124, 149 are disabled in the notebook itself)
# (cells 52-66 are the notebook's alternative referencing branches -- Laplacian, bipolar, tripolar -- that replace
#  references_df; the analysis cells after them are written for the median-referenced signal, so they are skipped)
CELLS = [10, 12, 26, 34, 36, 42, 46, 71, 77, 78, 82, 83, 88, 89, 93, 95, 102, 105, 114, 116, 120, 123, 128, 129, 131,
         134, 136, 138, 142, 145, 147]


SNAP = {77: ('distances', 'correlation_values', 'slope', 'intercept', 'channel_pairs'),
        82: ('directionality_counts_all', 'delay_storage_all', 'ordered_positions', 'electrode_distances'),
        88: ('periods_min', 'pi_dict'),
        142: ('cross_correlations', 'y_axis', 'Trace_distal', 'Trace_proximal', 'ch_prox', 'ch_distal')}
# (the notebook's compute_rolling_pi only accepts whole-minute windows, range() fails on a float, so a 60 s recording
#  has no complete window: its PI plot is empty and so is the app's; the PI code is compared on synthetic spikes in
#  compare_with_notebook.py)
EXTRAS = {}


class SysProxy:
    def __getattr__(self, k):
        return (lambda *a: None) if k == 'exit' else getattr(sys, k)


class Record(types.SimpleNamespace):
    """The attributes of the lab's Recording object that the cells use."""

    def __getattr__(self, k):
        raise AttributeError(f'record.{k} is not provided by this runner')


def build_state(rec_path, port, out):
    rf = RhsFile(rec_path)
    keep = [i for i, n in enumerate(rf.names) if n.startswith(port + '-')]
    chans = [int(rf.names[i].split('-')[1]) for i in keep]
    x = rf.read(0, rf.duration).astype(np.float64)[:, keep]          # RhsFile.read returns microvolts
    fs = int(rf.fs)
    names = [f'ch_{c}' for c in chans]
    index = pd.date_range('2025-01-01', periods=len(x), freq=pd.Timedelta(seconds=1 / fs))   # the notebook indexes by time
    original = pd.DataFrame(x.astype(np.float32), columns=names, index=index)
    sos = sg.butter(4, [300, 5000], 'bandpass', fs=fs, output='sos')
    filt = pd.DataFrame(sg.sosfilt(sos, x, axis=0).astype(np.float32), columns=names, index=index)   # record.filter('butter')
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    rec = Record(fs=fs, channels=list(chans), filter_ch=list(names), path=out, original=original, filtered=filt,
                 recording=filt, apply_filter='butter', detect_method='so_cfar', thresh_type='positive',
                 map_array=np.array(chans), ch_loc=list(range(len(chans))), num_rows=len(chans), num_columns=1,
                 Z_magnitude=None)
    return rec, chans, fs


def patches(chans):
    """Channel numbers and times the notebook hard-codes for its own devices, replaced for this recording."""
    n = len(chans)
    return {
        95: [(r'(?m)^on_pair\s*=\s*\(.*?\)', f'on_pair = ({chans[1]}, {chans[min(4, n - 1)]})'),
             (r'(?m)^off_pair\s*=\s*\(.*?\)', f'off_pair = ({chans[-2]}, {chans[-1]})')],
        136: [(r'(?s)(plot_spatial_footprints_all_clusters_with_positions\(\s*bip_snips,\s*labels,\s*channel_positions=)'
               r'np\.array\(channels\)', r'\1np.array(channels[:-1])')],       # the notebook passes n positions for n-1 pairs
        142: [(r'(?m)^ch_prox\s*=\s*\d+', f'ch_prox = {chans[0]}'), (r'(?m)^ch_distal\s*=\s*\d+', f'ch_distal = {chans[-1]}')],
        145: [(r'(?m)^t_singleplots\s*=\s*\[[^\]]*\]', 't_singleplots = [5, 20, 35, 50]')],
    }


def prepared_source(i, nb, order):
    src = ''.join(nb['cells'][i]['source'])
    for pat, rep in patches(order).get(i, []):
        src, k = re.subn(pat, rep, src, count=1)
        if not k:
            print(f'  (patch for cell {i} did not match: {pat[:50]})')
    src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith(('%', '!')))
    # the notebook fixes the electrode order of its own device; use the order of this recording
    src = src.replace("[28, 29, 30]", "[]").replace("['ch_28', 'ch_29', 'ch_30']", "[]")   # the notebook drops bad channels of its own device
    src = re.sub(r'(?m)^(\s*)correct_order\s*=\s*\[[^\]]*\]\s*(#.*)?$', r'\1correct_order = list(CORRECT_ORDER)', src)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--port', default='A')
    ap.add_argument('--cells', default='')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    nb = json.load(open(NB))
    rec, chans, fs = build_state(a.rec, a.port, out)
    ns = {'__name__': '__main__', 'record': rec, 'path': out, 'CORRECT_ORDER': chans, 'sys': SysProxy(),
          'fs': fs, 'port': f'Port {a.port}', 'load_raw': True, 'start_min': 0, 'dur_min': rec.original.shape[0] / fs / 60,
          'downsample': 1, 'map_path': None, 'day': 'rec', 'time_start': time.time(), 'time': time,
          'config_text': [], 'load_from_file': True, 'save_figure': True, 'np': np, 'pd': pd, 'plt': plt, 'sg': sg}
    # the imports of cell 2 (skip the ones this environment does not have or that open windows)
    src2 = '\n'.join(l for l in ''.join(nb['cells'][2]['source']).splitlines() if not l.strip().startswith(('%', '!')))
    for node in ast.parse(src2).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                exec(compile(ast.Module([node], []), 'cell2', 'exec'), ns)
            except Exception:                                       # noqa: BLE001
                pass
    ns['sys'] = SysProxy()
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    ns.update(KMeans=KMeans, DBSCAN=DBSCAN, PCA=PCA, GaussianMixture=GaussianMixture, StandardScaler=StandardScaler)
    try:
        import hdbscan                                              # noqa: F401
    except ImportError:
        from sklearn.cluster import HDBSCAN
        sys.modules['hdbscan'] = types.SimpleNamespace(HDBSCAN=HDBSCAN)
    plotly_figs = []
    try:
        import plotly.graph_objects as go
        go.Figure.show = lambda self, *a, **k: plotly_figs.append(self)
    except Exception:                                               # noqa: BLE001
        pass
    saved = []
    counter = {'cell': None, 'n': 0}

    def show(*args, **kw):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            counter['n'] += 1
            name = f'cell{counter["cell"]:03d}_{counter["n"]:02d}.png'
            fig.savefig(os.path.join(out, name), dpi=110, bbox_inches='tight')
            saved.append(name)
        plt.close('all')
    plt.show = show
    status = {}
    snaps = {}
    cells = [int(c) for c in a.cells.split(',')] if a.cells else CELLS
    for i in cells:
        counter['cell'], counter['n'] = i, 0
        t = time.time()
        try:
            src = prepared_source(i, nb, chans)
            trimmed = 0
            while True:                                             # a cell that ends in an unfinished statement
                try:
                    code = compile(src, f'<notebook cell {i}>', 'exec')
                    break
                except SyntaxError:
                    lines = src.splitlines()
                    if trimmed > 20 or len(lines) < 5:
                        raise
                    src, trimmed = '\n'.join(lines[:-1]), trimmed + 1
            with contextlib.redirect_stdout(io.StringIO()):
                exec(code, ns)
            show()                                                  # figures left open without plt.show()
            if i == 42:                                             # later cells may change references_df; keep this one
                ns['references_df_median'] = ns['references_df'].copy()
            for name in SNAP.get(i, ()):                            # results that the comparison needs, as the cell left them
                if name in ns:
                    snaps[f'{name}@{i}'] = ns[name]
            status[i] = ('ok', counter['n'], round(time.time() - t, 1),
                         (f'last {trimmed} unfinished lines of the cell dropped' if trimmed else '') +
                         (f'; {len(plotly_figs)} plotly figures not rendered' if plotly_figs else ''))
            for k, f in enumerate(plotly_figs):
                f.write_html(os.path.join(out, f'cell{i:03d}_plotly{k + 1}.html'))
            plotly_figs.clear()
        except BaseException as e:                                  # noqa: BLE001
            plt.close('all')
            tb = traceback.extract_tb(e.__traceback__)
            where = next((f'line {f.lineno}' for f in reversed(tb) if f.filename.startswith('<notebook')), '')
            status[i] = ('FAILED', counter['n'], round(time.time() - t, 1), f'{type(e).__name__}: {e} ({where})')
        print(i, *status[i], flush=True)
    for name, code in EXTRAS.items():
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(code, ns)
            snaps['periods_min_10s'], snaps['pi_dict_10s'] = ns['periods_min_10s'], ns['pi_dict_10s']
            print('extra', name, 'ok', flush=True)
        except Exception as e:                                      # noqa: BLE001
            print('extra', name, 'FAILED', type(e).__name__, e)
    json.dump({str(k): v for k, v in status.items()}, open(os.path.join(out, 'status.json'), 'w'), indent=1)
    # keep a few of the variables the comparison needs
    try:
        import pickle
        keep = {k: ns[k] for k in ('spike_times_all', 'references_df_median', 'minute_df', 'short_df', 'qc_df') if k in ns}
        keep['references_df'] = keep.pop('references_df_median')
        keep.update(snaps)
        pickle.dump(keep, open(os.path.join(out, 'state.pkl'), 'wb'))
    except Exception as e:                                          # noqa: BLE001
        print('state not saved:', e)


if __name__ == '__main__':
    main()
