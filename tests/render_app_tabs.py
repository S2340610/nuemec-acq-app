"""Render the Data Processing tabs of the app (offline) on one recording, with the settings of the notebook run in
run_notebook_plots.py, and save each tab as a PNG for the side-by-side report.

Needs the app environment (PySide6). Usage:
    python tests/render_app_tabs.py REC.rhs OUT_DIR [--port A]
"""
import argparse
import json
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                      # noqa: E402
from PySide6 import QtWidgets                           # noqa: E402

from nuemec_acq import proc_window as PW                # noqa: E402
from nuemec_acq import processing as P                  # noqa: E402
from nuemec_acq.rhs_read import RhsFile                 # noqa: E402


class SubRf:
    """One port of a recording, shaped like RhsFile."""

    def __init__(self, rf, keep):
        self.rf, self.keep = rf, keep
        self.names = [rf.names[i] for i in keep]
        self.fs, self.duration, self.path = rf.fs, rf.duration, rf.path

    def read(self, start, dur):
        return self.rf.read(start, dur)[:, self.keep]


class Main(QtWidgets.QMainWindow):
    nch = None
    fs = None
    folder = '/private/tmp'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--port', default='A')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    app = QtWidgets.QApplication([])
    rf = RhsFile(a.rec)
    keep = [i for i, n in enumerate(rf.names) if n.startswith(a.port + '-')]
    sub = SubRf(rf, keep)
    w = PW.ProcessingWindow(Main())
    w.resize(1500, 950)
    w.mode.setCurrentIndex(1)
    w.rf = sub
    w.o_dur.setValue(min(60.0, sub.duration))
    w.configure(len(sub.names), int(sub.fs), _force=True)
    w.f_kind.setCurrentText(P.FILTERS[3])               # the notebook's record.filter('butter'), band 300-5000, N = 4
    w.f_lo.setValue(300.0)
    w.f_hi.setValue(5000.0)
    w.f_order.setCurrentText('4')
    w.zp.setChecked(False)                              # causal, as sosfilt in the notebook
    w.ref.setCurrentText('Median')
    w.d_method.setCurrentText(P.DETECTORS[1])           # notebook detect_CAPs
    w.d_cap.setValue(0.5)
    w.d_capd.setValue(1.0)
    w.d_art.setValue(300)
    w.show()
    w.apply()
    for _ in range(30):
        app.processEvents()
    w.timer.stop()                                      # the window's own background refresh would race with the
    w.htimer.stop()                                     # direct calls below (RollingPI is not thread-safe)
    if w.future is not None:
        w.future.result()
    for _ in range(10):
        app.processEvents()
    names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    idx = {n: i for i, n in enumerate(names)}
    info = {'channels': sub.names, 'labels': list(w.pipe.labels), 'port': a.port}

    def shot(tab_name, fname, setup=None, heavy_only=False):
        i = idx[tab_name]
        t = w.panels[i]
        w.tabs.setCurrentIndex(i)                       # this starts the window's own background job for the tab:
        if w.future is not None:                        # wait for it, so that our direct call below does not run
            w.future.result()                           # at the same time (the analyses keep state)
        for _ in range(10):
            app.processEvents()
        if setup:
            try:
                setup(t)
            except Exception as e:                       # noqa: BLE001
                info[fname + '_setup'] = f'{type(e).__name__}: {e}'
                print(fname, 'setup failed:', e)
        try:
            if t.heavy:
                t._last = None
                r = t.job()
                for _ in range(3):
                    if r == 'wait':
                        t._last = None
                        r = t.job()
                t.show(r)
            else:
                t.refresh()
        except Exception as e:                           # noqa: BLE001
            info[fname] = f'error: {type(e).__name__}: {e}'
            print(fname, info[fname])
        for _ in range(20):
            app.processEvents()
        t.grab().save(os.path.join(a.out, fname + '.png'))        # the tab only (its controls and plots)
        info.setdefault('shots', []).append([fname, tab_name])
        print('saved', fname, flush=True)
        return t

    def nc(t):
        t.win.setValue(60)
        t.minute.setValue(60)
        t.mode.setCurrentIndex(0)
    shot('Neural Check', 'app_neural_check', nc)
    for v in (2, 3, 4, 5):                              # the notebook's four minute-level plots (cell 46)
        shot('Neural Check', f'app_neural_check_view{v}', lambda t, v=v: (nc(t), t.qc_view.setCurrentIndex(v)))

    def nc_bi(t):
        t.mode.setCurrentIndex(1)
        t.on_a.setValue(2), t.on_b.setValue(5), t.off_a.setValue(7), t.off_b.setValue(8)
    shot('Neural Check', 'app_neural_check_bipolar', nc_bi)
    shot('Signal', 'app_signal')
    shot('Spectrogram', 'app_spectrogram')
    shot('Spike Detection', 'app_spike_detection')
    shot('Spike Raster', 'app_spike_raster')
    shot('Spatial Correlation', 'app_spatial_correlation')
    shot('Propagation', 'app_propagation')

    def clus(t):
        t.method.setCurrentText('Gaussian mixture')
        t.nc.setValue(10)
    shot('Clustering (notebook)', 'app_clustering_gmm', clus)
    shot('Firing Rate', 'app_firing_rate', lambda t: t.win.setValue(0))

    def ev(t):
        t.win.setValue(0)
        t.thr.setValue(1.0)
        t.pre.setValue(2.5)
        t.post.setValue(2.5)
        t.kmax.setValue(10)
    shot('Multichannel Events', 'app_events', ev)

    def cc(t):
        t.win.setValue(0)
        t.a.setValue(1), t.b.setValue(len(sub.names))
        t.lag.setValue(5.0)
        t.wsz.setValue(0.05)
        t.step.setValue(0.05)
        t.snap.setValue(5.0)
    shot('Cross-correlation', 'app_cross_correlation', cc)

    def pn(t):
        t.win.setValue(0)
        t.wmin.setValue(1.0)
        t.smin.setValue(1.0)
        t.maxd.setValue(7.0)
    shot('Propagation (notebook)', 'app_propagation_notebook', pn)
    json.dump(info, open(os.path.join(a.out, 'app_info.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
