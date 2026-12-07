"""Propagation-coherence detector checks (headless).

1. Online == Offline: the same recording window streamed in random-size chunks through Pipeline.process() and
   processed at once by run_offline() gives identical spikes (times, amplitudes, waveforms) and identical events.
2. Existing detectors unchanged: for 'Neural GUI (find_peaks)' and 'Notebook CAP (z-score)', online and offline,
   this version gives the same spikes as the committed version (git HEAD), extracted to a temporary folder.
3. Window: the Data Processing window, offline, with the new method selected, renders every tab and exports the PDF.

usage: python test_pcd.py recording.(rhs|parquet) [start_s] [dur_s]
"""
import os
import subprocess
import sys
import tempfile
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from nuemec_acq import processing as P  # noqa: E402
from nuemec_acq.rhs_read import ParquetFile, RhsFile  # noqa: E402


def load(path, start, dur):
    rf = ParquetFile(path) if path.endswith('.parquet') else RhsFile(path)
    return rf, rf.read(start, dur).astype(np.float32)


def run(x, fs, method, online, chunks=None, mod=P):
    p = mod.Pipeline(x.shape[1], fs)
    p.ref = 'Median'
    p.det['method'] = method
    p.rebuild()
    if online:
        i = 0
        for m in chunks:
            p.process(x[i:i + m], i)
            i += m
        p.flush_detector()                     # v0.9.17: the coherence comes back from worker processes later
        while p.poll_detector(timeout=0.1):
            pass
    else:
        p.run_offline(x)
    return p


def spikes(p):
    return [(p.times(k).copy(), p.amplitudes(k).copy(), np.array(list(p.waves[k]))) for k in range(p.nout)]


def same(a, b):
    return all(np.array_equal(ta, tb) and np.array_equal(aa, ab) and np.array_equal(wa, wb)
               for (ta, aa, wa), (tb, ab, wb) in zip(a, b)) and len(a) == len(b)


def main():
    path = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    rf, x = load(path, start, dur)
    fs = int(rf.fs)
    rng = np.random.default_rng(0)
    chunks, n = [], 0
    while n < len(x):
        chunks.append(int(rng.integers(50, 4000))); n += chunks[-1]
    ok = True

    # 1. online == offline
    on = run(x, fs, P.DETECTORS[2], True, chunks)
    off = run(x, fs, P.DETECTORS[2], False)
    s_on, s_off = spikes(on), spikes(off)
    eq = same(s_on, s_off) and on.pcd_events == off.pcd_events
    ok &= eq
    print(f'1. propagation coherence, online (random chunks) vs offline: {len(off.pcd_events)} events, '
          f'{sum(len(t) for t, _, _ in s_off)} spikes, identical: {eq}')

    # 2. existing detectors unchanged against git HEAD
    tmp = tempfile.mkdtemp()
    subprocess.run(f'git -C "{ROOT}" archive HEAD nuemec_acq | tar -x -C "{tmp}"', shell=True, check=True)
    code = ('import sys, numpy as np; sys.path.insert(0, sys.argv[1]); from nuemec_acq import processing as P; '
            'x = np.load(sys.argv[2]); ch = [int(c) for c in sys.argv[4].split(",")]; out = {}\n'
            'for mi in (0, 1):\n'
            '  for online in (0, 1):\n'
            '    p = P.Pipeline(x.shape[1], int(sys.argv[3])); p.ref = "Median"; p.det["method"] = P.DETECTORS[mi]; p.rebuild()\n'
            '    if online:\n'
            '      i = 0\n'
            '      for m in ch: p.process(x[i:i + m], i); i += m\n'
            '    else: p.run_offline(x)\n'
            '    for k in range(p.nout): out[f"{mi}_{online}_{k}_t"] = p.times(k); out[f"{mi}_{online}_{k}_a"] = p.amplitudes(k)\n'
            'np.savez(sys.argv[5], **out)\n')
    np.save(os.path.join(tmp, 'x.npy'), x)
    for tag, root in (('head', tmp), ('new', ROOT)):
        subprocess.run([sys.executable, '-c', code, root, os.path.join(tmp, 'x.npy'), str(fs), ','.join(map(str, chunks)),
                        os.path.join(tmp, f'{tag}.npz')], check=True)
    h, nw = np.load(os.path.join(tmp, 'head.npz')), np.load(os.path.join(tmp, 'new.npz'))
    eq2 = sorted(h.files) == sorted(nw.files) and all(np.array_equal(h[f], nw[f]) for f in h.files)
    ok &= eq2
    print(f'2. Neural GUI and Notebook CAP detectors, online and offline, same as git HEAD: {eq2} '
          f'({sum(len(h[f]) for f in h.files if f.endswith("_t"))} spikes compared)')

    # 3. the window with the new method
    from PySide6 import QtWidgets
    from nuemec_acq import proc_window as PW

    class Main(QtWidgets.QMainWindow):
        nch = None
        fs = None
        folder = tmp

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = PW.ProcessingWindow(Main())
    w.mode.setCurrentIndex(1)
    w.rf = rf
    w.o_start.setMaximum(rf.duration)
    w.o_dur.setMaximum(rf.duration)
    w.o_start.setValue(start)
    w.o_dur.setValue(min(dur, 10.0))
    w.configure(len(rf.names), fs, _force=True)
    w.ref.setCurrentText('Median')
    w.d_method.setCurrentText(P.DETECTORS[2])
    w.apply_timer.stop()
    w.apply()                                  # Offline: propagation coherence finishes in the background
    while w.pipe.map_backlog():
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    shown = [lb.text() for lb, wd in w.d_rows if not lb.isHidden()]
    errors = []
    for i in range(w.tabs.count()):
        try:
            w.tabs.setCurrentIndex(i)
            app.processEvents()
            w.refresh(force_heavy=True)
            app.processEvents()
        except Exception as e:                 # noqa: BLE001
            errors.append(f'{w.tabs.tabText(i)}: {e!r}')
    pdf = os.path.join(tmp, 'export.pdf')
    try:
        w._write_pdf(pdf, False)
        if not os.path.getsize(pdf):
            errors.append('PDF empty')
    except Exception as e:                     # noqa: BLE001
        errors.append(f'PDF: {e!r}')
    ok &= not errors
    print(f'3. window: settings shown {shown}; {w.pipe.nout} channels, {len(w.pipe.pcd_events)} events; '
          f'tabs rendered with errors: {errors or "none"}')
    print('ALL OK' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
