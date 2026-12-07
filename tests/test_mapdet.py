"""Map detectors (cross-correlation, GCC-PHAT, beamforming; nuemec_acq/mapdet.py) and the updated propagation
coherence, headless.

1. Online == Offline: the same window streamed in random-size chunks through Pipeline.process() (map pieces are
   collected at the end with flush_detector + poll_detector, as Long recording mode does) and processed at once by
   run_offline() gives identical spikes (times, amplitudes, waveforms) and identical events, for every method.
2. Speed: seconds of computing per second of recording (offline, the whole window).
3. Window: the Data Processing window, offline, with each new method selected, renders every tab and exports the PDF.
4. Long recording mode in the window (2 s chunks, reading paused while map pieces are computed, last piece at the
   end): the same spikes and events as Offline on the same stretch; speed and peak memory.
(The maps and detections are checked against the velocity report's code in the semi-synthetic benchmark folder,
not here, because that code stays out of the app.)

usage: python test_mapdet.py recording.(rhs|parquet) [start_s] [dur_s] [long_s]
"""
import os
import resource
import sys
import tempfile
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from nuemec_acq import processing as P  # noqa: E402
from nuemec_acq.rhs_read import ParquetFile, RhsFile  # noqa: E402

METHODS = [P.DETECTORS[2]] + list(P.MAP_DETECTORS)


def load(path, start, dur):
    rf = ParquetFile(path) if path.endswith('.parquet') else RhsFile(path)
    return rf, rf.read(start, dur).astype(np.float32)


def run(x, fs, method, online, chunks=None):
    p = P.Pipeline(x.shape[1], fs)
    p.ref = 'Median'
    p.det['method'] = method
    p.rebuild()
    t = time.time()
    if online:
        i = 0
        for m in chunks:
            p.process(x[i:i + m], i)
            i += m
        p.flush_detector()
        while p.poll_detector(timeout=0.1):
            pass
    else:
        p.run_offline(x)
    return p, time.time() - t


def spikes(p):
    return [(p.times(k).copy(), p.amplitudes(k).copy(), np.array(list(p.waves[k]))) for k in range(p.nout)]


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(ta, tb) and np.array_equal(aa, ab) and np.array_equal(wa, wb)
                                    for (ta, aa, wa), (tb, ab, wb) in zip(a, b))


def main():
    path = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    rf, x = load(path, start, dur)
    fs = int(rf.fs)
    rng = np.random.default_rng(0)
    chunks, n = [], 0
    while n < len(x):
        chunks.append(int(rng.integers(50, 4000)))
        n += chunks[-1]
    ok = True
    print(f'{os.path.basename(path)}: {dur:g} s from {start:g} s, {x.shape[1]} channels, {fs} Hz, median reference')

    # 1 + 2
    for method in METHODS:
        on, t_on = run(x, fs, method, True, chunks)
        off, t_off = run(x, fs, method, False)
        ev_on = on.pcd_events if method == P.DETECTORS[2] else on.map_events
        ev_off = off.pcd_events if method == P.DETECTORS[2] else off.map_events
        eq = same(spikes(on), spikes(off)) and ev_on == ev_off and len(ev_off) > 0
        err = '' if on.mapdet is None else on.mapdet.error or off.mapdet.error
        ok &= eq and not err
        print(f'1. {method}: {len(ev_off)} events, {sum(len(on.times(k)) for k in range(on.nout))} spikes; online '
              f'(random chunks) == offline: {eq}{"; ERROR " + err if err else ""}')
        print(f'2.    computing: {t_off / dur:.2f} s per s offline, {t_on / dur:.2f} s per s online')
        for p in (on, off):
            if p.mapdet is not None:
                p.mapdet.close()

    # 3. the window with each new method
    from PySide6 import QtWidgets
    from nuemec_acq import proc_window as PW

    class Main(QtWidgets.QMainWindow):
        nch = None
        fs = None
        folder = tempfile.mkdtemp()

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
    for method in list(P.MAP_DETECTORS):
        w.d_method.setCurrentText(method)
        w.apply_timer.stop()
        t = time.time()
        w.apply()                              # returns at once; detection finishes in the background
        t_back = time.time() - t
        while w.pipe.map_backlog():
            app.processEvents()
            time.sleep(0.01)
        t_done = time.time() - t
        app.processEvents()
        shown = [lb.text() for lb, wd in w.d_rows if not lb.isHidden()]
        errors = []
        for i in range(w.tabs.count()):
            try:
                w.tabs.setCurrentIndex(i)
                app.processEvents()
                w.refresh(force_heavy=True)
                app.processEvents()
            except Exception as e:             # noqa: BLE001
                errors.append(f'{w.tabs.tabText(i)}: {e!r}')
        pdf = os.path.join(Main.folder, 'export.pdf')
        try:
            w._write_pdf(pdf, False)
            if not os.path.getsize(pdf):
                errors.append('PDF empty')
        except Exception as e:                 # noqa: BLE001
            errors.append(f'PDF: {e!r}')
        ok &= not errors and len(w.pipe.map_events) > 0
        print(f'3. window, {method}: settings shown {shown}; {len(w.pipe.map_events)} events; Run returned after '
              f'{t_back:.1f} s, detection done after {t_done:.1f} s; tabs rendered with errors: {errors or "none"}')

    # 4. Long recording mode
    long_s = float(sys.argv[4]) if len(sys.argv) > 4 else 120.0
    for method in list(P.MAP_DETECTORS):
        w._stop_stream()
        w.mode.setCurrentIndex(2)
        w.rf = rf
        w.o_start.setValue(start)
        w.o_dur.setValue(long_s)
        w.configure(len(rf.names), fs, _force=True)
        w._stop_stream()
        w.f_kind.setCurrentText(P.FILTERS[3])
        w.f_lo.setValue(300.0)
        w.f_hi.setValue(3000.0)
        w.ref.setCurrentText('Median')
        w.d_method.setCurrentText(method)
        w.apply_timer.stop()
        t = time.time()
        w.apply()                              # starts the stream
        waits = 0
        while w.stream_timer.isActive() or w.pipe.map_backlog():
            app.processEvents()
            if w.pipe.map_backlog() >= PW.MAP_BACKLOG:
                waits += 1
            time.sleep(0.005)
        dt = time.time() - t
        p = w.pipe
        q = P.Pipeline(len(rf.names), fs)
        q.filt.update(kind=P.FILTERS[3], lo=300.0, hi=3000.0)
        q.ref, q.order, q.c2c_mm = 'Median', list(p.order), p.c2c_mm
        q.det.update(p.det)
        q.rebuild()
        q.run_offline(rf.read(start, long_s).astype(np.float32), start=int(start * fs))
        eq = same(spikes(p), spikes(q)) and p.map_events == q.map_events
        ok &= eq and not p.mapdet.error
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == 'darwin' else 1e3)
        print(f'4. Long recording, {method}: {long_s:g} s streamed in {dt:.0f} s ({long_s / dt:.1f}x real time), '
              f'{len(p.map_events)} events, same as Offline: {eq}; reading paused {waits} times; peak memory so far '
              f'{mem:.0f} MB')
        q.mapdet.close()
    w._stop_stream()
    print('ALL OK' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
