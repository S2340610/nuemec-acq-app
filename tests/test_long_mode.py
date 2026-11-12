"""Long-recording mode checks (headless).

1. Same result: on a 60 s recording, streaming the file in chunks through Pipeline.process() gives the same
   filtered + referenced signal as Offline's run_offline (both causal), and the Neural Check built minute by
   minute while streaming equals neural_check.check_multichannel run on the whole referenced signal.
2. Memory: a long recording (made by repeating the 60 s file) is streamed in the window's Long recording mode;
   peak memory is reported next to what Offline would need.

usage: python test_long_mode.py rec.rhs [minutes_for_memory_test] [scratch_dir]
"""
import os
import resource
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PySide6 import QtWidgets

from nuemec_acq import neural_check as NC
from nuemec_acq import proc_window as PW
from nuemec_acq import processing as P
from nuemec_acq.rhs_read import RhsFile


class Main(QtWidgets.QMainWindow):
    nch = None
    fs = None
    folder = '/private/tmp'


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == 'darwin' else r / 1e3     # macOS: bytes, Linux: kB


def setup(w, rf, minute_s=30):
    w.mode.setCurrentIndex(2)
    w.rf = rf
    w.o_start.setMaximum(rf.duration)
    w.o_dur.setMaximum(rf.duration)
    w.o_dur.setValue(rf.duration)
    w.configure(len(rf.names), int(rf.fs), _force=True)
    w._stop_stream()
    w.f_kind.setCurrentText(P.FILTERS[3])
    w.f_lo.setValue(300.0)
    w.f_hi.setValue(3000.0)
    w.ref.setCurrentText('Mean')
    w._nc_tab().minute.setCurrentText(str(minute_s))
    w.apply_timer.stop()
    w.apply()                        # starts the stream


def run_stream(app, w):
    t = time.time()
    while w.stream_timer.isActive() or (w.nc_acc and w.nc_acc['futures']):
        app.processEvents()
        if not w.stream_timer.isActive():
            w._nc_minutes()
            time.sleep(0.01)
    return time.time() - t


def main():
    rec = sys.argv[1]
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 0
    scratch = sys.argv[3] if len(sys.argv) > 3 else '/private/tmp'
    app = QtWidgets.QApplication([])
    w = PW.ProcessingWindow(Main())
    rf = RhsFile(rec)
    fs, nch = int(rf.fs), len(rf.names)

    # ---------- 1. same result as Offline (both causal) on the 60 s file
    w.hist.setValue(rf.duration + 10)          # keep the whole minute so the signals can be compared
    setup(w, rf)
    run_stream(app, w)
    p = w.pipe
    streamed = p.out.window(p.out.count, 0).astype(np.float64)
    off = P.Pipeline(nch, fs)
    off.filt.update(kind=P.FILTERS[3], lo=300.0, hi=3000.0, order=4)
    off.ref = 'Mean'
    off.run_offline(rf.read(0, rf.duration))
    whole = off.out.window(off.out.count, 0).astype(np.float64)
    m = min(len(streamed), len(whole))
    d = float(np.abs(streamed[-m:] - whole[-m:]).max())
    print(f'1a. filtered + referenced signal, streamed vs offline: {m} samples x {nch} ch, largest difference {d:.2e} µV')

    tab = w._nc_tab()
    acc = w.long_nc_result(False)
    prm = dict(tab.prm, minute_length_s=30.0)
    minute, short, _qc = NC.check_multichannel(whole[-m:], fs, list(p.keys), prm)
    keys = ['neurality_score', 'adjacent_specificity', 'synchrony_score', 'focality', 'common_mode_fraction']
    ds = max(float(np.nanmax(np.abs(np.array([a[k] for a in acc['short']], float) - np.array([b[k] for b in short], float))))
             for k in keys)
    same_lab = [a['short_label'] for a in acc['short']] == [b['short_label'] for b in short]
    same_min = [a['minute_label'] for a in acc['minute']] == [b['minute_label'] for b in minute]
    print(f'1b. Neural Check minute by minute vs whole signal at once: {len(acc["minute"])} minutes, {len(acc["short"])} '
          f'windows; largest score difference {ds:.2e}; same window labels {same_lab}; same minute labels {same_min}')
    print(f'    spikes found while streaming: {sum(len(p.times(k)) for k in range(p.nout))}')

    # ---------- 2. memory on a long file
    if minutes > 0:
        path = os.path.join(scratch, f'long_{int(minutes)}min.rhs')
        if not os.path.exists(path):
            size = os.path.getsize(rec)
            data = rf.d.nbytes if hasattr(rf.d, 'nbytes') else rf.d.size * rf.block.itemsize
            head = size - data
            with open(rec, 'rb') as f:
                header, body = f.read(head), f.read()
            with open(path, 'wb') as f:
                f.write(header)
                for _ in range(int(np.ceil(minutes * 60 / rf.duration))):
                    f.write(body)
        lf = RhsFile(path)
        before = peak_mb()
        w.hist.setValue(30)
        setup(w, lf, minute_s=60)
        dt = run_stream(app, w)
        p = w.pipe
        print(f'2. long file: {lf.duration / 60:.0f} min, {len(lf.names)} ch: streamed in {dt:.0f} s '
              f'({lf.duration / dt:.0f}x real time); peak memory {peak_mb():.0f} MB (was {before:.0f} MB before); '
              f'Offline would need about {lf.duration * lf.fs * len(lf.names) * PW.OFFLINE_BYTES_PER_SAMPLE / 1e9:.0f} GB')
        print(f'   Neural Check minutes: {len(w.nc_acc["minute"])}; spikes: {sum(len(p.times(k)) for k in range(p.nout))}')
    w.close()


if __name__ == '__main__':
    main()
