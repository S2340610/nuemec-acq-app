"""Checks for the heavy detectors in worker processes (v0.9.16-17), headless.

1. Maps computed in parts (one per worker, joined) vs the one-process code of v0.9.15 (old mapdet.py given as
   argument): GCC-PHAT and beamforming bit for bit; cross-correlation (the pairs' sums added in a different
   order) to rounding; detections of every 5 s piece of a recording identical.
2. Propagation coherence in worker processes vs the one-process code (old pcd.py): identical events, on the
   recording and on 32-channel noise, whole and in random chunks.
3. Speed: seconds of recording per second of computing, 8 and 32 electrodes, one process vs the workers.
4. close() while jobs run returns at once and leaves no worker process.

usage: python test_mapdet_mp.py old_mapdet.py old_pcd.py recording.(rhs|parquet) [start_s] [dur_s]"""
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

from nuemec_acq import mapdet as MD  # noqa: E402
from nuemec_acq import workers as WK  # noqa: E402
from nuemec_acq.pcd import PCD  # noqa: E402
from nuemec_acq.rhs_read import ParquetFile, RhsFile  # noqa: E402

FS = 20000.0
PRM = dict(v_min=0.6, xc_win_ms=10.0, xc_thr=6.75, gc_win_ms=20.0, gc_thr=7.01, gc_zl_ms=0.15, bf_bin_ms=0.5,
           bf_smooth_ms=0.5, bf_thr=27.1, sep_ms=4.0, piece_s=5.0)
PC = dict(span_mm=4.5, v_min=0.6, win_ms=2.0, theta=0.48, dead_ms=2.0)


def load_old(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parts_map(pool, method, y, pos):
    futs = [pool.submit(MD.map_part, method, y, pos, FS, PRM, p) for p in MD._parts(method, y, pos, FS, PRM, pool.workers)]
    return MD.join_parts(method, [f.result() for f in futs])


def main():
    OLD = load_old(sys.argv[1], 'old_mapdet')
    OLDP = load_old(sys.argv[2], 'old_pcd')
    rf = ParquetFile(sys.argv[3]) if sys.argv[3].endswith('.parquet') else RhsFile(sys.argv[3])
    start = float(sys.argv[4]) if len(sys.argv) > 4 else 6890.0
    dur = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
    x = rf.read(start, dur).astype(np.float64)
    from scipy import signal
    sos = signal.butter(4, (300, 3000), 'bandpass', fs=FS, output='sos')
    rec = signal.sosfilt(sos, x, axis=0)
    rec = rec - np.median(rec, 1, keepdims=True)
    rng = np.random.default_rng(1)
    ok = True
    pool = WK.Pool()
    max_s, rows = MD.slowness_grid(PRM['v_min'])
    # 1a. maps
    for N in (8, 32):
        y = rng.normal(0, 5, (int(2.4 * FS), N))
        pos = np.arange(N) * 0.0045 / (N - 1)
        for m in MD.METHODS:
            E = parts_map(pool, m, y, pos)[0]
            Eo = OLD.compute_map(m, y, pos, FS, PRM)[0]
            if m == 'xcorr':
                rel = float(np.max(np.abs(E - Eo)) / np.max(np.abs(Eo)))
                good = rel < 1e-12
                print(f'1a. {m:5s} N={N:2d} map in {pool.workers} parts: max difference {rel:.1e} of the map  {good}')
            else:
                good = np.array_equal(E, Eo)
                print(f'1a. {m:5s} N={N:2d} map in {pool.workers} parts: bit for bit equal {good}')
            ok &= good
    # 1b. detections on the recording, piece by piece
    N = rec.shape[1]; pos = np.arange(N) * 0.0045 / (N - 1)
    piece, pad = int(5 * FS), int(0.2 * FS)
    for m in MD.METHODS:
        same, nd = True, 0
        for c in range(0, len(rec) - piece - pad, piece):
            a = max(0, c - pad); y = rec[a:c + piece + pad]
            E, ta, sa = parts_map(pool, m, y, pos)
            new = MD.detect_from_map(m, E, ta, sa, y, a, c, c + piece, pos, FS, PRM, 20)
            old = OLD.detect_piece(m, y, a, c, c + piece, pos, FS, PRM, 20)
            nd += len(old)
            same &= len(new) == len(old) and all(
                e1[0] == e2[0] and e1[1] == e2[1] and abs(e1[2] - e2[2]) <= 1e-9 * max(1.0, abs(e2[2]))
                and [(k, t) for k, t, *_ in e1[3]] == [(k, t) for k, t, *_ in e2[3]] for e1, e2 in zip(new, old))
        print(f'1b. {m:5s} recording ({N} el, {dur:.0f} s): {nd} detections, identical to one-process code: {same}')
        ok &= same
    # 2. propagation coherence
    noise = rng.normal(0, 5, (int(10 * FS), 32))
    for name, y, th in (('recording', rec, 0.48), ('recording', rec, 0.25), ('noise 32 ch', noise, 0.48),
                        ('noise 32 ch', noise, 0.12)):
        pc = dict(PC, theta=th)
        old = OLDP.PCD(y.shape[1], FS, **pc).process(y)
        new = PCD(y.shape[1], FS, **pc).process(y)
        p = PCD(y.shape[1], FS, **pc); chunked, i = [], 0
        while i < len(y):
            m = int(rng.integers(50, 6000)); p.submit(y[i:i + m]); chunked += p.collect(); i += m
        chunked += p.collect(wait=True); p.close()
        good = new == old and chunked == old
        print(f'2. PC {name}, theta {th}: {len(old)} events; workers whole {new == old}, workers in random chunks {chunked == old}')
        ok &= good
    pool.close()
    # 3. speed
    for N in (8, 32):
        pos = np.arange(N) * 0.0045 / (N - 1)
        y = rng.normal(0, 5, (int(30.4 * FS), N))
        for m in MD.METHODS:
            t = time.perf_counter(); OLD.detect_piece(m, y[:int(5.4 * FS)], 0, pad, pad + piece, pos, FS, PRM, 20)
            one = 5 / (time.perf_counter() - t)
            d = MD.MapDetector(m, N, FS, 4.5, PRM, 20)
            d.feed(y[:int(0.5 * FS)]); d.flush(); d.collect(wait=True)          # start the processes
            d2 = MD.MapDetector(m, N, FS, 4.5, PRM, 20); d2.pool, d.pool = d.pool, d2.pool
            t = time.perf_counter(); d2.feed(y); d2.flush(); d2.collect(wait=True); tot = time.perf_counter() - t
            t = time.perf_counter(); d3 = MD.MapDetector(m, N, FS, 4.5, PRM, 20); d3.pool, d2.pool = d2.pool, d3.pool
            d3.feed(y[:int(5.4 * FS)]); d3.flush(); d3.collect(wait=True); lat = time.perf_counter() - t
            for dd in (d, d2, d3):
                dd.close()
            print(f'3. {m:5s} N={N:2d}: one process {one:5.2f}x real time -> {WK.WORKERS} workers {30 / tot:5.2f}x '
                  f'(one 5 s piece ready in {lat:.1f} s)')
        t = time.perf_counter(); OLDP.PCD(N, FS, **PC).process(y[:int(5 * FS)]); one = 5 / (time.perf_counter() - t)
        p = PCD(N, FS, **PC); p.process(y[:int(0.5 * FS)])
        t = time.perf_counter(); p.process(y); tot = time.perf_counter() - t; p.close()
        print(f'3. PC    N={N:2d}: one process {one:5.2f}x real time -> {WK.WORKERS} workers {len(y) / FS / tot:5.2f}x')
    # 4. close while busy
    d = MD.MapDetector('xcorr', 32, FS, 4.5, PRM, 20)
    d.feed(rng.normal(0, 5, (int(15.4 * FS), 32)))
    time.sleep(3)
    t = time.perf_counter(); d.close(); dt = time.perf_counter() - t
    time.sleep(1)
    left = mp.active_children()
    print(f'4. close() while busy: {dt * 1000:.0f} ms, worker processes left: {len(left)}')
    ok &= dt < 2 and not left
    print('ALL OK' if ok else 'FAILED')


if __name__ == '__main__':
    main()
