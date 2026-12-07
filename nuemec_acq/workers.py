"""Worker processes for the heavy detectors (v0.9.17): the map methods (cross-correlation, GCC-PHAT, beamforming)
and propagation coherence; since v0.9.18 also the threshold and compound action potential detectors, for large
buffers only (processing.PEAK_POOL_MIN).

Processes, not threads: threads in one Python process share one lock, so they use about 1-2 cores and slow the
window. Each detector owns one Pool (WORKERS processes, started with spawn when the first job is submitted).
Closing it stops its processes at once, so changing a setting or quitting the app never waits for a job.
"""
import multiprocessing as mp
import os
import weakref
from concurrent.futures import ProcessPoolExecutor

WORKERS = max(1, min(6, (os.cpu_count() or 4) - 2))   # all cores but two (the window and the stream), at most 6
_LIVE = weakref.WeakSet()                              # open pools, so the app can stop them when it quits


class Pool:
    def __init__(self, workers=None):
        self.workers = int(workers or WORKERS)
        self.ex = None
        self.closed = False
        _LIVE.add(self)

    def submit(self, fn, *args):
        if self.ex is None:
            self.ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('spawn'))
        return self.ex.submit(fn, *args)

    def close(self):
        """Drop every job still waiting or running: the processes are stopped at once."""
        if self.closed:
            return
        self.closed = True
        _LIVE.discard(self)
        ex, self.ex = self.ex, None
        if ex is not None:
            for p in list((getattr(ex, '_processes', None) or {}).values()):
                try:
                    p.terminate()
                except Exception:
                    pass
            ex.shutdown(wait=False, cancel_futures=True)


def split(n, k):
    """k contiguous ranges [a, b) covering 0..n, as equal as possible (empty ranges left out)."""
    k = max(1, min(int(k), int(n)))
    e = [round(i * n / k) for i in range(k + 1)]
    return [(e[i], e[i + 1]) for i in range(k) if e[i + 1] > e[i]]


def shutdown_all():
    """Stop the worker processes of every open detector (the app calls this when it quits)."""
    for p in list(_LIVE):
        p.close()
