"""Propagation-coherence detector (no noise estimate): finds activity that travels along a multi-ring nerve cuff.

For every candidate travel time T across the electrode array (both directions) the referenced channels, in
electrode order, are delayed by their expected arrival time and compared with the semblance

    C_T[n] = sum_W (sum_i x_i[n - lag_i])^2 / ( N * sum_W sum_i x_i[n - lag_i]^2 )      (0..1)

which is 1 when every electrode carries the same waveform with that delay pattern and about 1/N for noise. C is a
ratio of energies, so scaling the signal or the noise does not change it: the threshold is a fixed number, not a
multiple of sigma, and no statistics are kept. An event is reported when the best non-zero T reaches `theta` and
beats T = 0 (simultaneous on every electrode = interference, not propagation). The output depends only on the
last t_max + W samples, so a stream processed in chunks gives exactly the same events as the whole recording.
The false-alarm rate is fixed by the design (window, threshold, array), e.g. about 0.1 events/s at theta 0.6 with
a 1 ms window on 8 electrodes, 300-3000 Hz, median reference, measured on white noise and on a control cuff.
"""
import collections

import numpy as np

from . import workers as WK


def coherence(X, n, lag, W, N, h0):
    """C for the last n samples of X, which starts with H + W - 1 samples of history (H = t_max + W). Returns, per
    sample, the best non-zero hypothesis hb, its coherence cm and the T = 0 coherence c0: the same numbers as the
    one-process code of v0.9.16 (every sample is computed from X alone, in the same order). Runs in a worker."""
    G = W - 1
    X2 = X * X
    L = len(X)
    SQ = np.zeros_like(X)                              # energy of the last W samples, per channel
    for w in range(W):
        SQ[W - 1:] += X2[W - 1 - w: L - w]
    H = L - G - n
    Pb = H + np.arange(G + n)                          # the W - 1 samples before the new ones, and the new ones
    nh = len(lag)
    B = np.zeros((nh, G + n))
    for i in range(N):
        B += X[Pb[None, :] - lag[:, i:i + 1], i]
    P = Pb[G:]
    den = np.zeros((nh, n))
    for i in range(N):
        den += SQ[P[None, :] - lag[:, i:i + 1], i]
    B2 = B * B
    num = np.zeros((nh, n))
    for w in range(W):
        num += B2[:, W - 1 - w: W - 1 - w + n]
    C = num / (N * den + 1e-30)
    c0 = C[h0].copy()
    C[h0] = -1.0                                       # T = 0 is never an event
    hb = np.argmax(C, 0)
    cm = C[hb, np.arange(n)]
    return cm, hb, c0


class PCD:
    BLOCK = 8192                                           # samples per job at most (memory)
    MIN_PART = 2048                                        # a long chunk is split in parts of at least this

    def __init__(self, n_el, fs, span_mm=4.5, v_min=1.0, win_ms=1.0, theta=0.6, dead_ms=2.0, workers=None):
        self.N, self.fs, self.span_mm = int(n_el), float(fs), float(span_mm)
        self.t_max = max(1, int(np.ceil(span_mm * 1e-3 / v_min * fs)))      # slowest travel time, samples
        self.Ts = np.arange(-self.t_max, self.t_max + 1)
        i = np.arange(self.N)
        d = np.zeros((len(self.Ts), self.N), np.int64)    # arrival delay of electrode i for hypothesis T
        for h, T in enumerate(self.Ts):
            f = i if T >= 0 else (self.N - 1 - i)
            d[h] = np.round(f * abs(T) / max(self.N - 1, 1)).astype(np.int64)
        self.delay = d
        self.lag = self.t_max - d
        self.h0 = self.t_max                               # index of T = 0
        self.W = max(1, int(round(win_ms * 1e-3 * fs)))
        self.theta, self.theta_off = float(theta), float(theta) - 0.1
        self.dead = max(1, int(round(dead_ms * 1e-3 * fs)))
        self.H = self.t_max + self.W                        # samples of history needed
        # v0.9.17: the coherence is computed in worker processes (workers.py), each job a stretch of samples with
        # its own history (H + W - 1 samples before it), so jobs are independent and run at once; the events are
        # found here, in order. Same events as before (tests/test_pcd_mp.py).
        self.xh = np.zeros((self.H + self.W - 1, self.N))  # history for the next job (zeros at the start, as before)
        self.pool = WK.Pool(workers)
        self.jobs = collections.deque()                    # (future, n) in order
        self.fed = 0                                       # samples submitted
        self.seen = 0
        self.in_ev, self.best = False, None                # best = [n, h, c, c0]
        self.last_emit = -10 ** 15
        self.prev = -1                                     # last sample index examined while in an event

    def velocity(self, T):
        """m/s; positive = from the first electrode towards the last."""
        return np.sign(T) * self.span_mm * 1e-3 / (abs(T) / self.fs) if T else np.inf

    def first_arrival(self, n_best):
        """Sample (relative to the detector's first sample) of the arrival at the first electrode reached."""
        return n_best - self.t_max - (self.W - 1) // 2

    def submit(self, y):
        """Send the referenced samples y (n, N), in electrode order, to the workers (returns at once)."""
        y = np.asarray(y, np.float64)
        n = len(y)
        if not n:
            return
        k = max(1, min(self.pool.workers, n // self.MIN_PART))
        for a, b in WK.split(n, k):
            for s in range(a, b, self.BLOCK):
                part = y[s:min(b, s + self.BLOCK)]
                X = np.vstack([self.xh, part])
                self.xh = X[-(self.H + self.W - 1):]
                self.jobs.append((self.pool.submit(coherence, X, len(part), self.lag, self.W, self.N, self.h0),
                                  len(part)))
                self.fed += len(part)

    def collect(self, wait=False, timeout=None):
        """Events of the finished jobs, in order: [(n_best, T, coherence, c0, h)], n_best counted from the
        detector's first sample; events are emitted once they are complete. wait: all jobs."""
        out = []
        while self.jobs:
            f, n = self.jobs[0]
            if not wait and timeout and not f.done():
                try:
                    f.result(timeout=timeout)
                except Exception:
                    pass
                timeout = None
            if not wait and not f.done():
                break
            self.jobs.popleft()
            cm, hb, c0 = f.result()
            out += self._events(cm, hb, c0, n)
        return out

    def backlog(self):
        return len(self.jobs)

    def close(self):
        self.pool.close()

    def process(self, y):
        """y: (n, N) referenced signal in electrode order. Returns its events (waits for them): the same as
        submit + collect(wait=True)."""
        self.submit(y)
        return self.collect(wait=True)

    def _events(self, cm, hb, c0, n):
        """The event logic of v0.9.16's _block, on the coherence of the next n samples."""
        start = self.seen
        self.seen += n
        valid_from = self.H + self.W                       # history filled
        events = []
        cand = np.flatnonzero(cm >= self.theta_off)
        for j in cand:
            cur = start + j
            if cur < valid_from:
                continue
            if self.in_ev and cur != self.prev + 1:        # the sample after prev fell below theta_off
                events.append(self._emit())
            c, h, z = cm[j], hb[j], c0[j]
            if not self.in_ev:
                if c >= self.theta and c > z and cur - self.last_emit >= self.dead:
                    self.in_ev, self.best = True, [cur, h, c, z]
            else:
                if c > self.best[2] and c > z:
                    self.best = [cur, h, c, z]
                if cur - self.best[0] >= self.dead:
                    events.append(self._emit())
            self.prev = cur
        if self.in_ev and self.prev != start + n - 1:
            events.append(self._emit())
        return events

    def _emit(self):
        n, h, c, z = self.best
        self.in_ev, self.last_emit = False, n
        return (int(n), int(self.Ts[h]), float(c), float(z), int(h))
