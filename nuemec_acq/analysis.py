"""Real-time analysis like Intan RHX: spike detection (Spike Scope), ISI histograms, PSTHs, spectra.

Spike detection runs on every channel all the time, on a 300-6000 Hz (2nd-order) band-pass copy:
a spike is a threshold crossing (negative, positive or either), at least the dead time (1.5 ms) after the previous
one on that channel. The threshold is either automatic, -k x sigma with sigma the robust noise level
median(|x|)/0.6745 (Quiroga et al. 2004), or a manual value in µV per channel. A crossing whose
window (-pre_ms .. +post_ms) exceeds the artefact level anywhere is rejected instead.
Times are absolute sample indices since the start of the stream.
"""
import collections

import numpy as np
from scipy import signal

UV = 0.195


class SpikeDetector:
    def __init__(self, nch, fs, pre_ms=1.0, post_ms=2.0):
        self.nch, self.fs = nch, fs
        # 2nd order: a steeper causal filter rings after big spikes and re-crosses the threshold ~1.3 ms later
        self.sos = signal.butter(2, [300, min(6000, 0.45 * fs)], 'bandpass', fs=fs, output='sos')
        self.zi = np.zeros((len(self.sos), 2, nch))
        self.pre, self.post = int(round(pre_ms * fs / 1000)), int(round(post_ms * fs / 1000))
        self.buf = np.zeros((0, nch), np.float32)
        self.buf_start = 0
        self.k = 4.5
        self.manual = {}          # channel -> threshold in µV (sign gives the polarity for 'neg'/'pos')
        self.polarity = 'neg'     # 'neg', 'pos' or 'both'
        self.reject_uv = 500.0    # 0 = off
        self.dead = int(round(1.5e-3 * fs))  # 1.5 ms, as Wave_clus' default refractory period
        self.sigma = np.full(nch, np.nan)
        self.reset()

    def reset(self):
        self.times = [[] for _ in range(self.nch)]
        self.waves = [collections.deque(maxlen=500) for _ in range(self.nch)]
        self.rejected = np.zeros(self.nch, int)
        self.last = np.full(self.nch, -10 ** 12)

    def threshold(self, c):
        """Threshold of channel c in µV (negative for negative-going spikes)."""
        if c in self.manual:
            return self.manual[c]
        s = self.sigma[c] if np.isfinite(self.sigma[c]) else 20.0
        return self.k * s if self.polarity == 'pos' else -self.k * s

    def process(self, raw, start):
        """raw: (n, nch) uint16 starting at absolute sample `start`; filtered with the detector's own
        300-6000 Hz band-pass."""
        if not len(raw):
            return
        x = (raw.astype(np.float32) - 32768) * UV
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        self.process_uv(y, start)

    def process_uv(self, y, start):
        """y: (n, nch) µV already filtered by the caller (e.g. the user's display filter)."""
        if not len(y):
            return
        y = np.asarray(y, np.float32)
        if len(y) >= 200:  # robust noise level, smoothed over ~1 s
            s = np.median(np.abs(y), axis=0) / 0.6745
            a = min(1.0, len(y) / self.fs)
            self.sigma = np.where(np.isfinite(self.sigma), (1 - a) * self.sigma + a * s, s)
        if not len(self.buf):
            self.buf_start = start
        buf = np.concatenate([self.buf, y])
        L = len(buf)
        lo, hi = max(self.pre, 1), L - self.post
        if hi > lo:
            for c in range(self.nch):
                thr = self.threshold(c)
                v = buf[:, c]
                if self.polarity == 'both':
                    t = abs(thr)
                    hit = ((v[lo:hi] < -t) & (v[lo - 1:hi - 1] >= -t)) | ((v[lo:hi] > t) & (v[lo - 1:hi - 1] <= t))
                elif thr < 0:
                    hit = (v[lo:hi] < thr) & (v[lo - 1:hi - 1] >= thr)
                else:
                    hit = (v[lo:hi] > thr) & (v[lo - 1:hi - 1] <= thr)
                for i in np.flatnonzero(hit) + lo:
                    ab = self.buf_start + i
                    if ab - self.last[c] < self.dead:
                        continue
                    w = v[i - self.pre:i + self.post]
                    self.last[c] = ab
                    if self.reject_uv and np.abs(w).max() > self.reject_uv:
                        self.rejected[c] += 1
                        continue
                    self.times[c].append(ab)
                    self.waves[c].append(w.copy())
            keep = max(0, hi - self.pre)
        else:
            keep = 0
        self.buf = buf[keep:]
        self.buf_start += keep

    def rate(self, c, now, window_s=10.0):
        """Spikes per second on channel c over the last window_s (now = absolute sample index)."""
        t = np.asarray(self.times[c])
        span = min(window_s, max(now / self.fs, 1e-9))
        return np.count_nonzero(t > now - window_s * self.fs) / span


def isi_histogram(times, fs, max_ms=100.0, bin_ms=1.0):
    t = np.asarray(times, float) / fs
    isi = np.diff(t) * 1e3
    edges = np.arange(0, max_ms + bin_ms, bin_ms)
    counts, _ = np.histogram(isi, edges)
    stats = dict(n_spikes=len(t), mean_rate=(len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0,
                 refractory_violations=float(np.mean(isi < 2.0)) if len(isi) else 0.0,  # ISI < 2 ms
                 median_isi_ms=float(np.median(isi)) if len(isi) else float('nan'))
    return edges, counts, isi, stats


def psth(times, events, fs, pre_ms=100.0, post_ms=400.0, bin_ms=5.0):
    """Peri-stimulus time histogram of spike `times` around `events` (both in samples)."""
    t = np.asarray(times, float)
    edges = np.arange(-pre_ms, post_ms + bin_ms / 2, bin_ms)
    counts = np.zeros(len(edges) - 1)
    raster_t, raster_trial = [], []
    for k, e in enumerate(events):
        rel = (t[(t >= e - pre_ms * fs / 1e3) & (t < e + post_ms * fs / 1e3)] - e) / fs * 1e3
        counts += np.histogram(rel, edges)[0]
        raster_t.append(rel)
        raster_trial.append(np.full(len(rel), k))
    n = max(len(events), 1)
    rate = counts / n / (bin_ms / 1e3)
    rt = np.concatenate(raster_t) if raster_t else np.empty(0)
    rk = np.concatenate(raster_trial) if raster_trial else np.empty(0)
    return edges, counts, rate, rt, rk


def spectrum(x, fs):
    """Welch PSD in µV²/Hz (about 1 Hz resolution when there is enough data)."""
    nper = int(min(len(x), fs))
    if nper < 64:
        return np.array([]), np.array([])
    return signal.welch(x - np.mean(x), fs, nperseg=nper)


def spectrogram(x, fs, nper=1024):
    if len(x) < 2 * nper:
        return np.array([]), np.array([]), np.zeros((0, 0))
    f, t, sxx = signal.spectrogram(x - np.mean(x), fs, nperseg=nper, noverlap=nper // 2)
    return f, t, 10 * np.log10(sxx + 1e-12)


def rising_edges(din, bit, start, prev=0):
    """Absolute sample indices where digital input `bit` goes 0 -> 1. din: uint8 array whose first sample
    is absolute index `start`; prev: the bit's value just before it. Returns (edges, last value)."""
    b = np.concatenate([[prev], (np.asarray(din) >> bit) & 1]).astype(np.int8)
    return (np.flatnonzero(np.diff(b) == 1) + start).tolist(), int(b[-1])
