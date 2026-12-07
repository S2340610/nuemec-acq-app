"""Online version of the lab's Neural GUI pipeline (K. Borz, "Interactive Interface Development for Neural
Signal Processing", 2026; github.com/kyrill-borz/neural-processing-gui + neural-processing-utils).

The Neural GUI works offline on a whole recording; here the same steps run on the live stream:

  raw µV -> filter -> referencing -> spike detection -> single- and multi-channel analysis

Filter (as Neurogram.filter / autofilter.adaptive_filter): low-pass, high-pass, Butterworth band-pass, or the
  automatic filter: from each channel's Welch PSD, the widest band more than `noise_db` above the median PSD
  becomes a 4th-order Butterworth band-pass, plus an IIR notch (Q 3) at every mains harmonic that stands out.
  The filters are always causal (sosfilt, with state), online and offline, so an offline result is what the
  live stream would give; the Neural GUI filters offline with zero phase (sosfiltfilt), so its waveforms have
  no phase shift and ours have the usual causal one.
Referencing (as Neurogram.apply_referencing), across the selected channels in electrode-map order:
  Mean (CAR), Median (CMR), Laplacian (mean of the neighbours at -2, -1, +1, +2), Bipolar (ch[i] - ch[i+1],
  kept under ch[i]'s name), Tripolar (ch[i] - (ch[i-1] + ch[i+1]) / 2).
Spike detection (as detect_spikes_single_channel_polars): scipy find_peaks with height between
  height_std and max_std times sigma, prominence 1 sigma, width 0.5 ms and a minimum distance; sigma is the
  channel's standard deviation (here over the last few seconds, as the stream has no "whole signal").
  Waveforms are +/- window/2 around the peak, baseline-corrected by the pre-peak half (as
  extract_spike_waveforms_polars).
Added from the lab notebook (Neural_check&analysis_Oct2026.ipynb), see methods.py and neural_check.py: notch and
  binomial-FIR filters, weighted-Laplacian and single-channel references, the z-score CAP detector, a longer
  history (hist_s) that the notebook analyses read, and run_offline() for a recording.
Analysis: ISI histogram, ISI distribution over time, K-means clustering on (peak-to-peak, energy), spike
  raster, spatial spike correlation vs electrode distance, propagation directionality and the rolling
  propagation index, all as in Neurogram.py; the multi-channel ones are vectorised with searchsorted/FFT so
  they can be recomputed while recording.
"""
import collections
import itertools
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory

import numpy as np
from scipy import fft as sfft
from scipy import signal
from scipy.cluster.vq import kmeans2

from . import mapdet as MD
from . import methods as M
from . import workers as WK
from .pcd import PCD

FILTERS = ['No filter', 'Low-pass', 'High-pass', 'Band-pass (Butterworth)', 'Automatic (from PSD)',
           'Notch (mains)', 'Smoothing FIR (binomial)']
REFERENCES = ['No Referencing', 'Mean', 'Median', 'Laplacian', 'Bipolar', 'Tripolar', 'Weighted Laplacian',
              'Single channel']
# v0.9.18: display names without the source in brackets. 0 = the Neural GUI's find_peaks detector, 1 = the lab
# notebook's detect_CAPs (z-score), 2 = propagation coherence, 3-5 = the velocity report's map methods.
DETECTORS = ['Threshold detector', 'Compound action potential detector', 'Propagation coherence',
             'Cross-correlation map', 'GCC-PHAT map', 'Beamforming map']
MAP_DETECTORS = {DETECTORS[3]: 'xcorr', DETECTORS[4]: 'gcc', DETECTORS[5]: 'beam'}   # see mapdet.py
POLARITIES = ['Positive', 'Negative', 'Both']          # Positive: the Neural GUI's
SIGMAS = ['Standard deviation', 'Robust: median|x|/0.6745']   # Standard deviation: the Neural GUI's
RING_S = 10          # seconds of raw signal kept for display, sigma and the automatic filter
HIST_S = 30          # seconds of filtered / referenced signal kept for the notebook analyses (Pipeline.hist_s)
WAVES_KEPT = 3000    # waveforms kept per channel (for averages and clustering)
_BG = ThreadPoolExecutor(max_workers=1)   # Offline propagation coherence in the background (the window stays usable)
# v0.9.18: the threshold and CAP detectors search the channels in worker processes when the buffer is large
# (Offline, long files); small buffers (online chunks of ~0.1 s) are searched here, which is faster than sending them.
PEAK_POOL_MIN = 4_000_000   # samples x channels
_PEAK_POOL = None


def _peak_pool():
    global _PEAK_POOL
    if _PEAK_POOL is None or _PEAK_POOL.closed:
        _PEAK_POOL = WK.Pool()
    return _PEAK_POOL


def channel_peaks(v, cap, pol, s, m0, cap_low, cap_dist, artifact_uv, height_std, max_std, prominence_std, dist,
                  width):
    """Peak indices of one channel v (the search of Pipeline._detect, unchanged): cap = the notebook's z-score
    CAP detector, else the Neural GUI's find_peaks. pol: index into POLARITIES."""
    sig = v if pol == 0 else -v if pol == 1 else np.abs(v)
    if cap:
        # notebook detect_CAPs: samples beyond artifact_uv are masked (z = 0, i.e. the mean), then
        # z = (x - mean) / SD and peaks above cap_low (positive polarity; the notebook has no other)
        if artifact_uv:
            sig = np.where(np.abs(v) > artifact_uv, m0, sig)
        return signal.find_peaks(sig, height=m0 + cap_low * s, distance=cap_dist)[0]
    return signal.find_peaks(sig, height=(height_std * s, max_std * s), prominence=prominence_std * s,
                             distance=dist, width=width)[0]


def _peaks_job(name, shape, dtype, jobs):
    """Worker: the channels of `jobs` [(k, kwargs)] of the buffer in shared memory -> [(k, indices)]."""
    shm = shared_memory.SharedMemory(name=name, track=False)
    try:
        buf = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        return [(k, channel_peaks(buf[:, k], **kw)) for k, kw in jobs]
    finally:
        shm.close()


def read_map(path):
    """Electrode map CSV (as the Neural GUI's map_linear.csv): the Intan channel of electrode 1, 2, ...
    Any separators; every integer in the file counts."""
    import re
    with open(path) as f:
        return [int(v) for v in re.findall(r'-?\d+', f.read())]


class Ring:
    """Fixed-size ring buffer of (samples, channels) float32."""

    def __init__(self, n, nch):
        self.a = np.zeros((n, nch), np.float32)
        self.i = self.count = 0

    def write(self, x):
        n = len(self.a)
        x = x[-n:]
        k, j = len(x), self.i
        e = min(k, n - j)
        self.a[j:j + e] = x[:e]
        self.a[:k - e] = x[e:]
        self.i = (j + k) % n
        self.count = min(self.count + k, n)

    def last(self, m):
        m = min(int(m), self.count)
        j = self.i
        if m <= j:
            return self.a[j - m:j].copy()
        return np.concatenate([self.a[len(self.a) - (m - j):], self.a[:j]])

    def window(self, m, back=0):
        """m samples ending `back` samples before the newest one (a playhead on a recording)."""
        back = min(max(int(back), 0), max(self.count - 1, 0))
        m = min(int(m), self.count - back)
        if m <= 0:
            return np.zeros((0, self.a.shape[1]), np.float32)
        end = (self.i - back) % len(self.a)
        return self.a[(end - m + np.arange(m)) % len(self.a)]


def adaptive_design(x, fs, noise_db=6.0, min_low_hz=5.0, min_bw_hz=50.0, line_hz=50.0, harmonics=4, q=3.0,
                    max_freq=None):
    """autofilter.adaptive_filter for one channel: returns (sos or None, metadata)."""
    nper = int(min(len(x), 2 * fs))
    if nper < 256:
        return None, {'status': 'not enough data'}
    freqs, psd = signal.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, scaling='density')
    if max_freq:
        m = freqs <= max_freq
        freqs, psd = freqs[m], psd[m]
    psd_db = 10 * np.log10(psd + 1e-12)
    floor = float(np.median(psd_db))
    mask = psd_db > floor + noise_db
    if not mask.any():
        return None, {'status': 'no signal detected', 'noise_floor_db': floor}
    bands, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            bands.append((freqs[start], freqs[i - 1]))
            start = None
    if start is not None:
        bands.append((freqs[start], freqs[-1]))
    lo, hi = max(bands, key=lambda b: b[1] - b[0])
    if hi - lo < min_bw_hz:
        return None, {'status': 'band too narrow', 'noise_floor_db': floor}
    lo = max(lo, min_low_hz)
    hi = min(hi, 0.49 * fs)  # the PSD's last bin is Nyquist, where a band-pass can't be designed
    if lo <= 0 or hi <= lo:
        return None, {'status': 'invalid band', 'noise_floor_db': floor}
    notches = []
    for k in range(1, min(int(freqs[-1] // line_hz), max(1, harmonics)) + 1):
        idx = np.argmin(np.abs(freqs - k * line_hz))
        if psd_db[idx] > floor + noise_db:
            notches.append(k * line_hz)
    sos = [signal.butter(4, [lo, hi], 'bandpass', fs=fs, output='sos')]
    sos += [signal.tf2sos(*signal.iirnotch(f, Q=q, fs=fs)) for f in notches]
    return np.vstack(sos), {'status': 'ok', 'band': (float(lo), float(hi)), 'noise_floor_db': floor,
                            'notches': notches}


class Pipeline:
    """Filter -> reference -> detect, fed chunk by chunk. Output channel k is keyed by an Intan channel
    number (`keys[k]`) and labelled `labels[k]`; spike times are absolute sample indices."""

    def __init__(self, nch, fs):
        self.nch, self.fs = nch, fs
        self.order = list(range(nch))          # electrode map: order[e] = Intan channel of electrode e+1
        self.selected = set(range(nch))
        self.filt = dict(kind=FILTERS[3], lo=300.0, hi=3000.0, order=4, notch_hz=50.0, notch_harm=1, notch_q=30.0,
                         fir_n=4)
        self.ref_channel = 0                    # 'Single channel' reference: index in the selected channels
        self.hist_s = HIST_S                    # seconds of filtered / referenced signal kept
        self.auto_params = dict(noise_db=6.0, min_low_hz=5.0, min_bw_hz=50.0, line_hz=50.0, harmonics=4, q=3.0)
        self.auto = {}                          # Intan channel -> (sos or None, metadata)
        self.auto_fallback = True               # channels without a band: use the band-pass settings
        self.ref = REFERENCES[0]
        self.det = dict(height_std=4.0, max_std=10.0, min_distance_ms=1.5, width_ms=0.5, prominence_std=1.0,
                        polarity=POLARITIES[0], sigma=SIGMAS[0], sigma_s=5.0, waveform_ms=2.0,
                        method=DETECTORS[0], cap_low=0.5, cap_dist_ms=1.0, artifact_uv=300.0,
                        # propagation coherence and the map methods: the online settings of the semi-synthetic
                        # report (8 electrodes over 4.5 mm, 300-3000 Hz, median reference, 0.1 false detections/s)
                        pcd_theta=0.48, pcd_win_ms=2.0, pcd_vmin=0.6,
                        xc_win_ms=10.0, xc_thr=6.75, gc_win_ms=20.0, gc_thr=7.01, gc_zl_ms=0.15,
                        bf_bin_ms=0.5, bf_smooth_ms=0.5, bf_thr=27.1, map_sep_ms=4.0, map_piece_s=5.0)
        self.c2c_mm = 4.5                       # first-to-last electrode span (Neural GUI default)
        self.raw = Ring(RING_S * fs, nch)       # unfiltered µV, all channels
        self.now = 0
        self.view_back = 0                      # samples behind the newest one that the tabs show (recording playhead)
        self.summary_whole = False              # offline: summaries use the whole recording, not up to the playhead
        self.rebuild()

    # ---------- configuration ----------
    def chain(self):
        """Selected channels in electrode-map order."""
        return [c for c in self.order if c in self.selected and 0 <= c < self.nch]

    def rebuild(self):
        """Apply filter/reference/detection settings: restarts the filters and the spike history."""
        fs = self.fs
        self.chs = self.chain()
        n = len(self.chs)
        f = self.filt
        self.groups = []  # (sos, column indices into self.chs, zi)
        kind = f['kind']
        sos = None
        try:
            if kind == FILTERS[1]:
                sos = signal.butter(f['order'], min(f['hi'], 0.49 * fs), 'lowpass', fs=fs, output='sos')
            elif kind == FILTERS[2]:
                sos = signal.butter(f['order'], min(f['lo'], 0.45 * fs), 'highpass', fs=fs, output='sos')
            elif kind == FILTERS[3]:
                sos = signal.butter(f['order'], [f['lo'], min(f['hi'], 0.49 * fs)], 'bandpass', fs=fs, output='sos')
            elif kind == FILTERS[5]:
                sos = M.notch_sos([f['notch_hz'] * (h + 1) for h in range(int(f['notch_harm']))], fs, f['notch_q'])
            elif kind == FILTERS[6]:
                sos = M.binomial_sos(f['fir_n'])
            self.filter_error = ''
        except ValueError as e:
            self.filter_error = str(e)
        if kind == FILTERS[4]:
            fb = []
            for i, c in enumerate(self.chs):
                s = self.auto.get(c, (None, None))[0]
                if s is not None:
                    self.groups.append([s, np.array([i]), None])
                elif self.auto and self.auto_fallback:
                    fb.append(i)
            if fb:  # the Neural GUI leaves these unfiltered
                try:
                    sos = signal.butter(f['order'], [f['lo'], min(f['hi'], 0.49 * fs)], 'bandpass', fs=fs,
                                        output='sos')
                    self.groups.append([sos, np.array(fb), None])
                except ValueError as e:
                    self.filter_error = str(e)
        elif sos is not None and n:
            self.groups.append([sos, np.arange(n), None])
        r = self.ref
        if r == 'Bipolar':
            self.keys = self.chs[:-1]
            self.labels = [f'A-{a:03d}−A-{b:03d}' for a, b in zip(self.chs[:-1], self.chs[1:])]
        elif r == 'Tripolar':
            self.keys = self.chs[1:-1]
            self.labels = [f'A-{c:03d} tri' for c in self.keys]
        else:
            self.keys = list(self.chs)
            self.labels = [f'A-{c:03d}' for c in self.keys]
        self.nout = len(self.keys)
        self.out = Ring(int(self.hist_s * fs), max(self.nout, 1))   # referenced
        self.fring = Ring(int(self.hist_s * fs), max(n, 1))         # filtered, before referencing
        self.reset_spikes()

    def reset_spikes(self):
        fs, d, n = self.fs, self.det, max(self.nout, 1)
        self.t0 = self.now
        self.half = int(d['waveform_ms'] / 2 / 1000 * fs)
        self.dist = max(1, int(d['min_distance_ms'] / 1000 * fs))
        self.width = max(1, int(d['width_ms'] / 1000 * fs))
        self.margin = max(self.half, self.dist, self.width, int(0.005 * fs)) + 2
        self.block = int(0.1 * fs)
        self.buf = np.zeros((0, n), np.float32)
        self.buf_start = self.now
        self.sigma = np.full(n, np.nan)
        self.cmean = np.zeros(n)               # per-channel mean: the notebook's CAP detector z-scores with it
        self._sigma_at = -10 ** 12
        self.t_list = [[] for _ in range(n)]
        self.amp_list = [[] for _ in range(n)]
        self._tcache = [None] * n
        self.waves = [collections.deque(maxlen=WAVES_KEPT) for _ in range(n)]
        self.wave_t = [collections.deque(maxlen=WAVES_KEPT) for _ in range(n)]
        self.last = np.full(n, -10 ** 12)
        if getattr(self, 'pcd', None) is not None:
            self.pcd.close()                   # v0.9.17: its worker processes stop at once (jobs of the old settings dropped)
        self.pcd = None                        # propagation-coherence detector (DETECTORS[2]): needs >= 3 electrodes in map order
        if d.get('method') == DETECTORS[2] and self.nout >= 3:
            win = d.get('pcd_win_ms', 1.0)     # wait at least one window (and 2 ms) between detections: no double count
            self.pcd = PCD(self.nout, fs, span_mm=self.c2c_mm, v_min=d.get('pcd_vmin', 1.0),
                           win_ms=win, theta=d.get('pcd_theta', 0.6), dead_ms=max(2.0, win))
        self.pcd_start, self.pcd_pending, self.pcd_events = self.now, [], []
        if getattr(self, 'pcd_job', None) is not None:
            self.pcd_job.cancel()              # a background run of the old settings: its result is dropped
        self.pcd_job, self.pcd_len = None, 0
        if getattr(self, 'mapdet', None) is not None:
            self.mapdet.close()                # pieces still being computed are dropped
        self.mapdet = None                     # cross-correlation / GCC-PHAT / beamforming map (mapdet.py)
        if d.get('method') in MAP_DETECTORS and self.nout >= 3:
            prm = dict(v_min=d['pcd_vmin'], xc_win_ms=d['xc_win_ms'], xc_thr=d['xc_thr'], gc_win_ms=d['gc_win_ms'],
                       gc_thr=d['gc_thr'], gc_zl_ms=d['gc_zl_ms'], bf_bin_ms=d['bf_bin_ms'],
                       bf_smooth_ms=d['bf_smooth_ms'], bf_thr=d['bf_thr'], sep_ms=d['map_sep_ms'],
                       piece_s=d['map_piece_s'])
            self.mapdet = MD.MapDetector(MAP_DETECTORS[d['method']], self.nout, fs, self.c2c_mm, prm, self.half)
        self.map_start, self.map_events = self.now, []
        self.version = getattr(self, 'version', 0) + 1  # analyses cache on this

    def learn_auto(self, seconds=RING_S):
        """Design the automatic filter for every selected channel from the last `seconds` of raw signal."""
        x = self.raw.last(seconds * self.fs)
        self.auto = {}
        for c in self.chain():
            self.auto[c] = adaptive_design(x[:, c].astype(np.float64), self.fs, **self.auto_params)
        self.rebuild()
        return self.auto

    # ---------- streaming ----------
    def process(self, x, start):
        """x: (n, nch) unfiltered µV whose first sample is absolute index `start`."""
        if not len(x):
            return
        self.raw.write(x)
        self.now = start + len(x)
        if not self.nout:
            return
        xs = x[:, self.chs].astype(np.float64)
        y = xs.copy()
        for g in self.groups:
            sos, cols, zi = g
            if zi is None:
                zi = signal.sosfilt_zi(sos)[:, :, None] * xs[0, cols][None, None, :]
            y[:, cols], g[2] = signal.sosfilt(sos, xs[:, cols], axis=0, zi=zi)
        self.fring.write(y.astype(np.float32))
        y = self.reference(y)
        self.out.write(y.astype(np.float32))
        if self.mapdet is not None:            # map methods: no sigma either (robust z of each 5 s piece)
            self._update_sigma()
            self._map_step(y)
            return
        if self.pcd is not None:               # no sigma needed; sigma is still updated for the displays
            self._update_sigma()
            self._pcd_step(y)
            return
        self.buf = np.concatenate([self.buf, y.astype(np.float32)])
        if not len(self.buf) or self.buf_start + len(self.buf) != self.now:  # first chunk after a reset
            self.buf = y.astype(np.float32)
            self.buf_start = start
        self._update_sigma()
        self._detect()

    def reference(self, y):
        r = self.ref
        if r == 'Mean':
            return y - y.mean(1, keepdims=True)
        if r == 'Median':
            return y - np.median(y, 1, keepdims=True)
        if r == 'Laplacian':
            out = y.copy()
            n = y.shape[1]
            for i in range(n):
                nb = [i + o for o in (-2, -1, 1, 2) if 0 <= i + o < n]
                if nb:
                    out[:, i] = y[:, i] - y[:, nb].mean(1)
            return out
        if r == 'Bipolar':
            return y[:, :-1] - y[:, 1:]
        if r == 'Tripolar':
            return y[:, 1:-1] - (y[:, :-2] + y[:, 2:]) / 2
        if r == REFERENCES[6]:
            return M.reference_extra(y, 'Weighted Laplacian')
        if r == REFERENCES[7]:
            return M.reference_extra(y, 'Channel', self.ref_channel)
        return y

    def _update_sigma(self):
        d = self.det
        if self.now - self._sigma_at < 0.25 * self.fs or self.out.count < self.fs:
            return
        self._sigma_at = self.now
        w = self.out.last(min(d['sigma_s'], RING_S) * self.fs)
        self.cmean = w.mean(0).astype(float)
        if d['sigma'] == SIGMAS[0]:
            self.sigma = w.std(0).astype(float)
        else:
            self.sigma = (np.median(np.abs(w - np.median(w, 0)), 0) / 0.6745).astype(float)

    def _detect(self):
        m, L = self.margin, len(self.buf)
        if L < 2 * m + self.block:
            return
        if np.all(np.isfinite(self.sigma)):
            d = self.det
            pol = d['polarity']
            offs = np.arange(-self.half, self.half + 1)
            gap = max(1, int(d['cap_dist_ms'] / 1000 * self.fs)) if d['method'] == DETECTORS[1] else self.dist
            cap = d['method'] == DETECTORS[1]
            ks = [k for k in range(self.nout) if self.sigma[k] > 0]
            kw = {k: dict(cap=cap, pol=POLARITIES.index(pol), s=self.sigma[k],
                          m0=self.cmean[k] if pol == POLARITIES[0] else 0.0, cap_low=d['cap_low'],
                          cap_dist=max(1, int(d['cap_dist_ms'] / 1000 * self.fs)), artifact_uv=d['artifact_uv'],
                          height_std=d['height_std'], max_std=d['max_std'], prominence_std=d['prominence_std'],
                          dist=self.dist, width=self.width) for k in ks}
            if L * len(ks) >= PEAK_POOL_MIN and WK.WORKERS > 1 and len(ks) > 1:
                found = self._peaks_parallel(ks, kw)
            else:
                found = {k: channel_peaks(self.buf[:, k], **kw[k]) for k in ks}
            for k in ks:
                v = self.buf[:, k]
                idx = found[k]
                idx = idx[(idx >= m) & (idx < L - m)]
                ab = self.buf_start + idx
                while len(ab) and ab[0] - self.last[k] < gap:  # across the previous block's edge
                    idx, ab = idx[1:], ab[1:]
                if not len(idx):
                    continue
                self.last[k] = ab[-1]
                w = v[idx[:, None] + offs]
                if self.half > 0:
                    w = w - w[:, :self.half].mean(1, keepdims=True)
                self.t_list[k].extend(ab.tolist())
                self.amp_list[k].extend(v[idx].tolist())
                self.waves[k].extend(w)
                self.wave_t[k].extend(ab.tolist())
        cut = L - 2 * m
        self.buf = self.buf[cut:]
        self.buf_start += cut

    def _peaks_parallel(self, ks, kw):
        """channel_peaks of every channel in ks, the channels shared between the worker processes (the buffer is
        put in shared memory once, not copied to each process). Same indices as searching them here."""
        buf = np.ascontiguousarray(self.buf)
        shm = shared_memory.SharedMemory(create=True, size=max(1, buf.nbytes))
        try:
            np.ndarray(buf.shape, dtype=buf.dtype, buffer=shm.buf)[:] = buf
            pool = _peak_pool()
            futs = [pool.submit(_peaks_job, shm.name, buf.shape, buf.dtype.str, [(k, kw[k]) for k in ks[a:b]])
                    for a, b in WK.split(len(ks), pool.workers)]
            found = {}
            for f in futs:
                found.update(dict(f.result()))
            return found
        finally:
            shm.close()
            shm.unlink()

    # ---------- recording (offline) ----------
    @property
    def vnow(self):
        """The sample the tabs treat as 'now': the newest, or the playhead of a recording."""
        return self.now - self.view_back

    def view(self, n):
        """The n processed samples ending at vnow."""
        return self.out.window(n, self.view_back)

    @property
    def cut(self):
        """End (absolute sample, exclusive) of the spikes the summary plots use (waveforms, clustering, ISI,
        firing rate, propagation index): the playhead, or the newest sample when 'whole recording' is ticked.
        Online both are the newest sample."""
        return self.now if self.summary_whole else self.vnow

    def cut_s(self):
        return (self.cut - self.t0) / self.fs

    def n_before(self, k, end):
        """Number of spikes of channel k before the absolute sample `end` (spike times are in order)."""
        return int(np.searchsorted(self.times(k), end))

    def run_offline(self, x, start=0, progress=None, background=False):
        """Process a whole recording window at once (the Neural GUI works this way). x: (n, nch) µV.
        Filtering is causal (sosfilt, started from the settled state of the first sample), as online;
        the threshold sigma is that of the whole window; spikes are found in one pass; the automatic filter
        is designed on the whole window."""
        n = len(x)
        self.hist_s = n / self.fs + 1
        self.rebuild()
        self.t0 = self.now = start
        self.view_back = 0
        self.raw.write(x[-RING_S * self.fs:].astype(np.float32))
        if not self.nout:
            return
        xs = x[:, self.chs].astype(np.float64)
        if self.filt['kind'] == FILTERS[4]:
            self.auto = {c: adaptive_design(xs[:, i], self.fs, **self.auto_params) for i, c in enumerate(self.chs)}
            self.rebuild()
            self.t0 = self.now = start
        y = xs.copy()
        for g in self.groups:
            sos, cols, _ = g
            zi = signal.sosfilt_zi(sos)[:, :, None] * xs[0, cols][None, None, :]
            y[:, cols], _ = signal.sosfilt(sos, xs[:, cols], axis=0, zi=zi)
        self.fring.write(y.astype(np.float32))
        y = self.reference(y)
        self.out.write(y.astype(np.float32))
        self.now = start + n
        # sigma over the whole window (the Neural GUI's whole-signal standard deviation, or the robust one)
        if self.det['method'] == DETECTORS[1] and self.det['artifact_uv']:
            yy = np.where(np.abs(y) > self.det['artifact_uv'], np.nan, y)
        else:
            yy = y
        self.cmean = np.nan_to_num(np.nanmean(yy, axis=0)).astype(float)
        if self.det['sigma'] == SIGMAS[0]:
            self.sigma = np.nanstd(yy, axis=0).astype(float)
        else:
            m = np.nanmedian(yy, axis=0)
            self.sigma = (np.nanmedian(np.abs(yy - m), axis=0) / 0.6745).astype(float)
        self.buf = y.astype(np.float32)
        self.buf_start = start
        self._sigma_at = 10 ** 15          # keep the whole-window sigma
        # background: return at once; the window calls poll_detector() until map_backlog() is 0 (same result)
        if self.mapdet is not None:        # the same pieces as streaming from `start`, the last one shorter
            self._map_step(y, final=True, wait=not background)
            return
        if self.pcd is not None:           # same detector state as streaming from `start`: identical events
            if background:
                self.pcd_start, self.pcd_len = self.now - len(y), len(y)
                self.pcd_job = _BG.submit(self.pcd.process, y)
            else:
                self._pcd_step(y, wait=True)
            return
        self._detect()

    def load_segment(self, x, end):
        """Long recording playhead: replace the signal history by x (raw µV, (n, nch), the part of the file that ends at
        absolute sample `end`), filtered and referenced as in process() but started settled, and move 'now' to `end`.
        The spikes found while the file was streamed stay (they have absolute times), so the tabs show what a live
        view would have shown at `end`. Nothing here is used by Online or Offline."""
        n_ring = int(self.hist_s * self.fs)
        self.raw = Ring(RING_S * self.fs, self.nch)
        self.raw.write(x.astype(np.float32))
        self.out = Ring(n_ring, max(self.nout, 1))
        self.fring = Ring(n_ring, max(len(self.chs), 1))
        self.now, self.view_back = end, 0
        if self.nout:
            xs = x[:, self.chs].astype(np.float64)
            y = xs.copy()
            for sos, cols, _zi in self.groups:
                zi = signal.sosfilt_zi(sos)[:, :, None] * xs[0, cols][None, None, :]
                y[:, cols], _ = signal.sosfilt(sos, xs[:, cols], axis=0, zi=zi)
            self.fring.write(y.astype(np.float32))
            self.out.write(self.reference(y).astype(np.float32))
            self._sigma_at = -10 ** 12
            self._update_sigma()          # sigma / mean of the last seconds before `end`, as while streaming
        self.version += 1                 # analyses cache on this

    # ---------- results ----------
    def times(self, k):
        """Spike times of output channel k (absolute samples), as an array."""
        c = self._tcache[k]
        if c is None or len(c) != len(self.t_list[k]):
            c = self._tcache[k] = np.asarray(self.t_list[k], np.int64)
        return c

    def amplitudes(self, k):
        return np.asarray(self.amp_list[k], float)

    def waveforms(self, k, n=None, end=None):
        """The latest n waveforms of channel k (n=None: up to WAVES_KEPT), optionally only of spikes before the
        absolute sample `end` (the playhead). Only the latest WAVES_KEPT are stored, so waveforms before them are
        cut again from the processed signal (offline it holds the whole recording): same samples, same baseline."""
        t = list(self.wave_t[k])
        if end is None or not t or end > t[-1]:
            w = list(self.waves[k])
            if n:
                w, t = w[-n:], t[-n:]
            return (np.array(w) if w else np.zeros((0, 2 * self.half + 1))), np.asarray(t, np.int64)
        sel = self.times(k)[:self.n_before(k, end)][-(n or WAVES_KEPT):]
        back = self.now - (sel[:, None] + np.arange(-self.half, self.half + 1))   # 1 = the newest sample
        ok = (back.min(1) >= 1) & (back.max(1) <= self.out.count) if len(sel) else np.zeros(0, bool)
        sel, back = sel[ok], back[ok]
        if not len(sel):
            return np.zeros((0, 2 * self.half + 1), np.float32), np.zeros(0, np.int64)
        w = self.out.a[(self.out.i - back) % len(self.out.a), k]
        if self.half > 0:
            w = w - w[:, :self.half].mean(1, keepdims=True)
        return w, sel.astype(np.int64)

    def _pcd_step(self, y, events=None, wait=False):
        """Feed referenced samples to the propagation-coherence detector; every complete event becomes one spike
        per electrode, at that electrode's arrival time (refined to its largest |value| within the window), so the
        existing tabs (raster, waveforms, ISI, propagation, ...) work unchanged. v0.9.17: the coherence is computed
        in worker processes, so online the events of a chunk arrive at a later call (poll_detector() collects
        them too); wait: until all are back (Offline in the foreground)."""
        p = self.pcd
        if events is None:                     # (events given: Offline computed them in the background)
            if p.fed == 0:                     # absolute sample of the detector's first sample
                self.pcd_start = self.now - len(y)
            if y is not None:
                p.submit(y)
            events = p.collect(wait=wait)
        for n_best, T, c, c0, h in events:
            a0 = self.pcd_start + p.first_arrival(n_best)
            self.pcd_events.append((a0, T, c, p.velocity(T)))
            self.pcd_pending.append((a0, h))
        half, keep = self.half, []
        for a0, h in self.pcd_pending:
            ts = a0 + p.delay[h]
            if ts.max() + p.W + half >= self.now:
                keep.append((a0, h))           # wait for the rest of the waveform
                continue
            if ts.min() - p.W - half < self.now - self.out.count:
                continue                       # no longer in the history (cannot happen at normal settings)
            for k in range(self.nout):
                t0 = int(ts[k]) - p.W // 2
                t = t0 + int(np.argmax(np.abs(self._out_at(t0, p.W + 1, k))))
                w = self._out_at(t - half, 2 * half + 1, k)
                amp = float(w[half])
                if half > 0:
                    w = w - w[:half].mean()
                j = int(np.searchsorted(self.times(k), t, 'right'))   # events can end slightly out of order
                self.t_list[k].insert(j, t)
                self.amp_list[k].insert(j, amp)
                self._tcache[k] = None
                wt, ws = self.wave_t[k], self.waves[k]
                jw = len(wt) - int(np.count_nonzero(np.asarray(wt) > t))
                if jw == len(wt):
                    ws.append(w); wt.append(t)
                else:                          # rare: keep the waveform list in time order
                    if len(wt) == wt.maxlen:
                        ws.popleft(); wt.popleft(); jw -= 1
                    if jw >= 0:
                        ws.insert(jw, w); wt.insert(jw, t)
        self.pcd_pending = keep

    def _out_at(self, t, m, k):
        """m referenced samples of output channel k starting at absolute sample t (must be in the ring)."""
        back = self.now - (t + np.arange(m))
        return self.out.a[(self.out.i - back) % len(self.out.a), k].astype(float)

    def _map_step(self, y, final=False, wait=None):
        """Feed referenced samples to the map detector. Online, finished pieces are collected without waiting (they
        arrive one piece later); offline (final) the last piece is computed too and all are waited for (unless
        wait=False: then poll_detector() collects them)."""
        d = self.mapdet
        if d.seen == 0 and len(y):             # absolute sample of the detector's first sample
            self.map_start = self.now - len(y)
        d.feed(y)
        if final:
            d.flush()
        self._map_collect(d.collect(wait=final if wait is None else wait))

    def _map_collect(self, events):
        """Each detection: one spike per electrode (time, amplitude, waveform cut in the worker), as _pcd_step."""
        a = self.map_start
        for t1, s, z, spk, tm in events:
            self.map_events.append((a + t1, s, z, (1.0 / s) if s else np.inf))
            for k, t, amp, w in spk:
                self._insert_spike(k, a + t, amp, w)

    def flush_detector(self):
        """End of a stream (Long recording finished or stopped): the map detector also computes the last, shorter
        piece. Call poll_detector() until map_backlog() is 0 to collect it."""
        if self.mapdet is not None:
            self.mapdet.flush()
            self.poll_detector()

    def poll_detector(self, timeout=None):
        """Collect finished map pieces (waiting up to `timeout` s for the oldest one), or the background propagation
        coherence run. Returns the work left (pieces, or 1 while propagation coherence runs)."""
        if self.pcd_job is not None:
            if self.pcd_job.done():
                job, self.pcd_job = self.pcd_job, None
                self._pcd_step(None, events=job.result())
            return 1 if self.pcd_job is not None else 0
        if self.pcd is not None:               # v0.9.17: online / Long recording, coherence still in the workers
            if self.pcd.backlog():
                self._pcd_step(None, events=self.pcd.collect(timeout=timeout))
            return self.pcd.backlog()
        if self.mapdet is None:
            return 0
        self._map_collect(self.mapdet.collect(timeout=timeout))
        return self.mapdet.backlog()

    def map_backlog(self):
        if self.pcd_job is not None:
            return 1
        if self.pcd is not None:
            return self.pcd.backlog()
        return self.mapdet.backlog() if self.mapdet is not None else 0

    def detector_progress(self):
        """Text for the window while Offline detection runs in the background."""
        if self.pcd_job is not None:
            return f'propagation coherence {100 * min(self.pcd.seen, self.pcd_len) / max(self.pcd_len, 1):.0f} %'
        if self.mapdet is not None and self.mapdet.backlog():
            d = self.mapdet
            total = -(-d.seen // d.piece)
            return f'map pieces {total - d.backlog()} of {total}'
        return ''

    def _insert_spike(self, k, t, amp, w):
        """Add one spike to channel k in time order (detections from a piece arrive after the previous piece's)."""
        tl = self.t_list[k]
        if not tl or t >= tl[-1]:
            tl.append(t)
            self.amp_list[k].append(amp)
        else:
            j = int(np.searchsorted(self.times(k), t, 'right'))
            tl.insert(j, t)
            self.amp_list[k].insert(j, amp)
        self._tcache[k] = None
        wt, ws = self.wave_t[k], self.waves[k]
        if not wt or t >= wt[-1]:
            ws.append(w)
            wt.append(t)
            return
        jw = len(wt) - int(np.count_nonzero(np.asarray(wt) > t))
        if len(wt) == wt.maxlen:
            ws.popleft()
            wt.popleft()
            jw -= 1
        if jw >= 0:
            ws.insert(jw, w)
            wt.insert(jw, t)

    def threshold(self, k):
        if self.mapdet is not None:            # no amplitude threshold: hide the threshold lines
            return np.nan, np.nan
        if self.pcd is not None:               # no amplitude threshold: hide the threshold lines
            return np.nan, np.nan
        s = self.sigma[k] if k < len(self.sigma) else np.nan
        return self.det['height_std'] * s, self.det['max_std'] * s

    def elapsed_s(self):
        return (self.now - self.t0) / self.fs

    def rate(self, k, window_s=10.0, end=None):
        """Spikes per second of channel k over the last window_s before `end` (default: the newest sample)."""
        end = self.now if end is None else end
        t = self.times(k)[:self.n_before(k, end)]
        span = min(window_s, max((end - self.t0) / self.fs, 1e-9))
        return np.count_nonzero(t > end - window_s * self.fs) / span

    def spike_ms(self, t_from=None, t_to=None):
        """{Intan channel key: spike times in ms since the pipeline start}, optionally within [t_from, t_to) samples."""
        out = {}
        for k, key in enumerate(self.keys):
            t = self.times(k)
            if t_from is not None:
                t = t[(t >= t_from) & (t < t_to)]
            out[key] = (t - self.t0) / self.fs * 1e3
        return out

    def positions_mm(self):
        """Distance along the probe of each electrode, by Intan channel (spacing = c2c / (electrodes - 1))."""
        n = len(self.order)
        sp = self.c2c_mm / (n - 1) if n > 1 else 0.0
        return {c: i * sp for i, c in enumerate(self.order)}


# ---------- single-channel analyses ----------
def isi_histogram(times_s, max_ms=200.0, bin_ms=1.0):
    isi = np.diff(np.asarray(times_s, float)) * 1e3
    edges = np.arange(0, max_ms + bin_ms, bin_ms)
    return edges, np.histogram(isi, edges)[0], isi


def spike_durations(waves):
    """compute_spike_durations: samples above 10 % minus samples above 90 % of the peak."""
    if not len(waves):
        return np.zeros(0)
    mx = waves.max(1, keepdims=True)
    return (waves > 0.1 * mx).sum(1) - (waves > 0.9 * mx).sum(1)


def isi_over_time(times_s, window_s=10.0, isi_range_ms=200.0, bin_ms=10.0, t_end_s=None):
    """compute_isi_distribution_over_time: an ISI histogram per window, scaled to 0..1 for display."""
    t = np.asarray(times_s, float) * 1e3
    bins = np.arange(0, isi_range_ms + bin_ms, bin_ms)
    end = (t_end_s * 1e3) if t_end_s is not None else (t[-1] if len(t) else 0)
    starts = np.arange(0, max(end, 0), window_s * 1e3)
    rows, centres = [], []
    for s in starts:
        sp = t[(t >= s) & (t < s + window_s * 1e3)]
        rows.append(np.histogram(np.diff(sp), bins)[0] if len(sp) > 1 else np.zeros(len(bins) - 1, int))
        centres.append((s + window_s * 500) / 1e3)
    mat = np.vstack(rows).astype(float) if rows else np.zeros((0, len(bins) - 1))
    norm = mat / mat.max() if mat.size and mat.max() > 0 else mat
    return np.asarray(centres), bins, mat, norm


def kmeans_cluster(waves, times_s, n_clusters=2, n_init=10, seed=42):
    """cluster_spike_waveforms: K-means on standardised (peak-to-peak, energy). Clusters are numbered by
    increasing mean peak-to-peak so colours stay stable between updates."""
    ptp = waves.max(1) - waves.min(1)
    energy = (waves ** 2).sum(1)
    feats = np.column_stack([ptp, energy]).astype(float)
    sd = feats.std(0)
    feats = (feats - feats.mean(0)) / np.where(sd > 0, sd, 1)
    k = int(min(n_clusters, len(feats)))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        cent, lab = kmeans2(feats, k, minit='++', seed=rng)
        inertia = ((feats - cent[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    lab = best[1]
    order = np.argsort([ptp[lab == i].mean() if np.any(lab == i) else np.inf for i in range(k)])
    lab = np.argsort(order)[lab]
    t = np.asarray(times_s, float)
    means = [waves[lab == i].mean(0) if np.any(lab == i) else None for i in range(k)]
    isis = [np.diff(t[lab == i]) * 1e3 if np.count_nonzero(lab == i) > 1 else np.zeros(0) for i in range(k)]
    return dict(labels=lab, features=feats, cluster_means=means, cluster_isi=isis, n_clusters=k,
                counts=[int(np.count_nonzero(lab == i)) for i in range(k)])


# ---------- multi-channel analyses ----------
def _pairs(spike_ms, order):
    keys = [c for c in order if c in spike_ms]
    return keys, list(itertools.combinations(keys, 2))


def spatial_correlation(spike_ms, order, positions, t0_ms, t1_ms, bin_ms=1.0):
    """spatial_spike_correlation: peak of the normalised cross-correlation of binned spike trains, per pair,
    against electrode distance (with a straight-line fit)."""
    keys, pairs = _pairs(spike_ms, order)
    nb = int(max(1, (t1_ms - t0_ms) // bin_ms))
    if len(keys) < 2:
        return None
    B = np.zeros((len(keys), nb))
    for i, c in enumerate(keys):
        b = ((np.asarray(spike_ms[c]) - t0_ms) // bin_ms).astype(np.int64)
        b = b[(b >= 0) & (b < nb)]
        np.add.at(B[i], b, 1)
    nfft = sfft.next_fast_len(2 * nb - 1, real=True)
    F = sfft.rfft(B, nfft, axis=1)
    energy = (B ** 2).sum(1)
    idx = {c: i for i, c in enumerate(keys)}
    peak = np.zeros((len(keys), len(keys)))
    for i in range(len(keys) - 1):
        cc = sfft.irfft(F[i][None, :] * np.conj(F[i + 1:]), nfft, axis=1)
        peak[i, i + 1:] = cc.max(1)
    dist, corr, sep, names = [], [], [], []
    for a, b in pairs:
        i, j = idx[a], idx[b]
        nf = np.sqrt(energy[i] * energy[j])
        dist.append(abs(positions[a] - positions[b]))
        corr.append(peak[i, j] / nf if nf > 0 else 0.0)
        sep.append(abs(order.index(a) - order.index(b)) - 1)
        names.append(f'A-{a:03d}/A-{b:03d}')
    dist, corr = np.array(dist), np.array(corr)
    slope = icpt = r = pval = np.nan
    if len(set(dist.tolist())) > 1 and np.ptp(corr) > 0:
        from scipy import stats
        fit = stats.linregress(dist, corr)
        slope, icpt, r, pval = fit.slope, fit.intercept, fit.rvalue, fit.pvalue
    return dict(distances=dist, correlations=corr, colors=np.array(sep), pairs=names, slope=slope,
                intercept=icpt, r=r, p=pval, spikes=energy.sum())


def _lag_counts(s1, s2, max_delay):
    """For each spike of s1, counts of s2 spikes at positive, negative and zero lag within ±max_delay."""
    s2 = np.asarray(s2)
    pos = np.searchsorted(s2, s1 + max_delay, 'right') - np.searchsorted(s2, s1, 'right')
    neg = np.searchsorted(s2, s1, 'left') - np.searchsorted(s2, s1 - max_delay, 'left')
    zero = np.searchsorted(s2, s1, 'right') - np.searchsorted(s2, s1, 'left')
    return int(pos.sum()), int(neg.sum()), int(zero.sum())


def directionality(spike_ms, order, positions, max_delay_ms=7.0):
    """spike_propagation_directionality: forward (positive-lag) and reverse spike pairs per electrode distance."""
    keys, pairs = _pairs(spike_ms, order)
    counts = collections.defaultdict(lambda: [0, 0])
    for a, b in pairs:
        s1, s2 = np.asarray(spike_ms[a]), np.asarray(spike_ms[b])
        if not len(s1) or not len(s2):
            continue
        p, n, _ = _lag_counts(s1, s2, max_delay_ms)
        dd = round(abs(positions[a] - positions[b]), 6)
        counts[dd][0] += p
        counts[dd][1] += n
    d = np.array(sorted(counts))
    return dict(distances=d, forward=np.array([counts[x][0] for x in d]), reverse=np.array([counts[x][1] for x in d]))


def _window_pi(s1, s2, max_delay_ms, min_spikes):
    """rolling_propagation_index of one window: |R - L| / (R + L), zero lag excluded; NaN with fewer than 2 spikes
    on either channel or fewer than min_spikes spike pairs."""
    if len(s1) >= 2 and len(s2) >= 2:
        p, n, z = _lag_counts(s1, s2, max_delay_ms)
        if p + n + z >= min_spikes and p + n > 0:
            return abs(p - n) / (p + n)
    return np.nan


def partial_pi(spike_ms, order, t_to_ms, max_delay_ms=30.0, min_spikes=10):
    """One provisional window [0, t_to_ms) for when no complete PI window exists yet: the same rule as RollingPI
    but a shorter window, so its values are not comparable with complete windows. {pair: PI}."""
    keys, pairs = _pairs(spike_ms, order)
    out = {}
    for a, b in pairs:
        s1, s2 = np.asarray(spike_ms[a]), np.asarray(spike_ms[b])
        out[(a, b)] = _window_pi(s1[(s1 >= 0) & (s1 < t_to_ms)], s2[(s2 >= 0) & (s2 < t_to_ms)], max_delay_ms, min_spikes)
    return out


class RollingPI:
    """rolling_propagation_index, incremental: finished windows never change, so each is computed once.
    PI = |R - L| / (R + L) over the cross-correlogram within ±max_delay (zero lag excluded), NaN when a
    window has fewer than 2 spikes on either channel or fewer than min_spikes spike pairs."""

    def __init__(self):
        self.key = None

    def update(self, spike_ms, order, positions, now_ms, window_s=60.0, step_s=10.0, max_delay_ms=30.0,
               min_spikes=10, version=0):
        key = (version, tuple(order), window_s, step_s, max_delay_ms, min_spikes, tuple(sorted(spike_ms)))
        if key != self.key:
            self.key, self.starts, self.pi = key, [], {}
        keys, pairs = _pairs(spike_ms, order)
        win, step = window_s * 1e3, step_s * 1e3
        s = self.starts[-1] + step if self.starts else 0.0
        while s + win <= now_ms:
            for a, b in pairs:
                s1 = np.asarray(spike_ms[a])
                s2 = np.asarray(spike_ms[b])
                s1 = s1[(s1 >= s) & (s1 < s + win)]
                s2 = s2[(s2 >= s) & (s2 < s + win)]
                self.pi.setdefault((a, b), []).append(_window_pi(s1, s2, max_delay_ms, min_spikes))
            self.starts.append(s)
            s += step
        dist = {pr: round(abs(positions[pr[0]] - positions[pr[1]]), 6) for pr in pairs}
        return dict(starts_s=np.asarray(self.starts) / 1e3, pairs=pairs,
                    pi={pr: np.asarray(self.pi.get(pr, [])) for pr in pairs}, distances=dist)
