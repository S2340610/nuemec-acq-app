"""Map detectors of the lab's velocity and directionality report: cross-correlation, GCC-PHAT and delay-and-sum
beamforming (numpy + scipy only, written for the app; same arithmetic as the report's code and as the
semi-synthetic benchmark, checked in tests/test_mapdet.py).

Each method turns the referenced electrodes (map order, equal spacing over the electrode span) into a time x
slowness map (slowness = 1 / speed, s/m; positive = travelling from the first electrode towards the last):
  cross-correlation  every electrode pair: normalised cross-correlation in windows of `win_ms` (1 ms steps), lag
                     -> slowness = lag / distance, summed over the pairs;
  GCC-PHAT           the same with the phase transform (Hann window, mean removed, |lag| < `zero_lag_ms` tapered
                     to 0). As in the report's code, it first applies its own causal 300-5000 Hz Butterworth filter
                     (order 4) to every piece and rounds the signal to float32. As in the report's corrected file
                     (gcc_phat_corrected.py), only 300-5000 Hz is kept after the phase transform;
  beamforming        for every slowness, each electrode shifted by its delay (linear interpolation) and averaged;
                     energy in bins of `bin_ms`, smoothed with a Gaussian of `smooth_ms`.

Detection (as the benchmark): the signal is cut into pieces of `piece_s` (5 s) from the start of the stream, each
computed with 0.2 s of signal on both sides. Each map is rescaled to a robust z, (E - median) / (1.4826 MAD) of the
same piece, so one threshold works on any recording. Spikes are the report's local maxima (the report's
estimate_spikes_from_energy_map) with z >= `thr`, at most one per `sep_ms` over all slownesses, that fall inside
the piece. A piece is computed once the 0.2 s after it have arrived, so detections come up to piece_s + 0.2 s late
(online); the pieces are the same whatever the chunk size, so online and offline give identical spikes.

Each detection also becomes one spike per electrode, so the app's tabs work unchanged: the delay-and-sum signal at
the detected slowness is searched around the map time (map window / 2, or bin + 2 smoothing SD for beamforming) for
its largest |value| (= the arrival at the first electrode), and each electrode's spike is its largest |value|
within 0.5 ms of the expected arrival.
"""
import collections
from itertools import combinations

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter

from . import workers as WK

METHODS = ('xcorr', 'gcc', 'beam')
PAD_S = 0.2          # signal on both sides of a piece
REFINE_MS = 0.5      # per-electrode search around the expected arrival
SLOWNESS_STEP = 0.01 # s/m between map rows
# Pieces are computed in worker PROCESSES (workers.py; v0.9.15 used threads, which share one Python lock). v0.9.17:
# each piece is also split into WORKERS parts that run at once, so one piece uses all the workers' cores.
WORKERS = WK.WORKERS


def slowness_grid(v_min):
    """Rows of the map: -1/v_min .. +1/v_min in steps of about 0.01 s/m (an odd number of rows, 0 included)."""
    s = 1.0 / float(v_min)
    return s, 2 * int(round(s / SLOWNESS_STEP)) + 1


def _interp_np(fp, xp, x):
    """np.interp(x, xp, fp[:, c], left=0, right=0) for every column c at once (numpy's formula)."""
    out = np.zeros((len(x), fp.shape[1]))
    if len(xp) == 1:
        out[x == xp[0]] = fp[0]
        return out
    j = np.searchsorted(xp, x, side='right') - 1
    inside = (j >= 0) & (x <= xp[-1])
    last = inside & (j >= len(xp) - 1)
    mid = inside & ~last
    jm = j[mid]
    slope = (fp[jm + 1] - fp[jm]) / (xp[jm + 1] - xp[jm])[:, None]
    out[mid] = slope * (x[mid] - xp[jm])[:, None] + fp[jm]
    out[last] = fp[-1]
    return out


def _interp_lin(fp, xp, x):
    """Two-point linear interpolation, 0 outside (the benchmark's GCC-PHAT mapping)."""
    if len(xp) == 1:
        out = np.zeros((len(x), fp.shape[1]))
        out[x == xp[0]] = fp[0]
        return out
    i = np.clip(np.searchsorted(xp, x, side='right') - 1, 0, len(xp) - 2)
    t = (x - xp[i]) / (xp[i + 1] - xp[i])
    out = (1.0 - t)[:, None] * fp[i] + t[:, None] * fp[i + 1]
    out[(x < xp[0]) | (x > xp[-1])] = 0.0
    return out


def _xcorr_pair(d, p, W, step, L):
    """Normalised windowed cross-correlation (rows: lag -L..L; columns: windows), sum_t p[t + lag] d[t] within each
    window / (|p_w| |d_w|); a lag as long as the window gives 0."""
    n = len(p)
    starts = np.arange(0, n - W + 1, step)
    out = np.zeros((2 * L + 1, len(starts)))
    c2p = np.concatenate([[0], np.cumsum(p * p)])
    c2d = np.concatenate([[0], np.cumsum(d * d)])
    den = np.sqrt((c2p[starts + W] - c2p[starts]) * (c2d[starts + W] - c2d[starts]))
    prod, Q = np.empty(n), np.empty(n + 1)            # reused for every lag (no new arrays per lag)
    for j, lag in enumerate(range(-L, L + 1)):
        if abs(lag) >= W:
            continue
        m, z = n - abs(lag), max(0, -lag)              # products start at sample z; before it the sum is 0
        if lag >= 0:
            np.multiply(p[lag:], d[:m], out=prod[:m])
        else:
            np.multiply(p[:m], d[-lag:], out=prod[:m])
        Q[:z + 1] = 0.0
        np.cumsum(prod[:m], out=Q[z + 1:z + 1 + m])
        k0, k1 = max(0, -lag), min(W, W - lag)
        out[j] = Q[starts + k1] - Q[starts + k0]
    return np.where(den > 0, out / np.where(den > 0, den, 1), 0.0)


def xcorr_map(y, pos, fs, win_ms, max_s, rows, step_ms=1.0, pairs=None, fft=True, block=1024, w0=0, w1=None):
    """y (n, N) float64, pos (N,) metres. Returns map (rows, cols), time axis (s, window centres), slowness axis.
    v0.9.18: fft=True computes each window's correlation with the FFT (zero-padded, so no wrap-around): the same
    sums as the per-lag cumulative sums of v0.9.15 (fft=False), up to rounding (about 1e-13 of the map), and
    5-10 times faster. Only windows w0..w1-1 (one worker's share; each window on its own). pairs: only these
    electrode pairs (fft=False only; default all)."""
    n, N = y.shape
    W, step = int(round(win_ms * 1e-3 * fs)), int(round(step_ms * 1e-3 * fs))
    sa = np.linspace(-max_s, max_s, rows)
    if not fft:
        starts = np.arange(0, n - W + 1, step)
        E = np.zeros((rows, len(starts)))
        for i, j in (pairs if pairs is not None else combinations(range(N), 2)):
            dist = abs(float(pos[j] - pos[i]))
            L = int(round(max_s * dist * fs))
            xc = _xcorr_pair(y[:, i], y[:, j], W, step, L)
            xp = ((np.arange(2 * L + 1) - L) * (1 / fs)) / dist
            E = E + _interp_np(xc, xp, sa)
        return E, (starts + 0.5 * W) / float(fs), sa
    starts = np.arange(0, n - W + 1, step)[w0:w1]
    E = np.zeros((rows, len(starts)))
    prs = list(combinations(range(N), 2))
    dist = {pr: abs(float(pos[pr[1]] - pos[pr[0]])) for pr in prs}
    Ls = {pr: int(round(max_s * dist[pr] * fs)) for pr in prs}
    Lmax = min(max(Ls.values(), default=0), W - 1)
    nfft = 1 << int(W + Lmax - 1).bit_length()          # >= W + Lmax: no wrap-around for |lag| <= Lmax
    for b0 in range(0, len(starts), block):
        st = starts[b0:b0 + block]
        idx = st[:, None] + np.arange(W)[None, :]
        F, en = [], []
        for c in range(N):
            seg = y[:, c][idx]
            F.append(np.fft.rfft(seg, n=nfft, axis=1))
            en.append(np.einsum('ij,ij->i', seg, seg))   # window energy
        for (i, j) in prs:
            L = Ls[(i, j)]
            r = np.fft.irfft(F[j] * np.conj(F[i]), n=nfft, axis=1)   # r[lag] = sum_t y_j[t + lag] y_i[t]
            lags = np.arange(-L, L + 1)
            xc = r[:, lags % nfft].T                                  # (2L + 1, windows)
            if L >= W:
                xc[np.abs(lags) >= W] = 0.0                           # as v0.9.15: a lag as long as the window is 0
            den = np.sqrt(en[i] * en[j])
            xc = np.where(den > 0, xc / np.where(den > 0, den, 1), 0.0)
            xp = (lags * (1 / fs)) / dist[(i, j)]
            E[:, b0:b0 + len(st)] += _interp_np(xc, xp, sa)
    return E, (starts + 0.5 * W) / float(fs), sa


def gcc_map(y, pos, fs, win_ms, max_s, rows, zero_lag_ms=0.15, step_ms=1.0, eps=1e-12, block=1024, w0=0, w1=None):
    """w0, w1: only windows w0..w1-1 (one worker's share; each window is computed on its own, so the columns are
    the same as in the whole map)."""
    n, N = y.shape
    hi = min(5000.0, 0.45 * fs)
    sos = signal.butter(4, [300.0, hi], btype='bandpass', fs=fs, output='sos')
    x = signal.sosfilt(sos, y, axis=0).astype(np.float32).astype(np.float64)
    W, step = int(round(win_ms * 1e-3 * fs)), int(round(step_ms * 1e-3 * fs))
    pairs = list(combinations(range(N), 2))
    dist = {pr: abs(float(pos[pr[1]] - pos[pr[0]])) for pr in pairs}
    Ls = {pr: int(round(max_s * dist[pr] * fs)) for pr in pairs}
    Lmax = max(Ls.values(), default=0)
    m = max(W, 2 * Lmax + 1)
    nfft = 1 if m <= 1 else 1 << (m - 1).bit_length()
    hann = np.hanning(W)
    fr = np.fft.rfftfreq(nfft, 1 / fs)
    band = ((fr >= 300.0) & (fr <= 5000.0)).astype(float)   # gcc_phat_corrected.py: keep 300-5000 Hz after PHAT
    starts = np.arange(0, n - W + 1, step)[w0:w1]
    sa = np.linspace(-max_s, max_s, rows)
    E = np.zeros((rows, len(starts)))
    zl = zero_lag_ms * 1e-3
    # v0.9.16: each block of windows is mapped and added to E at once, instead of keeping every pair's lags for the
    # whole piece first (32 electrodes: ~2.3 GB per piece). Every column gets the same sums in the same pair order,
    # so E is bit for bit the same as before (tests/test_mapdet_mp.py).
    tap, xps, rev = {}, {}, {}
    for pr in pairs:
        L = Ls[pr]
        lag = np.arange(-L, L + 1) / fs
        if zl > 0:
            a = np.abs(lag)
            taper = np.ones_like(a)
            inside = a <= zl
            taper[inside] = 0.5 * (1.0 - np.cos(np.pi * a[inside] / zl))
            tap[pr] = taper[:, None]
        xp = -lag / dist[pr]
        rev[pr] = bool(xp[0] > xp[-1])
        xps[pr] = xp[::-1] if rev[pr] else xp
    for b0 in range(0, len(starts), block):
        st = starts[b0:b0 + block]
        idx = st[:, None] + np.arange(W)[None, :]
        F = []
        for c in range(N):
            s = x[:, c][idx] * hann
            s = s - s.mean(axis=1, keepdims=True)
            F.append(np.fft.rfft(s, n=nfft, axis=1))
        for (i, j) in pairs:
            L = Ls[(i, j)]
            cs = F[i] * np.conj(F[j])
            g = np.fft.irfft(cs / np.maximum(np.abs(cs), eps) * band, n=nfft, axis=1)
            g = (g[:, :1] if L == 0 else np.concatenate((g[:, -L:], g[:, :L + 1]), axis=1)).T
            if zl > 0:
                g = g * tap[(i, j)]
            if rev[(i, j)]:
                g = g[::-1, :]
            E[:, b0:b0 + len(st)] += _interp_lin(g, xps[(i, j)], sa)
    return E, (starts + 0.5 * W) / float(fs), sa


def _shift_add(acc, fp, delta):
    """acc += fp read at t + delta (t = 0..n-1; linear interpolation, 0 outside), as np.interp(t + delta, t, fp,
    left=0, right=0) but with one fraction for the whole trace (differs from np.interp by rounding only). Only the
    samples inside the trace are added (adding 0 elsewhere would change nothing)."""
    n = len(fp)
    j0 = int(np.floor(delta))
    f = delta - j0
    lo = max(0, -j0)
    hi = min(n - 1, n - 1 - j0 - (1 if f > 0 else 0))   # last t with t + delta <= n - 1
    if hi < lo:
        return
    base = fp[lo + j0:hi + j0 + 1]
    if f > 0:
        acc[lo:hi + 1] += (fp[lo + j0 + 1:hi + j0 + 2] - base) * f + base
    else:
        acc[lo:hi + 1] += base
    if hi + 1 <= n - 1 and float(hi + 1) + delta == n - 1:   # t + delta rounds to the last sample: np.interp keeps it
        acc[hi + 1] += fp[n - 1]


def beam_map(y, pos, fs, bin_ms, smooth_ms, max_s, rows, r0=0, r1=None):
    """r0, r1: only slowness rows r0..r1-1 (one worker's share; every row is computed on its own)."""
    n, N = y.shape
    p = max(1, int(round(bin_ms * 1e-3 * fs)))
    n = (n // p) * p                                   # whole bins only
    y = y[:n]
    pos = np.asarray(pos, float) - float(np.min(pos))
    sa = np.linspace(-max_s, max_s, rows)
    sig = smooth_ms * 1e-3 * fs / p
    r1 = rows if r1 is None else r1
    E = np.zeros((r1 - r0, n // p))
    acc = np.empty(n)                                  # reused for every slowness
    cols = [np.ascontiguousarray(y[:, ch]) for ch in range(N)]
    for r, s in enumerate(sa[r0:r1]):
        acc[:] = 0.0
        for ch in range(N):
            _shift_add(acc, cols[ch], pos[ch] * s * fs)
        b = acc.reshape(-1, p).mean(axis=1) / N
        E[r] = gaussian_filter1d(b * b, sigma=sig) if sig > 0 else b * b
    return E, np.arange(n // p) * (p / fs) + 0.5 * p / fs, sa


def _axis_step(a):
    d = np.diff(a)
    d = d[np.isfinite(d)]
    s = float(np.nanmedian(np.abs(d))) if d.size else 1.0
    return s if s > 0 else 1.0


def peaks(Z, ta, sa, sep_s, thr):
    """The report's estimate_spikes_from_energy_map(threshold_abs=thr, min_slowness_separation 10 s/m, i.e. over
    all slownesses): local maxima >= thr, at most one per sep_s, the largest first. Returns [(row, col)]."""
    tr = max(1, int(round(sep_s / _axis_step(ta))))
    sr = max(1, int(round(10.0 / _axis_step(sa))))
    ok = np.isfinite(Z)
    safe = np.where(ok, Z, -np.inf)
    lm = maximum_filter(safe, size=(2 * sr + 1, 2 * tr + 1), mode='nearest')
    cand = np.argwhere(ok & (safe >= thr) & (safe >= lm))
    if not len(cand):
        return []
    rows, cols = cand[:, 0], cand[:, 1]
    order = np.argsort(safe[rows, cols])[::-1]
    sup = np.zeros(Z.shape, bool)
    out = []
    for o in order:
        r, c = int(rows[o]), int(cols[o])
        if sup[r, c]:
            continue
        out.append((r, c))
        sup[max(0, r - sr):r + sr + 1, max(0, c - tr):c + tr + 1] = True
    return out


def compute_map(method, y, pos, fs, prm):
    max_s, rows = (prm['max_s'], prm['rows']) if 'max_s' in prm else slowness_grid(prm['v_min'])
    if method == 'xcorr':
        return xcorr_map(y, pos, fs, prm['xc_win_ms'], max_s, rows)
    if method == 'gcc':
        return gcc_map(y, pos, fs, prm['gc_win_ms'], max_s, rows, zero_lag_ms=prm['gc_zl_ms'])
    return beam_map(y, pos, fs, prm['bf_bin_ms'], prm['bf_smooth_ms'], max_s, rows)


def threshold(method, prm):
    return prm['xc_thr'] if method == 'xcorr' else prm['gc_thr'] if method == 'gcc' else prm['bf_thr']


def search_radius(method, prm, fs):
    """Samples around the map time in which the spike lies."""
    if method == 'xcorr':
        return int(round(prm['xc_win_ms'] * 1e-3 * fs / 2))
    if method == 'gcc':
        return int(round(prm['gc_win_ms'] * 1e-3 * fs / 2))
    return int(round((prm['bf_bin_ms'] + 2 * prm['bf_smooth_ms']) * 1e-3 * fs))


def _parts(method, y, pos, fs, prm, nparts):
    """How a piece is shared between nparts workers: slowness rows (beamforming) or windows (GCC-PHAT and, since
    v0.9.18, cross-correlation). Every row and window is computed on its own, so the joined map is the same as the
    whole map."""
    max_s, rows = (prm['max_s'], prm['rows']) if 'max_s' in prm else slowness_grid(prm['v_min'])
    n, N = y.shape
    if method == 'beam':
        return [dict(r0=a, r1=b) for a, b in WK.split(rows, nparts)]
    if method in ('gcc', 'xcorr'):                     # v0.9.18: cross-correlation (FFT) by windows too
        W = int(round(prm['gc_win_ms' if method == 'gcc' else 'xc_win_ms'] * 1e-3 * fs))
        nw = len(np.arange(0, n - W + 1, int(round(1e-3 * fs))))
        return [dict(w0=a, w1=b) for a, b in WK.split(nw, nparts)] or [dict()]
    raise ValueError(f'unknown map method {method!r}')


def map_part(method, y, pos, fs, prm, part):
    """One worker's share of a piece's map (see _parts)."""
    max_s, rows = (prm['max_s'], prm['rows']) if 'max_s' in prm else slowness_grid(prm['v_min'])
    if method == 'xcorr':
        return xcorr_map(y, pos, fs, prm['xc_win_ms'], max_s, rows, **part)
    if method == 'gcc':
        return gcc_map(y, pos, fs, prm['gc_win_ms'], max_s, rows, zero_lag_ms=prm['gc_zl_ms'], **part)
    return beam_map(y, pos, fs, prm['bf_bin_ms'], prm['bf_smooth_ms'], max_s, rows, **part)


def join_parts(method, results):
    """The whole map from the parts, in order: rows stacked (beamforming) or windows side by side."""
    if method == 'beam':
        return np.vstack([r[0] for r in results]), results[0][1], results[0][2]
    return np.hstack([r[0] for r in results]), np.concatenate([r[1] for r in results]), results[0][2]


def detect_piece(method, y, a, c, end, pos, fs, prm, half):
    """One piece: y = signal from sample a (detector samples), detections whose map time is in [c, end).
    Returns [(t_first, slowness, z, [(k, t, amp, waveform), ...], t_map)], times in detector samples (t_map: the
    map's own time, a float)."""
    E, ta, sa = compute_map(method, y, pos, fs, prm)
    return detect_from_map(method, E, ta, sa, y, a, c, end, pos, fs, prm, half)


def detect_from_map(method, E, ta, sa, y, a, c, end, pos, fs, prm, half):
    """detect_piece once the map is known (the app computes the map in parts, then this in its own process)."""
    if E.size == 0:
        return []
    med = np.median(E)
    mad = 1.4826 * np.median(np.abs(E - med)) + 1e-12
    Z = (E - med) / mad
    y32 = y.astype(np.float32).astype(np.float64)
    R = search_radius(method, prm, fs)
    h = max(1, int(round(REFINE_MS * 1e-3 * fs)))
    n, N = y.shape
    out = []
    for r, col in peaks(Z, ta, sa, prm['sep_ms'] * 1e-3, threshold(method, prm)):
        tt = (ta[col] + a / fs) * fs
        if not (c <= tt < end):
            continue
        s = float(sa[r])
        d = np.round(np.asarray(pos) * s * fs).astype(np.int64)        # arrival delay of each electrode
        te = int(round(tt)) - a
        t0s = np.arange(te - R, te + R + 1)
        t0s = t0s[(t0s + d.min() >= 0) & (t0s + d.max() < n)]
        if not len(t0s):
            continue
        ds = np.zeros(len(t0s))
        for k in range(N):
            ds += y32[t0s + d[k], k]
        score = np.abs(ds)
        if method == 'gcc':                    # GCC-PHAT weights its window with a Hann window: prefer its centre
            score = score * np.cos(np.pi * (t0s - te) / (2 * R + 2)) ** 2
        t0 = int(t0s[np.argmax(score)])
        spk = []
        for k in range(N):
            lo = t0 + d[k] - h
            if lo < 0 or t0 + d[k] + h >= n:
                continue
            t = lo + int(np.argmax(np.abs(y32[lo:lo + 2 * h + 1, k])))
            if t - half < 0 or t + half >= n:
                continue
            w = y32[t - half:t + half + 1, k].copy()
            amp = float(w[half])
            if half > 0:
                w = w - w[:half].mean()
            spk.append((k, a + t, amp, w.astype(np.float32)))
        out.append((a + t0 + int(d.min()), s, float(Z[r, col]), spk, float(tt)))
    return sorted(out, key=lambda e: e[0])


shutdown_all = WK.shutdown_all   # v0.9.16 name, kept (the app calls workers.shutdown_all)


class MapDetector:
    """Streams referenced samples (n, N). Each finished piece is split into WORKERS parts (_parts) that are computed
    at once in the worker processes; the parts are joined and the detections found in this process (fast)."""

    def __init__(self, method, n_el, fs, span_mm, prm, half, workers=None):
        self.method, self.N, self.fs, self.prm, self.half = method, int(n_el), float(fs), dict(prm), int(half)
        self.pos = np.arange(self.N) * (span_mm / 1000.0) / max(self.N - 1, 1)   # metres, as the benchmark
        self.error = ''
        self.piece = max(1, int(round(prm['piece_s'] * fs)))
        self.pad = int(round(PAD_S * fs))
        self.buf = np.zeros((0, self.N))
        self.buf_start = 0            # detector sample of buf[0]
        self.seen = 0
        self.next_c = 0               # start of the next piece to compute
        self.jobs = collections.deque()   # (futures of the parts, y, a, c, end) per piece, in order
        self.pool = WK.Pool(workers)
        self.workers = self.pool.workers
        self.closed = False

    def _submit(self, end_of_stream):
        while True:
            c = self.next_c
            need = c + self.piece + self.pad
            if c >= self.seen or (need > self.seen and not end_of_stream):
                return
            a = max(0, c - self.pad)
            b = min(self.seen, need)
            y = self.buf[a - self.buf_start:b - self.buf_start].copy()
            end = min(c + self.piece, self.seen) if end_of_stream and need > self.seen else c + self.piece
            futs = [self.pool.submit(map_part, self.method, y, self.pos, self.fs, self.prm, part)
                    for part in _parts(self.method, y, self.pos, self.fs, self.prm, self.workers)]
            self.jobs.append((futs, y, a, c, end))
            self.next_c = c + self.piece
            keep = max(0, self.next_c - self.pad - self.buf_start)
            self.buf = self.buf[keep:]
            self.buf_start += keep

    def feed(self, y):
        if len(y):
            self.buf = np.vstack([self.buf, np.asarray(y, np.float64)]) if len(self.buf) else np.asarray(y, np.float64).copy()
            self.seen += len(y)
        self._submit(False)

    def flush(self):
        """End of the stream: compute the last (shorter) piece too."""
        self._submit(True)

    def collect(self, wait=False, timeout=None):
        """Finished pieces, in order (all of them when wait)."""
        out = []
        while self.jobs:
            futs, y, a, c, end = self.jobs[0]
            if not wait and timeout and not all(f.done() for f in futs):
                for f in futs:
                    try:
                        f.result(timeout=timeout)
                    except Exception:      # still running (timeout) or failed: handled below
                        break
                timeout = None
            if not wait and not all(f.done() for f in futs):
                break
            self.jobs.popleft()
            try:
                E, ta, sa = join_parts(self.method, [f.result() for f in futs])
                out += detect_from_map(self.method, E, ta, sa, y, a, c, end, self.pos, self.fs, self.prm, self.half)
            except Exception as e:         # keep streaming; the window shows the message
                self.error = f'{type(e).__name__}: {e}'
        return out

    def backlog(self):
        return len(self.jobs)

    def close(self):
        """Drop the pieces still waiting or being computed: the worker processes are stopped at once."""
        if not self.closed:
            self.closed = True
            self.pool.close()
