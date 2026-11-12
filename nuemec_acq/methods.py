"""The lab notebook's analysis methods (Neural_check&analysis_Oct2026.ipynb) that are not in the Neural GUI.

Pure functions on numpy arrays (scikit-learn is imported inside the functions that need it), so the same code
runs on the live stream (the last N seconds) and on a recording (the whole selected window). Every function
names the notebook cell it comes from. Where the notebook only plots a quantity without defining it, the
definition used here is stated in the docstring.

  filters       notch_sos, binomial_sos, downsample
  references    reference_extra (weighted Laplacian, single channel)
  detection     detect_cap_zscore, detect_events_multichannel, cut_waveforms
  clustering    cluster_kmeans_raw, cluster_gmm, cluster_hdbscan, cluster_events_gmm, embed, quality
  firing rate   rate_series, linear_fit, piecewise_fits, cluster_rates, reconstruct_with_nan, isi_over_time,
                poisson_ks
  multichannel  snippets, local_bipolar, realign, event_features, footprint_metrics
  propagation   rolling_crosscorr, snapshot_scores, lag_velocity, detectable_velocities, jitter_times,
                directionality_by_period, notebook_pi
"""
import itertools

import numpy as np
from scipy import signal

# ---------------------------------------------------------------- filters
FIBRES = {"C fibres": (0.5, 2), "Aδ fibres": (5, 30), "Aβ fibres": (30, 70), "Aα fibres (motor)": (70, 120)}  # cell 59


def notch_sos(freqs, fs, q=30.0):
    """Cascade of IIR notches (cell 26: 'notch', quality factor 30)."""
    secs = [signal.tf2sos(*signal.iirnotch(f, q, fs)) for f in freqs if 0 < f < fs / 2]
    return np.vstack(secs) if secs else None


def binomial_sos(n=4):
    """Binomial weighted-average FIR (cell 12 'fir': 'Binomial Weighted Average Filter', n = 4): taps are the
    n-th row of Pascal's triangle / 2^n, i.e. n cascaded (1 + z^-1) / 2 sections, so it runs causally with
    sosfilt state. A smoothing filter: zero gain at fs/2. (The notebook calls FIR_smooth(x, n=4) but does not
    define it; the binomial weights are what its comment describes.)"""
    return np.tile([0.5, 0.5, 0.0, 1.0, 0.0, 0.0], (max(1, int(n)), 1))


def downsample(x, q=2):
    """Keep every q-th sample (cell 32, after the band-pass: x.iloc[::2]) or, for a non-integer q, decimate."""
    if float(q).is_integer():
        return x[::int(q)]
    return signal.resample_poly(x, 2, int(round(2 * q)), axis=0)


# ---------------------------------------------------------------- references
def reference_extra(y, kind, k=0):
    """y: (n, channels) in electrode order. 'Weighted Laplacian' (cell 52): each channel minus the average of
    all the others weighted by 1 / electrode distance (weights sum to 1). 'Channel' (cell 42, ref_ch_name = a
    channel): subtract channel k from all channels."""
    n = y.shape[1]
    if kind == 'Weighted Laplacian':
        out = np.empty_like(y)
        for i in range(n):
            others = [j for j in range(n) if j != i]
            if not others:
                out[:, i] = y[:, i]
                continue
            w = 1.0 / np.abs(np.array(others) - i)
            w /= w.sum()
            out[:, i] = y[:, i] - y[:, others] @ w
        return out
    if kind == 'Channel':
        return y - y[:, [min(max(k, 0), n - 1)]]
    return y


# ---------------------------------------------------------------- detection
def detect_cap_zscore(x, low_threshold=0.5, min_distance=30, artifact_uv=300.0):
    """Cell 71 'detect_CAPs': samples above artifact_uv (µV) are masked, the rest is z-scored (NaN-aware),
    peaks above low_threshold SD at least min_distance samples apart. artifact_uv=None: no masking (cell 105)."""
    x = np.asarray(x, dtype=float)
    xm = x.copy()
    if artifact_uv:
        xm[np.abs(xm) > artifact_uv] = np.nan
    m, s = np.nanmean(xm), np.nanstd(xm)
    z = (xm - m) / (s if s > 0 else 1.0)
    z = np.nan_to_num(z, nan=0.0)
    peaks, _ = signal.find_peaks(z, height=low_threshold, distance=max(1, int(min_distance)))
    return peaks


def robust_zscore(x):
    """Cell 129: (x - median) / (MAD / 0.6745), falling back to the SD when the MAD is zero."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) / 0.6745
    if mad == 0 or np.isnan(mad):
        mad = np.nanstd(x)
    return (x - med) / mad


def detect_events_multichannel(detect_mat, fs, low_threshold=4.0, min_distance_ms=1.0, merge_window_ms=1.0,
                               polarity="positive"):
    """Cell 129: events on every channel (robust z-score, find_peaks), merged when closer than merge_window_ms;
    returns (event_samples, channel index with the largest amplitude per event). detect_mat: samples x channels."""
    min_distance = max(1, int(min_distance_ms * 1e-3 * fs))
    merge_window = int(merge_window_ms * 1e-3 * fs)
    events = []
    for ci in range(detect_mat.shape[1]):
        z = robust_zscore(detect_mat[:, ci])
        if polarity == "positive":
            p, _ = signal.find_peaks(z, height=low_threshold, distance=min_distance)
            a = z[p]
        elif polarity == "negative":
            p, _ = signal.find_peaks(-z, height=low_threshold, distance=min_distance)
            a = np.abs(z[p])
        elif polarity == "both":
            pp, _ = signal.find_peaks(z, height=low_threshold, distance=min_distance)
            pn, _ = signal.find_peaks(-z, height=low_threshold, distance=min_distance)
            p = np.concatenate([pp, pn])
            a = np.abs(z[p])
            o = np.argsort(p)
            p, a = p[o], a[o]
        else:
            raise ValueError("polarity must be positive, negative, or both")
        events.extend((int(pi), ci, float(ai)) for pi, ai in zip(p, a))
    if not events:
        return np.array([], int), np.array([], int)
    events.sort(key=lambda e: e[0])
    samples, chans = [], []
    group = [events[0]]
    for ev in events[1:]:
        if ev[0] - group[-1][0] <= merge_window:
            group.append(ev)
        else:
            b = max(group, key=lambda e: e[2])
            samples.append(b[0])
            chans.append(b[1])
            group = [ev]
    b = max(group, key=lambda e: e[2])
    samples.append(b[0])
    chans.append(b[1])
    return np.array(samples, int), np.array(chans, int)


def cut_waveforms(x, idx, before, after=None):
    """Cell 105: x[idx - before : idx + after] per spike, zero-padded at the edges (after defaults to before)."""
    after = before if after is None else after
    out = np.zeros((len(idx), before + after), dtype=float)
    for i, p in enumerate(idx):
        a, b = max(0, p - before), min(len(x), p + after)
        w = x[a:b]
        if len(w) < before + after:
            left = (before + after - len(w)) // 2
            w = np.pad(w, (left, before + after - len(w) - left))
        out[i] = w
    return out


def duration_10_90(w):
    """Cell 105 'compute_spike_duration': samples above 10 % of the peak minus samples above 90 %."""
    return int(np.sum(w > 0.1 * np.max(w)) - np.sum(w > 0.9 * np.max(w)))


def duration_extent(w):
    """Cell 114 'compute_spike_duration': first to last non-zero sample (used as a clustering feature)."""
    nz = np.where(w != 0)[0]
    return int(nz[-1] - nz[0]) if len(nz) else len(w)


# ---------------------------------------------------------------- clustering
def _wave_features(waves, kind):
    waves = np.asarray(waves, float)
    ptp = waves.max(1) - waves.min(1)
    energy = (waves ** 2).sum(1)
    if kind == 'ptp_energy':
        return np.column_stack([ptp, energy])
    if kind == 'ptp_duration_energy':  # as run in the notebook: the 'duration' is the non-zero extent (cell 114's definition wins)
        return np.column_stack([ptp, np.array([duration_extent(w) for w in waves], float), energy])
    if kind == 'mean_ptp_duration':
        return np.column_stack([waves.mean(1), ptp, np.array([duration_extent(w) for w in waves], float)])
    raise ValueError(kind)


def cluster_kmeans_raw(waves, n_clusters):
    """Cell 114 'classify_spikes_kmeans': KMeans(random_state=42) on (peak-to-peak, energy), NOT standardised
    (the Neural GUI's version standardises). Returns (labels, features)."""
    from sklearn.cluster import KMeans
    f = _wave_features(waves, 'ptp_energy')
    return KMeans(n_clusters=n_clusters, random_state=42).fit(f).labels_, f


def cluster_gmm(waves, n_clusters):
    """Cell 114 'classify_spikes_gmm': standardised (peak-to-peak, duration, energy), GaussianMixture(42). The
    duration is the first-to-last non-zero extent: cell 114 defines compute_spike_duration after the classifier,
    so that definition is the one the notebook runs (not the 10-90 % one of cell 105)."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    f = StandardScaler().fit_transform(_wave_features(waves, 'ptp_duration_energy'))
    return GaussianMixture(n_components=n_clusters, random_state=42).fit_predict(f), f


def cluster_hdbscan(waves, min_cluster_size=5):
    """Cell 114 'classify_spikes_hdbscan': standardised (mean, peak-to-peak, extent), HDBSCAN. -1 = noise."""
    from sklearn.cluster import HDBSCAN
    from sklearn.preprocessing import StandardScaler
    f = StandardScaler().fit_transform(_wave_features(waves, 'mean_ptp_duration'))
    return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(f), f


def cluster_events_gmm(X, n_components_range=range(2, 11), pca_variance=0.90, random_state=42):
    """Cell 131: standardise, PCA (keep 90 % variance), diagonal GMM for each k, best k by BIC."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    good = np.all(np.isfinite(X), axis=1)
    Xs = StandardScaler().fit_transform(X[good])
    Xp = PCA(n_components=pca_variance, random_state=random_state).fit_transform(Xs)
    ks = [k for k in n_components_range if k <= len(Xp)]
    bics, gmms = [], []
    for k in ks:
        g = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=random_state).fit(Xp)
        bics.append(g.bic(Xp))
        gmms.append(g)
    best = int(np.argmin(bics))
    labels = np.full(X.shape[0], -1, int)
    labels[good] = gmms[best].predict(Xp)
    return dict(labels=labels, good_rows=good, X_pca=Xp, bics=np.array(bics), ks=ks, k=ks[best])


def embed(waves, kind='PCA', n_components=3):
    """Low-dimensional view of the waveforms (cell 114 'dim_red_umap'). UMAP needs the umap-learn package and is
    used only if it is installed; otherwise PCA is returned."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(np.asarray(waves, float))
    if kind == 'UMAP':
        try:
            import umap
            return umap.UMAP(random_state=42, n_neighbors=15, n_components=n_components).fit_transform(Xs), 'UMAP'
        except Exception:
            pass
    return PCA(n_components=min(n_components, Xs.shape[1], Xs.shape[0])).fit_transform(Xs), 'PCA'


def quality(features, labels):
    """Silhouette (higher better), Davies-Bouldin (lower better), Calinski-Harabasz (higher better); noise (-1)
    excluded. cell 114 imports these metrics."""
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    m = labels >= 0
    if len(np.unique(labels[m])) < 2 or m.sum() < 3:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    f, lab = features[m], labels[m]
    return dict(silhouette=float(silhouette_score(f, lab)), davies_bouldin=float(davies_bouldin_score(f, lab)),
                calinski_harabasz=float(calinski_harabasz_score(f, lab)))


# ---------------------------------------------------------------- firing rate and ISI statistics
def rate_series(times_s, bin_s=10.0, t_end=None):
    """Cell 109/123: spikes per second in bins of bin_s. Returns (bin centres in s, rate)."""
    times_s = np.asarray(times_s, float)
    t_end = (times_s.max() if len(times_s) else 0.0) if t_end is None else t_end
    bins = np.arange(0, max(t_end, bin_s) + bin_s, bin_s)
    counts, _ = np.histogram(times_s, bins=bins)
    return bins[:-1] + bin_s / 2, counts / bin_s


def linear_fit(t, y):
    """Cell 109: degree-1 polynomial fit; returns (slope, intercept)."""
    if len(t) < 2:
        return np.nan, np.nan
    s, i = np.polyfit(t, y, 1)
    return float(s), float(i)


def piecewise_fits(t, y, breakpoints):
    """Cell 123: a linear fit in each segment between the breakpoints (same units as t); returns a list of
    (start, end, slope, intercept)."""
    edges = [t[0] if len(t) else 0.0] + sorted(breakpoints) + [t[-1] if len(t) else 0.0]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() > 1:
            s, i = linear_fit(t[m], y[m])
            out.append((a, b, s, i))
    return out


def cluster_rates(times_s, labels, bin_s=10.0, t_end=None):
    """Cell 123: the firing-rate series of every cluster. Returns (t, {cluster: rate})."""
    labels = np.asarray(labels)
    t = None
    rates = {}
    for c in sorted(set(labels.tolist())):
        t, r = rate_series(np.asarray(times_s)[labels == c], bin_s, t_end)
        rates[c] = r
    return t, rates


def reconstruct_with_nan(waves, labels, keep):
    """Cell 120: concatenate the waveforms of the kept clusters, NaN for the others."""
    out = []
    for w, c in zip(waves, labels):
        out.extend(w if c in keep else [np.nan] * len(w))
    return np.array(out)


def isi_over_time(times_ms, window_s=10.0, isi_range_ms=20, bin_ms=1.0):
    """Cell 111: ISI histogram in consecutive windows. Returns (window centres in s, matrix windows x bins)."""
    times_ms = np.asarray(times_ms, float)
    if len(times_ms) < 2:
        return np.array([]), np.zeros((0, int(isi_range_ms / bin_ms)))
    wp = window_s * 1000
    centres, rows = [], []
    for start in np.arange(0, times_ms[-1], wp):
        s = times_ms[(times_ms >= start) & (times_ms < start + wp)]
        if len(s) > 1:
            rows.append(np.histogram(np.diff(s), bins=np.arange(0, isi_range_ms + bin_ms, bin_ms))[0])
            centres.append((start + wp / 2) / 1000)
    return np.array(centres), (np.array(rows) if rows else np.zeros((0, int(isi_range_ms / bin_ms))))


def poisson_ks(isi, seed=0):
    """Cell 112: KS test of the ISIs against an exponential (Poisson) distribution with the same rate.
    Returns (statistic, p); p < 0.05 means the spikes are not Poisson (bursting / structured)."""
    from scipy.stats import expon, ks_2samp
    isi = np.asarray(isi, float)
    isi = isi[np.isfinite(isi)]
    if len(isi) < 5 or isi.mean() <= 0:
        return np.nan, np.nan
    sim = expon.rvs(scale=isi.mean(), size=len(isi), random_state=seed)
    r = ks_2samp(isi, sim)
    return float(r.statistic), float(r.pvalue)


# ---------------------------------------------------------------- multichannel events (cells 128-138)
def snippets(mat, event_samples, fs, pre_ms=2.5, post_ms=2.5):
    """Cell 131: events x time x channels around each event; events too close to the edge are dropped."""
    pre, post = int(pre_ms * 1e-3 * fs), int(post_ms * 1e-3 * fs)
    keep = [i for i in event_samples if i - pre >= 0 and i + post < mat.shape[0]]
    if not keep:
        return np.empty((0, pre + post, mat.shape[1])), np.array([], int)
    return np.stack([mat[i - pre:i + post] for i in keep]), np.array(keep, int)


def local_bipolar(mat):
    """Cell 131: adjacent bipolar derivations (n channels -> n - 1)."""
    return mat[:, :-1] - mat[:, 1:]


def realign(snips, fs, search_ms=1.0):
    """Cell 131: shift each event so its largest absolute peak (any channel) sits at the centre."""
    n_ev, n_t, _ = snips.shape
    centre, search = n_t // 2, int(search_ms * 1e-3 * fs)
    out = np.zeros_like(snips)
    for i in range(n_ev):
        lo, hi = max(centre - search, 0), min(centre + search + 1, n_t)
        local = snips[i, lo:hi]
        t_loc, _ = np.unravel_index(np.argmax(np.abs(local)), local.shape)
        shift = centre - (lo + t_loc)
        out[i] = np.roll(snips[i], shift, axis=0)
        if shift > 0:
            out[i, :shift] = 0
        elif shift < 0:
            out[i, shift:] = 0
    return out


def width_ms(x, fs):
    """Cell 131: width at half the maximum absolute amplitude."""
    pk = int(np.argmax(np.abs(x)))
    amp = abs(x[pk])
    if amp == 0:
        return 0.0
    half = 0.5 * amp
    left = pk
    while left > 0 and abs(x[left]) > half:
        left -= 1
    right = pk
    while right < len(x) - 1 and abs(x[right]) > half:
        right += 1
    return (right - left) / fs * 1000


def event_features(raw_snips, bip_snips=None, fs=None):
    """Cell 131: per-channel peak / peak-to-peak / energy, dominant channel and amplitude, spatial focus,
    width and the bipolar peaks / energies. Returns (X, names)."""
    n_ev, _, n_ch = raw_snips.shape
    peak = np.max(np.abs(raw_snips), axis=1)
    ptp = np.ptp(raw_snips, axis=1)
    energy = np.sum(raw_snips ** 2, axis=1)
    feats, names = [], []
    for nm, arr in (("raw_peak", peak), ("raw_ptp", ptp), ("raw_energy", energy)):
        for c in range(n_ch):
            feats.append(arr[:, c])
            names.append(f"{nm}_ch{c}")
    dom = np.argmax(peak, axis=1)
    dom_amp = np.max(peak, axis=1)
    feats += [dom.astype(float), dom_amp, dom_amp / (np.sum(peak, axis=1) + 1e-12)]
    names += ["dominant_ch", "dominant_amp", "spatial_focus"]
    if fs is not None:
        feats.append(np.array([width_ms(raw_snips[i, :, dom[i]], fs) for i in range(n_ev)]))
        names.append("width_ms")
    if bip_snips is not None:
        bp, be = np.max(np.abs(bip_snips), axis=1), np.sum(bip_snips ** 2, axis=1)
        for b in range(bp.shape[1]):
            feats.append(bp[:, b])
            names.append(f"bip_peak_pair{b}_{b + 1}")
        for b in range(be.shape[1]):
            feats.append(be[:, b])
            names.append(f"bip_energy_pair{b}_{b + 1}")
        feats.append(np.max(bp, axis=1))
        names.append("max_bip_peak")
    return np.vstack(feats).T, names


def footprint_metrics(raw_snips, labels):
    """Per-cluster spatial footprint (cells 133-139). The notebook plots these quantities without defining
    them; the definitions used here are:
      spatial_focus      dominant-channel peak / sum of the channels' peaks (cell 131), median over events
      adjacency_fraction fraction of events whose two largest channels are neighbours; chance_adjacency = 2 / n
                         for n channels (a random pair is adjacent with that probability)
      spatial_roughness  mean |second difference| of the channel-peak profile normalised to its mean, per
                         event (0 = linear or flat across the electrodes; larger = irregular)
    Returns a list of dicts, one per cluster (label -1 = unclustered is skipped)."""
    n_ev, _, n_ch = raw_snips.shape
    peak = np.max(np.abs(raw_snips), axis=1)
    order = np.argsort(-peak, axis=1)
    adj = np.abs(order[:, 0] - order[:, 1]) == 1
    focus = peak.max(1) / (peak.sum(1) + 1e-12)
    prof = peak / (peak.mean(1, keepdims=True) + 1e-12)
    rough = np.mean(np.abs(np.diff(prof, n=2, axis=1)), axis=1) if n_ch >= 3 else np.zeros(n_ev)
    rows = []
    for c in sorted(set(labels.tolist())):
        if c < 0:
            continue
        m = labels == c
        rows.append(dict(cluster=int(c), n_events=int(m.sum()), adjacency_fraction=float(adj[m].mean()),
                         chance_adjacency=2.0 / n_ch, median_spatial_focus=float(np.median(focus[m])),
                         median_spatial_roughness=float(np.median(rough[m])),
                         q25_spatial_roughness=float(np.percentile(rough[m], 25)),
                         q75_spatial_roughness=float(np.percentile(rough[m], 75)),
                         dominant_channel=int(np.bincount(order[m, 0], minlength=n_ch).argmax()),
                         mean_profile=peak[m].mean(0)))
    return rows


# ---------------------------------------------------------------- propagation and correlation
def rolling_crosscorr(distal, proximal, fs, lag_ms=6.0, window_s=1.0, step_s=0.5):
    """Cell 142 'crosscoeff_plot': rolling cross-correlation of two traces (proximal against distal) within
    +/- lag_ms. Returns (time axis s, lag axis ms, matrix lags x windows)."""
    lag = int(lag_ms / 1000 * fs)
    w, st = int(window_s * fs), max(1, int(step_s * fs))
    n = min(len(distal), len(proximal))
    if n < w:
        raise ValueError("the window is longer than the signal")
    starts = range(0, n - w + 1, st)
    cc = np.full((2 * lag + 1, len(starts)), np.nan)
    for k, s in enumerate(starts):
        c = signal.correlate(proximal[s:s + w], distal[s:s + w], mode='full', method='auto')
        mid = len(c) // 2
        cc[:, k] = c[mid - lag:mid + lag + 1]
    return np.array(list(starts)) / fs, np.linspace(-lag_ms, lag_ms, 2 * lag + 1), cc


def snapshot_scores(C):
    """Cell 145: asymmetry of one cross-correlation C (lags -L..+L, odd length) about zero lag, exactly as the
    notebook computes it: positive lags C[L+1:] against negative lags C[:L] element by element.
    Returns dict(symmetry = mean |pos - neg| / max(|pos| + |neg|), combined = symmetry * (1 - mean of the two
    min-max normalised lag halves), peak_lag_index)."""
    half = len(C) // 2
    pos = C[half:] if len(C) % 2 == 0 else C[half + 1:]
    neg = C[:half]
    m = min(len(pos), len(neg))
    pos, neg = pos[:m], neg[:m]
    sym = np.sum(np.abs(pos - neg)) / max(m, 1)
    mx = np.max(np.abs(pos) + np.abs(neg)) if m else 0
    nsym = sym / mx if mx else 0.0

    def norm(a):
        r = np.max(a) - np.min(a)
        return (a - np.min(a)) / r if r else np.zeros_like(a)

    avg = (np.mean(norm(pos)) + np.mean(norm(neg))) / 2 if m else 0.0
    return dict(symmetry=float(nsym), combined=float(nsym * (1 - avg)), peak_lag_index=int(np.argmax(C)))


def lag_velocity(lag_ms, dist_mm):
    """Cell 147: velocity in m/s of a delay of lag_ms over dist_mm (mm / ms = m/s); inf at zero lag."""
    with np.errstate(divide='ignore'):
        return dist_mm / np.asarray(lag_ms, float)


def detectable_velocities(n_electrodes=8, c2c_mm=4.5, fs=20000, max_delay_ms=5.0):
    """Cell 59: for every electrode gap, the fastest velocity the sampling can resolve (one sample of delay) and the
    slowest one with delays up to max_delay_ms. Returns a list of dicts."""
    spacing = c2c_mm / (n_electrodes - 1)
    dt = 1000.0 / fs
    return [dict(gap=g, distance_mm=spacing * g, v_max=spacing * g / dt, v_min=spacing * g / max_delay_ms)
            for g in range(1, n_electrodes)]


def jitter_times(times_ms, jitter_ms=0.1, seed=None):
    """Cell 85: a spike train with every spike moved by a uniform random amount in +/- jitter_ms. Control for the
    directionality and propagation analyses (jittering within the peak's width must destroy the delay peak)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(times_ms, float)
    return np.clip(t + rng.uniform(-jitter_ms, jitter_ms, size=len(t)), 0, None)


def _delays(s1, s2, max_delay):
    """All s2 - s1 within +/- max_delay (ms), s2 sorted."""
    lo = np.searchsorted(s2, s1 - max_delay, side='left')
    hi = np.searchsorted(s2, s1 + max_delay, side='right')
    return np.concatenate([s2[a:b] - t for t, a, b in zip(s1, lo, hi)]) if len(s1) else np.array([])


def directionality_by_period(spike_ms, order, positions, max_delay_ms=7.0, period_min=1.0, n_periods=None):
    """Cell 82: lead/lag counts per electrode distance in consecutive periods. spike_ms: {channel: times in ms}.
    Returns (counts: list per period of {distance: (positive, negative)}, delays: list of {(ch1, ch2): array})."""
    chs = [c for c in order if c in spike_ms]
    pl = period_min * 60_000.0
    allt = np.concatenate([np.asarray(v, float) for v in spike_ms.values()]) if spike_ms else np.array([])
    if not len(allt):
        return [], []
    n_periods = int(np.ceil((allt.max() + 1) / pl)) if n_periods is None else n_periods
    counts, delays = [], []
    for i in range(n_periods):
        a, b = i * pl, (i + 1) * pl
        per = {c: np.sort(np.asarray(spike_ms[c], float)[(np.asarray(spike_ms[c]) >= a) & (np.asarray(spike_ms[c]) < b)])
               for c in chs}
        cnt, dl = {}, {}
        for c1, c2 in itertools.combinations(chs, 2):
            d = _delays(per[c1], per[c2], max_delay_ms)
            dl[(c1, c2)] = d
            dist = abs(positions[c1] - positions[c2])
            p, n = cnt.get(dist, (0, 0))
            cnt[dist] = (p + int(np.sum(d > 0)), n + int(np.sum(d < 0)))
        counts.append(cnt)
        delays.append(dl)
    return counts, delays


def notebook_pi(spike_ms, order, positions, window_min=1.0, step_min=1.0, max_delay_ms=7.0,
                bin_range=(-7.0, 7.0), bin_width=0.1):
    """Cell 88 'compute_rolling_pi': propagation index of every electrode pair in rolling windows. The delay
    histogram (bins of bin_width over bin_range) is built from the spike pairs within +/- max_delay_ms and
    PI = (highest bin - highest of the three bins around zero lag) / highest bin: 0 when the peak is at zero lag
    (common noise), towards 1 when it is away from zero (propagation). NOTE: different from the Neural GUI's
    rolling propagation index, (R - L) / (R + L). Returns (window starts in min, {pair: [PI per window]})."""
    chs = [c for c in order if c in spike_ms]
    wl, sl = window_min * 60_000.0, step_min * 60_000.0
    allt = np.concatenate([np.asarray(spike_ms[c], float) for c in chs]) if chs else np.array([])
    if not len(allt):
        return [], {}
    bins = np.arange(bin_range[0], bin_range[1] + bin_width, bin_width)
    centres = (bins[:-1] + bins[1:]) / 2
    z = int(np.argmin(np.abs(centres)))
    pairs = list(itertools.combinations(chs, 2))
    starts = list(range(int(allt.min()), int(allt.max() - wl + 1), int(sl)))
    pi = {p: [] for p in pairs}
    for s in starts:
        v = _nb_window_pi(spike_ms, chs, pairs, s, wl, max_delay_ms, bins, z)
        for pr in pairs:
            pi[pr].append(v[pr])
    return [s / 60000 for s in starts], pi


def _nb_window_pi(spike_ms, chs, pairs, s, wl, max_delay_ms, bins, z):
    """Cell 88's PI of every pair in the window [s, s + wl) ms."""
    per = {c: np.sort(np.asarray(spike_ms[c], float)[(np.asarray(spike_ms[c]) >= s) & (np.asarray(spike_ms[c]) < s + wl)])
           for c in chs}
    out = {}
    for c1, c2 in pairs:
        d = _delays(per[c1], per[c2], max_delay_ms)
        if not len(d):
            out[(c1, c2)] = np.nan
            continue
        h, _ = np.histogram(d, bins=bins)
        mx = h.max()
        at0 = max(h[z - 1], h[z], h[z + 1]) if 0 < z < len(h) - 1 else h[z]
        out[(c1, c2)] = (mx - at0) / mx if mx > 0 else np.nan
    return out


def notebook_pi_partial(spike_ms, order, t_to_ms, max_delay_ms=7.0, bin_range=(-7.0, 7.0), bin_width=0.1):
    """One provisional window from the first spike (where cell 88 starts its windows) to t_to_ms, for when no
    complete PI window fits yet. Shorter than a PI window, so not comparable with complete windows.
    Returns (start in min, length in ms, {pair: PI}); (None, 0, {}) if there is nothing to compute."""
    chs = [c for c in order if c in spike_ms]
    allt = np.concatenate([np.asarray(spike_ms[c], float) for c in chs]) if chs else np.array([])
    if not len(allt) or t_to_ms <= int(allt.min()):
        return None, 0.0, {}
    bins = np.arange(bin_range[0], bin_range[1] + bin_width, bin_width)
    centres = (bins[:-1] + bins[1:]) / 2
    z = int(np.argmin(np.abs(centres)))
    s = int(allt.min())
    return s / 60000, t_to_ms - s, _nb_window_pi(spike_ms, chs, list(itertools.combinations(chs, 2)), s, t_to_ms - s,
                                                 max_delay_ms, bins, z)
