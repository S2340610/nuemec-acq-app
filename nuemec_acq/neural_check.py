"""Neural check: the lab notebook's noise / neurality checkers (Neural_check&analysis_Oct2026.ipynb).

* check_multichannel(): "Noise checker Version 3 - all channels based on non spike detection" (30/07/2026
  parameters for 300-5000 Hz). Minute by minute, no find_peaks: each minute is robust-z-scored per channel,
  cut into short windows (250 ms, step 125 ms), each window gets power / peak / focality / common-mode /
  adjacent-channel specificity / synchrony features and a label (neural_like, artifact_like, quiet,
  uncertain); the minute is then labelled from the distribution of its windows.
* check_bipolar(): "Noise checker for bipolar signals" (on / off nerve comparison), single channel.
* channel_qc(): per-channel MAD / RMS / robust range / extreme and flat fractions.

Ported function by function from the notebook (numpy only, no pandas); results are lists of dicts, one per
minute / short window / channel, with the notebook's column names. The notebook's checker is still being
optimised in the lab, so the parameters are in PARAMS / PARAMS_BIPOLAR and can be changed.

Online use: feed the last `minute_length_s` seconds of the referenced signal (the processing window does this
every few seconds); offline use: the whole recording.
"""
import numpy as np

# ---------- parameters ----------
PARAMS = {
    # windowing
    "minute_length_s": 60, "short_window_ms": 250, "short_window_step_ms": 125,
    # quiet detection (low RMS AND low peak)
    "quiet_power_z": 1.5, "quiet_peak_z": 3.0,
    # active channel for common mode (stricter than quiet)
    "active_channel_power_z": 2.5, "active_channel_peak_z": 7.0,
    # very large activity = artefact
    "artifact_power_z": 25.0, "artifact_peak_z": 40.0,
    # short-window neural criteria
    "min_focality_for_neural": 0.10, "max_common_mode_for_neural": 0.85,
    "min_adjacent_specificity_for_neural": 0.015, "max_synchrony_for_neural": 0.75,
    "min_neurality_score_for_neural_window": 0.015,
    # short-window artefact criteria
    "artifact_common_mode_fraction": 0.90, "artifact_synchrony_score": 0.85,
    # minute level
    "min_valid_short_windows_per_minute": 5,
    "minute_artifact_median_synchrony": 0.70, "minute_artifact_q90_synchrony": 0.85, "minute_artifact_fraction": 0.50,
    "minute_quiet_fraction": 0.95, "minute_quiet_max_power_z": 2.5, "minute_quiet_max_peak_z": 3.0,
    "minute_min_neural_fraction_sparse": 0.005, "minute_min_uncertain_or_neural_fraction": 0.03,
    "minute_min_q95_neurality": 0.015, "minute_min_q90_focality": 0.07, "minute_min_q90_adjacent_specificity": 0.05,
    "minute_max_q90_synchrony_for_neural": 0.6, "minute_max_q90_common_mode_for_neural": 0.8,
    "emg_high_z": 5.0,
}
# "To work with 300-5000Hz" (notebook, 30/07/2026)
PARAMS.update({
    "artifact_power_z": 10.0, "artifact_peak_z": 100.0,
    "min_neurality_score_for_neural": 0.005,
    "min_adjacent_specificity_for_neural": 0.035,
    "max_common_mode_for_neural": 0.60,
    "max_synchrony_for_neural": 0.55,
    "minute_max_q90_synchrony_for_neural": 0.55,
    "minute_max_q90_common_mode_for_neural": 0.65,
    "minute_min_q90_focality": 0.10,
    "minute_min_q90_neurality_strong": 0.008, "minute_min_q90_neurality_weak": 0.005,
    "minute_min_q95_neurality": 0.012,
    "minute_min_q90_adjacent_specificity_strong": 0.06, "minute_min_q90_adjacent_specificity_weak": 0.035,
    "minute_min_neural_fraction": 0.10, "minute_min_neural_fraction_sparse": 0.03,
    "minute_artifact_median_synchrony": 0.25, "minute_artifact_q90_common_mode": 0.70,
    "minute_artifact_fraction": 0.50,
    "minute_max_q90_common_mode_for_neural": 0.85, "minute_max_q90_synchrony_for_neural": 0.80,
    "min_peak_for_neural": 5,
    "mixed_q90_common_mode": 0.70, "mixed_q90_synchrony": 0.70, "mixed_emg_fraction": 0.30,
})

PARAMS_BIPOLAR = {
    "minute_length_s": 60, "short_window_ms": 250, "short_window_step_ms": 125,
    "quiet_rms_z": 1.5, "quiet_peak_z": 3.0, "high_rms_z": 3.0, "high_peak_z": 6.0,
    "artifact_peak_z": 40.0, "artifact_rms_z": 25.0,
    "min_active_window_fraction": 0.05, "min_high_activity_window_fraction": 0.02,
    "max_artifact_window_fraction": 0.30,
}

MINUTE_LABELS = ["neural_minute", "neural_possible_minute", "uncertain_minute", "artifact_dominated_minute",
                 "quiet_or_no_reliable_activity"]
LABEL_COLOURS = {"neural_minute": '#2e7d32', "neural_possible_minute": '#9ccc65', "uncertain_minute": '#ffb300',
                 "artifact_dominated_minute": '#e53935', "quiet_or_no_reliable_activity": '#9e9e9e',
                 "active_minute": '#9ccc65', "high_activity_minute": '#2e7d32'}


# ---------- utilities ----------
def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) / 0.6745
    if not np.isfinite(mad) or mad < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - med) / mad


def col(rows, key):
    """One column of a list of dicts as a float array."""
    return np.array([r[key] for r in rows], dtype=float)


def _labels(rows, key):
    return np.array([r[key] for r in rows])


def _q(x, p):
    return float(np.nanpercentile(x, p))


def channel_qc(signal_mat, channels):
    rows = []
    for i, ch in enumerate(channels):
        x = signal_mat[:, i]
        med = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x - med)) / 0.6745
        rms = np.sqrt(np.nanmean(x ** 2))
        p99_p1 = np.nanpercentile(x, 99) - np.nanpercentile(x, 1)
        z = robust_z(x)
        extreme_frac = np.nanmean(np.abs(z) > 8)
        dx = np.diff(x)
        flat_frac = np.nanmean(np.abs(dx) < 1e-6 * (mad + 1e-12))
        rows.append({"plot_idx": i, "record_ch": ch, "median": med, "mad": mad, "rms": rms, "p99_minus_p1": p99_p1,
                     "extreme_frac_abs_z_gt_8": extreme_frac, "flat_frac": flat_frac})
    return rows


def fast_corr_matrix(zwin):
    x = np.asarray(zwin, dtype=float)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    sd = np.nanstd(x, axis=0, keepdims=True)
    sd[sd < 1e-12] = np.nan
    x = x / sd
    x = np.nan_to_num(x, nan=0.0)
    corr = x.T @ x / max(1, x.shape[0])
    return np.clip(corr, -1, 1)


# ---------- multichannel checker ----------
def short_window_features(zwin, params):
    n_samples, n_channels = zwin.shape
    if n_samples < 5 or n_channels < 2:
        return None
    abs_z = np.abs(zwin)
    channel_power = np.sqrt(np.nanmean(zwin ** 2, axis=0))
    channel_peak = np.nanmax(abs_z, axis=0)
    median_power = np.nanmedian(channel_power)
    max_power = np.nanmax(channel_power)
    median_peak = np.nanmedian(channel_peak)
    max_peak = np.nanmax(channel_peak)
    power_mean = np.nanmean(channel_power)
    power_std = np.nanstd(channel_power)
    focality = power_std / (power_mean + 1e-12)

    active = (channel_power >= params["active_channel_power_z"]) | (channel_peak >= params["active_channel_peak_z"])
    n_active = int(np.sum(active))
    common_mode_fraction = n_active / n_channels

    corr_mat = fast_corr_matrix(zwin)
    adjacent, nonadjacent = [], []
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            c = abs(corr_mat[i, j])
            (adjacent if j == i + 1 else nonadjacent).append(c)
    median_adjacent_corr = float(np.nanmedian(adjacent)) if adjacent else 0.0
    median_nonadjacent_corr = float(np.nanmedian(nonadjacent)) if nonadjacent else 0.0
    adjacent_specificity = np.nan if n_channels < 3 else median_adjacent_corr - median_nonadjacent_corr
    upper = corr_mat[np.triu_indices(n_channels, k=1)]
    synchrony_score = float(np.nanmedian(np.abs(upper))) if len(upper) else 0.0

    quiet_like = max_power < params["quiet_power_z"] and max_peak < params["quiet_peak_z"]
    huge_artifact = max_power >= params["artifact_power_z"] or max_peak >= params["artifact_peak_z"]
    synchronous_artifact = (common_mode_fraction >= params["artifact_common_mode_fraction"]
                            and synchrony_score >= params["artifact_synchrony_score"])
    artifact_like = huge_artifact or synchronous_artifact

    focality_term = np.clip(focality / 0.50, 0, 1)
    adjacent_term = np.clip((adjacent_specificity - 0.02) / 0.08, 0, 1)   # 300-5000 Hz version
    activity_term = np.clip((max_peak - params["quiet_peak_z"]) / 8.0, 0, 1)
    common_penalty = 1.0 - np.clip(common_mode_fraction, 0, 1)
    synchrony_penalty = 1.0 - np.clip(synchrony_score, 0, 1)
    neurality_score = focality_term * adjacent_term * activity_term * common_penalty * synchrony_penalty

    neural_like = (neurality_score >= params["min_neurality_score_for_neural"]
                   and adjacent_specificity >= params["min_adjacent_specificity_for_neural"]
                   and max_peak >= params["min_peak_for_neural"]
                   and common_mode_fraction <= params["max_common_mode_for_neural"]
                   and synchrony_score <= params["max_synchrony_for_neural"]
                   and not artifact_like and not quiet_like)
    if artifact_like:
        label = "artifact_like_window"
    elif quiet_like:
        label = "quiet_window"
    elif neural_like:
        label = "neural_like_window"
    else:
        label = "uncertain_window"
    return {"max_power_z": float(max_power), "median_power_z": float(median_power), "max_peak_z": float(max_peak),
            "median_peak_z": float(median_peak), "n_active_channels": n_active, "focality": float(focality),
            "common_mode_fraction": float(common_mode_fraction), "median_adjacent_corr": float(median_adjacent_corr),
            "median_nonadjacent_corr": float(median_nonadjacent_corr),
            "adjacent_specificity": float(adjacent_specificity), "synchrony_score": float(synchrony_score),
            "neurality_score": float(neurality_score), "short_label": label}


def classify_minute(short_rows, params):
    """Minute label from its short windows (the notebook's updated 'robust version' for 300-5000 Hz)."""
    if not short_rows:
        return "quiet_or_no_reliable_activity"
    n = len(short_rows)
    lab = _labels(short_rows, "short_label")
    neural_fraction = np.sum(lab == "neural_like_window") / n
    artifact_fraction = np.sum(lab == "artifact_like_window") / n
    quiet_fraction = np.sum(lab == "quiet_window") / n
    uncertain_fraction = np.sum(lab == "uncertain_window") / n
    if n < params["min_valid_short_windows_per_minute"]:
        return "quiet_or_no_reliable_activity"
    neur, syn, com = col(short_rows, "neurality_score"), col(short_rows, "synchrony_score"), col(short_rows, "common_mode_fraction")
    foc, adj = col(short_rows, "focality"), col(short_rows, "adjacent_specificity")
    q90_neurality, q95_neurality = _q(neur, 90), _q(neur, 95)
    median_synchrony, q90_synchrony = float(np.nanmedian(syn)), _q(syn, 90)
    q90_common, q90_focality, q90_adj_spec = _q(com, 90), _q(foc, 90), _q(adj, 90)
    max_power, max_peak = float(np.nanmax(col(short_rows, "max_power_z"))), float(np.nanmax(col(short_rows, "max_peak_z")))
    emg_fraction = float(np.mean([bool(r.get("emg_high", False)) for r in short_rows]))

    if ((median_synchrony >= params["minute_artifact_median_synchrony"]
         and q90_common >= params["minute_artifact_q90_common_mode"])
            or artifact_fraction >= params["minute_artifact_fraction"]):
        return "artifact_dominated_minute"
    if (quiet_fraction >= params["minute_quiet_fraction"] and max_power < params["minute_quiet_max_power_z"]
            and max_peak < params["minute_quiet_max_peak_z"]):
        return "quiet_or_no_reliable_activity"
    if (q90_neurality >= params["minute_min_q90_neurality_strong"]
            and q95_neurality >= params["minute_min_q95_neurality"]
            and q90_adj_spec >= params["minute_min_q90_adjacent_specificity_strong"]
            and q90_focality >= params["minute_min_q90_focality"]
            and neural_fraction >= params["minute_min_neural_fraction"]
            and q90_common <= params["minute_max_q90_common_mode_for_neural"]
            and q90_synchrony <= params["minute_max_q90_synchrony_for_neural"]):
        return "neural_minute"
    if (q90_neurality >= params["minute_min_q90_neurality_weak"]
            and q90_adj_spec >= params["minute_min_q90_adjacent_specificity_weak"]
            and neural_fraction >= params["minute_min_neural_fraction_sparse"]
            and q90_common <= params["minute_max_q90_common_mode_for_neural"]
            and q90_synchrony <= params["minute_max_q90_synchrony_for_neural"]):
        return "neural_possible_minute"
    # precedence exactly as the notebook writes it: (A and B and C) or D or E or F
    active_ambiguous = (
        ((max_peak >= params["minute_quiet_max_peak_z"] or max_power >= params["minute_quiet_max_power_z"])
         and (q90_common >= params["mixed_q90_common_mode"] or q90_synchrony >= params["mixed_q90_synchrony"]
              or emg_fraction >= params["mixed_emg_fraction"])
         and artifact_fraction < params["minute_artifact_fraction"])
        or uncertain_fraction + neural_fraction >= params["minute_min_uncertain_or_neural_fraction"]
        or max_peak >= params["minute_quiet_max_peak_z"]
        or max_power >= params["minute_quiet_max_power_z"])
    if active_ambiguous:
        return "uncertain_minute"
    return "quiet_or_no_reliable_activity"


def _minute_summary(minute_idx, ms, me, fs, rows):
    n = len(rows)
    lab = _labels(rows, "short_label")
    nn, na, nq, nu = (int(np.sum(lab == k)) for k in
                      ("neural_like_window", "artifact_like_window", "quiet_window", "uncertain_window"))

    def stats(key):
        c = col(rows, key)
        return float(np.nanmedian(c)), _q(c, 90), _q(c, 95)

    mean_neur = float(np.nanmean(col(rows, "neurality_score")))
    mn, q90n, q95n = stats("neurality_score")
    mf, q90f, q95f = stats("focality")
    mc, q90c, q95c = stats("common_mode_fraction")
    ma, q90a, q95a = stats("adjacent_specificity")
    ms_, q90s, q95s = stats("synchrony_score")
    return {
        "minute_index": minute_idx, "minute_start_s": ms / fs, "minute_end_s": me / fs, "n_short_windows": n,
        "n_neural_like_windows": nn, "n_artifact_like_windows": na, "n_quiet_windows": nq, "n_uncertain_windows": nu,
        "neural_window_fraction": nn / n, "artifact_window_fraction": na / n, "quiet_window_fraction": nq / n,
        "uncertain_window_fraction": nu / n,
        "mean_neurality_score": mean_neur, "median_neurality_score": mn, "q90_neurality_score": q90n,
        "q95_neurality_score": q95n,
        "median_focality": mf, "q90_focality": q90f, "q95_focality": q95f,
        "median_common_mode_fraction": mc, "q90_common_mode_fraction": q90c, "q95_common_mode_fraction": q95c,
        "median_adjacent_specificity": ma, "q90_adjacent_specificity": q90a, "q95_adjacent_specificity": q95a,
        "median_synchrony_score": ms_, "q90_synchrony_score": q90s, "q95_synchrony_score": q95s,
        "median_power_z": float(np.nanmedian(col(rows, "median_power_z"))),
        "max_power_z": float(np.nanmax(col(rows, "max_power_z"))),
        "median_peak_z": float(np.nanmedian(col(rows, "median_peak_z"))),
        "max_peak_z": float(np.nanmax(col(rows, "max_peak_z"))),
        "median_active_channels": float(np.nanmedian(col(rows, "n_active_channels"))),
        "q90_active_channels": _q(col(rows, "n_active_channels"), 90),
        "minute_label": classify_minute(rows, PARAMS_ACTIVE[0]),
    }


PARAMS_ACTIVE = [PARAMS]  # the parameter set the running check() uses (minute classification needs it)


def check_multichannel(signal_mat, fs, channels=None, params=None, emg=None, progress=None):
    """Non-spike neurality check. signal_mat: (samples, channels) referenced signal in electrode order.
    Returns (minute_rows, short_rows, qc_rows)."""
    p = dict(PARAMS if params is None else params)
    PARAMS_ACTIVE[0] = p
    signal_mat = np.asarray(signal_mat, dtype=float)
    n_samples, n_channels = signal_mat.shape
    channels = list(range(n_channels)) if channels is None else list(channels)
    qc = channel_qc(signal_mat, channels)
    minute_len = int(p["minute_length_s"] * fs)
    short_len = int(p["short_window_ms"] / 1000 * fs)
    short_step = int(p["short_window_step_ms"] / 1000 * fs)
    if short_len < 5:
        raise ValueError("short_window_ms is too small for this sampling rate.")
    if short_step < 1:
        raise ValueError("short_window_step_ms is too small for this sampling rate.")
    n_minutes = int(np.ceil(n_samples / minute_len))
    all_short, minute_rows = [], []
    for mi in range(n_minutes):
        if progress:
            progress(mi, n_minutes)
        s0 = mi * minute_len
        s1 = min(n_samples, s0 + minute_len)
        seg = signal_mat[s0:s1]
        if seg.shape[0] < short_len:
            continue
        z = np.apply_along_axis(robust_z, 0, seg)
        rows, num = [], 0
        for ss in range(0, z.shape[0] - short_len + 1, short_step):
            f = short_window_features(z[ss:ss + short_len], p)
            if f is None:
                continue
            g0, g1 = s0 + ss, s0 + ss + short_len
            row = {"minute_index": mi, "minute_start_s": s0 / fs, "minute_end_s": s1 / fs, "short_window_number": num,
                   "short_start_s": g0 / fs, "short_end_s": g1 / fs, **f}
            if emg is not None:
                zz = np.abs(robust_z(np.asarray(emg[g0:g1], dtype=float)))
                row["emg_max_z"] = float(np.nanmax(zz))
                row["emg_high"] = bool(row["emg_max_z"] >= p["emg_high_z"])
            else:
                row["emg_max_z"], row["emg_high"] = np.nan, False
            all_short.append(row)
            rows.append(row)
            num += 1
        if rows:
            minute_rows.append(_minute_summary(mi, s0, s1, fs, rows))
        else:
            minute_rows.append({"minute_index": mi, "minute_start_s": s0 / fs, "minute_end_s": s1 / fs,
                                "n_short_windows": 0, "neural_window_fraction": 0.0, "artifact_window_fraction": 0.0,
                                "quiet_window_fraction": 1.0, "uncertain_window_fraction": 0.0,
                                "minute_label": "quiet_or_no_reliable_activity"})
    return minute_rows, all_short, qc


# ---------- bipolar checker ----------
def make_bipolar(signal_mat, i, j):
    """One bipolar signal: channel j minus channel i (columns of signal_mat)."""
    return np.asarray(signal_mat[:, j], float) - np.asarray(signal_mat[:, i], float)


def short_window_features_1d(zwin, params):
    zwin = np.asarray(zwin, dtype=float)
    if len(zwin) < 5:
        return None
    rms_z = float(np.sqrt(np.nanmean(zwin ** 2)))
    peak_z = float(np.nanmax(np.abs(zwin)))
    line_length = float(np.nanmean(np.abs(np.diff(zwin))))
    quiet_like = rms_z < params["quiet_rms_z"] and peak_z < params["quiet_peak_z"]
    artifact_like = rms_z >= params["artifact_rms_z"] or peak_z >= params["artifact_peak_z"]
    high_activity_like = rms_z >= params["high_rms_z"] or peak_z >= params["high_peak_z"]
    active_like = not quiet_like and not artifact_like
    rms_term = np.clip((rms_z - params["quiet_rms_z"]) / 6.0, 0, 1)
    peak_term = np.clip((peak_z - params["quiet_peak_z"]) / 12.0, 0, 1)
    ll_term = np.clip(line_length / 3.0, 0, 1)
    score = float((rms_term + peak_term + ll_term) / 3.0)
    if artifact_like:
        label = "artifact_like_window"
    elif quiet_like:
        label = "quiet_window"
    elif high_activity_like:
        label = "high_activity_window"
    elif active_like:
        label = "active_window"
    else:
        label = "uncertain_window"
    return {"rms_z": rms_z, "peak_z": peak_z, "line_length": line_length, "activity_score": score,
            "short_label": label}


def classify_minute_1d(rows, params):
    if not rows:
        return "quiet_or_no_reliable_activity"
    lab = _labels(rows, "short_label")
    active_fraction = np.mean(np.isin(lab, ["active_window", "high_activity_window"]))
    high_fraction = np.mean(lab == "high_activity_window")
    artifact_fraction = np.mean(lab == "artifact_like_window")
    quiet_fraction = np.mean(lab == "quiet_window")
    q95_activity = _q(col(rows, "activity_score"), 95)
    if artifact_fraction >= params["max_artifact_window_fraction"]:
        return "artifact_dominated_minute"
    if high_fraction >= params["min_high_activity_window_fraction"] and q95_activity > 0.10:
        return "high_activity_minute"
    if active_fraction >= params["min_active_window_fraction"] and q95_activity > 0.05:
        return "active_minute"
    if quiet_fraction > 0.80:
        return "quiet_or_no_reliable_activity"
    return "uncertain_minute"


def check_bipolar(signal_1d, fs, params=None, label="bipolar"):
    """Single-channel activity analysis of one bipolar signal. Returns (minute_rows, short_rows)."""
    p = dict(PARAMS_BIPOLAR if params is None else params)
    x = np.asarray(signal_1d, dtype=float)
    n = len(x)
    minute_len = int(p["minute_length_s"] * fs)
    short_len = int(p["short_window_ms"] / 1000 * fs)
    short_step = int(p["short_window_step_ms"] / 1000 * fs)
    all_short, minute_rows = [], []
    for mi in range(int(np.ceil(n / minute_len))):
        s0, s1 = mi * minute_len, min(n, (mi + 1) * minute_len)
        seg = x[s0:s1]
        if len(seg) < short_len:
            continue
        z = robust_z(seg)
        rows, num = [], 0
        for ss in range(0, len(z) - short_len + 1, short_step):
            f = short_window_features_1d(z[ss:ss + short_len], p)
            if f is None:
                continue
            row = {"label": label, "minute_index": mi, "minute_start_s": s0 / fs, "minute_end_s": s1 / fs,
                   "short_window_number": num, "short_start_s": (s0 + ss) / fs, "short_end_s": (s0 + ss + short_len) / fs,
                   **f}
            all_short.append(row)
            rows.append(row)
            num += 1
        base = {"label": label, "minute_index": mi, "minute_start_s": s0 / fs, "minute_end_s": s1 / fs}
        if not rows:
            minute_rows.append({**base, "n_short_windows": 0, "active_window_fraction": 0,
                                "high_activity_window_fraction": 0, "artifact_window_fraction": 0,
                                "quiet_window_fraction": 1, "median_activity_score": np.nan,
                                "q95_activity_score": np.nan, "q95_rms_z": np.nan, "q95_peak_z": np.nan,
                                "q95_line_length": np.nan, "minute_label": "quiet_or_no_reliable_activity"})
            continue
        lab = _labels(rows, "short_label")
        minute_rows.append({
            **base, "n_short_windows": len(rows),
            "active_window_fraction": float(np.mean(np.isin(lab, ["active_window", "high_activity_window"]))),
            "high_activity_window_fraction": float(np.mean(lab == "high_activity_window")),
            "artifact_window_fraction": float(np.mean(lab == "artifact_like_window")),
            "quiet_window_fraction": float(np.mean(lab == "quiet_window")),
            "median_activity_score": float(np.nanmedian(col(rows, "activity_score"))),
            "q95_activity_score": _q(col(rows, "activity_score"), 95),
            "q95_rms_z": _q(col(rows, "rms_z"), 95), "q95_peak_z": _q(col(rows, "peak_z"), 95),
            "q95_line_length": _q(col(rows, "line_length"), 95),
            "minute_label": classify_minute_1d(rows, p)})
    return minute_rows, all_short


def compare_on_off(minute_on, minute_off):
    """Minute labels of an on-nerve and an off-nerve bipolar pair side by side (notebook: compare_on_off_bipolar)."""
    n = max(len(minute_on), len(minute_off))
    out = []
    for i in range(n):
        a = minute_on[i] if i < len(minute_on) else None
        b = minute_off[i] if i < len(minute_off) else None
        out.append({"minute_index": i, "on": a["minute_label"] if a else None, "off": b["minute_label"] if b else None,
                    "q95_activity_on": a["q95_activity_score"] if a else np.nan,
                    "q95_activity_off": b["q95_activity_score"] if b else np.nan})
    return out


def summarise(minute_rows):
    """Counts of each minute label."""
    lab = [r["minute_label"] for r in minute_rows]
    return {k: lab.count(k) for k in dict.fromkeys(lab)}
