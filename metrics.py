"""Technical fidelity metrics only; cultural fidelity requires a practitioner panel.
Optional librosa pYIN is used when installed. The numpy fallback is deliberately
coarse and should not be used as a production pitch estimator.
"""
import numpy as np

try:
    import librosa
    HAVE_LIBROSA = True
except Exception:
    HAVE_LIBROSA = False


def _f0_autocorr(y, sr, fmin=65.0, fmax=1200.0, frame=2048, hop=256, vthresh=0.3):
    if sr <= 0 or fmin <= 0 or fmax <= fmin:
        raise ValueError("sr/frequency bounds must be positive and ordered")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("audio must be mono 1-D")
    lag_min = max(1, int(sr / fmax))
    lag_max = min(frame - 2, int(sr / fmin))
    n = 1 + max(0, (len(y) - frame) // hop)
    f0 = np.full(n, np.nan)
    voiced = np.zeros(n, bool)
    win = np.hanning(frame)
    for i in range(n):
        x = y[i * hop:i * hop + frame] * win
        if not np.all(np.isfinite(x)) or np.sqrt(np.mean(x ** 2)) < 1e-3:
            continue
        ac = np.correlate(x, x, "full")[frame - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max + 1]
        if seg.size < 3:
            continue
        k = int(np.argmax(seg))
        if seg[k] > vthresh and 0 < k < len(seg) - 1:
            a, b, c = seg[k - 1], seg[k], seg[k + 1]
            d = a - 2 * b + c
            off = 0.5 * (a - c) / d if d != 0 else 0.0
            f0[i] = sr / (lag_min + k + off)
            voiced[i] = True
    return f0, voiced


def f0_cents(y, sr, fmin=65.0, fmax=1200.0):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("audio must be mono 1-D")
    if HAVE_LIBROSA:
        f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
        return f0, voiced
    return _f0_autocorr(y, sr, fmin, fmax)


def cents_error(ref, gen, sr):
    ref, gen = np.asarray(ref), np.asarray(gen)
    n = min(len(ref), len(gen))
    f_r, v_r = f0_cents(ref[:n], sr)
    f_g, v_g = f0_cents(gen[:n], sr)
    valid_r = v_r & np.isfinite(f_r) & (f_r > 0)
    valid_g = v_g & np.isfinite(f_g) & (f_g > 0)
    both = valid_r & valid_g
    if both.sum() < 10:
        return {"median_abs_cents": np.nan, "glide_corr": np.nan,
                "vuv_acc": float((v_r == v_g).mean()) if len(v_r) else np.nan}
    cents_r = np.full(len(f_r), np.nan)
    cents_g = np.full(len(f_g), np.nan)
    cents_r[valid_r] = 1200.0 * np.log2(f_r[valid_r])
    cents_g[valid_g] = 1200.0 * np.log2(f_g[valid_g])
    error = cents_g[both] - cents_r[both]
    # Derivatives only across adjacent valid voiced frames; never bridge unvoiced gaps.
    adjacent = both[1:] & both[:-1]
    dr = np.diff(cents_r)[adjacent]
    dg = np.diff(cents_g)[adjacent]
    glide = np.nan
    if len(dr) > 5 and np.std(dr) > 0 and np.std(dg) > 0:
        glide = float(np.corrcoef(dr, dg)[0, 1])
    return {"median_abs_cents": float(np.median(np.abs(error))),
            "glide_corr": glide, "vuv_acc": float((v_r == v_g).mean())}


def _onsets(y, sr, hop=256, frame=1024):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("audio must be mono 1-D")
    if HAVE_LIBROSA:
        return librosa.onset.onset_detect(y=y, sr=sr, units="time")
    n = 1 + max(0, (len(y) - frame) // hop)
    if n < 3:
        return np.array([])
    S = np.array([np.abs(np.fft.rfft(y[i * hop:i * hop + frame] * np.hanning(frame)))
                  for i in range(n)])
    flux = np.maximum(np.diff(np.log1p(S), axis=0), 0).sum(1)
    if flux.size == 0 or flux.max() == 0:
        return np.array([])
    threshold = flux.mean() + flux.std()
    peaks = [i for i in range(1, len(flux) - 1)
             if flux[i] > threshold and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1]]
    return (np.asarray(peaks) + 1) * hop / sr


def microtiming_ms(ref, gen, sr):
    o_r, o_g = _onsets(ref, sr), _onsets(gen, sr)
    if len(o_r) == 0 or len(o_g) == 0:
        return np.nan
    # Greedy one-to-one nearest pairing; unmatched events are penalized by duration.
    remaining = set(range(len(o_g)))
    errors = []
    for t in o_r:
        if not remaining:
            errors.append(len(ref) / sr * 1000.0)
            continue
        j = min(remaining, key=lambda idx: abs(o_g[idx] - t))
        errors.append(abs(o_g[j] - t) * 1000.0)
        remaining.remove(j)
    errors.extend([len(gen) / sr * 1000.0] * len(remaining))
    return float(np.median(errors))


def utterance_score(ref, gen, sr):
    e = cents_error(ref, gen, sr)
    t = microtiming_ms(ref, gen, sr)
    # Thresholds remain placeholders until calibrated against the listening panel.
    s_pitch = 1.0 - np.clip(e["median_abs_cents"] / 100.0, 0, 1) if np.isfinite(e["median_abs_cents"]) else 0.0
    s_glide = np.clip((e["glide_corr"] + 1) / 2, 0, 1) if np.isfinite(e["glide_corr"]) else 0.0
    s_time = 1.0 - np.clip(t / 80.0, 0, 1) if np.isfinite(t) else 0.0
    return {"pitch": float(s_pitch), "glide": float(s_glide), "timing": float(s_time),
            "mean": float(np.mean([s_pitch, s_glide, s_time])),
            "raw": {**e, "timing_ms": t}}


def worst_group_composite(scores_by_group, alpha=0.7):
    """Blend worst-group and mean scores; ignore empty/non-finite groups."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    means = {}
    for group, utterances in scores_by_group.items():
        values = [float(u["mean"]) for u in utterances
                  if np.isfinite(u.get("mean", np.nan))]
        if values:
            means[group] = float(np.mean(values))
    if not means:
        return {"composite": np.nan, "worst": np.nan, "worst_group": None, "by_group": {}}
    worst_group = min(means, key=means.get)
    average = float(np.mean(list(means.values())))
    return {"composite": alpha * means[worst_group] + (1 - alpha) * average,
            "worst": means[worst_group], "worst_group": worst_group, "by_group": means}
