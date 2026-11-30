"""Technical fidelity only. Cultural fidelity comes from the human panel.
Uses librosa if installed; otherwise a numpy-only fallback (autocorrelation F0,
spectral-flux onsets) so the scorer and tests run anywhere. The fallback is
cruder: use librosa pYIN for real evaluation."""
import numpy as np

try:
    import librosa
    HAVE_LIBROSA = True
except Exception:
    HAVE_LIBROSA = False

def _f0_autocorr(y, sr, fmin=65.0, fmax=1200.0, frame=2048, hop=256, vthresh=0.3):
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    n = 1 + max(0, (len(y) - frame) // hop)
    f0 = np.full(n, np.nan); voiced = np.zeros(n, bool)
    win = np.hanning(frame)
    for i in range(n):
        x = y[i*hop:i*hop+frame] * win
        if np.sqrt(np.mean(x**2)) < 1e-3:
            continue
        ac = np.correlate(x, x, "full")[frame-1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max]
        k = int(np.argmax(seg))
        if seg[k] > vthresh and 0 < k < len(seg) - 1:   # parabolic refine
            a, b, c = seg[k-1], seg[k], seg[k+1]
            d = a - 2*b + c
            off = 0.5 * (a - c) / d if d != 0 else 0.0
            f0[i] = sr / (lag_min + k + off); voiced[i] = True
    return f0, voiced

def f0_cents(y, sr, fmin=65.0, fmax=1200.0):
    if HAVE_LIBROSA:
        f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
        return f0, voiced
    return _f0_autocorr(y, sr, fmin, fmax)

def cents_error(ref, gen, sr):
    n = min(len(ref), len(gen))
    f_r, v_r = f0_cents(ref[:n], sr)
    f_g, v_g = f0_cents(gen[:n], sr)
    m = v_r & v_g & np.isfinite(f_r) & np.isfinite(f_g)
    if m.sum() < 10:
        return {"median_abs_cents": np.nan, "glide_corr": np.nan, "vuv_acc": np.nan}
    c = 1200.0 * np.log2(f_g[m] / f_r[m])
    d_r = np.diff(1200.0 * np.log2(f_r[m])); d_g = np.diff(1200.0 * np.log2(f_g[m]))
    glide = np.nan
    if len(d_r) > 5 and d_r.std() > 0 and d_g.std() > 0:
        glide = float(np.corrcoef(d_r, d_g)[0, 1])
    return {"median_abs_cents": float(np.median(np.abs(c))),
            "glide_corr": glide,                 # shape of bends and runs
            "vuv_acc": float((v_r == v_g).mean())}

def _onsets(y, sr, hop=256, frame=1024):
    if HAVE_LIBROSA:
        return librosa.onset.onset_detect(y=y, sr=sr, units="time")
    n = 1 + max(0, (len(y) - frame) // hop)
    S = np.array([np.abs(np.fft.rfft(y[i*hop:i*hop+frame] * np.hanning(frame))) for i in range(n)])
    flux = np.maximum(np.diff(np.log1p(S), axis=0), 0).sum(1)
    if flux.size == 0 or flux.max() == 0:
        return np.array([])
    thr = flux.mean() + 1.0 * flux.std()
    pk = [i for i in range(1, len(flux)-1) if flux[i] > thr and flux[i] >= flux[i-1] and flux[i] > flux[i+1]]
    return (np.array(pk) + 1) * hop / sr

def microtiming_ms(ref, gen, sr):
    o_r, o_g = _onsets(ref, sr), _onsets(gen, sr)
    if len(o_r) == 0 or len(o_g) == 0:
        return np.nan
    return float(np.median([np.min(np.abs(o_g - t)) for t in o_r]) * 1000.0)

def utterance_score(ref, gen, sr):
    e = cents_error(ref, gen, sr); t = microtiming_ms(ref, gen, sr)
    # Thresholds are PLACEHOLDERS: calibrate against the listening panel.
    s_pitch = 1.0 - np.clip(e["median_abs_cents"] / 100.0, 0, 1) if np.isfinite(e["median_abs_cents"]) else 0.0
    s_glide = np.clip((e["glide_corr"] + 1) / 2, 0, 1) if np.isfinite(e["glide_corr"]) else 0.0
    s_time  = 1.0 - np.clip(t / 80.0, 0, 1) if np.isfinite(t) else 0.0
    return {"pitch": float(s_pitch), "glide": float(s_glide), "timing": float(s_time),
            "mean": float(np.mean([s_pitch, s_glide, s_time])), "raw": {**e, "timing_ms": t}}

def worst_group_composite(scores_by_group, alpha=0.7):
    """alpha weights the WORST group so a strong majority style cannot hide a failing one."""
    means = {g: float(np.nanmean([u["mean"] for u in us])) for g, us in scores_by_group.items()}
    worst_g = min(means, key=means.get)
    avg = float(np.mean(list(means.values())))
    return {"composite": alpha * means[worst_g] + (1 - alpha) * avg,
            "worst": means[worst_g], "worst_group": worst_g, "by_group": means}
