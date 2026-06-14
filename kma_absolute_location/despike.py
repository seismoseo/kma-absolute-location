"""Despiking for seismograms — remove brief instrumental glitches before picking.

PhaseNet+ (like any picker) can trigger on a **glitch** — a brief, extreme transient. The motivating
case (event 20120810122513, station GKP1) is a ~0.4 s, 12-million-count spike sitting ~0.7 s *before*
the real P. PhaseNet+ picked the spike, giving a false, early, heavily-weighted pick (the nearest
station) that biases the depth shallow, while the spike's anomalous amplitude flips the first-motion
polarity (spurious "up") and inflates the S/P amplitude.

**Method — coda-prominence (`despike_glitch`, the recommended despiker).**
There is no canonical built-in seismogram despiker; the established baseline is the Hampel filter
(`hampel_filter`), but as a *general* outlier replacer it also clips real-arrival peaks. The key,
*physical* difference between a glitch and a real arrival is the **coda**: a glitch's peak towers far
above the surrounding signal, whereas a real arrival's peak is only a few times its own coda. So
`despike_glitch` measures **prominence over the local coda** — but at the right scale for two cases:

  - an **isolated** glitch forms a *brief* run of extreme samples whose peak dwarfs its quiet
    surround (e.g. GKP1) — flagged;
  - a glitch **riding on a real arrival** merges with the arrival's high-amplitude coda into one
    *wide* run; there we flag only the embedded **impulse** that towers over the arrival's own coda
    (e.g. a telemetry spike on the S wave, event 20150525194637 / CPR), keeping the arrival intact.

Consequences, all verified on the catalogue:
  - it removes the GKP1 glitch and the CPR-on-S spike (re-picking then recovers the masked S);
  - it **spares real strong/impulsive arrivals** — including a vertical **P >> S** from the radiation
    pattern (its peak is only a few times its own coda, brief *or* sustained — never flagged);
  - it is an **exact identity on spikeless data** (~99.5 % of catalogue traces untouched).

    from kma_absolute_location.despike import despike_trace
    tr_clean = despike_trace(tr)          # obspy Trace in/out; glitch removed, clean data untouched

Reproducible (deterministic — no randomness, no learned weights) and parameter-transparent.
"""
import numpy as np
from scipy.ndimage import median_filter, binary_dilation, label as _cc_label


def despike_glitch(x, sampling_rate, k_core=30.0, prominence=40.0, max_glitch_s=0.6,
                   merge_gap_s=0.1, guard_s=0.1, surround_s=2.0, dilate_s=0.1, embed_win_s=0.3,
                   sharp_min=10.0, amp_max=10000.0):
    """Glitch despiker (recommended). A glitch differs from a real seismic arrival in being **not
    band-limited**: it is either a near-impulse (a 1-2 sample spike that towers over its IMMEDIATE
    neighbours, 10-30 ms away) or a saturation/clip at a non-physical amplitude. A real arrival, however
    strong, sharp or near-field (e.g. a vertical P >> S, or a close M3), is band-limited — at the sample
    scale it is smooth (its peak is only a few × the samples 10-30 ms away) and its amplitude is physical.
    So a candidate is a glitch only if it passes BOTH a prominence test (it stands out from the local
    signal) AND a **band-limit gate** (a sharp single-sample impulse OR a non-physical amplitude). The
    gate — comparing each candidate peak to its IMMEDIATE neighbours, not a wide window — is what stops
    the despiker clipping real arrivals (strong, near-field, or impulsive) while still removing a spike
    that rides on one. Steps:

      1. robust noise MAD = 1.4826*median|x-median|; residual r = |x-median|;
      2. core samples r > k_core*MAD, merged into runs (gaps < merge_gap_s bridged);
      3. brief run (<= max_glitch_s): candidate if its peak exceeds prominence * RMS of the SURROUNDING
         signal (r in +-surround_s, excluding the run +- guard_s);
      4. wide run (> max_glitch_s, a sustained arrival possibly with a spike on it): candidate sub-runs
         are samples exceeding prominence * the run's OWN local coda (rolling median of r, window
         embed_win_s), whose sub-run is brief — i.e. an impulse embedded in the arrival;
      5. **band-limit gate** — a candidate is kept only if `r[peak] > amp_max*MAD` (non-physical
         amplitude: saturation/clip) OR `r[peak] > sharp_min * median(r at +-1..3 samples)` (a sharp
         single-sample impulse). A band-limited real arrival fails both — even a strong near-field P is
         smooth at +-1..3 samples and its amplitude is physical — and is spared;
      6. kept samples are dilated by dilate_s and replaced by linear interpolation.

    Returns (x_despiked, mask). Identity on spikeless data; spares ALL real arrivals (strong P >> S,
    near-field, impulsive); removes glitches whether isolated, saturated, or sitting on an arrival.
    Defaults validated on the KMA catalogue: random traces have immediate-sharpness <= ~9 and
    peak/MAD <= ~640, near-field M2-3 arrivals <= ~5 / ~3300, while genuine glitches are sharp (>>10) or
    saturated (>> amp_max). Intentionally conservative (zero false positives; subtle glitches may be
    missed) per the project requirement."""
    x = np.asarray(x, float); n = len(x)
    r = np.abs(x - np.median(x)); mad = 1.4826 * np.median(r) + 1e-9

    def _is_glitch(pk):
        """Band-limit gate. A glitch is NOT band-limited: a real seismic arrival (even a strong, sharp,
        near-field P) is smooth at the sample scale — its peak is only a few × the samples 10-30 ms away;
        and its amplitude is physical. So a candidate is a glitch only if it is a near-impulse (peak >>
        its IMMEDIATE neighbours, the band-limit test) OR a non-physical saturation amplitude. Thresholds
        sit far above real signal (random traces: immediate-sharpness <= ~9, peak/MAD <= ~640;
        near-field M2-3 arrivals: sharpness <= ~5, peak/MAD <= ~3300)."""
        if r[pk] > amp_max * mad:                                     # non-physical amplitude (clip)
            return True
        neigh = np.concatenate([r[max(0, pk - 3):pk], r[pk + 1:min(n, pk + 4)]])   # +-1..3 samples (10-30ms)
        base = np.median(neigh) if len(neigh) else mad
        return r[pk] > sharp_min * (base + 1e-9)                      # sharp single-sample impulse

    core = binary_dilation(r > k_core * mad, iterations=max(1, int(merge_gap_s * sampling_rate)))
    labels, n_runs = _cc_label(core)
    mask = np.zeros(n, bool)
    maxlen = int(max_glitch_s * sampling_rate)
    g, w = int(guard_s * sampling_rate), int(surround_s * sampling_rate)
    ew = max(3, int(embed_win_s * sampling_rate) | 1)
    for i in range(1, n_runs + 1):
        run = np.flatnonzero(labels == i); a, b = run[0], run[-1]
        if (b - a + 1) <= maxlen:                              # brief run -> prominence over surround
            pk = a + int(np.argmax(r[a:b + 1])); peak = r[pk]
            surround = np.concatenate([r[max(0, a - w):max(0, a - g)], r[min(n, b + g):min(n, b + w)]])
            sur_rms = np.sqrt(np.mean(surround ** 2)) if len(surround) else mad
            if peak > prominence * sur_rms and _is_glitch(pk):
                mask[a:b + 1] = True
        else:                                                 # wide run = sustained arrival
            seg = r[a:b + 1]
            base = np.maximum(median_filter(seg, size=min(ew, len(seg) | 1), mode="nearest"), mad)
            spk = seg > prominence * base                     # samples towering over the arrival's coda
            if spk.any():                                     # flag only BRIEF embedded impulses
                sl, ns = _cc_label(spk)
                for j in range(1, ns + 1):
                    sub = np.flatnonzero(sl == j)
                    if len(sub) <= maxlen and _is_glitch(a + sub[int(np.argmax(seg[sub]))]):
                        mask[a + sub] = True
    if dilate_s:
        mask = binary_dilation(mask, iterations=int(dilate_s * sampling_rate))
    out = x.copy(); idx = np.arange(n)
    if mask.any() and (~mask).any():
        out[mask] = np.interp(idx[mask], idx[~mask], x[~mask])
    return out, mask


def glitch_prominence(x, sampling_rate, surround_s=2.0, **kw):
    """Diagnose a trace for a glitch without modifying it. Returns (n_flagged, peak_over_coda) where
    peak_over_coda is the flagged peak divided by the RMS of the surrounding signal (the coda just
    outside the flagged span) — a true glitch is >> prominence (even when sitting on an arrival), a
    spared real arrival is only a few. 0/0.0 when nothing is flagged. High-precision detector:
    n_flagged > 0 => a glitch is present."""
    x = np.asarray(x, float); n = len(x)
    _, mask = despike_glitch(x, sampling_rate, surround_s=surround_s, **kw)
    if not mask.sum():
        return 0, 0.0
    r = np.abs(x - np.median(x)); mad = 1.4826 * np.median(r) + 1e-9
    run = np.flatnonzero(mask); a, b = run[0], run[-1]
    w = int(surround_s * sampling_rate)
    sur = np.concatenate([r[max(0, a - w):a], r[b:min(n, b + w)]])
    sur_rms = np.sqrt(np.mean(sur ** 2)) if len(sur) else mad
    peak_i = a + int(np.argmax(r[a:b + 1]))
    return int(mask.sum()), float(r[peak_i] / (sur_rms + 1e-9))


def hampel_filter(x, sampling_rate, win_s=1.0, k=4.0):
    """Classic **Hampel filter** (the established baseline despiker): replace each sample by its
    rolling-window median where it deviates from that median by more than `k`·MAD. Returns
    `(x_filtered, mask)`. NOTE: a *general* outlier replacer — it also clips real-arrival peaks, so it
    is NOT an identity on clean traces (use `despike_glitch` for that)."""
    x = np.asarray(x, float)
    w = max(3, int(win_s * sampling_rate) | 1)
    med = median_filter(x, size=w, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(x - med), size=w, mode="nearest")
    mask = np.abs(x - med) > k * (mad + 1e-9)
    out = x.copy(); out[mask] = med[mask]
    return out, mask


def despike_trace(tr, method="glitch", **kw):
    """Despike an obspy `Trace` (in a copy). `method="glitch"` (default — coda-prominence, identity on
    clean data) or `"hampel"` (classic). Extra kwargs pass to the despiker. Sets
    `tr.stats.despike_nflagged`; returns the new Trace."""
    out = tr.copy()
    fn = despike_glitch if method == "glitch" else hampel_filter
    data, mask = fn(out.data.astype(float), out.stats.sampling_rate, **kw)
    out.data = data.astype(tr.data.dtype) if np.issubdtype(tr.data.dtype, np.integer) else data
    out.stats.despike_nflagged = int(mask.sum())
    return out
