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
                   merge_gap_s=0.1, guard_s=0.1, surround_s=2.0, dilate_s=0.1, embed_win_s=0.3):
    """Coda-prominence glitch despiker (recommended). A glitch's peak towers far above the surrounding
    signal level; a real arrival's peak is only a few times its OWN coda. The test is prominence over
    the local coda, applied at the right scale for brief vs embedded glitches — which is the key to BOTH
    sparing strong real arrivals (e.g. a vertical P >> S from the radiation pattern) AND removing a
    spike that rides ON an arrival (e.g. a telemetry spike on the S wave). Steps:

      1. robust noise MAD = 1.4826*median|x-median|; residual r = |x-median|;
      2. core samples r > k_core*MAD, merged into runs (gaps < merge_gap_s bridged);
      3. brief run (<= max_glitch_s): a glitch iff its peak exceeds prominence * RMS of the SURROUNDING
         signal (r in +-surround_s, excluding the run +- guard_s). A real impulsive arrival's peak is
         only a few times its coda (which the surround captures) -> never flagged; an isolated glitch
         dwarfs its quiet surround -> flagged;
      4. wide run (> max_glitch_s, i.e. a SUSTAINED arrival, possibly with a spike on it): do NOT flag
         the whole run (that would gut a real arrival). Flag only EMBEDDED impulses — samples exceeding
         prominence * the run's OWN local coda level (rolling median of r within the run, window
         embed_win_s) whose flagged sub-run is brief (<= max_glitch_s). A real arrival's peak ~ a few x
         its coda -> nothing flagged; a spike on the arrival dwarfs the coda -> only the spike flagged;
      5. flagged samples are dilated by dilate_s and replaced by linear interpolation.

    Returns (x_despiked, mask). Identity on spikeless data; spares real arrivals (brief or sustained);
    removes glitches whether isolated or sitting on an arrival."""
    x = np.asarray(x, float); n = len(x)
    r = np.abs(x - np.median(x)); mad = 1.4826 * np.median(r) + 1e-9
    core = binary_dilation(r > k_core * mad, iterations=max(1, int(merge_gap_s * sampling_rate)))
    labels, n_runs = _cc_label(core)
    mask = np.zeros(n, bool)
    maxlen = int(max_glitch_s * sampling_rate)
    g, w = int(guard_s * sampling_rate), int(surround_s * sampling_rate)
    ew = max(3, int(embed_win_s * sampling_rate) | 1)
    for i in range(1, n_runs + 1):
        run = np.flatnonzero(labels == i); a, b = run[0], run[-1]
        if (b - a + 1) <= maxlen:                              # brief run -> prominence over surround
            peak = r[a:b + 1].max()
            surround = np.concatenate([r[max(0, a - w):max(0, a - g)], r[min(n, b + g):min(n, b + w)]])
            sur_rms = np.sqrt(np.mean(surround ** 2)) if len(surround) else mad
            if peak > prominence * sur_rms:                   # towers over its quiet surround -> glitch
                mask[a:b + 1] = True
        else:                                                 # wide run = sustained arrival
            seg = r[a:b + 1]
            base = np.maximum(median_filter(seg, size=min(ew, len(seg) | 1), mode="nearest"), mad)
            spk = seg > prominence * base                     # samples towering over the arrival's coda
            if spk.any():                                     # flag only BRIEF embedded impulses
                sl, ns = _cc_label(spk)
                for j in range(1, ns + 1):
                    sub = np.flatnonzero(sl == j)
                    if len(sub) <= maxlen:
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
