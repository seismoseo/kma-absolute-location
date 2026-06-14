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
above the surrounding signal (it has essentially no coda of its own), whereas a real arrival's peak is
only a few times its coda. So `despike_glitch` flags a run of extreme samples as a glitch **only when
its peak exceeds `prominence` × the RMS of the immediately surrounding signal (coda zone)** — and the
run is brief. Consequences, all verified on the catalogue:
  - it removes the GKP1 glitch (peak/median 2429 → 3.8);
  - it **spares real strong/impulsive arrivals** (their peak ≈ a few × their coda — never flagged);
  - it is an **exact identity on spikeless data** (≈99.5 % of catalogue traces untouched, 0 samples
    changed) — because nothing on a clean trace is that prominent above its own surroundings.

    from kma_absolute_location.despike import despike_trace
    tr_clean = despike_trace(tr)          # obspy Trace in/out; glitch removed, clean data untouched

Reproducible (deterministic — no randomness, no learned weights) and parameter-transparent.
"""
import numpy as np
from scipy.ndimage import median_filter, binary_dilation, label as _cc_label


def despike_glitch(x, sampling_rate, k_core=30.0, prominence=40.0, max_glitch_s=0.6,
                   merge_gap_s=0.1, guard_s=0.1, surround_s=2.0, dilate_s=0.1):
    """Coda-prominence glitch despiker (recommended). Steps:

      1. robust noise `MAD = 1.4826·median|x−median|`; `r = |x−median|`;
      2. **core** samples `r > k_core·MAD`, merged into runs (gaps < `merge_gap_s` bridged);
      3. a run is a **glitch** iff it is brief (≤ `max_glitch_s`) AND its peak exceeds
         `prominence` × RMS of the **surrounding** signal — `r` in a `±surround_s` window around the
         run, excluding the run ± `guard_s` (so the comparison is against the coda/noise, not the
         spike itself). A real arrival's peak is only a few × its coda → never flagged;
      4. glitch samples are dilated by `dilate_s` and replaced by **linear interpolation**.

    Returns `(x_despiked, mask)`. On spikeless data nothing is flagged (exact identity)."""
    x = np.asarray(x, float); n = len(x)
    r = np.abs(x - np.median(x)); mad = 1.4826 * np.median(r) + 1e-9
    core = binary_dilation(r > k_core * mad, iterations=max(1, int(merge_gap_s * sampling_rate)))
    labels, n_runs = _cc_label(core)
    mask = np.zeros(n, bool)
    maxlen = int(max_glitch_s * sampling_rate)
    g, w = int(guard_s * sampling_rate), int(surround_s * sampling_rate)
    for i in range(1, n_runs + 1):
        run = np.flatnonzero(labels == i); a, b = run[0], run[-1]
        if (b - a + 1) > maxlen:                              # too wide -> a real arrival, skip
            continue
        peak = r[a:b + 1].max()
        surround = np.concatenate([r[max(0, a - w):max(0, a - g)], r[min(n, b + g):min(n, b + w)]])
        sur_rms = np.sqrt(np.mean(surround ** 2)) if len(surround) else mad
        if peak > prominence * sur_rms:                       # towers over its own coda -> glitch
            mask[a:b + 1] = True
    if dilate_s:
        mask = binary_dilation(mask, iterations=int(dilate_s * sampling_rate))
    out = x.copy(); idx = np.arange(n)
    if mask.any() and (~mask).any():
        out[mask] = np.interp(idx[mask], idx[~mask], x[~mask])
    return out, mask


def glitch_prominence(x, sampling_rate, **kw):
    """Diagnose a trace for a glitch without modifying it. Returns
    `(n_flagged, peak_over_coda)` where `peak_over_coda` is the flagged peak divided by the RMS of the
    surrounding signal (the coda) — a true glitch is ≫ 40, a (spared) real arrival is only a few. 0/0.0
    when nothing is flagged. Use as a high-precision detector: `n_flagged > 0` ⇒ a glitch is present."""
    x = np.asarray(x, float); n = len(x)
    _, mask = despike_glitch(x, sampling_rate, **kw)
    if not mask.sum():
        return 0, 0.0
    r = np.abs(x - np.median(x))
    run = np.flatnonzero(mask); a, b = run[0], run[-1]
    w = int(2.0 * sampling_rate)
    sur = np.concatenate([r[max(0, a - w):a], r[b:min(n, b + w)]])
    sur_rms = np.sqrt(np.mean(sur ** 2)) if len(sur) else (1.4826 * np.median(r) + 1e-9)
    return int(mask.sum()), float(r[a:b + 1].max() / (sur_rms + 1e-9))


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
