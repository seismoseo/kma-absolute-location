"""Hypocentral-distance record section for one event — loads EXISTING files (no re-picking).

A standalone version of PocketQuake's `pipeline/viz.plot_record_section`, reading the Phase-B batch
layout directly (no `cfg` needed). For a given `event_id` it gathers the already-downloaded,
already-picked vertical-component SAC traces, orders them by **hypocentral distance**, and overlays
the existing **P (red) / S (blue)** picks read from the SAC headers (`a` / `t0`, written by
PhaseNet+). Predicted P/S moveout lines are drawn for reference.

    from kma_absolute_location.recordsection import plot_record_section
    plot_record_section("20180616120525")               # which="svi" (default); "hinv" / "kma" too

`which` selects the locator whose **hypocentre is used for everything** — origin time, epicentre AND
depth — so KMA / HypoSVI / HYPOINVERSE each give an internally consistent section:
  - distances are measured to that solution's epicentre (SAC stla/stlo → `gps2dist_azimuth`), and
  - the time axis + picks are relative to that solution's **origin time** (read from its `.sum`; for
    `kma`, the catalog origin = the UTC `event_id`).
The SAC headers' own `dist`/origin are the *catalog* ones and are deliberately NOT used for
positioning — that was a real bug (picks offset ~1 s from the moveout when the re-determined origin
differed from the catalog second).

Files used (all pre-existing):
  runs/kma_batch/runs/<eid>/waveforms_100km/<eid>/<ts>.<NET>.<STA>.<CHA>.sac   (SAC + picks in a/t0)
  runs/kma_batch/runs/<eid>/{hyposvi_run/,}1.HypoInv/<vm>/Ev<eid>.sum          (origin + lat/lon/dep)
  runs/kma_batch/results_final.csv                                            (KMA epicentre/depth)
"""
import glob
import os

import numpy as np
import pandas as pd

from kma_absolute_location import PROJECT_DIR

_SAC_NULL = -12340.0          # SAC unset sentinel is -12345; treat anything below as "missing"
_CHAN_PRIO = {"HH": 0, "EL": 1, "EH": 1, "HG": 2, "HN": 2}   # prefer broadband velocity (HH)


def _chan(path):
    parts = os.path.basename(path).split(".")
    return parts[-2] if len(parts) >= 2 else ""


# kim1983 layered model (top-layer fallback if the per-event .crh is missing): (v_kms, top_km)
_KIM1983 = {"p": [(5.98, 0.0), (6.38, 15.0), (7.95, 32.0)],
            "s": [(3.40, 0.0), (3.79, 15.0), (4.58, 32.0)]}


def _read_crh(path):
    """Parse a HYPOINVERSE `.crh` layered model -> [(v_kms, top_km), ...] (header line skipped)."""
    rows = []
    try:
        with open(path) as f:
            next(f, None)
            for ln in f:
                p = ln.split()
                if len(p) >= 2:
                    try:
                        rows.append((float(p[0]), float(p[1])))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


def _avg_v_to_depth(rows, depth_km):
    """Depth-weighted vertical-average velocity from the surface to `depth_km`
    (`depth / Σ layer_thickness/v_layer`) — the PocketQuake `viz.plot_record_section` scheme."""
    if not rows:
        return float("nan")
    if depth_km <= 0:
        return rows[0][0]
    t = 0.0
    for i, (v, top) in enumerate(rows):
        nxt = rows[i + 1][1] if i + 1 < len(rows) else float("inf")
        top = max(top, 0.0)
        if top >= depth_km:
            break
        slab = min(nxt, depth_km) - top
        if slab > 0:
            t += slab / v
    return depth_km / t if t > 0 else rows[0][0]


def _read_sum(path):
    """(origin UTCDateTime, lat, lon, depth_km) from a HYPOINVERSE H71 `.sum` (first event), or None.

    Header: `DATE TIME` (minute resolution, e.g. `2023/12/07 21:31`) + a `SEC` column for the seconds."""
    from obspy import UTCDateTime
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    df.columns = df.columns.str.strip()
    if len(df) == 0:
        return None
    row = df.iloc[0]
    datecol = next((c for c in df.columns if c.startswith("DATE")), None)
    try:
        d = str(row[datecol]).strip().replace("/", "-").replace(" ", "T")
        return (UTCDateTime(f"{d}:00") + float(row["SEC"]),
                float(row["LAT"]), float(row["LON"]), float(row["DEPTH"]))
    except Exception:
        return None


def _solution(event_id, which, batch_root, velmodel, rrow):
    """(origin UTCDateTime, lat, lon, depth_km) for the chosen locator.

    `svi`/`hinv` read the per-event `.sum` (their re-determined origin + epicentre + depth); `kma`
    (or a missing `.sum`) uses the catalog origin (the UTC `event_id`) and the KMA epicentre/depth
    from results_final — so the section is internally consistent for whichever solution is chosen."""
    from obspy import UTCDateTime
    if which in ("svi", "hinv"):
        sub = ("hyposvi_run", "1.HypoInv") if which == "svi" else ("1.HypoInv",)
        s = _read_sum(os.path.join(batch_root, "runs", event_id, *sub, velmodel, f"Ev{event_id}.sum"))
        if s:
            return s
    e = event_id
    origin = UTCDateTime(f"{e[:4]}-{e[4:6]}-{e[6:8]}T{e[8:10]}:{e[10:12]}:{e[12:14]}")
    dep = float(pd.to_numeric(rrow["kma_dep"], errors="coerce"))
    return (origin, float(pd.to_numeric(rrow["kma_lat"], errors="coerce")),
            float(pd.to_numeric(rrow["kma_lon"], errors="coerce")),
            dep if np.isfinite(dep) and dep > 0 else 10.0)


def plot_record_section(event_id, which="svi", batch_root=None, comp="Z",
                        pre_s=2.0, post_s=None, max_dist_km=100.0, max_stations=80,
                        bandpass=None, normalize=True, vp=None, vs=None, velmodel="kim1983",
                        figsize=(11, 9), title=None, savepath=None, ax=None):
    """Plot a hypocentral-distance-sorted record section with the existing P/S picks.

    event_id   : UTC YYYYmmddHHMMSS.
    which      : depth source for the hypocentre — "svi" (default), "hinv", or "kma".
    comp       : component suffix to gather ("Z"); one trace per station (HH preferred).
    pre_s/post_s : window (s) before/after origin; post_s=None auto-sizes to the S moveout.
    max_dist_km/max_stations : trim far / cap trace count.
    bandpass   : (fmin, fmax) Hz, or None for raw.
    vp/vs      : moveout-line velocities (km/s). Default None ⇒ the **depth-averaged `velmodel`
                 layered model integrated to the focal depth** (the PocketQuake scheme, read from the
                 per-event `.crh`), so the lines match the model that produced the locations.
    Returns the matplotlib Figure (also saved to `savepath` if given). Picks: P red, S blue (SAC a/t0).
    """
    import matplotlib.pyplot as plt
    from obspy import read
    from obspy.geodetics.base import gps2dist_azimuth

    event_id = str(event_id)
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    res = pd.read_csv(os.path.join(batch_root, "results_final.csv"), dtype={"event_id": str})
    r = res[res.event_id == event_id]
    if not len(r):
        raise ValueError(f"event {event_id} not in results_final.csv")
    r = r.iloc[0]
    # the CHOSEN solution's hypocentre (origin + epicentre + depth) — everything below is relative to
    # it, so KMA / HypoSVI / HYPOINVERSE each give an internally consistent section (the SAC headers'
    # distance/origin are the *catalog* ones and are NOT used for positioning).
    sol_origin, sol_lat, sol_lon, evdp = _solution(event_id, which, batch_root, velmodel, r)
    if not (np.isfinite(evdp) and evdp > 0):
        evdp = 10.0

    # moveout velocities = depth-averaged layered model (.crh) to the focal depth (PocketQuake
    # scheme), unless the caller overrides vp/vs. For a shallow event this is the top-layer velocity.
    vmdir = os.path.join(batch_root, "runs", event_id, "1.HypoInv", velmodel)
    if vp is None:
        vp = _avg_v_to_depth(_read_crh(os.path.join(vmdir, f"{velmodel}_p.crh")) or _KIM1983["p"], evdp)
    if vs is None:
        vs = _avg_v_to_depth(_read_crh(os.path.join(vmdir, f"{velmodel}_s.crh")) or _KIM1983["s"], evdp)

    wfdir = os.path.join(batch_root, "runs", event_id, "waveforms_100km", event_id)
    files = sorted(glob.glob(os.path.join(wfdir, f"*{comp}.sac")),
                   key=lambda f: _CHAN_PRIO.get(_chan(f)[:2], 9))     # HH first
    rows, seen = [], set()
    for f in files:
        try:
            tr = read(f)[0]
        except Exception:
            continue
        s = tr.stats.sac
        sta = (getattr(s, "kstnm", "") or os.path.basename(f).split(".")[2]).strip()
        if sta in seen:
            continue
        stla, stlo = getattr(s, "stla", None), getattr(s, "stlo", None)
        if stla is None or stlo is None or stla <= _SAC_NULL or stlo <= _SAC_NULL:
            continue
        epi = gps2dist_azimuth(sol_lat, sol_lon, float(stla), float(stlo))[0] / 1000.0   # to chosen epicentre
        hypo = float(np.hypot(epi, evdp))
        if hypo > max_dist_km:
            continue
        ref = tr.stats.starttime - s.b                       # SAC reference time (nz*) — pick datum
        a, t0 = float(getattr(s, "a", _SAC_NULL - 1)), float(getattr(s, "t0", _SAC_NULL - 1))
        w = tr.copy().detrend("demean")
        if bandpass:
            w.filter("bandpass", freqmin=bandpass[0], freqmax=bandpass[1], corners=4, zerophase=True)
        seen.add(sta)
        rows.append(dict(sta=sta, hypo=hypo, tr=w,                 # picks relative to the chosen origin
                         p=float(ref + a - sol_origin) if a > _SAC_NULL else None,
                         s=float(ref + t0 - sol_origin) if t0 > _SAC_NULL else None))
    if not rows:
        raise RuntimeError(f"no {comp} traces for {event_id} under {wfdir}")
    rows = sorted(rows, key=lambda x: x["hypo"])[:max_stations]
    hypos = np.array([x["hypo"] for x in rows]); min_h, max_h = float(hypos.min()), float(hypos.max())
    if post_s is None:
        post_s = float(max_h / min(vs, 3.0) + 8.0)
    dscale = max(1.0, 0.45 * float(np.median(np.diff(np.sort(hypos))))) if len(hypos) >= 3 else max(1.0, 0.04 * max_h)

    own = ax is None
    fig, ax = (plt.subplots(figsize=figsize, dpi=120) if own else (ax.figure, ax))
    n_p = n_s = 0
    for x in rows:
        w = x["tr"].slice(sol_origin - pre_s, sol_origin + post_s)
        if len(w.data) < 3:
            continue
        d = w.data.astype(float)
        if normalize:
            d = d / (np.max(np.abs(d)) or 1.0)
        t = w.times() + float(w.stats.starttime - sol_origin)
        ax.plot(t, d * dscale + x["hypo"], color="0.25", lw=0.5, alpha=0.85, zorder=2)
        ax.text(post_s * 1.005, x["hypo"], x["sta"], ha="left", va="center", fontsize=6, color="0.4")
        if x["p"] is not None:
            ax.vlines(x["p"], x["hypo"] - dscale, x["hypo"] + dscale, color="tab:red", lw=1.2, zorder=4); n_p += 1
        if x["s"] is not None:
            ax.vlines(x["s"], x["hypo"] - dscale, x["hypo"] + dscale, color="tab:blue", lw=1.2, zorder=4); n_s += 1
    dd = np.linspace(evdp, max_h * 1.05, 60)
    ax.plot(dd / vp, dd, "--", color="tab:red", lw=0.9, alpha=0.5,
            label=f"P moveout (Vp={vp:.2f} km/s, {velmodel} avg→{evdp:.1f} km)", zorder=3)
    ax.plot(dd / vs, dd, "--", color="tab:blue", lw=0.9, alpha=0.5,
            label=f"S moveout (Vs={vs:.2f} km/s)", zorder=3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel(f"Time from {which.upper()} origin (s)"); ax.set_ylabel("Hypocentral distance (km)")
    ax.set_xlim(-pre_s, post_s * 1.07); ax.set_ylim(max(0.0, min_h - 2 * dscale), max_h + 2 * dscale)
    ax.set_title(title or f"{event_id}  —  {which.upper()} hypocentre "
                 f"({sol_lat:.4f}N {sol_lon:.4f}E, depth {evdp:.2f} km)  —  "
                 f"{len(rows)} stations, {n_p} P (red) / {n_s} S (blue)")
    ax.grid(alpha=0.3)
    if own:
        fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=180, bbox_inches="tight")
    return fig


def plot_station_waveforms(event_id, station, batch_root=None, comps=("Z", "N", "E"),
                           bandpass=None, pre_s=5.0, post_s=15.0, figsize=(12, 6.5),
                           title=None, savepath=None):
    """Plot ONE station's 3-component waveforms with its P (red) / S (blue) picks — a focused QC view
    to spot glitches / mispicks behind a pick or a focal mechanism. Loads existing SAC only.

        from kma_absolute_location.recordsection import plot_station_waveforms
        plot_station_waveforms("20120810122513", "GKP1")          # spot the spike on the P pick

    Picks come from the SAC headers (`a`=P, `t0`=S); the x-axis is seconds from the P pick (or the
    trace start if no P). A spike whose peak is a few samples wide and orders of magnitude above the
    background — sitting on the pick — is a telemetry glitch, not an arrival (its polarity is spurious).
    `bandpass=(fmin,fmax)` to filter; otherwise raw counts so glitches stay visible."""
    import matplotlib.pyplot as plt
    from obspy import read
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    event_id = str(event_id)
    wfdir = os.path.join(batch_root, "runs", event_id, "waveforms_100km", event_id)
    fig, axes = plt.subplots(len(comps), 1, figsize=figsize, dpi=120, sharex=True)
    axes = np.atleast_1d(axes)
    pP = pS = None
    for ax, comp in zip(axes, comps):
        fs = sorted(glob.glob(os.path.join(wfdir, f"{event_id}.*.{station}.*{comp}.sac")))
        if not fs:
            ax.text(0.5, 0.5, f"(no {comp} for {station})", ha="center", va="center",
                    transform=ax.transAxes); ax.set_ylabel(comp); continue
        tr = read(fs[0])[0]; s = tr.stats.sac
        ref = tr.stats.starttime - s.b
        a, t0 = float(getattr(s, "a", _SAC_NULL - 1)), float(getattr(s, "t0", _SAC_NULL - 1))
        pP = (ref + a) if a > _SAC_NULL else pP
        pS = (ref + t0) if t0 > _SAC_NULL else pS
        datum = pP or tr.stats.starttime
        w = tr.copy().detrend("demean")
        if bandpass:
            w.filter("bandpass", freqmin=bandpass[0], freqmax=bandpass[1], corners=4, zerophase=True)
        w = w.slice(datum - pre_s, (pS or pP or tr.stats.starttime) + post_s)
        t = w.times() + float(w.stats.starttime - datum)
        ax.plot(t, w.data.astype(float), "k", lw=0.5)
        if pP:
            ax.axvline(float(pP - datum), color="tab:red", lw=1.3, label="P")
        if pS:
            ax.axvline(float(pS - datum), color="tab:blue", lw=1.3, label="S")
        ax.set_ylabel(os.path.basename(fs[0]).split(".")[3]); ax.grid(alpha=0.3)
        ax.margins(x=0)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time from P pick (s)" if pP else "Time (s)")
    axes[0].set_title(title or f"{event_id}  —  {station}  (P=red, S=blue; raw counts)")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=160, bbox_inches="tight")
    return fig
