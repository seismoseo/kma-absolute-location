"""reprocess.py — re-pick, re-locate and re-focal-mechanism the glitch-affected events on DESPIKED
waveforms, with a strict BEFORE/AFTER comparison.

Notebook 12 (`12_deglitch_catalog.ipynb`) scans the whole catalogue and writes
`runs/kma_batch/glitch_reprocess_targets.csv` — the events whose PhaseNet+ P/S pick sits *on* an
instrumental glitch (the only events where despiking can change anything). For each such target this
module:

  1. **Despikes** the event's already-gathered SAC into a parallel "despike" batch root
     (`runs/kma_batch/despike/runs/<eid>/...`), using `despike.despike_trace`. Despiking is an exact
     identity on clean traces, so only the one glitch station's waveform actually changes — every
     other station is bit-identical, which keeps the comparison honest.
  2. **Re-picks (PhaseNet+) + re-locates (HYPOINVERSE + HypoSVI)** from the despiked waveforms,
     reusing the EXACT per-event pipeline (`catalog_batch.run_cluster` picking→hypoinverse +
     `stage2_svi`). No STP re-download — picking reads the despiked `waveforms_100km/`.
  3. **Focal mechanisms BEFORE and AFTER** with identical SKHASH settings (`focal_mechanism`), the
     only difference being raw-vs-despiked picks + locations.

The "before" numbers come from the original `results_final.csv` (locations) and the original per-event
picks; the "after" numbers from the despiked re-run. Both focal-mechanism runs are computed fresh with
the same `dang`/`nmc`/gates so they are directly comparable.

Everything here is driven from notebook 13 cells (`build_deglitch_reprocess_nb.py`); nothing is
AI-internal. Reproducible (deterministic despiker; same pipeline; same SKHASH control).
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read

from kma_absolute_location import EQCYCLE_DIR, PROJECT_DIR
from kma_absolute_location import catalog_batch as cb
from kma_absolute_location import focal_mechanism as fm
from kma_absolute_location.despike import despike_trace

if EQCYCLE_DIR not in sys.path:
    sys.path.insert(0, EQCYCLE_DIR)

from pipeline import config                                          # noqa: E402
from pipeline.core import pipeline, sumio                            # noqa: E402


# --------------------------------------------------------------------- targets
def _ev_from_results(rrow):
    """Build the catalog-event dict `event_cfg` expects from a `results_final.csv` row.

    Origin (UTC) is parsed from the `event_id` (YYYYmmddHHMMSS); lat/lon/depth/mag are the KMA
    catalog values (depth defaults to 10 km when the KMA catalog omitted it — same convention as
    `catalog_batch`)."""
    eid = str(rrow["event_id"])
    origin = UTCDateTime(f"{eid[:4]}-{eid[4:6]}-{eid[6:8]}T{eid[8:10]}:{eid[10:12]}:{eid[12:14]}")
    dep = pd.to_numeric(pd.Series([rrow.get("kma_dep")]), errors="coerce").iloc[0]
    mag = pd.to_numeric(pd.Series([rrow.get("kma_mag")]), errors="coerce").iloc[0]
    return dict(event_id=eid, origin=origin,
                lat=float(rrow["kma_lat"]), lon=float(rrow["kma_lon"]),
                depth=float(dep) if np.isfinite(dep) else cb.DEFAULT_DEPTH_KM,
                mag=float(mag) if np.isfinite(mag) else np.nan)


def load_targets(batch_root=None):
    """Return the target table (`glitch_reprocess_targets.csv`) joined to the full `results_final.csv`
    BEFORE rows, sorted by glitch prominence (strongest first). `event_id` is a string."""
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    t = pd.read_csv(os.path.join(batch_root, "glitch_reprocess_targets.csv"), dtype={"event_id": str})
    res = pd.read_csv(os.path.join(batch_root, "results_final.csv"), dtype={"event_id": str})
    before = res[res.event_id.isin(t.event_id)].copy()
    keep = [c for c in t.columns if c in ("event_id", "stations", "n_glitch_stations", "max_prominence")]
    out = before.merge(t[keep], on="event_id", how="left")
    return out.sort_values("max_prominence", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------- despike a gathered event
def despike_event(eid, batch_root, despike_root, **despike_kw):
    """Copy event `eid`'s gathered SAC + station table into the despike root, despiking every trace.

    Returns a per-file record list `[{file, station, channel, nflagged}, ...]`. Despiking is an
    identity on clean traces (`despike.despike_glitch`), so only the glitch station's file changes —
    verified by `nflagged > 0`. Idempotent: re-despiking already-despiked data flags nothing."""
    src_run = os.path.join(batch_root, "runs", eid)
    dst_run = os.path.join(despike_root, "runs", eid)
    # station table (HYPOINVERSE / HypoSVI input) — copied verbatim
    src_st = os.path.join(src_run, "station_table")
    dst_st = os.path.join(dst_run, "station_table")
    if os.path.isdir(src_st):
        shutil.copytree(src_st, dst_st, dirs_exist_ok=True)
    # waveforms — despiked copy
    src_wf = os.path.join(src_run, "waveforms_100km", eid)
    dst_wf = os.path.join(dst_run, "waveforms_100km", eid)
    os.makedirs(dst_wf, exist_ok=True)
    rec = []
    for f in sorted(os.listdir(src_wf)):
        if not f.endswith(".sac"):
            continue
        st = read(os.path.join(src_wf, f))
        tr = st[0]
        tr_d = despike_trace(tr, method="glitch", **despike_kw)
        # Clear the ORIGINAL pick headers (a=P, t0=S) carried over from the source SAC, so the despiked
        # file starts with NO picks; the re-pick stage then writes ONLY the new picks. Without this the
        # SAC a/t0 headers stay stale (the original pick on the glitch) and disagree with picks.csv.
        if hasattr(tr_d.stats, "sac"):
            for _h in ("a", "t0", "ka", "kt0"):
                tr_d.stats.sac.pop(_h, None)
        tr_d.write(os.path.join(dst_wf, f), format="SAC")
        parts = f.split(".")                          # <eid>.<NET>.<STA>.<CHAN>.sac
        rec.append(dict(file=f, station=parts[2] if len(parts) > 2 else f,
                        channel=parts[3] if len(parts) > 3 else "",
                        nflagged=int(getattr(tr_d.stats, "despike_nflagged", 0))))
    return rec


# --------------------------------------------------------------------- re-locate one event
def relocate_event(rrow, batch_root, despike_root, station_table_dir, loc, velmodel="kim1983",
                   box_deg=0.3, despike_kw=None, force=False):
    """Despike + re-pick (PhaseNet+) + re-locate (HYPOINVERSE + HypoSVI) one event on the despiked
    waveforms. Returns `(after_row, flagged_records, cfg_despike)` where `after_row` has the same
    schema as a `results_final.csv` row. Cached: if the despiked .sum already exists and not `force`,
    the pipeline stages are skipped and only the rows are re-read."""
    ev = _ev_from_results(rrow)
    eid = ev["event_id"]
    despike_kw = despike_kw or {}

    # parallel "despike" batch root: event_cfg lays out <root>/runs/<eid> + <root>/ev/<eid>
    cfg = cb.event_cfg(despike_root, station_table_dir, ev, velmodel=velmodel, box_deg=box_deg)

    # resume on the FINAL product (the HypoSVI .sum) — not the HINV .sum — so a run interrupted between
    # HYPOINVERSE and HypoSVI is correctly re-finished rather than skipped as "done".
    svi_sumf = config.sum_file(config.tune(cfg, output_root=os.path.join(cfg.output_root, "hyposvi_run")),
                               velmodel)
    flagged = despike_event(eid, batch_root, despike_root, **despike_kw)
    need = force or not os.path.exists(svi_sumf)
    if need:
        # re-pick (PhaseNet+, CPU) + HYPOINVERSE on the despiked waveforms already in waveforms_100km
        pipeline.run_cluster(cfg, stage_from="picking", through="hypoinverse",
                             velmodels=(velmodel,), arc_velmodel=velmodel, device="cpu", verbose=False)
        try:
            cb.stage2_svi(loc, cfg, velmodel, box_deg=box_deg)
        except Exception:                                          # noqa: BLE001 — keep HINV even if SVI fails
            import traceback
            traceback.print_exc()
    after = cb.aggregate_row(cfg, ev, velmodel)
    return after, flagged, cfg


def relocate_targets(targets, batch_root=None, despike_root=None, velmodel="kim1983", box_deg=0.3,
                     despike_kw=None, force=False, progress=True):
    """Re-locate every target on despiked waveforms. Loads the EikoNet locator ONCE (reused across
    events). Returns `(after_df, flagged_df)` and caches them to
    `<despike_root>/relocations.csv` / `<despike_root>/despike_flagged.csv`.

    `after_df` is the AFTER side; join it to `results_final.csv` for the BEFORE side."""
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    despike_root = despike_root or os.path.join(batch_root, "despike")
    os.makedirs(despike_root, exist_ok=True)
    station_table_dir = os.path.join(batch_root, "station_table")
    cache = os.path.join(despike_root, "relocations.csv")
    fcache = os.path.join(despike_root, "despike_flagged.csv")
    if os.path.exists(cache) and not force:
        return (pd.read_csv(cache, dtype={"event_id": str}),
                pd.read_csv(fcache, dtype={"event_id": str}) if os.path.exists(fcache) else pd.DataFrame())

    from pipeline.core import hyposvi_backend
    loc = None
    after_rows, flag_rows = [], []
    n = len(targets)
    for i, (_, rrow) in enumerate(targets.iterrows(), 1):
        eid = str(rrow["event_id"])
        if progress:
            print(f"[reprocess] ({i}/{n}) {eid}  prom={rrow.get('max_prominence', float('nan')):.0f} ...",
                  flush=True)
        # build a cfg just to make the locator once (EikoNet load is the throughput cost)
        if loc is None:
            ev0 = _ev_from_results(rrow)
            cfg0 = cb.event_cfg(despike_root, station_table_dir, ev0, velmodel=velmodel, box_deg=box_deg)
            loc = hyposvi_backend.make_locator(config.tune(cfg0, loc_backend="hyposvi"))
        after, flagged, _ = relocate_event(rrow, batch_root, despike_root, station_table_dir, loc,
                                           velmodel=velmodel, box_deg=box_deg,
                                           despike_kw=despike_kw, force=force)
        after_rows.append(after)
        for fr in flagged:
            flag_rows.append(dict(event_id=eid, **fr))
        if progress:
            print(f"    -> {after['status']}  hinv_dep={after.get('hinv_dep')}  "
                  f"svi_dep={after.get('svi_dep')}", flush=True)
    after_df = pd.DataFrame(after_rows)
    flag_df = pd.DataFrame(flag_rows)
    after_df.to_csv(cache, index=False)
    flag_df.to_csv(fcache, index=False)
    return pd.read_csv(cache, dtype={"event_id": str}), flag_df


# --------------------------------------------------------------------- before/after comparison table
def compare_locations(targets, after_df):
    """Tidy BEFORE/AFTER location table for the targets: HINV & HypoSVI lat/lon/depth before and after,
    plus the horizontal shift (km) and depth change (km). One row per event."""
    from obspy.geodetics import gps2dist_azimuth
    a = after_df.set_index("event_id")
    rows = []
    for _, b in targets.iterrows():
        eid = str(b["event_id"])
        if eid not in a.index:
            continue
        af = a.loc[eid]
        rec = dict(event_id=eid, kma_mag=b.get("kma_mag"), kma_dep=b.get("kma_dep"),
                   kma_lat=b.get("kma_lat"), kma_lon=b.get("kma_lon"),
                   max_prominence=b.get("max_prominence"), glitch_station=b.get("stations"))
        for tag in ("hinv", "svi"):
            for k in ("lat", "lon", "dep"):
                rec[f"{tag}_{k}_before"] = pd.to_numeric(pd.Series([b.get(f"{tag}_{k}")]),
                                                         errors="coerce").iloc[0]
                rec[f"{tag}_{k}_after"] = pd.to_numeric(pd.Series([af.get(f"{tag}_{k}")]),
                                                        errors="coerce").iloc[0]
            la0, lo0 = rec[f"{tag}_lat_before"], rec[f"{tag}_lon_before"]
            la1, lo1 = rec[f"{tag}_lat_after"], rec[f"{tag}_lon_after"]
            if np.isfinite([la0, lo0, la1, lo1]).all():
                rec[f"{tag}_dH_km"] = gps2dist_azimuth(la0, lo0, la1, lo1)[0] / 1000.0
            else:
                rec[f"{tag}_dH_km"] = np.nan
            rec[f"{tag}_dZ_km"] = rec[f"{tag}_dep_after"] - rec[f"{tag}_dep_before"]
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- focal mechanisms before/after
def _run_fm(df, root, tag, out_root, velmodel="kim1983", **skhash_kw):
    """Run SKHASH for the located events in `df` (reads picks/waveforms under `<root>/runs/<eid>`),
    write a tidy `<out_root>/mech_<tag>.csv`. `tag` ∈ {'before','after'}. Returns the mech DataFrame."""
    df = df.copy()
    df = df[np.isfinite(pd.to_numeric(df.get("svi_lat"), errors="coerce"))
            & np.isfinite(pd.to_numeric(df.get("svi_dep"), errors="coerce"))].reset_index(drop=True)
    fm_dir = os.path.join(out_root, f"FM_{tag}", velmodel)
    in_dir, out_dir = os.path.join(fm_dir, "IN"), os.path.join(fm_dir, "OUT")
    os.makedirs(out_dir, exist_ok=True)
    dang = skhash_kw.pop("dang", 2)
    nmc = skhash_kw.pop("nmc", 30)
    num_cpus = skhash_kw.pop("num_cpus", 1)
    paths = fm.build_skhash_inputs(df, in_dir, root, which="svi", velmodel=velmodel, **skhash_kw)
    ctl = fm.write_control_file(fm_dir, paths, out_dir, dang=dang, nmc=nmc, num_cpus=num_cpus,
                                use_sp_ratio=paths["n_amp"] > 0)
    out_csv = os.path.join(out_dir, "out.csv")
    fm.run_skhash(ctl, out_csv)
    mech = pd.read_csv(out_csv, on_bad_lines="skip")
    cusp2eid = paths["cusp2eid"]
    mech["cuspid"] = mech["event_id"].astype(int)
    nsol = mech.groupby("cuspid").size().rename("n_solutions")
    sortcol = "prob_mech" if "prob_mech" in mech.columns else "cuspid"
    mech = (mech.sort_values(sortcol, ascending=False).drop_duplicates("cuspid", keep="first")
                .merge(nsol, on="cuspid", how="left").sort_values("cuspid").reset_index(drop=True))
    mech["event_id"] = mech["cuspid"].map(lambda c: cusp2eid.get(int(c), str(c)))
    keep = [c for c in ("svi_lat", "svi_lon", "svi_dep", "hinv_dep", "kma_dep", "kma_mag") if c in df.columns]
    mech = mech.merge(df[["event_id"] + keep], on="event_id", how="left")
    if "rake" in mech.columns:
        mech["faulting"] = mech["rake"].map(fm.faulting_type)
    mech.to_csv(os.path.join(out_root, f"mech_{tag}.csv"), index=False)
    return mech


def focal_before_after(targets, after_df, batch_root=None, despike_root=None, velmodel="kim1983",
                       force=False, **skhash_kw):
    """Compute focal mechanisms BEFORE (raw picks + `results_final` locations) and AFTER (despiked
    picks + re-located) for the targets, with identical SKHASH settings. Returns `(before, after)`
    mech DataFrames; caches `mech_before.csv` / `mech_after.csv` under `despike_root`. Events whose
    polarities are too few for SKHASH simply do not appear (same as the catalogue run)."""
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    despike_root = despike_root or os.path.join(batch_root, "despike")
    bcache = os.path.join(despike_root, "mech_before.csv")
    acache = os.path.join(despike_root, "mech_after.csv")
    if os.path.exists(bcache) and os.path.exists(acache) and not force:
        return (pd.read_csv(bcache, dtype={"event_id": str}),
                pd.read_csv(acache, dtype={"event_id": str}))
    before = _run_fm(targets, batch_root, "before", despike_root, velmodel=velmodel, **skhash_kw)
    after = _run_fm(after_df, despike_root, "after", despike_root, velmodel=velmodel, **skhash_kw)
    return (pd.read_csv(bcache, dtype={"event_id": str}), pd.read_csv(acache, dtype={"event_id": str}))


# --------------------------------------------------------------------- per-event before/after figures
def _station_picks(root, eid, station):
    """The PhaseNet+ P/S pick (UTCDateTime) for a station, read from the authoritative
    `picks/<eid>_picks.csv` — NOT the SAC headers. In the despike runs the SAC `a`/`t0` headers are
    unreliable (despiking copies the original SAC, carrying its stale picks; the re-pick only *adds*
    headers for phases it picks and never clears stale ones), so picks.csv is the source of truth —
    and is exactly what HYPOINVERSE and SKHASH consume. Returns `(P_time|None, S_time|None,
    P_prob|None, P_polarity|None)`."""
    pf = os.path.join(root, "runs", eid, "picks", f"{eid}_picks.csv")
    if not os.path.exists(pf):
        return None, None, None, None
    pk = pd.read_csv(pf)
    g = pk[pk.Station.astype(str) == str(station)]
    P = g[g.Phase == "P"]; S = g[g.Phase == "S"]
    pP = UTCDateTime(str(P.iloc[0].Time)) if len(P) else None
    pS = UTCDateTime(str(S.iloc[0].Time)) if len(S) else None
    prob = float(P.iloc[0].Probability) if len(P) else None
    pol = (float(P.iloc[0].Polarity) if (len(P) and pd.notna(P.iloc[0].Polarity)) else None)
    return pP, pS, prob, pol


def fig_picks(eid, station, batch_root=None, despike_root=None, comps=("Z", "N", "E"),
              pre_s=4.0, post_s=10.0, savepath=None):
    """Figure (1): PhaseNet+ picks + waveforms BEFORE vs AFTER despiking, for the glitch station.

    Left column = raw (PhaseNet+ pick on the glitch); right column = despiked (pick on the real
    arrival, with any recovered S). Rows are the 3 components. The **waveform** is read from each side's
    SAC (raw vs despiked data); the **pick markers** come from each side's `picks.csv` — the authoritative
    re-pick that HYPOINVERSE/SKHASH used — via `_station_picks` (the SAC `a`/`t0` headers are stale in the
    despike runs and must NOT be used). Each panel annotates the P probability and first-motion polarity,
    so the polarity flip and the prob change are visible."""
    import matplotlib.pyplot as plt
    import glob
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    despike_root = despike_root or os.path.join(batch_root, "despike")
    eid = str(eid)
    fig, axes = plt.subplots(len(comps), 2, figsize=(13, 2.1 * len(comps) + 0.8), dpi=120,
                             sharex="col", squeeze=False)
    for col, (root, tag) in enumerate([(batch_root, "BEFORE (raw)"), (despike_root, "AFTER (despiked)")]):
        wfdir = os.path.join(root, "runs", eid, "waveforms_100km", eid)
        pP, pS, prob, pol = _station_picks(root, eid, station)
        for row, comp in enumerate(comps):
            ax = axes[row][col]
            fs = sorted(glob.glob(os.path.join(wfdir, f"{eid}.*.{station}.*{comp}.sac")))
            if not fs:
                ax.text(0.5, 0.5, f"(no {comp})", ha="center", va="center", transform=ax.transAxes)
                continue
            tr = read(fs[0])[0]
            datum = pP or pS or tr.stats.starttime
            lo = (pP or pS or tr.stats.starttime) - pre_s
            hi = (pS or pP or tr.stats.starttime) + post_s
            w = tr.copy().detrend("demean").slice(lo, hi)
            t = w.times() + float(w.stats.starttime - datum)
            ax.plot(t, w.data.astype(float), "k", lw=0.5)
            if pP is not None:
                ax.axvline(float(pP - datum), color="tab:red", lw=1.3, label="P")
            if pS is not None:
                ax.axvline(float(pS - datum), color="tab:blue", lw=1.3, label="S")
            ax.set_ylabel(os.path.basename(fs[0]).split(".")[3]); ax.grid(alpha=0.3); ax.margins(x=0)
            if row == 0:
                ann = f"P prob {prob:.2f}" if prob is not None else "no P"
                if pol is not None:
                    ann += f"  pol {pol:+.2f}"
                ann += "  S ✓" if pS is not None else "  S —"
                ax.set_title(f"{tag}\n{ann}", fontsize=9)
                ax.legend(loc="upper right", fontsize=8)
        axes[-1][col].set_xlabel("Time from P pick (s)" if pP is not None else "Time from S pick (s)")
    fig.suptitle(f"{eid}  —  {station}   (P = red, S = blue; picks from picks.csv; raw counts)",
                 fontsize=11, y=1.0)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=160, bbox_inches="tight")
    return fig


def _read_cov(root, eid, velmodel="kim1983"):
    """Per-event location + covariance for HYPOINVERSE (`Ev<id>.prt`) and HypoSVI (`Ev<id>.svicov.csv`)
    under a batch `root` (the original `runs/kma_batch` or the despiked `.../despike`).

    Returns `{'hinv': dict|None, 'svi': dict|None}` where each dict has lat/lon/dep + the horizontal
    covariance `cov_ee/cov_en/cov_nn` (km²) and `cov_zz` (km²) — the inputs to `hyp_prt.error_ellipse`
    / `hyp_prt.sigma_depth_95`. NaN-safe (missing sidecar → None)."""
    from kma_absolute_location import hyp_prt
    out = {"hinv": None, "svi": None}
    prt = os.path.join(root, "runs", eid, "1.HypoInv", velmodel, f"Ev{eid}.prt")
    if os.path.exists(prt):
        P = hyp_prt.parse_prt(prt)
        if len(P):
            r = P.iloc[0]
            out["hinv"] = dict(lat=float(r.lat), lon=float(r.lon), dep=float(r.depth),
                               cov_ee=float(r.cov_ee), cov_en=float(r.cov_en),
                               cov_nn=float(r.cov_nn), cov_zz=float(r.cov_zz))
    sv = os.path.join(root, "runs", eid, "hyposvi_run", "1.HypoInv", velmodel, f"Ev{eid}.svicov.csv")
    svs = os.path.join(root, "runs", eid, "hyposvi_run", "1.HypoInv", velmodel, f"Ev{eid}.sum")
    if os.path.exists(sv):
        s = pd.read_csv(sv).iloc[0]
        lat = lon = dep = np.nan
        if os.path.exists(svs):
            from pipeline.core import sumio
            S = sumio.read_sum(svs)
            if len(S):
                lat, lon, dep = float(S.iloc[0].lat), float(S.iloc[0].lon), float(S.iloc[0].depth)
        out["svi"] = dict(lat=lat, lon=lon, dep=dep,
                          cov_ee=float(s.cov_ee), cov_en=float(s.cov_en),
                          cov_nn=float(s.cov_nn), cov_zz=float(s.cov_zz))
    return out


def fig_locations(cmp_row, batch_root=None, despike_root=None, velmodel="kim1983", savepath=None):
    """Figure (2): HYPOINVERSE & HypoSVI locations BEFORE vs AFTER despiking, for one event, with
    **95% error ellipses (map view)** and a **depth section with 95% depth error bars**.

    Left = map (longitude/latitude, equal-area aspect): KMA epicentre + HINV/SVI before (open) and after
    (filled), each with its oriented **95% joint horizontal error ellipse** (`hyp_prt.error_ellipse`,
    k=2.448) from the per-event `.prt`/`.svicov.csv` covariance; arrows go before→after. Right = E–W depth
    section (longitude vs depth): the same four solutions with **95% horizontal** (ERH) and **95% depth**
    (ERZ = 1.96·√cov_zz) error bars, plus the KMA depth reference. Covariance read live from each side's
    run, so the ellipses shrink/grow exactly as the despiked re-location changes the fit."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from kma_absolute_location import hyp_prt
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    despike_root = despike_root or os.path.join(batch_root, "despike")
    r = cmp_row
    eid = str(r["event_id"])
    cov_b = _read_cov(batch_root, eid, velmodel)
    cov_a = _read_cov(despike_root, eid, velmodel)
    kma_dep = pd.to_numeric(pd.Series([r.get("kma_dep")]), errors="coerce").iloc[0]
    lat0 = np.nanmean([r["svi_lat_before"], r["svi_lat_after"]])
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat0))

    # (method, when, covdict, colour, marker-fill)
    items = [("hinv", "before", cov_b["hinv"], "tab:green", False),
             ("hinv", "after", cov_a["hinv"], "tab:green", True),
             ("svi", "before", cov_b["svi"], "tab:purple", False),
             ("svi", "after", cov_a["svi"], "tab:purple", True)]

    fig, (axm, axd) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=120)

    # ---------- map panel: epicentres + 95% horizontal ellipses ----------
    for meth, when, c, col, filled in items:
        if c is None or not np.isfinite([c["lat"], c["lon"]]).all():
            continue
        lab = f"{ {'hinv':'HYPOINVERSE','svi':'HypoSVI'}[meth] } {when}"
        axm.scatter([c["lon"]], [c["lat"]], s=64, zorder=5, label=lab,
                    facecolor=(col if filled else "none"), edgecolor=col if not filled else "k",
                    linewidths=1.6 if not filled else 0.6)
        a, b, ang = hyp_prt.error_ellipse(c["cov_ee"], c["cov_en"], c["cov_nn"], 0.95)
        if np.isfinite([a, b, ang]).all():
            axm.add_patch(Ellipse((c["lon"], c["lat"]),
                                  width=2 * a / km_per_deg_lon, height=2 * b / km_per_deg_lat,
                                  angle=ang, fill=False, edgecolor=col, lw=1.1,
                                  ls=("-" if filled else "--"), alpha=0.9, zorder=4))
    # before->after arrows
    for meth, col in (("hinv", "tab:green"), ("svi", "tab:purple")):
        b, a = cov_b[meth], cov_a[meth]
        if b and a and np.isfinite([b["lat"], b["lon"], a["lat"], a["lon"]]).all():
            axm.annotate("", xy=(a["lon"], a["lat"]), xytext=(b["lon"], b["lat"]),
                         arrowprops=dict(arrowstyle="->", color=col, lw=1.2, alpha=0.7), zorder=3)
    kl = pd.to_numeric(pd.Series([r.get("kma_lat")]), errors="coerce").iloc[0]
    ko = pd.to_numeric(pd.Series([r.get("kma_lon")]), errors="coerce").iloc[0]
    if np.isfinite([kl, ko]).all():
        axm.scatter([ko], [kl], marker="*", s=240, color="gold", edgecolor="k", lw=0.6, zorder=6, label="KMA")
    axm.set_xlabel("Longitude (°E)"); axm.set_ylabel("Latitude (°N)")
    axm.set_aspect(1.0 / np.cos(np.radians(lat0)))
    axm.ticklabel_format(useOffset=False, style="plain")
    axm.set_title("Map view — 95% horizontal error ellipses\n(– – before, —— after)", fontsize=9)
    axm.grid(alpha=0.3); axm.legend(fontsize=7, loc="best")

    # ---------- depth section: longitude vs depth + 95% ERH / ERZ bars ----------
    for meth, when, c, col, filled in items:
        if c is None or not np.isfinite([c["lon"], c["dep"]]).all():
            continue
        zerr = hyp_prt.sigma_depth_95(c["cov_zz"])
        herr_km = hyp_prt.K_HORIZ_95_JOINT * np.sqrt(max(c["cov_ee"], 0.0))   # E–W 95% half-width (km)
        axd.errorbar([c["lon"]], [c["dep"]],
                     yerr=[[zerr], [zerr]] if np.isfinite(zerr) else None,
                     xerr=[[herr_km / km_per_deg_lon]] * 2 if np.isfinite(herr_km) else None,
                     fmt=("o" if filled else "o"), ms=7, color=col,
                     markerfacecolor=(col if filled else "none"),
                     ecolor=col, elinewidth=1.1, capsize=3, alpha=(1.0 if filled else 0.8),
                     label=f"{ {'hinv':'HINV','svi':'SVI'}[meth] } {when}", zorder=5)
    if np.isfinite(kma_dep):
        axd.axhline(kma_dep, color="k", ls=":", lw=1.1, label=f"KMA depth {kma_dep:.0f} km")
    axd.set_xlabel("Longitude (°E)"); axd.set_ylabel("Depth (km)")
    axd.ticklabel_format(useOffset=False, style="plain", axis="x")
    axd.invert_yaxis(); axd.grid(alpha=0.3)
    axd.set_title("E–W depth section — 95% ERH (horiz) / ERZ (depth) bars", fontsize=9)
    axd.legend(fontsize=7, loc="best")

    mag = pd.to_numeric(pd.Series([r.get("kma_mag")]), errors="coerce").iloc[0]
    fig.suptitle(f"{eid}   (ML {mag:.1f})   glitch station {r.get('glitch_station', '?')}   "
                 f"— locations before vs after despiking", fontsize=11)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=160, bbox_inches="tight")
    return fig


def fig_mechanisms(eid, before_mech, after_mech, despike_root=None, velmodel="kim1983", savepath=None):
    """Figure (3): SKHASH focal mechanism BEFORE vs AFTER despiking, for one event (two beachballs with
    their first-motion polarities). Returns `(fig, present)` — `present` is the subset of
    {'before','after'} that actually had a mechanism (an event can lose/gain a mechanism when the
    despiked pick adds/removes polarities). Reuses `focal_mechanism.plot_event_beachball`."""
    import matplotlib.pyplot as plt
    despike_root = despike_root or os.path.join(PROJECT_DIR, "runs", "kma_batch", "despike")
    eid = str(eid)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), dpi=120)
    present = []
    for ax, (mech, tag) in zip(axes, [(before_mech, "before"), (after_mech, "after")]):
        pol = os.path.join(despike_root, f"FM_{tag}", velmodel, "OUT", "out_polinfo.csv")
        if mech is not None and (mech.event_id.astype(str) == eid).any():
            try:
                fm.plot_event_beachball(eid, mech=mech, ax=ax, polinfo_path=pol)
                present.append(tag)
                t = ax.get_title()
                ax.set_title(f"[{tag.upper()}]  " + t, fontsize=8.5)
            except Exception as exc:                              # noqa: BLE001
                ax.text(0.5, 0.5, f"({tag}: plot failed)", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
        else:
            ax.text(0.5, 0.5, f"(no {tag} mechanism)", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.suptitle(f"{eid}  —  focal mechanism before vs after despiking", fontsize=11, y=1.06)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches="tight")
    return fig, present
