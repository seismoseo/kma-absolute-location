"""Focal mechanisms for the KMA absolute-location catalog via SKHASH (first-motion + S/P ratio).

PhaseNet+ already wrote a first-motion `Polarity` for every P pick (and an `Amplitude` for S/P
ratios) into `runs/kma_batch/runs/<eid>/picks/<eid>_picks.csv`. This module **aggregates all located
events into one SKHASH run**: it builds SKHASH's five inputs from the HypoSVI catalog
(`results_final.csv`) + the per-event picks + the per-event SAC station coordinates, runs SKHASH
(which ray-traces takeoff angles from the velocity model and computes azimuths from station
geometry), and writes one tidy `runs/kma_batch/focal_mechanisms.csv`.

It mirrors PocketQuake's `pipeline/core/focal_mechanism.py` (reusing its `_pre_p_noise` SNR window and
the same input formats/gates) but reads the KMA **per-event** batch layout instead of a cluster `cfg`.

Two knobs the catalog needs and PocketQuake's driver does not expose:
  - **`dang`** — SKHASH mechanism grid spacing (deg). Default **2°** here (finer than SKHASH's 5°).
  - shallow-event rescue — SKHASH hard-grades `takeoff_gap > 60°` to **D** (hardcoded), so shallow
    events with superb azimuthal coverage are *present but stamped D*. `select_mechanisms` rescues
    them on the raw columns (azimuthal_gap / num_p_pol / prob_mech / plane uncertainty), ignoring
    takeoff_gap. `max_pgap` is kept at its ceiling (90) so those events are still inverted, not skipped.

Gates (same as PocketQuake): drop a P polarity if pick `Probability < min_pick_prob` (SKHASH itself
drops `|p_polarity| < min_polarity_weight`); feed an S/P ratio only if both P and S SNR ≥ `sp_min_snr`
against a pre-P noise window.

SKHASH is an EXTERNAL tool — `SKHASH_DIR` (from PocketQuake's `.env`, sourced by the `.sh` wrapper).
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from obspy import read

from kma_absolute_location import PROJECT_DIR

_SAC_NULL = -12340.0          # SAC unset sentinel is -12345; treat anything below as "missing"
_CHAN_PRIO = {"HH": 0, "EL": 1, "EH": 1, "HG": 2, "HN": 2}   # prefer broadband velocity (HH)
_KIM1983_P = [(0.0, 5.98), (15.0, 6.38), (32.0, 7.95)]       # (depth_km, Vp) for SKHASH ray tracing

_OUT_COLS = ["event_id", "strike", "dip", "rake", "quality", "fault_plane_uncertainty",
             "aux_plane_uncertainty", "num_p_pol", "num_sp_ratios", "azimuthal_gap", "takeoff_gap",
             "polarity_misfit", "prob_mech", "sta_distribution_ratio", "sp_misfit", "mult_solution_flag"]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _skhash_dir():
    """SKHASH checkout path (env first, then pipeline.config), or None."""
    d = os.environ.get("SKHASH_DIR")
    if not d:
        try:
            from pipeline import config
            d = config.SKHASH_DIR
        except Exception:                                            # noqa: BLE001
            d = None
    return d


def _eid_to_time(eid):
    """UTC `event_id` (YYYYmmddHHMMSS) -> 'YYYY-MM-DD HH:MM:SS.000' for the SKHASH catalog."""
    e = str(eid)
    return f"{e[:4]}-{e[4:6]}-{e[6:8]} {e[8:10]}:{e[10:12]}:{e[12:14]}.000"


def faulting_type(rake):
    """Coarse faulting style from the rake (deg): 'normal' / 'reverse' / 'strike-slip'."""
    r = float(rake)
    while r > 180:
        r -= 360
    while r < -180:
        r += 360
    if 45 <= r <= 135:
        return "reverse"
    if -135 <= r <= -45:
        return "normal"
    return "strike-slip"


def build_station_table(events, batch_root):
    """Union `{(net, sta): (lat, lon, elev_m, Zchan)}` from the per-event SAC headers.

    One header read per station (best vertical channel by `_CHAN_PRIO`); elevation in metres, the unit
    SKHASH's station reader expects (`functions/in_sta.py`)."""
    seen = {}                                          # (net,sta) -> (lat, lon, elev_m, chan, prio)
    for eid in events:
        wfdir = os.path.join(batch_root, "runs", str(eid), "waveforms_100km", str(eid))
        for f in glob.glob(os.path.join(wfdir, "*Z.sac")):
            parts = os.path.basename(f).split(".")     # <eid>.<NET>.<STA>.<CHAN>.sac
            if len(parts) < 5:
                continue
            net, sta, chan = parts[1], parts[2], parts[3]
            prio = _CHAN_PRIO.get(chan[:2], 9)
            key = (net, sta)
            if key in seen and seen[key][4] <= prio:
                continue
            try:
                s = read(f, headonly=True)[0].stats.sac
                lat, lon = float(s.stla), float(s.stlo)
                elev = float(getattr(s, "stel", 0.0))
                if not np.isfinite(elev) or elev <= _SAC_NULL:
                    elev = 0.0
            except Exception:                          # noqa: BLE001
                continue
            seen[key] = (lat, lon, elev, chan, prio)
    return {k: (v[0], v[1], v[2], v[3]) for k, v in seen.items()}


def build_skhash_inputs(df, in_dir, batch_root, which="svi", velmodel="kim1983",
                        min_pick_prob=0.5, min_polarity_weight=0.3, use_sp_ratio=True, sp_min_snr=3.0,
                        workers=24):
    """Write SKHASH's five inputs into `in_dir` for the located events in `df`.

    Returns a dict of file paths + the `cuspid -> event_id` map + polarity/ratio counts. The integer
    `cuspid` (row index) is SKHASH's `event_id`; we map it back to the real UTC `event_id` afterwards.

    The per-event pass (pick read, station-coord read, S/P SNR noise read) is **I/O latency-bound**, so
    it runs over a thread pool; station coordinates are read once per station (shared, locked) inside
    the same pass — no separate full-catalogue scan."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pipeline.core.focal_mechanism import _pre_p_noise   # reuse the exact SNR window

    os.makedirs(in_dir, exist_ok=True)
    latc, lonc, depc = f"{which}_lat", f"{which}_lon", f"{which}_dep"
    df = df.reset_index(drop=True).copy()
    df["cuspid"] = np.arange(len(df), dtype=int)
    cusp2eid = dict(zip(df.cuspid.tolist(), df.event_id.astype(str).tolist()))

    # ---- catalog (SKHASH catfile) ----
    erh = _num(df.get(f"{which}_erh", pd.Series(index=df.index, dtype=float)))
    erz = _num(df.get(f"{which}_erz", pd.Series(index=df.index, dtype=float)))
    cat = pd.DataFrame(dict(
        time=[_eid_to_time(e) for e in df.event_id],
        latitude=_num(df[latc]), longitude=_num(df[lonc]), depth=_num(df[depc]),
        horz_uncert_km=erh.fillna(0.5).clip(lower=0.1),
        vert_uncert_km=erz.fillna(1.0).clip(lower=0.1),
        mag=_num(df.get("kma_mag", 0.0)).fillna(0.0),
        event_id=df.cuspid.astype(int)))
    catfile = os.path.join(in_dir, "eq_catalog.csv")
    cat.to_csv(catfile, index=False)

    # ---- per-event polarity + SNR-gated S/P ratio (threaded; coords read once per station) ----
    stations, slock = {}, threading.Lock()

    def _coord(net, sta, wfdir, eid):
        """(lat, lon, elev_m, Zchan) for a station, read once from any SAC header (cached, locked)."""
        key = (net, sta)
        with slock:
            if key in stations:
                return stations[key]
        best = None
        for f in glob.glob(os.path.join(wfdir, f"{eid}.{net}.{sta}.*Z.sac")):
            chan = os.path.basename(f).split(".")[3]
            prio = _CHAN_PRIO.get(chan[:2], 9)
            if best is None or prio < best[0]:
                best = (prio, f, chan)
        if best is None:
            return None
        try:
            s = read(best[1], headonly=True)[0].stats.sac
            elev = float(getattr(s, "stel", 0.0))
            coord = (float(s.stla), float(s.stlo),
                     0.0 if (not np.isfinite(elev) or elev <= _SAC_NULL) else elev, best[2])
        except Exception:                                              # noqa: BLE001
            return None
        with slock:
            return stations.setdefault(key, coord)

    def _do_event(item):
        cusp, eid = item
        pf = os.path.join(batch_root, "runs", eid, "picks", f"{eid}_picks.csv")
        if not os.path.exists(pf):
            return ("nopick", [], [], 0, 0)
        pk = pd.read_csv(pf)
        if "Polarity" not in pk.columns:
            raise ValueError(f"{pf} has no Polarity column — need a phasenet_plus picking run.")
        wfdir = os.path.join(batch_root, "runs", eid, "waveforms_100km", eid)
        pol_l, amp_l, n_lp, n_ls = [], [], 0, 0
        for (net, sta), g in pk.groupby(["Network", "Station"]):
            coord = _coord(str(net), str(sta), wfdir, eid)
            if coord is None:
                continue
            chan = coord[3]
            P, S = g[g.Phase == "P"], g[g.Phase == "S"]
            if not len(P):
                continue
            prow = P.iloc[0]
            if float(prow.Probability) < min_pick_prob:                     # (Q1) pick-prob gate
                n_lp += 1
            else:
                pol = 0.0 if pd.isna(prow.Polarity) else float(prow.Polarity)
                pol_l.append(dict(event_id=int(cusp), station=sta, network=net,
                                  location="--", channel=chan, p_polarity=round(pol, 3)))
            if use_sp_ratio and len(S):                                     # (Q2) S/P SNR gate
                pamp, samp = float(prow.Amplitude), float(S.iloc[0].Amplitude)
                if pamp > 0 and samp > 0:
                    noise = _pre_p_noise(wfdir, eid, net, sta, chan[:2], prow.Time)
                    if noise > 0 and min(pamp, samp) / noise >= sp_min_snr:
                        amp_l.append(dict(event_id=int(cusp), station=sta, network=net,
                                          location="--", channel=chan, sp_ratio=round(samp / pamp, 5)))
                    else:
                        n_ls += 1
        return ("ok", pol_l, amp_l, n_lp, n_ls)

    pol_rows, amp_rows = [], []
    n_lowprob = n_lowsnr = n_nopicks = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tag, pol_l, amp_l, n_lp, n_ls in ex.map(_do_event, list(cusp2eid.items())):
            if tag == "nopick":
                n_nopicks += 1
                continue
            pol_rows.extend(pol_l); amp_rows.extend(amp_l)
            n_lowprob += n_lp; n_lowsnr += n_ls
    st_used = stations

    polfile = os.path.join(in_dir, "pol.csv")
    pd.DataFrame(pol_rows, columns=["event_id", "station", "network", "location", "channel",
                                    "p_polarity"]).to_csv(polfile, index=False)
    ampfile = os.path.join(in_dir, "amp.csv")
    pd.DataFrame(amp_rows, columns=["event_id", "station", "network", "location", "channel",
                                    "sp_ratio"]).to_csv(ampfile, index=False)
    stfile = os.path.join(in_dir, "stations.csv")
    pd.DataFrame([dict(network=net, station=sta, location="--", channel=chan,
                       latitude=lat, longitude=lon, elevation=elev)
                  for (net, sta), (lat, lon, elev, chan) in sorted(st_used.items())]
                 ).to_csv(stfile, index=False)
    vmfile = os.path.join(in_dir, f"{velmodel}.txt")
    with open(vmfile, "w") as f:
        f.write("# Depth (km), Vp (km/s)\n")
        for d, v in _KIM1983_P:
            f.write(f"{d}, {v}\n")

    return dict(catfile=catfile, polfile=polfile, ampfile=ampfile, stfile=stfile, vmfile=vmfile,
                cusp2eid=cusp2eid, n_pol=len(pol_rows), n_amp=len(amp_rows),
                n_lowprob=n_lowprob, n_lowsnr=n_lowsnr, n_nopicks=n_nopicks)


def write_control_file(fm_dir, paths, out_dir, dang=2, nmc=30, npolmin=8, min_polarity_weight=0.3,
                       max_agap=180, max_pgap=90, delmax_km=120.0, num_cpus=1, use_sp_ratio=True):
    """Write the SKHASH control file (absolute paths). `dang`/`nmc` are exposed here (not by
    PocketQuake's driver); `max_pgap=90` is the ceiling so shallow events are inverted, not skipped."""
    params = {
        "input_format": "skhash", "catfile": paths["catfile"], "fpfile": paths["polfile"],
        "stfile": paths["stfile"], "vmodel_paths": paths["vmfile"],
        "outfile1": os.path.join(out_dir, "out.csv"),
        "outfile_pol_info": os.path.join(out_dir, "out_polinfo.csv"),
        "outfolder_plots": out_dir,
        "dang": dang, "nmc": nmc, "npolmin": npolmin, "min_polarity_weight": min_polarity_weight,
        "max_agap": max_agap, "max_pgap": max_pgap, "delmax": delmax_km, "num_cpus": num_cpus,
    }
    if use_sp_ratio and paths.get("ampfile") and paths.get("n_amp", 1):
        params["ampfile"] = paths["ampfile"]
    ctl = os.path.join(fm_dir, "control_file.txt")
    with open(ctl, "w") as f:
        for k, v in params.items():
            f.write(f"${k}\n{v}\n\n")
    return ctl


def run_skhash(ctl, out_csv):
    """Run SKHASH on the control file; raise (with stdout/stderr tail) if it produced no output."""
    sk = _skhash_dir()
    if not sk:
        raise RuntimeError("Focal mechanisms need SKHASH_DIR — set it in PocketQuake's .env "
                           "(the .sh wrapper sources it). See README.")
    proc = subprocess.run([sys.executable, os.path.join(sk, "SKHASH.py"), ctl],
                          cwd=sk, text=True, capture_output=True)
    if not os.path.exists(out_csv):
        print("---- SKHASH stdout (tail) ----\n", proc.stdout[-3000:])
        print("---- SKHASH stderr (tail) ----\n", proc.stderr[-2000:])
        raise RuntimeError("SKHASH produced no output file (out.csv)")
    return proc


def run_focal_mechanisms(batch_root=None, which="svi", velmodel="kim1983", dang=2, nmc=30,
                         npolmin=8, min_polarity_weight=0.3, min_pick_prob=0.5, use_sp_ratio=True,
                         sp_min_snr=3.0, max_agap=180, max_pgap=90, delmax_km=120.0, num_cpus=None,
                         workers=24, limit=None, force=False):
    """End-to-end: build SKHASH inputs from the located catalog, run SKHASH, write a tidy
    `focal_mechanisms.csv` (one row per inverted event, real `event_id` + HypoSVI coords + mag).

    Cached: returns the existing `focal_mechanisms.csv` unless `force=True`. `limit` runs a subset."""
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    out_path = os.path.join(batch_root, "focal_mechanisms.csv")
    if os.path.exists(out_path) and not force:
        return pd.read_csv(out_path, dtype={"event_id": str})

    if num_cpus is None:
        # SKHASH spawns `num_cpus` processes (multiprocessing.Pool); each holds the FULL polarity/ratio
        # set + the `dang` grid (~29 GB/process for the full catalogue at dang=2). Cap hard so the pool
        # fits in RAM (8 procs ≈ 237 GB was near OOM on a 251 GB box; 62 would need ~1.8 TB).
        num_cpus = max(1, min(4, (os.cpu_count() or 4) - 2))
    res = pd.read_csv(os.path.join(batch_root, "results_final.csv"), dtype={"event_id": str})
    loc = res[res.status == "located"].copy()
    loc = loc[np.isfinite(_num(loc[f"{which}_lat"])) & np.isfinite(_num(loc[f"{which}_dep"]))]
    if limit:
        loc = loc.head(int(limit))
    print(f"[focal_mechanism] {len(loc)} located events -> SKHASH ({which}, dang={dang}, nmc={nmc})")

    fm_dir = os.path.join(batch_root, "3.FocalMech", velmodel)
    in_dir, out_dir = os.path.join(fm_dir, "IN"), os.path.join(fm_dir, "OUT")
    os.makedirs(out_dir, exist_ok=True)
    paths = build_skhash_inputs(loc, in_dir, batch_root, which=which, velmodel=velmodel,
                                min_pick_prob=min_pick_prob, min_polarity_weight=min_polarity_weight,
                                use_sp_ratio=use_sp_ratio, sp_min_snr=sp_min_snr, workers=workers)
    print(f"[focal_mechanism] inputs: {paths['n_pol']} polarities, {paths['n_amp']} S/P ratios "
          f"(dropped {paths['n_lowprob']} low-prob pol, {paths['n_lowsnr']} low-SNR ratios, "
          f"{paths['n_nopicks']} events w/o picks)")
    paths["n_amp"] = paths["n_amp"]
    ctl = write_control_file(fm_dir, paths, out_dir, dang=dang, nmc=nmc, npolmin=npolmin,
                             min_polarity_weight=min_polarity_weight, max_agap=max_agap,
                             max_pgap=max_pgap, delmax_km=delmax_km, num_cpus=num_cpus,
                             use_sp_ratio=use_sp_ratio and paths["n_amp"] > 0)
    out_csv = os.path.join(out_dir, "out.csv")
    run_skhash(ctl, out_csv)

    # SKHASH writes one row per *candidate* mechanism; an ambiguous event (mult_solution_flag) gets
    # several. Keep the preferred (max prob_mech) per event and record how many solutions it had.
    mech = pd.read_csv(out_csv)
    cusp2eid = paths["cusp2eid"]
    mech["cuspid"] = mech["event_id"].astype(int)
    nsol = mech.groupby("cuspid").size().rename("n_solutions")
    sortcol = "prob_mech" if "prob_mech" in mech.columns else "cuspid"
    mech = (mech.sort_values(sortcol, ascending=False)
                .drop_duplicates("cuspid", keep="first")
                .merge(nsol, on="cuspid", how="left")
                .sort_values("cuspid").reset_index(drop=True))
    mech["event_id"] = mech["cuspid"].map(lambda c: cusp2eid.get(int(c), str(c)))
    keep_cols = ["svi_lat", "svi_lon", "svi_dep", "hinv_dep", "kma_dep", "kma_mag"]
    mech = mech.merge(res[["event_id"] + [c for c in keep_cols if c in res.columns]],
                      on="event_id", how="left")
    if "rake" in mech.columns:
        mech["faulting"] = mech["rake"].map(faulting_type)
    mech.to_csv(out_path, index=False)
    brk = mech["quality"].value_counts().reindex(list("ABCD")).fillna(0).astype(int).to_dict() \
        if "quality" in mech.columns else {}
    print(f"[focal_mechanism] {len(mech)} mechanisms; quality {brk} -> {out_path}")
    return pd.read_csv(out_path, dtype={"event_id": str})


def plot_event_beachball(event_id, batch_root=None, velmodel="kim1983", mech=None, ax=None,
                         polinfo_path=None):
    """obspy beachball for one event + per-station first-motion polarities (▲ red = up / ▼ blue =
    down) projected onto the lower hemisphere — reads `focal_mechanisms.csv` + `OUT/out_polinfo.csv`
    (override the latter with `polinfo_path`, e.g. a stable snapshot of a live run).
    Standalone analogue of `pipeline.viz.plot_custom_beachball` (no `cfg`)."""
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach
    from pipeline.viz import _lower_hemisphere_xy

    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    if mech is None:
        mech = pd.read_csv(os.path.join(batch_root, "focal_mechanisms.csv"), dtype={"event_id": str})
    row = mech[mech.event_id.astype(str) == str(event_id)]
    if row.empty:
        raise ValueError(f"no mechanism for event {event_id}")
    r = row.iloc[0]
    strike, dip, rake = float(r.strike), float(r.dip), float(r.rake)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5.9), dpi=120)
    ax.add_collection(beach((strike, dip, rake), xy=(0, 0), width=2.0, facecolor="0.85",
                            edgecolor="k", linewidth=1.2, alpha=0.95, zorder=2))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.6, zorder=3)

    pol_path = polinfo_path or os.path.join(batch_root, "3.FocalMech", velmodel, "OUT", "out_polinfo.csv")
    if os.path.exists(pol_path) and "cuspid" in r.index:
        try:                                                 # tolerate a live/partial out_polinfo.csv
            pol = pd.read_csv(pol_path, on_bad_lines="skip")
            pol = pol[pol.event_id.astype(int) == int(r.cuspid)]
            # out_polinfo lists each station twice: once for its P polarity, once (p_polarity=NaN) for
            # its S/P ratio. Keep only real polarity rows, else the NaN S/P rows plot as spurious ▼.
            pol = pol[_num(pol.p_polarity).notna()]
        except Exception:                                    # noqa: BLE001
            pol = pd.DataFrame()
        if len(pol):
            x, y = _lower_hemisphere_xy(pol.azimuth.to_numpy(), pol.takeoff.to_numpy())
            up = (_num(pol.p_polarity) > 0).to_numpy()
            ax.scatter(x[up], y[up], marker="^", s=42, c="tab:red", edgecolor="k", lw=0.4,
                       zorder=5, label="up (+)")
            ax.scatter(x[~up], y[~up], marker="v", s=42, c="tab:blue", edgecolor="k", lw=0.4,
                       zorder=5, label="down (−)")
            ax.legend(loc="lower right", fontsize=7, framealpha=0.6)
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.set_axis_off()
    dep = _num(pd.Series([r.get("svi_dep", np.nan)])).iloc[0]
    ax.set_title(f"{event_id}  (ML {r.get('magnitude', '?')})  —  Q{r.get('quality', '?')}\n"
                 f"{strike:.0f}/{dip:.0f}/{rake:.0f}  {r.get('faulting', '')}  •  depth {dep:.1f} km\n"
                 f"npol {int(r.num_p_pol)}  •  az-gap {float(r.azimuthal_gap):.0f}°  •  "
                 f"takeoff-gap {float(r.takeoff_gap):.0f}°", fontsize=8.5)
    return ax.figure


def assemble_mechanisms(batch_root=None, which="svi", velmodel="kim1983", out_csv=None, write=True):
    """Build the tidy `focal_mechanisms.csv` from a SKHASH `out.csv` — works on a **partial /
    in-progress** run too. Reconstructs cuspid→event_id from results_final (the same located-event
    selection the run used), dedupes to the preferred (max prob_mech) mechanism per event with an
    `n_solutions` count, and merges HypoSVI coords + magnitude. `out_csv` may be a snapshot copy."""
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    out_csv = out_csv or os.path.join(batch_root, "3.FocalMech", velmodel, "OUT", "out.csv")
    res = pd.read_csv(os.path.join(batch_root, "results_final.csv"), dtype={"event_id": str})
    loc = res[res.status == "located"].copy()
    loc = loc[np.isfinite(_num(loc[f"{which}_lat"])) & np.isfinite(_num(loc[f"{which}_dep"]))].reset_index(drop=True)
    cusp2eid = {i: e for i, e in enumerate(loc.event_id.astype(str))}
    mech = pd.read_csv(out_csv, on_bad_lines="skip")          # tolerate a truncated last line
    mech["cuspid"] = mech["event_id"].astype(int)
    nsol = mech.groupby("cuspid").size().rename("n_solutions")
    sortcol = "prob_mech" if "prob_mech" in mech.columns else "cuspid"
    mech = (mech.sort_values(sortcol, ascending=False).drop_duplicates("cuspid", keep="first")
                .merge(nsol, on="cuspid", how="left").sort_values("cuspid").reset_index(drop=True))
    mech["event_id"] = mech["cuspid"].map(lambda c: cusp2eid.get(int(c), str(c)))
    keep_cols = ["svi_lat", "svi_lon", "svi_dep", "hinv_dep", "kma_dep", "kma_mag"]
    mech = mech.merge(res[["event_id"] + [c for c in keep_cols if c in res.columns]],
                      on="event_id", how="left")
    if "rake" in mech.columns:
        mech["faulting"] = mech["rake"].map(faulting_type)
    if write:
        mech.to_csv(os.path.join(batch_root, "focal_mechanisms.csv"), index=False)
    return mech


def select_mechanisms(mech, az_gap_max=90, npol_min=8, prob_min=60, var_max=35, misfit_max=20,
                      stdr_min=40, quality_keep=("A", "B"), exclude_multi=True,
                      ignore_takeoff_gap=True):
    """Flag the well-constrained mechanisms — SKHASH A/B, plus a principled **re-grade**.

    SKHASH's D lumps two very different populations: events that are D *only* because of the geometric
    `takeoff_gap > 60°` hard-gate yet **fit their polarities well** (low `polarity_misfit`), and events
    that are genuinely D because the double-couple **does not fit** the first motions (high misfit — e.g.
    very shallow events whose rays all graze the focal-sphere equator). A plain azimuthal-coverage
    rescue wrongly admits the latter.

    So the re-grade reproduces SKHASH's own **B-grade soft criteria** — mechanism probability
    (`prob_mech` ≥ `prob_min` %), fault-plane uncertainty (≤ `var_max`°), **polarity misfit**
    (`polarity_misfit` ≤ `misfit_max` %, SKHASH's `mfrac` — the fit term), and station distribution
    (`sta_distribution_ratio` ≥ `stdr_min` %) — together with adequate azimuthal coverage
    (`azimuthal_gap` ≤ `az_gap_max`) and polarity count (`num_p_pol` ≥ `npol_min`), while relaxing
    **only** the `takeoff_gap` hard-gate (`ignore_takeoff_gap`). Defaults mirror SKHASH's B grade.

    With `exclude_multi`, drop multi-solution (ambiguous) events. Adds `selected` + `select_reason`
    (`"AB"` = SKHASH A/B, `"regraded"` = recovered by the takeoff-gap-agnostic re-grade)."""
    m = mech.copy()
    q = m["quality"].astype(str) if "quality" in m else pd.Series("", index=m.index)
    ab = q.isin(list(quality_keep))
    regrade = ((_num(m.get("prob_mech")) >= prob_min)
               & (_num(m.get("fault_plane_uncertainty")) <= var_max)
               & (_num(m.get("polarity_misfit")) <= misfit_max)        # the polarity-fit gate
               & (_num(m.get("sta_distribution_ratio")) >= stdr_min)
               & (_num(m.get("azimuthal_gap")) <= az_gap_max)
               & (_num(m.get("num_p_pol")) >= npol_min))
    if not ignore_takeoff_gap:
        regrade &= (_num(m.get("takeoff_gap")) <= 60)
    regrade = regrade.fillna(False)
    ok = ab | regrade
    if exclude_multi and "mult_solution_flag" in m:
        ok &= ~(m["mult_solution_flag"].astype(str).str.lower() == "true")
    m["selected"] = ok
    m["select_reason"] = np.where(ok & ab, "AB", np.where(ok & regrade, "regraded", ""))
    return m
