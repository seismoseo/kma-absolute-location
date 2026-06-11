"""Phase B — absolute relocation of a whole KMA catalog, event by event (HYPOINVERSE + HypoSVI).

Each catalog event is located INDEPENDENTLY (events are scattered Korea-wide and cannot be one
cluster): per event we STP-download its in-radius stations, pick (PhaseNet+), and locate with both
HYPOINVERSE (Fortran) and HypoSVI (GPU), then append one row to a master results.csv. No relative
relocation. Per the agreed design there is NO strict station gate — every event the solvers can
attempt is located (HYPOINVERSE MIN=4 arrivals; HypoSVI >=2 obs), and poorly-located events are
filtered A POSTERIORI from results.csv using the recorded .sum quality (rms, erh, erz, gap, num).

  python -m pocketquake.catalog_batch CATALOG.csv --start 2010-01-01 --end 2024-12-31 \
      --velmodel kim1983 --output-root pipeline/runs/kma_batch [--from-index K] [--limit N]
      [--events ID,ID] [--radius-km 100] [--workers 1]

Throughput: the EikoNet loads ONCE and is reused across all events (make_locator/locate_batch).
STP download dominates wall-clock; for the full ~10k-event run, chunk the catalog across several
processes via disjoint --from-index/--limit ranges (results.csv resume makes this safe).

The wrapper `locate_catalog.sh` sources .env and runs this under the pq-gpu env (GPU HypoSVI).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback

import pandas as pd
from obspy import UTCDateTime

from kma_absolute_location import EQCYCLE_DIR, PROJECT_DIR

if EQCYCLE_DIR not in sys.path:
    sys.path.insert(0, EQCYCLE_DIR)

from pipeline import config                                  # noqa: E402
from pipeline.core import pipeline, hypoinverse, sumio, hyposvi_backend  # noqa: E402
from pipeline.clusters._base import stp_cluster              # noqa: E402
from pocketquake import stp_bridge                           # noqa: E402

# Master results schema (one row per attempted event).
RESULT_COLS = [
    "event_id", "status",
    "kma_lat", "kma_lon", "kma_dep", "kma_mag",
    "hinv_lat", "hinv_lon", "hinv_dep", "hinv_erh", "hinv_erz", "hinv_rms", "hinv_gap", "hinv_num", "hinv_qual",
    "svi_lat", "svi_lon", "svi_dep", "svi_erh", "svi_erz", "svi_rms", "svi_gap", "svi_num", "svi_qual",
    "dH_hinv_kma_km", "dZ_hinv_kma_km", "dH_hinv_svi_km", "dZ_hinv_svi_km",
]
_TERMINAL = {"located", "hinv_only", "svi_only", "no_location", "no_picks", "download_empty",
             "no_stations", "stage1_error", "error"}

# The KMA catalogue omits depth for some events (genuinely very shallow, or a depth KMA judged too
# unreliable to publish). Per the agreed convention these get a 10 km fixed trial depth. NOTE this
# is only a STARTING depth for the per-event pick window / SVGD box — HYPOINVERSE and HypoSVI both
# re-determine depth from the picks — but a wrong seed can still bias under-constrained events, so
# the count of defaulted events is logged.
DEFAULT_DEPTH_KM = 10.0


# --------------------------------------------------------------------- catalog
def load_kma_catalog(path, start=None, end=None, kst_offset_hours=9):
    """KMA catalog (index,time,latitude,longitude,depth,magnitude) -> tidy DataFrame
    [event_id, origin(UTCDateTime), lat, lon, depth, mag], filtered to [start,end].

    The KMA catalog `time` is **KST** (verified: it lists the Gwangyang M2.2 at 2021-08-28
    07:03, whose true UTC origin is 2021-08-27 22:03 — exactly 9 h earlier). So origin_utc =
    catalog_kst - kst_offset_hours, and event_id is the UTC origin string (matching the eq-cycle
    waveforms_100km/<event_id> dir scheme). [start,end] filter on the catalog's own KST date."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=["time", "latitude", "longitude"]).copy()
    df["kst"] = df["time"].map(lambda t: UTCDateTime(str(t).replace(" ", "T")))
    if start:
        df = df[df["kst"] >= UTCDateTime(start)]
    if end:
        df = df[df["kst"] <= UTCDateTime(end) + 86399.999]      # inclusive end-of-day (KST)
    df["origin"] = df["kst"].map(lambda k: k - kst_offset_hours * 3600)
    df = df.sort_values("origin").reset_index(drop=True)
    depth = pd.to_numeric(df["depth"], errors="coerce")
    n_def = int(depth.isna().sum())
    if n_def:
        print(f"[catalog_batch] {n_def}/{len(df)} events have no catalog depth "
              f"-> using {DEFAULT_DEPTH_KM} km trial depth (re-determined by the locators).")
    out = pd.DataFrame({
        "event_id": df["origin"].map(lambda o: o.strftime("%Y%m%d%H%M%S")),
        "origin": df["origin"],
        "lat": df["latitude"].astype(float),
        "lon": df["longitude"].astype(float),
        "depth": depth.fillna(DEFAULT_DEPTH_KM).astype(float),
        "mag": pd.to_numeric(df["magnitude"], errors="coerce"),
    })
    return out.drop_duplicates("event_id").reset_index(drop=True)


# --------------------------------------------------------------------- per-event config
def _write_event_catalog(src_root, ev, kst_offset_hours=9):
    """Write the one-event KST catalog the eq-cycle/stp_bridge expect (they convert back to UTC)."""
    kst = ev["origin"] + kst_offset_hours * 3600
    os.makedirs(os.path.join(src_root, "event_catalog"), exist_ok=True)
    path = os.path.join(src_root, "event_catalog", "event_catalog.csv")
    pd.DataFrame([dict(
        Year=kst.year, Month=kst.month, Day=kst.day, Hour=kst.hour, Minute=kst.minute,
        Second=kst.second, Latitude=ev["lat"], Longitude=ev["lon"],
        Magnitude=ev["mag"] if pd.notna(ev["mag"]) else 0.0, Depth=ev["depth"],
    )]).to_csv(path, index=False)
    return path


def event_cfg(batch_root, station_table_dir, ev, velmodel="kim1983", radius_km=100.0, box_deg=0.3):
    """Build a one-event STP ClusterConfig (no scaffold/registration needed — constructed directly).

    src_root  = <batch_root>/ev/<event_id>   (per-event STP tree + one-event catalog)
    output_root = <batch_root>/runs/<event_id>   (HYPOINVERSE .sum etc.)
    The shared STP station table is symlinked in so it's fetched once for the whole catalog."""
    eid = ev["event_id"]
    src_root = os.path.join(batch_root, "ev", eid)
    os.makedirs(os.path.join(src_root, "stp_download"), exist_ok=True)
    # share the station roster (fetched once) via a symlink
    st_link = os.path.join(src_root, "station_table")
    if not os.path.exists(st_link):
        os.symlink(os.path.abspath(station_table_dir), st_link)
    _write_event_catalog(src_root, ev)
    lat, lon = ev["lat"], ev["lon"]
    cfg = stp_cluster(
        name=f"kmaev_{eid}", region=f"Ev{eid}", src_root=src_root,
        epicenter=(lat, lon),
        region_bounds=(lat - box_deg, lat + box_deg, lon - box_deg, lon + box_deg),
        station_masters=("KS_station.csv", "KG_station.csv"),
    )
    cfg = config.tune(cfg, output_root=os.path.join(batch_root, "runs", eid),
                      radius_km=radius_km, picker_weights="phasenet_plus",
                      hyposvi_velmodel=velmodel, hyposvi_device="auto")
    return cfg


# --------------------------------------------------------------------- stages
def stage1_hinv(cfg, velmodel):
    """STP-download + gather + PhaseNet+ pick + HYPOINVERSE for one event. Returns n_located."""
    stp_bridge.download_events_via_stp(cfg, networks=("KS", "KG"))
    pipeline.run_cluster(cfg, stage_from="stations", through="hypoinverse",
                         velmodels=(velmodel,), arc_velmodel=velmodel, device="cpu", verbose=False)
    return _sum_count(config.sum_file(cfg, velmodel))


def stage2_svi(loc, cfg, velmodel, box_deg=0.3):
    """HypoSVI on the SAME picks (shared EikoNet locator). Returns n_located."""
    svi_root = os.path.join(cfg.output_root, "hyposvi_run")
    os.makedirs(svi_root, exist_ok=True)
    cfg_svi = config.tune(cfg, output_root=svi_root, loc_backend="hyposvi")
    wf_link = config.waveforms_dir(cfg_svi)
    if not os.path.exists(wf_link):
        os.symlink(os.path.abspath(config.waveforms_dir(cfg)), wf_link)
    stations = hyposvi_backend._stations_df(cfg_svi)
    evts, _ = hyposvi_backend._events_dict(cfg_svi)
    if not evts:
        return 0
    hyposvi_backend.set_region_box(loc, cfg_svi.region_bounds,
                                   margin=float(getattr(cfg_svi, "hyposvi_box_margin_deg", 0.15)),
                                   zmax=float(getattr(cfg_svi, "hyposvi_depth_max_km", 25.0)))
    scratch = os.path.join(config.hyp_dir(cfg_svi), "_hyposvi")
    results = hyposvi_backend.locate_batch(loc, evts, stations, scratch)
    hyposvi_backend._write_sum(cfg_svi, velmodel, results, stations)
    return _sum_count(config.sum_file(cfg_svi, velmodel))


# --------------------------------------------------------------------- aggregation
def _sum_count(path):
    return len(sumio.read_sum(path)) if os.path.exists(path) else 0


def _cart_km(lat0, lon0, lat, lon):
    from obspy.geodetics import gps2dist_azimuth
    return gps2dist_azimuth(lat0, lon0, lat, lon)[0] / 1000.0


def aggregate_row(cfg, ev, velmodel):
    """Read both .sum (first/only row) and build the master result row + status."""
    hinv = sumio.read_sum(config.sum_file(cfg, velmodel))
    svi_path = config.sum_file(config.tune(cfg, output_root=os.path.join(cfg.output_root, "hyposvi_run")), velmodel)
    svi = sumio.read_sum(svi_path)
    row = {c: "" for c in RESULT_COLS}
    row.update(event_id=ev["event_id"], kma_lat=ev["lat"], kma_lon=ev["lon"],
               kma_dep=ev["depth"], kma_mag=ev["mag"])
    h = hinv.iloc[0] if len(hinv) else None
    s = svi.iloc[0] if len(svi) else None
    if h is not None:
        row.update(hinv_lat=round(h.lat, 4), hinv_lon=round(h.lon, 4), hinv_dep=round(h.depth, 2),
                   hinv_erh=h.erh, hinv_erz=h.erz, hinv_rms=h.rms, hinv_gap=h.gap,
                   hinv_num=int(h.num), hinv_qual=h.qual,
                   dH_hinv_kma_km=round(_cart_km(ev["lat"], ev["lon"], h.lat, h.lon), 3),
                   dZ_hinv_kma_km=round(abs(h.depth - ev["depth"]), 3))
    if s is not None:
        row.update(svi_lat=round(s.lat, 4), svi_lon=round(s.lon, 4), svi_dep=round(s.depth, 2),
                   svi_erh=s.erh, svi_erz=s.erz, svi_rms=s.rms, svi_gap=s.gap,
                   svi_num=int(s.num), svi_qual=s.qual)
    if h is not None and s is not None:
        row.update(dH_hinv_svi_km=round(_cart_km(h.lat, h.lon, s.lat, s.lon), 3),
                   dZ_hinv_svi_km=round(abs(h.depth - s.depth), 3))
    row["status"] = ("located" if (h is not None and s is not None) else
                     "hinv_only" if h is not None else
                     "svi_only" if s is not None else "no_location")
    return row


# --------------------------------------------------------------------- resume / io
def _load_done(results_csv):
    if not os.path.exists(results_csv):
        return {}
    df = pd.read_csv(results_csv, dtype={"event_id": str})
    return dict(zip(df["event_id"], df["status"])) if len(df) else {}


def _append_row(results_csv, row):
    new = not os.path.exists(results_csv)
    with open(results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------- driver
def run(catalog, start, end, velmodel="kim1983", batch_root=None, radius_km=100.0,
        from_index=0, limit=None, events=None, box_deg=0.3):
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    os.makedirs(batch_root, exist_ok=True)
    results_csv = os.path.join(batch_root, "results.csv")

    cat = load_kma_catalog(catalog, start, end)
    if events:
        cat = cat[cat["event_id"].isin(set(events))].reset_index(drop=True)
    cat = cat.iloc[from_index: (from_index + limit) if limit else None].reset_index(drop=True)
    print(f"[catalog_batch] {len(cat)} events in scope ({start}..{end}); results -> {results_csv}")

    # shared STP station roster (fetched once for the whole catalog)
    station_table_dir = os.path.join(batch_root, "station_table")
    if not os.path.exists(os.path.join(station_table_dir, "KS_station.csv")):
        print("[catalog_batch] fetching shared STP station roster (once) ...")
        class _S:  # tiny stand-in carrying src_root for fetch_stp_station_table
            src_root = batch_root
        stp_bridge.fetch_stp_station_table(_S, networks=("KS", "KG"))

    done = _load_done(results_csv)
    print(f"[catalog_batch] resume: {sum(v in _TERMINAL for v in done.values())} events already terminal")

    # load the EikoNet ONCE and reuse across every event (the throughput key)
    loc = None

    n_ok = n_skip = n_err = 0
    for _, ev in cat.iterrows():
        eid = ev["event_id"]
        if done.get(eid) in _TERMINAL:
            n_skip += 1
            continue
        try:
            cfg = event_cfg(batch_root, station_table_dir, ev, velmodel=velmodel,
                            radius_km=radius_km, box_deg=box_deg)
            try:
                stage1_hinv(cfg, velmodel)              # STP download + gather + pick + HYPOINVERSE
            except Exception as exc:                    # noqa: BLE001
                # download / picking / HYPOINVERSE failed. The common benign case is an event with
                # no stations within radius (North Korea / far offshore) — record it as such, not
                # as a hard error, so it isn't confused with a real failure.
                msg = str(exc)
                status = ("no_stations" if "no stations within" in msg or "0 waveforms gathered" in msg
                          else "stage1_error")
                if status == "stage1_error":
                    traceback.print_exc()
                row = {c: "" for c in RESULT_COLS}
                row.update(event_id=eid, status=status, kma_lat=ev["lat"], kma_lon=ev["lon"],
                           kma_dep=ev["depth"], kma_mag=ev["mag"])
                n_err += 1
                _append_row(results_csv, row)
                print(f"  [{eid}] status={status}  (ok={n_ok} skip={n_skip} err={n_err})", flush=True)
                continue
            # HypoSVI failure must NOT discard the HYPOINVERSE result: catch it and still
            # aggregate (aggregate_row degrades to hinv_only when the SVI .sum is absent).
            if loc is None:
                loc = hyposvi_backend.make_locator(config.tune(cfg, loc_backend="hyposvi"))
            try:
                stage2_svi(loc, cfg, velmodel, box_deg=box_deg)
            except Exception:                           # noqa: BLE001
                traceback.print_exc()
            row = aggregate_row(cfg, ev, velmodel)
            n_ok += 1
        except Exception:                               # noqa: BLE001 — unexpected (event_cfg etc.)
            traceback.print_exc()
            row = {c: "" for c in RESULT_COLS}
            row.update(event_id=eid, status="error", kma_lat=ev["lat"], kma_lon=ev["lon"],
                       kma_dep=ev["depth"], kma_mag=ev["mag"])
            n_err += 1
        _append_row(results_csv, row)
        print(f"  [{eid}] status={row['status']}  "
              f"(ok={n_ok} skip={n_skip} err={n_err})", flush=True)
    print(f"\n[catalog_batch] done: {n_ok} located, {n_skip} skipped(resume), {n_err} errors -> {results_csv}")
    return results_csv


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase B: absolute relocation of a KMA catalog (HYPOINVERSE + HypoSVI).")
    ap.add_argument("catalog", help="KMA catalog CSV (index,time(UTC),latitude,longitude,depth,magnitude)")
    ap.add_argument("--start", default="2010-01-01", help="UTC start date (inclusive)")
    ap.add_argument("--end", default="2024-12-31", help="UTC end date (inclusive)")
    ap.add_argument("--velmodel", default="kim1983", choices=("kim1983", "kim2011"))
    ap.add_argument("--output-root", default=None, help="batch root (default pipeline/runs/kma_batch)")
    ap.add_argument("--radius-km", type=float, default=100.0, help="per-event station radius (km)")
    ap.add_argument("--box-deg", type=float, default=0.3, help="HypoSVI SVGD box half-width around each event (deg)")
    ap.add_argument("--from-index", type=int, default=0, help="start at catalog index K (for chunked runs)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N events (for chunked runs)")
    ap.add_argument("--events", default=None, help="comma-separated event_ids (UTC YYYYmmddHHMMSS) to (re)run")
    args = ap.parse_args(argv)
    run(args.catalog, args.start, args.end, velmodel=args.velmodel, batch_root=args.output_root,
        radius_km=args.radius_km, from_index=args.from_index, limit=args.limit,
        events=args.events.split(",") if args.events else None, box_deg=args.box_deg)


if __name__ == "__main__":
    main()
