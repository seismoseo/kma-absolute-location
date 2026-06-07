"""Phase A — absolute-location methods test on ONE cluster: HYPOINVERSE vs HypoSVI vs KMA.

Runs the PocketQuake chain only as far as the absolute-location stage (no relative/HypoDD
relocation), with BOTH locators on the SAME PhaseNet+ picks, then builds + executes a 3-way
comparison notebook.

Steps (each idempotent / resumable):
  A1  scaffold the cluster + STP-download waveforms      (orchestrate, skip_pipeline)
  A2  gather -> pick (PhaseNet+) -> HYPOINVERSE           (run_cluster through 'hypoinverse')
  A3  HypoSVI on the SAME picks (GPU), sibling output_root
  A4  build + execute 04_loc_compare_<cluster>.ipynb

  python -m pocketquake.locate_compare CATALOG.csv SLUG [--velmodel kim1983] [--picker phasenet_plus]
                                       [--epi LAT,LON] [--bounds LAT0,LAT1,LON0,LON1]
                                       [--skip-download] [--stage A1|A2|A3|A4|all] [--no-exec]

The wrapper `locate_compare.sh` sources .env, sets POCKETQUAKE_PYTHON (pq-gpu), and calls this.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pandas as pd

from kma_absolute_location import EQCYCLE_DIR

if EQCYCLE_DIR not in sys.path:
    sys.path.insert(0, EQCYCLE_DIR)

from pipeline import config                       # noqa: E402
from pipeline.core import pipeline, hypoinverse   # noqa: E402

SVI_SUBDIR = "hyposvi_run"        # sibling output_root for the HypoSVI run on the same picks


# --------------------------------------------------------------------- helpers
def derive_epi_bounds(catalog_csv: str, pad: float = 0.2):
    """Centroid epicenter + padded bbox from a KST KMA-format catalog (same rule as pocketquake.sh)."""
    d = pd.read_csv(catalog_csv)
    d.columns = [c.strip() for c in d.columns]
    epi = (round(float(d.Latitude.mean()), 3), round(float(d.Longitude.mean()), 3))
    bounds = (round(float(d.Latitude.min()) - pad, 3), round(float(d.Latitude.max()) + pad, 3),
              round(float(d.Longitude.min()) - pad, 3), round(float(d.Longitude.max()) + pad, 3))
    return epi, bounds


def _execute_notebook(path: str, timeout: int = 1800) -> None:
    subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    f"--ExecutePreprocessor.timeout={timeout}", path], check=True)


# --------------------------------------------------------------------- A1
def a1_scaffold_download(catalog_csv, cluster, epi, bounds, picker, skip_download):
    """Scaffold the STP cluster + download waveforms (no relocation, no notebook)."""
    from pocketquake.orchestrate import orchestrate
    print(f"\n=== A1: scaffold + STP download ({cluster}) ===")
    orchestrate(catalog_csv=catalog_csv, cluster=cluster, epicenter=epi, region_bounds=bounds,
                picker=picker, wf_backend="stp", loc_backend="hypoinverse",
                reloc_backend="hypodd", skip_download=skip_download, skip_pipeline=True,
                run_focal_mechanism=False)


# --------------------------------------------------------------------- A2
def a2_hypoinverse(cluster, velmodel, picker):
    """Gather -> PhaseNet+ pick -> HYPOINVERSE, stopping at the hypoinverse stage."""
    print(f"\n=== A2: gather -> pick ({picker}) -> HYPOINVERSE [{velmodel}] ===")
    cfg = config.load_cluster(cluster)
    cfg = config.tune(cfg, picker_weights=picker)       # scaffolded default is 'stead'
    pipeline.run_cluster(cfg, stage_from="stations", through="hypoinverse",
                         velmodels=(velmodel,), arc_velmodel=velmodel, device="cpu")
    sum_path = config.sum_file(cfg, velmodel)
    print(f"    HYPOINVERSE .sum -> {sum_path}")
    return cfg


# --------------------------------------------------------------------- A3
def a3_hyposvi(cluster, velmodel, svi_subdir=SVI_SUBDIR):
    """Run HypoSVI on the SAME picks (symlinked waveforms) into a sibling output_root (GPU)."""
    print(f"\n=== A3: HypoSVI on the same picks [{velmodel}] (GPU if available) ===")
    cfg = config.load_cluster(cluster)
    svi_root = os.path.join(cfg.output_root, svi_subdir)
    os.makedirs(svi_root, exist_ok=True)
    # Absolute-only: HypoSVI never rewrites SAC origin headers, so a symlink to the already-
    # picked waveforms is safe (and avoids a multi-GB copy). Both locators read the same SAC
    # a/t0 headers -> identical picks.
    wf_link = config.waveforms_dir(config.tune(cfg, output_root=svi_root))
    if not os.path.exists(wf_link):
        os.symlink(os.path.abspath(config.waveforms_dir(cfg)), wf_link)
    cfg_svi = config.tune(cfg, output_root=svi_root, loc_backend="hyposvi",
                          hyposvi_velmodel=velmodel, hyposvi_device="auto")
    hypoinverse.run_hypoinverse(cfg_svi, velmodels=[velmodel])
    sum_path = config.sum_file(cfg_svi, velmodel)
    print(f"    HypoSVI .sum -> {sum_path}")
    return cfg_svi


# --------------------------------------------------------------------- A4
def a4_compare(cluster, velmodel, svi_subdir=SVI_SUBDIR, execute=True):
    """Build + execute the 3-way comparison notebook."""
    print(f"\n=== A4: build 3-way comparison notebook ===")
    from kma_absolute_location import build_loc_compare_nb
    nb = build_loc_compare_nb.build(cluster, velmodel=velmodel, svi_subdir=svi_subdir)
    if execute:
        print(f"    executing {os.path.basename(nb)} ...")
        _execute_notebook(nb)
    print(f"    notebook -> {nb}")
    return nb


# --------------------------------------------------------------------- driver
def run(catalog_csv, cluster, velmodel="kim1983", picker="phasenet_plus",
        epi=None, bounds=None, skip_download=False, stage="all", execute=True):
    if epi is None or bounds is None:
        de, db = derive_epi_bounds(catalog_csv)
        epi = epi or de
        bounds = bounds or db
    print(f"[locate_compare] {cluster}: epi={epi} bounds={bounds} velmodel={velmodel} picker={picker}")
    do = (lambda s: stage in ("all", s))
    if do("A1"):
        a1_scaffold_download(catalog_csv, cluster, epi, bounds, picker, skip_download)
    if do("A2"):
        a2_hypoinverse(cluster, velmodel, picker)
    if do("A3"):
        a3_hyposvi(cluster, velmodel)
    if do("A4"):
        a4_compare(cluster, velmodel, execute=execute)
    print("\n[locate_compare] done.")


def _pair(s, n, name):
    vals = [v.strip() for v in s.split(",") if v.strip()]
    if len(vals) != n:
        raise argparse.ArgumentTypeError(f"{name} must be {n} comma-separated floats, got {s!r}")
    return tuple(float(v) for v in vals)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase A: HYPOINVERSE vs HypoSVI vs KMA on one cluster.")
    ap.add_argument("catalog", help="Event catalog CSV (KST: Year,Month,Day,Hour,Minute,Second,Latitude,Longitude,Magnitude,Depth)")
    ap.add_argument("cluster", help="Cluster slug (must NOT collide with an existing cluster)")
    ap.add_argument("--velmodel", default="kim1983", choices=("kim1983", "kim2011"),
                    help="Crustal model; HypoSVI uses the bundled EikoNet of the same name (default kim1983)")
    ap.add_argument("--picker", default="phasenet_plus", choices=("stead", "phasenet_plus"))
    ap.add_argument("--epi", default=None, type=lambda s: _pair(s, 2, "--epi"),
                    help="Override epicenter 'lat,lon' (default: catalog centroid)")
    ap.add_argument("--bounds", default=None, type=lambda s: _pair(s, 4, "--bounds"),
                    help="Override region bounds 'lat0,lat1,lon0,lon1' (default: catalog bbox + 0.2deg)")
    ap.add_argument("--skip-download", action="store_true", help="Skip A1 STP download (already on disk)")
    ap.add_argument("--stage", default="all", choices=("all", "A1", "A2", "A3", "A4"),
                    help="Run a single step (for debugging/resume); default all")
    ap.add_argument("--no-exec", action="store_true", help="Build but do not execute the A4 notebook")
    args = ap.parse_args(argv)
    run(args.catalog, args.cluster, velmodel=args.velmodel, picker=args.picker,
        epi=args.epi, bounds=args.bounds, skip_download=args.skip_download,
        stage=args.stage, execute=not args.no_exec)


if __name__ == "__main__":
    main()
