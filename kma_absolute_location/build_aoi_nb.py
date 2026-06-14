"""Build `07_area_of_interest.ipynb` — showcase of `aoi.enlarge_aoi`.

A thin showcase: it imports the reusable `enlarge_aoi(region, methods=…, erh=…, erz=…)` function
and runs it on a few example boxes, demonstrating the method toggles and the ERH (horizontal
ellipse) / ERZ (depth error-bar) options. The function itself lives in `kma_absolute_location/aoi.py`.
"""
import os

import nbformat as nbf

from kma_absolute_location import PROJECT_DIR

_DEFAULT_OUT = os.path.join(PROJECT_DIR, "notebooks")
_DEFAULT_CATALOG = "/home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv"


def _cells(catalog: str):
    nb = nbf.v4.new_notebook()
    C = []
    def md(s): C.append(nbf.v4.new_markdown_cell(s))
    def co(s): C.append(nbf.v4.new_code_cell(s.replace("__PROJECT__", PROJECT_DIR).replace("__CATALOG__", catalog)))

    md(r"""# Enlarge an area of interest — KMA vs HYPOINVERSE vs HypoSVI with errors

Showcase of the reusable function **`kma_absolute_location.aoi.enlarge_aoi`**. Given a lon/lat box
it zooms in and compares the three locators:

- a **PyGMT map** of the epicentres (one marker per method) with optional oriented **95% horizontal
  error ellipses (ERH)** at exact scale — legible once zoomed (unlike the peninsula-wide view);
- optional **depth cross-sections** (lon–depth, lat–depth) with **95% depth error bars (ERZ)**.

```python
from kma_absolute_location.aoi import enlarge_aoi
enlarge_aoi([lon0, lon1, lat0, lat1], methods=("KMA","HYPOINVERSE","HypoSVI"),
            erh=True, erz=True, defaulted=DEFAULTED, title="…")
```
ERH = 95% joint horizontal ellipse (k=2.448); ERZ = 95% depth half-width (HYPOINVERSE `1.96·erz`,
HypoSVI `1.96·√cov_zz`); KMA has no published uncertainty. Per-event covariance is read on the fly
from each event's `.prt` / `.svicov.csv` sidecar — only for the events in the box.""")

    co(r"""import os, sys
sys.path.insert(0, r"__PROJECT__")
import pandas as pd
from obspy import UTCDateTime
from kma_absolute_location.aoi import enlarge_aoi

PROJECT = r"__PROJECT__"
CATALOG = r"__CATALOG__"
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_aoi")

# KMA depths originally blank (seeded 10 km) -> exclude from KMA (same key as the run: KST-9h).
_raw = pd.read_csv(CATALOG); _raw.columns = [c.strip().lower() for c in _raw.columns]
_raw = _raw.dropna(subset=["time", "latitude", "longitude"]).copy()
_raw["event_id"] = _raw["time"].map(lambda t: (UTCDateTime(str(t).replace(" ", "T")) - 9*3600).strftime("%Y%m%d%H%M%S"))
DEFAULTED = set(_raw.loc[pd.to_numeric(_raw["depth"], errors="coerce").isna(), "event_id"])
print(f"{len(DEFAULTED)} events have a blank/seeded KMA depth (excluded from KMA)")""")

    md(r"""## 1. Full demo — a small, legible sequence (≈37 events, ML≤4.1)

A compact 0.1°×0.1° box centred at **127.90°E, 36.90°N**. All three methods with ERH ellipses (map)
and ERZ depth bars (sections). At this zoom HypoSVI's **posterior** ellipses are visibly wider than
HYPOINVERSE's **formal** ones; KMA (green) has no uncertainty. The printed table gives the median
ERH/ERZ/RMS/GAP per method in the box. (This box is a good small test case — its mainshock is the
ML 4.1 event of 2022-10-28 UTC; the title below is a neutral coordinate label, not from the data.)""")
    co(r"""g = enlarge_aoi([127.85, 127.95, 36.85, 36.95], methods=("KMA", "HYPOINVERSE", "HypoSVI"),
                erh=True, erz=True, defaulted=DEFAULTED, title="AOI 127.90°E, 36.90°N",
                figdir=FIGDIR, tag="aoi1")""")

    md(r"""## 2. A denser box

The same call on a more populated box centred at **129.35°E, 36.08°N** (more events ⇒ denser
ellipses). The tool scales to any box; for crowded sequences pass a quality-filtered `results`
DataFrame or use a tighter box.""")
    co(r"""p = enlarge_aoi([129.30, 129.40, 36.02, 36.13], methods=("KMA", "HYPOINVERSE", "HypoSVI"),
                erh=True, erz=True, defaulted=DEFAULTED, title="AOI 129.35°E, 36.08°N",
                figdir=FIGDIR, tag="aoi2")""")

    md(r"""## 3. Option toggles — two methods, map-only (ERH, no depth sections)

`methods=` selects which locators to draw; `erh`/`erz` toggle the error overlays. Here: HYPOINVERSE
vs HypoSVI only, ellipses on the map, no depth sections.""")
    co(r"""h = enlarge_aoi([127.85, 127.95, 36.85, 36.95], methods=("HYPOINVERSE", "HypoSVI"),
                erh=True, erz=False, defaulted=DEFAULTED, title="AOI 127.90°E, 36.90°N — HINV vs HypoSVI",
                figdir=FIGDIR, tag="aoi1_hsvi")""")

    md(r"""### Notes

- `enlarge_aoi` returns `dict(n, events, stats, map_fig, sec_fig)` — `events` is the in-box
  DataFrame and `stats` the per-method median-uncertainty table, for further analysis.
- Reference epicentre for box membership is **HYPOINVERSE** (so the same events are compared across
  methods); each method is still plotted at its own location.
- For a quality-filtered view, pass `results=` a DataFrame already filtered to the well-determined
  subset (e.g. `results_good.csv` joined to `results_final.csv`).""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(catalog: str = _DEFAULT_CATALOG, out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells(catalog)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "07_area_of_interest.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the area-of-interest showcase notebook.")
    ap.add_argument("--catalog", default=_DEFAULT_CATALOG)
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    path = build(a.catalog, a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=1800)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
