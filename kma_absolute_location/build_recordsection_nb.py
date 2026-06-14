"""Build `09_record_section.ipynb` — example of the hypocentral-distance record section.

Showcases `kma_absolute_location.recordsection.plot_record_section`, demonstrated on a shallow,
likely mining-induced event (the largest event of the §6 cluster in notebook 08). Loads existing
waveforms + picks only (no re-picking).
"""
import os

import nbformat as nbf

from kma_absolute_location import PROJECT_DIR

_DEFAULT_OUT = os.path.join(PROJECT_DIR, "notebooks")


def _cells():
    nb = nbf.v4.new_notebook()
    C = []
    def md(s): C.append(nbf.v4.new_markdown_cell(s))
    def co(s): C.append(nbf.v4.new_code_cell(s.replace("__PROJECT__", PROJECT_DIR)))

    md(r"""# Waveform record section with P/S picks — example

`kma_absolute_location.recordsection.plot_record_section(event_id)` draws a **hypocentral-distance-
sorted** vertical-component record section for one event, overlaying the **existing** P (red) / S
(blue) picks read from the SAC headers (`a` / `t0`, written by PhaseNet+). It **loads existing files
only** — no re-picking — from the Phase-B batch
(`runs/kma_batch/runs/<event_id>/waveforms_100km/…`).

`which` selects the locator whose **hypocentre is used for everything** — origin time, epicentre and
depth — so **KMA / HypoSVI / HYPOINVERSE** each give an internally consistent section: distances are
to that solution's epicentre and the time axis + picks are relative to that solution's origin (read
from its `.sum`). Moveout-line velocities default to the depth-averaged kim1983 model to the focal
depth (PocketQuake scheme).

```python
from kma_absolute_location.recordsection import plot_record_section
plot_record_section("<event_id>", which="svi")     # or "hinv", "kma"
```
Here we demonstrate it on a **shallow, likely mining-induced** event — the largest event of the
deep-dive cluster from notebook 08 (~37.19°N, 129.08°E, depth ≲ 1 km).""")

    co(r"""import os, sys
sys.path.insert(0, r"__PROJECT__")
import pandas as pd
from kma_absolute_location.recordsection import plot_record_section

PROJECT = r"__PROJECT__"
BATCH   = os.path.join(PROJECT, "runs", "kma_batch")
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_recordsection")
os.makedirs(FIGDIR, exist_ok=True)

# choose the largest-magnitude event in the shallow cluster box (~37.19 N, 129.08 E)
r = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
L = r[r.status == "located"].copy()
_n = lambda s: pd.to_numeric(s, errors="coerce")
box = L[_n(L.svi_lon).between(129.05, 129.11) & _n(L.svi_lat).between(37.16, 37.22)]
EID = box.loc[_n(box.kma_mag).idxmax(), "event_id"]
ev = box[box.event_id == EID].iloc[0]
print(f"example event {EID}: ML {ev.kma_mag} | HypoSVI {float(ev.svi_lat):.4f}N {float(ev.svi_lon):.4f}E "
      f"depth {float(ev.svi_dep):.2f} km | {int(float(ev.svi_num))} picks")""")

    md(r"""## 1. Record section (band-passed 2–15 Hz)

Traces are ordered by hypocentral distance; the existing picks fall on the real P/S arrivals and
track the moveout lines. A band-pass sharpens the onsets for these small, high-frequency events.""")
    co(r"""fig = plot_record_section(EID, which="svi", max_dist_km=80, bandpass=(2, 15),
                          savepath=os.path.join(FIGDIR, f"{EID}_bp.png"))
fig.show()""")

    md(r"""## 2. Same event on the HYPOINVERSE hypocentre

`which="hinv"` re-positions everything on the HYPOINVERSE solution (its origin, epicentre and depth).
The picks again sit on the moveout — confirming the section is consistent for *each* locator; the
slight differences from §1 reflect the small HypoSVI↔HYPOINVERSE origin/depth differences. (`which="kma"`
uses the catalog hypocentre — origin = the integer-second `event_id`, KMA epicentre, KMA/10-km depth.)""")
    co(r"""fig = plot_record_section(EID, which="hinv", max_dist_km=80, bandpass=(2, 15),
                          savepath=os.path.join(FIGDIR, f"{EID}_hinv.png"))
fig.show()""")

    md(r"""### Usage

`plot_record_section(event_id, which="svi"|"hinv"|"kma")` works for **any located event** — pass an
`event_id` (`YYYYmmddHHMMSS`, UTC) from `results_final.csv`. It reads only pre-existing waveforms and
picks, so it is a fast visual QC of the picks behind every relocation. Other options: `bandpass=(fmin,
fmax)`, `comp`, `pre_s`/`post_s`, `max_dist_km`, `max_stations`, `vp`/`vs` (override the model-derived
moveout velocities), `ax=` (embed in a larger panel). Returns the matplotlib `Figure` (saved to
`savepath` if given).""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "09_record_section.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the record-section example notebook.")
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    path = build(a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=1200)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
