"""Build `10_focal_mechanisms.ipynb` — SKHASH focal mechanisms for the HypoSVI catalogue.

Computes double-couple mechanisms from the PhaseNet+ first-motion polarities (+ SNR-gated S/P
ratios) with SKHASH over all located events, selects the well-constrained ones (SKHASH A/B **or**
superb azimuthal coverage — the shallow-event rescue), and plots them as beachballs on the peninsula.

The heavy SKHASH run is cached to `runs/kma_batch/focal_mechanisms.csv`; the notebook loads it (it
re-runs SKHASH only if that file is missing). Knobs (`DANG`, selection thresholds) live at the top.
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

    md(r"""# Focal mechanisms of the HypoSVI catalogue (PhaseNet+ polarities → SKHASH)

PhaseNet+ wrote a first-motion **polarity** for every P pick; SKHASH inverts those (plus SNR-gated
**S/P amplitude ratios**) for a double-couple **focal mechanism** per event. We run SKHASH over all
located events (HypoSVI hypocentres — their depth drives the ray-traced **takeoff angles**, their
epicentre the **azimuths**), keep the well-constrained mechanisms, and plot them as beachballs.

**Selection — re-grade, relaxing only the takeoff-gap penalty.** SKHASH's **D** mixes two very
different populations: events that are D *only* because of the geometric `takeoff_gap > 60°` hard-gate
yet **fit their first motions well** (low `polarity_misfit`), and events that are genuinely D because
the double-couple **does not fit** the polarities (high misfit — typically very shallow events whose
rays all graze the focal-sphere equator, so the mechanism is intrinsically ill-constrained). A naive
"rescue by azimuthal coverage" wrongly keeps the latter. We instead **re-grade**: keep SKHASH A/B,
plus events that meet SKHASH's own **B-grade fit criteria** — `prob_mech`, fault-plane uncertainty,
**`polarity_misfit`**, station distribution — together with azimuthal coverage and polarity count,
relaxing **only** the `takeoff_gap` gate (`max_pgap` stays at its 90° ceiling so they are still
inverted, not skipped). Multi-solution (ambiguous) events are excluded.

**Grid search:** `DANG = 2°` (finer than SKHASH's 5° default). S/P ratios are fed only where both P
and S SNR ≥ `SP_MIN_SNR`.""")

    # ------------------------------------------------------------------ §0 setup + params
    co(r"""import os, sys
sys.path.insert(0, r"__PROJECT__")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pygmt
from IPython.display import display
from kma_absolute_location.focal_mechanism import (run_focal_mechanisms, select_mechanisms,
                                                   plot_event_beachball, faulting_type)

PROJECT = r"__PROJECT__"
BATCH   = os.path.join(PROJECT, "runs", "kma_batch")
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_focalmech")
os.makedirs(FIGDIR, exist_ok=True)

HELVETICA = "/home/msseo/Downloads/Helvetica/helvetica.ttf"
def use_helvetica():
    try:
        import matplotlib as mpl, matplotlib.font_manager as fm
        if os.path.isfile(HELVETICA):
            fm.fontManager.addfont(HELVETICA)
            mpl.rcParams["font.family"] = [fm.FontProperties(fname=HELVETICA).get_name(), "DejaVu Sans"]
    except Exception:
        pass
use_helvetica()
pygmt.config(FONT_TITLE="11p,Helvetica-Bold", FONT_LABEL="9p", FONT_ANNOT_PRIMARY="7p",
             MAP_FRAME_TYPE="plain", FORMAT_GEO_MAP="ddd.xF")
def _num(s): return pd.to_numeric(s, errors="coerce")
SHOW_W = 3000

# ---- inversion parameters (SKHASH) ----
WHICH   = "svi"          # locations feeding SKHASH: "svi" (HypoSVI) | "hinv"
DANG    = 2              # mechanism grid spacing (deg). SKHASH default 5; finer = more accurate/slower
# ---- selection: SKHASH A/B + a re-grade that relaxes ONLY the takeoff-gap hard-gate but enforces
#      SKHASH's B-grade FIT criteria (thresholds mirror SKHASH's B grade) ----
AZGAP_MAX  = 90          # max azimuthal gap (deg)
NPOL_MIN   = 8           # min P polarities
PROB_MIN   = 60          # min mechanism probability (%)          — SKHASH B
VAR_MAX    = 35          # max fault-plane uncertainty (deg)       — SKHASH B
MISFIT_MAX = 20          # max polarity misfit (%)  <- the fit gate  — SKHASH B (mfrac)
STDR_MIN   = 40          # min station-distribution ratio (%)      — SKHASH B""")

    # ------------------------------------------------------------------ §1 run / load
    md(r"""## 1. Compute (or load) the mechanisms

`run_focal_mechanisms` builds SKHASH's inputs from the per-event PhaseNet+ picks + HypoSVI catalogue,
runs SKHASH, and caches `focal_mechanisms.csv` (one preferred mechanism per event). It loads the cache
if present — set `force=True` to recompute. The quality breakdown shows how many events SKHASH grades
A/B/C/D (most are C/D, dominated by the takeoff-gap gate — see §2).""")
    co(r"""mech = run_focal_mechanisms(batch_root=BATCH, which=WHICH, dang=DANG)   # cached
print(f"events with a mechanism: {len(mech)}")
brk = mech["quality"].value_counts().reindex(list("ABCD")).fillna(0).astype(int)
print("SKHASH quality:", brk.to_dict())
print(f"multi-solution (ambiguous): {int((mech['mult_solution_flag'].astype(str).str.lower()=='true').sum())}")
display(mech[["event_id","strike","dip","rake","faulting","quality","num_p_pol",
             "azimuthal_gap","takeoff_gap","prob_mech","svi_dep","kma_mag"]].head(8))""")

    # ------------------------------------------------------------------ §2 selection + shallow rescue
    md(r"""## 2. Select the well-constrained set — re-grade, not a naive azimuth rescue

`select_mechanisms` keeps SKHASH **A/B**, plus a **re-grade**: events meeting SKHASH's B-grade *fit*
criteria — `prob_mech ≥ PROB_MIN`, fault-plane uncertainty `≤ VAR_MAX`, **`polarity_misfit ≤
MISFIT_MAX`** (the fit term), station distribution `≥ STDR_MIN` — with azimuthal coverage
(`azimuthal_gap ≤ AZGAP_MAX`) and `num_p_pol ≥ NPOL_MIN`, **relaxing only the `takeoff_gap` gate**.

The **left** panel is the point: the `polarity_misfit` gate (dashed) cleanly separates the re-graded
events we **keep** (green, well-fit) from the D events we **reject** (red, poor fit) — the latter are
genuinely bad mechanisms (e.g. very shallow events with grazing-ray geometry), not victims of the
takeoff-gap penalty. The **right** panel shows the kept re-graded events are mostly the
`takeoff_gap > 60°` population — D for *geometry*, not for fit.""")
    co(r"""sel = select_mechanisms(mech, az_gap_max=AZGAP_MAX, npol_min=NPOL_MIN, prob_min=PROB_MIN,
                        var_max=VAR_MAX, misfit_max=MISFIT_MAX, stdr_min=STDR_MIN)
S = sel[sel.selected].copy()
n_ab = int((S.select_reason == "AB").sum()); n_re = int((S.select_reason == "regraded").sum())
print(f"selected: {len(S)}  =  {n_ab} SKHASH A/B  +  {n_re} re-graded (D by takeoff-gap, well-fit)")
reg  = S[S.select_reason == "regraded"]
rejD = sel[(sel.quality == "D") & (~sel.selected)]                 # D events we reject (poor fit)
print(f"re-graded with takeoff_gap > 60: {int((_num(reg.takeoff_gap) > 60).sum())}/{len(reg)} "
      f"(geometric reason for D) | median polarity_misfit: re-graded "
      f"{float(_num(reg.polarity_misfit).median()):.0f}% vs rejected-D {float(_num(rejD.polarity_misfit).median()):.0f}%")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), dpi=120)
ax[0].hist(_num(rejD.polarity_misfit).dropna(), bins=25, color="tab:red", alpha=0.55,
           label=f"rejected D (n={len(rejD)})")
ax[0].hist(_num(reg.polarity_misfit).dropna(), bins=25, color="tab:green", alpha=0.85,
           label=f"re-graded, kept (n={len(reg)})")
ax[0].axvline(MISFIT_MAX, color="k", ls="--", lw=1); ax[0].set_xlabel("Polarity misfit (%)")
ax[0].set_ylabel("Events"); ax[0].set_title("Fit gate separates kept vs rejected D"); ax[0].legend(fontsize=7)
ax[1].hist(_num(reg.takeoff_gap).dropna(), bins=20, color="tab:orange", edgecolor="k", lw=0.4)
ax[1].axvline(60, color="k", ls="--", lw=1); ax[1].set_xlabel("Takeoff gap (deg)")
ax[1].set_ylabel("Re-graded events"); ax[1].set_title("Re-graded: takeoff gap (D for geometry, not fit)")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "01_qc_regrade.png"), dpi=200); plt.show()""")

    # ------------------------------------------------------------------ §3 beachball map
    md(r"""## 3. Beachball map

Selected mechanisms over the peninsula. **Left:** beachballs coloured by **depth** (sized by
magnitude), light-grey dots = all located epicentres for context. **Right:** the same beachballs
coloured by **faulting style** (normal / strike-slip / reverse) from the rake.""")
    co(r"""# spec for pygmt meca (aki convention): longitude, latitude, depth, strike, dip, rake, magnitude
spec = pd.DataFrame(dict(
    longitude=_num(S.svi_lon), latitude=_num(S.svi_lat), depth=_num(S.svi_dep),
    strike=_num(S.strike), dip=_num(S.dip), rake=_num(S.rake),
    magnitude=_num(S.kma_mag).fillna(2.0).clip(lower=1.0))).dropna()
allloc = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
allloc = allloc[allloc.status == "located"]

REGION = [max(124.0, float(_num(S.svi_lon).min()) - 0.4), min(132.0, float(_num(S.svi_lon).max()) + 0.4),
          max(33.0,  float(_num(S.svi_lat).min()) - 0.3), min(40.0,  float(_num(S.svi_lat).max()) + 0.3)]
PW, GAP = 9.0, 1.4
SCALE = "0.30c"          # M5 beachball diameter; size ∝ magnitude

fig = pygmt.Figure()
# --- panel (a): colour by depth ---
fig.basemap(region=REGION, projection=f"M{PW}c", frame=["WSne+tMechanisms by depth", "xa1f0.5", "ya1f0.5"])
fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
fig.plot(x=_num(allloc.svi_lon), y=_num(allloc.svi_lat), style="c0.03c", fill="gray80", transparency=55)
pygmt.makecpt(cmap="viridis", series=[0, 20], reverse=True)
fig.meca(spec=spec, scale=SCALE, convention="aki", cmap=True, L="0.25p,black")
fig.colorbar(position="JBC+w7c/0.3c+h+o0c/1.0c", frame=['xaf+l"Depth (km)"'], cmap=True)

# --- panel (b): colour by faulting style ---
fig.shift_origin(xshift=f"{PW+GAP}c")
fig.basemap(region=REGION, projection=f"M{PW}c", frame=["wSnE+tMechanisms by style", "xa1f0.5", "ya1f0.5"])
fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
fig.plot(x=_num(allloc.svi_lon), y=_num(allloc.svi_lat), style="c0.03c", fill="gray80", transparency=55)
_STYLE_COL = {"normal": "30/120/200", "strike-slip": "60/170/90", "reverse": "200/70/60"}
spec_f = spec.assign(faulting=_num(S.rake).reindex(spec.index).map(faulting_type))
for ft, col in _STYLE_COL.items():
    sub = spec_f[spec_f.faulting == ft].drop(columns="faulting")
    if len(sub):
        fig.meca(spec=sub, scale=SCALE, convention="aki", compressionfill=col, L="0.25p,black")
# manual legend
for i, (ft, col) in enumerate(_STYLE_COL.items()):
    fig.plot(x=[REGION[0] + 0.15], y=[REGION[3] - 0.25 - i * 0.28], style="c0.18c", fill=col,
             pen="0.4p,black", no_clip=True)
    fig.text(x=[REGION[0] + 0.30], y=[REGION[3] - 0.25 - i * 0.28], text=ft, justify="ML",
             font="8p,Helvetica", no_clip=True)
fig.savefig(os.path.join(FIGDIR, "02_beachball_map.png"), dpi=250)
print(f"{len(spec)} beachballs plotted")
fig.show(width=SHOW_W)""")

    # ------------------------------------------------------------------ §4 example detail beachballs
    md(r"""## 4. Example beachballs with first-motion polarities

`plot_event_beachball` overlays the per-station first motions (▲ red = up / ▼ blue = down) on the
focal sphere (lower hemisphere), read from SKHASH's `out_polinfo.csv` (azimuth + ray-traced takeoff
angle per station). **Left:** a shallow event (a re-graded one when available); **Right:** the best-fit
(highest `prob_mech`) event. Both are chosen from events that have per-station polarity data on disk,
so the overlay renders — on the complete run every event has it, so the intended shallow/best are
shown; on a partial run only a subset do. (For a good mechanism the up/down motions separate cleanly
across the nodal planes — a visual read of the `polarity_misfit` the §2 gate uses.)""")
    co(r"""# snapshot out_polinfo.csv ONCE (the live run rewrites it), then choose examples that HAVE
# per-station polarity info so the ▲/▼ overlay renders (every event has it on the complete run).
polinfo_live = os.path.join(BATCH, "3.FocalMech", "kim1983", "OUT", "out_polinfo.csv")
polinfo = os.path.join(FIGDIR, "_polinfo_snapshot.csv")
if os.path.exists(polinfo_live):
    pd.read_csv(polinfo_live, on_bad_lines="skip").to_csv(polinfo, index=False)
have = (set(pd.read_csv(polinfo, on_bad_lines="skip").event_id.astype(int).unique())
        if os.path.exists(polinfo) else set())
cand = S[S.cuspid.isin(have)] if have else S
cand = cand if len(cand) else S
resc_c = cand[cand.select_reason == "regraded"]
shallow_eid = str((resc_c if len(resc_c) else cand).sort_values("svi_dep").iloc[0].event_id)
pool = cand[cand.event_id != shallow_eid]
best_eid = str((pool if len(pool) else cand).sort_values("prob_mech", ascending=False).iloc[0].event_id)
print(f"examples (with polarity info): shallow={shallow_eid}  best={best_eid}  "
      f"[{len(have)} events carry polarity info; {int(S.cuspid.isin(have).sum())} of them selected]")

fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), dpi=120)
plot_event_beachball(shallow_eid, batch_root=BATCH, mech=mech, ax=ax[0], polinfo_path=polinfo)
plot_event_beachball(best_eid, batch_root=BATCH, mech=mech, ax=ax[1], polinfo_path=polinfo)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "03_example_beachballs.png"), dpi=200); plt.show()""")

    # ------------------------------------------------------------------ §5 summary
    md(r"""## 5. Summary

- **Inputs (all pre-existing):** PhaseNet+ `Polarity` + `Amplitude` per pick
  (`runs/<eid>/picks/<eid>_picks.csv`), HypoSVI hypocentres (`results_final.csv`), station
  coordinates from the SAC headers. No re-picking.
- **SKHASH** ray-traces takeoff angles from the kim1983 model and inverts polarities + SNR-gated S/P
  ratios; `DANG=2°` grid. Output cached to `focal_mechanisms.csv` (one preferred mechanism per event;
  multi-solution events flagged).
- **Selection re-grades, relaxing only the takeoff-gap penalty.** SKHASH's hardcoded `takeoff_gap >
  60° → D` gate is purely geometric, so D mixes well-fit mechanisms (D for geometry) with genuinely
  poor ones (D for fit). The re-grade keeps **A/B** plus events meeting SKHASH's own **B-grade fit
  criteria** (`prob_mech`, plane uncertainty, **`polarity_misfit`**, station distribution) + azimuthal
  coverage + polarity count, ignoring only `takeoff_gap`. This recovers well-constrained
  geometry-limited events while **rejecting** poorly-fit ones — e.g. very shallow events whose grazing
  rays sample only the focal-sphere equator (high misfit). The §2 figure shows the `polarity_misfit`
  gate separating the kept re-graded events from the rejected D events.
- **Caveats.** Mechanisms are only as good as the polarities and the 1-D takeoff model; depth (hence
  takeoff angles) is the dominant uncertainty for shallow events. S/P ratios enter only above the SNR
  gate. The map shows the selected, single-solution set.

**Reproduce:** `./focal_mechanisms.sh` (rebuilds + executes this notebook). Tune `DANG` and the
selection thresholds at the top; delete `focal_mechanisms.csv` (or pass `force=True`) to re-invert.""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "10_focal_mechanisms.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the focal-mechanism notebook.")
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    path = build(a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=2400)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
