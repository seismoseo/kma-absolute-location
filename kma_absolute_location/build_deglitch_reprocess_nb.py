"""Build `13_deglitch_reprocess.ipynb` — re-pick / re-locate / re-focal-mechanism the glitch-affected
events on DESPIKED waveforms, with dedicated BEFORE/AFTER summary figures for every event.

Notebook 12 isolated the events whose PhaseNet+ pick sits on an instrumental glitch
(`glitch_reprocess_targets.csv`). This notebook (reproducibly, every step a cell) re-processes that
subset via `kma_absolute_location.reprocess`:

  despike gathered waveforms -> re-pick (PhaseNet+) -> re-locate (HYPOINVERSE + HypoSVI)
  -> re-focal-mechanism (SKHASH), all BEFORE vs AFTER with identical settings,

and renders, for **each** target event, the three requested before/after figures:
  (1) PhaseNet+ picks + waveforms, (2) HYPOINVERSE/HypoSVI locations, (3) SKHASH focal mechanism.

The heavy compute is cached under `runs/kma_batch/despike/` (relocations.csv, mech_before/after.csv) by
`reprocess.relocate_targets` / `reprocess.focal_before_after`; the notebook cells call those functions,
which return the caches instantly (pass `force=True` / `./deglitch_reprocess.sh --force` to recompute).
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

    md(r"""# Deglitch re-processing — re-locate & re-focal-mechanism the glitch-affected events

Notebook 12 scanned the whole catalogue and isolated the **30 events whose PhaseNet+ P/S pick sits on an
instrumental glitch** (`glitch_reprocess_targets.csv`) — the only events where deglitching can change the
result. Here we re-process exactly that subset, fully reproducibly:

> **despike** gathered waveforms → **re-pick** (PhaseNet+) → **re-locate** (HYPOINVERSE + HypoSVI) →
> **re-focal-mechanism** (SKHASH),

computing every quantity **before** (raw) and **after** (despiked) with identical settings, and drawing,
for **each** event, the three before/after summary figures: **(1)** picks + waveforms, **(2)** locations,
**(3)** focal mechanism.

Despiking is an exact identity on clean traces, so only the one glitch station per event actually
changes — the comparison is otherwise bit-for-bit, which keeps it honest. The motivating case (GKP1 /
event 20120810122513) is the headline: its corrupted P moves +0.8 s onto the real arrival, its
first-motion polarity **flips** (up→down), and a masked S is recovered.""")

    # ------------------------------------------------------------------ §0 setup
    co(r"""import os, sys, glob
sys.path.insert(0, r"__PROJECT__")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from kma_absolute_location import reprocess as rp

PROJECT = r"__PROJECT__"
BATCH   = os.path.join(PROJECT, "runs", "kma_batch")
DESPIKE = os.path.join(BATCH, "despike")
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_deglitch_reprocess")
os.makedirs(FIGDIR, exist_ok=True)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 60)

targets = rp.load_targets(BATCH)
print(f"glitch-affected target events: {len(targets)}")
display(targets[["event_id","stations","max_prominence","kma_mag",
                 "hinv_dep","svi_dep","kma_dep"]].head(8))""")

    # ------------------------------------------------------------------ §1 re-locate
    md(r"""## 1. Despike → re-pick → re-locate  (cached)

`reprocess.relocate_targets` despikes each target's gathered SAC into a parallel `despike/` batch root,
re-picks with PhaseNet+ and re-locates with HYPOINVERSE + HypoSVI — reusing the exact per-event pipeline.
It caches `despike/relocations.csv` (the AFTER rows) + `despike/despike_flagged.csv` (which traces were
despiked). The call below returns those caches instantly; pass `force=True` to recompute.""")
    co(r"""after, flagged = rp.relocate_targets(targets, batch_root=BATCH)
nf = flagged[flagged.nflagged > 0] if len(flagged) else flagged
print(f"re-located {len(after)} events; {nf.event_id.nunique()} events had >=1 despiked trace, "
      f"{len(nf)} traces despiked total")
# every despiked event should touch exactly its glitch station(s) — clean stations are untouched
display(nf.groupby('event_id').agg(stations=('station', lambda s: ','.join(sorted(set(s)))),
                                   traces=('station','size'),
                                   samples=('nflagged','sum')).reset_index().head(8))""")

    md(r"""### Location change (before vs after)

`compare_locations` tabulates HYPOINVERSE and HypoSVI lat/lon/depth before and after, the horizontal
shift `dH` (km) and the depth change `dZ` (km). Most of the action is in **depth** (the corrupted
nearest-station pick biases depth) and sometimes the **epicentre**.""")
    co(r"""cmp = rp.compare_locations(targets, after)
show = cmp[["event_id","kma_mag","glitch_station","max_prominence",
            "hinv_dep_before","hinv_dep_after","hinv_dH_km",
            "svi_dep_before","svi_dep_after","svi_dH_km"]].copy()
for c in show.columns:
    if c not in ("event_id","glitch_station"):
        show[c] = pd.to_numeric(show[c], errors="coerce").round(2)
print(f"median |HypoSVI depth change| = {cmp.svi_dZ_km.abs().median():.2f} km   "
      f"max = {cmp.svi_dZ_km.abs().max():.2f} km")
print(f"median  HypoSVI epicentre shift = {cmp.svi_dH_km.median():.2f} km   "
      f"max = {cmp.svi_dH_km.max():.2f} km")
display(show.sort_values('max_prominence', ascending=False))""")

    # ------------------------------------------------------------------ §2 focal mechanisms
    md(r"""## 2. Re-focal-mechanism (SKHASH) — before vs after  (cached)

`reprocess.focal_before_after` runs SKHASH twice with **identical** settings — once on the raw picks +
`results_final` locations (*before*), once on the despiked picks + re-located hypocentres (*after*) — so
the only difference is the despiking. It caches `despike/mech_before.csv` / `mech_after.csv`. An event
can **gain or lose** a mechanism when a flipped/added polarity (or a recovered S) changes the fit.""")
    co(r"""before_mech, after_mech = rp.focal_before_after(targets, after, batch_root=BATCH, num_cpus=1)
bm = before_mech.set_index('event_id'); am = after_mech.set_index('event_id')
rows = []
for eid in targets.event_id:
    b = bm.loc[eid] if eid in bm.index else None
    a = am.loc[eid] if eid in am.index else None
    def g(x, k): return (float(x[k]) if (x is not None and pd.notna(x.get(k))) else np.nan)
    rows.append(dict(event_id=eid,
        sdr_before=(f"{g(b,'strike'):.0f}/{g(b,'dip'):.0f}/{g(b,'rake'):.0f}" if b is not None else "-"),
        sdr_after =(f"{g(a,'strike'):.0f}/{g(a,'dip'):.0f}/{g(a,'rake'):.0f}" if a is not None else "-"),
        npol_before=g(b,'num_p_pol'), npol_after=g(a,'num_p_pol'),
        Q_before=(b['quality'] if b is not None else "-"),
        Q_after =(a['quality'] if a is not None else "-"),
        fault_before=(b.get('faulting') if b is not None else "-"),
        fault_after =(a.get('faulting') if a is not None else "-")))
mechcmp = pd.DataFrame(rows)
print(f"mechanisms — before: {len(before_mech)}, after: {len(after_mech)} (of {len(targets)} targets)")
display(mechcmp)""")

    # ------------------------------------------------------------------ §3 per-event figures
    md(r"""## 3. Per-event before/after figures (all targets)

For **every** target event we render and save the three figures:
**(1)** `reprocess.fig_picks` — PhaseNet+ picks + waveforms (glitch station), raw vs despiked;
**(2)** `reprocess.fig_locations` — HYPOINVERSE/HypoSVI **map view with 95% horizontal error ellipses**
+ an **E–W depth section with 95% ERH/ERZ error bars**, before vs after (covariance read live from each
run's `.prt` / `.svicov.csv`);
**(3)** `reprocess.fig_mechanisms` — SKHASH beachball + polarities, before vs after.
All 30×3 are written to `notebooks/figs_deglitch_reprocess/`; a curated few are shown inline below.""")
    co(r"""def make_event_figs(eid, station, show=False):
    p1 = os.path.join(FIGDIR, f"{eid}_1picks.png")
    p2 = os.path.join(FIGDIR, f"{eid}_2loc.png")
    p3 = os.path.join(FIGDIR, f"{eid}_3mech.png")
    f1 = rp.fig_picks(eid, str(station).split(",")[0], batch_root=BATCH, savepath=p1)
    crow = cmp[cmp.event_id == eid].iloc[0]
    f2 = rp.fig_locations(crow, batch_root=BATCH, despike_root=DESPIKE, savepath=p2)
    f3, _ = rp.fig_mechanisms(eid, before_mech, after_mech, despike_root=DESPIKE, savepath=p3)
    if show:
        plt.show()
    else:
        for f in (f1, f2, f3): plt.close(f)
    return p1, p2, p3

# generate + save ALL targets (reproducible); collect paths
gallery = []
for _, t in targets.iterrows():
    gallery.append((t.event_id, *make_event_figs(t.event_id, t.stations, show=False)))
print(f"saved {len(gallery)*3} figures to {FIGDIR}")""")

    md(r"""### Headline case — GKP1 / event 20120810122513

The corrupted P moves **+0.8 s** off the glitch onto the real arrival, prob 0.87→0.98, polarity
**flips +0.89 → −0.83 (up→down)**, and a masked **S is recovered** — directly changing the location and
the focal mechanism.""")
    co(r"""for p in make_event_figs("20120810122513", "GKP1", show=True): pass""")

    md(r"""### Two more — the largest-depth-change and a polarity-flip case""")
    co(r"""extra = (cmp.assign(adz=cmp.svi_dZ_km.abs())
               .sort_values('adz', ascending=False)
               .event_id.tolist())
extra = [e for e in extra if e != "20120810122513"][:2]
for eid in extra:
    sta = targets[targets.event_id == eid].iloc[0].stations
    print(f"--- {eid}  (glitch {sta}) ---")
    for p in make_event_figs(eid, sta, show=True): pass""")

    # ------------------------------------------------------------------ §4 catalogue-level summary
    md(r"""## 4. Catalogue-level before/after summary

How much did deglitching move these events overall? The HypoSVI depth change per event (the main effect)
and the count of mechanisms gained / lost / re-graded.""")
    co(r"""fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), dpi=120)
c = cmp.sort_values('svi_dZ_km')
ax[0].barh(range(len(c)), c.svi_dZ_km, color=np.where(c.svi_dZ_km >= 0, "tab:purple", "tab:orange"),
           edgecolor="k", lw=0.3)
ax[0].set_yticks(range(len(c))); ax[0].set_yticklabels(c.event_id, fontsize=6)
ax[0].axvline(0, color="k", lw=0.8); ax[0].set_xlabel("HypoSVI depth change after − before (km)")
ax[0].set_title("Depth change per event"); ax[0].grid(alpha=0.3, axis="x")

dz = cmp.svi_dZ_km.abs()
ax[1].hist(dz, bins=np.arange(0, max(2.1, dz.max() + 0.5), 0.25), color="tab:purple",
           edgecolor="k", lw=0.3)
ax[1].set_xlabel("|HypoSVI depth change| (km)"); ax[1].set_ylabel("events")
ax[1].set_title("Most shifts are small; a few are large"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "00_summary_depth.png"), dpi=180); plt.show()

b_ids, a_ids = set(before_mech.event_id), set(after_mech.event_id)
print(f"events with a mechanism — before: {len(b_ids)}, after: {len(a_ids)}")
print(f"  gained after despiking: {sorted(a_ids - b_ids)}")
print(f"  lost after despiking  : {sorted(b_ids - a_ids)}")""")

    md(r"""## 5. Summary

- **Scope (efficient + rigorous).** Of ~11k located events, only **30** had a pick sitting on a glitch
  (notebook 12). Re-processing is confined to that subset — every other event is provably unaffected
  (despiking is identity on clean traces), so the catalogue-wide correction touches 30 events, not 11k.
- **What changes.** Despiking moves the corrupted nearest-station pick onto the real arrival; the effect
  is mainly on **depth** (and sometimes the epicentre) and on the **first-motion polarity** (which can
  flip), so both the location and the focal mechanism update. The headline GKP1 event shows all three:
  P +0.8 s, polarity up→down, S recovered.
- **Reproducible.** Every step is a cell calling `kma_absolute_location.reprocess`; heavy compute is
  cached under `runs/kma_batch/despike/`. Rebuild + re-execute with `./deglitch_reprocess.sh`
  (`--force` to recompute from scratch). All 30×3 before/after figures are in
  `notebooks/figs_deglitch_reprocess/`.

These despiked locations/mechanisms supersede the originals for the 30 affected events; the rest of the
catalogue is unchanged.""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "13_deglitch_reprocess.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the deglitch re-processing notebook.")
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    path = build(a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=3600)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
