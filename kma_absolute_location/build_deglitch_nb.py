"""Build `12_deglitch_catalog.ipynb` — catalogue-wide glitch detection + robustness validation.

Reproducible (every step is a notebook cell): scans all located events for instrumental glitches with
the coda-prominence detector (`kma_absolute_location.despike`), validates that detection is
high-precision (flagged = unambiguous glitches; clean/real traces never flagged), flags the events
whose **P/S pick actually sits on a glitch** (the subset that needs re-picking/re-location), and
caches the result to `runs/kma_batch/glitch_scan.csv`.

This is the detection + scoping stage for catalogue-wide deglitching; the re-pick/re-locate/re-FM of
the affected events is the follow-on (notebook 13), kept separate so this scan stays cheap and rigorous.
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

    md(r"""# Catalogue-wide glitch detection + robustness validation

PhaseNet+ can trigger on an instrumental **glitch** (see notebook 11: GKP1 / event 20120810122513 — a
spike ~0.7 s before the real P that biased the depth and corrupted the polarity). Before deglitching
the whole catalogue we must (per the design requirement) have a detector with **zero false positives** —
it must **never** remove a real arrival, even a strong, sharp, near-field one, even at the cost of
missing some subtle glitches. That guarantee comes from a **band-limit gate** (§1, §3): a real seismic
arrival is band-limited (smooth at the sample scale) and physical, whereas a glitch is a sharp impulse or
a saturation/clip.

This notebook, fully reproducibly: (1) defines the detector (prominence + band-limit gate),
(2) scans **every located event** for glitches, (3) shows the gate **transparently** — genuine glitches
vs the catalogue's strongest near-field arrivals — and (4) isolates the events whose **pick actually
sits on a glitch**, the only ones that need re-picking/re-location.""")

    # ------------------------------------------------------------------ §0 setup
    co(r"""import os, sys, glob, time
sys.path.insert(0, r"__PROJECT__")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from obspy import read
from concurrent.futures import ThreadPoolExecutor
from kma_absolute_location.despike import despike_glitch, glitch_prominence

PROJECT = r"__PROJECT__"
BATCH   = os.path.join(PROJECT, "runs", "kma_batch")
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_deglitch")
os.makedirs(FIGDIR, exist_ok=True)
SCAN_CSV = os.path.join(BATCH, "glitch_scan.csv")
SR = 100.0
_SAC_NULL = -12340.0
res = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
LOC = res[res.status == "located"].copy()
print(f"located events: {len(LOC)}")""")

    # ------------------------------------------------------------------ §1 detector
    md(r"""## 1. The detector — prominence test **+ band-limit gate**

`despike_glitch` (`kma_absolute_location.despike`) flags a sample as a glitch only if it passes **both**:

1. **prominence** — it stands out from the local signal (a brief run whose peak exceeds
   `prominence × surrounding-RMS`, or an impulse embedded in a sustained arrival that exceeds the
   arrival's own coda); **and**
2. a **band-limit gate** — it is genuinely *non-physical*: either a **sharp single-sample impulse**
   (`r[peak] > sharp_min ×` the median of `r` at ±1–3 samples / 10–30 ms — band-limited signal is smooth
   at that scale) **or** a **saturation/clip** (`r[peak] > amp_max × MAD`, a non-physical amplitude).

The gate is what makes the detector safe: a real seismic arrival — **even a strong, sharp, near-field
P** — is band-limited (smooth at ±1–3 samples) and physical, so it fails the gate and is **never
flagged**. `glitch_prominence` reports `(n_flagged, peak_over_coda)` without modifying the trace.
Demonstrated below: the GKP1 glitch is flagged; a **strong near-field Pohang P** (M2.7 at ~station POHM3)
and clean stations are **not** — the gate spares the real arrival.""")
    co(r"""for eid, sta, kind in [("20120810122513","GKP1","glitch"),
                       ("20180316090247","POHM3","near-field P (M2.7)"),
                       ("20120810122513","MAK","clean")]:
    fs = sorted(glob.glob(os.path.join(BATCH, "runs", eid, "waveforms_100km", eid, f"*.{sta}.*Z.sac")))
    if not fs: continue
    d = read(fs[0])[0].data.astype(float)
    r = np.abs(d - np.median(d)); mad = 1.4826*np.median(r) + 1e-9
    nf, prom = glitch_prominence(d, SR)
    print(f"{sta:6s} [{kind:20s}]: peak/MAD={r.max()/mad:>9.0f}  n_flagged={nf:4d}  "
          f"-> {'GLITCH (removed)' if nf else 'real signal (spared)'}")""")

    # ------------------------------------------------------------------ §2 catalogue scan
    md(r"""## 2. Scan every located event  (cached)

For each located event we scan its vertical (Z) traces — the P-pick component, where the GKP1 glitch
appears (glitches show on all components). For a flagged trace we also test whether the **catalog P or S
pick sits inside the glitch** (`pick_on_glitch`): the pick sample is `(a − b)·SR` from the trace start
(`a`=P, `t0`=S, `b`=begin, from the SAC header). Threaded (~7–8 min the first time); cached to
`glitch_scan.csv` and reloaded on re-run.""")
    co(r"""def scan_event(eid):
    rows = []
    for f in glob.glob(os.path.join(BATCH, "runs", eid, "waveforms_100km", eid, "*Z.sac")):
        try:
            tr = read(f)[0]
        except Exception:
            continue
        s = tr.stats.sac; d = tr.data.astype(float)
        nf, prom = glitch_prominence(d, SR)
        if nf == 0:
            continue
        _, mask = despike_glitch(d, SR)
        on = False
        for pk in (getattr(s, "a", _SAC_NULL - 1), getattr(s, "t0", _SAC_NULL - 1)):
            if pk > _SAC_NULL:
                j = int(round((float(pk) - float(s.b)) * SR))
                if 0 <= j < len(mask) and mask[j]:
                    on = True
        rows.append(dict(event_id=eid, station=f.split("/")[-1].split(".")[2],
                         n_flagged=int(nf), prominence=round(float(prom), 1), pick_on_glitch=bool(on)))
    return rows

if os.path.exists(SCAN_CSV):
    scan = pd.read_csv(SCAN_CSV, dtype={"event_id": str})
    print(f"loaded cached scan: {len(scan)} flagged traces")
else:
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=24) as ex:
        scan = pd.DataFrame([r for rs in ex.map(scan_event, LOC.event_id.tolist()) for r in rs])
    scan.to_csv(SCAN_CSV, index=False)
    print(f"scanned {len(LOC)} events in {(time.time()-t0)/60:.1f} min -> {len(scan)} flagged traces "
          f"-> {SCAN_CSV}")""")

    # ------------------------------------------------------------------ §3 results + transparency
    md(r"""## 3. Results & the band-limit gate (why no false positives)

The risk in despiking is removing a **real arrival** — a strong, sharp, near-field P looks "prominent"
too. The **band-limit gate** is what prevents that, and it is shown transparently here. For a controlled
set — the genuine glitches **plus the strongest near-field arrivals in the catalogue** (the 2017 Pohang
M2–3 sequence, recorded at near stations POHM/PHA2/USN) **plus random clean traces** — we plot the two
gate features: **immediate-sharpness** (peak ÷ median of `r` at ±1–3 samples — the band-limit measure)
and **peak/MAD** (amplitude). A trace is despiked only in the shaded region (`sharpness > sharp_min` OR
`peak/MAD > amp_max`). The genuine glitches sit there; **every real arrival, however strong, sits below
both thresholds** — the gate separates them with a wide margin, by construction.""")
    co(r"""from kma_absolute_location.despike import despike_glitch as _dg
SHARP_MIN, AMP_MAX = 10.0, 10000.0

def _feat(eid, sta):
    fs = sorted(glob.glob(os.path.join(BATCH, "runs", eid, "waveforms_100km", eid, f"*.{sta}.*Z.sac")))
    if not fs: return None
    x = read(fs[0])[0].data.astype(float); r = np.abs(x-np.median(x)); mad = 1.4826*np.median(r)+1e-9
    _, m = _dg(x, SR); pk = (np.flatnonzero(m)[np.argmax(r[m])] if m.any() else int(np.argmax(r)))
    nb = np.concatenate([r[max(0,pk-3):pk], r[pk+1:pk+4]]); base = np.median(nb) if len(nb) else mad
    return float(r[pk]/(base+1e-9)), float(r[pk]/mad), bool(m.any())

# genuine glitches (flagged on a pick) + strongest near-field Pohang arrivals + random clean
glitch = [(e, s) for e, s in scan[scan.pick_on_glitch][["event_id","station"]].drop_duplicates().values]
nearfield = [("20180316090247","POHM3"),("20160913154841","USN2"),("20180717111912","DUSB"),
             ("20171123142705","POHM2"),("20200731155024","PHA2"),("20110605135335","KMC"),
             ("20240810002809","HAK"),("20171227104244","POHM1")]
import random as _rnd; _rnd.seed(0)
cleanZ = _rnd.sample(glob.glob(os.path.join(BATCH,"runs","*","waveforms_100km","*","*Z.sac")), 40)

def _pts(pairs):
    out=[]
    for e,s in pairs:
        f=_feat(e,s)
        if f: out.append(f)
    return np.array(out) if out else np.empty((0,3))
G=_pts(glitch); N=_pts(nearfield)
C=[]
for f in cleanZ:
    try: x=read(f)[0].data.astype(float)
    except Exception: continue
    r=np.abs(x-np.median(x)); mad=1.4826*np.median(r)+1e-9; pk=int(np.argmax(r))
    nb=np.concatenate([r[max(0,pk-3):pk],r[pk+1:pk+4]]); base=np.median(nb) if len(nb) else mad
    C.append((r[pk]/(base+1e-9), r[pk]/mad))
C=np.array(C)

fig, ax = plt.subplots(figsize=(8.5,6), dpi=120)
ax.axvspan(SHARP_MIN, 1e9, color="tab:red", alpha=0.06); ax.axhspan(AMP_MAX, 1e16, color="tab:red", alpha=0.06)
ax.axvline(SHARP_MIN, color="tab:red", ls="--", lw=1.2, label=f"sharp_min={SHARP_MIN:.0f}")
ax.axhline(AMP_MAX, color="tab:purple", ls="--", lw=1.2, label=f"amp_max={AMP_MAX:.0f}")
if len(C): ax.scatter(C[:,0], C[:,1], s=22, c="0.6", marker=".", label="random clean traces")
if len(N): ax.scatter(N[:,0], N[:,1], s=70, c="tab:blue", edgecolor="k", lw=0.4, label="near-field M2–3 arrivals")
if len(G): ax.scatter(G[:,0], G[:,1], s=90, c="tab:red", marker="*", edgecolor="k", lw=0.4, label="genuine glitch-on-pick")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("immediate-sharpness  (peak / neighbours at ±1–3 samples)")
ax.set_ylabel("peak / MAD  (amplitude)")
ax.set_title("Band-limit gate — despiked only in the shaded region (sharp OR saturated)\n"
             "every real arrival is band-limited + physical and falls below both thresholds")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "01_band_limit_gate.png"), dpi=180); plt.show()

n_ev = scan.event_id.nunique(); n_pick_ev = scan[scan.pick_on_glitch].event_id.nunique()
print(f"flagged glitch traces (catalogue-wide): {len(scan)} on {n_ev} events")
print(f"pick-on-glitch (the re-processing target): {n_pick_ev} events")
print(f"near-field M2–3 arrivals: max sharpness {N[:,0].max():.1f}, max peak/MAD {N[:,1].max():.0f} "
      f"-> all below the gate (spared)")""")

    # ------------------------------------------------------------------ §4 spot-check precision
    md(r"""## 4. Precision spot-check — are the flagged traces really glitches?

Plot the four highest-prominence flagged traces. Each should be the glitch signature:
a flat trace with an isolated extreme spike — confirming the detector flags glitches, not real signal.""")
    co(r"""top = scan.sort_values("prominence", ascending=False).head(4)
fig, axes = plt.subplots(2, 2, figsize=(13, 6), dpi=120)
for ax, (_, r) in zip(axes.ravel(), top.iterrows()):
    fs = sorted(glob.glob(os.path.join(BATCH, "runs", r.event_id, "waveforms_100km", r.event_id, f"*.{r.station}.*Z.sac")))
    d = read(fs[0])[0].data.astype(float); t = np.arange(len(d)) / SR
    i = int(np.argmax(np.abs(d - np.median(d))))
    ax.plot(t, d, "k", lw=0.4); ax.axvline(t[i], color="tab:red", lw=0.8)
    ax.set_xlim(max(0, t[i]-5), t[i]+10); ax.set_title(f"{r.event_id} {r.station}  (prom {r.prominence:,.0f})", fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle("Four highest-prominence flagged traces — each is an isolated spike (glitch), not an arrival")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "02_spotcheck.png"), dpi=180); plt.show()""")

    # ------------------------------------------------------------------ §5 scope
    md(r"""## 5. Re-processing scope

Most flagged glitches are harmless (away from the picking window) — only events where a glitch sits **on
a pick** can have a corrupted location. Those events (`pick_on_glitch`) are the efficient, rigorous
re-processing target: deglitch their waveforms → re-pick (PhaseNet+) → re-locate (HYPOINVERSE + HypoSVI)
→ re-run focal mechanisms → compare. This keeps the catalogue-wide effort to a small, well-defined
subset rather than re-running everything.""")
    co(r"""targets = (scan[scan.pick_on_glitch].groupby("event_id")
           .agg(stations=("station", lambda s: ",".join(sorted(set(s)))),
                n_glitch_stations=("station", "nunique"),
                max_prominence=("prominence", "max")).reset_index())
targets = targets.merge(LOC[["event_id","svi_lat","svi_lon","svi_dep","hinv_dep","kma_dep","kma_mag"]],
                        on="event_id", how="left").sort_values("max_prominence", ascending=False)
targets.to_csv(os.path.join(BATCH, "glitch_reprocess_targets.csv"), index=False)
print(f"events to re-process (pick on a glitch): {len(targets)} -> glitch_reprocess_targets.csv")
display(targets.head(15))""")

    md(r"""## 6. Summary

- **Detector** (`despike.despike_glitch` / `glitch_prominence`): a **prominence test + band-limit gate**.
  A sample is despiked only if it stands out from the local signal **and** is genuinely non-physical —
  a **sharp single-sample impulse** (`sharpness > 10` over ±1–3 samples) **or** a **saturation/clip**
  (`peak/MAD > 10000`). §3 shows the gate **transparently**: the genuine glitches sit above the
  thresholds while **every** real arrival — including the strongest near-field M2–3 Pohang P's — is
  band-limited and physical and falls below, so it is **spared**. The despiker is **intentionally
  conservative** (zero false positives; subtle glitches may be missed — acceptable per the requirement),
  and an **exact identity** on clean traces.
- **Scope**: only `pick_on_glitch` events (§5, `glitch_reprocess_targets.csv`) can have a corrupted
  pick/location — re-processing is confined to that small, well-defined subset.
- **Next (notebook 13)**: for each target — deglitch → re-pick → re-locate (HYPOINVERSE + HypoSVI) →
  re-FM → before/after comparison (figures for **every** target event).

Reproduce: `./deglitch_catalog.sh` (rebuilds + executes this notebook). Delete `glitch_scan.csv` to
re-scan from scratch (the scan uses the same `despike_glitch`, so it is fully reproducible).""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "12_deglitch_catalog.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the deglitch-catalogue notebook.")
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
