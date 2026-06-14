"""Build `08_hdbscan_clusters.ipynb` — HDBSCAN clusters of the re-determined HypoSVI catalogue.

Replicates the user's Ridgecrest HDBSCAN workflow (`12.Ridgecrest/scripts/06_clustering.py`):
`sklearn.cluster.HDBSCAN` on 3-D UTM metres (easting, northing, depth×1000), per-cluster PCA fault
geometry. Applied to all located HypoSVI events; then verifies the Gwangyang sequence is extracted.

Pure EOM (cluster_selection_epsilon = 0) by default — the finest granularity, so small/less-studied
sequences (the focus) form clusters. An ε sweep is shown for transparency (large well-studied
sequences like Gyeongju fragment under ε=0; raise EPSILON_KM to consolidate them — not the focus).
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

    md(r"""# HDBSCAN clusters of the re-determined HypoSVI catalogue

Extract **meaningful clusters among all seismicity** from the re-determined **HypoSVI** locations,
replicating the Ridgecrest HDBSCAN method (`12.Ridgecrest/scripts/06_clustering.py`): cluster in a
3-D feature space of **UTM metres** (easting, northing, depth×1000) with `sklearn.cluster.HDBSCAN`
(`metric="euclidean"`, no standardisation, no time). Noise = label −1; weak fringe members are
trimmed by a membership-probability floor. Finally, **verify the Gwangyang sequence is extracted**.
(PCA fault-plane fitting is deferred — meaningful only after a relative/HypoDD relocation.)

**Granularity:** small clusters are wanted (even 2–3 close-by events), so `min_cluster_size=3,
min_samples=3` with **pure EOM** (`cluster_selection_epsilon=0`) — HDBSCAN's stability-optimal flat
clustering. `min_cluster_size` only sets the *minimum* size; it does not split large clusters.""")

    # ------------------------------------------------------------------ §0 setup + params
    co(r"""import os, sys
sys.path.insert(0, r"__PROJECT__")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pygmt
from IPython.display import display
from kma_absolute_location.clustering import to_utm, get_xyz, run_hdbscan, cluster_table

PROJECT = r"__PROJECT__"
BATCH   = os.path.join(PROJECT, "runs", "kma_batch")
FIGDIR  = os.path.join(PROJECT, "notebooks", "figs_clusters")
os.makedirs(FIGDIR, exist_ok=True)

# ---- clustering parameters (tune here) ----
MIN_CLUSTER = 3          # smallest cluster (2 -> allow pairs)
MIN_SAMPLES = 3          # density conservativeness
EPSILON_KM  = 0.0        # cluster_selection_epsilon floor (km). 0 = pure EOM (finest).
                         #   raise to ~1 km to consolidate large well-studied sequences (e.g. Gyeongju).
MIN_PROB    = 0.10       # drop weak fringe members (membership probability < this) to noise.
                         #   A lone far point that detaches is not split into its own cluster — it
                         #   stays as a low-probability member; this trims such outliers (keeps clusters tight).
EPSG        = "EPSG:32652"   # UTM zone 52N (Korea)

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

df = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
LOC = df[df.status == "located"].copy()
print(f"located HypoSVI events: {len(LOC)}")""")

    # ------------------------------------------------------------------ §1 run HDBSCAN
    md(r"""## 1. Run HDBSCAN on the HypoSVI hypocentres (3-D, UTM metres)

Weak members (membership probability `< MIN_PROB`) are reassigned to noise so a lone far point that
HDBSCAN leaves attached as a low-probability member does not pad a cluster.""")
    co(r"""LOC, TR = to_utm(LOC, lon="svi_lon", lat="svi_lat", dep="svi_dep", epsg=EPSG)
xyz = get_xyz(LOC)
labels = run_hdbscan(xyz, min_cluster_size=MIN_CLUSTER, min_samples=MIN_SAMPLES,
                     cluster_selection_epsilon=EPSILON_KM * 1000.0, min_prob=MIN_PROB)
LOC["Cluster"] = labels
n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
n_noise = int((labels == -1).sum())
sizes = pd.Series(labels[labels != -1]).value_counts()
print(f"clusters: {n_clusters} | noise: {n_noise} ({100*n_noise/len(LOC):.1f}%) | "
      f"clustered: {100*(1-n_noise/len(LOC)):.1f}%")
print(f"cluster size — median {sizes.median():.0f}, p95 {sizes.quantile(.95):.0f}, max {int(sizes.max())}")
LOC[["event_id", "svi_lat", "svi_lon", "svi_dep", "kma_mag", "Cluster"]].to_csv(
    os.path.join(BATCH, "hdbscan_clusters.csv"), index=False)
print("wrote", os.path.join(BATCH, "hdbscan_clusters.csv"))""")

    # ------------------------------------------------------------------ about membership probability
    md(r"""### Membership probability — a native HDBSCAN output (why `MIN_PROB`)

HDBSCAN returns, for every event, a **cluster membership strength** in [0, 1]
(`sklearn.cluster.HDBSCAN.probabilities_`) — *not* a statistical probability, but how deep into its
cluster's density core the point sits. It is a free by-product of the algorithm's hierarchy.

From the **condensed cluster tree**, using density level `λ = 1 / (mutual-reachability distance)`:
let `λ_p` = the level at which the point detaches from its cluster, and `λ_max` = the densest level
the cluster reaches. Then **membership probability = λ_p / λ_max**:
- core points that survive to the densest level → **1.0**;
- weakly-attached fringe points that drop out early → **≈ 0**;
- noise points → **0**.

A **lone far point is never split into its own cluster** (a singleton `< min_cluster_size` is not a
cluster), so HDBSCAN keeps it attached as a low-probability member of the nearest cluster. `MIN_PROB`
re-labels such weak members as noise — e.g. a far event sat in the Gwangyang cluster at probability
0.05 (vs 0.38–1.0 for the real six) and is trimmed. (This is membership strength *within* the
assigned cluster — distinct from `outlier_scores_`, the GLOSH *global* outlier score.)""")

    # ------------------------------------------------------------------ §2 cluster map
    md(r"""## 2. Cluster map

Left: clustered events coloured by a recycled categorical palette (neighbouring clusters differ);
noise in light grey. Right: clustered events coloured by **cluster size** (log) — the big sequences
stand out. The clustered seismicity footprint vs the diffuse background is visible.""")
    co(r"""_lon = _num(LOC.svi_lon); _lat = _num(LOC.svi_lat)
REGION = [max(124.0, np.nanpercentile(_lon,0.5)-0.4), min(132.0, np.nanpercentile(_lon,99.5)+0.4),
          max(33.0,  np.nanpercentile(_lat,0.5)-0.4), min(40.0,  np.nanpercentile(_lat,99.5)+0.4)]
PW, GAP = 8.0, 1.2
clus = LOC[LOC.Cluster != -1].copy()
noise = LOC[LOC.Cluster == -1]
clus["cmod"] = (clus.Cluster % 12).astype(int)
clus["csize"] = clus.Cluster.map(sizes).astype(float)
clus["lsize"] = np.log10(clus.csize)

fig = pygmt.Figure()
# (a) recycled categorical colours
fig.basemap(region=REGION, projection=f"M{PW}c", frame=["WSne+tClusters (recycled colour)","xa2f1","ya1f0.5"])
fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
fig.plot(x=_num(noise.svi_lon), y=_num(noise.svi_lat), style="c0.04c", fill="gray80", transparency=40)
pygmt.makecpt(cmap="rainbow", series=[0, 12])
fig.plot(x=_num(clus.svi_lon), y=_num(clus.svi_lat), fill=clus.cmod, cmap=True, style="c0.05c", transparency=20)
# (b) coloured by cluster size (log)
fig.shift_origin(xshift=f"{PW+GAP}c")
fig.basemap(region=REGION, projection=f"M{PW}c", frame=["wSnE+tClusters by size","xa2f1","ya1f0.5"])
fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
fig.plot(x=_num(noise.svi_lon), y=_num(noise.svi_lat), style="c0.04c", fill="gray80", transparency=40)
pygmt.makecpt(cmap="viridis", series=[0, float(np.log10(sizes.max()))], reverse=True)
fig.plot(x=_num(clus.svi_lon), y=_num(clus.svi_lat), fill=clus.lsize, cmap=True, style="c0.05c", transparency=15)
fig.colorbar(position="JBC+w7c/0.3c+h+o0c/1.0c", frame=['xaf+l"log@-10@- cluster size"'], cmap=True)
fig.savefig(os.path.join(FIGDIR, "01_cluster_map.png"), dpi=250)
fig.show(width=3000)""")

    # ------------------------------------------------------------------ §3 depth view
    md(r"""## 3. Depth view — clusters are 3-D coherent

Longitude–depth and latitude–depth scatter coloured by cluster (recycled `tab20`), noise grey,
depth inverted. Clustering used depth, so each cluster is compact in depth too.""")
    co(r"""fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), dpi=130)
ax[0].scatter(_num(noise.svi_lon), _num(noise.svi_dep), s=2, c="0.8", alpha=0.4)
ax[1].scatter(_num(noise.svi_lat), _num(noise.svi_dep), s=2, c="0.8", alpha=0.4)
cc = (clus.Cluster % 20)
ax[0].scatter(_num(clus.svi_lon), _num(clus.svi_dep), s=5, c=cc, cmap="tab20", alpha=0.7)
ax[1].scatter(_num(clus.svi_lat), _num(clus.svi_dep), s=5, c=cc, cmap="tab20", alpha=0.7)
ax[0].set_xlabel("Longitude (°E)"); ax[1].set_xlabel("Latitude (°N)")
for a in ax:
    a.set_ylabel("Depth (km)"); a.set_ylim(35, 0); a.grid(True, ls=":", lw=0.5, alpha=0.6)
fig.suptitle("Clustered seismicity in depth (noise grey)", y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "02_cluster_depth.png"), dpi=180); plt.show()""")

    # ------------------------------------------------------------------ §4 summary table
    md(r"""## 4. Cluster summary

Per cluster: size, centroid (lon/lat/depth), depth and magnitude range, and time span. (No PCA
fault-plane fitting — these are absolute, not yet HypoDD-relocated, hypocentres, so a fitted plane
would not be meaningful; `clustering.get_fault_geometry` is kept for use after a relative relocation.)""")
    co(r"""TBL = cluster_table(LOC, labels)
TBL.to_csv(os.path.join(BATCH, "cluster_summary.csv"), index=False)
print(f"{len(TBL)} clusters | wrote cluster_summary.csv")
print("\nLargest 15 clusters:")
display(TBL.head(15))""")

    # ------------------------------------------------------------------ §4b epsilon sweep
    md(r"""## 4b. ε sensitivity (informational)

Pure EOM (ε=0) gives the finest clusters — best for the small, less-studied sequences that are the
focus. Large, **well-studied** sequences (Gyeongju 2016, Pohang 2017) fragment under ε=0; that is
expected and not a concern here. If you ever want them consolidated, raise `EPSILON_KM` (the table
shows the effect): a ~1 km floor merges the intra-sequence splits while leaving everything else and
the Gwangyang result unchanged.""")
    co(r"""def _share(d, box):
    a,b,c0,dd = box; s = d[_num(d.svi_lon).between(a,b) & _num(d.svi_lat).between(c0,dd)]
    vc = s[s.Cluster != -1].Cluster.value_counts()
    nc = s.Cluster.nunique() - (1 if -1 in set(s.Cluster) else 0)
    return len(s), nc, (vc.iloc[0]/len(s)*100 if len(vc) else 0)
GW = ["20210720161418","20210827002315","20210827220322","20210828133410","20210828133922","20210828234556"]
print(f"{'eps_km':>6} {'nClust':>7} {'noise%':>7} | {'Gyeongju nC/dom%':>17} | {'Pohang nC/dom%':>15} | Gwangyang")
for ekm in [0.0, 0.5, 1.0, 2.0]:
    lab = run_hdbscan(xyz, MIN_CLUSTER, MIN_SAMPLES, cluster_selection_epsilon=ekm*1000.0, min_prob=MIN_PROB)
    t = LOC.assign(Cluster=lab)
    nC = len(set(lab)) - (1 if -1 in lab else 0); nN = 100*(lab==-1).mean()
    _,gnc,gdom = _share(t, [129.10,129.25,35.70,35.85]); _,pnc,pdom = _share(t, [129.30,129.40,36.02,36.13])
    gl = t[t.event_id.isin(GW)].Cluster; gw = "PASS" if (set(gl)-{-1} and gl.nunique()==1 and -1 not in set(gl)) else "split"
    print(f"{ekm:>6.1f} {nC:>7} {nN:>6.1f}% | {gnc:>6}/{gdom:>6.0f}%       | {pnc:>5}/{pdom:>5.0f}%      | {gw}")""")

    # ------------------------------------------------------------------ §5 Gwangyang verification
    md(r"""## 5. Gwangyang verification

The Gwangyang sequence (2021, ~15 km depth, ML≤2.2) is **6 events** in the 2010–2024 catalogue. It is
properly extracted iff those 6 events form a clean cluster. (Without the weak-member filter HDBSCAN
left a far 2023 outlier — 4.9 km away, 5.8 km deeper, membership probability 0.05 — attached as a
7th member; `MIN_PROB` trims it to noise so the cluster is the tight 6.) A nearby 2012 event at ~3 km
depth is in a different cluster — confirming the depth dimension matters.""")
    co(r"""GW = ["20210720161418","20210827002315","20210827220322","20210828133410","20210828133922","20210828234556"]
gd = LOC[LOC.event_id.isin(GW)]
print("Gwangyang events -> cluster:")
display(gd[["event_id","svi_lat","svi_lon","svi_dep","kma_mag","Cluster"]].sort_values("event_id"))
gl = set(gd.Cluster)
PASS = (len(gl) == 1) and (-1 not in gl)
cid = gd.Cluster.iloc[0]
print(f"\nGWANGYANG: {'PASS' if PASS else 'FAIL'} — {len(gd)} events, cluster label(s) {sorted(gl)}")
if PASS:
    print("\nGwangyang cluster summary row:")
    display(TBL[TBL.cluster == cid])
e2012 = LOC[LOC.event_id == "20121012191314"]
if len(e2012):
    print(f"nearby 2012 shallow event (depth {float(e2012.svi_dep.iloc[0]):.1f} km) -> cluster "
          f"{int(e2012.Cluster.iloc[0])} (separate from Gwangyang {int(cid)}: "
          f"{int(e2012.Cluster.iloc[0]) != int(cid)})")""")

    md(r"""### Gwangyang zoom — coloured by cluster""")
    co(r"""GREG = [127.69, 127.76, 34.96, 35.04]
z = LOC[_num(LOC.svi_lon).between(GREG[0],GREG[1]) & _num(LOC.svi_lat).between(GREG[2],GREG[3])]
zn = z[z.Cluster == -1]
PAL = ["dodgerblue3","green4","orange2","purple","cyan3","magenta3","gold2","brown"]
fig = pygmt.Figure()
with pygmt.config(FORMAT_GEO_MAP="ddd.xxF"):                 # finer ticks at this zoom
    fig.basemap(region=GREG, projection="M10c",
                frame=["WSne+tGwangyang area — by cluster", "xa0.02f0.01", "ya0.02f0.01"])
    fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60", resolution="f")
    if len(zn):
        fig.plot(x=_num(zn.svi_lon), y=_num(zn.svi_lat), style="c0.16c", fill="gray75",
                 pen="0.3p,black", label="noise")
    others = [c for c in sorted(set(z.Cluster) - {-1, int(cid)})]
    for k, lab in enumerate(others):                        # other clusters: distinct colours
        zz = z[z.Cluster == lab]
        fig.plot(x=_num(zz.svi_lon), y=_num(zz.svi_lat), style="c0.20c",
                 fill=PAL[k % len(PAL)], pen="0.4p,black", label=f"cluster {lab}")
    g = z[z.Cluster == int(cid)]                            # Gwangyang cluster highlighted (red stars)
    fig.plot(x=_num(g.svi_lon), y=_num(g.svi_lat), style="a0.5c", fill="red", pen="0.6p,black",
             label=f"Gwangyang cl.{int(cid)} (n={len(g)})")
    fig.legend(position="jTR+o0.2c", box="+gwhite@20+p0.5p")
    fig.basemap(map_scale="jBL+w2k+o0.4c/0.4c")
fig.savefig(os.path.join(FIGDIR, "03_gwangyang_clusters.png"), dpi=250)
fig.show(width=2000)""")

    # ------------------------------------------------------------------ §6 cluster deep-dive
    md(r"""## 6. Deep-dive — a shallow cluster (~37.19°N, 129.08°E), suspected mining-related

A compact, **very shallow** cluster in the eastern Gangwon mining belt: HypoSVI puts it at 0.1–1.9 km
depth, which is consistent with anthropogenic/induced seismicity (the working hypothesis). We
(1) magnify it and compare KMA / HYPOINVERSE / HypoSVI with 95% errors (using the area-of-interest
tool, `enlarge_aoi`), (2) compare HYPOINVERSE vs HypoSVI **depths** event-by-event, (3) compare their
**95% location-uncertainty distributions**, and (4) look at its **temporal evolution** —
time–magnitude, cumulative count, and the **hour-of-day (KST)** distribution — which *tests* (rather
than assumes) the origin.""")
    co(r"""from kma_absolute_location.aoi import enlarge_aoi
# locate the shallow cluster by position (robust to label renumbering if params change)
TLON, TLAT = 129.081, 37.191
near = LOC[_num(LOC.svi_lon).between(TLON-0.03, TLON+0.03) & _num(LOC.svi_lat).between(TLAT-0.03, TLAT+0.03) & (LOC.Cluster != -1)]
CID = int(near.Cluster.value_counts().idxmax())
cl = LOC[LOC.Cluster == CID].copy()
print(f"deep-dive cluster {CID}: n={len(cl)} | centroid {_num(cl.svi_lon).mean():.4f}E {_num(cl.svi_lat).mean():.4f}N "
      f"| {cl.event_id.min()[:8]}–{cl.event_id.max()[:8]}")
for meth, dc, ec in [("KMA","kma_dep",None), ("HYPOINVERSE","hinv_dep","hinv_erz"), ("HypoSVI","svi_dep","svi_erz")]:
    z = _num(cl[dc]); line = f"  {meth:12s} depth km: median {z.median():.2f}  range {z.min():.2f}–{z.max():.2f}"
    if ec: line += f"  | 95% erz median {1.96*_num(cl[ec]).median():.2f}"
    print(line)
ndef = int((_num(cl.kma_dep) == 10.0).sum())
print(f"  KMA depth = 10 km (default/fixed) for {ndef}/{len(cl)} events — KMA cannot resolve depth here.")""")

    md(r"""### Magnified map + 95% errors (KMA / HYPOINVERSE / HypoSVI)

Epicentres are drawn with **axis-aligned 95% error bars** (`err_style="bar"`) — cleaner than oriented
ellipses for a crowded cluster — and the depth sections are **focused to 0–5 km** (`depth_ylim`) so the
well-resolved shallow distribution isn't masked by the few events with large depth errors.""")
    co(r"""bb = [_num(cl.svi_lon).min()-0.02, _num(cl.svi_lon).max()+0.02,
      _num(cl.svi_lat).min()-0.02, _num(cl.svi_lat).max()+0.02]
_ = enlarge_aoi(bb, results=cl, methods=("KMA","HYPOINVERSE","HypoSVI"), erh=True, erz=True,
                err_style="bar", depth_ylim=(0, 5), defaulted=set(),
                title=f"Cluster {CID} (shallow)", figdir=FIGDIR, tag="cluster_deepdive")""")

    md(r"""### HYPOINVERSE vs HypoSVI depth (event by event)

KMA fixes these at ~10 km (off-scale). HYPOINVERSE resolves the shallow depth but with large,
unstable depth errors; HypoSVI's posterior depths are the tightest and most consistent.""")
    co(r"""hd = _num(cl.hinv_dep); sd = _num(cl.svi_dep)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=130)
ax[0].errorbar(hd, sd, xerr=1.96*_num(cl.hinv_erz), yerr=1.96*_num(cl.svi_erz), fmt="o", ms=4,
               alpha=0.5, mfc="tab:purple", mec="none", ecolor="0.75", elinewidth=0.5)
ax[0].plot([0,5],[0,5],"k--",lw=0.8); ax[0].set_xlim(0,5); ax[0].set_ylim(0,5); ax[0].set_aspect("equal","box")
ax[0].set_xlabel("HYPOINVERSE depth (km)"); ax[0].set_ylabel("HypoSVI depth (km)")
ax[0].set_title("Per-event depth (95% error bars)"); ax[0].grid(True, ls=":", lw=0.5, alpha=0.6)
bins = np.arange(0, 5.1, 0.25)
ax[1].hist(hd.clip(0,5), bins=bins, histtype="step", lw=1.8, color="tab:blue",
           label=f"HYPOINVERSE (med {hd.median():.2f}, {hd.min():.2f}–{hd.max():.2f} km)")
ax[1].hist(sd.clip(0,5), bins=bins, histtype="step", lw=1.8, color="tab:red",
           label=f"HypoSVI (med {sd.median():.2f}, {sd.min():.2f}–{sd.max():.2f} km)")
ax[1].set_xlabel("Focal depth (km)"); ax[1].set_ylabel("Number of events")
ax[1].set_title("Depth distribution (KMA fixed ~10 km, off-scale)"); ax[1].legend(fontsize=8, frameon=False)
ax[1].grid(True, ls=":", lw=0.5, alpha=0.6)
fig.suptitle(f"Cluster {CID}: HYPOINVERSE vs HypoSVI depth", y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "04_cluster_depth_compare.png"), dpi=180); plt.show()""")

    md(r"""### Location-uncertainty distributions — HYPOINVERSE vs HypoSVI (95%)

Per-event **95% horizontal** (joint semi-major) and **95% depth** uncertainty for this cluster, from
the same covariance used for the ellipses (`.prt` / `.svicov.csv`) — the convention of notebook 05 §6.
Here HYPOINVERSE is tighter **horizontally** while HypoSVI is tighter/more consistent in **depth**.""")
    co(r"""from kma_absolute_location.aoi import _harvest_cov
from kma_absolute_location import hyp_prt
COVc = _harvest_cov(cl.event_id.tolist(), os.path.join(BATCH, "runs"), "kim1983")
def _smaj(c, p):                                   # 95% horizontal semi-major (km)
    ee, en, nn = c.get(p+"ee"), c.get(p+"en"), c.get(p+"nn")
    if None in (ee, en, nn): return np.nan
    a, _, _ = hyp_prt.error_ellipse(ee, en, nn, 0.95); return a
def _dz(c, p):                                     # 95% depth half-width (km)
    zz = c.get(p+"zz")
    return 1.96*np.sqrt(zz) if zz is not None and np.isfinite(zz) else np.nan
recs = [COVc.get(e, {}) for e in cl.event_id]
hin_h = np.array([_smaj(r, "h_") for r in recs]); svi_h = np.array([_smaj(r, "s_") for r in recs])
hin_v = np.array([_dz(r, "h_") for r in recs]);   svi_v = np.array([_dz(r, "s_") for r in recs])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=130)
def _H(a, hh, ss, hi, step, lab):
    bins = np.arange(0, hi+step, step)
    for v, col, nm in [(hh, "tab:blue", "HYPOINVERSE"), (ss, "tab:red", "HypoSVI")]:
        v = v[np.isfinite(v)]
        a.hist(np.clip(v, 0, hi), bins=bins, histtype="step", lw=1.8, color=col,
               label=f"{nm} (median {np.median(v):.2f} km)" if len(v) else nm)
    a.set_xlabel(lab); a.set_ylabel("Number of events"); a.legend(fontsize=8, frameon=False)
    a.grid(True, ls=":", lw=0.5, alpha=0.6)
_H(ax[0], hin_h, svi_h, 8.0, 0.4, "95% horizontal semi-major (km)"); ax[0].set_title("Horizontal uncertainty (95%)")
_H(ax[1], hin_v, svi_v, 12.0, 0.5, "95% depth half-width (km)");     ax[1].set_title("Vertical depth uncertainty (95%)")
fig.suptitle(f"Cluster {CID}: location-uncertainty distributions — HYPOINVERSE vs HypoSVI", y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "06_cluster_error_hist.png"), dpi=180, bbox_inches="tight"); plt.show()""")

    md(r"""### Temporal evolution — time–magnitude, cumulative count, hour-of-day (KST)

Scheduled surface quarry **blasts** concentrate in **daytime working hours (08–18 KST)**; induced
rock failure (rockburst / mine collapse) and natural earthquakes do not. Together with the
accumulation curve (a steady multi-year rate vs an Omori aftershock decay), the hour-of-day **tests**
the origin instead of assuming it.""")
    co(r"""t_utc = pd.to_datetime(cl.event_id, format="%Y%m%d%H%M%S")
t_kst = t_utc + pd.Timedelta(hours=9)
mag = _num(cl.kma_mag)
order = np.argsort(t_kst.values)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)
ax[0].vlines(t_kst, 0, mag, color="0.7", lw=0.6); ax[0].scatter(t_kst, mag, s=14, c="tab:red", zorder=3)
ax[0].set_ylabel("Magnitude (M$_L$)"); ax[0].set_title("Time–magnitude"); ax[0].grid(True, ls=":", lw=0.5, alpha=0.6)
ts = np.sort(t_kst.values)
ax[1].step(ts, np.arange(1, len(ts)+1), where="post", color="tab:blue", lw=1.5)
ax[1].set_ylabel("Cumulative number"); ax[1].set_title("Cumulative events"); ax[1].grid(True, ls=":", lw=0.5, alpha=0.6)
hod = t_kst.dt.hour
ax[2].hist(hod, bins=np.arange(-0.5, 24.5, 1), color="tab:orange", edgecolor="k", lw=0.4)
ax[2].axvspan(8, 18, color="0.85", zorder=0, label="08–18 KST")
ax[2].set_xlim(-0.5, 23.5); ax[2].set_xlabel("Hour of day (KST)"); ax[2].set_ylabel("Number of events")
ax[2].set_title("Hour-of-day"); ax[2].legend(fontsize=8, frameon=False)
day = int(((hod >= 8) & (hod < 18)).sum())
fig.suptitle(f"Cluster {CID}: temporal evolution  ({day}/{len(cl)} events in 08–18 KST = {100*day/len(cl):.0f}%)", y=1.02)
for a in (ax[0], ax[1]):
    for lab in a.get_xticklabels(): lab.set_rotation(30); lab.set_ha("right")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "05_cluster_temporal.png"), dpi=180); plt.show()""")

    md(r"""**Reading this cluster.** The cumulative curve rises at a roughly steady multi-year rate
(not an Omori-type aftershock decay) and the events are persistently very shallow — together pointing
to *sustained, induced* activity rather than a single tectonic sequence. The hour-of-day, however, is
**not** concentrated in daytime working hours (the shaded 08–18 KST band is, if anything, a lull —
see the % in the title), so these are **not scheduled surface blasts**; if mining-related they are
more consistent with induced rock failure (rockbursts / collapse), which is not tied to working
hours. HypoSVI's tight, consistent shallow depths are what make this depth-dependent inference
possible — KMA fixes the depth at 10 km and HYPOINVERSE's depths scatter with large errors.""")

    md(r"""## 7. Summary

**Clustering.** HDBSCAN on the 3-D HypoSVI hypocentres (UTM metres; pure EOM; `min_cluster_size=3,
min_samples=3`; weak-member trim `min_prob=0.10`) splits the **11,677** located events into **1,169
clusters** (~72 % clustered, ~28 % noise; median cluster size 5). Per-event labels →
`hdbscan_clusters.csv`; per-cluster summary → `cluster_summary.csv`.

**Gwangyang verification — PASS.** The six 2021 Gwangyang events (~15 km depth) form one clean
cluster, separated from a nearby shallow 2012 event. A far 2023 outlier that HDBSCAN had left
attached as a **probability-0.05** member is removed by `MIN_PROB`, leaving the tight six (§5).

**Cluster 293 deep-dive (~37.19°N, 129.08°E; 107 events, 2018–2024; §6).**
- *Depth* — KMA fixes 105/107 at **10 km** (no depth resolution); HYPOINVERSE scatters **0.03–3.64 km**
  with large depth errors; **HypoSVI is tight at 0.12–1.90 km (median 0.68 km)** — the clearest gain
  of the re-determination here, and what makes any depth-based inference possible.
- *Origin* — the very shallow depths + a **steady multi-year accumulation** (not an Omori decay) are
  consistent with **sustained, induced** seismicity; but the hour-of-day is **night-biased** (~72 %
  in 18–08 KST), **not** the daytime pattern of scheduled surface blasts. So if mining-related, more
  likely induced rock failure (rockburst / collapse) than quarry blasting — the data *test*, and
  partly refute, a simple blasting hypothesis.

**Reproduce / tune.** `./cluster_seismicity.sh` rebuilds and executes this notebook end-to-end. Adjust
the top-of-notebook knobs — `MIN_CLUSTER`, `MIN_SAMPLES`, `EPSILON_KM` (consolidate large sequences),
`MIN_PROB` (fringe trimming) — and change the §6 target coordinates to deep-dive another cluster. PCA
fault geometry (`clustering.get_fault_geometry`) is deferred until after a relative/HypoDD relocation.""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "08_hdbscan_clusters.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the HDBSCAN clustering notebook.")
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    path = build(a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=1800)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
