"""Build `05_kma_catalog_summary.ipynb` — the results capstone of the KMA absolute relocation.

Summarises *what the re-determination gained* over the published KMA catalogue, comparing
KMA / HYPOINVERSE / HypoSVI for the full 2010-2024 Phase B run (`runs/kma_batch/results_final.csv`,
located 11,677; well-determined subset `results_good.csv`). Six figures:

  1. PyGMT 3-panel peninsula map (KMA | HYPOINVERSE | HypoSVI), epicentres coloured by depth — ALL located.
  2. Same, restricted to the WELL-DETERMINED subset.
  3. Focal-depth histogram comparison (matplotlib).
  4. Yearly distribution of located events (matplotlib).
  5. PyGMT 3-panel peninsula map with EXACT-size oriented 95% error ellipses per method
     (HYPOINVERSE from the `.prt` covariance, HypoSVI from its `.svicov.csv` posterior; KMA = no
     uncertainty). True scale, no zoom/exaggeration.
  6. 95% location-uncertainty histograms (horizontal semi-major + depth half-width) — HYPOINVERSE
     vs HypoSVI (matplotlib).

Conventions (project): PyGMT for spatial maps, matplotlib for statistics, Helvetica, sentence-case.
KMA depths that were originally blank (seeded at 10 km in the run) are EXCLUDED from KMA depth
statistics/colouring; their count is reported. Mirrors the builder pattern of `build_loc_compare_nb`.
"""
import os

import nbformat as nbf

from kma_absolute_location import PROJECT_DIR

_DEFAULT_OUT = os.path.join(PROJECT_DIR, "notebooks")
_DEFAULT_CATALOG = "/home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv"


def _cells(catalog: str, start: str, end: str, velmodel: str):
    nb = nbf.v4.new_notebook()
    C = []
    def md(s): C.append(nbf.v4.new_markdown_cell(s))
    def co(s): C.append(nbf.v4.new_code_cell(
        s.replace("__PROJECT__", PROJECT_DIR).replace("__CATALOG__", catalog)
         .replace("__START__", start).replace("__END__", end).replace("__VELMODEL__", velmodel)))

    md(r"""# KMA absolute relocation — what we gained (2010–2024)

Absolute hypocentres for every KMA-catalogue event 2010–2024, **independently re-picked and
re-located** with two absolute locators and compared against the operational KMA catalogue:

| | locator | uncertainty |
|---|---|---|
| **KMA** | operational catalogue | none published |
| **HYPOINVERSE** | Fortran `hyp1.40`, formal least-squares | `.prt` covariance (1-σ → 95% joint) |
| **HypoSVI** | EikoNet + SVGD posterior (GPU) | SVGD posterior covariance |

Six figures: (1) epicentres by depth — all located; (2) the same for well-determined events;
(3) focal-depth histograms; (4) yearly counts; (5) **exact-size oriented 95% error ellipses** per
method; (6) **95% location-uncertainty histograms** (horizontal + depth) for HYPOINVERSE vs HypoSVI.
Spatial maps use **PyGMT**; statistics use **matplotlib**. KMA depths that were originally blank
(seeded at 10 km during the run) are **excluded** from KMA depth statistics/colouring.""")

    # ------------------------------------------------------------------ setup
    co(r"""import os, sys
sys.path.insert(0, r"__PROJECT__")            # for kma_absolute_location.hyp_prt
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pygmt
from obspy import UTCDateTime
from IPython.display import display
from kma_absolute_location import hyp_prt

PROJECT  = r"__PROJECT__"
CATALOG  = r"__CATALOG__"
VELMODEL = "__VELMODEL__"
BATCH    = os.path.join(PROJECT, "runs", "kma_batch")
RUNS_DIR = os.path.join(BATCH, "runs")
FIGDIR   = os.path.join(PROJECT, "notebooks", "figs_summary")
os.makedirs(FIGDIR, exist_ok=True)

# Helvetica for matplotlib (graceful fallback) — matches the project plot-style convention.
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
pygmt.config(FONT_TITLE="11p,Helvetica-Bold", FONT_HEADING="12p,Helvetica-Bold",
             FONT_ANNOT_PRIMARY="7p", FONT_LABEL="9p", MAP_TITLE_OFFSET="5p",
             MAP_FRAME_TYPE="plain", FORMAT_GEO_MAP="ddd.xF")
print("pygmt", pygmt.__version__)""")

    co(r"""# --- results (one row per event; event_id as string) ---
df  = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
good = pd.read_csv(os.path.join(BATCH, "results_good.csv"), dtype={"event_id": str})
LOC = df[df.status == "located"].copy()
GOOD_IDS = set(good.event_id)
print(f"{len(df)} events | located {len(LOC)} | well-determined {len(good)}")

# --- KMA depths originally blank (seeded at 10 km in the run) -> EXCLUDE from KMA depth use ---
# Re-derive the SAME UTC event_id key as catalog_batch.load_kma_catalog (KMA time is KST = UTC+9h).
_raw = pd.read_csv(CATALOG); _raw.columns = [c.strip().lower() for c in _raw.columns]
_raw = _raw.dropna(subset=["time", "latitude", "longitude"]).copy()
_raw["kst"] = _raw["time"].map(lambda t: UTCDateTime(str(t).replace(" ", "T")))
_raw["event_id"] = _raw["kst"].map(lambda k: (k - 9 * 3600).strftime("%Y%m%d%H%M%S"))
_raw["depth_raw"] = pd.to_numeric(_raw["depth"], errors="coerce")
DEFAULTED = set(_raw.loc[_raw["depth_raw"].isna(), "event_id"])
n_excl = LOC.event_id.isin(DEFAULTED).sum()
print(f"KMA depth originally blank (seeded 10 km, excluded from KMA depth stats): {n_excl} of {len(LOC)} located")""")

    co(r"""# --- shared scales + plotting helpers (reused by Fig 1, 2, 5) ---
def _num(s): return pd.to_numeric(s, errors="coerce")

# peninsula extent from the located cloud (robust percentiles + margin), capped to a sane box
_lon = _num(LOC.hinv_lon); _lat = _num(LOC.hinv_lat)
REGION = [max(124.0, np.nanpercentile(_lon, 0.5) - 0.4), min(132.0, np.nanpercentile(_lon, 99.5) + 0.4),
          max(33.0,  np.nanpercentile(_lat, 0.5) - 0.4), min(40.0,  np.nanpercentile(_lat, 99.5) + 0.4)]
# shared depth colour range (0 -> ~98th pct of all re-determined depths)
_alldep = np.concatenate([_num(LOC.hinv_dep).values, _num(LOC.svi_dep).values])
DMIN, DMAX = 0.0, float(np.ceil(np.nanpercentile(_alldep, 98) / 5.0) * 5.0)
print(f"REGION {np.round(REGION,2)}  depth scale 0–{DMAX:.0f} km")

# Uniform event-circle size (same on every map, incl. the error-ellipse map). Maps are laid out with
# shift_origin (NOT fig.subplot): each is GMT's OWN natural Mercator height, so the drawn map fills
# its frame exactly — a subplot cell with a guessed height letterboxes the map (white band at top).
PANEL, GAP, CIRC = 7.0, 1.3, "0.10c"          # cm: per-map width, inter-map gap, circle diameter
SHOW_W = 3000                                  # inline display width (px) for every PyGMT map
_SIDES = {0: "WSne", 1: "wSne", 2: "wSnE"}     # only the leftmost panel keeps Y annotations
print(f"panel width {PANEL:.1f} cm | circle {CIRC} | display width {SHOW_W}px")

def _row_origins(fig, j, curx):
    # shift the plot origin to panel j's left edge; return the new current-x
    tx = j * (PANEL + GAP)
    if tx != curx:
        fig.shift_origin(xshift=f"{tx-curx}c")
    return tx

def three_panel_map(panels, suptitle, outpng):
    # panels = [(title, lon, lat, depth, mag), ...] (KMA, HYPOINVERSE, HypoSVI); mag unused (fixed CIRC).
    # Draw order (0,2,1) leaves the CENTRE panel current so colorbar "JBC" centres under the whole row.
    print(suptitle)
    fig = pygmt.Figure()
    pygmt.makecpt(cmap="viridis", series=[DMIN, DMAX], reverse=True)
    curx = 0.0
    for j in (0, 2, 1):
        ttl, lon, lat, dep, mag = panels[j]
        curx = _row_origins(fig, j, curx)
        fig.basemap(region=REGION, projection=f"M{PANEL}c",
                    frame=[f"{_SIDES[j]}+t{ttl}", "xa2f1", "ya1f0.5"])
        fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
        lon = _num(pd.Series(lon)); lat = _num(pd.Series(lat)); dep = _num(pd.Series(dep))
        m = (np.isfinite(lon) & np.isfinite(dep)).values
        fig.plot(x=lon.values[m], y=lat.values[m], fill=dep.values[m], cmap=True,
                 style=f"c{CIRC}", pen="0.1p,gray30", transparency=35)
        fig.basemap(map_scale="jBL+w100k+o0.4c/0.4c")
    fig.colorbar(position="JBC+w9c/0.3c+h+o0c/1.2c", frame=["xaf+lFocal depth (km)"], cmap=True)
    fig.savefig(outpng, dpi=250)
    print("wrote", outpng)
    return fig""")

    # ------------------------------------------------------------------ §0
    md(r"""## 0. Headline numbers""")
    co(r"""vc = df.status.value_counts()
def _med(col):
    v = _num(LOC[col]).dropna(); return float(np.median(v)) if len(v) else np.nan
print(f"Total events            : {len(df)}")
print(f"  located (both)        : {int(vc.get('located',0))}")
print(f"  no_stations           : {int(vc.get('no_stations',0))}  (N. Korea / offshore — benign)")
print(f"  hinv_only / svi_only  : {int(vc.get('hinv_only',0))} / {int(vc.get('svi_only',0))}")
print(f"  no_location           : {int(vc.get('no_location',0))}")
print(f"  error                 : {int(vc.get('error',0))}")
print(f"Well-determined         : {len(good)}  (num>=6, gap<=180, rms<=0.5, erh<=2.0)")
print(f"KMA depth excluded      : {n_excl}  (originally blank, seeded at 10 km)")
print()
print(f"{'comparison':22s}{'median horiz (km)':>20s}{'median depth (km)':>20s}")
for col_h, col_z, lab in [("dH_hinv_svi_km","dZ_hinv_svi_km","HYPOINVERSE vs HypoSVI"),
                          ("dH_hinv_kma_km","dZ_hinv_kma_km","HYPOINVERSE vs KMA")]:
    print(f"{lab:22s}{_med(col_h):>20.3f}{_med(col_z):>20.3f}")
display(vc.rename("count").to_frame())""")

    # ------------------------------------------------------------------ §1
    md(r"""## 1. Epicentres coloured by depth — all located events

KMA (left, originally-blank depths excluded) vs **HYPOINVERSE** (centre) vs **HypoSVI** (right).
Uniform circle size (same on every map), coloured by focal depth on a shared scale.""")
    co(r"""KMA_real = LOC[~LOC.event_id.isin(DEFAULTED)]
fig1 = three_panel_map([
    ("KMA",         KMA_real.kma_lon,  KMA_real.kma_lat,  _num(KMA_real.kma_dep),  KMA_real.kma_mag),
    ("HYPOINVERSE", LOC.hinv_lon,      LOC.hinv_lat,      _num(LOC.hinv_dep),      LOC.kma_mag),
    ("HypoSVI",     LOC.svi_lon,       LOC.svi_lat,       _num(LOC.svi_dep),       LOC.kma_mag),
], f"Located epicentres by focal depth — all located events (n={len(LOC)})",
   os.path.join(FIGDIR, "01_map_all_depth.png"))
fig1.show(width=SHOW_W)""")

    # ------------------------------------------------------------------ §2
    md(r"""## 2. Epicentres coloured by depth — well-determined events

Same three panels restricted to the well-determined subset (`num≥6, gap≤180, rms≤0.5, erh≤2.0`),
where the re-determined depths are most reliable.""")
    co(r"""GD = LOC[LOC.event_id.isin(GOOD_IDS)]
GD_real = GD[~GD.event_id.isin(DEFAULTED)]
fig2 = three_panel_map([
    ("KMA",         GD_real.kma_lon, GD_real.kma_lat, _num(GD_real.kma_dep), GD_real.kma_mag),
    ("HYPOINVERSE", GD.hinv_lon,     GD.hinv_lat,     _num(GD.hinv_dep),     GD.kma_mag),
    ("HypoSVI",     GD.svi_lon,      GD.svi_lat,      _num(GD.svi_dep),      GD.kma_mag),
], f"Located epicentres by focal depth — well-determined events (n={len(GD)})",
   os.path.join(FIGDIR, "02_map_good_depth.png"))
fig2.show(width=SHOW_W)""")

    # ------------------------------------------------------------------ §3
    md(r"""## 3. Focal-depth distribution — KMA vs HYPOINVERSE vs HypoSVI

KMA operational depths (originally-blank/10-km-seeded events excluded) are coarse and often fixed;
the re-determined HYPOINVERSE and HypoSVI depths resolve the seismogenic-depth distribution.""")
    co(r"""bins = np.arange(0, 41, 2.0)
kma_d = _num(KMA_real.kma_dep).dropna()
hin_d = _num(LOC.hinv_dep).dropna(); svi_d = _num(LOC.svi_dep).dropna()
fig, ax = plt.subplots(figsize=(8.5, 5), dpi=130)
for d, c, lab in [(kma_d, "tab:green", "KMA"), (hin_d, "tab:blue", "HYPOINVERSE"), (svi_d, "tab:red", "HypoSVI")]:
    ax.hist(np.clip(d, 0, 40), bins=bins, histtype="step", lw=1.8, color=c,
            label=f"{lab}  (median {np.median(d):.1f} km, n={len(d)})")
ax.set_xlabel("Focal depth (km)"); ax.set_ylabel("Number of events")
ax.set_title("Focal-depth distribution by method")
ax.legend(frameon=False); ax.grid(True, ls=":", lw=0.5, alpha=0.6)
ax.text(0.98, 0.55, f"KMA: {n_excl} events without a published depth (seeded 10 km) excluded",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.35")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "03_depth_histograms.png"), dpi=200); plt.show()""")

    # ------------------------------------------------------------------ §4
    md(r"""## 4. Yearly distribution of located events

Located events per calendar year (UTC), with the KMA-catalogue total (all attempted) as context.
The 2016 (Gyeongju) and 2017 (Pohang) sequences dominate.""")
    co(r"""yr_all = df.event_id.str[:4]
yr_loc = LOC.event_id.str[:4]
years = [str(y) for y in range(int(yr_all.min()), int(yr_all.max()) + 1)]
n_all = yr_all.value_counts().reindex(years, fill_value=0)
n_loc = yr_loc.value_counts().reindex(years, fill_value=0)
fig, ax = plt.subplots(figsize=(9.5, 5), dpi=130)
ax.bar(years, n_loc.values, color="tab:blue", label="Located")
ax.plot(years, n_all.values, "-o", color="0.3", ms=4, lw=1.2, label="KMA catalogue (attempted)")
for x, (nl, na) in enumerate(zip(n_loc.values, n_all.values)):
    if na: ax.text(x, nl + max(n_all.values)*0.01, f"{100*nl/na:.0f}%", ha="center", va="bottom", fontsize=7, color="0.3")
ax.set_xlabel("Year (UTC)"); ax.set_ylabel("Number of events")
ax.set_title("Located events per year (label = located fraction)")
ax.legend(frameon=False); ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "04_yearly_counts.png"), dpi=200); plt.show()""")

    # ------------------------------------------------------------------ §5a cov aggregation
    md(r"""## 5. Exact-size oriented 95% error ellipses

Per-event **oriented 95% joint horizontal error ellipses** (k = √χ²₂ = 2.448), drawn at **exact
true geographic size** (km) on the peninsula map — no zoom, no exaggeration. HYPOINVERSE ellipses
come from the formal `.prt` covariance, HypoSVI from its SVGD **posterior** covariance
(`.svicov.csv`). KMA has no published uncertainty (points only). At ~800 km map width a ~1 km
ellipse is intentionally sub-millimetre — the honest scale. First we aggregate per-event covariance
(cached to `covariance_summary.csv`).""")
    co(r"""COVCSV = os.path.join(BATCH, "covariance_summary.csv")
def _harvest_cov():
    # Per located event: HINV horizontal+vertical covariance from the .prt, HypoSVI from .svicov.csv.
    rows = []
    ids = LOC.event_id.tolist()
    for k, eid in enumerate(ids):
        prt = os.path.join(RUNS_DIR, eid, "1.HypoInv", VELMODEL, f"Ev{eid}.prt")
        rec = {"event_id": eid}
        if os.path.exists(prt):
            P = hyp_prt.parse_prt(prt)
            if len(P):
                r = P.iloc[0]
                rec.update(h_ee=r.cov_ee, h_en=r.cov_en, h_nn=r.cov_nn, h_zz=r.cov_zz)
        sv = os.path.join(RUNS_DIR, eid, "hyposvi_run", "1.HypoInv", VELMODEL, f"Ev{eid}.svicov.csv")
        if os.path.exists(sv):
            s = pd.read_csv(sv).iloc[0]
            rec.update(s_ee=s.cov_ee, s_en=s.cov_en, s_nn=s.cov_nn, s_zz=s.cov_zz)
        rows.append(rec)
        if (k + 1) % 2000 == 0: print(f"  parsed {k+1}/{len(ids)}")
    return pd.DataFrame(rows)

COV = pd.read_csv(COVCSV, dtype={"event_id": str}) if os.path.exists(COVCSV) else None
if COV is None or "h_zz" not in COV.columns:          # (re)harvest if absent or missing cov_zz
    print("harvesting per-event covariance (incl. cov_zz) from .prt + .svicov.csv ...")
    COV = _harvest_cov(); COV.to_csv(COVCSV, index=False)
print(f"covariance: {len(COV)} events (HINV {COV['h_ee'].notna().sum()}, SVI {COV['s_ee'].notna().sum()})")""")

    # ------------------------------------------------------------------ §5b fig5
    co(r"""# Build [lon, lat, azimuth_CW_from_N, major_km, minor_km] ellipse tables for PyGMT style="E".
def ellipse_rows(loc_df, cov_df, ee, en, nn, latcol, loncol):
    M = loc_df.merge(cov_df[["event_id", ee, en, nn]], on="event_id", how="inner")
    out = []
    for _, r in M.iterrows():
        a, b, ang = hyp_prt.error_ellipse(float(r[ee]), float(r[en]), float(r[nn]), 0.95)
        if not np.isfinite(a): continue
        out.append((float(r[loncol]), float(r[latcol]), 90.0 - ang, 2.0 * a, 2.0 * b, float(r[loncol])))
    arr = np.array([o[:5] for o in out]) if out else np.empty((0, 5))
    return arr

E_hin = ellipse_rows(LOC, COV, "h_ee", "h_en", "h_nn", "hinv_lat", "hinv_lon")
E_svi = ellipse_rows(LOC, COV, "s_ee", "s_en", "s_nn", "svi_lat", "svi_lon")
print(f"ellipses: HYPOINVERSE {len(E_hin)}, HypoSVI {len(E_svi)} (exact km scale)")

print(f"Oriented 95% error ellipses — exact true scale (n_located={len(LOC)})")
K = LOC[~LOC.event_id.isin(DEFAULTED)]
# panel index -> spec. 0=KMA (points only, no uncertainty); 1=HYPOINVERSE, 2=HypoSVI (ellipses).
SPEC = {
    0: dict(ttl="KMA (no uncertainty)",      E=None,  lon=_num(K.kma_lon),    lat=_num(K.kma_lat),    dep=_num(K.kma_dep),    col=None),
    1: dict(ttl="HYPOINVERSE (formal 95%)",  E=E_hin, lon=_num(LOC.hinv_lon), lat=_num(LOC.hinv_lat), dep=_num(LOC.hinv_dep), col="0.4p,blue3"),
    2: dict(ttl="HypoSVI (posterior 95%)",   E=E_svi, lon=_num(LOC.svi_lon),  lat=_num(LOC.svi_lat),  dep=_num(LOC.svi_dep),  col="0.4p,red3"),
}
fig = pygmt.Figure()
pygmt.makecpt(cmap="viridis", series=[DMIN, DMAX], reverse=True)
curx = 0.0
for j in (0, 2, 1):                            # centre panel last -> JBC colorbar centres on the row
    s = SPEC[j]
    curx = _row_origins(fig, j, curx)
    fig.basemap(region=REGION, projection=f"M{PANEL}c", frame=[f"{_SIDES[j]}+t{s['ttl']}", "xa2f1", "ya1f0.5"])
    fig.coast(land="245", water="220/233/245", shorelines="0.4p,gray60")
    fig.plot(x=s["lon"], y=s["lat"], fill=s["dep"], cmap=True, style=f"c{CIRC}",
             pen=("0.1p,gray30" if j == 0 else None), transparency=(35 if j == 0 else 40))
    if s["E"] is not None and len(s["E"]):
        fig.plot(data=s["E"], style="E", pen=s["col"])      # azimuth CW from N, axes in km (exact)
    fig.basemap(map_scale="jBL+w100k+o0.4c/0.4c")
fig.colorbar(position="JBC+w9c/0.3c+h+o0c/1.2c", frame=["xaf+lFocal depth (km)"], cmap=True)
fig.savefig(os.path.join(FIGDIR, "05_map_error_ellipses.png"), dpi=250)
fig.show(width=SHOW_W)""")

    # ------------------------------------------------------------------ §6 error histograms
    md(r"""## 6. Location-uncertainty distributions — HYPOINVERSE vs HypoSVI

Distributions of the per-event **95% location uncertainty** for the two locators (KMA publishes
none), from the same covariance used for the ellipses: **horizontal** = 95% joint semi-major
(`k=√χ²₂=2.448`); **vertical** = 95% depth half-width (`1.96·√cov_zz`). HypoSVI's posterior is
systematically wider than HYPOINVERSE's formal least-squares covariance.""")
    co(r"""# 95% uncertainty per event from the covariance (vectorised semi-major + depth half-width).
def _smaj95(ee, en, nn):
    ee, en, nn = (_num(pd.Series(v)).values for v in (ee, en, nn))
    tr = ee + nn; d = np.hypot((ee - nn) / 2.0, en)
    return 2.448 * np.sqrt(np.maximum(tr / 2.0 + d, 0.0))         # k=sqrt(chi2.ppf(.95,2))
hin_h = _smaj95(COV.h_ee, COV.h_en, COV.h_nn);  svi_h = _smaj95(COV.s_ee, COV.s_en, COV.s_nn)
hin_v = 1.96 * np.sqrt(np.maximum(_num(COV.h_zz).values, 0.0))    # 95% depth half-width (km)
svi_v = 1.96 * np.sqrt(np.maximum(_num(COV.s_zz).values, 0.0))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=130)
def _hist(a, hh, ss, hi, step, lab):
    bins = np.arange(0, hi + step, step)
    for v, c, name in [(hh, "tab:blue", "HYPOINVERSE"), (ss, "tab:red", "HypoSVI")]:
        v = v[np.isfinite(v)]
        a.hist(np.clip(v, 0, hi), bins=bins, histtype="step", lw=1.8, color=c,
               label=f"{name}  (median {np.median(v):.2f} km, n={len(v)})")
    a.set_xlabel(lab); a.set_ylabel("Number of events"); a.legend(frameon=False)
    a.grid(True, ls=":", lw=0.5, alpha=0.6)
_hist(ax[0], hin_h, svi_h, 5.0, 0.2, "95% horizontal semi-major (km)"); ax[0].set_title("Horizontal location uncertainty (95%)")
_hist(ax[1], hin_v, svi_v, 20.0, 0.5, "95% depth half-width (km)");     ax[1].set_title("Vertical depth uncertainty (95%)")
fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "06_error_histograms.png"), dpi=200, bbox_inches="tight"); plt.show()
for lab, hh, ss in [("horizontal", hin_h, svi_h), ("depth", hin_v, svi_v)]:
    print(f"median 95% {lab:10s}: HYPOINVERSE {np.nanmedian(hh):.2f} km | HypoSVI {np.nanmedian(ss):.2f} km")""")

    md(r"""### Takeaway

- **Two independent absolute locators** (formal least-squares vs Bayesian SVGD posterior) on the
  same PhaseNet+ picks agree to a few hundred metres horizontally — strong mutual validation of the
  re-determined catalogue, and a genuine improvement in *quantified* uncertainty over KMA.
- **Depth** is the largest gain: KMA depths are coarse/often fixed, whereas HYPOINVERSE and HypoSVI
  resolve the seismogenic-depth distribution (§3).
- **Error ellipses** at exact scale (§5) and the **uncertainty histograms** (§6) are honest about
  precision: HypoSVI's posterior is wider than HYPOINVERSE's formal covariance, especially where
  depth trades off against epicentre.
- Filter to the **well-determined subset** (§2) for analyses that need the tightest locations.""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(catalog: str = _DEFAULT_CATALOG, start: str = "2010-01-01", end: str = "2024-12-31",
          velmodel: str = "kim1983", out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells(catalog, start, end, velmodel)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "05_kma_catalog_summary.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the KMA absolute-relocation summary notebook.")
    ap.add_argument("--catalog", default=_DEFAULT_CATALOG, help="original KMA catalog CSV (for blank-depth detection)")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--velmodel", default="kim1983", choices=("kim1983", "kim2011"))
    ap.add_argument("--out", default=_DEFAULT_OUT, help="output dir for the notebook")
    ap.add_argument("--no-exec", action="store_true", help="build the .ipynb but do not execute it")
    a = ap.parse_args(argv)
    path = build(a.catalog, a.start, a.end, a.velmodel, a.out)
    if not a.no_exec:
        from kma_absolute_location.locate_compare import _execute_notebook
        print("executing (headless) ...")
        _execute_notebook(path, timeout=3600)
        print(f"executed -> {path}")
    return path


if __name__ == "__main__":
    main()
