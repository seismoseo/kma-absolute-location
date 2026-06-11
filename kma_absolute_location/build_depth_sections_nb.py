"""Build `06_depth_structure.ipynb` — depth structure of the re-determined KMA seismicity.

Two ways of looking at depth, comparing KMA / HYPOINVERSE / HypoSVI, each in an all-located and a
well-determined version:

  - **Depth-binned event maps** — the peninsula for six depth bins (<5, 5–10, …, 25–30 km), a grid
    of 6 rows (bins) × 3 columns (methods). (PyGMT.)
  - **Depth cross-sections** — overlapping ±0.25° swaths along every 0.5° latitude and longitude
    line; each method's events with 95% depth error bars. (matplotlib.)

Conventions (verified, must match the delivered notebooks):
  HINV depth 95% half-width = 1.96·hinv_erz (hinv_erz ≈ √cov_zz = σ_z).
  HypoSVI depth 95% half-width = 1.96·√(svi cov_zz) from the `.svicov.csv` sidecar — NOT svi_erz
  (svi_erz ≈ 1.64·σ_z, a different KDE half-width). KMA: no uncertainty.

Spatial maps use PyGMT (shift_origin layout so frame == map), statistics use matplotlib; Helvetica,
sentence-case. Mirrors the builder pattern of `build_summary_nb`.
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

    md(r"""# KMA absolute relocation — depth structure (2010–2024)

Depth of the re-determined seismicity, comparing **KMA / HYPOINVERSE / HypoSVI** two ways, each
shown for **all located** events and for the **well-determined** subset:

1. **Depth-binned event maps** — the peninsula for six bins (`<5, 5–10, 10–15, 15–20, 20–25,
   25–30 km`), a grid of 6 rows (bins) × 3 columns (methods).
2. **Depth cross-sections** — overlapping ±0.25° swaths along every 0.5° latitude and longitude
   line, with each method's events and **95% depth error bars**.

**Depth uncertainty (95% half-width):** HYPOINVERSE `1.96·erz`; HypoSVI `1.96·√(posterior cov_zz)`
(from the SVGD covariance sidecar — *not* its scalar `erz`); KMA has none. Spatial maps use PyGMT,
sections use matplotlib. KMA depths that were originally blank (seeded 10 km) are excluded.""")

    # ------------------------------------------------------------------ setup
    co(r"""import os, sys, glob
sys.path.insert(0, r"__PROJECT__")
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
FIGDIR   = os.path.join(PROJECT, "notebooks", "figs_depth")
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
pygmt.config(FONT_TITLE="10p,Helvetica-Bold", FONT_HEADING="11p,Helvetica-Bold",
             FONT_ANNOT_PRIMARY="6p", FONT_LABEL="8p", MAP_TITLE_OFFSET="4p",
             MAP_FRAME_TYPE="plain", FORMAT_GEO_MAP="ddd.xF")
def _num(s): return pd.to_numeric(s, errors="coerce")
print("pygmt", pygmt.__version__)""")

    co(r"""# --- results + well-determined subset + blank-KMA-depth exclusion ---
df  = pd.read_csv(os.path.join(BATCH, "results_final.csv"), dtype={"event_id": str})
good = pd.read_csv(os.path.join(BATCH, "results_good.csv"), dtype={"event_id": str})
LOC = df[df.status == "located"].copy()
GOOD_IDS = set(good.event_id)

_raw = pd.read_csv(CATALOG); _raw.columns = [c.strip().lower() for c in _raw.columns]
_raw = _raw.dropna(subset=["time", "latitude", "longitude"]).copy()
_raw["kst"] = _raw["time"].map(lambda t: UTCDateTime(str(t).replace(" ", "T")))
_raw["event_id"] = _raw["kst"].map(lambda k: (k - 9 * 3600).strftime("%Y%m%d%H%M%S"))
_raw["depth_raw"] = pd.to_numeric(_raw["depth"], errors="coerce")
DEFAULTED = set(_raw.loc[_raw["depth_raw"].isna(), "event_id"])
print(f"located {len(LOC)} | well-determined {len(GOOD_IDS & set(LOC.event_id))} | "
      f"KMA blank-depth excluded {LOC.event_id.isin(DEFAULTED).sum()}")""")

    co(r"""# --- harvest HypoSVI posterior cov_zz once (depth error bars) -> cached svi_depth_sigma.csv ---
# svi_erz is NOT sigma_z (it is ~1.64*sigma_z); the depth-95 bar must use 1.96*sqrt(cov_zz), the same
# convention the comparison/summary notebooks use. cov_zz lives in each event's .svicov.csv sidecar.
SZCACHE = os.path.join(BATCH, "svi_depth_sigma.csv")
if os.path.exists(SZCACHE):
    SZ = pd.read_csv(SZCACHE, dtype={"event_id": str})
    print(f"loaded cached svi depth sigma: {len(SZ)} events")
else:
    rows = []
    ids = LOC.event_id.tolist()
    for k, eid in enumerate(ids):
        sv = os.path.join(RUNS_DIR, eid, "hyposvi_run", "1.HypoInv", VELMODEL, f"Ev{eid}.svicov.csv")
        sz = np.nan
        if os.path.exists(sv):
            try:
                sz = float(np.sqrt(max(float(pd.read_csv(sv).iloc[0].cov_zz), 0.0)))
            except Exception:
                sz = np.nan
        rows.append({"event_id": eid, "svi_sz": sz})
        if (k + 1) % 2000 == 0: print(f"  harvested {k+1}/{len(ids)}")
    SZ = pd.DataFrame(rows)
    SZ.to_csv(SZCACHE, index=False)
    print(f"wrote {SZCACHE}: {SZ.svi_sz.notna().sum()}/{len(SZ)} with posterior cov_zz")

LOC = LOC.merge(SZ, on="event_id", how="left")
# 95% depth half-widths (km)
LOC["hz95"] = 1.96 * _num(LOC.hinv_erz)
LOC["sz95"] = 1.96 * _num(LOC.svi_sz)""")

    co(r"""# --- shared constants + the shift_origin map-layout helpers (frame == map; no subplot) ---
ALL  = LOC
GOOD = LOC[LOC.event_id.isin(GOOD_IDS)]
def KMA_real(d): return d[~d.event_id.isin(DEFAULTED)]      # drop seeded-10km KMA depths

_lon = _num(LOC.hinv_lon); _lat = _num(LOC.hinv_lat)
REGION = [max(124.0, np.nanpercentile(_lon, 0.5) - 0.4), min(132.0, np.nanpercentile(_lon, 99.5) + 0.4),
          max(33.0,  np.nanpercentile(_lat, 0.5) - 0.4), min(40.0,  np.nanpercentile(_lat, 99.5) + 0.4)]
DMIN, DMAX = 0.0, 30.0
SHOW_W = 3000
BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30)]
LATS = np.round(np.arange(33.0, REGION[3] + 1e-6, 0.5), 2)      # latitude section lines
LONS = np.round(np.arange(124.5, REGION[1] + 1e-6, 0.5), 2)     # longitude section lines
HALF, MIN_SEC, SECDEP = 0.25, 15, 35.0                          # swath half-width, min events, section depth axis
METH = [("KMA", "kma_lon", "kma_lat", "kma_dep"),
        ("HYPOINVERSE", "hinv_lon", "hinv_lat", "hinv_dep"),
        ("HypoSVI", "svi_lon", "svi_lat", "svi_dep")]
COLORS = dict(KMA="tab:green", HYPOINVERSE="tab:blue", HypoSVI="tab:red")
def _merc(d): return np.log(np.tan(np.pi / 4 + np.radians(d) / 2))
print(f"REGION {np.round(REGION,2)} | lat sections {list(LATS)} | lon sections {list(LONS)}")""")

    # ------------------------------------------------------------------ §1 key map
    md(r"""## 1. Where the cross-sections cut

Peninsula with all located epicentres (faint) and the 0.5°-spaced latitude / longitude section
lines. Each line below is a ±0.25° swath (so adjacent sections overlap).""")
    co(r"""fig = pygmt.Figure()
PW = 11.0
fig.basemap(region=REGION, projection=f"M{PW}c", frame=["WSne", "xa1f0.5", "ya1f0.5"])
fig.coast(land="245", water="220/233/245", shorelines="0.5p,gray55")
fig.plot(x=_num(ALL.hinv_lon), y=_num(ALL.hinv_lat), style="c0.04c", fill="gray40", transparency=70)
for la in LATS:
    fig.plot(x=[REGION[0], REGION[1]], y=[la, la], pen="0.6p,orange3,--")
for lo in LONS:
    fig.plot(x=[lo, lo], y=[REGION[2], REGION[3]], pen="0.6p,purple,--")
fig.basemap(map_scale="jBL+w100k+o0.4c/0.4c")
fig.savefig(os.path.join(FIGDIR, "01_section_key.png"), dpi=200)
fig.show(width=2000)""")

    # ------------------------------------------------------------------ binned-maps grid helper
    co(r"""# Grid of depth-binned maps: 6 rows (depth bins) x 3 cols (KMA|HYPOINVERSE|HypoSVI), shift_origin
# layout (each map is GMT's own natural height -> frame == map). Draw order puts the bottom-centre
# panel last so colorbar "JBC" centres under the whole grid.
PWG, GX, GY = 4.2, 0.8, 0.7
PHG = PWG * (_merc(REGION[3]) - _merc(REGION[2])) / np.radians(REGION[1] - REGION[0])

def binned_grid(d, label, outpng):
    print(f"depth-binned maps — {label}")
    fig = pygmt.Figure()
    pygmt.makecpt(cmap="viridis", series=[DMIN, DMAX], reverse=True)
    cx = cy = 0.0
    def goto(tx, ty):
        nonlocal cx, cy
        if abs(tx - cx) > 1e-9 or abs(ty - cy) > 1e-9:
            fig.shift_origin(xshift=f"{tx-cx}c", yshift=f"{ty-cy}c"); cx, cy = tx, ty
    counts = {}
    nrow = len(BINS)
    for r, (lo, hi) in enumerate(BINS):
        for c in (0, 2, 1):                      # centre col last per row; last cell = bottom-centre
            name, lonc, latc, depc = METH[c]
            goto(c * (PWG + GX), -r * (PHG + GY))
            sides = ("W" if c == 0 else "w") + ("S" if r == nrow - 1 else "s") + "ne"
            ttl = f"+t{name}" if r == 0 else ""
            fig.basemap(region=REGION, projection=f"M{PWG}c", frame=[f"{sides}{ttl}", "xa2f1", "ya1f1"])
            fig.coast(land="245", water="220/233/245", shorelines="0.3p,gray60")
            dd = KMA_real(d) if name == "KMA" else d
            sub = dd[(_num(dd[depc]) >= lo) & (_num(dd[depc]) < hi)]
            counts[(name, lo, hi)] = len(sub)
            if len(sub):
                fig.plot(x=_num(sub[lonc]), y=_num(sub[latc]), fill=_num(sub[depc]), cmap=True,
                         style="c0.05c", pen=None, transparency=40)
            if c == 0:
                fig.text(x=REGION[0], y=(REGION[2] + REGION[3]) / 2, text=f"{lo}-{hi} km", angle=90,
                         justify="BC", offset="-0.75c/0c", no_clip=True, font="8p,Helvetica-Bold")
    fig.colorbar(position="JBC+w8c/0.3c+h+o0c/1.0c", frame=["xaf+lFocal depth (km)"], cmap=True)
    fig.savefig(outpng, dpi=200)
    for name in ("KMA", "HYPOINVERSE", "HypoSVI"):
        print("  " + name + ": " + ", ".join(f"{lo}-{hi}:{counts[(name,lo,hi)]}" for lo, hi in BINS))
    print("  wrote", outpng)
    return fig""")

    # ------------------------------------------------------------------ §2 / §3 binned maps
    md(r"""## 2. Depth-binned event maps — all located events

Each row is a depth bin; columns are KMA / HYPOINVERSE / HypoSVI (KMA blank-depth events excluded).
The re-determined locators populate the **shallow** bins more than KMA, whose operational depths are
coarse and often fixed.""")
    co(r"""fig2 = binned_grid(ALL, "all located", os.path.join(FIGDIR, "02_binned_maps_all.png")); fig2.show(width=SHOW_W)""")

    md(r"""## 3. Depth-binned event maps — well-determined events

Same grid for the well-determined subset (`num≥6, gap≤180, rms≤0.5, erh≤2.0`).""")
    co(r"""fig3 = binned_grid(GOOD, "well-determined", os.path.join(FIGDIR, "03_binned_maps_good.png")); fig3.show(width=SHOW_W)""")

    # ------------------------------------------------------------------ cross-section helper
    co(r"""# Overlapping +/-0.25 deg depth cross-sections. Swath membership uses the HYPOINVERSE epicentre
# (so the SAME events are compared); each method is plotted at its own (x, depth) with 95% depth
# error bars (HINV 1.96*erz; HypoSVI 1.96*sqrt(cov_zz); KMA none). Sections with < MIN_SEC are skipped.
def sections(d, axis, label, outpng):
    ref = "hinv_lat" if axis == "lat" else "hinv_lon"
    lines = LATS if axis == "lat" else LONS
    xcol = {"KMA": "kma_lon", "HYPOINVERSE": "hinv_lon", "HypoSVI": "svi_lon"} if axis == "lat" \
        else {"KMA": "kma_lat", "HYPOINVERSE": "hinv_lat", "HypoSVI": "svi_lat"}
    xlabel = "Longitude (°E)" if axis == "lat" else "Latitude (°N)"
    xlim = (REGION[0], REGION[1]) if axis == "lat" else (REGION[2], REGION[3])
    rv = _num(d[ref])
    kept = [ln for ln in lines if int((np.abs(rv - ln) <= HALF).sum()) >= MIN_SEC]
    if axis == "lat":
        kept = sorted(kept, reverse=True)                  # north at top
    skipped = [ln for ln in lines if ln not in kept]
    print(f"cross-sections {axis} — {label}: {len(kept)} drawn, {len(skipped)} skipped (<{MIN_SEC} ev)")
    if not kept:
        print("  (nothing to draw)"); return None
    fig, axes = plt.subplots(len(kept), 1, figsize=(9, 1.7 * len(kept)), sharex=True, dpi=120)
    axes = np.atleast_1d(axes)
    for ax, ln in zip(axes, kept):
        sw = d[np.abs(rv - ln) <= HALF]
        k = KMA_real(sw)
        ax.scatter(_num(k[xcol["KMA"]]), _num(k.kma_dep), s=10, marker="^", facecolor="none",
                   edgecolor=COLORS["KMA"], linewidth=0.6, alpha=0.7, label="KMA", zorder=3)
        ax.errorbar(_num(sw[xcol["HYPOINVERSE"]]), _num(sw.hinv_dep), yerr=_num(sw.hz95), fmt="o",
                    ms=2.6, mfc=COLORS["HYPOINVERSE"], mec="none", ecolor=COLORS["HYPOINVERSE"],
                    elinewidth=0.4, alpha=0.55, capsize=0, label="HYPOINVERSE", zorder=2)
        ax.errorbar(_num(sw[xcol["HypoSVI"]]), _num(sw.svi_dep), yerr=_num(sw.sz95), fmt="s",
                    ms=2.4, mfc=COLORS["HypoSVI"], mec="none", ecolor=COLORS["HypoSVI"],
                    elinewidth=0.4, alpha=0.55, capsize=0, label="HypoSVI", zorder=2)
        ax.set_ylim(SECDEP, 0); ax.set_xlim(*xlim)
        ax.grid(True, ls=":", lw=0.4, alpha=0.5)
        ax.text(1.012, 0.5, f"{axis} {ln:.1f}°\n±{HALF:.2f}°\nn={len(sw)}", transform=ax.transAxes,
                va="center", ha="left", fontsize=7, color="0.3")
        ax.set_ylabel("Depth (km)", fontsize=8)
    axes[-1].set_xlabel(xlabel)
    axes[0].legend(loc="upper right", fontsize=7, ncol=3, frameon=False)
    fig.suptitle(f"Depth cross-sections along {('latitude' if axis=='lat' else 'longitude')} lines — {label}", y=0.997)
    fig.tight_layout(rect=[0, 0, 0.93, 0.99])
    fig.savefig(outpng, dpi=170); plt.show()
    return fig""")

    # ------------------------------------------------------------------ §4-§7 sections
    md(r"""## 4. Latitude depth cross-sections — all located events

Each panel is an E–W swath (constant latitude, ±0.25°); x is longitude, depth increases downward.
KMA (green ▲, no uncertainty), HYPOINVERSE (blue ●), HypoSVI (red ■) with 95% depth error bars.""")
    co(r"""_ = sections(ALL, "lat", "all located", os.path.join(FIGDIR, "04_sections_lat_all.png"))""")

    md(r"""## 5. Latitude depth cross-sections — well-determined events""")
    co(r"""_ = sections(GOOD, "lat", "well-determined", os.path.join(FIGDIR, "05_sections_lat_good.png"))""")

    md(r"""## 6. Longitude depth cross-sections — all located events

Each panel is a N–S swath (constant longitude, ±0.25°); x is latitude.""")
    co(r"""_ = sections(ALL, "lon", "all located", os.path.join(FIGDIR, "06_sections_lon_all.png"))""")

    md(r"""## 7. Longitude depth cross-sections — well-determined events""")
    co(r"""_ = sections(GOOD, "lon", "well-determined", os.path.join(FIGDIR, "07_sections_lon_good.png"))""")

    md(r"""### Takeaway

- **Depth-binned maps** show where each depth slice of seismicity sits; HYPOINVERSE and HypoSVI
  resolve the shallow (<10 km) crust that KMA's coarse operational depths under-represent.
- **Cross-sections** put the three methods side by side with honest 95% depth error bars: HYPOINVERSE
  (formal) and HypoSVI (posterior) depths track each other within their uncertainties, while KMA
  depths (no error reported) are often pinned to discrete values.
- The **well-determined** panels (§3, §5, §7) tighten the error bars and sharpen the depth structure.""")

    nb["cells"] = C
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(catalog: str = _DEFAULT_CATALOG, start: str = "2010-01-01", end: str = "2024-12-31",
          velmodel: str = "kim1983", out_dir: str = _DEFAULT_OUT) -> str:
    nb = _cells(catalog, start, end, velmodel)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "06_depth_structure.ipynb")
    nbf.write(nb, path)
    print(f"wrote {path} ({len(nb['cells'])} cells)")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build (and execute) the KMA depth-structure notebook.")
    ap.add_argument("--catalog", default=_DEFAULT_CATALOG)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--velmodel", default="kim1983", choices=("kim1983", "kim2011"))
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--no-exec", action="store_true")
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
