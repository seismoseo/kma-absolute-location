"""enlarge_aoi — zoom into an area of interest and compare KMA / HYPOINVERSE / HypoSVI with errors.

A simple, reusable function. Given a lon/lat box it filters the located catalogue to that box and
draws:

  1. a zoomed **PyGMT map** of the epicentres, one marker per method, with optional oriented **95%
     horizontal error ellipses (ERH)** drawn at exact scale (legible once zoomed);
  2. optional **matplotlib depth cross-sections** (longitude–depth and latitude–depth) with **95%
     depth error bars (ERZ)**.

Per-event covariance is read on the fly from each event's `Ev<id>.prt` (HYPOINVERSE) and
`Ev<id>.svicov.csv` (HypoSVI) sidecars — only for the events inside the box, so no global cache is
needed. ERH = 95% joint horizontal ellipse (k=√χ²₂=2.448); ERZ = 95% depth half-width
(HYPOINVERSE 1.96·erz; HypoSVI 1.96·√cov_zz — its scalar `erz` is a differently-scaled KDE
half-width; KMA has no uncertainty).

    from kma_absolute_location.aoi import enlarge_aoi
    enlarge_aoi([129.10, 129.25, 35.70, 35.85], methods=("KMA","HYPOINVERSE","HypoSVI"),
                erh=True, erz=True, title="Gyeongju 2016")
"""
import os

import numpy as np
import pandas as pd

from kma_absolute_location import PROJECT_DIR, hyp_prt

# per-method styling (matplotlib + GMT) and the (lon, lat, depth) columns in results_final.csv
_GMT_FILL = dict(KMA="green3", HYPOINVERSE="blue3", HypoSVI="red3")
_GMT_SYM  = dict(KMA="t", HYPOINVERSE="c", HypoSVI="s")           # triangle / circle / square
_MPL_COL  = dict(KMA="tab:green", HYPOINVERSE="tab:blue", HypoSVI="tab:red")
_MPL_MK   = dict(KMA="^", HYPOINVERSE="o", HypoSVI="s")
_LLD = dict(KMA=("kma_lon", "kma_lat", "kma_dep"),
            HYPOINVERSE=("hinv_lon", "hinv_lat", "hinv_dep"),
            HypoSVI=("svi_lon", "svi_lat", "svi_dep"))
_HKEY = {"HYPOINVERSE": ("h_ee", "h_en", "h_nn", "h_zz"), "HypoSVI": ("s_ee", "s_en", "s_nn", "s_zz")}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _harvest_cov(ids, runs_dir, velmodel):
    """{event_id: {h_ee,h_en,h_nn,h_zz, s_ee,s_en,s_nn,s_zz}} read from the per-event sidecars."""
    out = {}
    for eid in ids:
        rec = {}
        prt = os.path.join(runs_dir, eid, "1.HypoInv", velmodel, f"Ev{eid}.prt")
        if os.path.exists(prt):
            P = hyp_prt.parse_prt(prt)
            if len(P):
                r = P.iloc[0]
                rec.update(h_ee=r.cov_ee, h_en=r.cov_en, h_nn=r.cov_nn, h_zz=r.cov_zz)
        sv = os.path.join(runs_dir, eid, "hyposvi_run", "1.HypoInv", velmodel, f"Ev{eid}.svicov.csv")
        if os.path.exists(sv):
            s = pd.read_csv(sv).iloc[0]
            rec.update(s_ee=s.cov_ee, s_en=s.cov_en, s_nn=s.cov_nn, s_zz=s.cov_zz)
        out[eid] = rec
    return out


def enlarge_aoi(region, methods=("KMA", "HYPOINVERSE", "HypoSVI"), erh=True, erz=True,
                err_style="ellipse", depth_ylim=None,
                results=None, batch_root=None, velmodel="kim1983", defaulted=None,
                margin=0.02, panel_w=10.0, title=None, figdir=None, tag="aoi", show=True):
    """Enlarge (zoom into) an area of interest and compare the three locators with errors.

    region    : [lon0, lon1, lat0, lat1] box.
    methods   : any subset of ("KMA", "HYPOINVERSE", "HypoSVI").
    erh/erz   : draw the 95% horizontal map error (`erh`) / 95% depth error bars in the sections (`erz`).
    err_style : how the horizontal map error is drawn — "ellipse" (oriented 95% joint ellipse, default),
                "bar" (axis-aligned E–W / N–S 95% error-bar cross — cleaner for crowded epicentres),
                or "none".
    depth_ylim: (min_km, max_km) to focus the depth-section axis (e.g. (0, 5)); None = auto (0–35 km).
                Large error bars on poorly-resolved events otherwise mask the well-resolved depth detail.
    results   : results_final.csv path or a DataFrame (default: <batch_root>/results_final.csv).
    defaulted : set of event_ids whose KMA depth was blank/seeded (excluded from KMA); None = keep all.
    Returns dict(n, events, stats, map_fig, sec_fig).
    """
    lon0, lon1, lat0, lat1 = region
    batch_root = batch_root or os.path.join(PROJECT_DIR, "runs", "kma_batch")
    runs_dir = os.path.join(batch_root, "runs")
    results = results if results is not None else os.path.join(batch_root, "results_final.csv")
    df = results if isinstance(results, pd.DataFrame) else pd.read_csv(results, dtype={"event_id": str})
    loc = df[df.status == "located"].copy()
    sel = loc[_num(loc.hinv_lon).between(lon0, lon1) & _num(loc.hinv_lat).between(lat0, lat1)].copy()
    methods = [m for m in methods if m in _LLD]
    defaulted = set() if defaulted is None else set(defaulted)
    print(f"AOI {region}: {len(sel)} located events | methods={methods}")
    if len(sel) == 0:
        print("  (no events in box)"); return dict(n=0, events=sel)
    COV = _harvest_cov(sel.event_id.tolist(), runs_dir, velmodel) if (erh or erz) else {}

    # per-method summary table (the "etc." — median ERH/ERZ/RMS/GAP/depth in the box)
    stats = {}
    for m in methods:
        sub = sel[~sel.event_id.isin(defaulted)] if m == "KMA" else sel
        row = dict(n=len(sub), depth_km=round(float(_num(sub[_LLD[m][2]]).median()), 2))
        if m == "HYPOINVERSE":
            row.update(erh_km=round(float(_num(sub.hinv_erh).median()), 2),
                       erz_km=round(float(_num(sub.hinv_erz).median()), 2),
                       rms_s=round(float(_num(sub.hinv_rms).median()), 2),
                       gap=round(float(_num(sub.hinv_gap).median()), 0))
        elif m == "HypoSVI":
            row.update(erh_km=round(float(_num(sub.svi_erh).median()), 2),
                       erz_km=round(float(_num(sub.svi_erz).median()), 2),
                       rms_s=round(float(_num(sub.svi_rms).median()), 2),
                       gap=round(float(_num(sub.svi_gap).median()), 0))
        stats[m] = row
    stats = pd.DataFrame(stats).T
    print(stats.to_string())

    reg = [lon0 - margin, lon1 + margin, lat0 - margin, lat1 + margin]

    # ---- 1) zoomed map: epicentres per method + ERH ellipses ----
    import pygmt
    pygmt.config(FONT_TITLE="11p,Helvetica-Bold", FONT_LABEL="9p", FONT_ANNOT_PRIMARY="8p",
                 MAP_FRAME_TYPE="plain", FORMAT_GEO_MAP="ddd.xxF")
    mfig = pygmt.Figure()
    mfig.basemap(region=reg, projection=f"M{panel_w}c",
                 frame=["WSne" + (f"+t{title}" if title else ""), "af"])
    mfig.coast(land="245", water="220/233/245", shorelines="0.4p,gray55", resolution="f")
    for m in methods:
        lonc, latc, _ = _LLD[m]
        sub = sel[~sel.event_id.isin(defaulted)] if m == "KMA" else sel
        if erh and err_style != "none" and m in _HKEY:
            ee, en, nn, _ = _HKEY[m]
            if err_style == "bar":           # axis-aligned 95% error-bar cross (E–W and N–S)
                xs, ys = [], []
                for _, r in sub.iterrows():
                    c = COV.get(r.event_id, {})
                    if ee not in c or nn not in c:
                        continue
                    lo, la = float(r[lonc]), float(r[latc])
                    dE = hyp_prt.K_HORIZ_95_JOINT * np.sqrt(max(float(c[ee]), 0.0)) / (111.32 * np.cos(np.radians(la)))
                    dN = hyp_prt.K_HORIZ_95_JOINT * np.sqrt(max(float(c[nn]), 0.0)) / 111.32
                    xs += [lo - dE, lo + dE, np.nan, lo, lo, np.nan]
                    ys += [la, la, np.nan, la - dN, la + dN, np.nan]
                if xs:                       # faint so the epicentre markers stay readable on top
                    mfig.plot(x=np.array(xs), y=np.array(ys), pen=f"0.3p,{_GMT_FILL[m]}", transparency=55)
            else:                            # oriented 95% joint ellipse
                E = []
                for _, r in sub.iterrows():
                    c = COV.get(r.event_id, {})
                    if any(k not in c for k in (ee, en, nn)):
                        continue
                    a, b, ang = hyp_prt.error_ellipse(float(c[ee]), float(c[en]), float(c[nn]), 0.95)
                    if np.isfinite(a):
                        E.append((float(r[lonc]), float(r[latc]), 90.0 - ang, 2 * a, 2 * b))
                if E:
                    mfig.plot(data=np.array(E), style="E", pen=f"0.6p,{_GMT_FILL[m]}")
        # markers on top so they remain visible over the error overlay
        mfig.plot(x=_num(sub[lonc]), y=_num(sub[latc]), style=f"{_GMT_SYM[m]}0.18c",
                  fill=_GMT_FILL[m], pen="0.3p,black", transparency=15, label=m)
    mfig.legend(position="jTR+o0.2c", box="+gwhite@20+p0.5p")
    mfig.basemap(map_scale="jBL+w5k+o0.4c/0.4c")
    if figdir:
        os.makedirs(figdir, exist_ok=True)
        mfig.savefig(os.path.join(figdir, f"{tag}_map.png"), dpi=250)
    if show:
        mfig.show(width=1600)

    # ---- 2) depth cross-sections with ERZ bars ----
    sfig = None
    if erz:
        import matplotlib.pyplot as plt
        sfig, ax = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)
        for m in methods:
            lonc, latc, depc = _LLD[m]
            sub = sel[~sel.event_id.isin(defaulted)] if m == "KMA" else sel
            x_lon, x_lat, dep = _num(sub[lonc]).values, _num(sub[latc]).values, _num(sub[depc]).values
            if m == "HYPOINVERSE":
                zerr = 1.96 * _num(sub.hinv_erz).values
            elif m == "HypoSVI":
                zerr = np.array([1.96 * np.sqrt(max(COV.get(e, {}).get("s_zz", np.nan), 0.0))
                                 if np.isfinite(COV.get(e, {}).get("s_zz", np.nan)) else np.nan
                                 for e in sub.event_id])
            else:
                zerr = None
            kw = dict(ms=4, mfc=_MPL_COL[m], mec="none", ecolor=_MPL_COL[m], elinewidth=0.5,
                      alpha=0.6, capsize=0, label=m)
            ax[0].errorbar(x_lon, dep, yerr=zerr, fmt=_MPL_MK[m], **kw)
            ax[1].errorbar(x_lat, dep, yerr=zerr, fmt=_MPL_MK[m], **kw)
        ax[0].set_xlabel("Longitude (°E)"); ax[1].set_xlabel("Latitude (°N)")
        for a in ax:
            a.set_ylabel("Depth (km)"); a.grid(True, ls=":", lw=0.5, alpha=0.6)
            if depth_ylim:
                a.set_ylim(depth_ylim[1], depth_ylim[0])      # focus + invert (deep at bottom)
            else:
                a.invert_yaxis()
        ax[0].set_xlim(reg[0], reg[1]); ax[1].set_xlim(reg[2], reg[3])
        ax[0].legend(frameon=False, fontsize=8)
        _foc = f" (depth {depth_ylim[0]:g}–{depth_ylim[1]:g} km)" if depth_ylim else ""
        sfig.suptitle((title + " — " if title else "") + "depth sections with 95% depth error bars" + _foc, y=1.0)
        sfig.tight_layout()
        if figdir:
            sfig.savefig(os.path.join(figdir, f"{tag}_sections.png"), dpi=200, bbox_inches="tight")
        if show:
            plt.show()

    return dict(n=len(sel), events=sel, stats=stats, map_fig=mfig, sec_fig=sfig)
