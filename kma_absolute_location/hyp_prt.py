"""Parse HYPOINVERSE `.prt` print files for per-event location covariance + 95% error ellipses.

The `.sum` H71 summary only carries scalar ERH/ERZ; the full 4x4 location covariance
(LAT/LON/Z/OT, in km^2) lives in the verbose `.prt` print file that hyp1.40 writes when
`PRT '<model>/<Region>.prt'` is set (it is, in the PocketQuake HYP_TEMPLATE).

Established interpretation (verified against the .sum in the Ulsan-fault study,
02.Ulsan_Fault_detection/KS_KG/HypoInv/05_error_ellipses.ipynb, on which this parser is
based): **HYPOINVERSE ERH/ERZ are 1-sigma** (~68% per coordinate). A 95% JOINT 2-D
horizontal confidence ellipse scales the 1-sigma covariance axes by
`k = sqrt(chi2.ppf(0.95, 2)) = 2.448`; a 95% 1-D depth interval uses `k = 1.96` on
`sigma_z = sqrt(var_Z)`. This is what makes a fair comparison against HypoSVI's *posterior*
95% half-widths possible (scale HYPOINVERSE 1-sigma up to 95%, not the reverse).

Covariance column convention (matching the .prt rows): cov_ee = var(LON/East),
cov_nn = var(LAT/North), cov_en = cov(LAT,LON), cov_zz = var(Z/depth).
"""
from __future__ import annotations

import datetime as _dt
import os
import re

import numpy as np
import pandas as pd

# A located event in the .prt opens with a header line carrying its cuspid ("... ID NO. <n>"),
# then (when it solves) an EIGENVALUES block, OT/LAT/LON/Z covariance rows, an ERROR ELLIPSE
# line, and finally a one-line H71-style summary. Events that "CANT SOLVE" never reach the
# summary and self-exclude.
_HDR_RE = re.compile(r"^\s*\d{1,2}\s+[A-Z]{3}\s+\d{4},.*ID NO\.\s*(\d+)")
_COVROW_RE = re.compile(r"^\s*(OT|LAT|LON|Z)\s+\(")
_ELL_RE = re.compile(r"<\s*([\d.]+)\s+(\d+)\s+(\d+)\s*>")
_SUM_RE = re.compile(
    r"^\s*(\d{4})-(\d{2})-(\d{2})\s+(\d{2})(\d{2})\s+(-?\d+\.\d+)\s+(\d+)\s+(\d+\.\d+)"
    r"\s+(\d+)([EW])\s*(\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)")


def _cov_fields(line):
    """The 2nd (...) group of a covariance row, sliced into 4 fixed-width 8-char floats
    (handles glued large values and '********' overflow -> NaN)."""
    groups = re.findall(r"\(([^)]*)\)", line)
    if len(groups) < 2:
        return [np.nan] * 4
    c = groups[1]
    out = []
    for i in range(4):
        s = c[i * 8:(i + 1) * 8].strip()
        out.append(float(s) if s and "*" not in s else np.nan)
    return out


def parse_prt(prt_path) -> pd.DataFrame:
    """Parse one HYPOINVERSE `.prt` into a per-event DataFrame with location + covariance.

    Columns: id, time(UTC Timestamp), lat, lon, depth, rms, erh, erz,
    cov_ee(var_LON), cov_nn(var_LAT), cov_en(cov LAT,LON), cov_zz(var_Z),
    cov_nz(LAT,Z), cov_ez(LON,Z), and ellipse axes serr1..3/az1..3/dip1..3.
    Only events that reach a summary line are emitted."""
    lines = open(prt_path, errors="replace").read().splitlines()
    rows, cur, last_id = [], None, None
    for ln in lines:
        h = _HDR_RE.match(ln)
        if h:
            last_id = int(h.group(1))
            continue
        if "EIGENVALUES" in ln:
            cur = dict(id=last_id, cov={}, axes=[])
            continue
        if cur is not None and not cur.get("cov_done") and _COVROW_RE.match(ln):
            lab = _COVROW_RE.match(ln).group(1)
            cur["cov"][lab] = _cov_fields(ln)
            if lab == "Z":
                cur["cov_done"] = True
            continue
        if cur is not None and "ERROR ELLIPSE" in ln:
            cur["axes"] = _ELL_RE.findall(ln)
            continue
        m = _SUM_RE.match(ln)
        if m and cur is not None:
            (yr, mo, da, hh, mm, ss, latd, latm, lond, ew, lonm,
             dep, rms, erh, erz) = m.groups()
            t = (_dt.datetime(int(yr), int(mo), int(da), int(hh), int(mm), 0,
                              tzinfo=_dt.timezone.utc) + _dt.timedelta(seconds=float(ss)))
            lat = int(latd) + float(latm) / 60.0
            lon = (int(lond) + float(lonm) / 60.0) * (1.0 if ew == "E" else -1.0)
            cov = cur["cov"]

            def _g(lab, j):
                v = cov.get(lab)
                return v[j] if v is not None else np.nan

            rec = dict(id=cur["id"], time=pd.Timestamp(t), lat=lat, lon=lon,
                       depth=float(dep), rms=float(rms), erh=float(erh), erz=float(erz),
                       cov_nn=_g("LAT", 1), cov_ee=_g("LON", 2), cov_en=_g("LAT", 2),
                       cov_zz=_g("Z", 3), cov_nz=_g("LAT", 3), cov_ez=_g("LON", 3))
            ax = cur["axes"]
            for i in range(3):
                if i < len(ax):
                    rec[f"serr{i+1}"], rec[f"az{i+1}"], rec[f"dip{i+1}"] = map(float, ax[i])
            rows.append(rec)
            cur = None
    cols = ["id", "time", "lat", "lon", "depth", "rms", "erh", "erz",
            "cov_ee", "cov_nn", "cov_en", "cov_zz", "cov_nz", "cov_ez"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def error_ellipse(cov_ee, cov_en, cov_nn, confidence=0.95):
    """Horizontal error ellipse from the 2x2 covariance [[ee,en],[en,nn]] (km^2).

    Returns (semi_major_km, semi_minor_km, angle_deg_CCW_from_East) at the given JOINT 2-D
    confidence, k = sqrt(chi2.ppf(confidence, 2)) (0.95 -> 2.448). NaN-safe."""
    if any(np.isnan(v) for v in (cov_ee, cov_en, cov_nn)):
        return (np.nan, np.nan, np.nan)
    from scipy.stats import chi2
    tr = cov_ee + cov_nn
    d = np.hypot((cov_ee - cov_nn) / 2.0, cov_en)
    l1, l2 = tr / 2.0 + d, max(tr / 2.0 - d, 0.0)
    k = np.sqrt(chi2.ppf(confidence, 2))
    ang = 0.5 * np.degrees(np.arctan2(2.0 * cov_en, cov_ee - cov_nn))
    return k * np.sqrt(l1), k * np.sqrt(l2), ang


def sigma_depth_95(cov_zz):
    """95% 1-D depth half-width = 1.96 * sqrt(var_Z). NaN-safe."""
    if cov_zz is None or np.isnan(cov_zz):
        return np.nan
    return 1.96 * float(np.sqrt(max(cov_zz, 0.0)))


# scaling factors to lift HYPOINVERSE 1-sigma .sum errors to 95%, when .prt covariance
# is unavailable (fallback only — prefer the full covariance from parse_prt).
K_HORIZ_95_JOINT = 2.448   # sqrt(chi2.ppf(0.95, 2)); 2-D joint horizontal
K_1D_95 = 1.96             # 1-D normal 95%
