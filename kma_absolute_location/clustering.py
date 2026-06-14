"""HDBSCAN clustering of an earthquake catalogue — ported from the user's Ridgecrest workflow.

Replicates `/home/msseo/works/12.Ridgecrest/scripts/06_clustering.py`: cluster hypocentres in a 3-D
feature space of **UTM metres** (easting, northing, depth×1000) with `sklearn.cluster.HDBSCAN`
(`metric="euclidean"`, no standardisation, no time). Noise points get label −1. A weak-member filter
(`min_prob`) trims low-probability fringe points so clusters stay tight. (PCA fault-plane fitting,
`get_fault_geometry`, is kept but NOT used by default — it is meaningful only on relatively-relocated
hypocentres, e.g. after HypoDD, not on these absolute HypoSVI locations.)

Adapted here for the re-determined HypoSVI catalogue (`svi_lon/svi_lat/svi_dep`) over Korea
(EPSG:32652, UTM 52N). Pure EOM selection by default (HDBSCAN's stability-optimal flat clustering,
which keeps coherent large sequences whole); `cluster_selection_epsilon` (metres) is exposed as the
anti-fragmentation floor but defaults to 0.

    from kma_absolute_location.clustering import to_utm, get_xyz, run_hdbscan, cluster_table
    df, tr = to_utm(loc)                 # adds x_m, y_m, depth_m
    labels = run_hdbscan(get_xyz(df), min_cluster_size=3, min_samples=3)
    tbl = cluster_table(df, labels)      # per-cluster summary + PCA strike/dip/length/width
"""
import numpy as np
import pandas as pd


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def to_utm(df, lon="svi_lon", lat="svi_lat", dep="svi_dep", epsg="EPSG:32652"):
    """Add UTM easting `x_m`, northing `y_m` and `depth_m` (metres) columns; return (df, transformer).

    Depth (km) → metres so all three dimensions share one unit for the Euclidean metric."""
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    x, y = tr.transform(_num(df[lon]).values, _num(df[lat]).values)
    out = df.copy()
    out["x_m"] = x
    out["y_m"] = y
    out["depth_m"] = _num(df[dep]).values * 1000.0
    return out, tr


def get_xyz(df):
    """(n, 3) array of UTM (easting, northing, depth) in metres."""
    return np.column_stack((df["x_m"].values, df["y_m"].values, df["depth_m"].values))


def run_hdbscan(xyz, min_cluster_size=3, min_samples=3, cluster_selection_epsilon=0.0,
                cluster_selection_method="eom", min_prob=0.0, return_prob=False):
    """sklearn HDBSCAN on the 3-D UTM-metre array. `cluster_selection_epsilon` is in metres
    (0 = pure EOM). Returns integer labels (−1 = noise).

    `min_prob` reassigns **weak members** (membership `probabilities_` below this) to noise. A lone
    far point that detaches from a cluster is NOT split into its own cluster (a singleton <
    `min_cluster_size` is not a cluster) — it stays as a low-probability member; `min_prob` trims
    these fringe points so clusters stay tight. `return_prob=True` also returns the probabilities."""
    from sklearn.cluster import HDBSCAN
    cl = HDBSCAN(min_cluster_size=int(min_cluster_size), min_samples=int(min_samples),
                 cluster_selection_epsilon=float(cluster_selection_epsilon),
                 cluster_selection_method=cluster_selection_method, metric="euclidean").fit(xyz)
    labels = cl.labels_.copy()
    if min_prob and min_prob > 0:
        labels[cl.probabilities_ < float(min_prob)] = -1
    return (labels, cl.probabilities_) if return_prob else labels


def get_fault_geometry(cluster_points):
    """PCA fault-plane geometry of a cluster (points in metres, shape (n,3)).

    NOTE: meaningful only on **relatively-relocated** hypocentres (e.g. after HypoDD); on the
    absolute HypoSVI locations the scatter is too large for a reliable plane, so `cluster_table`
    does NOT call this by default. Kept for post-HypoDD use.

    Returns (strike_deg, dip_deg, length_m, width_m, cx, cy, cz). The 3rd principal component
    (smallest variance) is the plane normal; length/width span PC1/PC2. Needs ≥3 points."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=3).fit(cluster_points)
    nx, ny, nz = pca.components_[2]
    if nz > 0:                                   # upward-pointing normal (depth positive down)
        nx, ny, nz = -nx, -ny, -nz
    dip = np.degrees(np.arccos(abs(nz)))
    strike = (np.degrees(np.arctan2(nx, ny)) - 90) % 360
    proj = pca.transform(cluster_points)
    length = float(np.ptp(proj[:, 0]))
    width = float(np.ptp(proj[:, 1]))
    pc_mid = np.array([[(proj[:, 0].max() + proj[:, 0].min()) / 2,
                        (proj[:, 1].max() + proj[:, 1].min()) / 2, 0.0]])
    cx, cy, cz = pca.inverse_transform(pc_mid)[0]
    return strike, dip, length, width, cx, cy, cz


def cluster_table(df, labels, lon="svi_lon", lat="svi_lat", dep="svi_dep", mag="kma_mag",
                  eid="event_id"):
    """Per-cluster summary DataFrame (noise excluded), sorted by size.

    Columns: cluster, n, lon, lat, depth_km, dep_min, dep_max, mag_min, mag_max, t_start, t_end.
    (No PCA fault geometry — these are absolute, not yet HypoDD-relocated, hypocentres; use
    `get_fault_geometry` after a relative relocation.)"""
    d = df.copy()
    d["_lab"] = labels
    rows = []
    for lab in sorted(set(int(x) for x in labels)):
        if lab == -1:
            continue
        c = d[d["_lab"] == lab]
        zz = _num(c[dep])
        rows.append(dict(cluster=lab, n=len(c),
                         lon=round(float(_num(c[lon]).mean()), 4), lat=round(float(_num(c[lat]).mean()), 4),
                         depth_km=round(float(zz.mean()), 2), dep_min=round(float(zz.min()), 1),
                         dep_max=round(float(zz.max()), 1),
                         mag_min=round(float(_num(c[mag]).min()), 1), mag_max=round(float(_num(c[mag]).max()), 1),
                         t_start=str(c[eid].min())[:8], t_end=str(c[eid].max())[:8]))
    cols = ["cluster", "n", "lon", "lat", "depth_km", "dep_min", "dep_max", "mag_min", "mag_max",
            "t_start", "t_end"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("n", ascending=False).reset_index(drop=True) if len(out) else out
