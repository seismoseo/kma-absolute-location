# Absolute relocation of KMA events — HYPOINVERSE vs HypoSVI (vs KMA)

Re-determine **absolute** hypocentres (and their uncertainties) for KMA-catalogue events by
independently re-picking and re-locating each event with two absolute locators — **HYPOINVERSE**
(Fortran `hyp1.40`) and **HypoSVI** (Python + EikoNet, GPU) — and comparing both against the KMA
catalogue. This is *absolute location only* — no relative/HypoDD relocation.

The whole workflow is two committed, reproducible commands:

| phase | command | what it does |
|---|---|---|
| **A — methods test** | `./locate_compare.sh CATALOG SLUG` | one cluster, STP→PhaseNet+→HYPOINVERSE+HypoSVI, builds a 3-way comparison notebook |
| **B — full catalogue** | `./locate_catalog.sh CATALOG` | every event 2010–2024, per-event STP→pick→locate, one row per event in `results.csv` |

Both reuse the PocketQuake pipeline stages and stop at the absolute-location stage; HypoSVI runs
on the GPU. Reproducible from this doc alone given the prerequisites below.

## Prerequisites (one-time)

1. **Conda env with GPU PyTorch** — the `pq-gpu` env (cu128, builds for Blackwell sm_120):
   ```
   export POCKETQUAKE_PYTHON=/home/msseo/miniforge3/envs/pq-gpu/bin/python
   $POCKETQUAKE_PYTHON -c "import torch; print(torch.cuda.is_available())"   # -> True
   ```
   The wrappers default `POCKETQUAKE_PYTHON` to this env. HypoSVI auto-detects the GPU
   (`hyposvi_device="auto"`); it falls back to CPU with a one-line note if CUDA is unusable.
2. **`.env`** (repo root) with, at minimum:
   `STP_USER`, `STP_PASS`, `STP_PERL_SCRIPT` (waveform download);
   `EQNET_DIR` (PhaseNet+ picker); `EIKONET_DIR`, `HYPOSVI_DIR` (HypoSVI/EikoNet clones).
3. **Binaries on PATH**: `hyp1.40` (HYPOINVERSE). (ncsn2pha/ph2dt/hypoDD are only needed for the
   relative-relocation path, which this workflow does not use.)
4. **Bundled EikoNet weights** for the velocity model (kim1983 and kim2011 ship in the repo):
   `external/korea-cluster-relocation/pipeline/velocity_models/eikonet_<vm>/`. If missing:
   `(cd external/korea-cluster-relocation && $POCKETQUAKE_PYTHON -m pipeline.core.fetch_eikonet --velmodel kim1983)`.

## Phase A — methods test (one cluster)

```
./locate_compare.sh \
    /home/msseo/works/10.Earthquake_cycle_project/Gwangyang_sequence/event_catalog/event_catalog.csv \
    gwangyang_stp --velmodel kim1983
```
Catalog header must be KST `Year,Month,Day,Hour,Minute,Second,Latitude,Longitude,Magnitude,Depth`.
The slug must not collide with an existing cluster. Steps (each independently invocable via
`--stage A1|A2|A3|A4`):

- **A1** scaffold + STP-download waveforms (`orchestrate ... --skip-pipeline`).
- **A2** gather → PhaseNet+ pick → HYPOINVERSE, stopping at the `hypoinverse` stage →
  `runs/<slug>/1.HypoInv/<vm>/<Region>.sum`.
- **A3** HypoSVI on the SAME picks (symlinked waveforms) → `runs/<slug>/hyposvi_run/1.HypoInv/<vm>/<Region>.sum`
  plus a `<Region>.svicov.csv` posterior-covariance sidecar.
- **A4** build + execute `notebooks/04_loc_compare_<slug>.ipynb` (in this project).

**Output / what to look at:** open the notebook `notebooks/04_loc_compare_<slug>.ipynb`:
- §1 — map (E–N) + two depth sections with **95% joint covariance ellipses** for each locator
  (oriented, drawn from the full covariance), KMA as bare markers.
- §2 — per-event location differences (m): HINV–SVI, HINV–KMA, SVI–KMA.
- §3 — uncertainty table (95% horizontal semi-major + depth, RMS/GAP/NUM).

The Phase-B summary notebook (`05_kma_catalog_summary.ipynb`) additionally shows **95%
location-uncertainty histograms** (§6) — horizontal semi-major and depth half-width — for
HYPOINVERSE vs HypoSVI, from the harvested covariance (`covariance_summary.csv`, now incl. `cov_zz`).

**Uncertainty conventions (so the two locators are comparable):**
- HYPOINVERSE `.sum` **ERH/ERZ are 1-sigma** (~68% per coordinate). The notebook uses the full
  **`.prt` covariance** and draws the **95% joint** ellipse (axes = `sqrt(chi2.ppf(0.95,2)) =
  2.448 x 1-sigma`); depth bars use `1.96 x sigma_z`. (Parser: `kma_absolute_location/hyp_prt.py`,
  built on the Ulsan-fault `05_error_ellipses` study.)
- HypoSVI's uncertainty is the SVGD **posterior** covariance, stored by HypoSVI as `Covariance`
  (3×3, projected km — the matrix its ERH/ERZ derive from). The backend exports all 6 terms to
  `<Region>.svicov.csv` so the notebook draws an oriented posterior ellipse at the same 95% joint
  scale. (Do **not** use `SVGD_points` for covariance — HypoSVI re-projects those to lon/lat
  degrees after locating, mixing units.)

Reference result (Gwangyang, 6 events, kim1983): HINV↔SVI agree ~150 m horizontal / ~650 m depth;
both within ~700 m–1.4 km of KMA; HYPOINVERSE 95% horizontal ≈ 0.45 km (formal) vs HypoSVI ≈ 2.3 km
(posterior). GPU confirmed (`[hyposvi] device: cuda:0`).

## Phase B — full catalogue (2010–2024)

```
./locate_catalog.sh /home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv \
    --start 2010-01-01 --end 2024-12-31 --velmodel kim1983
```
- The KMA catalogue `time` is **KST**; the loader converts to UTC (`origin = KST − 9 h`) and keys
  events by their UTC `event_id` (`YYYYmmddHHMMSS`).
- **Missing depth → 10 km** trial depth. Some catalogue events have no published depth (genuinely
  very shallow, or a depth KMA judged too unreliable to report); those are seeded at 10 km. It is
  only a STARTING depth — HYPOINVERSE and HypoSVI both re-determine depth — but a wrong seed can
  still bias under-constrained events, so the count of defaulted events is logged at load time.
- Each event is located independently: STP-download its stations within `--radius-km` (default 100),
  gather → PhaseNet+ pick → HYPOINVERSE, then HypoSVI on the same picks (the EikoNet loads **once**
  and is reused across all events). Per-event trees live under
  `<output-root>/ev/<event_id>` (inputs) and `<output-root>/runs/<event_id>` (outputs); the STP
  station roster is fetched **once** and shared.
- **No station gate.** Every event the solvers can attempt is located (HYPOINVERSE needs ≥4
  arrivals; HypoSVI needs ≥2 obs). Quality is recorded, not enforced.

**Output:** `<output-root>/results.csv` (default `runs/kma_batch/results.csv`), one row per event:
`event_id, status, kma_{lat,lon,dep,mag}, hinv_{lat,lon,dep,erh,erz,rms,gap,num,qual},
svi_{...}, dH/dZ_hinv_kma_km, dH/dZ_hinv_svi_km`. `status ∈ {located, hinv_only, svi_only,
no_location, error}`.

**A-posteriori quality filtering** (do this on `results.csv`, not up front). Example: keep
well-located events with small formal error, good RMS, and reasonable azimuthal gap:
```python
import pandas as pd
df = pd.read_csv("results.csv")
good = df[(df.status=="located") & (df.hinv_num>=6) & (df.hinv_gap<=180)
          & (df.hinv_rms<=0.5) & (df.hinv_erh<=2.0)]
```

**Throughput & resume.** STP download dominates wall-clock. `results.csv` records every terminal
event, so the run is resumable and can be **chunked across processes** over disjoint index ranges:
```
./locate_catalog.sh CATALOG --from-index 0     --limit 2000 &
./locate_catalog.sh CATALOG --from-index 2000  --limit 2000 &
# ... (each writes the SAME results.csv; already-done events are skipped)
```
Re-run a specific event with `--events <UTC_id>`.

## Summary notebook (after Phase B)

```
./summarize_catalog.sh
```
Builds and headlessly executes `notebooks/05_kma_catalog_summary.ipynb` — the results capstone,
comparing KMA / HYPOINVERSE / HypoSVI over the completed run. Five figures:

1. **PyGMT** 3-panel peninsula map (KMA | HYPOINVERSE | HypoSVI), epicentres coloured by depth — **all located**.
2. The same, restricted to the **well-determined** subset (`results_good.csv`).
3. **Focal-depth histograms** (matplotlib) by method.
4. **Yearly** counts of located events (matplotlib), with the KMA-catalogue total for context.
5. **PyGMT** 3-panel map with **exact-size oriented 95% error ellipses** per method.

Conventions: spatial maps use PyGMT, statistics use matplotlib (Helvetica, sentence-case).

- **KMA depth**: events whose KMA depth was originally blank (seeded at 10 km during the run) are
  **excluded** from KMA depth statistics/colouring; the count is reported. HYPOINVERSE/HypoSVI depths
  are re-determined and kept in full.
- **Error ellipses (fig 5)**: covariance is **harvested from disk** — each located event's existing
  `Ev<id>.prt` (HYPOINVERSE formal) and `Ev<id>.svicov.csv` (HypoSVI posterior) — cached once to
  `runs/kma_batch/covariance_summary.csv`. **Nothing is re-located** (no HypoSVI/STP/GPU). Ellipses are
  drawn at **exact true km scale** (no zoom/exaggeration), so well-constrained events are sub-pixel
  by design and only genuinely uncertain ones are visibly large.

## Depth-structure notebook (after Phase B)

```
./depth_structure.sh
```
Builds and executes `notebooks/06_depth_structure.ipynb` — the depth structure of the re-determined
seismicity, comparing KMA / HYPOINVERSE / HypoSVI, each for all-located and well-determined events:

- **Depth-binned event maps** (PyGMT) — a grid of 6 depth bins (`<5 … 25–30 km`) × 3 methods.
  KMA originally-blank (10-km-seeded) depths are excluded. (Result: KMA places ~no events <5 km,
  whereas HYPOINVERSE/HypoSVI recover ~1,100–1,400 shallow events.)
- **Depth cross-sections** (matplotlib) — overlapping ±0.25° swaths along every 0.5° latitude and
  longitude line (membership by the HYPOINVERSE epicentre), each method overlaid with **95% depth
  error bars**.

Depth-95 half-widths: HYPOINVERSE `1.96·erz`; HypoSVI `1.96·√(cov_zz)` harvested from the
`.svicov.csv` sidecars (cache `runs/kma_batch/svi_depth_sigma.csv`) — **not** `svi_erz`, which is a
differently-scaled KDE half-width (≈1.64σ); KMA has no uncertainty. Sparse sections (< 15 events)
are skipped and logged.

## Area-of-interest tool (after Phase B)

```python
from kma_absolute_location.aoi import enlarge_aoi
enlarge_aoi([lon0, lon1, lat0, lat1], methods=("KMA","HYPOINVERSE","HypoSVI"),
            erh=True, erz=True, defaulted=DEFAULTED, title="…")
```
`enlarge_aoi` (in `kma_absolute_location/aoi.py`) zooms into a lon/lat box and compares the three
locators: a PyGMT map of the epicentres per method with the **95% horizontal error (ERH)** drawn as
an oriented ellipse (`err_style="ellipse"`, default) or an axis-aligned **error-bar cross**
(`err_style="bar"`, cleaner for crowded epicentres — bars are faint, markers on top), plus optional
matplotlib depth cross-sections (lon–depth, lat–depth) with **95% depth error bars (ERZ)** and an
optional `depth_ylim=(min,max)` to focus the depth axis (so large error bars on a few poorly-resolved
events don't mask the well-resolved depth detail). `methods`/`erh`/`erz`/`err_style`/`depth_ylim`
are the knobs; it returns `dict(n, events, stats, map_fig, sec_fig)`. Per-event covariance is read on the fly from the
in-box events' `.prt` / `.svicov.csv` sidecars (no global cache needed); box membership is by the
HYPOINVERSE epicentre. `./area_of_interest.sh` builds the showcase notebook
`07_area_of_interest.ipynb`.

## HDBSCAN clustering (after Phase B)

```python
from kma_absolute_location.clustering import to_utm, get_xyz, run_hdbscan, cluster_table
df, tr = to_utm(loc)                          # svi_lon/lat/dep -> UTM metres (EPSG:32652) + depth_m
labels = run_hdbscan(get_xyz(df), min_cluster_size=3, min_samples=3)   # sklearn HDBSCAN, pure EOM
tbl = cluster_table(df, labels)               # per-cluster summary + PCA strike/dip/length/width
```
`clustering.py` ports the user's Ridgecrest method (`12.Ridgecrest/scripts/06_clustering.py`):
`sklearn.cluster.HDBSCAN` on 3-D UTM metres (easting, northing, depth×1000), `metric="euclidean"`,
no standardisation/time; noise = −1. A **membership-probability floor** (`min_prob`,
`HDBSCAN.probabilities_`) trims weak fringe members — a lone far point HDBSCAN leaves attached to a
cluster (it never splits a singleton into its own cluster) is moved to noise. `./cluster_seismicity.sh`
builds `08_hdbscan_clusters.ipynb` — cluster map (colour by cluster / by size), depth view, summary CSV
(`runs/kma_batch/cluster_summary.csv`: size, centroid, depth/mag range, time span), an ε-sensitivity
diagnostic, a **Gwangyang verification** (the 6-event 2021 sequence forms one clean cluster; PASS),
and a **deep-dive of a chosen cluster** (magnified map + 95% errors via `enlarge_aoi`, HYPOINVERSE-vs-
HypoSVI depth comparison, and temporal evolution — time–magnitude, cumulative count, hour-of-day KST).
Defaults `min_cluster_size=3, min_samples=3, EPSILON_KM=0` (pure EOM — finest granularity for
small/less-studied clusters), `MIN_PROB=0.10`; raise `EPSILON_KM` (~1 km) to consolidate large
well-studied sequences (Gyeongju/Pohang) if needed. **PCA fault geometry** (`get_fault_geometry`) is
deferred — meaningful only after a relative/HypoDD relocation, not on these absolute hypocentres.

## Record section (after Phase B)

```python
from kma_absolute_location.recordsection import plot_record_section
plot_record_section("20231207213118")          # any located event_id (UTC)
```
`plot_record_section` (in `kma_absolute_location/recordsection.py`) draws a **hypocentral-distance-
sorted** vertical-component record section for one event and overlays the **existing** P (red) / S
(blue) picks read from the SAC headers (`a` / `t0`, written by PhaseNet+) — it **loads existing files
only** (no re-picking) from `runs/kma_batch/runs/<eid>/waveforms_100km/`. `which` (`"svi"`/`"hinv"`/
`"kma"`) selects the locator whose **full hypocentre** is used — origin time, epicentre AND depth —
so each gives an internally consistent section: distances are to that solution's epicentre and the
time axis + picks are relative to that solution's **origin time** (read from its `.sum`; KMA uses the
catalog origin = the UTC `event_id`). It draws predicted P/S moveout
lines whose velocities default to the **depth-averaged kim1983 layered model integrated to the focal
depth** (read from the per-event `.crh`) — the same scheme as PocketQuake's `viz.plot_record_section`,
so the lines match the model that produced the locations (override with `vp`/`vs`). Other options:
`bandpass=(fmin,fmax)`, `max_dist_km`, `max_stations`, `pre_s`/`post_s`, `ax=` (embed). A standalone
version of PocketQuake's `pipeline/viz.plot_record_section`.
`./record_section.sh` builds the example notebook `09_record_section.ipynb` (shown on a shallow
mining-induced event). It is a fast visual QC of the picks behind every relocation.

## Focal mechanisms (after Phase B)

```bash
./focal_mechanisms.sh          # build + execute 10_focal_mechanisms.ipynb (needs SKHASH_DIR)
# or, programmatically:
from kma_absolute_location.focal_mechanism import run_focal_mechanisms, select_mechanisms
mech = run_focal_mechanisms(which="svi", dang=2)          # cached to focal_mechanisms.csv
sel  = select_mechanisms(mech)                            # A/B OR superb-azimuth, drops ambiguous
```

PhaseNet+ writes a first-motion **`Polarity`** (and `Amplitude`) for every P pick. `focal_mechanism.py`
aggregates **all located events into one SKHASH run**: it builds SKHASH's inputs (catalog from the
HypoSVI hypocentres, P-polarity file with a pick-probability gate, **SNR-gated** S/P-ratio file,
station list from the SAC headers, kim1983 velocity model), writes the control file (exposing
**`dang`** = grid spacing, default **2°**), runs SKHASH — which ray-traces takeoff angles from the
model + depth and computes azimuths from station geometry — and writes one tidy
`runs/kma_batch/focal_mechanisms.csv` (the preferred mechanism per event, with `n_solutions`).

**The takeoff-gap trap, and the re-grade.** SKHASH's A/B/C/D grade hard-gates `takeoff_gap > 60°` to
**D** — a purely geometric penalty. Shallow events have all rays leaving at grazing (~90°) takeoff
angles → large takeoff gap → D *even with perfect azimuthal coverage*. But **D also contains genuinely
poorly-fit mechanisms**, so a naive "rescue by azimuthal coverage" wrongly admits bad ones (e.g. a very
shallow event whose grazing rays sample only the focal-sphere equator has a high `polarity_misfit` —
the mechanism is intrinsically ill-constrained). So `max_pgap` is kept at its 90° ceiling (candidates
are still **inverted**, not skipped), and `select_mechanisms` **re-grades**: keep **SKHASH A/B**, plus
events meeting SKHASH's own **B-grade fit criteria** — `prob_mech ≥ 60 %`, fault-plane uncertainty
`≤ 35°`, **`polarity_misfit ≤ 20 %`** (the `mfrac` fit term), `sta_distribution_ratio ≥ 40 %` — with
`azimuthal_gap ≤ 90°` and `num_p_pol ≥ 8`, **relaxing only `takeoff_gap`** (and dropping multi-solution
events). This recovers well-fit geometry-limited events while rejecting poorly-fit ones.
`build_focalmech_nb.py` (notebook `10_focal_mechanisms.ipynb`) shows the quality breakdown, the re-grade
(a `polarity_misfit` histogram separating kept vs rejected D), a beachball map (PyGMT `meca`, coloured by
depth and by faulting style), and example beachballs with per-station first motions. SKHASH is an
external tool (`SKHASH_DIR`, from `code.usgs.gov/esc/SKHASH.git`).

## Deglitching (after Phase B)

PhaseNet+ can trigger on an instrumental **glitch** — a brief, extreme transient — instead of the real
arrival. The motivating case (event 20120810122513, station GKP1) is a ~0.4 s, 12-million-count spike
~0.7 s *before* the real P: PhaseNet+ picked the spike, giving a false early heavily-weighted nearest-
station pick that biased the depth and flipped the first-motion polarity. Three notebooks handle this
end to end, all reproducible:

```bash
./despike_test.sh         # 11 — document the despiker on the GKP1 glitch (before/after picks + prob traces)
./deglitch_catalog.sh     # 12 — scan EVERY located event; isolate the pick-on-glitch subset
./deglitch_reprocess.sh   # 13 — re-pick/re-locate/re-FM that subset, before vs after (needs SKHASH_DIR)
```

**Despiker** (`kma_absolute_location.despike`, `despike_glitch`/`despike_trace`). There is no canonical
seismogram despiker; the baseline is the Hampel filter, but as a general outlier replacer it clips
real-arrival peaks. `despike_glitch` flags a sample only if it passes **both** a **prominence** test (it
stands out from the local signal — a brief run above the surrounding RMS, or an impulse embedded in a
sustained arrival above the arrival's own coda) **and** a **band-limit gate**. The gate is the safeguard
against removing real arrivals: a real seismic arrival — even a strong, sharp, **near-field** P (or a
vertical **P ≫ S** from the radiation pattern) — is band-limited (smooth at ±1–3 samples) and at a
physical amplitude, whereas a glitch is a **sharp single-sample impulse** (`peak > sharp_min ×` the
median of `r` at ±1–3 samples) **or** a **saturation/clip** (`peak > amp_max × MAD`). Verified: removes
the GKP1 and CPR glitches, **spares all real arrivals** (random/near-field traces fall well below both
thresholds — notebook 12 §3), exact identity on clean data. **Intentionally conservative** — zero false
positives, at the cost of possibly missing subtle glitches (acceptable per the project requirement).

> **The band-limit gate, and why it is necessary.** Prominence alone is not enough: a strong, sharp,
> near-field arrival is "prominent" too. An interim prominence-only version falsely despiked real P ≫ S
> verticals and near-field Pohang M2–3 arrivals (worse than doing nothing). The fix is the gate — measured
> at the **immediate** neighbours (±1–3 samples = the band-limit scale), not a wide window — which keeps a
> real arrival (smooth, physical) while still catching a glitch sitting **on** an arrival. Event
> 20150525194637 / CPR is the showcase: a telemetry spike at the S (16.5M×MAD on the E component, a sharp
> impulse) is removed and re-picking **recovers the S**, while the strongest near-field arrivals in the
> catalogue are untouched. Notebook 12 §3 plots the gate (immediate-sharpness vs peak/MAD) for genuine
> glitches vs near-field arrivals, making the criterion fully transparent.

**Scope (efficient + rigorous).** `glitch_prominence` is the conservative, zero-false-positive detector.
Notebook 12 scans all ~11k located events: ~160 traces carry a genuine glitch, but only the **4 events
whose P/S pick actually sits on a glitch** (`glitch_reprocess_targets.csv`) can have a corrupted location —
GKP1 (20120810122513) and three CPR events (20150525194637 / 20150830204027 / 20160714105444). Every other
located event is provably unaffected (despiking is identity there), so re-processing is confined to those 4.

**Re-processing** (`kma_absolute_location.reprocess`). For each target: despike the gathered SAC into a
parallel `runs/kma_batch/despike/` root (only the glitch station changes — clean stations are
bit-identical), **re-pick** (PhaseNet+), **re-locate** (HYPOINVERSE + HypoSVI, reusing the exact per-event
pipeline), and **re-focal-mechanism** (SKHASH) — every quantity **before** (raw) and **after** (despiked)
with identical settings. Notebook 13 draws, for **every** target event, the three before/after figures:
**(1)** picks + waveforms, **(2)** HINV/HypoSVI map (95% error ellipses) + depth section, **(3)** SKHASH
beachball. The headline GKP1 case: P moves +0.8 s onto the real arrival, prob 0.87→0.98, polarity **flips
+0.89→−0.83 (up→down)**, and a masked S is recovered — directly correcting both the location and the
mechanism. CPR (20150525194637): the embedded E-spike on the S is removed and the **S is recovered**. Heavy
compute is cached under `runs/kma_batch/despike/` (`relocations.csv`, `mech_before.csv`, `mech_after.csv`);
`--force` recomputes.

## Files

- `kma_absolute_location/locate_compare.py` / `locate_compare.sh` — Phase A driver + wrapper.
- `kma_absolute_location/build_loc_compare_nb.py` — 3-way comparison notebook builder.
- `kma_absolute_location/hyp_prt.py` — HYPOINVERSE `.prt` covariance parser + 95% ellipse helper.
- `kma_absolute_location/catalog_batch.py` / `locate_catalog.sh` — Phase B per-event batch driver + wrapper.
- `kma_absolute_location/build_summary_nb.py` / `summarize_catalog.sh` — summary-notebook builder + wrapper.
- `kma_absolute_location/build_depth_sections_nb.py` / `depth_structure.sh` — depth-structure builder + wrapper.
- `kma_absolute_location/aoi.py` (`enlarge_aoi`) / `build_aoi_nb.py` / `area_of_interest.sh` — area-of-interest tool + showcase.
- `kma_absolute_location/clustering.py` / `build_clusters_nb.py` / `cluster_seismicity.sh` — HDBSCAN clustering (Ridgecrest method) + Gwangyang check.
- `kma_absolute_location/recordsection.py` (`plot_record_section`) / `build_recordsection_nb.py` / `record_section.sh` — record section + example.
- `kma_absolute_location/focal_mechanism.py` (`run_focal_mechanisms`/`select_mechanisms`/`plot_event_beachball`) / `build_focalmech_nb.py` / `focal_mechanisms.sh` — SKHASH focal mechanisms + beachball map.
- `kma_absolute_location/despike.py` (`despike_glitch`/`despike_trace`/`glitch_prominence`) / `build_despike_test_nb.py` / `despike_test.sh` — coda-prominence despiker + GKP1 documentation notebook.
- `kma_absolute_location/build_deglitch_nb.py` / `deglitch_catalog.sh` — catalogue-wide glitch scan + `pick_on_glitch` scoping.
- `kma_absolute_location/reprocess.py` (`relocate_targets`/`focal_before_after`/`fig_picks`/`fig_locations`/`fig_mechanisms`) / `build_deglitch_reprocess_nb.py` / `deglitch_reprocess.sh` / `run_reprocess.py` — despike→re-pick→re-locate→re-FM of the glitch-affected events, before vs after.
- `$POCKETQUAKE_DIR/external/korea-cluster-relocation/pipeline/core/hyposvi_backend.py` —
  `make_locator` / `locate_batch` (load EikoNet once, per-event SVGD box) + posterior-covariance
  export. (Lives upstream in korea-cluster-relocation; committed there, not in this project.)
