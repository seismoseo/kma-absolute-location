"""run_reprocess.py — precompute the deglitch re-processing caches for notebook 13.

Re-locates every glitch target on despiked waveforms (despike -> PhaseNet+ re-pick -> HYPOINVERSE +
HypoSVI) and computes focal mechanisms BEFORE/AFTER with identical SKHASH settings. Writes the caches
under runs/kma_batch/despike/ that notebook 13 loads instantly:

    relocations.csv  despike_flagged.csv  mech_before.csv  mech_after.csv

Heavy (30 events x re-pick + 2 SKHASH runs) so run it once here; the notebook then just reads caches.
"""
import os
import sys

# Cap CPU threads BEFORE importing torch/numpy: CPU HypoSVI (SVGD, 150 particles) otherwise grabs every
# core and thrashes against the catalogue SKHASH run + detection.py. A small pool is both faster (no
# thrash) and kinder to the shared server.
_NTH = os.environ.get("REPROCESS_THREADS", "8")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _NTH)

import torch                                                          # noqa: E402
torch.set_num_threads(int(_NTH))

from kma_absolute_location import reprocess as rp                     # noqa: E402

force = "--force" in sys.argv

print("[run_reprocess] loading targets ...", flush=True)
tg = rp.load_targets()
print(f"[run_reprocess] {len(tg)} targets", flush=True)

print("[run_reprocess] relocating on despiked waveforms ...", flush=True)
after, flagged = rp.relocate_targets(tg, force=force, progress=True)
print(f"[run_reprocess] relocated {len(after)} events; "
      f"{flagged[flagged.nflagged > 0].event_id.nunique()} events had >=1 despiked trace", flush=True)

print("[run_reprocess] focal mechanisms before/after (SKHASH) ...", flush=True)
before_mech, after_mech = rp.focal_before_after(tg, after, force=force, num_cpus=1)
print(f"[run_reprocess] FM before={len(before_mech)} after={len(after_mech)} events", flush=True)

print("[run_reprocess] DONE", flush=True)
