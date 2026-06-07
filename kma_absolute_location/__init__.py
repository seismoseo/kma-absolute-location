"""kma_absolute_location — absolute relocation of KMA-catalogue events (HYPOINVERSE + HypoSVI, GPU).

A thin project layered on an existing **PocketQuake** checkout: it reuses PocketQuake's STP
download + orchestration and the bundled `korea-cluster-relocation` pipeline (picking, HYPOINVERSE,
HypoSVI). It does not vendor them — it puts them on `sys.path` from the PocketQuake directory.

Resolution of the PocketQuake checkout (first hit wins):
  1. $POCKETQUAKE_DIR
  2. POCKETQUAKE_DIR=... in this project's `.env`
  3. the default below (/home/msseo/works/15.PocketQuake)

Importing this package puts `pocketquake` and the eq-cycle `pipeline` on sys.path, so modules can
`from pocketquake import stp_bridge` and `from pipeline import config`.
"""
import os
import sys

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_DEFAULT_POCKETQUAKE = "/home/msseo/works/15.PocketQuake"


def _load_env_file(path, only_key=None):
    """Minimal .env loader: KEY=VALUE lines, setdefault into os.environ (does not override)."""
    if not os.path.isfile(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if only_key is None or k == only_key:
            os.environ.setdefault(k, v)


# project .env may define POCKETQUAKE_DIR (only that key is read here; credentials come from
# PocketQuake's own .env, loaded by the shell wrappers).
_load_env_file(os.path.join(PROJECT_DIR, ".env"))

POCKETQUAKE_DIR = os.environ.get("POCKETQUAKE_DIR", _DEFAULT_POCKETQUAKE)
EQCYCLE_DIR = os.path.join(POCKETQUAKE_DIR, "external", "korea-cluster-relocation")

if not os.path.isdir(POCKETQUAKE_DIR):
    raise RuntimeError(
        f"PocketQuake checkout not found at {POCKETQUAKE_DIR!r}. Set POCKETQUAKE_DIR in "
        f"{os.path.join(PROJECT_DIR, '.env')} (see .env.example).")
if not os.path.isdir(EQCYCLE_DIR):
    raise RuntimeError(
        f"korea-cluster-relocation not found under {POCKETQUAKE_DIR}. Is the PocketQuake "
        f"submodule checked out? Expected {EQCYCLE_DIR}.")

for _p in (POCKETQUAKE_DIR, EQCYCLE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = ["PROJECT_DIR", "POCKETQUAKE_DIR", "EQCYCLE_DIR"]
