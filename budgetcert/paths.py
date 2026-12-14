"""Every filesystem location the code uses.  Large inputs live outside the repository; override with env vars."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("BUDGETCERT_RESULTS", REPO / "results"))   # experiment outputs (JSON, tracked)
LOGS = Path(os.environ.get("BUDGETCERT_LOGS", REPO / "logs"))
PTA_RESULTS = RESULTS / "pta_irt"          # PTA-IRT baseline runs (formerly PTA-IRT/results)
PTA_LOGS = LOGS / "pta_irt"
FIGS = REPO / "figs"

# Response matrices, trajectories and third-party code (~28 GB, not tracked).
DATA = Path(os.environ.get("BUDGETCERT_DATA", REPO / "data"))
EXTERNAL = Path(os.environ.get("BUDGETCERT_EXTERNAL", DATA / "external"))
TRAJS = Path(os.environ.get("BUDGETCERT_TRAJS", REPO / "data" / "trajs"))
TESTLOGS = Path(os.environ.get("BUDGETCERT_TESTLOGS", REPO / "data" / "testlogs"))
# Intermediate working copies of the official baselines (rebuilt by baselines/*_official.py).
WORK = Path(os.environ.get("BUDGETCERT_WORK", REPO / "work"))
# Where paper_tables/ and figures/ write their .tex / .pdf output.
PAPER_DIR = Path(os.environ.get("BUDGETCERT_PAPER_DIR", REPO / "build" / "paper"))
# Raw downloads that were once kept in a temporary directory (SWE-bench experiments, FFRS, TB1).
SCRATCH = Path(os.environ.get("BUDGETCERT_SCRATCH", DATA / "raw_downloads"))

# Old code addressed files relative to the PTA-IRT root; the remaining such uses resolve against the repository.
REPO_LEGACY_ROOT = REPO
