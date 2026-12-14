"""PTA-IRT on Verified-New: train on 70 packaged agents, test on unseen leaderboard agents. Rebuilds stratified S."""
from budgetcert.paths import DATA, PTA_RESULTS, REPO_LEGACY_ROOT
import argparse, sys
from pathlib import Path
ROOT = REPO_LEGACY_ROOT; sys.path.insert(0, str(ROOT))
import pta.e2e as e2e
p = argparse.ArgumentParser()
p.add_argument("--data", default="swe_verified_new"); p.add_argument("--fold", default="verified_new")
p.add_argument("--tag", default="student_only"); p.add_argument("--skip-build", action="store_true")
p.add_argument("--max-epochs", type=int, default=50); p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
e2e.BENCH["verified_new"] = {"data": DATA/a.data, "fold": DATA/"folds"/a.fold, "min_cells": 0}
frozen = DATA / "frozen_calib/verified_new_strata_k7_width_prop_add.json"
if not a.skip_build:
    e2e.build_strata_frozen(bench="verified_new", n_bins=7, binning="width", quota="prop", max_epochs=a.max_epochs, seed=a.seed, dest=frozen, a_delta_mode="add")
e2e.run_pta_e2e(bench="verified_new", frozen=frozen, out_json=PTA_RESULTS/f"verified_new_{a.tag}.json", hp_json=PTA_RESULTS / "_hp_ref_lupi.json", max_epochs=a.max_epochs, seed=a.seed, a_delta_mode="add")
