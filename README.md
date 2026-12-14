# Replication package: TITRATE: Evaluating LLM Agents with Fewer Executions

Junda He, Zhensu Sun, Yuling Shi, Zhou Yang, David Lo

This repository contains the code, the benchmark response matrices and the result files behind every table and figure
of the paper. Every table can be rebuilt from the result files alone, without rerunning an experiment.
`docs/TABLES.md` gives the source of each table. Each experiment can also be rerun from the response matrices in
`data/`.

## Layout

```
budgetcert/          the method and every experiment (python -m budgetcert.<subpackage>.<module>)
  core/              2PL fit with penalized discriminations, agent splits, result loading, repeated-attempt model
  certificate/       adaptive evaluation, stopping rule, group-budget rule
  prediction/        score prediction and task-count curves
  reruns/            rerun allocation on benchmarks with repeated attempts
  baselines/         drivers for the authors' released baseline code (Fluid, ATLAS, tinyBenchmarks, PTA-IRT, CTT)
  pilots/, audit/    conformal variant and randomized variant
  toolathlon/, rebuttal/   Toolathlon experiments and the additional analyses in the appendix
  paper_tables/, figures/  table and figure generators (read results/ only)
  data_prep/         rebuilding the response matrices from public leaderboards
  paths.py           every location, overridable with BUDGETCERT_* environment variables
pta/, traj/          the PTA-IRT baseline package and its trajectory summarizer
data/                response matrices (agents x tasks) and the fixed agent splits (data/folds/)
results/             result files that the tables are generated from
work/atlas_work/     outputs of ATLAS's released R pipeline that the tables read
logs/                fit diagnostics read by one table
paper_tools/         generator for the discussion-period tables, with the SHA256 of every source file
```

## Setup

```
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

The method runs on CPU. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` when running many splits in parallel.

## Rebuilding the tables

The generators read `results/` and write LaTeX tables to `$BUDGETCERT_PAPER_DIR/tables/` (default `build/paper/`).

```
export BUDGETCERT_PAPER_DIR=build/paper
python -m budgetcert.paper_tables.make_tables        # most appendix tables
python -m budgetcert.paper_tables.main_table         # Tables main and main20
python -m budgetcert.paper_tables.stopping_table     # stopping rule
python -m budgetcert.paper_tables.operating_table
python -m budgetcert.paper_tables.ttt_unified_table
python -m budgetcert.paper_tables.crc_table
python -m budgetcert.paper_tables.active_table
python -m budgetcert.paper_tables.active_pool_table
python -m budgetcert.reruns.runs_joint_summary       # joint run budget (printed)
python -m budgetcert.figures.fig_runs
python paper_tools/make_rebuttal_tables.py           # discussion-period tables, from paper_tools/rebuttal_evidence.json
```

Some tables in the paper combine the output of two generators, or use shorter row labels than the generator.
`docs/TABLES.md` lists these cases. The numbers are the same.

## Rerunning an experiment

Each experiment writes its result file under `results/`. To check a rerun against the released file, point
`BUDGETCERT_RESULTS` at a copy of `results/`, delete the file to be reproduced, rerun, and compare the numeric fields.
The main settings are:

```
# score prediction curves (score tables and task-count tables)
LAM_SRC=cert_eval_nocap_v11 LAM_SPLIT=1 CERT_CAP=99 SP_DENSE=1 python -m budgetcert.prediction.score_pred <tag>
# stopping rule
CAL=cond python -m budgetcert.certificate.stop_rule <tag>
# rerun allocation on Terminal-Bench 2.0
python -m budgetcert.reruns.dyn_repeat
```

`<tag>` is one of `indep_verified`, `indep_lite`, `hal:corebench_hard`, `hal:taubench_airline` and `tb2`.
Append `@chrono` for the time split. All splits are drawn from fixed seeds.

## Baselines

The baselines run the authors' released code. Clone each repository at the commit given in Appendix B.2 of the paper
into `data/external/` (or set `BUDGETCERT_EXTERNAL`):
Fluid (`allenai/fluid-benchmarking`), ATLAS (`Peiyu-Georgia-Li/ATLAS`, needs R with `mirt` and `catR`; set
`BUDGETCERT_R_ENV` to the R environment), tinyBenchmarks (`felipemaiapolo/tinyBenchmarks`; optional
`BUDGETCERT_TINY_ENV`) and PTA-IRT (`pta/`). Their outputs used in the paper are already in `results/` and
`work/atlas_work/`.

## Data

`data/` holds the response matrices rebuilt from the public leaderboards of SWE-bench Verified, SWE-bench Lite,
SWE-bench Full, the HAL leaderboard (CORE-bench Hard and tau-bench airline), Terminal-Bench 1.0, 2.0, 2.1, 3.0 and 4.0
and Toolathlon. Each directory has `matrix.csv` (agents x tasks) and `metadata.json` (task ids and agents with
submission dates). Benchmarks with repeated attempts also have `successes.npy` and `trials.npy`.
`docs/DATA.md` describes the files. The raw trajectories are not included; `budgetcert/data_prep/` rebuilds the
matrices from the leaderboards.
