# Source of each table and figure

"Generator" is the module that writes the table from `results/`. "Results" is what it reads. Where the paper table
combines two outputs or uses shorter row labels, the last column says so; the numbers are unchanged.

## Main text

| Paper table | Generator | Results | Note |
|---|---|---|---|
| Benchmarks | `paper_tools/make_rebuttal_tables.py` | `paper_tools/rebuttal_evidence.json` | |
| Stopping rule (`tab:stop`) | `paper_tables.stopping_table`, then `paper_tools/make_rebuttal_tables.py` | `results/stop_cond/` | Toolathlon row from `results/rebuttal/toolathlon_main/summary.md` (section "Table 2 (stop) row") |
| Operating points (`tab:operating`) | `rebuttal.random_matched` | `results/rebuttal/random_matched/`, `results/rebuttal/toolathlon_main/summary.md` | Toolathlon row added from the second file |
| Fixed budget, a fifth (`tab:main20`) | `paper_tables.main_table` | `results/score_pred_v12/`, `results/fluid_official_*.json`, `results/ctt/`, `results/tiny/`, `work/atlas_work/` | Terminal-Bench 2.0 and Toolathlon columns from `rebuttal.toolathlon_table4` (`results/rebuttal/toolathlon_table4/summary.json`); the paper omits the Spearman column |
| Reruns (`tab:main-reruns`) | assembled | Terminal-Bench 2.0 from `tab:independent-ref`; Toolathlon from the Toolathlon rerun table (`results/rebuttal/toolathlon_baselines/`) and the binomial-2PL row of `results/dyn_repeat_indep_toolathlon/` | |
| Joint run budget (`tab:joint-budget`) | `reruns.runs_joint_summary` | `results/runs_joint/tb2.json`, `results/runs_joint/toolathlon.json` | printed summary, transcribed |
| Tasks to a target ranking (`tab:ttt`) | `paper_tables.ttt_unified_table` | `results/rebuttal/ttt_unified/` | |
| Distribution shift (`tab:main-randomized-shift`) | `paper_tools/make_rebuttal_tables.py` | `results/audit/active_cert/summary.json` | "Default rule" columns added: later submissions from `results/stop_cond/<bench>@chrono.json` (mean of `hit_stop` and `k_mean` at 4 points over the 6 splits); strongest quarter from `results/rebuttal/ability_extrap/summary.md` |

## Appendix

| Paper table | Generator | Results | Note |
|---|---|---|---|
| Score-error targets (`tab:tts`) | `paper_tables.make_tables`, then `paper_tables.make_submission_tables` | `results/score_pred_v12_dense/`, `results/tasks_to_score.json` | |
| Conformal variant (`tab:crc`) | `paper_tables.crc_table` | `results/pilot_crc_compare.json`, `results/crc_table_summary.json` | |
| Historical agents needed (`tab:history-current`) | `rebuttal.history_current` | `results/rebuttal/history_current/` | Toolathlon row from `rebuttal.toolathlon_history` (`results/rebuttal/toolathlon_history/summary.md`) |
| Group-budget reliability (`tab:calibration`) | `paper_tables.make_tables` | `results/cert_eval_nocap_v11/` | |
| Reruns at four budgets, independent reference (`tab:reruns-fixed`, `tab:independent-ref`) | `paper_tables.make_submission_tables` | derived from `tab:reruns_alloc` and `tab:matched` | row labels shortened in the paper |
| Rerun allocation (`tab:reruns_alloc`), misfit check (`tab:gate`), matched reference (`tab:matched`), component attribution (`tab:attrib`), penalty strengths (`tab:lambda`) | `paper_tables.make_tables` | `results/dyn_repeat/`, `results/gate_summary.json`, `results/matched_ref/`, `results/attrib_*.json`, `results/lam_sweep_*.json` | |
| Toolathlon reruns and cost | `paper_tools/make_rebuttal_tables.py`, `rebuttal.toolathlon_cost` | `results/rebuttal/toolathlon_baselines/`, `results/rebuttal/toolathlon_cost/` | |
| Fixed budget, a tenth (`tab:main`) | `paper_tables.main_table` | as `tab:main20` | |
| Oracle bound (`tab:oracle_bound`) | `rebuttal.oracle_bound` | `results/rebuttal/oracle_bound/` | |
| Per-task cost (`tab:cost_general`) | `rebuttal.cost_general` | `results/rebuttal/cost_general/` | |
| Randomized variant (`tab:active`) | `paper_tables.active_table`, then `paper_tools/make_rebuttal_tables.py` | `results/audit/active_cert/` | |
| Missing history (`tab:active_pool`) | `paper_tables.active_pool_table` | `results/audit/` | |

## Figures

| Figure | Generator |
|---|---|
| Runs per test agent (`fig:runs`) | `figures.fig_runs` |
| Overview (`fig:protocol`) | drawn in the paper source |

The scripts in `rebuttal/` and `toolathlon/` rerun their experiment and then write the table. Their result files are
included, so the tables can be checked without rerunning them.
