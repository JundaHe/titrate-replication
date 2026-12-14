"""Run an unchanged static-subset baseline (CTT subset, mid-range subset, tinyBenchmarks) with the Toolathlon loader.

The baseline modules are not edited: baselines/ctt_baseline.py, baselines/mr_panel.py and baselines/tiny_official.py all
take their data from core/compare_all.load, which toolathlon_table4_data.install() extends with an `indep_toolathlon`
branch (majority label per agent-task pair, reference = mean pass rate over attempts, as for `tb2`).  Any other tag
(for example `tb2`, used as the sanity check) goes through the original loader untouched.

Usage (repository root):
  python -m budgetcert.rebuttal.toolathlon_table4_static ctt  <tag>
  python -m budgetcert.rebuttal.toolathlon_table4_static mr   <tag>
  <tinybench python> -m budgetcert.rebuttal.toolathlon_table4_static tiny <tag> [epochs=300]
Outputs go where the baseline writes them: $BUDGETCERT_RESULTS/{ctt,mr}/<tag>.json, tiny/<tag>_e<epochs>.json.
"""
import sys
from budgetcert.rebuttal import toolathlon_table4_data as TD


def main():
    method, tag = sys.argv[1], sys.argv[2]
    print("loader self-check, Toolathlon matrix:", TD.self_check(), flush=True)
    if method == "ctt":
        from budgetcert.baselines import ctt_baseline as M
        TD.install(M); M.main(tag)
    elif method == "mr":
        from budgetcert.baselines import mr_panel as M
        TD.install(M); M.main(tag)
    elif method == "tiny":
        TD.install()                                  # tiny_official imports compare_all.load inside main()
        from budgetcert.baselines import tiny_official as M      # chdir into the authors' tutorials directory
        M.main(tag, int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    else:
        raise SystemExit(f"unknown method {method}")


if __name__ == "__main__":
    main()
