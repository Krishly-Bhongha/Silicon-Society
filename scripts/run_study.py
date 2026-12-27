"""Run a replicated study and write its report (step 12).

    python scripts/run_study.py configs/stage1_study.yaml --out C:/silsoc-runs/stage1 --jobs 4
    python scripts/run_study.py --report C:/silsoc-runs/stage1

The same command continues after a stop. Ctrl+C saves the running worlds first.
"""

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--jobs", type=int, default=4, help="worlds at the same time")
    ap.add_argument("--report", type=Path, help="only rewrite the report of a finished study")
    ap.add_argument("--assay", nargs=2, metavar=("STUDY_JSON", "RUN"), help=argparse.SUPPRESS)   # child process
    a = ap.parse_args()
    from silsoc.study import Study, assay_run, write_report
    if a.assay:
        assay_run(Path(a.assay[0]), a.assay[1])
        return
    from silsoc.analysis.plots import plot_study
    if a.report:
        write_report(a.report)
        plot_study(a.report)
        print((a.report / "report.md").read_text("utf-8"))
        return
    if not a.plan or a.out is None:
        ap.error("give a plan and --out")
    try:
        Study(a.plan, a.out, a.jobs).run()
    except KeyboardInterrupt:
        print("stopped; run the same command again to continue")
        return
    plot_study(a.out)
    print((a.out / "report.md").read_text("utf-8"))


if __name__ == "__main__":
    main()
