"""One coordinator for the short experimental campaign."""
import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from benchmark_runner import Runner
from cases import MODULES, matrix


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("module",choices=("all","smoke",*MODULES,"exp4a","exp4b"),default="all",nargs="?")
    parser.add_argument("--run-id",default="run01")
    parser.add_argument("--initialization",choices=("random","pretrained"),default="random")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if not args.run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in args.run_id) or args.run_id in (".",".."):
        parser.error("Use a simple run ID")
    selected=MODULES if args.module=="all" else (args.module,)
    cases=[case for module in selected for case in matrix(module)]
    if args.module!="smoke" and int(os.environ.get("NNODES","2"))!=2:
        parser.error("The formal campaign requires NNODES=2")
    if args.dry_run:
        print(json.dumps([asdict(case) for case in cases],indent=2))
        return
    os.environ.setdefault("RESULTS_DIR",str(ROOT/"rebuttal_h20/results"))
    runner=Runner(args)
    outcomes=runner.run(cases)
    if runner.leader:
        from summarize_for_rebuttal import write_report
        print(write_report(runner.root))
    if args.module=="smoke" and any(row["status"]!="ok" for row in outcomes):
        raise SystemExit("Ablation smoke gate failed")


if __name__=="__main__":
    main()
