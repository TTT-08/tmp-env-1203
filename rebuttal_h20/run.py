"""One coordinator for the short experimental campaign."""
import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from benchmark_runner import Runner, atomic_json
from cases import MODULES, QUICK_MATRIX, matrix, unique_cases


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("module",choices=("all","smoke",*MODULES,"exp4a","exp4b"),default="all",nargs="?")
    parser.add_argument("--run-id",default="review03")
    parser.add_argument("--profile",choices=("quick","full"),default="quick")
    parser.add_argument("--initialization",choices=("random","pretrained"),default="random")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if not args.run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in args.run_id) or args.run_id in (".",".."):
        parser.error("Use a simple run ID")
    selected=MODULES if args.module=="all" else (args.module,)
    cases=unique_cases(case for module in selected for case in matrix(module,profile=args.profile))
    if args.module!="smoke" and int(os.environ.get("NNODES","2"))!=2:
        parser.error("The formal campaign requires NNODES=2")
    if args.dry_run:
        print(json.dumps([asdict(case) for case in cases],indent=2))
        return
    os.environ.setdefault("RESULTS_DIR",str(ROOT/"rebuttal_h20/results"))
    runner=Runner(args)
    campaign=runner.root/"campaign.json"
    settings={"profile":args.profile,"initialization":args.initialization,
              "mock_data":os.environ.get("MOCK_DATA","1")}
    if args.profile == "quick":
        settings["matrix"] = QUICK_MATRIX
    if runner.leader:
        runner.root.mkdir(parents=True,exist_ok=True)
        if campaign.exists() and json.loads(campaign.read_text())!=settings:
            raise ValueError("Campaign settings changed. Use a new run ID.")
        if not campaign.exists() and any(runner.root.glob("*/*/*/summary.json")):
            raise ValueError("Legacy campaign has no profile metadata. Use a new run ID.")
        atomic_json(campaign,settings)
    elif runner.wait_for(campaign)!=settings:
        raise ValueError("The node controllers selected different campaign settings")
    outcomes=[]
    for module in selected:
        outcomes.extend(runner.run(matrix(module,profile=args.profile)))
        if runner.leader:
            from summarize_for_rebuttal import write_report
            print(write_report(runner.root),flush=True)
    if args.module=="smoke" and any(row["status"]!="ok" for row in outcomes):
        raise SystemExit("Ablation smoke gate failed")


if __name__=="__main__":
    main()
