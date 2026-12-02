"""Run the requested experiment matrix, retaining measurements and failures."""
import argparse
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from experiment_matrix import (
    BOUNDARY_SEQUENCES, COMPRESSED, GIB, exp4_boundary, exp4_controlled,
    exp4_dynamic, exp4_feasible, exp4_variance, exp5_training, micro_cases, probe_case,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_ENV = ("NCCL_ALGO", "NCCL_PROTO", "NCCL_NVLS_ENABLE")
DEVICE_OOM = re.compile(
    r"CUDA out of memory|CUDA error(?:[: ]+)out of memory|CUDA_ERROR_OUT_OF_MEMORY|"
    r"cudaErrorMemoryAllocation|torch\.OutOfMemoryError|cuda failure(?:[: ]+)out of memory",
    re.I,
)
NO_ALGORITHM = re.compile(r"no (?:valid )?algorithm(?:/protocol)?|unsupported algorithm", re.I)


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rank_aggregate(folder, case, mode, world):
    ranks = [json.loads(path.read_text()) for path in sorted(folder.glob("rank-*.json"))]
    if len(ranks) != world or {r["rank"] for r in ranks} != set(range(world)):
        raise ValueError(f"Expected {world} distinct rank outputs")
    histories = [r.get("rows", r.get("steps", [])) for r in ranks]
    measured = [[step for step in history if step.get("phase", "measure") == "measure"]
                for history in histories]
    if any(len(steps) != case.iterations for steps in measured):
        raise ValueError("Measured iteration count differs across ranks")
    step_seconds = [max(steps[i]["seconds"] for steps in measured) for i in range(case.iterations)]
    wall_seconds = sum(step_seconds)
    mean_seconds = wall_seconds / len(step_seconds)
    if mean_seconds <= 0:
        raise ValueError("Time measurement must be positive")
    result = {
        "mean_step_s": mean_seconds, "std_step_s": statistics.stdev(step_seconds) if len(step_seconds)>1 else 0,
        "timed_wall_ms": wall_seconds * 1000, "world": world,
    }
    for period in ("1", "20"):
        samples = [r.get("nvml", {}).get(period) for r in ranks]
        required = mode == "dual_nvml" or (mode == "memory1" and period == "1")
        if required or any(samples):
            if not all(sample and sample["samples"] and sample["peak_bytes"] for sample in samples):
                raise ValueError(f"Missing rank NVML peaks for {period} ms")
            result[f"nvml_peak_{period}ms_gib"] = max(x["peak_bytes"] for x in samples) / GIB
    if mode == "dual_nvml":
        result["nvml_max_paired_gap_gib"] = max(
            abs(r["nvml"]["1"]["peak_bytes"] - r["nvml"]["20"]["peak_bytes"]) / GIB for r in ranks
        )
    if case.model:
        if any(r.get("global_batch") != 128 or r.get("micro_batch") != 1 or r.get("tp") != case.tp for r in ranks):
            raise ValueError("Training rank output does not match batch or parallelism settings")
        expected = {"NCCL_ALGO": None, "NCCL_PROTO": None, "NCCL_NVLS_ENABLE": "1"}
        if case.method == "raw" and any(r.get("nccl_policy") != expected for r in ranks):
            raise ValueError("Native training did not report the unrestricted NVLS policy")
        result["tokens_per_s"] = 128 * case.sequence / mean_seconds
        if case.controlled:
            signatures = [r["scope_signature"] for r in sorted(ranks, key=lambda r:r["rank"])]
            if any(not signature for signature in signatures):
                raise ValueError("Missing controlled compression scope")
            result["scope_signatures"] = signatures
        if case.method == "runtime":
            cold = [history[0].get("cold_start") for history in histories]
            if not all(row and row["keys"] for row in cold):
                raise ValueError("Missing runtime cold-start measurements")
            result.update(
                step0_unique_keys=len({tuple(key) for row in cold for key in row["keys"]}),
                step0_setup_s=max(row["setup_total_s"] for row in cold),
                step0_workspace_s=max(row["workspace_setup_s"] for row in cold),
                step0_profiling_s=max(row["stage_profiling_s"] for row in cold),
            )
            counters = [history[-1]["runtime_stats"] for history in histories]
            if case.shapes:
                checks = [row for steps in measured for row in steps]
                maximum = lambda key: max(row[key] for row in checks)
                result.update(
                    dynamic_steps=case.iterations,
                    dynamic_sequences=sorted({row["seq"] for row in checks}),
                    dynamic_budgets=sorted({row["workspace_budget_bytes"] for row in checks}),
                    max_new_cuMemCreate_calls=maximum("new_cuMemCreate_calls"),
                    max_new_ncclCommRegister_calls=maximum("new_ncclCommRegister_calls"),
                    max_new_ncclCommWindowRegister_calls=maximum("new_ncclCommWindowRegister_calls"),
                )
                result["dynamic_pass"] = (
                    len(result["dynamic_sequences"]) == len(result["dynamic_budgets"]) == 2
                    and all(
                        row["new_cuMemCreate_calls"] == row["new_ncclCommRegister_calls"]
                        == row["new_ncclCommWindowRegister_calls"] == 0
                        and 0 < row["workspace_budget_bytes"] <= row["historical_pool_max_bytes"]
                        and row["runtime_stats"]["pool_physical_bytes"] <= row["historical_pool_max_bytes"]
                        for row in checks
                    )
                )
        else:
            counters = []
    else:
        counters = [r["after"] for r in ranks] if case.method == "runtime" else []
        input_sizes = {r["bytes_per_rank_per_iter"] for r in ranks}
        if len(input_sizes) != 1:
            raise ValueError("Completed input size differs across ranks")
        completed = case.iterations * input_sizes.pop()
        result["completed_input_bytes"] = completed
        result["throughput_gbs"] = completed / wall_seconds / 1e9
        result["cluster_throughput_gbs"] = result["throughput_gbs"] * world
        if case.pool_mode:
            rank_wait = [r["after"]["slot_wait_ms"] - r["before"]["slot_wait_ms"] for r in ranks]
            result["slot_wait_ms_by_rank"] = rank_wait
            result["slot_wait_calls_by_rank"] = [
                r["after"]["slot_wait_calls"] - r["before"]["slot_wait_calls"] for r in ranks
            ]
            result["cumulative_slot_wait_ms"] = max(rank_wait)
            result["stream_stall_pct"] = 100 * max(rank_wait) / result["timed_wall_ms"]
            if mode == "profile":
                overlaps = [statistics.mean(row["gpu_overlap_ms"] for row in steps) for steps in measured]
                result["gpu_overlap_ms_per_iter"] = statistics.mean(overlaps)
                result["gpu_overlap_ms_per_iter_by_rank"] = overlaps
        if case.group == "exp2_chain":
            delta = [r["nvml"]["1"]["peak_bytes"] - r["base_used_bytes"] for r in ranks]
            if any(value < 0 for value in delta):
                raise ValueError("Device peak fell below its pre-communication baseline")
            result["communication_peak_gib"] = max(delta) / GIB
            if case.method == "runtime":
                if case.nodes == 1:
                    result["registration_verified"] = all(
                        r["after"]["symmetric_ipc_imports"] > 0 and r["after"]["symmetric_windows"] > 0
                        for r in ranks
                    )
                    result["registration_path"] = "symmetric CUDA IPC"
                else:
                    result["registration_verified"] = all(
                        r["after"]["gpudirect_rdma_registrations"] > 0 for r in ranks
                    )
                    result["registration_path"] = "GPUDirect RDMA"
    if counters:
        result["pool_peak_gib"] = max(row["pool_peak_bytes"] for row in counters) / GIB
        result["max_selected_k"] = max(row["max_selected_k"] for row in counters)
    if case.group == "exp2_single" and case.method == "runtime" and result["max_selected_k"] != case.depth:
        raise ValueError(f"Runtime selected K={result['max_selected_k']} but requested K={case.depth}")
    return result


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = Path(os.environ.get("RESULTS_DIR", ROOT / "results")) / args.run_id
        self.node_rank = int(os.environ.get("NODE_RANK", "0"))
        self.manual = os.environ.get("LAUNCHER", "manual") == "manual"
        self.leader = not self.manual or self.node_rank == 0
        self.timeout = int(os.environ.get("SUITE_CASE_TIMEOUT", "7200"))
        self.nproc = int(os.environ.get("NPROC_PER_NODE", "8"))
        if self.nproc != 8:
            raise ValueError("The experiment matrix assumes eight GPUs per node")

    def wait_for(self, path):
        deadline = time.monotonic() + self.timeout + 120
        while not path.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Coordinator did not produce {path.name} in {path.parent}")
            time.sleep(1)
        return json.loads(path.read_text())

    def command(self, case, folder):
        worker = (ROOT / "training_adapters/full_training_worker.py" if case.model
                  else ROOT / "scripts/micro_worker.py")
        method = {"runtime": "coccl", "compute": "raw"}.get(case.method, case.method) if case.model else case.method
        command = [
            "bash", str(ROOT / "scripts/launch.sh"), str(worker), "--output", str(folder),
            "--method", method, "--codec", case.codec,
            "--warmup", str(case.warmup), "--iterations", str(case.iterations),
        ]
        if case.model:
            command += [
                "--model", case.model, "--seq", str(case.sequence), "--tp", str(case.tp),
                "--micro-batch", "1", "--global-batch", "128", "--recompute", "selective",
                "--initialization", self.args.initialization,
            ]
            if case.controlled:
                command += ["--controlled"]
            if case.shapes:
                command += ["--dynamic-check", "--shape-sequence", ",".join(map(str,case.shapes))]
        else:
            command += ["--op", case.op, "--bytes", str(case.size), "--depth", str(case.depth)]
            if case.auto:
                command += ["--auto"]
            if case.pool_mode:
                command += ["--pool-mode", case.pool_mode]
        return command

    def environment(self, case, mode):
        env = os.environ.copy()
        for key in (*POLICY_ENV, "SUITE_COMPUTE_ONLY", "SUITE_SHARED_CODEC",
                    "SUITE_MAX_POOL_SLOTS", "SUITE_POOL_CAP_BYTES", "LOOMRT_TIE_BREAK_POLICY",
                    "COCCL_PAPER_WORKSPACE", "COCCL_PAPER_WORKSPACE_BUDGET_BYTES",
                    "SUITE_DISABLE_REGISTRATION", "COCCL_A_INDEPENDENT_WINDOWS",
                    "COCCL_PAPER_TARGET_SLICE_BYTES"):
            env.pop(key, None)
        env.update(case.environment)
        env.update(
            CASE_NNODES=str(case.nodes), SUITE_MEASURE_MODE=mode,
            INTRO_METHOD="coccl" if case.method=="runtime" else case.method,
            BENCH_ALIGNED_ASYNC="1", BENCH_SYNC_POLICY="async", BENCH_OUTPUT_MODE="sizes",
            BENCH_POOL_BACKEND="vmm", NCCL_CUMEM_ENABLE="1",
        )
        if case.model:
            env["NCCL_NVLS_ENABLE"] = "1"
        if case.method == "compute":
            env["SUITE_COMPUTE_ONLY"] = "1"
            env["INTRO_METHOD"] = "raw"
        if case.policy:
            env["LOOMRT_TIE_BREAK_POLICY"] = case.policy
        return env

    def trial(self, case, mode):
        folder = self.root / case.group / case.name / mode
        summary = folder / "summary.json"
        marker = folder / "case.json"
        context = {"initialization": self.args.initialization, "mock_data": os.environ.get("MOCK_DATA","1")}
        conditions = json.loads(json.dumps({**asdict(case), **context, "mode": mode}))
        if summary.is_file():
            report = json.loads(summary.read_text())
            if report["conditions"] != conditions:
                raise ValueError(f"Case settings changed in {folder}. Use a new run ID.")
            return report
        if self.leader:
            if marker.exists():
                raise ValueError(f"Partial trial exists in {folder}. Use a new run ID.")
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(marker, conditions)
        else:
            if self.wait_for(marker) != conditions:
                raise ValueError("The node controllers selected different experiment settings")
        rc, timeout = 0, False
        if not self.manual or self.node_rank < case.nodes:
            print(f"RUN {case.group}/{case.name}/{mode}", flush=True)
            with (folder / f"launcher-{self.node_rank}.log").open("w") as output:
                process = subprocess.Popen(self.command(case, folder), env=self.environment(case, mode),
                                           stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = process.wait(self.timeout)
                except subprocess.TimeoutExpired:
                    timeout = True
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        rc = process.wait(30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        rc = process.wait()
        if not self.leader:
            return self.wait_for(summary)
        report = {"conditions": conditions, "returncode": rc, "status": "ok"}
        if rc == 0 and not timeout:
            try:
                report.update(rank_aggregate(folder, case, mode, case.nodes*self.nproc))
            except (ValueError, KeyError, OSError) as error:
                report.update(status="incomplete", reason=str(error))
        else:
            diagnostics = "\n".join(path.read_text(errors="replace") for pattern in ("error-*.txt","launcher-*.log")
                                    for path in folder.glob(pattern))
            if timeout:
                report["status"] = "timeout"
            elif DEVICE_OOM.search(diagnostics):
                report["status"] = "oom"
            elif NO_ALGORITHM.search(diagnostics):
                report["status"] = "unsupported"
            else:
                report["status"] = "failed"
        atomic_json(summary, report)
        self.write_group(case.group)
        print(f"RESULT {case.group}/{case.name}/{mode} {report['status']}", flush=True)
        return report

    def write_group(self, group):
        directory = self.root / group
        rows = []
        for path in sorted(directory.glob("*/*/summary.json")):
            report = json.loads(path.read_text())
            rows.append({**report.pop("conditions"), **report})
        fields = sorted(set().union(*(row.keys() for row in rows)))
        target = directory / "metrics.csv"
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w",newline="",encoding="utf-8") as output:
            writer = csv.DictWriter(output,fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key:json.dumps(value) if isinstance(value,(list,dict)) else value
                                 for key,value in row.items()})
        temporary.replace(target)

    def run(self, cases):
        return [self.trial(case, mode) for case in cases for mode in case.modes]

    def boundary(self):
        for sequence in BOUNDARY_SEQUENCES:
            reference = self.trial(probe_case(sequence, "runtime"), "timing")
            if reference["status"] != "ok":
                continue
            for method in COMPRESSED:
                result = self.trial(probe_case(sequence, method), "timing")
                if result["status"] != "oom":
                    break
            else:
                return sequence
        return None


def static_plan(args):
    experiment = args.experiment
    tests = []
    if experiment == "smoke":
        return micro_cases(experiment)
    for name in ("1", "2", "3"):
        if experiment in ("all", name):
            tests.extend(micro_cases(name))
    if experiment in ("all", "4"):
        if args.stage in ("all", "feasible"):
            tests.extend(exp4_feasible(args.seq_feasible))
        if args.stage == "controlled":
            tests.extend(case for case in exp4_feasible(args.seq_feasible) if case.method == "compute")
        if args.stage in ("all", "variance"):
            tests.extend(exp4_variance(args.seq_feasible))
        if args.stage in ("all", "dynamic"):
            tests.append(exp4_dynamic(args.seq_feasible))
        if args.stage in ("all", "controlled"):
            tests.extend(exp4_controlled(args.seq_feasible,"feasible"))
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all", choices=("all","smoke","1","2","3","4","5"))
    parser.add_argument("--stage", default="all", choices=("all","feasible","variance","dynamic","controlled","boundary"))
    parser.add_argument("--seq-feasible", type=int, default=8192)
    parser.add_argument("--seq-8b", type=int, default=8192)
    parser.add_argument("--initialization", default="random", choices=("random","pretrained"))
    parser.add_argument("--run-id", default="run01")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*",args.run_id):
        parser.error("Run ID must start with a letter or digit")
    if args.seq_feasible <= 0 or args.seq_8b <= 0 or args.seq_feasible % 2:
        parser.error("Positive sequence lengths and an even feasible length are required")
    boundary = args.experiment in ("all","4") and args.stage in ("all","boundary","controlled")
    tests = static_plan(args)
    exp5 = []
    if args.experiment in ("all","5"):
        exp5 = micro_cases("5") + exp5_training(args.seq_feasible)
        from dataclasses import replace
        exp5 = [replace(case,sequence=args.seq_8b) if case.model=="8b" else case for case in exp5]
    if args.dry_run:
        print(json.dumps({
            "cases": [asdict(case) for case in tests+exp5],
            "boundary_probe": {"sequences": BOUNDARY_SEQUENCES, "methods": ("runtime",*COMPRESSED),
                               "fallback_tp": 8, "requires": "runtime ok and all four others CUDA OOM"}
                              if boundary else None,
        },indent=2))
        return
    runner = Runner(args)
    outcomes = runner.run(tests)
    if boundary:
        point = runner.boundary()
        if runner.leader:
            atomic_json(runner.root / "sequence_selection.json",
                        {"seq_feasible":args.seq_feasible,"seq_boundary":point,
                         "tested_grid":BOUNDARY_SEQUENCES})
        if point is not None:
            if args.stage in ("all","boundary"):
                runner.run(exp4_boundary(point))
            if args.stage in ("all","controlled"):
                runner.run(exp4_controlled(point,"boundary"))
        elif runner.leader:
            print("No measured boundary met the success and four-OOM gate",flush=True)
    runner.run(exp5)
    if runner.leader and args.experiment=="all":
        from summarize_metrics import OUTPUT, Report

        report_path = runner.root / OUTPUT
        report_path.write_text(Report(runner.root).render(),encoding="utf-8")
        print(report_path)
    if args.experiment=="smoke" and any(row["status"]!="ok" for row in outcomes):
        raise SystemExit("Smoke suite has unsuccessful cases")


if __name__ == "__main__":
    main()
