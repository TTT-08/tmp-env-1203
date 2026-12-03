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

from experiment_matrix import GIB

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
        "mean_step_s": mean_seconds, "std_step_s": statistics.stdev(step_seconds) if len(step_seconds)>1 else None,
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
    if case.group=="exp2_dynamic":
        checks=[r.get("dynamic_cache",{}) for r in ranks]
        if not all(c.get("passed") and len(c.get("shapes_bytes",[]))==2 and len(c.get("budgets_bytes",[]))==2 for c in checks):
            raise ValueError("Missing dynamic cache verification")
        result["dynamic_cache_pass"]=True
        result["dynamic_cache_by_rank"]=checks
    if case.variant and case.model and case.codec=="sdp4bit":
        if not all(set(r.get("ablation_checks",{}))=={"dp","ag","tp"} for r in ranks):
            raise ValueError("Missing SDP4Bit training role checks")
        result["ablation_checks_by_rank"]=[r["ablation_checks"] for r in ranks]
    if case.model:
        if any(r.get("global_batch") != 128 or r.get("micro_batch") != 1 or r.get("tp") != case.tp for r in ranks):
            raise ValueError("Training rank output does not match batch or parallelism settings")
        expected = {"NCCL_ALGO": None, "NCCL_PROTO": None, "NCCL_NVLS_ENABLE": None}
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
        if case.pool_mode or case.variant:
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
        if case.group == "exp4a_chain":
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
    if case.model:
        result["step0_wall_s"] = max(history[0]["seconds"] for history in histories)
        steady = [max(history[i]["seconds"] for history in histories)
                  for i in range(3, min(9, min(map(len,histories))))]
        result["step3_to8_mean_s"] = statistics.mean(steady) if steady else None
        result["cold_reference"] = f"Step3..{min(8,min(map(len,histories))-1)}" if steady else "short measured step"
        result["cold_reference_mean_s"] = result["step3_to8_mean_s"] if steady else mean_seconds
        result["cold_wall_excess_s"] = result["step0_wall_s"] - result["cold_reference_mean_s"]
    if case.group == "exp4b":
        diagnostics = "\n".join(path.read_text(errors="replace") for path in folder.glob("launcher-*.log"))
        lines = diagnostics.splitlines()
        algo_lines = [line for line in lines if re.search(r"NCCL_ALGO.*"+case.algorithm,line,re.I)]
        proto_lines = [line for line in lines if re.search(r"NCCL_PROTO.*Simple",line,re.I)]
        result["protocol_request_evidence"] = bool(algo_lines and proto_lines)
        result["protocol_evidence"] = False  # Environment echoes do not establish the executed algorithm.
        result["protocol_verification"] = "Inspect actual collective/kernel selection; request logs alone are insufficient"
        result["protocol_log_evidence"] = {"algorithm":algo_lines[:4],"protocol":proto_lines[:4]}
    if case.group == "exp4a_single" and case.method == "runtime" and result["max_selected_k"] != case.depth:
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
        if not case.model and getattr(self.args,"profile","full")=="quick":
            command += ["--quick-test"]
        if case.model:
            command += [
                "--model", case.model, "--seq", str(case.sequence), "--tp", str(case.tp),
                "--micro-batch", "1", "--global-batch", "128", "--recompute", "selective",
                "--initialization", self.args.initialization,
                "--depth",str(case.depth),"--auto" if case.auto else "--no-auto",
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
        if case.variant:
            command += ["--variant", case.variant]
        if not case.model:
            command += ["--execution", case.execution]
        return command

    def environment(self, case, mode):
        env = os.environ.copy()
        for key in (*POLICY_ENV, "SUITE_COMPUTE_ONLY", "SUITE_SHARED_CODEC",
                    "SUITE_MAX_POOL_SLOTS", "SUITE_POOL_CAP_BYTES", "LOOMRT_TIE_BREAK_POLICY", "LOOMRT_TIE_BREAK",
                    "COCCL_PAPER_WORKSPACE", "COCCL_PAPER_WORKSPACE_BUDGET_BYTES",
                    "SUITE_DISABLE_REGISTRATION", "COCCL_A_INDEPENDENT_WINDOWS",
                    "COCCL_PAPER_TARGET_SLICE_BYTES", "BENCH_FIG9", "SUITE_DYNAMIC_CACHE"):
            env.pop(key, None)
        env.update(case.environment)
        env.update(
            CASE_NNODES=str(case.nodes), SUITE_MEASURE_MODE=mode,
            SUITE_QUICK_TEST="1" if getattr(self.args,"profile","full")=="quick" else "0",
            INTRO_METHOD="coccl" if case.method=="runtime" else case.method,
            BENCH_ALIGNED_ASYNC="1", BENCH_SYNC_POLICY="async", BENCH_OUTPUT_MODE="sizes",
            BENCH_POOL_BACKEND="vmm", NCCL_CUMEM_ENABLE="1",
        )
        if case.method == "compute":
            env["SUITE_COMPUTE_ONLY"] = "1"
            env["INTRO_METHOD"] = "raw"
        if case.policy:
            env["LOOMRT_TIE_BREAK"] = case.policy
        return env

    def trial(self, case, mode):
        started_wall = time.monotonic()
        folder = self.root / case.group / case.name / mode
        summary = folder / "summary.json"
        marker = folder / "case.json"
        context = {"initialization": self.args.initialization, "mock_data": os.environ.get("MOCK_DATA","1"),
                   "profile":getattr(self.args,"profile","full")}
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
        report["launch_wall_s"] = time.monotonic() - started_wall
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
