"""CPU checks for configuration coverage and single-sample reporting."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "rebuttal_h20")]
from cases import MODULES, QUICK_MATRIX, matrix
from benchmark_runner import rank_aggregate
from summarize_for_rebuttal import summarize
from device_memory import DeviceMemory


class QuickCampaignTests(unittest.TestCase):
    def test_all_configurations_preserved(self):
        launches = training_steps = 0
        for module in MODULES:
            full = [c for c in matrix(module, profile="full") if c.repeat in (None, 1)]
            quick = matrix(module)
            if module != "exp4":
                self.assertEqual(len(quick), len(full))
            lookup = {(c.group,c.name): c for c in full}
            for short in quick:
                original = lookup[short.group,short.name]
                a, b = asdict(original), asdict(short)
                for field in ("warmup", "iterations", "modes"):
                    a.pop(field); b.pop(field)
                self.assertEqual(a, b)
                self.assertEqual((short.warmup, short.iterations), (1, 1))
                self.assertEqual(len(short.modes), 1)
                launches += 1
                training_steps += 2 if short.model else 0
        self.assertEqual((launches, training_steps), (65, 30))
        full = [c for m in MODULES for c in matrix(m, profile="full")]
        self.assertEqual(sum(len(c.modes) for c in full), 357)

    def test_default_cli_is_quick(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT / "rebuttal_h20/run.py"), "all", "--dry-run"],
            env={**os.environ, "NNODES": "2"}, text=True)
        cases = json.loads(output)
        self.assertEqual(len(cases), 65)
        self.assertTrue(all(c["warmup"] == c["iterations"] == 1 for c in cases))

    def test_exp4_representative_coverage(self):
        cases = matrix("exp4")
        self.assertEqual(len(cases), 28)
        self.assertEqual(len(matrix("exp4a")), 24)
        self.assertEqual(len(matrix("exp4b")), 4)
        self.assertEqual({(c.group,c.name) for c in cases},
                         {(c.group,c.name) for c in matrix("exp4a")+matrix("exp4b")})
        for nodes in (1,2):
            singles = [c for c in cases if c.group == "exp4a_single" and c.nodes == nodes]
            self.assertEqual(len(singles), 7)
            self.assertTrue(all(c.op == "ar" and c.size == 2**31 for c in singles))
            self.assertEqual(sum(c.method == "raw" for c in singles), 1)
            runtime = {(c.codec,c.depth) for c in singles if c.method == "runtime"}
            self.assertEqual(runtime, {(codec,k) for codec in ("sdp4bit","zfp","dietgpu")
                                      for k in ((1,2) if nodes == 1 else (4,8))})
            chains = [c for c in cases if c.group == "exp4a_chain" and c.nodes == nodes]
            self.assertEqual({c.method for c in chains}, {"runtime","old","ncclz","uccl","zip"})
            self.assertEqual(len(chains), 5)
            self.assertTrue(all(c.op == "c3" and c.size == 2**31 for c in chains))
        protocols = [c for c in cases if c.group == "exp4b"]
        self.assertEqual({(c.method,c.algorithm) for c in protocols},
                         {(method,algo) for method in ("raw","runtime") for algo in ("Ring","Tree")})
        self.assertTrue(all(c.nodes == 2 and c.size == 2**31 for c in protocols))

    def test_single_sample_rank_metrics(self):
        case = next(c for c in matrix("exp2") if c.method == "runtime")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rank in range(16):
                cold = dict(keys=[["ar", 4096]], setup_total_s=2,
                            workspace_setup_s=1, stage_profiling_s=1)
                stats = dict(pool_peak_bytes=2**30, max_selected_k=4)
                steps = [dict(phase="warmup", seconds=5, cold_start=cold),
                         dict(phase="measure", seconds=1 + rank / 100, runtime_stats=stats)]
                data = dict(rank=rank, global_batch=128, micro_batch=1, tp=4, steps=steps,
                            nvml={"1": dict(samples=2, peak_bytes=10 * 2**30)})
                (root / f"rank-{rank:02}.json").write_text(json.dumps(data))
            result = rank_aggregate(root, case, "memory1", 16)
            self.assertAlmostEqual(result["mean_step_s"], 1.15)
            self.assertIsNone(result["std_step_s"])
            self.assertIsNone(result["step3_to8_mean_s"])
            self.assertEqual(result["cold_reference"], "short measured step")
            self.assertAlmostEqual(result["cold_wall_excess_s"], 3.85)

    def test_full_dual_stream_guard_still_rejects_short_run(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/micro_worker.py"),
                 "--method", "runtime", "--op", "concurrent", "--variant", "L0P0",
                 "--warmup", "1", "--iterations", "1", "--output", directory],
                env={**os.environ, "RANK": "0", "WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8"},
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("five warmups and twenty timed iterations", result.stderr)

    def test_report_uses_same_run_and_one_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "campaign.json").write_text(json.dumps(dict(profile="quick")))
            def put(case, **metrics):
                mode = case.modes[0]
                path = root / case.group / case.name / mode
                path.mkdir(parents=True)
                data = dict(conditions={**asdict(case), "mode": mode, "profile": "quick"},
                            status="ok", **metrics)
                (path / "summary.json").write_text(json.dumps(data))
                return path / "summary.json"
            for case in matrix("exp1b"):
                put(case, mean_step_s=2, tokens_per_s=524288,
                    pool_peak_gib=3, nvml_peak_1ms_gib=20, std_step_s=None)
            feasible = matrix("exp5")[0]
            sample = put(feasible, tokens_per_s=100, nvml_max_paired_gap_gib=.5)
            for case in matrix("exp5")[1:]:
                put(case, mean_step_s=1)
            report = summarize(root)
            self.assertIn("完整独立启动 1/1", report)
            self.assertIn("吞吐 RSD 不计算", report)
            self.assertIn("0.5 GiB", report)
            self.assertIn("| L0P0 | ok | 3 | 20 | 2000 |", report)
            self.assertIn("| runtime | 1 | 0 | 0 | 0 |", report)
            self.assertNotIn("RSD 0%", report)
            sample.unlink()
            self.assertIn("完整独立启动 0/1", summarize(root))

    def test_short_memory_window_keeps_endpoint_observations(self):
        sampler = DeviceMemory.__new__(DeviceMemory)
        sampler.intervals = []
        sampler.threads = []
        sampler.stop_signal = threading.Event()
        sampler.endpoints = True
        sampler.downsample = False
        sampler.errors = {}
        sampler.results = {"1": dict(samples=0, peak_bytes=None)}
        sampler.nvml = SimpleNamespace(nvmlShutdown=lambda: 0)
        readings = iter((10, 20))
        sampler.read = lambda: next(readings)
        sampler.start()
        sample = sampler.finish()["1"]
        self.assertEqual(sample["periodic_samples"], 0)
        self.assertEqual(sample["endpoint_samples"], 2)
        self.assertEqual(sample["peak_bytes"], 20)

    def test_exp4_report_scopes_results_and_lists_all_codecs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "campaign.json").write_text(json.dumps(dict(profile="quick",matrix=QUICK_MATRIX)))
            for case in matrix("exp4"):
                path = root / case.group / case.name / "memory1"
                path.mkdir(parents=True)
                speed = 2 if case.method == "raw" else 1
                data = dict(conditions={**asdict(case),"profile":"quick","mode":"memory1"},
                            status="ok",mean_step_s=speed,communication_peak_gib=4,
                            protocol_evidence=True)
                (path / "summary.json").write_text(json.dumps(data))
            report = summarize(root)
            self.assertIn("吞吐结论限于 2 GiB AllReduce", report)
            for codec in ("sdp4bit","zfp","dietgpu"):
                self.assertIn(f"| 1 | {codec} | 1 | ok | 2 | 1 | 2× |", report)
                self.assertIn(f"| 2 | {codec} | 8 | ok | 2 | 1 | 2× |", report)
            self.assertIn("| 2048 | raw | ok |", report)
            self.assertNotIn("| 1024 |", report)


if __name__ == "__main__":
    unittest.main()
