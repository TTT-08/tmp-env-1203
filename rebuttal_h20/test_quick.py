"""CPU checks for configuration coverage and single-launch reporting."""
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
from cases import MODULES, QUICK_MATRIX, matrix, unique_cases
from argparse import Namespace
from benchmark_runner import Runner
from benchmark_runner import rank_aggregate
from summarize_for_rebuttal import summarize
from device_memory import DeviceMemory


class QuickCampaignTests(unittest.TestCase):
    def test_ablation_codec_config_matches_training(self):
        from unittest.mock import patch
        from ablation_control import configure_variant
        from runtime_config import configure, codec_settings
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            for variant in ("L0P0","L1P0","L1P1"):
                configure_variant(variant)
                micro=configure(folder,"sdp4bit",4,False)
                training=codec_settings("sdp4bit",ablation=True)
                self.assertEqual(micro,training)
                self.assertIn("groupCount = 32",training)
                self.assertIn("quantBits = 4",training)
                self.assertIn('quantType = "Symmetric"',training)
                self.assertIn("hadamard = false",training)
                self.assertIn("pipelineSize = 1",training)
                self.assertIn("subAdd = false",training)
                self.assertIn("hadamard = true",codec_settings("sdp4bit",ablation=False))

    def test_all_configurations_preserved(self):
        cases=unique_cases(c for m in MODULES for c in matrix(m))
        self.assertEqual(len(cases),75)
        self.assertEqual(sum(c.warmup+c.iterations for c in cases if c.model),144)
        for case in cases:
            self.assertEqual(len(case.modes),1)
            self.assertEqual((case.warmup,case.iterations),(3,3) if case.model else (5,20))
            if case.codec!="sdp4bit":self.assertEqual(case.group,"exp4a_single")
        self.assertEqual({c.method for c in cases if c.group=="exp2"},
                         {"raw","old","runtime","ncclz","uccl","zip","compute"})
        self.assertEqual({c.method for c in cases if c.group=="exp2_controlled"},{"old","ncclz","runtime"})
        self.assertEqual({c.method for c in cases if c.group=="exp5_fallback"},{"old","ncclz","uccl","zip"})
        shared=[next(c for c in matrix(m) if c.group=="exp2" and c.method=="runtime") for m in ("exp2","exp3","exp5")]
        self.assertTrue(all(c==shared[0] for c in shared))
        self.assertEqual({c.variant for c in matrix("exp1b")},{"L0P0","L1P0","L1P1"})
        self.assertTrue(all(c.codec=="sdp4bit" and c.depth==1 and not c.auto for c in matrix("exp1b")))
        full = [c for m in MODULES for c in matrix(m, profile="full")]
        self.assertEqual(sum(len(c.modes) for c in full), 357)

    def test_default_cli_is_quick(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT / "rebuttal_h20/run.py"), "all", "--dry-run"],
            env={**os.environ, "NNODES": "2"}, text=True)
        cases = json.loads(output)
        self.assertEqual(len(cases), 75)
        self.assertTrue(all((c["warmup"],c["iterations"]) == ((3,3) if c["model"] else (5,20)) for c in cases))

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
                steps = [dict(phase="warmup", seconds=5, cold_start=cold) for _ in range(3)]
                steps += [dict(phase="measure", seconds=1 + rank / 100 + i, runtime_stats=stats) for i in range(3)]
                data = dict(rank=rank, global_batch=128, micro_batch=1, tp=4, steps=steps,
                            nvml={"1": dict(samples=2, peak_bytes=10 * 2**30)})
                (root / f"rank-{rank:02}.json").write_text(json.dumps(data))
            result = rank_aggregate(root, case, "memory1", 16)
            self.assertAlmostEqual(result["mean_step_s"], 2.15)
            self.assertAlmostEqual(result["std_step_s"],1)
            self.assertEqual(result["cold_reference"], "Step3..5")
            self.assertAlmostEqual(result["cold_wall_excess_s"], 2.85)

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
            feasible = next(c for c in matrix("exp2") if c.method=="runtime" and c.group=="exp2")
            sample = put(feasible, tokens_per_s=100, nvml_max_paired_gap_gib=.5)
            for case in (c for c in matrix("exp5") if c.group=="exp5_boundary"):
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

    def test_training_commands_and_native_policy(self):
        runner=Runner(Namespace(run_id="test",initialization="random",profile="quick"))
        for module in MODULES:
            for case in matrix(module):
                if not case.model:continue
                command=runner.command(case,Path("out"))
                self.assertIn("--auto" if case.auto else "--no-auto",command)
                self.assertNotIn("NCCL_NVLS_ENABLE",runner.environment(case,case.modes[0]))
                if case.controlled:self.assertIn("--controlled",command)
                if case.group=="exp5_fallback":self.assertEqual(case.tp,8)

    def test_excess_memory_and_fallback_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"campaign.json").write_text(json.dumps(dict(profile="quick",matrix=QUICK_MATRIX)))
            cases=unique_cases(matrix("exp2")+matrix("exp5"))
            for case in cases:
                if not case.model:continue
                path=root/case.group/case.name/case.modes[0];path.mkdir(parents=True)
                peak=10 if case.method=="compute" else 12 if case.method=="runtime" else 14
                data=dict(conditions={**asdict(case),"profile":"quick","mode":case.modes[0]},status="ok",
                          nvml_peak_1ms_gib=peak,mean_step_s=2 if case.method=="runtime" else 4,
                          scope_signatures=[["same",1]])
                (path/"summary.json").write_text(json.dumps(data))
            report=summarize(root)
            self.assertIn("exp2 相对 old 的 E_s 降幅 50%",report)
            self.assertIn("同 codec 调用范围签名：匹配",report)
            self.assertIn("相对最快四基线 TP8 加速 2×",report)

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
