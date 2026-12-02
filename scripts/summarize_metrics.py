"""Map measured experiment outputs to the requested report slots."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from experiment_matrix import COMPRESSED, CONTROLLED, GIB, POLICIES, POOLS

LABELS = {"raw":"NCCL", "runtime":"runtime", "old":"COCCL", "ncclz":"NCCLZ",
          "uccl":"UCCLZip", "zip":"ZipCCL", "compute":"compute reference"}
OUTPUT = "REBUTTAL_SLOTS_FILLED.md"


def atom(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def load_rows(root):
    rows = {}
    for path in sorted(root.glob("*/metrics.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for fields in csv.DictReader(stream):
                row = {key: atom(value) for key,value in fields.items()}
                rows[row["group"], row["name"], row["mode"]] = row
    for path in sorted(root.glob("*/*/*/summary.json")):
        data = json.loads(path.read_text())
        row = {**data.pop("conditions"), **data}
        rows[row["group"], row["name"], row["mode"]] = row
    return list(rows.values())


def number(row, key):
    value = row.get(key) if row and row["status"] == "ok" else None
    return value if isinstance(value, (int,float)) and math.isfinite(value) else None


def fmt(value, suffix=""):
    return f"{value:.4g}{suffix}" if value is not None else "unmeasured"


def range_text(values, suffix="%"):
    if not values:
        return "unmeasured"
    return f"{min(values):.4g} to {max(values):.4g}{suffix} (n={len(values)})"


def ratio(base, other):
    if base is None or other is None or other <= 0 or base <= 0:
        return None
    return base / other


def reduction(base, other):
    return (base - other) / base * 100 if base is not None and base > 0 and other is not None else None


class Report:
    def __init__(self, root):
        self.rows = load_rows(root)
        selection = root / "sequence_selection.json"
        self.selection = json.loads(selection.read_text()) if selection.is_file() else {}
        self.lines = [
            "# H20 measurement slots", "",
            "Measurements describe this run directory. Incomplete, unsupported and failed trials remain visible.",
            "The range counts indicate how many matching comparisons produced measurements.", "",
        ]

    def select(self, group, **conditions):
        return [row for row in self.rows if row["group"] == group
                and all(row.get(key) == value for key,value in conditions.items())]

    def one(self, group, **conditions):
        rows = self.select(group, **conditions)
        return rows[0] if len(rows)==1 else None

    def add(self, *lines):
        self.lines.extend(lines)

    @staticmethod
    def compatible(a, b):
        return a and b and all(a.get(key)==b.get(key) for key in
                               ("model","sequence","tp","initialization","mock_data","nodes"))

    def exp1(self):
        self.add("## G2(b)", "",
                 "| Pool mode | Pool Peak GiB | Throughput GB/s | GPU Overlap ms/iter | Stream Stall % |",
                 "| --- | ---: | ---: | ---: | ---: |")
        rows = {pool:self.one("exp1",pool_mode=pool,mode="timing") for pool in POOLS}
        for pool, row in rows.items():
            trace = self.one("exp1",pool_mode=pool,mode="profile")
            values = (number(row,"pool_peak_gib"), number(row,"throughput_gbs"),
                      number(trace,"gpu_overlap_ms_per_iter"), number(row,"stream_stall_pct"))
            self.add(f"| {pool} | " + " | ".join(map(fmt,values)) + " |")
        private, shared = rows["primitive_private"], rows["shared_pool"]
        pool_delta = reduction(number(private,"pool_peak_gib"),number(shared,"pool_peak_gib"))
        speed_delta = reduction(number(private,"throughput_gbs"),number(shared,"throughput_gbs"))
        self.add("", f"Shared-pool peak reduction over primitive-private: {fmt(pool_delta,'%')}.",
                 f"Shared-pool throughput change: {fmt(-speed_delta if speed_delta is not None else None,'%')}.")
        for pool, row in rows.items():
            numerator, denominator = number(row,"cumulative_slot_wait_ms"), number(row,"timed_wall_ms")
            self.add(f"- {pool} slot wait numerator {fmt(numerator,' ms')}; timed wall denominator {fmt(denominator,' ms')}.")
        self.add("")

    def variance(self):
        rows = self.select("exp4_variance",mode="dual_nvml")
        by_launch = {row["repeat"]:row for row in rows if row["status"]=="ok"}
        speeds = [number(row,"tokens_per_s") for row in by_launch.values()]
        gaps = [number(row,"nvml_max_paired_gap_gib") for row in by_launch.values()]
        complete = set(by_launch)==set(range(1,6))
        rsd = (statistics.stdev(speeds)/statistics.mean(speeds)*100
               if complete and all(value is not None and value > 0 for value in speeds) else None)
        gap = max(gaps) if complete and all(value is not None for value in gaps) else None
        self.add("## G3", "", f"Completed independent launches: {len(by_launch)}/5.",
                 f"Maximum paired 1 ms vs 20 ms NVML gap: {fmt(gap,' GiB')}.",
                 f"Steady-state throughput relative sample standard deviation: {fmt(rsd,'%')}.", "")

    def excess(self, group, methods):
        test = self.one(group,method="runtime",mode="memory1")
        reference = self.one("exp4_feasible",method="compute",mode="memory1")
        if not self.compatible(test,reference):
            return None, []
        pcomp = number(reference,"nvml_peak_1ms_gib")
        ptest = number(test,"nvml_peak_1ms_gib")
        if pcomp is None or ptest is None or ptest < pcomp:
            return pcomp, []
        values = []
        for method in methods:
            baseline = self.one(group,method=method,mode="memory1")
            peak = number(baseline,"nvml_peak_1ms_gib")
            if self.compatible(test,baseline) and peak is not None:
                value = reduction(peak-pcomp, ptest-pcomp)
                if value is not None:
                    values.append((method,value))
        return pcomp, values

    def boundary(self):
        point = self.selection.get("seq_boundary")
        checks = [self.one("exp4_probe",sequence=point,method=method)
                  for method in ("runtime", *COMPRESSED)] if point else []
        verified = bool(checks and all(checks) and checks[0]["status"]=="ok"
                        and all(row["status"]=="oom" for row in checks[1:]))
        runtime = self.one("exp4_boundary",method="runtime",tp=4,sequence=point) if verified else None
        native = self.one("exp4_boundary",method="raw",tp=4,sequence=point) if verified else None
        elapsed, ncc_time = number(runtime,"mean_step_s"), number(native,"mean_step_s")
        fallbacks = [self.one("exp4_boundary",method=method,tp=8,sequence=point) for method in COMPRESSED]
        available = [(r["method"],number(r,"mean_step_s")) for r in fallbacks
                     if number(r,"mean_step_s") is not None]
        fastest = min(available,key=lambda pair:pair[1]) if len(available)==len(COMPRESSED) else None
        return point if verified else None, elapsed, ncc_time, fastest

    def training_points(self):
        feasible = self.one("exp4_feasible",method="runtime")
        seq = feasible["sequence"] if feasible and feasible["status"]=="ok" else None
        pcomp, changes = self.excess("exp4_feasible", COMPRESSED)
        point, elapsed, native, fastest = self.boundary()
        fallback_ratio = ratio(fastest[1],elapsed) if fastest else None
        self.add("## G4(a)", "", f"Feasible sequence length: {seq if seq is not None else 'unmeasured'}.",
                 f"Matched compute/model peak P_comp: {fmt(pcomp,' GiB')}.",
                 "Communication excess peak reduction over compressed baselines: "
                 + range_text([value for _,value in changes]) + ".")
        for method,value in changes:
            self.add(f"- {LABELS[method]}: {fmt(value,'%')}.")
        self.add(f"Boundary sequence length with four observed CUDA OOMs: {point if point else 'unmeasured'}.",
                 f"Speedup over unrestricted NCCL (NVLS enabled): {fmt(ratio(native,elapsed),'x')}.",
                 f"Speedup over fastest complete TP8/DP2 fallback: {fmt(fallback_ratio,'x')}"
                 + (f" ({LABELS[fastest[0]]})." if fastest else "."), "")

        dynamic = self.one("exp4_dynamic",method="runtime")
        validation = "unmeasured"
        if dynamic:
            validation = "pass" if dynamic.get("dynamic_pass") is True else "fail"
        cold = feasible or self.one("exp4_variance",repeat=1)
        saved = native-elapsed if native is not None and elapsed is not None else None
        keys = number(cold,"step0_unique_keys")
        self.add("## G4(b)", "",
                 f"Rank-max Step 0 workspace setup plus stage profiling: {fmt(number(cold,'step0_setup_s'),' s')}.",
                 f"Unique runtime communicator/primitive/shape keys at Step 0: {keys if keys is not None else 'unmeasured'}.",
                 f"Boundary wall time saved over NCCL: {fmt(saved,' s/step')}.",
                 f"Ten alternating measured steps with zero allocation and re-registration: {validation}.")
        if dynamic:
            self.add(f"Step maxima for new cuMemCreate, ncclCommRegister and symmetric window registration calls: "
                     f"{dynamic.get('max_new_cuMemCreate_calls','unmeasured')}, "
                     f"{dynamic.get('max_new_ncclCommRegister_calls','unmeasured')}, "
                     f"{dynamic.get('max_new_ncclCommWindowRegister_calls','unmeasured')}.")
        self.add("")

    def controlled(self):
        group = "exp4_controlled_feasible"
        rows = [self.one(group,method=method) for method in CONTROLLED]
        signatures = [r["scope_signatures"] for r in rows if r and r["status"]=="ok" and r.get("scope_signatures")]
        scope_ok = len(signatures) == len(CONTROLLED) and signatures.count(signatures[0]) == len(CONTROLLED)
        _, changes = self.excess(group,CONTROLLED[:2]) if scope_ok else (None,[])
        self.add("## R1_1", "",
                 f"Identical SDP4Bit scope gate: {'pass' if scope_ok else 'unverified or different'}.",
                 "Feasible excess peak reduction against COCCL and NCCLZ: "
                 + range_text([value for _,value in changes]) + ".",
                 "", "| Backend | Feasible | Boundary |", "| --- | --- | --- |")
        for method, first in zip(CONTROLLED,rows):
            second = self.one("exp4_controlled_boundary",method=method)
            self.add(f"| {LABELS[method]} | {first['status'] if first else 'unmeasured'} "
                     f"| {second['status'] if second else 'unmeasured'} |")
        self.add("")

    def topology(self):
        inter, intra = [], {"sdp4bit":[], "zfp":[], "dietgpu":[]}
        for row in self.select("exp2_single",method="runtime"):
            reference = self.one("exp2_single",method="raw",nodes=row["nodes"],op=row["op"],size=row["size"])
            speed = ratio(number(reference,"mean_step_s"),number(row,"mean_step_s"))
            if speed is None:
                continue
            if row["nodes"]==2 and row["depth"] in (4,8):
                inter.append(speed)
            if row["nodes"]==1 and row["size"]>=GIB:
                if row["codec"]!="sdp4bit" or row["depth"] in (1,2):
                    intra[row["codec"]].append(speed)
        self.add("## R2_3", "",
                 "2x8 RDMA, K=4 or 8 speedup over NCCL: " + range_text(inter,"x") + ".",
                 "1x8 NVLink, 1 to 2 GiB SDP4Bit K=1 or 2 speedup over NCCL: " +
                 range_text(intra["sdp4bit"],"x") + ".",
                 "1x8 NVLink, ZFP / DietGPU comparison: " + range_text(intra["zfp"],"x")
                 + " / " + range_text(intra["dietgpu"],"x") + ".")
        for nodes in (1,2):
            confirmed, saved = [], []
            for group in ("c1","c3"):
                test = self.one("exp2_chain",method="runtime",nodes=nodes,op=group)
                if not test or test["status"]!="ok" or not test.get("registration_verified"):
                    continue
                confirmed.append(group.upper())
                for method in COMPRESSED:
                    base = self.one("exp2_chain",method=method,nodes=nodes,op=group)
                    change = reduction(number(base,"communication_peak_gib"),number(test,"communication_peak_gib"))
                    if change is not None:
                        saved.append(change)
            protection = ", ".join(confirmed) if confirmed else "unverified"
            self.add(f"{nodes}x8 registration evidence: {protection}.",
                     f"{nodes}x8 communication peak reduction over compressed baselines: {range_text(saved)}.")
        self.add("")

    def policies(self):
        maximum = []
        loss, memory = [], []
        for group in ("exp5_chain","exp5_training"):
            for row in self.select(group,policy=POLICIES[1]):
                k = number(row,"max_selected_k")
                if k:
                    maximum.append(k)
                condition = {key:row[key] for key in ("nodes","model","sequence","op","codec","size","mode")}
                baseline = self.one(group,policy=POLICIES[0],**condition)
                if row["mode"]=="timing":
                    key = "tokens_per_s" if row["model"] else "throughput_gbs"
                    change = reduction(number(baseline,key),number(row,key))
                    if change is not None:
                        loss.append(change)
                elif row["mode"]=="memory1":
                    change = reduction(number(baseline,"nvml_peak_1ms_gib"),number(row,"nvml_peak_1ms_gib"))
                    if change is not None:
                        memory.append(change)
        self.add("## R3_3", "", f"Maximum selected K under lower_memory: {max(maximum) if maximum else 'unmeasured'}.",
                 "Whole-device peak memory reduction from fewer_slices to lower_memory: " + range_text(memory) + ".",
                 "Throughput loss from fewer_slices to lower_memory: " + range_text(loss) + ".", "")

    def algorithms(self):
        self.add("## R4_2", "", "| Collective | Backend | Ring status | Tree status | Tree latency increase % | Tree bandwidth loss % |",
                 "| --- | --- | --- | --- | ---: | ---: |")
        for op in ("ar","rs"):
            for method in ("raw","runtime"):
                ring = self.one("exp3",op=op,method=method,algorithm="Ring")
                tree = self.one("exp3",op=op,method=method,algorithm="Tree")
                latency = reduction(number(ring,"mean_step_s"),number(tree,"mean_step_s"))
                loss = reduction(number(ring,"throughput_gbs"),number(tree,"throughput_gbs"))
                self.add(f"| {op.upper()} | {LABELS[method]} | {ring['status'] if ring else 'unmeasured'} "
                         f"| {tree['status'] if tree else 'unmeasured'} "
                         f"| {fmt(-latency if latency is not None else None)} | {fmt(loss)} |")
        self.add("")

    def render(self):
        self.exp1()
        self.variance()
        self.training_points()
        self.controlled()
        self.topology()
        self.policies()
        self.algorithms()
        return "\n".join(self.lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="Directory for one experiment run ID")
    args = parser.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    output = args.results / OUTPUT
    output.write_text(Report(args.results).render(), encoding="utf-8")
    print(output)
