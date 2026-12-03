"""The five short experiment modules."""
from itertools import product
from dataclasses import replace
from experiment_matrix import Case, MIB, GIB, COMPRESSED
from ablation_control import VARIANTS

MODULES = ("exp1a", "exp1b", "exp2", "exp3", "exp4", "exp5")
QUICK_MATRIX = "sdp-main-r23-three-3w3m-v1"


def training(group, name, method="runtime", sequence=8192, **kwargs):
    settings = dict(model="14b", sequence=sequence, warmup=3, iterations=5,
                    auto=method=="runtime", modes=("timing","memory1"))
    settings.update(kwargs)
    return Case(group, name, method, **settings)


def _full_matrix(module, smoke=False):
    if module == "smoke":
        cases=[Case("smoke",variant,"runtime",nodes=1,op="c1",size=16*MIB,
                     warmup=1,iterations=2,variant=variant)
                for variant in ("L0P0","L1P0","L0P1","L1P1","L1P1_cap")]
        cases.append(Case("smoke","cap-dual","runtime",nodes=1,op="concurrent",
                          size=16*MIB,warmup=5,iterations=20,variant="L1P1_cap"))
        return cases
    if module == "exp1a":
        return [Case("exp1a",f"{execution}-{variant}","runtime",op="concurrent",
                     variant=variant,execution=execution,depth=4,
                     modes=("timing","memory1"))
                for execution,variant in product(("concurrent","sequential"),VARIANTS)]
    if module == "exp1b":
        return [training("exp1b",variant,variant=variant,codec="sdp4bit",auto=False)
                for variant in ("L0P0","L1P0","L1P1")]
    if module == "exp2":
        return [training("exp2",method,method,iterations=6)
                for method in ("raw","old","runtime")]
    if module == "exp3":
        micro = [Case("exp3_micro",f"{op}-{size//MIB}m-{policy}","runtime",
                      op=op,size=size,policy=policy,auto=True,modes=("timing","memory1"))
                 for op,size,policy in product(("ar","rs"),(512*MIB,GIB,2*GIB),
                                               ("fewer_slices","lower_memory"))]
        return micro+[training("exp3_training",policy,policy=policy)
                      for policy in ("fewer_slices","lower_memory")]
    if module in ("exp4","exp4a"):
        cases=[]
        for nodes,op,size in product((1,2),("ar","rs","ag"),(512*MIB,GIB,2*GIB)):
            label=f"{nodes}n-{op}-{size//MIB}m"
            cases.append(Case("exp4a_single",label+"-raw","raw",nodes,op,size))
            for codec,k in product(("sdp4bit","zfp","dietgpu"),(1,2,4,8)):
                cases.append(Case("exp4a_single",f"{label}-{codec}-k{k}","runtime",
                                  nodes,op,size,codec=codec,depth=k))
        for nodes,op,method in product((1,2),("c1","c3"),("runtime",*COMPRESSED)):
            cases.append(Case("exp4a_chain",f"{nodes}n-{op}-{method}",method,
                              nodes,op,modes=("memory1",)))
        return cases+(_full_matrix("exp4b") if module=="exp4" else [])
    if module == "exp4b":
        return [Case("exp4b",f"{size//MIB}m-{method}-{algo}",method,op="ar",
                     size=size,algorithm=algo,
                     environment=dict(NCCL_ALGO=algo,NCCL_PROTO="Simple",
                                      NCCL_NVLS_ENABLE="0",NCCL_DEBUG="INFO"))
                for size,method,algo in product((GIB,2*GIB),("raw","runtime"),("Ring","Tree"))]
    if module == "exp5":
        feasible=[training("exp5_feasible",f"launch-{i}","runtime",repeat=i,
                           warmup=1,iterations=5,modes=("dual_nvml",)) for i in range(1,6)]
        boundary=[training("exp5_boundary",f"{method}-launch-{i}",method,11264,
                           repeat=i,warmup=1,iterations=5,modes=("timing",))
                  for i,method in product(range(1,6),("runtime","raw",*COMPRESSED))]
        return feasible+boundary
    raise ValueError(module)


def matrix(module, smoke=False, profile="quick"):
    """Single short runs, with 28 representative Exp4 configurations by default."""
    if profile not in ("quick", "full"):
        raise ValueError("Unknown experiment profile")
    cases = _full_matrix(module, smoke)
    if profile == "full":
        return cases
    if module == "exp2":
        cases = [training("exp2", method, method) for method in ("raw","old","runtime","ncclz","uccl","zip","compute")]
        cases = [main_runtime() if c.method=="runtime" else c for c in cases]
        cases += [training("exp2_controlled", method, method, controlled=True, auto=False)
                  for method in ("old","ncclz","runtime")]
        cases += [Case("exp2_dynamic","shape-budget-cache","runtime",op="ar",auto=True,
                       environment={"SUITE_DYNAMIC_CACHE":"1"})]
    if module == "exp3":
        cases = [c for c in cases if not c.model or c.policy=="lower_memory"] + [main_runtime()]
    if module == "exp5":
        cases = [c for c in cases if c.group=="exp5_boundary" and c.repeat==1]
        cases += [training("exp5_fallback", method+"-tp8",method,11264,tp=8) for method in COMPRESSED]
        cases += [main_runtime()]
    if module in ("exp4", "exp4a", "exp4b"):
        cases = [case for case in cases if (
            case.group == "exp4a_single" and case.op == "ar" and case.size == 2*GIB
            and (case.method == "raw" or case.depth in ((1,2) if case.nodes == 1 else (4,8)))
            or case.group == "exp4a_chain" and case.op == "c3"
            or case.group == "exp4b" and case.size == 2*GIB)]
    return [replace(case, warmup=3 if case.model else 5, iterations=3 if case.model else 20,
                    modes=(case.modes if module == "smoke" else
                           ("dual_nvml",) if "dual_nvml" in case.modes else ("memory1",)))
            for case in cases if case.repeat in (None, 1)]


def main_runtime():
    """One identical run serves cold start, default policy and sampling comparison."""
    return training("exp2","runtime","runtime",policy="fewer_slices",modes=("dual_nvml",))


def unique_cases(cases):
    found={}
    for case in cases:
        key=(case.group,case.name)
        if key in found and found[key]!=case:
            raise ValueError(f"Conflicting settings for {key}")
        found[key]=case
    return list(found.values())
