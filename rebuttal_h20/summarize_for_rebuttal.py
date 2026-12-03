"""Summarize completed short-run measurements and preserve failure states."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from metrics_common import number, fmt, reduction, ratio, range_text, load_rows
from cases import QUICK_MATRIX


def summarize(root):
    rows=load_rows(root)
    campaign=root/"campaign.json"
    profile=json.loads(campaign.read_text()).get("profile","full") if campaign.exists() else ("quick" if any(row.get("profile")=="quick" for row in rows) else "full")
    if any(row.get("profile","full")!=profile for row in rows):
        raise ValueError("Mixed quick and full measurements. Use separate run IDs.")
    quick=profile=="quick"
    representative=campaign.exists() and json.loads(campaign.read_text()).get("matrix")==QUICK_MATRIX
    def one(group,**conditions):
        found=[row for row in rows if row["group"]==group and all(row.get(k)==v for k,v in conditions.items())]
        if not found and quick and group=="exp5_feasible":
            return one("exp2",method="runtime",mode="dual_nvml")
        if not found and quick and group=="exp3_training" and conditions.get("policy")=="fewer_slices":
            return one("exp2",method="runtime",mode=conditions.get("mode","timing"))
        if not found and quick and conditions.get("mode") in ("timing","memory1"):
            sampled={k:v for k,v in conditions.items() if k!="mode"}
            found=[row for row in rows if row["group"]==group and row.get("mode") in ("memory1","dual_nvml")
                   and all(row.get(k)==v for k,v in sampled.items())]
        return found[0] if len(found)==1 else None
    lines=["# H20 补充实验汇总","",f"运行批次 {root.name}。原始 rank 数据与各用例状态保存在本目录。",
           "缺失、失败和 OOM 保留状态。比例只使用成功且条件匹配的测量。","",
           "## G2（Exp 1A 与 1B）","",
           "| 执行 | 档位 | 状态 | 池峰值 GiB | NVML 峰值 GiB | 通信 GB/s | 步间标准差 s | Stall % |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    if quick:
        lines[4:4]=["单次短测：训练预热 3 步、测量 3 步；通信预热 5 轮、测量 20 轮。",
                    "时间与 NVML 同次采集；报告进程内样本标准差，不计算跨启动 RSD 或 OOM 概率。",
                    "训练冷启动参考为 Step3..5。默认策略和采样检查复用 exp2/runtime。",""]
    variants=("L0P0","L1P0","L0P1","L1P1","L1P1_cap")
    for execution in ("concurrent","sequential"):
        for variant in variants:
            timing=one("exp1a",execution=execution,variant=variant,mode="timing")
            memory=one("exp1a",execution=execution,variant=variant,mode="memory1")
            values=(number(memory,"pool_peak_gib"),number(memory,"nvml_peak_1ms_gib"),
                    number(timing,"throughput_gbs"),number(timing,"std_step_s"),number(timing,"stream_stall_pct"))
            lines.append(f"| {execution} | {variant} | {timing['status'] if timing else 'unmeasured'} | "
                         +" | ".join(map(fmt,values))+" |")
        lines+=[""]
        for label,base,target in (("调用内复用（私有池）","L0P0","L1P0"),
                                  ("共享池（复用开启）","L1P0","L1P1"),
                                  ("调用内复用（共享池）","L0P1","L1P1"),
                                  ("共享池（复用关闭）","L0P0","L0P1")):
            a=one("exp1a",execution=execution,variant=base,mode="memory1")
            b=one("exp1a",execution=execution,variant=target,mode="memory1")
            change=reduction(number(a,"pool_peak_gib"),number(b,"pool_peak_gib"))
            total_a=one("exp1a",execution=execution,variant="L0P0",mode="memory1")
            total_b=one("exp1a",execution=execution,variant="L1P1",mode="memory1")
            pa,pb=number(total_a,"pool_peak_gib"),number(total_b,"pool_peak_gib")
            ca,cb=number(a,"pool_peak_gib"),number(b,"pool_peak_gib")
            share=(100*(ca-cb)/(pa-pb) if None not in (pa,pb,ca,cb) and pa>pb else None)
            lines.append(f"- {execution} {label} {base}→{target}：池降幅 {fmt(change,'%')}，"
                         f"占 Base→Combined 总降幅 {fmt(share,'%')}。")
        base=one("exp1a",execution=execution,variant="L0P0",mode="timing")
        for variant in variants:
            row=one("exp1a",execution=execution,variant=variant,mode="timing")
            delta=reduction(number(base,"throughput_gbs"),number(row,"throughput_gbs"))
            lines.append(f"- {execution} {variant} 相对 Base 吞吐变化 {fmt(-delta if delta is not None else None,'%')}，"
                         f"槽等待分子 {fmt(number(row,'cumulative_slot_wait_ms'),' ms')}，"
                         f"墙钟分母 {fmt(number(row,'timed_wall_ms'),' ms')}。")
    lines+=["","| 训练档位 | 状态 | 池峰值 GiB | NVML GiB | ms/step | tokens/s | 步间标准差 ms |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for variant in ("L0P0","L1P0","L1P1"):
        t=one("exp1b",variant=variant,mode="timing")
        m=one("exp1b",variant=variant,mode="memory1")
        seconds=number(t,"mean_step_s");std=number(t,"std_step_s")
        lines.append(f"| {variant} | {t['status'] if t else 'unmeasured'} | "
                     +" | ".join(fmt(v) for v in [number(m,"pool_peak_gib"),number(m,"nvml_peak_1ms_gib"),
                                                 seconds*1000 if seconds is not None else None,
                                                 number(t,"tokens_per_s"),std*1000 if std is not None else None])+" |")
    p=one("exp1b",variant="L1P0",mode="memory1");s=one("exp1b",variant="L1P1",mode="memory1")
    lines+=["",f"训练中共享池相对私有缓存降幅 {fmt(reduction(number(p,'pool_peak_gib'),number(s,'pool_peak_gib')),'%')}。"]
    p=one("exp1b",variant="L1P0",mode="timing");s=one("exp1b",variant="L1P1",mode="timing")
    for key in ("mean_step_s","tokens_per_s"):
        change=reduction(number(p,key),number(s,key))
        lines.append(f"训练 {key} 相对变化 {fmt(-change if change is not None else None,'%')}。")

    lines+=["","## R1_2（Exp 5）",""]
    repeats=1 if quick else 5
    launches=[one("exp5_feasible",repeat=i,mode="dual_nvml") for i in range(1,repeats+1)]
    good=[row for row in launches if number(row,"tokens_per_s") is not None]
    complete=len(good)==repeats
    rsd=statistics.stdev([r["tokens_per_s"] for r in good])/statistics.mean([r["tokens_per_s"] for r in good])*100 if complete and repeats>1 else None
    gaps=[number(r,"nvml_max_paired_gap_gib") for r in launches]
    gap=max(gaps) if complete and all(v is not None for v in gaps) else None
    rsd_text="不计算（仅一次启动）" if quick else fmt(rsd,'%')
    lines += [f"完整独立启动 {len(good)}/{repeats}，吞吐 RSD {rsd_text}，"
              f"同一 1 ms 轨迹下采样 20 ms 的最大峰值差 {fmt(gap,' GiB')}。","",
              "| 11264 边界后端 | 成功 | CUDA OOM | 其他失败 | 缺失 |","|---|---:|---:|---:|---:|"]
    if complete and not quick:
        speeds=[r["tokens_per_s"] for r in good]
        lines.insert(-2,f"五次稳态吞吐均值 {fmt(statistics.mean(speeds),' tokens/s')}，样本标准差 {fmt(statistics.stdev(speeds),' tokens/s')}。")
    for method in ("runtime","raw","old","ncclz","uccl","zip"):
        tests=[one("exp5_boundary",method=method,repeat=i) for i in range(1,repeats+1)]
        states=[r["status"] if r else "missing" for r in tests]
        lines.append(f"| {method} | {states.count('ok')} | {states.count('oom')} | "
                     f"{sum(x not in ('ok','oom','missing') for x in states)} | {states.count('missing')} |")

    lines+=["","## R1_5 与 R3_4（Exp 2）","",
            "| 后端 | 状态 | 测量 s/step | 步间标准差 s | Step 0 s | 内部 setup s | Step0−参考步 s | 唯一键数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("raw","old","runtime"):
        row=one("exp2",method=method,mode="timing")
        values=[number(row,k) for k in ("mean_step_s","std_step_s","step0_wall_s","step0_setup_s",
                                       "cold_wall_excess_s","step0_unique_keys")]
        lines.append(f"| {method} | {row['status'] if row else 'unmeasured'} | "+" | ".join(map(fmt,values))+" |")
    runtime=one("exp2",method="runtime",mode="timing")
    for method in ("raw","old"):
        base=one("exp2",method=method,mode="timing")
        a,b=number(base,"mean_step_s"),number(runtime,"mean_step_s")
        saved=a-b if a is not None and b is not None else None
        cold=number(runtime,"step0_setup_s")
        amort=math.ceil(cold/saved) if cold is not None and saved is not None and saved>0 else None
        lines.append(f"相对 {method} 每步省时 {fmt(saved,' s')}，内部冷启动回本步数 {amort if amort is not None else 'unmeasured / 无正省时'}。")
        wall=number(runtime,"cold_wall_excess_s")
        wall_amort=math.ceil(max(0,wall)/saved) if wall is not None and saved is not None and saved>0 else None
        lines.append(f"相对 {method} 的 Step0 墙钟额外成本回本步数 {wall_amort if wall_amort is not None else 'unmeasured / 无正省时'}。")
    boundary=[]
    for method in ("raw","runtime"):
        boundary += [r for r in rows if r["group"]=="exp5_boundary" and r["method"]==method and r["status"]=="ok"]
    lines.append("11264 已有成功测量："+", ".join(f"{r['method']} #{r['repeat']} {fmt(number(r,'mean_step_s'),' s/step')}" for r in boundary) if boundary else "11264 暂无可复用成功测量。")

    if quick:
        lines += ["","## 8192 主训练与同压缩器对照","",
                  "纯计算参照仅用于显存归因，不代表有效分布式训练。E_s 使用相同配置的整卡峰值减纯计算峰值。",
                  "主训练保持各基线原生支持范围；controlled 三方只对 FP32 DP RS 使用 SDP4Bit，AG/TP 原生。",
                  "| 组 | 后端 | 状态 | 整卡 GiB | E_s GiB | tokens/s |","|---|---|---|---:|---:|---:|"]
        compute=number(one("exp2",method="compute",mode="memory1"),"nvml_peak_1ms_gib")
        for group,methods in (("exp2",("raw","old","runtime","ncclz","uccl","zip")),
                              ("exp2_controlled",("old","ncclz","runtime"))):
            for method in methods:
                row=one(group,method=method,mode="memory1")
                peak=number(row,"nvml_peak_1ms_gib")
                excess=peak-compute if peak is not None and compute is not None else None
                lines.append(f"| {group} | {method} | {row['status'] if row else 'unmeasured'} | {fmt(peak)} | {fmt(excess)} | {fmt(number(row,'tokens_per_s'))} |")
            target=number(one(group,method="runtime",mode="memory1"),"nvml_peak_1ms_gib")
            for method in (m for m in methods if m not in ("runtime","raw")):
                peak=number(one(group,method=method,mode="memory1"),"nvml_peak_1ms_gib")
                value=reduction(peak-compute,target-compute) if None not in (peak,target,compute) and target>=compute else None
                lines.append(f"- {group} 相对 {method} 的 E_s 降幅 {fmt(value,'%')}。")
        controlled=[one("exp2_controlled",method=m,mode="memory1") for m in ("old","ncclz","runtime")]
        signatures=[r.get('scope_signatures') if r else None for r in controlled]
        lines.append("同 codec 调用范围签名："+("匹配" if all(signatures) and all(s==signatures[0] for s in signatures) else "未验证；不能声称目标范围完全匹配"))
        lines += ["","| 11264 TP8/DP2 后端 | 状态 | s/step |","|---|---|---:|"]
        fallback=[]
        for method in ("old","ncclz","uccl","zip"):
            row=one("exp5_fallback",method=method,mode="timing")
            speed=number(row,"mean_step_s")
            if speed is not None:fallback.append(speed)
            lines.append(f"| {method} | {row['status'] if row else 'unmeasured'} | {fmt(speed)} |")
        runtime=number(one("exp5_boundary",method="runtime",repeat=1),"mean_step_s")
        native=number(one("exp5_boundary",method="raw",repeat=1),"mean_step_s")
        lines.append(f"运行时 TP4 相对 NCCL TP4 加速 {fmt(ratio(native,runtime),'×')}；相对最快四基线 TP8 加速 {fmt(ratio(min(fallback),runtime) if len(fallback)==4 else None,'×')}。")
        dynamic=one("exp2_dynamic",mode="timing")
        lines += ["","## 动态缓存检查",f"状态：{dynamic['status'] if dynamic else 'unmeasured'}；缓存门禁：{dynamic.get('dynamic_cache_pass',False) if dynamic else False}。",
                  "该检查只覆盖预热后的两种形状×两种预算；host_submit_us 是主机提交耗时，不能当作纯 planner lookup 耗时。"]

    lines+=["","## R2_3（Exp 4A）",""]
    if representative:
        lines += ["本批次为 28 项代表性配置：吞吐结论限于 2 GiB AllReduce，显存结论限于 2 GiB C3 链。",
                  "三种 codec 均保留；单机只测 K1/2，双机只测 K4/8，不推广到未测大小或算子。",""]
    inter=[];intra=[]
    for row in rows:
        if row["group"]!="exp4a_single" or row["method"]!="runtime":continue
        base=one("exp4a_single",method="raw",nodes=row["nodes"],op=row["op"],size=row["size"])
        speed=ratio(number(base,"mean_step_s"),number(row,"mean_step_s"))
        if speed is None:continue
        if row["nodes"]==2 and row["depth"] in (4,8):inter.append(speed)
        if row["nodes"]==1 and row["codec"]=="sdp4bit" and row["depth"] in (1,2):intra.append(speed)
    lines += [f"双机 K4–8 相对 NCCL 加速 {range_text(inter,'×')}。",
              f"单机 SDP4Bit K1–2 相对 NCCL 加速 {range_text(intra,'×')}。"]
    if representative:
        lines += ["", "| 节点 | Codec | K | 状态 | NCCL s/step | 运行时 s/step | 加速比 |",
                  "|---:|---|---:|---|---:|---:|---:|"]
        for nodes in (1,2):
            base=one("exp4a_single",method="raw",nodes=nodes,op="ar",size=2**31,mode="timing")
            for codec in ("sdp4bit","zfp","dietgpu"):
                for depth in ((1,2) if nodes==1 else (4,8)):
                    row=one("exp4a_single",method="runtime",nodes=nodes,op="ar",size=2**31,
                            codec=codec,depth=depth,mode="timing")
                    a,b=number(base,"mean_step_s"),number(row,"mean_step_s")
                    lines.append(f"| {nodes} | {codec} | {depth} | {row['status'] if row else 'unmeasured'} | "
                                 f"{fmt(a)} | {fmt(b)} | {fmt(ratio(a,b),'×')} |")
    for nodes in (1,2):
        reductions=[]
        for op in (("c3",) if representative else ("c1","c3")):
            test=one("exp4a_chain",method="runtime",nodes=nodes,op=op)
            for method in ("old","ncclz","uccl","zip"):
                base=one("exp4a_chain",method=method,nodes=nodes,op=op)
                value=reduction(number(base,"communication_peak_gib"),number(test,"communication_peak_gib"))
                if value is not None:reductions.append(value)
        lines.append(f"{nodes} 节点链通信峰值相对压缩基线降幅 {range_text(reductions)}。")

    lines+=["","## R3_3（Exp 3）",""]
    ks=[];memory=[];loss=[]
    for row in rows:
        if not row["group"].startswith("exp3_") or row.get("policy")!="lower_memory":continue
        key={k:row[k] for k in ("model","sequence","op","size","mode")}
        base=one(row["group"],policy="fewer_slices",**key)
        k=number(row,"max_selected_k")
        if k is not None:ks.append(k)
        metric="tokens_per_s" if row["model"] else "throughput_gbs"
        value=reduction(number(base,metric),number(row,metric))
        if (row["mode"]=="timing" or quick and row["mode"]=="memory1") and value is not None:loss.append(value)
        value=reduction(number(base,"nvml_peak_1ms_gib"),number(row,"nvml_peak_1ms_gib"))
        if row["mode"] in ("memory1","dual_nvml") and value is not None:memory.append(value)
    lines += [f"lower_memory 最大 K {max(ks) if ks else 'unmeasured'}，"
              f"整卡峰值下降 {range_text(memory)}，吞吐下降 {range_text(loss)}。"]
    default_k=[number(r,"max_selected_k") for r in rows
               if (r["group"].startswith("exp3_") or quick and r["group"]=="exp2") and r.get("policy")=="fewer_slices"]
    default_k=[k for k in default_k if k is not None]
    lines.append(f"fewer_slices 实际最大 K {max(default_k) if default_k else 'unmeasured'}。")
    lines+=["","## R4_2（Exp 4B）","",
            "| 大小 MiB | 后端 | Tree 状态 | Ring s/step | Tree s/step | Tree 减速 % | 协议日志门禁 |",
            "|---:|---|---|---:|---:|---:|---|"]
    for size in ((2**31,) if representative else (2**30,2**31)):
        for method in ("raw","runtime"):
            ring=one("exp4b",method=method,size=size,algorithm="Ring")
            tree=one("exp4b",method=method,size=size,algorithm="Tree")
            evidence=bool(ring and tree and ring.get("protocol_evidence") and tree.get("protocol_evidence"))
            change=reduction(number(ring,"mean_step_s"),number(tree,"mean_step_s")) if evidence else None
            lines.append(f"| {size//2**20} | {method} | {tree['status'] if tree else 'unmeasured'} | "
                         f"{fmt(number(ring,'mean_step_s'))} | {fmt(number(tree,'mean_step_s'))} | "
                         f"{fmt(-change if change is not None else None)} | {'pass' if evidence else 'unverified'} |")
    return "\n".join(lines)+"\n"


def write_report(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    report=summarize(root)
    output=root/"REBUTTAL_NUMBERS.md"
    output.write_text(report,encoding="utf-8")
    (Path(__file__).parent/"REBUTTAL_NUMBERS.md").write_text(report,encoding="utf-8")
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path(__file__).parent/"results/run01")
    args=p.parse_args()
    print(write_report(args.results))
