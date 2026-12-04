# H20 补充实验汇总

运行批次 combined。原始 rank 数据与各用例状态保存在本目录。
缺失、失败和 OOM 保留状态。比例只使用成功且条件匹配的测量。
单次短测：训练预热 3 步、测量 3 步；通信预热 5 轮、测量 20 轮。
时间与 NVML 同次采集；报告进程内样本标准差，不计算跨启动 RSD 或 OOM 概率。
训练冷启动参考为 Step3..5。默认策略和采样检查复用 exp2/runtime。


## G2（Exp 1A 与 1B）

| 执行 | 档位 | 状态 | 池峰值 GiB | NVML 峰值 GiB | 通信 GB/s | 步间标准差 s | Stall % |
|---|---|---|---:|---:|---:|---:|---:|
| concurrent | L0P0 | ok | 29.25 | 53.53 | 198.1 | 0.001956 | 0 |
| concurrent | L1P0 | ok | 15.17 | 39.45 | 203.6 | 0.001115 | 0 |
| concurrent | L0P1 | ok | 12.62 | 36.59 | 197.8 | 0.000601 | 0 |
| concurrent | L1P1 | ok | 6.875 | 30.84 | 204.7 | 0.0004804 | 0 |
| concurrent | L1P1_cap | ok | 2.312 | 26.58 | 162.5 | 0.0007958 | 83.73 |

- concurrent 调用内复用（私有池） L0P0→L1P0：池降幅 48.13%，占 Base→Combined 总降幅 62.92%。
- concurrent 共享池（复用开启） L1P0→L1P1：池降幅 54.69%，占 Base→Combined 总降幅 37.08%。
- concurrent 调用内复用（共享池） L0P1→L1P1：池降幅 45.54%，占 Base→Combined 总降幅 25.7%。
- concurrent 共享池（复用关闭） L0P0→L0P1：池降幅 56.84%，占 Base→Combined 总降幅 74.3%。
- concurrent L0P0 相对 Base 吞吐变化 -0%，槽等待分子 0 ms，墙钟分母 1328 ms。
- concurrent L1P0 相对 Base 吞吐变化 2.744%，槽等待分子 0 ms，墙钟分母 1292 ms。
- concurrent L0P1 相对 Base 吞吐变化 -0.1893%，槽等待分子 0 ms，墙钟分母 1330 ms。
- concurrent L1P1 相对 Base 吞吐变化 3.302%，槽等待分子 0 ms，墙钟分母 1285 ms。
- concurrent L1P1_cap 相对 Base 吞吐变化 -18%，槽等待分子 1356 ms，墙钟分母 1619 ms。
| sequential | L0P0 | ok | 29.25 | 53.53 | 169.5 | 0.0007638 | 0 |
| sequential | L1P0 | ok | 15.17 | 39.45 | 168 | 0.003654 | 0 |
| sequential | L0P1 | ok | 7.664 | 31.33 | 163.3 | 0.0004643 | 0 |
| sequential | L1P1 | ok | 3.938 | 27.6 | 169.3 | 0.0004527 | 0 |
| sequential | L1P1_cap | ok | 2.312 | 26.58 | 168.8 | 0.003079 | 0 |

- sequential 调用内复用（私有池） L0P0→L1P0：池降幅 48.13%，占 Base→Combined 总降幅 55.62%。
- sequential 共享池（复用开启） L1P0→L1P1：池降幅 74.05%，占 Base→Combined 总降幅 44.38%。
- sequential 调用内复用（共享池） L0P1→L1P1：池降幅 48.62%，占 Base→Combined 总降幅 14.72%。
- sequential 共享池（复用关闭） L0P0→L0P1：池降幅 73.8%，占 Base→Combined 总降幅 85.28%。
- sequential L0P0 相对 Base 吞吐变化 -0%，槽等待分子 0 ms，墙钟分母 1552 ms。
- sequential L1P0 相对 Base 吞吐变化 -0.9154%，槽等待分子 0 ms，墙钟分母 1566 ms。
- sequential L0P1 相对 Base 吞吐变化 -3.645%，槽等待分子 0 ms，墙钟分母 1611 ms。
- sequential L1P1 相对 Base 吞吐变化 -0.1024%，槽等待分子 0 ms，墙钟分母 1554 ms。
- sequential L1P1_cap 相对 Base 吞吐变化 -0.4292%，槽等待分子 0 ms，墙钟分母 1559 ms。

| 训练档位 | 状态 | 池峰值 GiB | NVML GiB | ms/step | tokens/s | 步间标准差 ms |
|---|---|---:|---:|---:|---:|---:|
| L0P0 | ok | 2.008 | 51.52 | 4.421e+04 | 2.372e+04 | 243.8 |
| L1P0 | ok | 1.602 | 51.25 | 4.449e+04 | 2.357e+04 | 773.3 |
| L1P1 | ok | 1.602 | 51.28 | 4.448e+04 | 2.357e+04 | 251.7 |

训练中共享池相对私有缓存降幅 0%。
训练 mean_step_s 相对变化 -0.01852%。
训练 tokens_per_s 相对变化 0.01852%。

## R1_2（Exp 5）

完整独立启动 1/1，吞吐 RSD 不计算（仅一次启动），同一 1 ms 轨迹下采样 20 ms 的最大峰值差 0 GiB。

| 11264 边界后端 | 成功 | CUDA OOM | 其他失败 | 缺失 |
|---|---:|---:|---:|---:|
| runtime | 1 | 0 | 0 | 0 |
| raw | 1 | 0 | 0 | 0 |
| old | 1 | 0 | 0 | 0 |
| ncclz | 1 | 0 | 0 | 0 |
| uccl | 1 | 0 | 0 | 0 |
| zip | 1 | 0 | 0 | 0 |

## R1_5 与 R3_4（Exp 2）

| 后端 | 状态 | 测量 s/step | 步间标准差 s | Step 0 s | 内部 setup s | Step0−参考步 s | 唯一键数 |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | ok | 43.45 | 0.2175 | 49.24 | unmeasured | 5.793 | unmeasured |
| old | ok | 43.73 | 0.4145 | 52.97 | unmeasured | 9.234 | unmeasured |
| runtime | ok | 43.53 | 0.2318 | 64.16 | 8.782 | 20.63 | 16 |
相对 raw 每步省时 -0.08372 s，内部冷启动回本步数 unmeasured / 无正省时。
相对 raw 的 Step0 墙钟额外成本回本步数 unmeasured / 无正省时。
相对 old 每步省时 0.2015 s，内部冷启动回本步数 44。
相对 old 的 Step0 墙钟额外成本回本步数 103。
11264 已有成功测量：raw #1 63.18 s/step, runtime #1 63.58 s/step

## 8192 主训练与同压缩器对照

纯计算参照仅用于显存归因，不代表有效分布式训练。E_s 使用相同配置的整卡峰值减纯计算峰值。
主训练保持各基线原生支持范围；controlled 三方只对 FP32 DP RS 使用 SDP4Bit，AG/TP 原生。
| 组 | 后端 | 状态 | 整卡 GiB | E_s GiB | tokens/s |
|---|---|---|---:|---:|---:|
| exp2 | raw | ok | 42.04 | unmeasured | 2.413e+04 |
| exp2 | old | ok | 43.57 | unmeasured | 2.398e+04 |
| exp2 | runtime | ok | 51.71 | unmeasured | 2.409e+04 |
| exp2 | ncclz | ok | 44.91 | unmeasured | 2.397e+04 |
| exp2 | uccl | ok | 44 | unmeasured | 2.383e+04 |
| exp2 | zip | ok | 51.49 | unmeasured | 2.116e+04 |
- exp2 相对 old 的 E_s 降幅 unmeasured。
- exp2 相对 ncclz 的 E_s 降幅 unmeasured。
- exp2 相对 uccl 的 E_s 降幅 unmeasured。
- exp2 相对 zip 的 E_s 降幅 unmeasured。
| exp2_controlled | old | ok | 43.57 | unmeasured | 2.418e+04 |
| exp2_controlled | ncclz | ok | 44.92 | unmeasured | 2.414e+04 |
| exp2_controlled | runtime | ok | 44.86 | unmeasured | 2.398e+04 |
- exp2_controlled 相对 old 的 E_s 降幅 unmeasured。
- exp2_controlled 相对 ncclz 的 E_s 降幅 unmeasured。
同 codec 调用范围签名：匹配

| 11264 TP8/DP2 后端 | 状态 | s/step |
|---|---|---:|
| old | failed | unmeasured |
| ncclz | ok | 68.29 |
| uccl | ok | 68.56 |
| zip | ok | 84.62 |
运行时 TP4 相对 NCCL TP4 加速 0.9938×；相对最快四基线 TP8 加速 unmeasured。

## 动态缓存检查
状态：ok；缓存门禁：True。
该检查只覆盖预热后的两种形状×两种预算；host_submit_us 是主机提交耗时，不能当作纯 planner lookup 耗时。

## R2_3（Exp 4A）

本批次为 28 项代表性配置：吞吐结论限于 2 GiB AllReduce，显存结论限于 2 GiB C3 链。
三种 codec 均保留；单机只测 K1/2，双机只测 K4/8，不推广到未测大小或算子。

双机 K4–8 相对 NCCL 加速 0.05704 to 1.385× (n=6)。
单机 SDP4Bit K1–2 相对 NCCL 加速 0.82 to 0.9423× (n=2)。

| 节点 | Codec | K | 状态 | NCCL s/step | 运行时 s/step | 加速比 |
|---:|---|---:|---|---:|---:|---:|
| 1 | sdp4bit | 1 | ok | 0.007986 | 0.008475 | 0.9423× |
| 1 | sdp4bit | 2 | ok | 0.007986 | 0.009739 | 0.82× |
| 1 | zfp | 1 | ok | 0.007986 | 0.03869 | 0.2064× |
| 1 | zfp | 2 | ok | 0.007986 | 0.04007 | 0.1993× |
| 1 | dietgpu | 1 | ok | 0.007986 | 0.756 | 0.01056× |
| 1 | dietgpu | 2 | ok | 0.007986 | 0.7554 | 0.01057× |
| 2 | sdp4bit | 4 | ok | 0.02437 | 0.01766 | 1.379× |
| 2 | sdp4bit | 8 | ok | 0.02437 | 0.0176 | 1.385× |
| 2 | zfp | 4 | ok | 0.02437 | 0.05062 | 0.4814× |
| 2 | zfp | 8 | ok | 0.02437 | 0.05093 | 0.4784× |
| 2 | dietgpu | 4 | ok | 0.02437 | 0.4272 | 0.05704× |
| 2 | dietgpu | 8 | ok | 0.02437 | 0.3712 | 0.06565× |
1 节点链通信峰值相对压缩基线降幅 41.02 to 53.61% (n=4)。
2 节点链通信峰值相对压缩基线降幅 19.79 to 40.34% (n=4)。

## R3_3（Exp 3）

lower_memory 最大 K 16，整卡峰值下降 0 to 0% (n=7)，吞吐下降 -10.2 to 10.43% (n=7)。
fewer_slices 实际最大 K 16。

## R4_2（Exp 4B）

| 大小 MiB | 后端 | Tree 状态 | Ring s/step | Tree s/step | Tree 减速 % | 协议日志门禁 |
|---:|---|---|---:|---:|---:|---|
| 2048 | raw | ok | 0.02235 | 0.02444 | unmeasured | unverified |
| 2048 | runtime | unsupported | 0.01594 | unmeasured | unmeasured | unverified |
