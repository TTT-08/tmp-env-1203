# H20 五组短实验操作说明

所需 Qwen3-14B 模型、硬件和训练参数集中在 [QWEN3_CONFIG.md](QWEN3_CONFIG.md)。

默认 quick：每个配置只启动一次，预热 1 步 + 测量 1 步；训练每次共 2 个优化器步。
时间、受跟踪池峰值和 NVML 显存在同一次启动中采集，取消五次独立重复。
所有模型、序列长度、batch、消融档位、后端、codec、拓扑、通信操作、大小、K 和协议组合均保留。
优先执行 exp1a 和 exp1b，每组完成即生成一版汇总。
旧测量方式可显式选择 --profile full，并使用独立 run ID。
单次独立进程启动和 Auto profiling 的耗时也计入用例墙钟记录。

## 准备与构建

两节点各 8 张 H20，所有节点使用相同源码、训练环境、tokenizer 和共享结果目录。
激活已有训练 Python 环境，加载 CUDA 12.8、GCC 和 CMake。
依赖精确版本见 ../env/TRAINING_ENV_AND_DATA.md。
首次运行可先将 ../configs/cluster_h20.env.example 复制为同目录 cluster_h20.env 并填写集群参数。

```bash
bash rebuttal_h20/build_and_check.sh
bash rebuttal_h20/run_all.sh all --dry-run
bash rebuttal_h20/run_all.sh exp1a --run-id quick01
bash rebuttal_h20/run_all.sh exp1b --run-id quick01
```

build_and_check.sh 编译全部库和探针，运行主机选择器回归，再在单机 8 卡运行五档 16 MiB C1 冒烟和双流单槽 C3。
Slurm 环境需先取得两节点 GPU 分配，再从一个终端执行。自动启动模式使用作业节点列表和 srun。
SSH 模式需要 configs/hosts 两行计算节点，预先配置密钥登录，从一个 coordinator 执行。
手动模式要在两个计算节点执行同样命令与 run ID，分别导出 NODE_RANK=0/1 与相同 MASTER_ADDR。

| 环境变量 | 含义 |
|---|---|
| MASTER_ADDR / MASTER_PORT | GPU 节点 0 的可达地址和空闲端口 |
| NNODES / GPUS_PER_NODE | 默认 2 / 8。当前正式矩阵要求此规模，单机用例自动切换节点数 |
| MODEL_PATH | 14B 预训练权重目录。加载权重需加 --initialization pretrained |
| TOKENIZER_PATH | 本地 tokenizer，随机初始化也需要 |
| MOCK_DATA / DATA_PATH | 默认合成数据，真实数据设 MOCK_DATA=0 并填索引前缀 |
| LAUNCHER | auto / slurm / ssh / manual |
| NCCL_SOCKET_IFNAME / NCCL_IB_HCA / NCCL_IB_GID_INDEX | 现场通信网卡，留空自动探测 |
| BUILD_ROOT | 共享编译输出目录，可减少主目录配额占用 |
| H20_RESULTS_DIR | 默认 rebuttal_h20/results，必须双节点共享 |
| LOOMRT_TIE_BREAK | fewer_slices / lower_memory，默认前者。Exp3 每个进程自动设置 |

MODEL_PATH、GPUS_PER_NODE、MASTER_ADDR 等可在命令前导出。实际默认模型随机初始化，不读取完整权重。
setup_h20.sh 固定 Megatron 源码提交，并要求训练依赖已安装。

## 运行顺序与输出

| 顺序 | 模块 | 场景 | quick 启动数 | full 启动数 | 结果组 |
|---|---|---|---:|---:|---|
| 1 | exp1a | 双流并发 / 单流顺序 × 五档，2 GiB C3 | 10 | 20 | exp1a |
| 2 | exp1b | 14B TP4/DP4、8192、DietGPU、异步 RS/AG 与 TP，Base/Private/Shared | 3 | 6 | exp1b |
| 3 | exp2 | NCCL / COCCL / runtime Auto，8192 | 3 | 6 | exp2 |
| 4 | exp3 | AR/RS、512 MiB/1 GiB/2 GiB，加 14B 短训练，两策略 | 14 | 28 | exp3_micro、exp3_training |
| 5 | exp4 | 4A 拓扑与 K=1/2/4/8 + C1/C3，4B 1/2 GiB Ring/Tree AR | 262 | 262 | exp4a_single、exp4a_chain、exp4b |
| 6 | exp5 | 同轨迹采样 8192 一启动；11264 六后端各一启动 | 7 | 35 | exp5_feasible、exp5_boundary |

quick 合计 299 次独立启动（284 次通信、15 次训练），训练共 30 步；full 为 357 次启动、344 个训练步。
每个训练步仍有 32 个 microbatch，global batch=128；未缩小实际训练规模。
full 的常规训练为 3+5 步、冷启动为 3+6 步、Exp5 为 1+5 步并重复五次，时间/显存分别测量。

```bash
bash rebuttal_h20/run_all.sh exp2 --run-id quick01
bash rebuttal_h20/run_all.sh exp3 --run-id quick01
bash rebuttal_h20/run_all.sh exp4 --run-id quick01
bash rebuttal_h20/run_all.sh exp5 --run-id quick01
# 依次执行全部
bash rebuttal_h20/run_all.sh all --run-id quick01
# 显式恢复旧测量矩阵
bash rebuttal_h20/run_all.sh all --profile full --run-id full01
```

exp4a、exp4b 支持单独执行。原全网格模型、动态序列和旧长训练入口已归档至 archive_unused。
正式微基准矩阵来自本次明确要求，exp4 是启动数最多的一组。
预计时间应在 exp1a 首个用例与 exp1b 首个训练后，用实测 launcher wall time 推算。
quick 例如 exp1a 为 10 倍同类单启动时间，exp1b 为 3 倍 2 步单启动时间。
全部时间近似为 284 倍通信单次墙钟 + 15 倍训练单次墙钟，训练单次包含初始化、profiling 和两步训练。
所有配置保留，因此 exp4 的 262 次启动仍是耗时来源；短测不代表取消配置。
具体 H20 秒数尚无实测依据，不把固定分钟数写成保证。每个 summary 记录 launch_wall_s。

## 统计与验收口径

受跟踪池峰值是运行时内部成功 cuMemCreate backing 的高水位，不包含 CUDA/NCCL 自有分配。
整卡 NVML 峰值取各 rank 最大值。时间以每步最慢 rank 汇总。
quick 只有一个测量样本，标准差显示 unmeasured；采样开启时的耗时只作为初步结果。
quick 的 NVML 还保留窗口起止观测，原始 JSON 分别记录 periodic_samples 和 endpoint_samples；极短窗口可能没有周期采样，峰值需按此限制解读。
Stream Stall 的分子为 rank 最大累计 GPU 槽等待毫秒，分母为计时步墙钟毫秒之和，原始每 rank 分子保留。
L 与 P 组件贡献报告相邻消融档位降幅，以及占 Base→Combined 总降幅的比例。
非加性贡献可能出现比例之和超过 100%，原始数值必须保留。

冷启动同时输出内部 setup/profiling、Step0 墙钟差、唯一键数。quick 用唯一测量步作为冷启动参考，尚无 Step3..8 稳态数据。
回本步数为 ceil(内部冷启动 / 正的测量每步省时)，quick 的回本步数只作初步估计。
Exp5 只有一条 1 ms NVML 轨迹，20 ms 值从同一轨迹按单调时钟抽样，JSON 保存纳秒时间戳和字节值。
quick 不计算跨启动 RSD 或 OOM 概率；边界配置仅报告一次运行的成功、OOM、其他失败或缺失。
full 的 RSD 使用五次独立启动吞吐的样本标准差除均值。
协议组保存 NCCL_DEBUG=INFO 日志，汇总要求 Ring/Tree 和 Simple 的日志证据。协议不支持时保留失败状态。
消融开关及原实现对应关系见 [CONTROLS.md](CONTROLS.md)。

```bash
source scripts/common.sh
"$PYTHON" rebuttal_h20/summarize_for_rebuttal.py --results rebuttal_h20/results/quick01
```

每个模块结束自动汇总，批次目录与 rebuttal_h20/REBUTTAL_NUMBERS.md 都会更新。
同一个 run ID 复用已完成且参数一致的用例，部分运行状态不覆盖。profile 与初始化/数据条件写入 campaign.json，改变条件后用新 ID。
OOM / unsupported / incomplete 不参与百分比计算；未测槽位显示 unmeasured。
仓库发布前仅有语法、逻辑与编译预检，实际 GPU 正确性、性能和 OOM 结论由 H20 日志决定。
