# H20 运行说明

## 准备环境

使用两节点、每节点 8 张 H20（96 GB），两节点应能访问同一仓库、Python 环境和结果目录。激活已有的训练环境并加载 CUDA 12.8（含 CUPTI）及 C++ 编译工具。版本和模型数据规格见 [训练环境](env/TRAINING_ENV_AND_DATA.md)。

```bash
bash setup_h20.sh
bash run_all_h20.sh --dry-run
bash run_all_h20.sh --run-id run01
```

`setup_h20.sh` 生成私有配置，准备固定版本的 Megatron 源码和数据辅助扩展，并编译运行时、对比库与设备探针。首次执行会读取 `configs/cluster_h20.env.example`。如需修改默认值，可先复制为 `configs/cluster_h20.env` 并编辑。将共享的编译产物目录填写到 `BUILD_ROOT` 可减少主目录配额占用。

| 变量 | 用途 |
| --- | --- |
| `WORK_ROOT` | 启动脚本从仓库位置推导 |
| `PYTHON` | 带锁定训练依赖的 Python |
| `MODEL_DIR` | 模型目录，`14b`、`8b` 下放对应权重，`tokenizer` 下放 tokenizer |
| `TOKENIZER_PATH` | 两节点可访问的实际 tokenizer，可覆盖默认路径 |
| `DATA_DIR` / `DATA_PATH` | 数据目录及不含扩展名的 Megatron 索引前缀 |
| `MOCK_DATA` | 默认 1，使用确定的合成数据以测容量与吞吐。真实数据测量设为 0 |
| `MASTER_ADDR` / `MASTER_PORT` | 节点 0 第一块可达网卡的地址和 rendezvous 端口 |
| `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA`、`NCCL_IB_GID_INDEX`、`GLOO_SOCKET_IFNAME` | 保留为空时由库选择。使用 `ip -br a` 和 `ibdev2netdev` 检查现场配置 |
| `CUDA_ARCHS`、`CUPTI_ROOT` | GPU 架构与 CUPTI 安装目录。无可见 GPU 时默认编译 sm_80 和 sm_90 |
| `RESULTS_DIR` | 输出根目录，建议使用两节点共享路径 |

默认随机初始化，所有对照使用相同模型结构和种子。加载权重时为同一运行传入 `--initialization pretrained`。

## 启动

默认 `LAUNCHER=auto`。在已获批的两节点 Slurm 作业内从一个终端运行，脚本用节点列表推导 `MASTER_ADDR` 并用 `srun` 启动。SSH 模式在 `configs/hosts` 中按次序填写两台 GPU 节点，确认可使用密钥登录，从一个终端运行。手动模式在两个节点使用相同命令和 `--run-id`，显式设置 `MASTER_ADDR` 与各自的 `NODE_RANK=0/1`。实验输出需要共享，节点 1 会等待节点 0 完成单节点用例和边界选择。

`run_all_h20.sh` 在运行实际实验前验证两节点的 GPU 型号、VMM、Megatron、tokenizer、Gloo 及 NCCL。先检查矩阵和单节点、双节点小负载：

```bash
bash run_all_h20.sh --dry-run
bash scripts/smoke_test_h20.sh --run-id smoke01
```

## 实验入口

| 实验 | 单独运行 | 条件 |
| --- | --- | --- |
| 1 | `bash scripts/exp1_concurrent_streams.sh` | 两个通信器和两条非阻塞流。AR→A2A 与 RS→AG，FP32 每次输入 2 GiB。仅测 private、shared、single-slot 三种 L=1 模式 |
| 2 | `bash scripts/exp2_k1_and_nvlink_ib.sh` | 1×8 与 2×8，512 MiB、1 GiB、2 GiB 上的 RS/AG/AR 扫描。另测 2 GiB C1（RS→AG）和 C3（RS→AG→AR→A2A）的显存 |
| 3 | `bash scripts/exp3_algo_proto_nvls.sh` | 2×8、2 GiB、AR/RS。NCCL 和 SDP4Bit 各测 Ring/Simple、Tree/Simple |
| 4 | `bash scripts/exp4_qwen_h20_e2e.sh` | Qwen3-14B，BF16 计算和参数、FP32 梯度/主参数/Adam、MBS 1、GBS 128、选择性重计算、异步 DP RS/AG |
| 5 | `bash scripts/exp5_slice_priority.sh` | C1/C3、Qwen3-14B/8B 自动分片，对照 `fewer_slices` 与 `lower_memory` |

每个入口接受 `--run-id` 和 `--dry-run`。也可在实验 4 上指定 `--stage feasible`、`boundary`、`variance`、`dynamic` 或 `controlled`。默认可行序列长度为 8192，可通过 `--seq-feasible` 修改。预热和测量步数一起进入结果元数据。

实验 4 默认让原生 NCCL 的算法与协议自行选择，并显式启用 NVLS。边界扫描从 9216、10240、10752、11264、11776、12288 中选第一个满足条件的长度。运行时须完成两个训练步，四个压缩基线必须分别返回明确 CUDA OOM。遇到任一不满足的基线后会跳到下个候选长度。边界对照保留运行时和 NCCL 的 TP4/DP4，四个基线均另测 TP8/DP2。训练资源耗尽与协议不支持分别记录。

## 指标来源

- **G2(b)**　并发模式使用相同的统一布局与生命周期复用。private 按通信器和原语隔离池，shared 跨两者共享，single-slot 在整个单块上只授予一个工作区租约。跨流接手由 `cudaStreamWaitEvent` 排序。计时的吞吐分子是每 rank 两条链的四次实际输入字节，另外记录全体 rank 的聚合吞吐。分母使用每步最慢 rank 的墙钟时间之和。池峰值取 rank 最大的 VMM 实体 backing。等待比例报告 rank 最大的累计槽位等待毫秒和墙钟毫秒。
- **G2(b) 重叠**　单独的 profile 启动在统一参照事件上记录每次原语的起止，并用 CUPTI 的设备活动区间取并集及交集。表中的重叠量为两条声明流实际内核和设备复制活动交集的每步 rank 均值。事件包络也保存在 rank JSON；缺记录时该用例标为失败。
- **R2_3**　单集合的张量规格以 512 MiB、1 GiB、2 GiB 的完整逻辑张量表示，AG 输入是其中本 rank 的分片。K 值通过实际计划校验。链结果用 1 ms NVML 峰值扣除应用输入输出和通信器已就绪时的基线；共享 SDP4Bit 适配器用于外部传输库。1×8 行要求实际的对称 CUDA IPC 导入与窗口，2×8 行要求实际的 GPUDirect 注册。报告中只使用通过这一门禁的拓扑。
- **G3 / G4(a)**　G3 在五个独立进程启动中同时开启 1 ms 和 20 ms NVML 线程，用同一 rank 同一启动的峰值求差。吞吐 RSD 使用五次稳态吞吐的样本标准差。E_s 用同配置的整卡采样峰值减去 compute/model 参考峰值，参考保留形状并以本地操作代替受控通信，因此仅用于容量测量。将这些实验放到独占 GPU。
- **G4(b) / R1_1**　Step 0 的键是运行时实际收到的通信器哈希、原语、元素数及 dtype；跨 rank 合并去重。冷启动计时仅覆盖工作区创建、注册、资源初始化和阶段建模。动态用例预热两种形状和两个处于历史上限内的预算，再检查 10 步的 VMM 分配和普通/对称窗口注册增量。R1_1 的三个接入路径只压缩 FP32 DP RS，使用 32 组粒度、4 位对称量化和相同 Hadamard 设置。DP AG、TP 和 cross-entropy 走框架 NCCL，比较前按 rank 核对调用范围签名。
- **R3_3 / R4_2**　分片策略在最优预测分数的 3% 容差带内排序。报告设备峰值与吞吐的同条件差值。算法对照把 Tree 时间增幅与 Tree 带宽损失分别列出。

## 生成报告

完整套件结束后会在 `$RESULTS_DIR/<run-id>/` 写出 `REBUTTAL_SLOTS_FILLED.md`。每组还有 CSV，单独用例保留 rank JSON、启动日志和状态。汇总不会把 OOM 或协议不支持写成有数值的行。

```bash
source scripts/common.sh
"$PYTHON" scripts/summarize_metrics.py --results "$RESULTS_DIR/run01"
```

每次改变形状、硬件或训练设置时使用新的 run ID。用同一个 ID 可以保留已经完成的用例。
