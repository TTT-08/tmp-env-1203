# H20 实验配置与证据范围

每配置一次启动；训练 3 步预热 + 3 步测量，通信 5 轮预热 + 20 轮测量。共 75 项唯一配置，其中训练 24 项、144 个优化器步。数量与入口见 [README.md](README.md)。

## 统一条件

全部训练 Qwen3-14B、16 卡、micro batch=1、global batch=128、BF16 计算、FP32 梯度与优化器主状态、selective 重计算，默认随机初始化与合成数据，种子 20261001。8192 为常规对照，11264 为容量边界；主设置 TP4/DP4，四压缩基线另测 TP8/DP2。详见 [QWEN3_CONFIG.md](QWEN3_CONFIG.md)。

主运行时、原 COCCL 和消融用 SDP4Bit；R2_3 拓扑吞吐保留 SDP4Bit、ZFP、DietGPU。原生 NCCLZ、UCCLZip、ZipCCL 对照保留原生编码及支持范围，不能标成统一 SDP4Bit。

SDP4Bit 固定 groupCount=32、quantBits=4、Symmetric、pipelineSize=1、subAdd=false。Exp1A/1B hadamard=false；其余 SDP4Bit 对照为 true，同一组内一致。Exp1A 固定 K4，Exp1B 和 controlled 三方固定 K1，Auto 关闭；主运行时与策略实验 Auto 开。其他 codec 参数见 configs/codecs。

通信输入为每 rank 固定种子的 FP32 normal(0,1)，不是全常数。各算子在计时、NVML 窗口外按实际输入抽样建立 CPU Gloo 参照；原生/DietGPU 相对 L2 阈值 1e-5，SDP4Bit/ZFP 0.35。这是故障门禁，不是压缩误差界或压缩率测量。

## 论点对应实验

| 论点 | 配置和输出 | 证据范围 |
|---|---|---|
| G2、R1_3、R3_2、R4_4 | Exp1A 顺序/双流五档，Exp1B 三档；池峰值、NVML、吞吐、槽等待 | 隔离调用内复用/共享池；实际 GPU 重叠还需设备时间线，异步提交本身不足 |
| G3(a)、R1_1、R4_3 | 8192：NCCL、COCCL、运行时、NCCLZ、UCCLZip、ZipCCL、纯计算，共七项 | 受测实现峰值、E_s、吞吐，披露原生基线通信覆盖范围 |
| R1_1、R4_3 同编码器 | COCCL/NCCLZ/运行时三项，统一 SDP4Bit FP32 DP RS，AG/TP 原生，K1 | 汇总核对逐 rank 调用签名后才能声明范围匹配 |
| G1(b)、G3(a) | 11264：TP4 六后端 + TP8 四压缩基线 | 当次成功/OOM 和吞吐；四项回退均成功才算相对最快回退加速 |
| R1_5、R3_4 | 复用 8192 主训练，Step0、内部 setup、Step3..5 | 短测冷启动与回本估计，不沿用旧数值 |
| R1_5 动态缓存 | Auto AR：512 MiB/2 GiB × 两个可容纳已预热工作区的预算，交替 20 轮 | 预热后零新增 cuMemCreate、注册和 profiling；不覆盖未见形状或逼迫缩容 |
| R3_3 | AR/RS × 三大小 × 两策略；新增 lower_memory 训练，复用默认策略 | 实际 K、峰值、吞吐差异 |
| R1_2 | 复用运行时 8192 的 1 ms 轨迹下采样 20 ms，复用 11264 边界 | 同轨迹峰值差、单次成功/OOM，不是五次稳定性证据 |
| R2_3 | 三 codec、两拓扑、各两档 K；C3 显存 | 仅下表受测配置 |
| R4_2 | NCCL/运行时 × Ring/Tree，Simple，2 GiB；训练原生 NCCL 不限制 ALGO/PROTO/NVLS | 实际执行算法核实后才填协议对比，请求日志不足 |

纯计算参照移除目标 GPU 通信、保留模型和 batch 条件，只作显存归因代理，不能当作有效分布式训练或训练质量证据。E_s=训练整卡峰值−参照整卡峰值，使用相同窗口和 rank 汇总口径；负值保留异常原值，不用于有意义的节省比例。

## 三档训练消融

1. L0P0：不复用临时对象，原语私有缓存。
2. L1P0：启用调用内复用，仍为私有缓存。
3. L1P1：调用内复用 + 共享池。

三档同用 SDP4Bit，覆盖 FP32 DP RS、BF16 参数 AG、BF16 TP AR。Python 适配器本次开放底层已有 BF16 路径；AG/TP 是有损通信，须与主训练 DP-only 范围分开归因。每 rank 必须观察三角色，且各自通过小张量原生参照门禁（有限输出、相对 L2 ≤0.15）。检查在首次角色调用，计入 Exp1B 预热；Exp1B Step0 不用于主冷启动结论。

正式 GPU 运行仍须验证 BF16 接入及实际重叠；失败就明确记录，不静默回退。六步训练不证明收敛。

## Exp4 的 28 项

| 场景 | 配置 | 数量 |
|---|---|---:|
| 双节点 AR | NCCL + 三 codec 各 K4/K8 | 7 |
| 单节点 AR | NCCL + 三 codec 各 K1/K2 | 7 |
| C3 链显存 | 两拓扑 × 运行时及四压缩基线，统一 SDP4Bit | 10 |
| 协议 | 双节点 NCCL/运行时 × Ring/Tree，Simple | 4 |

逻辑张量统一 2 GiB。删除额外大小、RS/AG 单算子、C1 与其余 K 扫描。

## 另需证据或修改回复的内容

- 三测量步可算进程内标准差，一次启动不能支持跨启动 RSD、5/5 稳定完成或 OOM 概率。回复的五次重复表述须删除或引用另有的真实日志。
- 六步随机初始化训练不支持 10,000 步损失曲线或模型质量一致性；36 个 planner 场景、参数敏感性和历史 A800 数值须有原始证据，本计划不重复长实验。
- 动态 host_submit_us 包含 collective 提交，不能填“纯查询亚微秒”；纯 planner 时间需内部计时。
- 海光 DCU 与 AMD MI250X 不是同种设备。当前 H20 计划不提供跨厂商实测结论，须另列实际硬件、软件栈与记录。
- 主训练 SDP4Bit 仅压缩 DP RS，AG/TP 原生是声明的范围，不得写成所有 TP/DP 目标通信均压缩且无回退。Exp1B 全角色有损接入独立描述。
- 不预填收益、OOM、协议或重叠结论；unmeasured/unverified/failed 保留到有对应证据。
