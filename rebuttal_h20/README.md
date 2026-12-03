# H20 补充实验操作说明

模型参数见 [QWEN3_CONFIG.md](QWEN3_CONFIG.md)，论点与证据范围见 [TEST_PLAN.md](TEST_PLAN.md)，消融定义见 [CONTROLS.md](CONTROLS.md)。

默认 quick：每个独立配置启动一次；训练预热 3 步、测量 3 步，共 6 个优化器步；通信预热 5 轮、测量 20 轮。时间与显存在同次启动采集。主运行时与消融使用 SDP4Bit，仅 R2_3 拓扑吞吐保留 SDP4Bit、ZFP、DietGPU；各原生压缩基线保留自己的编码方式。

## 项目数与顺序

| 模块 | 内容 | all 顺序执行时新增启动 | 其中训练 |
|---|---|---:|---:|
| exp1a | 顺序/双流 × 五档消融，2 GiB C3 | 10 | 0 |
| exp1b | SDP4Bit，14B，Base/Private/Shared 三档 | 3 | 3 |
| exp2 | 8192 主训练七项、同 SDP4Bit 三方对照、动态缓存一项 | 11 | 10 |
| exp3 | 两种策略：12 项通信，新增 lower_memory 训练 | 13 | 1 |
| exp4 | 拓扑吞吐 14 项、C3 显存 10 项、Ring/Tree 4 项 | 28 | 0 |
| exp5 | 11264 TP4 六后端、TP8 四基线回退 | 10 | 10 |
| 合计 | 51 项通信 + 24 项训练 | **75** | **24** |

训练共 **144 个优化器步**。保持 Qwen3-14B、micro batch=1、global batch=128；TP4/DP4 每步 32 个 microbatch，TP8/DP2 每步 64 个 microbatch。

默认策略和同轨迹采样复用完全相同的 exp2/runtime。exp3 单独执行列 14 项，exp5 单独执行列 11 项；同 run ID 已有该记录就不重复启动。all 去重为 75 项，不能将模块引用次数直接相加。

首次 build_and_check.sh 另含 **6 项**通信冒烟，不在 75 项内；首次构建验收加 all 共 81 次实验进程启动，不含编译器和主机单元测试。

## 准备与运行

两节点各 8 张 H20，使用相同源码、环境、tokenizer 与共享结果目录。依赖见 [环境说明](../env/TRAINING_ENV_AND_DATA.md)。填写 configs/cluster_h20.env（模板为 cluster_h20.env.example），激活已有训练环境，加载 CUDA 12.8、GCC、CMake。

```bash
bash rebuttal_h20/build_and_check.sh
bash rebuttal_h20/run_all.sh all --dry-run
# 审阅后再启动，优先完成两组消融
bash rebuttal_h20/run_all.sh exp1a --run-id review03
bash rebuttal_h20/run_all.sh exp1b --run-id review03
bash rebuttal_h20/run_all.sh all --run-id review03
```

最后一条复用前两组成功且参数一致的记录。也可依次运行 exp2、exp3、exp4、exp5；exp4a/exp4b 支持分开执行。

Slurm 先取得两节点 GPU 分配，从一个终端执行；auto 使用作业节点列表及 srun。SSH 模式需 configs/hosts 两行节点和密钥登录，从一个 coordinator 执行。manual 模式两节点使用相同命令与 run ID，分别设置 NODE_RANK=0/1 及相同 MASTER_ADDR。

| 变量 | 用途 |
|---|---|
| MASTER_ADDR / MASTER_PORT | GPU 节点 0 可达地址与空闲端口 |
| NNODES / GPUS_PER_NODE | 正式矩阵固定 2 / 8，单节点用例自动切换 |
| TOKENIZER_PATH | 本地 Qwen3 tokenizer，随机初始化也需要 |
| MODEL_PATH | 可选预训练目录，配合 --initialization pretrained |
| MOCK_DATA / DATA_PATH | 默认合成数据；真实数据设 MOCK_DATA=0 与索引前缀 |
| LAUNCHER | auto / slurm / ssh / manual |
| NCCL_SOCKET_IFNAME / NCCL_IB_HCA / NCCL_IB_GID_INDEX | 按现场网卡配置 |
| BUILD_ROOT | 共享编译输出目录 |
| H20_RESULTS_DIR | 默认 rebuttal_h20/results，必须双节点共享 |

默认随机初始化，无需完整预训练权重。本版默认 review03，禁止沿用 quick01/quick02 混入旧矩阵；条件写入 campaign.json。成功的相同配置可复用，失败/部分记录保留状态。每组结束生成 REBUTTAL_NUMBERS.md。

## 统计与验收

训练以每步最慢 rank 汇总，报告三个测量步的均值和样本标准差。一次启动不能计算跨启动 RSD，不能声称 5/5 完成或 5/5 OOM；边界记录分别为成功、CUDA OOM、其他失败和缺失。

池峰值为受跟踪 cuMemCreate backing 高水位，不含 CUDA/NCCL 自有分配。整卡峰值取各 rank 最大 NVML 读数；E_s 为训练峰值减相同配置纯计算参照峰值。纯计算参照不是有效分布式训练。

1 ms 轨迹含窗口起止观测，20 ms 数据由同轨迹下采样；不能证明没有漏掉更短尖峰。冷启动记录 setup/profiling、Step0 墙钟与 Step3..5 参考步，回本只在实测正省时时计算。

Exp1B 本次开放 SDP4Bit BF16 AG/TP 有损接入，必须通过三角色数值和接入门禁，不能据六步训练推断收敛。动态缓存检查两种已预热形状、两种可容纳预算；主机提交耗时包含 enqueue，不是纯 planner 查询耗时。

协议组保存 NCCL INFO 日志；环境变量回显只证明请求。实际执行算法未核实时标记 unverified，不填协议减速百分比。通信吞吐结论仅覆盖 2 GiB AR 的受测拓扑/codec/K，链显存结论仅覆盖受测 SDP4Bit C3。

## 旧矩阵与时间估算

--profile full 保留旧测量矩阵（357 次启动），用于历史兼容，不包含本版 quick 新增的完整补充对照，不作为本次推荐入口。

总时间按各类实测 launch_wall_s 估算：约 51 次通信启动 + 24 次六步训练启动，另计首次构建和冒烟。TP8 每步含更多 microbatch，动态缓存含组合预热，需要分别估计；没有 H20 实测前不保证固定分钟数。

发布前只做源码、逻辑与语法检查。GPU 正确性、性能和 OOM 结论须由现场日志确认。
