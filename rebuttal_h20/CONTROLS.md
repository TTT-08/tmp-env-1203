# 消融定义与证据

扫描了原顺序消融的 prepare、joint worker、audit、aggregate 与现有运行时实现。
源码对应位置保留在当前树中，表中可直接定位。

| 项目 | 原控制 | 当前实现与保持条件 |
|---|---|---|
| L=0 | COCCL_PAPER_WORKSPACE=no_reuse | 每个临时对象使用独立偏移。pipeline_plan.cc 的 no_reuse 分支 |
| L=1 | COCCL_PAPER_WORKSPACE=auto | 在统一/拆分布局中选择合法较小工作区 |
| P=0 | benchFollowupSetPrimitiveNamespace(1..4) | 每个真实 communicator 的原语缓存独立，保留热缓存与注册 |
| P=1 | benchFollowupSetPrimitiveNamespace(0) | 取消原语分区。双通信器测试额外使用 suiteSetPoolOwner 指向共同真实 owner |
| 阶段 scratch 借用 | COCCL_STAGE_LIFETIME=1 | 在所有档位固定为 1 |
| 后端 | BENCH_POOL_BACKEND=vmm | 请求 VMM 不可用时明确失败 |
| 分片 | depth=4，Auto 关闭 | Exp1A 所有档位固定一致 |
| Exp1A 压缩 | SDP4Bit groupCount=32、4-bit Symmetric、hadamard=false | 沿用原顺序消融配置 |
| Cap | SUITE_MAX_POOL_SLOTS=1 | 新增扩展边界，只有一个整块独占租约。跨流接手由 retirement event 排序 |

L0P1 在底层布局与缓存分区中可独立实现，因此 Exp1A 运行全部五档。
Cap 采用 unified 生命周期布局，保证每次调用只拿一个整体工作区租约。
它与 L1 的 auto 布局选择可能不同，报告把它单独列为边界，不计入 L/P 组件贡献。
原始顺序实验只涉及单个 communicator 的跨原语复用，双通信器 owner 扩展需要通过 H20 冒烟和完整性检查验证。

Exp1A 的两组 communicator 都覆盖全部 16 rank。两条链均为 C3（RS→AG→AR→A2A），每条链的逻辑完整张量为 2 GiB。
AG 消费 RS 输出的本地分片，所以吞吐按各调用真实输入字节累加，并同时输出全 rank 聚合吞吐。
顺序对照使用相同的两组 communicator、应用缓冲与提交顺序，全部操作放到同一 CUDA stream。

Exp1B 三档统一 SDP4Bit groupCount=32、4-bit Symmetric、hadamard=false，K1、Auto 关闭。
Python 适配器开放已有 BF16 编解码入口，覆盖 FP32 DP RS、BF16 参数 AG 与主要 TP AR，保留非目标框架通信。
AG/TP 是有损压缩接入，每个 rank 必须观察到 DP、AG、TP 三角色并通过有限值和相对 L2 数值门禁；缺失或失败时该用例失败。
该短测不能证明收敛；真正通信–计算重叠仍需设备时间线验证。具体证据边界见 TEST_PLAN.md。

默认 quick 保持开关与负载：训练 3 步预热、3 步测量；通信 5 轮预热、20 轮测量，每配置仅启动一次。
时间与 NVML 同次采集，不混用 full 的独立测量；报告进程内样本标准差，不报告跨启动 RSD。

## 原始日志核对

当前公开源码没有 H20 实测日志。原机的顺序消融脚本提供开关定义与口径，不能用来填 H20 数值。
每次 H20 运行会保留 case.json、rank JSON、launcher 日志、状态和汇总。
同 run ID 下参数相同且已有完整 summary 的用例自动复用。条件不同会要求新 run ID。
Exp5 的成功 11264 记录也会显示在冷启动汇总附加行中。
