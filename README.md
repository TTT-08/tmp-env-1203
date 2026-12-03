# H20 通信与显存补充实验

当前入口集中在 [rebuttal_h20/README.md](rebuttal_h20/README.md)。
所需模型、硬件、并行和训练参数见 [Qwen3 配置清单](rebuttal_h20/QWEN3_CONFIG.md)。
默认使用 quick 单次短测：Exp4 精简为 28 项代表性配置，其余实验配置保留；每配置预热 1 步、测量 1 步，时间与显存在同次启动采集。
先运行双流/顺序完整消融 exp1a 和短训练消融 exp1b，再运行冷启动、分片策略、拓扑协议和采样/显存边界实验。

```bash
bash rebuttal_h20/build_and_check.sh
bash rebuttal_h20/run_all.sh all --run-id quick02
```

| 路径 | 用途 |
|---|---|
| rebuttal_h20 | 五组实验、中文说明和填表汇总 |
| scripts | 共用构建器、启动器、工作进程与测量接口 |
| runtime | VMM 内存池、生命周期规划和自动分片 |
| third_party_baselines / codecs | 对比库和压缩插件源码 |
| training_adapters / env / configs | 训练接入、环境与集群配置 |
| archive_unused | 上一版入口、长矩阵及旧文档归档 |

模型、数据、构建产物、集群私有配置和运行结果由操作者在现场准备。
源码验证范围见 [env/BUILD_VALIDATION.md](env/BUILD_VALIDATION.md)。
