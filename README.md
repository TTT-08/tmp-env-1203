# H20 GPU 通信与显存基准

本仓库包含通信运行时、对比库、GPU 探针和训练接入层。默认实验使用两台各有 8 张 H20 的节点，包含单节点对照。

```bash
bash setup_h20.sh
bash run_all_h20.sh
```

环境准备、启动方式和指标口径见 [H20 操作手册](README_H20_RUNBOOK.md)。源码验证范围见 [构建验证](env/BUILD_VALIDATION.md)。

| 目录 | 内容 |
| --- | --- |
| `runtime` | VMM 池、注册、生命周期规划与自动分片 |
| `third_party_baselines` | 对比库、压缩和训练适配器 |
| `training_adapters` | 固定 Megatron 版本的训练接入与模型结构 |
| `scripts` | 构建、实验矩阵、启动和指标报告 |
| `probes` | CUDA 设备时间线与内存探针 |
| `env` / `configs` | 环境规格和集群参数模板 |

模型权重、数据集、集群配置和实验输出由操作者在本地准备。第三方版权与许可声明随源码保留。
