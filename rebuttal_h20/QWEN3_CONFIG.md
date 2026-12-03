# Qwen3 模型与 H20 实验配置

当前短实验中，所有训练用例统一使用 **Qwen3-14B 稠密模型**，对应模型 ID 为 `Qwen/Qwen3-14B`。
以下是 H20 端需要准备的配置；运行入口见 [README.md](README.md)。

## 硬件与并行配置

| 项目 | 配置 |
|---|---|
| GPU | 两节点，每节点 8 张 NVIDIA H20 96 GB，共 16 张 |
| 进程数 | 每卡一个进程，共 16 个 rank |
| 并行 | 主设置 TP=4、DP=4、PP=1、CP=1；四基线回退为 TP=8、DP=2 |
| 通信 | 节点内 GPU 互联、节点间通信均可用，网卡参数按现场配置 |
| 文件 | 两节点使用相同源码、训练环境、tokenizer 和共享结果目录 |

## 模型结构

| 项目 | 配置 |
|---|---|
| 架构 | Qwen3ForCausalLM，decoder-only，稠密 14B |
| Transformer 层数 | 40 |
| Hidden size | 5120 |
| FFN intermediate size | 17408 |
| Attention heads / KV heads / Head dim | 40 / 8 / 128，使用 GQA |
| 词表大小 | 151936 |
| 激活与归一化 | SwiGLU、RMSNorm（epsilon=1e-6）、QK layernorm |
| 位置编码 | RoPE，theta=1000000 |
| Dropout / Bias | Attention 和 hidden dropout 均为 0，线性层无 bias |
| Embedding 与输出层 | 权重不共享 |

结构配置保存在 [14b.json](../training_adapters/configs/14b.json)。HF 配置的最大位置数为 40960，
当前 Megatron worker 的 `max-position-embeddings` 为 32768；本次实际序列长度如下表。

## 训练与测量配置

| 项目 | 配置 |
|---|---|
| 常规序列长度 | 8192 tokens（exp1b、exp2、exp2_controlled、exp3_training）；默认策略与采样复用 exp2/runtime |
| 显存边界序列长度 | 11264 tokens（exp5_boundary TP4；exp5_fallback TP8） |
| Micro batch size | 每个 DP 副本每次 1 条序列 |
| Global batch size | 每个优化器步共 128 条序列 |
| 梯度累积 | TP4/DP4：32 个 microbatch/步；TP8/DP2：64 个 microbatch/步 |
| 精度 | BF16 计算；FP32 梯度累积、主参数和 Adam 状态 |
| 优化器 | Distributed Adam，开启梯度归约与参数聚集重叠 |
| 激活重计算 | selective |
| 学习率 | 1e-5，cosine 衰减到 1e-6，学习率 warmup=0 |
| 其他优化参数 | weight decay=0.1，Adam beta=(0.9, 0.95)，clip grad=1.0 |
| 随机种子 | 20261001 |
| 默认 quick 步数 | 所有训练预热 3 步 + 测量 3 步，共 6 步；时间/显存同次采集 |
| 默认 quick 启动次数 | 每配置一次；全部训练 24 次启动、144 步，包含纯计算参照 |
| 可选 full 步数 | 常规 3+5 步；冷启动 exp2 为 3+6 步；exp5 为 1+5 步，每配置独立启动 5 次 |

exp1a、exp3_micro 和 exp4 为通信微基准，不加载模型。
quick 通信预热 5 轮 + 测量 20 轮；动态缓存另对两形状×两预算分别预热。报告进程内样本标准差，不计算跨启动 RSD，数字作为初步结果。full 是旧矩阵兼容模式，不包含本版新增的完整补充对照。

## 模型文件、数据与软件

- 默认使用 **随机初始化**（`--initialization random`）和合成数据（`MOCK_DATA=1`），用于短训练的性能与显存测试。
- 必须准备本地 Qwen3 tokenizer，`TOKENIZER_PATH` 指向其目录；默认无需下载完整预训练权重。
- 如选择预训练初始化，使用 `--initialization pretrained`，并通过 `MODEL_PATH` 指向 Qwen3-14B 的 HF 权重目录，包含 `config.json`、safetensors 权重及相应分片索引。
- 如使用真实数据，设置 `MOCK_DATA=0`，`DATA_PATH` 指向 Megatron `.bin` / `.idx` 数据的公共前缀。
- 环境对齐：Python 3.10.21、CUDA 12.8、PyTorch 2.7.1+cu128、Transformers 4.51.0、Transformer Engine 2.9.0+70f5366、NVIDIA Apex。
- Megatron-LM 固定提交 `309ffca6a40553362d44fd17efc56b772fa1aa44`。依赖来源与完整版本见 [环境规格](../env/TRAINING_ENV_AND_DATA.md)。

以上配置对应当前 [实验矩阵](cases.py) 和 [训练 worker](../training_adapters/full_training_worker.py)。
结果须记录实际初始化与数据条件；随机初始化、合成数据的结果用于性能与容量评估，不能作为收敛或模型质量证据。
