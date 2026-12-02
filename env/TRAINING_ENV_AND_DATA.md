# 环境与数据规格

这些版本来自源训练环境的实际包元数据。`source_environment.json` 保留机器无关的原始导出信息，`requirements_lock.txt` 保留精确版本。

| 项目 | 导出值 |
|---|---|
| Linux 内核 | 5.15.0-94-generic |
| 编译器 | GCC 11.4.0 |
| CUDA Toolkit | 12.8，nvcc 12.8.61 |
| Python | 3.10.21，conda-forge |
| PyTorch | 2.7.1+cu128 |
| Python 环境附带 NCCL | nvidia-nccl-cu12 2.26.2 |
| 通信运行时 NCCL 核心 | 2.31.2；原版基线和外部传输树各自保留版本 |
| megatron-core 包 | 0.15.3 |
| Transformer Engine | 2.9.0+70f5366 |
| Transformers | 4.51.0 |
| Apex 包元数据 | 0.1；必须使用 NVIDIA Apex，不是同名的其他 PyPI 项目 |
| flash-attn | 导出环境没有找到该分发包的版本记录 |
| NVIDIA Driver | 历史实验日志记录 `cudaDriverVersion 13000`。未找到对应的驱动软件包版本。请在 H20 用 `nvidia-smi` 记录软件包版本 |

Megatron 源码仓库为 `https://github.com/NVIDIA/Megatron-LM.git`，提交 `309ffca6a40553362d44fd17efc56b772fa1aa44`。已检查该源码树的 tracked diff 和未跟踪状态；导出的 `megatron_local.patch` 为空。请固定源码提交，不要用最新分支替代。

`requirements_lock.txt` 是环境证据，不是无条件可安装的通用锁文件。Apex 与带本地版本号的 Transformer Engine 可能需要组织已有 wheel 或对应源码构建；不要静默去掉版本后缀，也不要从同名的非 NVIDIA 项目补包。先建立 Python 3.10 环境，安装对应 CUDA 12.8 的 PyTorch，再按实际安装渠道补齐 TE、Apex 和其余锁定依赖。运行 `verify_h20_env.py` 检查导入。

## 模型与 Tokenizer

官方模型 ID 是 `Qwen/Qwen3-8B`、`Qwen/Qwen3-14B`、`Qwen/Qwen3-32B`。目录中仅保存结构配置，不包含权重。`TOKENIZER_PATH` 指向本地已下载的兼容 Qwen3 Tokenizer；`MODEL_PATH_8B`、`MODEL_PATH_14B`、`MODEL_PATH_32B` 分别指向对应 HuggingFace 格式权重目录。

| 模型 | layers | hidden | FFN hidden | attention heads | query groups | head dim | vocab |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8B | 36 | 4096 | 12288 | 32 | 8 | 128 | 151936 |
| 14B | 40 | 5120 | 17408 | 40 | 8 | 128 | 151936 |
| 32B | 64 | 5120 | 25600 | 64 | 8 | 128 | 151936 |

默认 `--initialization random`，种子固定并记录结构和部分初始权重摘要。测试吞吐/容量无需预训练权重，但必须如实标注随机初始化。`--initialization pretrained` 使用当前模型对应目录，并由映射器逐参数验证形状。完整 HF/Megatron 前向对齐是额外检查，`full_training_worker.py --verify-hf` 会另加载完整 HF 模型，额外占显存，不用于容量边界测量。

## 数据集与复现范围

所检查的历史训练 worker 默认数据前缀是 OpenWebMath 的 Qwen3 小数据集。实际 `.bin` 为 7,551,588 字节、`.idx` 为 20,042 字节，索引记录 1,000 个文档/序列。服务器另存有完整预处理版本：`.bin` 为 52,944,784,744 字节、`.idx` 为 126,304,702 字节，6,315,233 个文档/序列。二者不能混写为相同的数据条件。索引格式版本为 1，dtype code 为 4。

H20 上 `DATA_PATH` 填无扩展名的前缀，例如 `$REPO_ROOT/mounts/data/train_text_document`。实际需要同前缀的 `.bin` 和 `.idx` 两个文件。本迁移包没有复制其中任何文件。

历史单输入预处理命令的参数如下，变量已改为迁移配置：

```bash
source scripts/common.sh
INPUT="$REPO_ROOT/mounts/raw/openwebmath.jsonl"
OUTPUT_PREFIX="${DATA_PATH%_text_document}"
PYTHONPATH="$MEGATRON_ROOT:${PYTHONPATH:-}" "$PYTHON" "$MEGATRON_ROOT/tools/preprocess_data.py" \
  --input "$INPUT" --output-prefix "$OUTPUT_PREFIX" --json-keys text \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_PATH" \
  --append-eod --workers 8 --partitions 1 --log-interval 100
```

完整流程原来逐个转换 114 个 Parquet 分片为含 `text` 字段的 JSONL，每片使用同样 tokenizer、append-eod、partitions=1，log-interval=10000，再执行：

```bash
"$PYTHON" "$MEGATRON_ROOT/tools/merge_datasets.py" \
  --input "$REPO_ROOT/mounts/data/shards" --output-prefix "$DATA_PATH"
```

分片数量属于已检查的历史数据快照，不保证上游未来数据集版本仍为 114。要复现学习质量应另行锁定原始数据 revision、分片校验和及训练采样方案。

无真实数据时在 `cluster_h20.env` 设置 `MOCK_DATA=1`，训练入口会使用 Megatron `--mock-data` 并移除 `--data-path`。结果记录 `mock_data=true`。这适合容量和吞吐测试，不能作为真实数据训练质量或收敛结果。
