# H20 rebuttal 完整交付（2026-12-04）

本次交付为 `review03-r10` 的完整本地核验目录，基于本仓库提交 `9d290a32fe7a04e6f2c6f17c6651515a55ae8f8b`，按现场需求使用 **Qwen3-8B Dense、随机初始化、mock 输入**。训练每次 3 步预热、3 步测量；通信每次 5 轮预热、20 轮测量。没有训练 checkpoint。

[完整交付目录](rebuttal_h20/results/h20-20261204/review03-r10/) 包含 **13,074 个原始文件、598,806,056 字节**，包括 138 份节点归档及其解压结果、逐 rank 日志、实际配置、复用证明和失败记录。文件逐一与本机交付目录进行 SHA256 对比，内容保持一致。

| 结果状态 | 独立配置数 |
|---|---:|
| 成功并纳入性能汇总 | 72 |
| 接口不支持 | 1 |
| 失败，保留诊断并排除性能比较 | 2 |
| 合计 | 75 |

两个失败项为 `exp2/compute/memory1` 和 `exp5_fallback/old-tp8/memory1`；纯计算参照没有有效结果，**E_s 及其降幅不可计算**。不支持项不以其他算法替代，也不填写吞吐。成功、失败和不支持的记录均完整保留。数值和结论边界以交付中的解释文件为准，不能将本批性能短测用于模型质量、收敛、跨启动稳定性或 OOM 概率结论。

## 直接阅读

- [中文交付说明](rebuttal_h20/results/h20-20261204/review03-r10/README_中文.txt)
- [结果数字与解释](rebuttal_h20/results/h20-20261204/review03-r10/REBUTTAL_NUMBERS.md)
- [75 项配置结果表](rebuttal_h20/results/h20-20261204/review03-r10/measurements_75.csv)
- [实际训练配置](rebuttal_h20/results/h20-20261204/review03-r10/training_configurations_full.json)
- [本地数据索引](rebuttal_h20/results/h20-20261204/review03-r10/local_data_index.json)
- [解释、出处与复用证据](rebuttal_h20/results/h20-20261204/review03-r10/INTERPRETATION_AND_PROVENANCE.json)
- [本地核验完成收据](rebuttal_h20/results/h20-20261204/review03-r10/LOCAL_VERIFICATION_COMPLETE.json)
- [224 完整原始文件](rebuttal_h20/results/h20-20261204/review03-r10/224/)
- [230 完整原始文件](rebuttal_h20/results/h20-20261204/review03-r10/230/)

## 下载后核对完整性

所有结果、日志与归档直接保存在 Git 中，无需 Git LFS。完整取得仓库后运行：

```bash
cd rebuttal_h20/results/h20-20261204
shasum -a 256 -c review03-r10.sha256
```

校验清单覆盖交付目录中的全部 13,074 个文件，包含下载时的块和收据。`local_data_index.json` 内保留现场本机原始绝对路径以供溯源；在仓库内查找时，以 `review03-r10/` 下同一相对路径为准。该目录之外的更早历史运行不属于本次完整交付目录。
