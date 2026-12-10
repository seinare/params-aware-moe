# ZeRO-1 与 4×L40 基准

实现与正确性验证完成于 2026-12-09；正式 L40 测量完成于 2026-12-10。

## 结论

- **ZeRO-off 与 ZeRO-on 的最大全局 batch 都是 786,432 tokens/update；两者在 851,968 均 OOM。** ZeRO-1 没有扩大本轮配置的最大 batch。
- 最大成功 batch 的初扫峰值为：ZeRO-off **45,417 MiB allocated / 46,728 MiB reserved**，ZeRO-on **45,406 / 46,582 MiB**。allocated 仅减少 11 MiB，reserved 减少 146 MiB。
- 最大 batch 两轮合并的逐步耗时中位数为：ZeRO-off 1,384.5 ms、ZeRO-on 1,358.0 ms，对应 **568,026 / 579,110 tokens/s**。ZeRO-on 高约 2%，但不同轮次的涨跌方向不一致，因此不据此宣称稳定加速。
- 本轮峰值主要由完整模型、DDP 梯度和激活决定。ZeRO-1 只分片优化器状态，不分片 DDP 梯度或激活，因此显存收益和边界变化都很小，符合其实现范围。

## 测量配置

- 硬件：4×NVIDIA L40，每卡 49,140 MiB；使用物理 GPU 4–7，启动前均为 3 MiB、0% 利用率。GPU 0–3 仍有其他用户任务，但不进入本实验进程。
- 软件：PyTorch 2.11.0+cu130，NCCL，四进程 DDP。
- 模型：PA E256，149,571,648 参数，top-16，expert dim=64，pdim=256，LB=0.01，8 层，model dim=512。
- batch：全局 tokens/update；四卡时每步 2 次梯度累积，每 rank 的 micro-batch 为 `batch / 8` tokens。
- 扫描：从 524,288 开始，每次增加 65,536；每种 ZeRO 配置首次 OOM 后停止。
- 初扫每点 1 个 warmup step + 6 个正式 step；最大 batch 复测为 1 + 10 steps。
- 输入：固定随机 token ID 的合法 sp1024 shard，仅用于计算和显存基准，不用于模型质量评估。
- 训练和初扫脚本 SHA-256 记录在 `l40_boundary/metadata.json`，与提交 `63becea` 的训练实现一致。

## 显存与初扫吞吐

下表显存格式为 **allocated / reserved MiB**，取四个 rank 最大值。吞吐使用 step 2–6 耗时中位数，避开首个正式 step 的剩余冷启动开销；原始累计吞吐也保留在日志和汇总中。

| 全局 batch tokens | ZeRO-off MiB | ZeRO-on MiB | ZeRO-off tokens/s | ZeRO-on tokens/s |
|---:|---:|---:|---:|---:|
| 524,288 | 30,729 / 31,540 | 30,716 / 31,362 | 351,635* | 473,184 |
| 589,824 | 34,405 / 35,364 | 34,401 / 35,176 | 507,594 | 505,852 |
| 655,360 | 38,078 / 39,128 | 38,068 / 38,988 | 549,338 | 549,338 |
| 720,896 | 41,753 / 42,950 | 41,736 / 42,778 | 556,247 | 558,401 |
| **786,432** | **45,417 / 46,728** | **45,406 / 46,582** | **580,393** | **554,216** |
| 851,968 | OOM | OOM | — | — |

\* 524,288 的 ZeRO-off 初扫仍有明显冷启动影响，不应把该行解释为 ZeRO-on 的稳定加速。OOM 均发生在 warmup 阶段，日志显示每个 rank 尝试再分配 1.62 GiB 时失败，并非 NCCL 或启动错误。

## 最大 batch 复测

| 轮次 | ZeRO-off 中位 step | ZeRO-off tokens/s | ZeRO-on 中位 step | ZeRO-on tokens/s |
|---|---:|---:|---:|---:|
| 初扫（5 个有效 step） | 1,355 ms | 580,393 | 1,419 ms | 554,216 |
| 复测（9 个有效 step） | 1,385 ms | 567,821 | 1,342 ms | 586,015 |
| 合并中位数（14 个有效 step） | 1,384.5 ms | 568,026 | 1,358 ms | 579,110 |

复测峰值：ZeRO-off 45,420 / 46,594 MiB，ZeRO-on 45,406 / 46,582 MiB。初扫 ZeRO-on 有一个 1,914 ms 离群 step；复测未出现同量级离群值，因此以两轮合并及逐轮对照为准，不宣称稳定的吞吐收益。

## 正确性与数值观察

四进程 Gloo 的 Adam/Muon 更新差均为 0，四卡 E32 CUDA smoke 的 loss 在 0.0001 日志精度内一致，见 [`correctness/`](correctness/README.md)。

E256 正式扫描中，所有对应 step 的 CE 在四位小数日志中一致；最后一列 train loss 中的 auxiliary 项出现小漂移。该现象保留在原始日志中，本次不把完整训练轨迹宣称为逐位等价。

## 原始数据

- [`l40_boundary/`](l40_boundary/)：完整扫描日志、`summary.csv/json`、重新计算的 `analysis.csv/json` 和源码元数据。
- [`l40_repeat/`](l40_repeat/)：最大 batch 的 10-step 复测日志及分析。
- [`l40_resource_before.txt`](l40_resource_before.txt) / [`l40_resource_after.txt`](l40_resource_after.txt)：测量前后的 `nvidia-smi` 状态。
- [`correctness/`](correctness/)：早期功能验证；其中的共享 GPU smoke 性能数字不作为正式结果。
