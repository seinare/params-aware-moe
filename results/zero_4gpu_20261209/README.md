# ZeRO-1 与四卡基准（2026-12-09）

## 当前状态

已完成 ZeRO-1 实现、四进程数值检查、四卡 CUDA 训练 smoke 和可复现基准脚本。**四卡峰值显存、最大可用 batch 与正式吞吐尚未完成测量。**

从 2026-12-09 19:54 起监控 L40 与 A6000 一小时，两台机器均未出现四张显存占用低于 2 GiB 的 GPU。监控结束后的复查中，L40 八卡仍有其他用户训练或 vLLM 任务；A6000 SSH 连接在 banner 阶段超时。没有终止或抢占其他用户任务，也没有将共享 GPU 的 smoke 吞吐作为正式结果。

## 已完成内容

- `ZERO_STAGE=0`：保留原始 DDP 行为。
- `ZERO_STAGE=1`：Adam/Muon 优化器状态按参数 owner 分片，各 rank 更新本地负责参数，再 broadcast 完整参数。
- 四进程 Gloo 检查：Adam/Muon 两步更新最大差均为 0。
- 四卡 CUDA smoke：E32 两步训练 loss 在 0.0001 日志精度内一致。
- `scripts/benchmark/zero_4gpu.py`：从指定 batch 开始递增测试，每种配置首次 OOM 后停止，保存原始日志、跨 rank 峰值显存、训练吞吐和源码 SHA-256。

正确性证据与原始日志见 [`correctness/`](correctness/README.md)。

## 待执行正式测量

目标配置为 PA E256、top-16、pdim256、LB=0.01、四卡 DDP、全局 batch 从 524,288 tokens 开始，以 65,536 tokens 递增。每个点测量稳定训练迭代，比较 ZeRO-off/on 的最后成功 batch、首次 OOM batch、最大 allocated/reserved MiB 和 tokens/s。

只有选定四卡没有其他显存占用时才启动正式测量。输入使用固定随机 token ID 的合法 sp1024 shard，仅用于计算与显存基准，不用于模型质量评估。
