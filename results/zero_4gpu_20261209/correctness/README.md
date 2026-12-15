# ZeRO-1 正确性验证

## 四进程 Gloo 数值检查

在 A6000 服务器以四个 CPU 进程运行，使用相同参数和梯度比较 `ZERO_STAGE=0/1`：

- Adam 两步更新的最大参数差：0。
- Muon 两步更新的最大参数差：0。
- ZeRO-off 的 Adam 为全部 3 个参数创建状态。
- ZeRO-on 的 Adam/Muon 只在参数 owner rank 创建状态；各 rank 状态数符合 `i % world_size == rank`。

```text
PASS world_size=4 adam_max_diff=0.0 muon_max_diff=0.0
```

## 四卡 CUDA 训练 smoke

目录 `run_20261209T121044Z/` 保存原始日志和基准脚本汇总。配置为 PA E32、top-16、pdim128、LB=0.01、全局 8,192 tokens/update、两次梯度累积、2 个训练 step；两种开关的参数量均为 26,298,432。

| Step | ZERO_STAGE=0：train / CE / aux | ZERO_STAGE=1：train / CE / aux |
|---:|---|---|
| 1 | 7.0276 / 6.9475 / 0.0801 | 7.0276 / 6.9475 / 0.0801 |
| 2 | 19.9609 / 19.8808 / 0.0801 | 19.9608 / 19.8807 / 0.0801 |

差异仅为 0.0001 的日志舍入量级，验证容差为 0.0001。两种配置均正常完成并记录跨四 rank 最大峰值显存。

这次 smoke 与其他用户的 GPU 作业并发，只用于功能正确性验证；其中显存和吞吐不作为正式性能结果。输入为固定随机 token ID 的合法 sp1024 shard，不用于评估模型质量。
