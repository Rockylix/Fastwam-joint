# ToCa-Future-FastWAMJoint 移植说明

本分支采用 10 步 `D/C/D/C/D/C/D/C/D/C`。仅 future-video token 允许复用；
L0 和全部 action token 每层始终重算。缓存步保持完整 K/V，按上一密集步的
incoming-attention score 与 age 选择 `r=0.25` 的 future query/MLP 行重算，
未重算位置复用上一密集步对应 block residual。原始 RoPE 位置通过索引裁剪，
不重编号。

当前 smoke 参考实现为了验证评分语义，在密集步额外显式计算一次 QK softmax
统计；因此它能验证精度路径和真实稀疏行数，但尚不是官方 fused scoring 的最终
性能实现。

启用参数：`EVALUATION.toca_future.enabled=true`。

2026-09-12 smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；第二 action
chunk 为 0.436 s，调度计数为 5 dense + 5 cached。该数字仅是功能 smoke。
