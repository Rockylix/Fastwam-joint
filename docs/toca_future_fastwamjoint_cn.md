# ToCa-Future-FastWAMJoint 移植说明

当前十任务配置进一步采用 3 dense / 7 cache，显式密集步为 `[0,4,9]`，调度为
`D/C/C/C/D/C/C/C/C/D`。仅 future-video token 允许复用；
L0 和全部 action token 每层始终重算。缓存步保持完整 K/V，按上一密集步的
incoming-attention score 与 age 选择 `r=0.25` 的 future query/MLP 行重算，
未重算位置复用上一密集步对应 block residual。原始 RoPE 位置通过索引裁剪，
不重编号。

当前 smoke 参考实现为了验证评分语义，在密集步额外显式计算一次 QK softmax
统计；因此它能验证精度路径和真实稀疏行数，但尚不是官方 fused scoring 的最终
性能实现。

启用参数：`EVALUATION.toca_future.enabled=true`。

`fresh_ratio=0.25` 暂时不变，以便单独观察缓存周期从 2 增加到 3 的影响；最后
一个 denoise step 强制 dense。

旧 `N=2` smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；第二 action
chunk 为 0.436 s，调度计数为 5 dense + 5 cached。该数字仅是功能 smoke。

`N=3` smoke：相同任务与 seed 为 `1/1 success`；第二 action chunk 为 0.440 s，
调度计数为 4 dense + 6 cached。当前显式 QK 评分与小规模稀疏调度开销抵消了减少
一个 dense step 的收益，因此不能据此声称 `N=3` 已获得 wall-clock 加速。
