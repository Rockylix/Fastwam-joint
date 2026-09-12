# ToCa-Future-FastWAMJoint 移植说明

当前十任务配置采用 3 dense / 7 cache，显式密集步为 `[0,4,9]`，调度为
`D/C/C/C/D/C/C/C/C/D`。仅 future-video token 允许复用；L0 和全部 action
token 每层始终重算。缓存步保持完整 video/action K/V，原始 RoPE 位置不重编号。

实现采用与 Cosmos3 Edge ToCa-Future 相同的模块级缓存边界，而不是缓存整个
block residual：

1. Dense 步分别保存 future token 的 attention-side residual 与 MLP residual；
2. FastWAM 独有的 text cross-attention 归入 attention-side residual；
3. Cache 步只为 L0 和全部 action token 构造实时 attention Q，future token
   仍全部构造 K/V，因此 action query 仍可读取完整 future state；
4. 按上一 dense 步的 incoming-attention score、cache age 和逐层预算选择
   `r=0.25` 的 future token，仅刷新这些 token 的 MLP residual；
5. 未选 future token 同时复用 attention-side residual 和最近的 MLP residual。

因此 cached step 的 attention query 数固定为 `98 + 32 = 130`，K/V 仍为
`294 + 32 = 326`。future MLP 的逐层刷新数从浅层 73 线性下降到深层 24，
30 层均值为 48.5。该边界与 ToCa 的 module-wise feature caching 一致，但仍是
面向 FastWAMJoint 的 future-only 适配，不应称为官方模型的无改动实现。

密集步采用联合 Triton attention：同一份 QK logits 同时用于 AV 输出与
future incoming-attention score，不再在原生 SDPA 后执行第二遍完整
`QK^T + softmax`。该路径支持 FastWAM 的二维布尔 attention mask，当前限制为
batch size 1、CUDA BF16/FP16 推理。

每次 dense refresh 结束后，一次性批量构造下一个 cache 周期的逐 step、逐层
GPU row index。age、层级 fresh budget 和选择集合保持原定义；cached forward
不再逐层创建 `arange/cat/sort` 或重新计算 Top-K。Query 行可以按 importance
顺序打包，因为 attention mask、RoPE、modulation 与输出 scatter 使用同一索引，
不改变 token 身份或位置编码。

启用参数：`EVALUATION.toca_future.enabled=true`。

`fresh_ratio=0.25` 暂时不变，以便单独观察缓存周期从 2 增加到 3 的影响；最后
一个 denoise step 强制 dense。

旧 `N=2` smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；第二 action
chunk 为 0.436 s，调度计数为 5 dense + 5 cached。该数字仅是功能 smoke。

Edge-style 模块缓存版本在 RTX 4090 上使用同一模型、同一输入、CUDA 同步并
交替运行 7 次：Dense median `0.425898 s`、ToCa median `0.389402 s`，加速
`1.094x`；P90 分别为 `0.426431 s` 与 `0.393326 s`。相对 Dense 的最终 action
为 cosine `0.999865`、relative-L2 `0.016598`、max-abs `0.046875`，7 次配对
完全一致。

`libero_spatial/task0/seed42` 闭环 smoke 为 `1/1 success`，第二 action chunk
`0.390 s`。该结果只验证实现和单任务功能，不替代完整多任务成功率。与旧的
whole-block residual 版本相比，模块边界更接近 Edge/ToCa，但当前短序列上的
wall-clock 并未进一步提高；减少 future attention query 的收益被小矩阵 MLP、
scatter 和 cache update 开销部分抵消。

详细 profile 与 `.nsys-rep`：
`/root/robolab/experiments/preliminary/fastwam_joint/toca_joint_optimization_20260912/`。
