# ASI Velocity Cache-FastWAMJoint smoke

本分支沿用已验证的 Version1：step0 对 30 个 block 做 dense profile，选择固定
Core19+Stable12（每个 future latent 31/98 token）；step1-9 使用持久稀疏视频
状态，L0 与 32 个 action token 始终保留，未计算 future 位置使用 step0 velocity。
Torch Compile 与 CUDA Graph 由 controller 内部管理。

启用参数：`EVALUATION.version1.enabled=true`，外层
`EVALUATION.cuda_graph=false EVALUATION.torch_compile=false`。

2026-09-12 smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；CUDA Graph
成功 capture，第二 action chunk 为 0.207 s。该数字仅是功能 smoke。
