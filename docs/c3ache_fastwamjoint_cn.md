# C3ache-FastWAMJoint 移植说明

本分支在 action chunk 之间缓存完整 MoT 栈 residual。默认每两个 chunk
刷新一次：刷新 chunk 为 `D×10`；命中 chunk 为 `C×5,D×5`。缓存键包含
episode 和 denoise step；episode 切换时强制清空。缓存命中后仍执行当前
输入的 embedding、输出头和 scheduler，仅跳过 MoT 栈。

启用参数：`EVALUATION.c3ache.enabled=true`。

2026-09-12 smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；命中 chunk
的第二 action chunk 为 0.227 s，并观测到 5 次 cached、5 次 dense forward。
该数字仅是功能 smoke。
