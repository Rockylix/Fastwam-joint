# FastWAMJoint Dense Baseline smoke

Dense 基线固定 `model=fastwam_joint`、10 个 denoise steps，并关闭 expert cache、
外层 Torch Compile 和 CUDA Graph。

2026-09-12 smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；第一 chunk
包含初始化为 10.121 s，稳定第二 action chunk 为 0.427 s。该数字仅用于确认
环境和基线可执行，不作为正式性能统计。
