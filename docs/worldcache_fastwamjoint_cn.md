# WorldCache-FastWAMJoint 移植说明

本分支只缓存联合去噪器的预测速度，不缓存 L0 条件帧。10 步默认调度为
`D,D,D,C,C,C,C,C,C,D`：前三步形成三点历史，中间六步按 token 曲率将
future-video 与 action 联合划分为 stable/linear/chaotic，分别保持、线性外推或
平滑外推，最后一步恢复密集计算。缓存只在单个 action chunk 内生效。

单任务 smoke（现有环境，无下载）：

```bash
python tests/libero/eval_libero_single.py task=libero_uncond_2cam224_1e-4 \
  model=fastwam_joint ckpt=checkpoints/Spec-Wam-libero/step_040000.pt \
  EVALUATION.dataset_stats_path=checkpoints/Spec-Wam-libero/dataset_stats.json \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 \
  EVALUATION.num_trials=1 EVALUATION.worldcache.enabled=true seed=42
```

2026-09-12 smoke：`libero_spatial/task0/seed42` 为 `1/1 success`；第二 action
chunk 为 0.185 s。该数字仅是功能 smoke，不是正式性能结论。
