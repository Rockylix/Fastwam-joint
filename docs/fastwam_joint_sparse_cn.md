# FastWAMJoint 当前稀疏推理配置

更新：2026-09-22。分支：`version/asi-k56`；远端：`git@github.com:Rockylix/Fastwam-joint.git`。

本文保存当前源码配置与启动方式，不重新报告成功率/加速比，不上传环境、权重、仿真视频或原始 profile 数据。稀疏实现基于已提交的 Step0 cross-attention KV 复用与融合 attention profile，并补齐现有整栈 compile / CUDA Graph 开关接线。

## 1. 运行配置

配置入口是 `configs/sim_libero.yaml`，调用方是 `tests/libero/eval_libero_single.py`。必须指定 `task=libero_joint_2cam224_1e-4`，否则 sim_libero 默认任务使用普通 FastWAM，不是 FastWAMJoint。

| 配置 | 当前值 / 含义 |
|---|---|
| `EVALUATION.version1.enabled` | 默认 false；稀疏运行显式设为 true |
| `top_block_count` | 6，从 Step0 的 B0–B29 选取 |
| `core_token_count` | 每个 future latent 19 |
| `stable_token_count` | 两个 future latent 共用 37 个空间位置；Core19+Stable37=K56 |
| `stable_cv_penalty` | 1.0 |
| `velocity_cache` | true，作用边界见下文 |
| `version1.torch_compile` | true，仅编译 Step1–N 的 B0–B29 稀疏整栈 |
| `version1.cuda_graph` | true，内部稀疏整栈 capture/replay |
| 外层 `EVALUATION.torch_compile/cuda_graph` | 必须 false，不是上面两个内部开关 |
| `num_inference_steps` | train 默认 10，命令中显式固定 10 |
| `sigma_shift` | 默认 null，使用 video/action scheduler 的 infer_shift=5 |
| `text_cfg_scale` | 默认 1.0；不要套用 Edge 的 CFG=3、4-step 调度 |
| capture / future video | 默认关闭，普通评测调用 `infer_action` |
| `expert_cache` | false，不能和 Version1 叠加 |

默认 `seed=42`，`replan_steps=10`，action horizon=32。具体实验可以覆盖，但比较时必须同步记录。

本分支将 plan、controller 和 evaluator 配置统一固定为 **Core19+Stable37=K56**。命令行仍可显式覆盖预算；比较时必须记录实际 summary，不能只看分支名。

## 2. Profile 与 token 选择

当前输入有 L0 condition + L1/L2 两个 future latent；每帧 token grid 为 `7×14=98`。Dense joint token 为 `3×98+32=326`。

Step0 全量执行 30 个 block，保存 shape=`[30,2,98]` 的 action 对齐、动作加权 raw attention probability：

- L1 使用预测 action queries 0–15；L2 使用 16–31。各自按局部动作序号分成四组，每组 4 个动作。
- 四组总权重为 `[1/6,1/3,1/3,1/6]`，即局部动作 0–3、12–15 每个权重 `1/24`，4–11 每个权重 `1/12`；每帧 16 个权重合计 1。
- 对 24 个 attention heads 求均值；softmax 分母包含所有可见 key。
- 加权发生在 softmax 后的 profile 汇总，不修改 attention logits、attention 输出或预测 action 的数值缩放；也不在动作汇总前对各 action 的 future 空间单独归一化。
- 主路径复用真实 attention 的 LSE 做融合评分；fallback 会在 summary 中记录，不应混同计时。
- 融合与 fallback 使用同一权重策略 `aligned16-group4-middle2x`；summary schema=3 记录完整权重和策略后缀，区分历史等权实验。历史成功率和加速比不能作为此加权版本的结果。

设 profile 为 `U[l,f,p]`，计算：

```text
R[l] = mean_f sum_p U[l,f,p]
P[l,f,p] = U[l,f,p] / (sum_p U[l,f,p] + eps)
H[l] = mean_f (-sum_p P[l,f,p] log P[l,f,p]) / log(98)
Q[l] = R[l] * (1 - H[l])
```

按 Q 取 Top6 block，并按这些 block 的 Q 归一化加权原始 U。L1/L2 各取 Top19 得到各自 Core。

Stable 使用全部 B0–B29 按 Q 加权得到两个 future latent 的 score，随后按跨帧 `mean/(1+CV)` 排序；排除两帧 Core 的并集后取 Top37，同一张 Stable mask 用于两帧。合并时 Core/Stable 互斥，严格每帧 56 个 token。

mask 在一个 chunk 的所有后续 step/block 固定；下一个 chunk 重新 profile/选 mask，不沿用旧 chunk 的 mask。两帧的 Core 可以不同；Stable 空间位置相同。

## 3. 真正计算和缓存的边界

| 路径 | Query / FFN 行数 | Self-attention K/V 行数 |
|---|---:|---:|
| Step0 Dense | 326 | 326 |
| Step1–9 Sparse | 2×56+32 = 144 | 98 cached L0 + 144 = 242 |

未来 token 保留 56/98=57.14%，每帧少算 42，共少算 84 个 future token。144/326 是有效 query 比例；242/326 是 self-attention K/V 比例，不能直接当整块 FLOPs 比例，因为还包含不同宽度的 video/action expert、cross-attention、profile 和调度开销。

条件 L0 不再执行后续稀疏 query/FFN，而是提供 Step0 的逐层 condition K/V。文本 cross-attention K/V 也在 Step0 按层、按 expert 保存并复用。保持原始位置编码、mask 与选中位置索引，不重新编号 token。

两种输出路径要分清：

1. **普通闭环 action-only**：Step0 全量去噪/积分后，将选中的 future patches 打包一次，Step1–9 只推进该稀疏状态；全量 action 始终参与计算。没有被丢弃区域的后续重建，也不需要缓存它们的 velocity。即使配置 velocity_cache=true，这条路径也不是每步对完整背景填充 velocity。
2. **需要预测视频 / capture**：使用联合输出路径；未选 video 坐标由 Step0 velocity 补齐，选中坐标使用当前预测，随后正常积分。该路径的 restore/decode 开销不能当作 action-only 单 chunk 时间。

Step0 不进入 compile/graph；后续 compile 边界是完整 B0–B29 稀疏栈，不是仅 FFN。Graph manager 归模型持有，只有输入签名/后端/权重代际等兼容时才复用；不能保证任意配置修改后都无需 recapture。检查 summary 中 `torch_compile_fallback_error`、`cuda_graph_fallback_error`、`cuda_graph_capture_validation`，不能仅凭配置 true 声称成功编译/replay。

## 4. 拉取和启动

在已有 Qi/LIBERO 容器内运行推理；环境说明见 [4090](4090.md)、[LIBERO](libero.md)。本次发布不打包 Docker 镜像、模型及 dataset stats。使用 FastWAMJoint 训练的权重和对应 stats；普通 FastWAM 权重可加载不等于其训练 attention mask 支持 Joint 路径。

新机器空目录：

```bash
git clone --branch version/asi-k56 git@github.com:Rockylix/Fastwam-joint.git /root/qi
cd /root/qi
git submodule update --init --recursive tests/third_party/LIBERO
```

在配置好的容器终端中，指定自己已有的权重路径（不会重新下载）：

```bash
cd /root/qi
export DIFFSYNTH_MODEL_BASE_PATH=/root/qi/checkpoints
export PYTHONPATH=/root/qi/src
export QI_JOINT_CKPT=/root/qi/checkpoints/Spec-Wam-libero/step_040000.pt
export QI_JOINT_STATS=/root/qi/checkpoints/Spec-Wam-libero/dataset_stats.json
test -f "$QI_JOINT_CKPT"
test -f "$QI_JOINT_STATS"
python tests/libero/eval_libero_single.py \
  task=libero_joint_2cam224_1e-4 ckpt="$QI_JOINT_CKPT" \
  EVALUATION.dataset_stats_path="$QI_JOINT_STATS" \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 \
  EVALUATION.num_trials=1 EVALUATION.num_inference_steps=10 seed=42 \
  EVALUATION.replan_steps=10 EVALUATION.text_cfg_scale=1.0 \
  EVALUATION.expert_cache=false EVALUATION.cuda_graph=false EVALUATION.torch_compile=false \
  EVALUATION.version1.enabled=true EVALUATION.version1.top_block_count=6 \
  EVALUATION.version1.core_token_count=19 EVALUATION.version1.stable_token_count=37 \
  EVALUATION.version1.stable_cv_penalty=1.0 EVALUATION.version1.velocity_cache=true \
  EVALUATION.version1.torch_compile=true EVALUATION.version1.cuda_graph=true \
  EVALUATION.version1.capture.enabled=false EVALUATION.visualize_future_video=false \
  EVALUATION.output_dir=/root/qi/evaluate_results/joint_k56_smoke
```

Dense 对照：同一任务/seed/权重/参数，仅将 `EVALUATION.version1.enabled=false`，保持两个外层 compile/graph=false，并换新输出目录。开启预测视频时，会改变上节的执行路径；不要用视频运行时间比较 action-only 加速。

相同输入、预热交替的单 chunk benchmark：

```bash
python tests/libero/benchmark_fastwam_joint_version1.py \
  --checkpoint "$QI_JOINT_CKPT" --dataset-stats "$QI_JOINT_STATS" \
  --task-suite libero_spatial --task-id 0 --seed 42 \
  --num-inference-steps 10 --top-block-count 6 \
  --core-token-count 19 --stable-token-count 37 --stable-cv-penalty 1.0 \
  --sparse-torch-compile --sparse-cuda-graph --validate-sparse-graph \
  --repetitions 7 --output /root/qi/evaluate_results/joint_k56_timing.json
```

固定输入、预热后的配对测速记录为：Dense median 0.427347 s，K56 median 0.215147 s，P90 0.215572 s，相对 Dense 为 1.986x。该数字只代表单 chunk 性能，不代表闭环成功率；首次编译/capture 耗时必须与稳定 chunk 的 mean/median/P90 分开。

## 5. 本次验证与提交范围

用本机已有 `qi:libero` 镜像，在无网络、无 GPU、只读源码的一次性容器运行：

```bash
python -m pytest --noconftest -c /dev/null -p no:cacheprovider -q \
  tests/test_fastwam_joint_version1.py tests/test_fastwam_step0_profile.py
```

结果：**14 passed，2 skipped**（CUDA Graph 与融合 profile 的 GPU 测试）。这是 CPU contract 检查，不是新的 GPU 正确性/性能验证。

提交包含当前稀疏 controller、整栈编译/Graph 调度、LIBERO 配置及评测/benchmark 参数接线和本文。工作区中另有 INT8 quantize 内核改动、LIBERO 子模块 URL 改动、RoboTwin 本地文件和运行日志；均不属于本次稀疏发布，保持原样不提交。未合并/覆盖远端 main。
