"""Token-wise cache (ToCa) adaptation for FastWAMJoint future-video tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ToCaStats:
    dense_forwards: int
    cached_forwards: int
    dense_rows: int
    recomputed_rows: int


class FastWAMJointToCaController:
    """D/C alternating ToCa; L0/action stay live and only future rows are reused."""

    def __init__(
        self,
        mot,
        *,
        num_steps: int,
        dense_steps: tuple[int, ...] | list[int] | None = None,
        forced_activation_cycle: int = 3,
        force_final_dense: bool = True,
        fresh_ratio: float = 0.25,
        layer_slope: float = 0.5,
        age_weight: float = 0.25,
    ) -> None:
        if num_steps < 2 or forced_activation_cycle < 2 or not 0.0 < fresh_ratio <= 1.0:
            raise ValueError("ToCa requires at least two steps and 0 < fresh_ratio <= 1")
        self.mot = mot
        self.num_steps = int(num_steps)
        if dense_steps is None:
            dense_steps = tuple(range(0, self.num_steps, int(forced_activation_cycle)))
        self.dense_steps = tuple(sorted(set(int(step) for step in dense_steps)))
        if not self.dense_steps or self.dense_steps[0] != 0:
            raise ValueError("ToCa dense_steps must include step 0")
        if any(step < 0 or step >= self.num_steps for step in self.dense_steps):
            raise ValueError("ToCa dense_steps are outside the denoise schedule")
        self.forced_activation_cycle = int(forced_activation_cycle)
        self.force_final_dense = bool(force_final_dense)
        self.fresh_ratio = float(fresh_ratio)
        self.layer_slope = float(layer_slope)
        self.age_weight = float(age_weight)
        self.step: int | None = None
        self.video_tokens_per_frame: int | None = None
        self.future_positions: torch.Tensor | None = None
        self.residual_cache: dict[int, torch.Tensor] = {}
        self.score_cache: dict[int, torch.Tensor] = {}
        self.age_cache: dict[int, torch.Tensor] = {}
        self._layer_inputs: dict[int, torch.Tensor] = {}
        self._dense_forwards = 0
        self._cached_forwards = 0
        self._dense_rows = 0
        self._recomputed_rows = 0

    def __enter__(self):
        if getattr(self.mot, "toca_controller", None) is not None:
            raise RuntimeError("MoT already has an active ToCa controller")
        if getattr(self.mot, "version1_sparse_controller", None) is not None:
            raise RuntimeError("ToCa and Version1 are mutually exclusive")
        self.mot.toca_controller = self
        return self

    def __exit__(self, exc_type, exc, tb):
        self.mot.toca_controller = None
        self.step = None

    def prepare_forward(self, *, step_index: int | None, video_meta: dict) -> None:
        if step_index is None:
            raise ValueError("ToCa requires an explicit denoise step index")
        self.step = int(step_index)
        tokens_per_frame = int(video_meta["tokens_per_frame"])
        grid = tuple(int(v) for v in video_meta["grid_size"])
        if grid[0] != 3 or tokens_per_frame * grid[0] != 294:
            raise ValueError(f"ToCa expects the FastWAM video layout (3,7,14), got {grid}")
        self.video_tokens_per_frame = tokens_per_frame

    def is_dense_step(self) -> bool:
        if self.step is None:
            raise RuntimeError("ToCa has no active denoise step")
        return self.step in self.dense_steps or (
            self.force_final_dense and self.step == self.num_steps - 1
        )

    def _ensure_layout(self, video: torch.Tensor) -> None:
        if self.video_tokens_per_frame is None:
            raise RuntimeError("ToCa video metadata was not prepared")
        if video.shape[1] != 3 * self.video_tokens_per_frame:
            raise ValueError(f"Unexpected ToCa video sequence {video.shape}")
        if self.future_positions is None:
            self.future_positions = torch.arange(
                self.video_tokens_per_frame,
                video.shape[1],
                device=video.device,
                dtype=torch.long,
            )

    def begin_dense_layer(self, layer: int, tokens: dict[str, torch.Tensor]) -> None:
        self._ensure_layout(tokens["video"])
        self._layer_inputs[int(layer)] = tokens["video"].detach()

    @staticmethod
    def _incoming_score(
        q: torch.Tensor,
        k: torch.Tensor,
        mask: torch.Tensor,
        *,
        num_heads: int,
        future_global: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq, width = q.shape
        head_dim = width // num_heads
        qh = q.view(batch, seq, num_heads, head_dim).transpose(1, 2).float()
        kh = k.view(batch, seq, num_heads, head_dim).transpose(1, 2).float()
        logits = torch.matmul(qh, kh.transpose(-1, -2)) * (head_dim ** -0.5)
        logits = logits.masked_fill(~mask[None, None], -torch.inf)
        probs = logits.softmax(dim=-1)
        return probs.index_select(-1, future_global).mean(dim=(0, 1, 2)).detach()

    def observe_dense_qk(
        self,
        layer: int,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        num_heads: int,
        video_seq_len: int,
    ) -> None:
        if self.future_positions is None:
            raise RuntimeError("ToCa future layout is unavailable")
        if video_seq_len != 294:
            raise ValueError("ToCa expects 294 video tokens")
        self.score_cache[int(layer)] = self._incoming_score(
            q_cat, k_cat, attention_mask,
            num_heads=num_heads,
            future_global=self.future_positions,
        )

    def finish_dense_layer(self, layer: int, tokens: dict[str, torch.Tensor]) -> None:
        future = self.future_positions
        if future is None:
            raise RuntimeError("ToCa future layout is unavailable")
        before = self._layer_inputs.pop(int(layer))
        self.residual_cache[int(layer)] = (
            tokens["video"] - before
        ).index_select(1, future).detach().clone()
        self.age_cache[int(layer)] = torch.zeros(len(future), device=future.device)

    def finish_dense_forward(self, total_rows: int) -> None:
        self._dense_forwards += 1
        self._dense_rows += int(total_rows) * self.mot.num_layers

    def fresh_count(self, layer: int) -> int:
        future_count = len(self.future_positions)
        rho = self.fresh_ratio * (
            1.0 + self.layer_slope
            - 2.0 * self.layer_slope * layer / max(self.mot.num_layers - 1, 1)
        )
        return max(1, min(future_count, int(rho * future_count)))

    def select_video_rows(self, layer: int) -> torch.Tensor:
        if self.future_positions is None or self.video_tokens_per_frame is None:
            raise RuntimeError("ToCa layout is unavailable")
        score = self.score_cache[int(layer)].float()
        age = self.age_cache[int(layer)]
        importance = torch.nn.functional.normalize(score, dim=0) + self.age_weight * age / 2.0
        relative = importance.argsort(descending=True, stable=True)[: self.fresh_count(layer)]
        next_age = age + 1
        next_age.index_fill_(0, relative, 0)
        self.age_cache[int(layer)] = next_age
        l0 = torch.arange(self.video_tokens_per_frame, device=relative.device)
        return torch.cat((l0, self.future_positions.index_select(0, relative))).sort().values

    @staticmethod
    def _slice_sequence(value: torch.Tensor, indices: torch.Tensor, full_length: int) -> torch.Tensor:
        if value.ndim >= 2 and value.shape[1] == full_length:
            return value.index_select(1, indices)
        return value

    def forward_cached(self, mot, embeds_all, attention_mask, freqs_all, context_all, t_mod_all):
        tokens = {name: value for name, value in embeds_all.items()}
        self._ensure_layout(tokens["video"])
        video_len = tokens["video"].shape[1]
        action_len = tokens["action"].shape[1]
        for layer in range(mot.num_layers):
            video_rows = self.select_video_rows(layer)
            selected_global = torch.cat((video_rows, torch.arange(action_len, device=video_rows.device) + video_len))
            q_chunks, k_chunks, v_chunks, cache = [], [], [], {}
            for name in mot.expert_order:
                expert = mot.mixtures[name]
                block = expert.blocks[layer]
                x = tokens[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]
                rows = video_rows if name == "video" else torch.arange(x.shape[1], device=x.device)
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mot._split_modulation(block, t_mod)
                attn_input = mot._slice_modulation_input(block.norm1(x), shift_msa, scale_msa)
                sa = block.self_attn
                q = sa.norm_q(sa.q(attn_input.index_select(1, rows)))
                k = sa.norm_k(sa.k(attn_input))
                v = sa.v(attn_input)
                q = mot._rope_selected(q, freqs.index_select(0, rows), block.num_heads)
                k = mot._rope_selected(k, freqs, block.num_heads)
                q_chunks.append(q); k_chunks.append(k); v_chunks.append(v)
                cache[name] = (block, x, rows, gate_msa, shift_mlp, scale_mlp, gate_mlp)
            mixed = mot._mixed_attention(
                torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), torch.cat(v_chunks, dim=1),
                attention_mask.index_select(0, selected_global),
            )
            start = 0
            for name, q in zip(mot.expert_order, q_chunks):
                block, x, rows, gate_msa, shift_mlp, scale_mlp, gate_mlp = cache[name]
                count = q.shape[1]
                gate_msa_s = self._slice_sequence(gate_msa, rows, x.shape[1])
                shift_mlp_s = self._slice_sequence(shift_mlp, rows, x.shape[1])
                scale_mlp_s = self._slice_sequence(scale_mlp, rows, x.shape[1])
                gate_mlp_s = self._slice_sequence(gate_mlp, rows, x.shape[1])
                payload = context_all.get(name)
                if payload is not None and payload.get("mask") is not None:
                    payload = dict(payload)
                    payload["mask"] = self._slice_sequence(payload["mask"], rows, x.shape[1])
                updated = mot._apply_expert_post_block(
                    block, x.index_select(1, rows), mixed[:, start:start + count], gate_msa_s,
                    shift_mlp_s, scale_mlp_s, gate_mlp_s, payload,
                )
                start += count
                if name == "video":
                    output = x + torch.zeros_like(x)
                    future = self.future_positions
                    output[:, future] = x[:, future] + self.residual_cache[layer]
                    output.index_copy_(1, rows, updated)
                    tokens[name] = output
                else:
                    tokens[name] = updated
            self._recomputed_rows += int(len(video_rows) + action_len)
        self._cached_forwards += 1
        return tokens

    def stats(self) -> ToCaStats:
        return ToCaStats(self._dense_forwards, self._cached_forwards, self._dense_rows, self._recomputed_rows)
