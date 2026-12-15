"""Shared Canvas Episode data structures, multimodal conversation builders, and datum assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import math

import numpy as np
from tinker import types

from monet.prompts.system_prompts import (
    CANVAS_SYSTEM_PROMPT,
    build_initial_step_prompt,
    build_next_step_prompt,
)
from monet.renderer import RenderResult
from monet.rl.formatting import ImagePart, InklingFormatter, MessagePart, TextPart
from monet.verifier import LocalAestheticScorer, RewardBreakdown


def compute_dr_grpo_advantages(
    scores: list[float],
    min_std: float = 1e-4,
    std_floor: float = 0.05,
    clip_val: float = 2.5,
) -> list[float] | None:
    """Dr.GRPO-style robust group advantage normalization with std floor and clipping."""
    if len(scores) < 2:
        return None
    mean_s = sum(scores) / len(scores)
    var_s = sum((s - mean_s) ** 2 for s in scores) / len(scores)
    std_s = math.sqrt(var_s)
    if std_s < min_std:
        return None
    denom = max(std_s, std_floor)
    return [max(-clip_val, min(clip_val, (s - mean_s) / denom)) for s in scores]


def build_gspo_datum(
    prompt_input: types.ModelInput,
    completion_tokens: list[int],
    completion_logprobs: list[float],
    advantage: float,
    loss_fn: str = "gspo",
    prompt_len_override: int | None = None,
) -> types.Datum:
    """Assemble a shift-by-1 Tinker Datum for GSPO (sequence-level clipped IS) or IS RL loss."""
    assert len(completion_tokens) == len(completion_logprobs) and len(completion_tokens) > 0

    prompt_len = prompt_len_override if prompt_len_override is not None else prompt_input.length
    chunks = list(prompt_input.chunks)
    if len(completion_tokens) > 1:
        chunks.append(types.EncodedTextChunk(tokens=list(completion_tokens[:-1])))
    full_input = types.ModelInput(chunks=chunks)

    pad_len = max(0, prompt_len - 1)
    n_comp = len(completion_tokens)
    target_tokens = [0] * pad_len + list(completion_tokens)
    logprobs = [0.0] * pad_len + [float(lp) for lp in completion_logprobs]
    advantages = [0.0] * pad_len + [float(advantage)] * n_comp

    inputs: dict[str, types.TensorData] = {
        "target_tokens": types.TensorData.from_numpy(np.asarray(target_tokens, dtype=np.int64)),
        "logprobs": types.TensorData.from_numpy(np.asarray(logprobs, dtype=np.float32)),
        "advantages": types.TensorData.from_numpy(np.asarray(advantages, dtype=np.float32)),
    }
    if loss_fn == "gspo":
        seq_mask = [0.0] * pad_len + [1.0] * n_comp
        inputs["sequence_ratio_mask"] = types.TensorData.from_numpy(
            np.asarray(seq_mask, dtype=np.float32)
        )

    return types.Datum(model_input=full_input, loss_fn_inputs=inputs)


def build_sft_datum(
    prompt_input: types.ModelInput,
    completion_tokens: list[int],
    weight: float = 1.0,
) -> types.Datum:
    """Assemble a shift-by-1 cross-entropy SFT Datum supporting multimodal ImageChunk prompts."""
    assert len(completion_tokens) > 0
    prompt_len = prompt_input.length
    chunks = list(prompt_input.chunks)
    if len(completion_tokens) > 1:
        chunks.append(types.EncodedTextChunk(tokens=list(completion_tokens[:-1])))
    full_input = types.ModelInput(chunks=chunks)

    pad_len = max(0, prompt_len - 1)
    target_tokens = [0] * pad_len + list(completion_tokens)
    weights = [0.0] * pad_len + [float(weight)] * len(completion_tokens)
    return types.Datum(
        model_input=full_input,
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.asarray(target_tokens, dtype=np.int64)),
            "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
        },
    )


def build_step_messages(
    prompt: str,
    history: list[tuple[str, bytes]],
    *,
    img_toks: int | None = 400,
) -> list[tuple[str, list[MessagePart]]]:
    """Single source of truth for assembling Monet's multimodal canvas conversation."""
    messages: list[tuple[str, list[MessagePart]]] = [
        ("system", [TextPart(CANVAS_SYSTEM_PROMPT)]),
        ("user", [TextPart(build_initial_step_prompt(prompt))]),
    ]
    for asst_text, grid_png in history:
        messages.append(("assistant", [TextPart(asst_text)]))
        messages.append(
            (
                "user",
                [
                    ImagePart(data=grid_png, format="png", expected_tokens=img_toks),
                    TextPart(build_next_step_prompt(prompt)),
                ],
            )
        )
    return messages


def build_step_model_input(
    fmt: InklingFormatter,
    prompt: str,
    history: list[tuple[str, bytes]],
    *,
    img_toks: int | None = 400,
) -> types.ModelInput:
    """Build the step-agnostic multimodal ModelInput from prior `(assistant_text, grid_png)` layers."""
    messages = build_step_messages(prompt, history, img_toks=img_toks)
    return fmt.build_model_input(
        messages=messages,
        add_generation_prompt=True,
        allow_thinking=False,
    )


def build_repair_model_input(
    fmt: InklingFormatter,
    prompt: str,
    history: list[tuple[str, bytes]],
    failed_text: str,
    err_msg: str,
    *,
    img_toks: int | None = 400,
) -> types.ModelInput:
    """Build the unified error-guided self-correction conversation state."""
    messages = build_step_messages(prompt, history, img_toks=img_toks)
    messages.append(("assistant", [TextPart(failed_text[:2800])]))
    messages.append(
        (
            "user",
            [
                TextPart(
                    f"Your latest JavaScript layer failed to render with error: `{err_msg}`.\n"
                    "Fix the syntax/runtime error and output a clean, complete ` ```javascript ... ``` ` block for this layer."
                )
            ],
        )
    )
    return fmt.build_model_input(
        messages=messages,
        add_generation_prompt=True,
        allow_thinking=False,
    )


def build_trajectory_sft_datums(
    fmt: InklingFormatter,
    prompt: str,
    texts: list[str],
    grids: list[bytes],
    finish_reply: str | None = None,
    *,
    weight: float = 1.0,
    img_toks: int | None = 400,
) -> list[types.Datum]:
    """Convert one verified multi-pass trajectory (plus optional <finish/> turn) into SFT Datums."""
    end_toks = [fmt.stop_token_id]
    datums: list[types.Datum] = []
    hist: list[tuple[str, bytes]] = []
    for step_text, grid_png in zip(texts, grids, strict=True):
        m_in = build_step_model_input(fmt, prompt, hist, img_toks=img_toks)
        datums.append(build_sft_datum(m_in, fmt.encode_text(step_text) + end_toks, weight=weight))
        hist = [*hist, (step_text, grid_png)]
    if finish_reply is not None:
        m_fin = build_step_model_input(fmt, prompt, hist, img_toks=img_toks)
        datums.append(build_sft_datum(m_fin, fmt.encode_text(finish_reply) + end_toks, weight=weight))
    return datums


@dataclass
class CanvasStep:
    step_idx: int
    prompt_input: types.ModelInput
    completion_tokens: list[int]
    completion_logprobs: list[float]
    raw_text: str
    is_finish: bool
    js_layer: str
    composed_js: str
    render: RenderResult
    local_score: float
    thought: str = ""


@dataclass
class CanvasEpisode:
    prompt: str
    sample_idx: int
    steps: list[CanvasStep] = field(default_factory=list)
    final_reward: RewardBreakdown | None = None
    best_step_idx: int = 1
    final_js: str = ""
    final_render: RenderResult | None = None
    stopped_early: bool = False

    def step_returns(self) -> list[float]:
        """
        Uniform step-agnostic credit assignment across all turns:
        - Successful paint layer: 0.25 * (s_t - prev_s) + 0.75 * R_final
        - Failed or duplicate-copy layer: -0.30
        - <finish/> turn: R_final
        """
        r_final = self.final_reward.total if self.final_reward is not None else 0.0
        returns: list[float] = []
        prev_s = 0.0
        for st in self.steps:
            if st.is_finish:
                returns.append(r_final)
            elif not st.render.ok:
                returns.append(-0.30)
            else:
                returns.append(0.25 * (st.local_score - prev_s) + 0.75 * r_final)
                prev_s = st.local_score
        return returns


def is_duplicate_layer(new_js: str, prior_layers: list[str], threshold: float = 0.85) -> bool:
    """Detect degenerate autoregressive copy-loops where a new layer repeats a prior layer."""
    if not new_js or not prior_layers:
        return False
    norm_new = "".join(new_js.split())
    if len(norm_new) < 40:
        return False
    for prev in prior_layers:
        norm_prev = "".join(prev.split())
        if not norm_prev:
            continue
        if SequenceMatcher(None, norm_prev, norm_new).ratio() >= threshold:
            return True
    return False


def fast_canvas_score(
    local_aesthetic: LocalAestheticScorer | None,
    render: RenderResult,
    prompt: str,
    composed_js: str,
    *,
    is_underwash: bool = False,
) -> float:
    """Fast (~50ms) local aesthetic score for intermediate canvas states."""
    if not render.ok or render.png_bytes is None:
        return 0.0
    if not render.uses_brush:
        return 0.02
    if not is_underwash and not render.visual_gate_passed:
        return 0.03
    if is_underwash and (render.non_bg_ratio < 0.05 or render.color_std < 3.0):
        return 0.05
    if local_aesthetic is None:
        return 0.50 if render.visual_gate_passed else 0.10
    detailed = local_aesthetic.score_detailed(
        png_bytes=render.png_bytes,
        prompt=prompt,
        js_code=composed_js,
        brush_methods=render.brush_methods,
    )
    return float(detailed.total) if detailed is not None else 0.10
