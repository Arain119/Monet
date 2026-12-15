"""Unit tests for free-tier guardrails, continuous verifier math, GRPO datum assembly, and ReferencePool."""

from __future__ import annotations

from pathlib import Path

import pytest
from tinker import types

from monet.config import DEFAULT_FREE_MODEL, GRPOConfig, assert_free_tier_model
from monet.prompts import extract_tag, is_finish_action
from monet.renderer import compose_layered_sketch, extract_js_code
from monet.rl import build_gspo_datum, compute_dr_grpo_advantages
from monet.verifier import (
    ReferencePool,
    logprobs_to_expected_score,
    pairwise_logprobs_to_win_prob,
)


def test_free_tier_guardrail_blocks_paid_models() -> None:
    assert_free_tier_model(DEFAULT_FREE_MODEL, strict=True)
    with pytest.raises(ValueError, match="Free-tier guardrail"):
        GRPOConfig(base_model="thinkingmachines/Inkling-2-Mini", strict_free_tier=True)
    with pytest.raises(ValueError, match="Free-tier guardrail"):
        GRPOConfig(verifier_model="Qwen/Qwen3-32B", strict_free_tier=True)


def test_continuous_confidence_scoring() -> None:
    # Confident '5' -> close to 1.0
    s_high = logprobs_to_expected_score({"1": -10.0, "2": -10.0, "3": -10.0, "4": -3.0, "5": -0.05})
    # Confident '1' -> close to 0.0
    s_low = logprobs_to_expected_score({"1": -0.05, "2": -3.0, "3": -10.0, "4": -10.0, "5": -10.0})
    # Uniform -> exactly 0.5
    s_mid = logprobs_to_expected_score({"1": -1.0, "2": -1.0, "3": -1.0, "4": -1.0, "5": -1.0})
    assert s_high > 0.95
    assert s_low < 0.05
    assert abs(s_mid - 0.5) < 1e-6

    assert pairwise_logprobs_to_win_prob(-0.1, -2.5) > 0.9
    assert abs(pairwise_logprobs_to_win_prob(-1.0, -1.0) - 0.5) < 1e-6
    assert pairwise_logprobs_to_win_prob(-2.5, -0.1) < 0.1


def test_dr_grpo_advantages_and_zero_variance_skip() -> None:
    assert compute_dr_grpo_advantages([0.5, 0.5, 0.5, 0.5]) is None
    adv = compute_dr_grpo_advantages([0.1, 0.4, 0.7, 0.8])
    assert adv is not None
    assert abs(sum(adv)) < 1e-5
    assert adv[0] < adv[1] < adv[2] < adv[3]


def test_build_gspo_datum_alignment() -> None:
    prompt_input = types.ModelInput.from_ints([10, 11, 12, 13, 14])
    comp_tokens = [20, 21, 22]
    comp_lps = [-0.5, -0.3, -0.2]
    datum = build_gspo_datum(prompt_input, comp_tokens, comp_lps, advantage=1.25)

    # Shift-by-1: model_input length = 5 + 3 - 1 = 7
    assert datum.model_input.length == 7
    tgt = datum.loss_fn_inputs["target_tokens"].tolist()
    lps = datum.loss_fn_inputs["logprobs"].tolist()
    adv = datum.loss_fn_inputs["advantages"].tolist()
    mask = datum.loss_fn_inputs["sequence_ratio_mask"].tolist()
    assert len(tgt) == len(lps) == len(adv) == len(mask) == 7
    assert tgt == [0, 0, 0, 0, 20, 21, 22]
    assert adv[:4] == [0.0, 0.0, 0.0, 0.0]
    assert all(abs(x - 1.25) < 1e-5 for x in adv[4:])
    assert mask[:4] == [0.0, 0.0, 0.0, 0.0]
    assert mask[4:] == [1.0, 1.0, 1.0]


def test_dynamic_canvas_protocol_and_composition() -> None:
    assert is_finish_action("<observe>Done and luminous.</observe>\n<finish/>")
    assert not is_finish_action("<observe>Needs darks.</observe>\n```js\nbrush.fill('#111', 50);\n```")
    assert extract_tag("<plan>Warm sunrise wash.</plan>", "plan") == "Warm sunrise wash."

    # Recover unclosed fenced JS and compose multi-pass sketch with state reset
    raw = "<observe>Adding stem</observe>\n```javascript\nbrush.set('HB', '#333', 0.8);\nbrush.spline([[0,0],[10,50]], 0.5);"
    js = extract_js_code(raw)
    assert "brush.spline" in js
    composed = compose_layered_sketch(["brush.fill('#eee', 40); brush.polygon([[0,0],[10,0],[10,10]]);", js])
    assert "function setup()" in composed
    assert "brush.noFill();" in composed
    assert "brush.noStroke(); return __origFill" in composed
    assert "brush.spline" in composed


def test_reference_pool_crud_and_sampling(tmp_path: Path) -> None:
    pool = ReferencePool(tmp_path / "ref_pool", seed=7)
    pool.add_image("a", b"png_a", tier="love", prompt="hibiscus")
    pool.add_image("b", b"png_b", tier="love", prompt="lemons")
    pool.add_image("c", b"png_c", tier="nope", prompt="broken")
    assert pool.stats() == {"love": 2, "okay": 0, "nope": 1, "total": 3}

    sampled = pool.sample_references(k=2)
    assert len(sampled) == 2
    assert all(r.tier == "love" for r in sampled)


def test_local_aesthetic_preset_pure_visual() -> None:
    from monet.config import VerifierConfig
    from monet.prompts import build_initial_step_prompt, build_next_step_prompt

    cfg = VerifierConfig()
    cfg.apply_local_aesthetic_preset()
    assert cfg.use_local_aesthetic is True
    assert cfg.w_criteria >= 0.45
    assert cfg.w_local_aesthetic >= 0.35
    assert cfg.w_pairwise <= 0.15
    assert not hasattr(cfg, "w_length")
    assert abs((cfg.w_gate + cfg.w_local_aesthetic + cfg.w_criteria + cfg.w_pairwise) - 1.0) < 1e-6

    cfg_fast = VerifierConfig()
    cfg_fast.apply_local_aesthetic_preset(fast_train=True)
    assert cfg_fast.w_criteria >= 0.50
    assert abs((cfg_fast.w_gate + cfg_fast.w_local_aesthetic + cfg_fast.w_criteria + cfg_fast.w_pairwise) - 1.0) < 1e-6

    # Verify step-agnostic prompts contain no hardcoded step ceilings or line counts
    p_init = build_initial_step_prompt("A red poppy in watercolor")
    p_next = build_next_step_prompt("A red poppy in watercolor")
    assert "of up to" not in p_init and "of up to" not in p_next
    assert "lines" not in p_init and "lines" not in p_next
    assert "<finish/>" in p_next


def test_policy_backend_protocol_and_episode_helpers():
    from monet.rl import PolicyBackend, TinkerGateway, build_step_messages, is_duplicate_layer

    gw = TinkerGateway(GRPOConfig())
    assert isinstance(gw, PolicyBackend)

    layer_a = "brush.noStroke(); brush.fill('#384457', 180); brush.polygon([[-440, -300], [-150, -150], [-150, 200], [-440, 300]]);"
    layer_dup = "brush.noStroke(); brush.fill('#384457', 185); brush.polygon([[-440, -300], [-150, -150], [-150, 200], [-440, 300]]);"
    layer_new = "brush.fill('#f5be5b', 200); brush.polygon([[-120, 40], [-90, 40], [-90, 120], [-120, 120]]);"
    assert is_duplicate_layer(layer_dup, [layer_a]) is True
    assert is_duplicate_layer(layer_new, [layer_a]) is False

    msgs = build_step_messages("A misty lake", [("layer1 text", b"png_bytes")])
    assert [role for role, _ in msgs] == ["system", "user", "assistant", "user"]

