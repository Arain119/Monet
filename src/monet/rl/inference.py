"""Unified Dynamic-Step Incremental Watercolor Inference & Prompt-Aware Tournament."""

from __future__ import annotations

import asyncio
from typing import Any

from monet.prompts.system_prompts import extract_tag, is_finish_action
from monet.renderer import (
    RenderResult,
    SketchRendererPool,
    compose_layered_sketch,
    extract_js_code,
    overlay_coordinate_grid,
)
from monet.rl.backend import PolicyBackend
from monet.rl.episode import (
    CanvasEpisode,
    CanvasStep,
    build_repair_model_input,
    build_step_model_input,
    fast_canvas_score,
    is_duplicate_layer,
)
from monet.verifier import LocalAestheticScorer, TinkerMultimodalVerifier


async def run_canvas_inference(
    gateway: PolicyBackend,
    renderer: SketchRendererPool,
    local_aesthetic: LocalAestheticScorer | None,
    prompt: str,
    *,
    max_steps: int = 8,
    beam_schedule: tuple[int, ...] = (1, 1, 1, 1, 1),
    root_branches: int = 1,
    num_studies: int = 1,
    verifier: TinkerMultimodalVerifier | None = None,
    temperature: float = 0.75,
    canvas_size: tuple[int, int] = (768, 768),
    zero_regression_guard: bool = True,
    self_repair: bool = True,
) -> CanvasEpisode:
    """
    Unified step-agnostic painter inference (autonomous layers + <finish/>).
    - beam_schedule=(1,), num_studies=1: pure single-sample autonomous painting
    - num_studies>1, verifier=<TinkerMultimodalVerifier>: paints independent watercolor studies
      and runs a prompt-grounded symmetric VLM knockout tournament to pick the best study.
    """
    if num_studies > 1:
        studies = await asyncio.gather(
            *[
                run_canvas_inference(
                    gateway=gateway,
                    renderer=renderer,
                    local_aesthetic=local_aesthetic,
                    prompt=prompt,
                    max_steps=max_steps,
                    beam_schedule=beam_schedule,
                    root_branches=root_branches,
                    num_studies=1,
                    verifier=None,
                    temperature=temperature,
                    canvas_size=canvas_size,
                    zero_regression_guard=zero_regression_guard,
                    self_repair=self_repair,
                )
                for _ in range(num_studies)
            ]
        )

        def _study_rank(ep_item: CanvasEpisode) -> tuple[int, float]:
            ok_gate = (
                1
                if (
                    ep_item.final_render is not None
                    and ep_item.final_render.ok
                    and ep_item.final_render.visual_gate_passed
                )
                else 0
            )
            best_s = max(
                (s.local_score for s in ep_item.steps if not s.is_finish),
                default=0.0,
            )
            return (ok_gate, best_s)

        ranked = sorted(studies, key=_study_rank, reverse=True)
        valid_studies = [
            ep_item
            for ep_item in ranked
            if (
                _study_rank(ep_item)[0] == 1
                and ep_item.final_render is not None
                and ep_item.final_render.png_bytes is not None
            )
        ]
        if verifier is not None and len(valid_studies) >= 2:
            champion = valid_studies[0]
            for challenger in valid_studies[1:4]:
                assert champion.final_render is not None and champion.final_render.png_bytes is not None
                assert challenger.final_render is not None and challenger.final_render.png_bytes is not None
                win_champ = await verifier.pairwise_for_prompt(
                    champion.final_render.png_bytes,
                    challenger.final_render.png_bytes,
                    prompt,
                )
                if win_champ < 0.50:
                    champion = challenger
            return champion
        return ranked[0]

    fmt = gateway.formatter
    w, h = canvas_size
    img_toks = 400 if (w == 768 and h == 768) else None

    async def _eval_step_candidates(
        step_idx: int,
        history: list[tuple[str, bytes]],
        js_layers: list[str],
        best_prior: CanvasStep | None,
        beam_n: int,
    ) -> list[CanvasStep]:
        model_in = build_step_model_input(fmt, prompt, history, img_toks=img_toks)
        resp = await gateway.sample_policy(
            prompt=model_in,
            num_samples=beam_n,
            max_tokens=None,
            temperature=temperature,
        )

        async def _eval_one(seq: Any) -> CanvasStep:
            txt = fmt.decode_response_text(seq.tokens)[1]
            lps = list(seq.logprobs) if seq.logprobs is not None else [0.0] * len(seq.tokens)
            thought = extract_tag(txt, "plan") if step_idx == 1 else extract_tag(txt, "observe")
            finish_flag = (step_idx >= 2) and is_finish_action(txt) and not extract_js_code(txt)

            if finish_flag and best_prior is not None:
                return CanvasStep(
                    step_idx=step_idx,
                    prompt_input=model_in,
                    completion_tokens=list(seq.tokens),
                    completion_logprobs=lps,
                    raw_text=txt,
                    is_finish=True,
                    js_layer="",
                    composed_js=best_prior.composed_js,
                    render=best_prior.render,
                    local_score=best_prior.local_score,
                    thought=thought,
                )

            js_layer = extract_js_code(txt)
            if step_idx >= 3 and best_prior is not None and is_duplicate_layer(js_layer, js_layers):
                return CanvasStep(
                    step_idx=step_idx,
                    prompt_input=model_in,
                    completion_tokens=list(seq.tokens),
                    completion_logprobs=lps,
                    raw_text=txt,
                    is_finish=True,
                    js_layer="",
                    composed_js=best_prior.composed_js,
                    render=best_prior.render,
                    local_score=best_prior.local_score,
                    thought=thought,
                )
            if not js_layer:
                return CanvasStep(
                    step_idx=step_idx,
                    prompt_input=model_in,
                    completion_tokens=list(seq.tokens),
                    completion_logprobs=lps,
                    raw_text=txt,
                    is_finish=False,
                    js_layer="",
                    composed_js="",
                    render=RenderResult(ok=False, errors=[f"empty_step_{step_idx}"]),
                    local_score=0.0,
                    thought=thought,
                )

            comp_js = compose_layered_sketch([*js_layers, js_layer], width=w, height=h)
            rres = await renderer.render_sketch(comp_js)
            lscore = fast_canvas_score(
                local_aesthetic, rres, prompt, comp_js, is_underwash=(step_idx == 1)
            )
            return CanvasStep(
                step_idx=step_idx,
                prompt_input=model_in,
                completion_tokens=list(seq.tokens),
                completion_logprobs=lps,
                raw_text=txt,
                is_finish=False,
                js_layer=js_layer,
                composed_js=comp_js,
                render=rres,
                local_score=lscore,
                thought=thought,
            )

        return list(await asyncio.gather(*[_eval_one(s) for s in resp.sequences]))

    async def _repair_failed_step(
        failed: CanvasStep,
        history: list[tuple[str, bytes]],
        js_layers: list[str],
    ) -> CanvasStep | None:
        """Error-guided self-correction: feed actual browser JS error back for 1 in-place repair."""
        err_msg = "; ".join(failed.render.errors[:2]) or "empty or truncated JavaScript block"
        repair_in = build_repair_model_input(
            fmt, prompt, history, failed.raw_text, err_msg, img_toks=img_toks
        )
        resp = await gateway.sample_policy(
            prompt=repair_in,
            num_samples=1,
            max_tokens=None,
            temperature=max(0.45, temperature - 0.20),
        )
        if not resp.sequences:
            return None
        seq = resp.sequences[0]
        txt = fmt.decode_response_text(seq.tokens)[1]
        js_layer = extract_js_code(txt)
        if not js_layer:
            return None
        comp_js = compose_layered_sketch([*js_layers, js_layer], width=w, height=h)
        rres = await renderer.render_sketch(comp_js)
        if not rres.ok or rres.png_bytes is None:
            return None
        lscore = fast_canvas_score(
            local_aesthetic, rres, prompt, comp_js, is_underwash=(failed.step_idx == 1)
        )
        lps = list(seq.logprobs) if seq.logprobs is not None else [0.0] * len(seq.tokens)
        thought = extract_tag(txt, "observe") or failed.thought
        return CanvasStep(
            step_idx=failed.step_idx,
            prompt_input=repair_in,
            completion_tokens=list(seq.tokens),
            completion_logprobs=lps,
            raw_text=txt,
            is_finish=False,
            js_layer=js_layer,
            composed_js=comp_js,
            render=rres,
            local_score=lscore,
            thought=thought,
        )

    def _rank_key(c: CanvasStep, step_idx: int) -> tuple[int, float]:
        valid = 1 if (c.is_finish or (c.render.ok and (step_idx == 1 or c.render.visual_gate_passed))) else 0
        score = c.local_score + (0.002 if c.is_finish else 0.0)
        return (valid, score)

    ep = CanvasEpisode(prompt=prompt, sample_idx=0)
    history: list[tuple[str, bytes]] = []
    js_layers: list[str] = []
    best_score = -1.0
    best_step: CanvasStep | None = None

    beam_1 = beam_schedule[0]
    s1_cands = await _eval_step_candidates(1, [], [], None, beam_1)
    s1_sorted = sorted(s1_cands, key=lambda c: _rank_key(c, 1), reverse=True)
    valid_s1 = [c for c in s1_sorted if c.render.ok and c.render.png_bytes is not None]

    if not valid_s1:
        chosen_1 = s1_sorted[0]
        ep.steps.append(chosen_1)
        ep.best_step_idx = 1
        ep.final_js = chosen_1.composed_js
        ep.final_render = chosen_1.render
        return ep

    k_branches = max(1, min(root_branches, len(valid_s1)))
    if k_branches > 1 and max_steps >= 2:
        beam_2 = beam_schedule[min(1, len(beam_schedule) - 1)]
        branch_s1s = valid_s1[:k_branches]

        async def _expand_branch(s1: CanvasStep) -> tuple[CanvasStep, CanvasStep]:
            assert s1.render.png_bytes is not None
            b_hist = [(s1.raw_text, overlay_coordinate_grid(s1.render.png_bytes))]
            b_layers = [s1.js_layer]
            s2_cands = await _eval_step_candidates(2, b_hist, b_layers, s1, beam_2)
            s2_best = max(s2_cands, key=lambda c: _rank_key(c, 2))
            return s1, s2_best

        branch_pairs = await asyncio.gather(*[_expand_branch(s1) for s1 in branch_s1s])
        win_s1, win_s2 = max(branch_pairs, key=lambda pair: _rank_key(pair[1], 2))

        ep.steps.append(win_s1)
        ep.steps.append(win_s2)
        best_step = win_s1
        best_score = win_s1.local_score
        assert win_s1.render.png_bytes is not None
        js_layers = [win_s1.js_layer]
        history = [(win_s1.raw_text, overlay_coordinate_grid(win_s1.render.png_bytes))]

        if not win_s2.render.ok or win_s2.render.png_bytes is None:
            ep.best_step_idx = best_step.step_idx
            ep.final_js = best_step.composed_js
            ep.final_render = best_step.render
            return ep

        if win_s2.local_score >= best_score or not zero_regression_guard:
            best_score = win_s2.local_score
            best_step = win_s2
        js_layers.append(win_s2.js_layer)
        history.append((win_s2.raw_text, overlay_coordinate_grid(win_s2.render.png_bytes)))
        start_step = 3
    else:
        chosen_1 = valid_s1[0]
        ep.steps.append(chosen_1)
        best_step = chosen_1
        best_score = chosen_1.local_score
        assert chosen_1.render.png_bytes is not None
        js_layers = [chosen_1.js_layer]
        history = [(chosen_1.raw_text, overlay_coordinate_grid(chosen_1.render.png_bytes))]
        start_step = 2

    for step_idx in range(start_step, max_steps + 1):
        beam_n = beam_schedule[min(step_idx - 1, len(beam_schedule) - 1)]
        cands = await _eval_step_candidates(step_idx, history, js_layers, best_step, beam_n)
        chosen = max(cands, key=lambda c: _rank_key(c, step_idx))
        if (
            self_repair
            and not chosen.is_finish
            and (not chosen.render.ok or chosen.render.png_bytes is None)
        ):
            repaired = await _repair_failed_step(chosen, history, js_layers)
            if repaired is not None:
                chosen = repaired
        ep.steps.append(chosen)

        if chosen.is_finish:
            ep.stopped_early = True
            break

        if not chosen.render.ok or chosen.render.png_bytes is None:
            break

        if (
            best_step is None
            or not zero_regression_guard
            or step_idx == 2
            or chosen.local_score >= best_score - 0.04
        ):
            best_score = max(best_score, chosen.local_score) if step_idx >= 3 else chosen.local_score
            best_step = chosen
        elif zero_regression_guard and step_idx >= 3 and chosen.local_score < best_score - 0.12:
            ep.stopped_early = True
            break

        js_layers.append(chosen.js_layer)
        history.append((chosen.raw_text, overlay_coordinate_grid(chosen.render.png_bytes)))

    assert best_step is not None
    ep.best_step_idx = best_step.step_idx
    ep.final_js = best_step.composed_js
    ep.final_render = best_step.render
    return ep
