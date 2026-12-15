"""Unified Dynamic-Step Incremental GSPO RLVR Trainer for Monet."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from tinker import types

from monet.config import MonetConfig
from monet.prompts.dataset import PromptDataset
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
    build_gspo_datum,
    build_repair_model_input,
    build_sft_datum,
    build_step_messages,
    build_step_model_input,
    build_trajectory_sft_datums,
    compute_dr_grpo_advantages,
    fast_canvas_score,
    is_duplicate_layer,
)
from monet.rl.inference import run_canvas_inference
from monet.rl.tinker_client import TinkerGateway
from monet.verifier import (
    LocalAestheticScorer,
    ReferencePool,
    RewardBreakdown,
    RewardPipeline,
    TinkerMultimodalVerifier,
)

logger = logging.getLogger(__name__)
console = Console()

__all__ = [
    "CanvasEpisode",
    "CanvasStep",
    "MonetTrainer",
    "build_gspo_datum",
    "build_repair_model_input",
    "build_sft_datum",
    "build_step_messages",
    "build_step_model_input",
    "build_trajectory_sft_datums",
    "compute_dr_grpo_advantages",
    "run_canvas_inference",
]


class MonetTrainer:
    """Unified Dynamic-Step Incremental RLVR Trainer using GSPO + Step-Level Credit."""

    def __init__(
        self,
        config: MonetConfig,
        run_name: str | None = None,
        resume_run_dir: Path | None = None,
        init_checkpoint: str | None = None,
        loss_fn: str = "gspo",
        max_steps: int = 5,
        backend: PolicyBackend | None = None,
    ) -> None:
        self.config = config
        self.init_checkpoint = init_checkpoint
        self.loss_fn = loss_fn
        self.max_steps = max_steps
        if resume_run_dir is not None:
            self.run_dir = resume_run_dir
            self.run_name = resume_run_dir.name
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_name = run_name or f"monet_rlvr_{ts}"
            self.run_dir = config.runs_dir / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.state_path = self.run_dir / "checkpoint_state.json"

        self.dataset = PromptDataset(seed=config.grpo.seed)
        self.reference_pool = ReferencePool(config.reference_pool_dir, seed=config.grpo.seed)
        self.gateway: PolicyBackend = backend if backend is not None else TinkerGateway(config.grpo)
        self.local_aesthetic = LocalAestheticScorer(
            device=config.verifier.local_aesthetic_device,
            reference_images_dir=config.reference_pool_dir / "images",
        )
        self.verifier = TinkerMultimodalVerifier(self.gateway, config.verifier)
        self.reward_pipeline = RewardPipeline(
            verifier=self.verifier,
            reference_pool=self.reference_pool,
            config=config.verifier,
            local_aesthetic=self.local_aesthetic,
        )
        self.renderer = SketchRendererPool(config.renderer, project_root=config.project_root)

    async def _rollout_group(self, prompt: str) -> list[CanvasEpisode]:
        g_cfg = self.config.grpo
        w, h = self.config.renderer.canvas_width, self.config.renderer.canvas_height
        img_toks = 400 if (w == 768 and h == 768) else None
        fmt = self.gateway.formatter

        s1_input = build_step_model_input(fmt, prompt, [], img_toks=img_toks)
        s1_resp = await self.gateway.sample_policy(
            prompt=s1_input,
            num_samples=g_cfg.group_size,
            max_tokens=None,
            temperature=g_cfg.temperature,
            top_p=g_cfg.top_p,
        )

        async def _finish_episode(idx: int, seq1: Any) -> CanvasEpisode:
            ep = CanvasEpisode(prompt=prompt, sample_idx=idx)
            history: list[tuple[str, bytes]] = []
            js_layers: list[str] = []

            txt1 = fmt.decode_response_text(seq1.tokens)[1]
            js1 = extract_js_code(txt1)
            comp1 = compose_layered_sketch([js1], width=w, height=h) if js1 else ""
            r1 = await self.renderer.render_sketch(comp1) if comp1 else RenderResult(ok=False, errors=["empty_s1"])
            l1_score = fast_canvas_score(self.local_aesthetic, r1, prompt, comp1, is_underwash=True)
            lps1 = list(seq1.logprobs) if seq1.logprobs is not None else [0.0] * len(seq1.tokens)
            st1 = CanvasStep(
                1, s1_input, list(seq1.tokens), lps1, txt1, False, js1, comp1, r1, l1_score, extract_tag(txt1, "plan")
            )
            ep.steps.append(st1)
            ep.final_js = comp1
            ep.final_render = r1
            ep.best_step_idx = 1

            if not r1.ok or r1.png_bytes is None:
                ep.final_reward = RewardBreakdown(total=0.0, gate_passed=False, reason="step1_failed")
                return ep

            js_layers.append(js1)
            history.append((txt1, overlay_coordinate_grid(r1.png_bytes)))

            for step_idx in range(2, self.max_steps + 1):
                m_in = build_step_model_input(fmt, prompt, history, img_toks=img_toks)
                resp = await self.gateway.sample_policy(
                    prompt=m_in,
                    num_samples=1,
                    max_tokens=None,
                    temperature=g_cfg.temperature,
                    top_p=g_cfg.top_p,
                )
                seq = resp.sequences[0]
                txt = fmt.decode_response_text(seq.tokens)[1]
                lps = list(seq.logprobs) if seq.logprobs is not None else [0.0] * len(seq.tokens)
                thought = extract_tag(txt, "observe")
                js_layer = extract_js_code(txt)

                if is_finish_action(txt) and not js_layer:
                    ep.steps.append(
                        CanvasStep(
                            step_idx, m_in, list(seq.tokens), lps, txt, True, "",
                            ep.final_js, ep.final_render, ep.steps[-1].local_score, thought,
                        )
                    )
                    ep.stopped_early = True
                    break

                if step_idx >= 3 and is_duplicate_layer(js_layer, js_layers):
                    ep.steps.append(
                        CanvasStep(
                            step_idx, m_in, list(seq.tokens), lps, txt, False, "",
                            ep.final_js, RenderResult(ok=False, errors=["duplicate_layer_copy_loop"]),
                            0.0, thought,
                        )
                    )
                    ep.stopped_early = True
                    break

                comp_js = compose_layered_sketch([*js_layers, js_layer], width=w, height=h) if js_layer else ""
                rres = (
                    await self.renderer.render_sketch(comp_js)
                    if comp_js
                    else RenderResult(ok=False, errors=[f"empty_s{step_idx}"])
                )
                lscore = fast_canvas_score(self.local_aesthetic, rres, prompt, comp_js, is_underwash=False)
                st = CanvasStep(
                    step_idx, m_in, list(seq.tokens), lps, txt, False, js_layer, comp_js, rres, lscore, thought
                )
                ep.steps.append(st)

                if not rres.ok or rres.png_bytes is None:
                    err_msg = "; ".join(rres.errors[:2]) or "empty or invalid JavaScript block"
                    repair_in = build_repair_model_input(
                        fmt, prompt, history, txt, err_msg, img_toks=img_toks
                    )
                    rep_resp = await self.gateway.sample_policy(
                        prompt=repair_in,
                        num_samples=1,
                        max_tokens=None,
                        temperature=g_cfg.temperature,
                        top_p=g_cfg.top_p,
                    )
                    rep_seq = rep_resp.sequences[0]
                    rep_txt = fmt.decode_response_text(rep_seq.tokens)[1]
                    rep_lps = list(rep_seq.logprobs) if rep_seq.logprobs is not None else [0.0] * len(rep_seq.tokens)
                    rep_js = extract_js_code(rep_txt)
                    rep_comp = compose_layered_sketch([*js_layers, rep_js], width=w, height=h) if rep_js else ""
                    rep_res = (
                        await self.renderer.render_sketch(rep_comp)
                        if rep_comp
                        else RenderResult(ok=False, errors=[f"empty_repair_s{step_idx}"])
                    )
                    rep_score = fast_canvas_score(
                        self.local_aesthetic, rep_res, prompt, rep_comp, is_underwash=False
                    )
                    ep.steps.append(
                        CanvasStep(
                            step_idx, repair_in, list(rep_seq.tokens), rep_lps, rep_txt, False,
                            rep_js, rep_comp, rep_res, rep_score, extract_tag(rep_txt, "observe") or thought,
                        )
                    )
                    if not rep_res.ok or rep_res.png_bytes is None:
                        ep.final_js = rep_comp or comp_js
                        ep.final_render = rep_res
                        ep.final_reward = RewardBreakdown(
                            total=0.0, gate_passed=False, reason=f"step{step_idx}_failed"
                        )
                        return ep
                    js_layer, comp_js, rres, txt = rep_js, rep_comp, rep_res, rep_txt

                js_layers.append(js_layer)
                ep.final_js = comp_js
                ep.final_render = rres
                ep.best_step_idx = step_idx
                history.append((txt, overlay_coordinate_grid(rres.png_bytes)))

            assert ep.final_render is not None
            ep.final_reward = await self.reward_pipeline.score_single_render(
                prompt=prompt,
                js_code=ep.final_js,
                render_result=ep.final_render,
            )
            return ep

        return list(
            await asyncio.gather(
                *[_finish_episode(i, seq) for i, seq in enumerate(s1_resp.sequences)]
            )
        )

    def _save_step_artifacts(self, step: int, groups: list[list[CanvasEpisode]]) -> None:
        step_dir = self.run_dir / f"step_{step:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for g_idx, eps in enumerate(groups):
            for ep in eps:
                stem = f"g{g_idx}_s{ep.sample_idx}"
                for st in ep.steps:
                    if not st.is_finish and st.render.png_bytes is not None:
                        (step_dir / f"{stem}_p{st.step_idx}.png").write_bytes(st.render.png_bytes)
                png_name = None
                if ep.final_render is not None and ep.final_render.png_bytes is not None:
                    png_name = f"{stem}.png"
                    (step_dir / png_name).write_bytes(ep.final_render.png_bytes)
                if ep.final_js:
                    (step_dir / f"{stem}.js").write_text(ep.final_js, encoding="utf-8")
                items.append(
                    {
                        "id": f"step_{step:04d}_{stem}",
                        "step": step,
                        "prompt": ep.prompt,
                        "png": png_name,
                        "js": f"{stem}.js" if ep.final_js else None,
                        "num_passes": sum(1 for s in ep.steps if not s.is_finish),
                        "stopped_early": ep.stopped_early,
                        "pass_scores": [round(s.local_score, 4) for s in ep.steps if not s.is_finish],
                        "thoughts": [s.thought for s in ep.steps if s.thought],
                        "reward": ep.final_reward.to_dict() if ep.final_reward else {},
                    }
                )
        (step_dir / "samples.json").write_text(
            json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    async def train(self) -> dict[str, Any]:
        g_cfg = self.config.grpo
        start_step = 1
        load_state_path = self.init_checkpoint
        resume_opt = False
        if self.state_path.exists():
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            start_step = int(saved.get("last_step", 0)) + 1
            if not load_state_path:
                load_state_path = saved.get("checkpoint_path") or saved.get("state_path")
                resume_opt = True

        console.print(
            f"[bold cyan]Monet RLVR Training[/bold cyan] | run=[bold]{self.run_name}[/bold] | "
            f"loss=[magenta]{self.loss_fn}[/magenta] | max_passes={self.max_steps} | "
            f"steps={start_step}..{g_cfg.steps} | batch={g_cfg.batch_size} | group={g_cfg.group_size}"
        )
        if load_state_path:
            console.print(f"Init state: [yellow]{load_state_path}[/yellow] (resume_opt={resume_opt})")

        (self.run_dir / "config.json").write_text(
            self.config.model_dump_json(indent=2), encoding="utf-8"
        )
        await self.gateway.initialize(
            create_training_client=True,
            init_state_path=load_state_path,
            resume_optimizer=resume_opt,
        )
        await self.renderer.start()

        history: list[dict[str, Any]] = []
        try:
            for step in range(start_step, g_cfg.steps + 1):
                t0 = time.perf_counter()
                prompts = self.dataset.sample_batch(g_cfg.batch_size)
                groups = await asyncio.gather(*[self._rollout_group(p) for p in prompts])

                datums: list[types.Datum] = []
                all_r: list[float] = []
                all_passes: list[int] = []
                gate_passes = 0
                total_eps = 0

                for eps in groups:
                    ep_returns = [ep.step_returns() for ep in eps]
                    max_k = max((len(r) for r in ep_returns), default=0)
                    step_advs: dict[int, dict[int, float]] = {}
                    for k in range(max_k):
                        ep_indices = [i for i, r in enumerate(ep_returns) if len(r) > k]
                        if len(ep_indices) < 2:
                            continue
                        vals = [ep_returns[i][k] for i in ep_indices]
                        advs = compute_dr_grpo_advantages(vals, min_std=g_cfg.min_group_std)
                        if advs is not None:
                            step_advs[k] = {i: a for i, a in zip(ep_indices, advs, strict=True)}

                    for i, ep in enumerate(eps):
                        total_eps += 1
                        r_final = ep.final_reward.total if ep.final_reward else 0.0
                        all_r.append(r_final)
                        all_passes.append(sum(1 for s in ep.steps if not s.is_finish))
                        if ep.final_reward and ep.final_reward.gate_passed:
                            gate_passes += 1

                        for k, st in enumerate(ep.steps):
                            adv = step_advs.get(k, {}).get(i)
                            if adv is None or not st.completion_tokens:
                                continue
                            datums.append(
                                build_gspo_datum(
                                    prompt_input=st.prompt_input,
                                    completion_tokens=st.completion_tokens,
                                    completion_logprobs=st.completion_logprobs,
                                    advantage=adv,
                                    loss_fn=self.loss_fn,
                                )
                            )

                updated = False
                loss_metrics: dict[str, Any] = {}
                if datums:
                    progress = (step - 1) / max(1, g_cfg.steps - 1)
                    lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    step_lr = g_cfg.learning_rate * lr_mult
                    loss_metrics = await self.gateway.train_step(
                        datums,
                        loss_fn=self.loss_fn,
                        learning_rate=step_lr,
                        beta1=g_cfg.beta1,
                        beta2=g_cfg.beta2,
                        eps=g_cfg.eps,
                        grad_clip_norm=g_cfg.grad_clip_norm,
                        label=f"gspo_step_{step}",
                    )
                    updated = True
                    await self.gateway.sync_policy_weights(name=f"{self.run_name}_step_{step:04d}")

                self._save_step_artifacts(step, groups)

                mean_r = sum(all_r) / max(1, len(all_r))
                mean_passes = sum(all_passes) / max(1, len(all_passes))
                gate_rate = gate_passes / max(1, total_eps)
                elapsed = time.perf_counter() - t0

                row = {
                    "step": step,
                    "mean_reward": round(mean_r, 4),
                    "min_reward": round(min(all_r) if all_r else 0.0, 4),
                    "max_reward": round(max(all_r) if all_r else 0.0, 4),
                    "mean_passes": round(mean_passes, 2),
                    "gate_pass_rate": round(gate_rate, 4),
                    "datums": len(datums),
                    "updated": updated,
                    "elapsed_s": round(elapsed, 2),
                    "loss_metrics": loss_metrics,
                }
                history.append(row)
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

                if step % g_cfg.save_every == 0 or step == g_cfg.steps:
                    ckpt = await self.gateway.save_checkpoint(
                        name=f"{self.run_name}_ckpt_{step:04d}"
                    )
                    self.state_path.write_text(
                        json.dumps(
                            {
                                "run_name": self.run_name,
                                "last_step": step,
                                "checkpoint_path": ckpt["state_path"],
                                "state_path": ckpt["state_path"],
                                "sampler_path": ckpt["sampler_path"],
                                "base_model": g_cfg.base_model,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                table = Table(show_header=False, box=None)
                table.add_row(
                    f"[bold]Step {step}/{g_cfg.steps}[/bold]",
                    f"R=[cyan]{mean_r:.4f}[/cyan] (max={max(all_r) if all_r else 0:.3f})",
                    f"avg_passes=[yellow]{mean_passes:.2f}[/yellow]",
                    f"gate=[green]{gate_rate*100:.0f}%[/green]",
                    f"datums={len(datums)}",
                    f"{elapsed:.1f}s",
                )
                console.print(table)
        finally:
            await self.renderer.close()

        return {"run_dir": str(self.run_dir), "steps_completed": len(history), "history": history}
