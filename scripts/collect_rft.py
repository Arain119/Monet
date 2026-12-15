"""Rejection-Sampling Fine-Tuning (RFT) Trajectory Collector for Monet.

Samples multi-pass incremental watercolor paintings on diverse TRAIN_PROMPTS
using the current best policy (with error-guided self-repair), filters strictly
by both multi-crop LocalAesthetic and strict VLM form/anatomy criteria, and
saves gallery-grade multi-step trajectories + PNG previews for visual review.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console

from monet.config import MonetConfig
from monet.prompts.dataset import EVAL_PROMPTS, TRAIN_PROMPTS
from monet.renderer import SketchRendererPool
from monet.rl.tinker_client import TinkerGateway
from monet.rl.trainer import run_canvas_inference
from monet.verifier import (
    LocalAestheticScorer,
    ReferencePool,
    RewardPipeline,
    TinkerMultimodalVerifier,
)

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect verified RFT watercolor trajectories.")
    p.add_argument("--sampler-path", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/rft_pool")
    p.add_argument("--num-prompts", type=int, default=24)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--beams", type=str, default="2,2,2,1")
    p.add_argument("--studies", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.80)
    p.add_argument("--min-la", type=float, default=0.56)
    p.add_argument("--min-crit", type=float, default=0.55)
    return p.parse_args()


def _select_diverse_prompts(num_prompts: int, offset: int) -> list[str]:
    """Select diverse prompts across all 5 categories, strictly disjoint from EVAL_PROMPTS."""
    eval_set = {p.lower().strip() for p in EVAL_PROMPTS}
    pool = [p for p in TRAIN_PROMPTS if p.lower().strip() not in eval_set]
    # Stride across the 5 domain blocks (botanical, still life, landscape, animals, architecture)
    stride = max(1, len(pool) // max(1, num_prompts))
    chosen: list[str] = []
    idx = offset % len(pool)
    seen: set[int] = set()
    while len(chosen) < min(num_prompts, len(pool)):
        if idx not in seen:
            seen.add(idx)
            chosen.append(pool[idx])
        idx = (idx + stride) % len(pool)
        if idx in seen:
            idx = (idx + 1) % len(pool)
    return chosen


async def _main() -> None:
    args = parse_args()
    beams = tuple(int(x.strip()) for x in args.beams.split(",") if x.strip())

    cfg = MonetConfig()
    cfg.verifier.apply_local_aesthetic_preset(fast_train=False)
    cfg.verifier.pairwise_num_refs = 0
    cfg.verifier.w_pairwise = 0.0

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = cfg.project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "trajectories.jsonl"

    existing_prompts: set[str] = set()
    kept_count = 0
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_prompts.add(rec["prompt"])
                kept_count += 1

    prompts = _select_diverse_prompts(args.num_prompts, args.offset)
    console.print(
        f"[bold cyan]Monet RFT Collector[/bold cyan] | prompts={len(prompts)} | "
        f"beams={beams} | min_la={args.min_la} | min_crit={args.min_crit} | existing={kept_count}"
    )

    gateway = TinkerGateway(cfg.grpo)
    await gateway.initialize(create_training_client=False, eval_sampler_path=args.sampler_path)
    renderer = SketchRendererPool(cfg.renderer, project_root=cfg.project_root)
    await renderer.start()

    local_aesthetic = LocalAestheticScorer(
        device=cfg.verifier.local_aesthetic_device,
        reference_images_dir=cfg.reference_pool_dir / "images",
    )
    verifier = TinkerMultimodalVerifier(gateway, cfg.verifier)
    ref_pool = ReferencePool(cfg.reference_pool_dir, seed=42)
    reward_pipe = RewardPipeline(verifier, ref_pool, cfg.verifier, local_aesthetic=local_aesthetic)

    try:
        for i, prompt in enumerate(prompts):
            if prompt in existing_prompts:
                continue
            ep = await run_canvas_inference(
                gateway=gateway,
                renderer=renderer,
                local_aesthetic=local_aesthetic,
                prompt=prompt,
                max_steps=args.max_steps,
                beam_schedule=beams,
                num_studies=args.studies,
                verifier=verifier,
                temperature=args.temperature,
                zero_regression_guard=True,
                self_repair=True,
            )
            if ep.final_render is None or not ep.final_render.ok or not ep.final_render.png_bytes:
                console.print(f"  [red]SKIP[/red] #{i:02d} render failed | {prompt[:55]}")
                continue

            # Keep only the clean paint steps up to best_step_idx
            paint_steps = [
                st for st in ep.steps
                if (not st.is_finish) and st.render.ok and st.js_layer and st.step_idx <= ep.best_step_idx
            ]
            if len(paint_steps) < 2:
                console.print(f"  [yellow]SKIP[/yellow] #{i:02d} too few passes ({len(paint_steps)}) | {prompt[:55]}")
                continue

            rew = await reward_pipe.score_single_render(
                prompt=prompt,
                js_code=ep.final_js,
                render_result=ep.final_render,
            )
            la = rew.local_aesthetic_score or 0.0
            crit = rew.criteria_mean
            ps = rew.local_aesthetic_details.get("pickscore_raw", 0.0)

            if rew.gate_passed and la >= args.min_la and crit >= args.min_crit:
                kept_count += 1
                img_name = f"rft_{kept_count:03d}.png"
                (out_dir / img_name).write_bytes(ep.final_render.png_bytes)
                record = {
                    "name": f"rft_{kept_count:03d}",
                    "prompt": prompt,
                    "layers": [st.raw_text for st in paint_steps],
                    "la": round(la, 4),
                    "crit": round(crit, 4),
                    "pickscore": round(ps, 2),
                    "image": img_name,
                }
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                console.print(
                    f"  [bold green]KEEP #{kept_count:02d}[/bold green] LA={la:.4f} crit={crit:.3f} PS={ps:.2f} "
                    f"passes={len(paint_steps)} | {prompt[:52]}"
                )
            else:
                console.print(
                    f"  [dim]DROP[/dim] #{i:02d} LA={la:.4f} crit={crit:.3f} PS={ps:.2f} | {prompt[:52]}"
                )
    finally:
        await renderer.close()

    console.print(f"\n[bold cyan]RFT Collection Done[/bold cyan] | total kept={kept_count} -> {jsonl_path}")


if __name__ == "__main__":
    asyncio.run(_main())
