"""Cold-start script to generate initial watercolor candidates for the Reference Pool."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime

from rich.console import Console

from monet.config import MonetConfig
from monet.prompts import EVAL_PROMPTS
from monet.renderer import SketchRendererPool
from monet.rl import TinkerGateway, run_canvas_inference
from monet.verifier import LocalAestheticScorer, ReferencePool

console = Console()


async def seed_pool(count: int, tier: str, sampler_path: str | None = None) -> None:
    cfg = MonetConfig()
    pool = ReferencePool(cfg.reference_pool_dir)
    gateway = TinkerGateway(cfg.grpo)
    await gateway.initialize(create_training_client=False, eval_sampler_path=sampler_path)
    scorer = LocalAestheticScorer(
        device=cfg.verifier.local_aesthetic_device,
        reference_images_dir=cfg.reference_pool_dir / "images",
    )

    prompts = EVAL_PROMPTS[:count]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    async with SketchRendererPool(cfg.renderer, project_root=cfg.project_root) as renderer:
        for idx, prompt in enumerate(prompts):
            ep = await run_canvas_inference(
                gateway=gateway,
                renderer=renderer,
                local_aesthetic=scorer,
                prompt=prompt,
                max_steps=4,
                beam_schedule=(2, 2, 2, 1),
                num_studies=2,
                temperature=0.80,
            )
            rres = ep.final_render
            if rres is not None and rres.visual_gate_passed and rres.png_bytes is not None:
                img_id = f"seed_{ts}_{idx:02d}"
                pool.add_image(img_id, rres.png_bytes, tier=tier, prompt=prompt)  # type: ignore[arg-type]
                console.print(f"[green]Added[/green] {img_id} ({rres.brush_call_count} brush calls) - {prompt[:60]}")
            else:
                console.print(f"[yellow]Skipped[/yellow] #{idx}: {rres.summary() if rres else 'no_render'}")

    console.print(f"Reference pool stats: {pool.stats()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Seed Monet reference pool using Tinker free-tier model.")
    p.add_argument("--count", type=int, default=6, help="Number of seed paintings to generate")
    p.add_argument("--tier", choices=["love", "okay"], default="okay", help="Initial rating tier before human review")
    p.add_argument("--sampler-path", type=str, default=None, help="Optional Tinker sampler checkpoint path")
    args = p.parse_args()
    asyncio.run(seed_pool(args.count, args.tier, args.sampler_path))
