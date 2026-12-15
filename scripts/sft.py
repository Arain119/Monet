"""Clean Multimodal Cold-Start SFT for Monet (Dynamic-Step Incremental Painting + <finish/>)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import random

from rich.console import Console
from tinker import types

from monet.config import MonetConfig
from monet.prompts.teacher_demos import TEACHER_DEMOS
from monet.renderer import (
    SketchRendererPool,
    compose_layered_sketch,
    extract_js_code,
    overlay_coordinate_grid,
)
from monet.rl import TinkerGateway, build_trajectory_sft_datums
from monet.verifier.local_aesthetic import LocalAestheticScorer

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean multimodal cold-start SFT for Monet incremental painter.")
    p.add_argument("--run-name", type=str, default="monet_sft")
    p.add_argument("--min-la", type=float, default=0.48)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rft-jsonl", type=str, default=None, help="Optional JSONL of verified RFT multi-step trajectories")
    p.add_argument("--init-checkpoint", type=str, default=None, help="Optional initial weights checkpoint")
    return p.parse_args()


def _to_observe_tag(text: str) -> str:
    """Normalize <critique> tag in final pass to unified <observe> tag."""
    return text.replace("<critique>", "<observe>").replace("</critique>", "</observe>")


async def _main() -> None:
    args = parse_args()
    cfg = MonetConfig()
    cfg.grpo.lora_rank = args.lora_rank
    cfg.grpo.seed = args.seed

    run_dir = cfg.runs_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    scorer = LocalAestheticScorer(
        device=cfg.verifier.local_aesthetic_device,
        reference_images_dir=cfg.reference_pool_dir / "images",
    )
    renderer = SketchRendererPool(cfg.renderer, project_root=cfg.project_root)
    gateway = TinkerGateway(cfg.grpo)

    await renderer.start()
    try:
        verified = []
        for d in TEACHER_DEMOS:
            js1 = extract_js_code(d.layer1)
            js2 = extract_js_code(d.layer2)
            js3 = extract_js_code(d.layer3)
            c1 = compose_layered_sketch([js1])
            c2 = compose_layered_sketch([js1, js2])
            c3 = compose_layered_sketch([js1, js2, js3])
            r1, r2, r3 = await asyncio.gather(
                renderer.render_sketch(c1),
                renderer.render_sketch(c2),
                renderer.render_sketch(c3),
            )
            if not (
                r1.ok and r2.ok and r3.ok
                and r1.png_bytes and r2.png_bytes and r3.png_bytes
                and r3.visual_gate_passed
            ):
                continue
            det3 = scorer.score_detailed(r3.png_bytes, d.prompt, c3, r3.brush_methods)
            la3 = float(det3.total) if det3 else 0.0
            verified.append(
                {
                    "name": d.name,
                    "prompt": d.prompt,
                    "texts": [d.layer1, d.layer2, _to_observe_tag(d.layer3)],
                    "grids": [
                        overlay_coordinate_grid(r1.png_bytes),
                        overlay_coordinate_grid(r2.png_bytes),
                        overlay_coordinate_grid(r3.png_bytes),
                    ],
                    "la_final": la3,
                }
            )
            console.print(f"  [green]KEEP[/green] {d.name:22s} | final LA={la3:.4f}")

        if args.rft_jsonl:
            rft_path = Path(args.rft_jsonl)
            if not rft_path.is_absolute():
                rft_path = cfg.project_root / rft_path
            if rft_path.exists():
                for line in rft_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw_layers: list[str] = rec.get("layers", [])
                    js_layers = [extract_js_code(t) for t in raw_layers]
                    if len(js_layers) < 2 or any(not j for j in js_layers):
                        continue
                    grids: list[bytes] = []
                    ok_all = True
                    last_r = None
                    last_c = ""
                    for k in range(1, len(js_layers) + 1):
                        ck = compose_layered_sketch(js_layers[:k])
                        rk = await renderer.render_sketch(ck)
                        if not rk.ok or not rk.png_bytes:
                            ok_all = False
                            break
                        grids.append(overlay_coordinate_grid(rk.png_bytes))
                        last_r = rk
                        last_c = ck
                    if not ok_all or last_r is None or not last_r.visual_gate_passed:
                        continue
                    det_f = scorer.score_detailed(last_r.png_bytes, rec["prompt"], last_c, last_r.brush_methods)
                    la_f = float(det_f.total) if det_f else 0.0
                    if la_f < args.min_la:
                        continue
                    verified.append(
                        {
                            "name": rec.get("name", "rft"),
                            "prompt": rec["prompt"],
                            "texts": [_to_observe_tag(t) for t in raw_layers],
                            "grids": grids,
                            "la_final": la_f,
                        }
                    )
                    console.print(f"  [cyan]RFT [/cyan] {rec.get('name', 'rft'):22s} | passes={len(raw_layers)} | final LA={la_f:.4f}")

        if not verified:
            raise RuntimeError("No verified demos passed --min-la.")

        mean_la = sum(x["la_final"] for x in verified) / len(verified)
        total_turns = sum(len(x["texts"]) + 1 for x in verified)
        console.print(
            f"\n[bold cyan]Monet Multimodal SFT[/bold cyan] | trajectories={len(verified)} "
            f"(datums={total_turns}, incl. <finish/>) | mean_LA={mean_la:.4f}"
        )

        await gateway.initialize(create_training_client=True, init_state_path=args.init_checkpoint)
        fmt = gateway.formatter

        finish_templates = [
            "The watercolor composition of {subj} has clear soft-vs-crisp edges, grounded dark accents, and luminous paper highlights. Further brushwork would overwork the transparency, so I am finishing now.",
            "Form, tonal contrast, and atmospheric washes for {subj} read cleanly with natural breathing room. Leaving the paper highlights untouched preserves freshness, so I will stop here.",
            "The layered glazes and focal structure of {subj} are balanced and cohesive from shadow core to lit highlight. The painting is complete and ready to sign off.",
        ]

        datums: list[types.Datum] = []
        for idx_item, item in enumerate(verified):
            p_text = item["prompt"]
            subj = p_text.split(",")[0].strip().rstrip(".")
            obs = finish_templates[idx_item % len(finish_templates)].format(subj=subj)
            finish_reply = f"<observe>{obs}</observe>\n<finish/>"
            datums.extend(
                build_trajectory_sft_datums(
                    fmt,
                    p_text,
                    item["texts"],
                    item["grids"],
                    finish_reply=finish_reply,
                    weight=1.0,
                )
            )

        rng = random.Random(args.seed)
        step = 0
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(datums)))
            rng.shuffle(order)
            for i in range(0, len(order), args.batch_size):
                batch = [datums[j] for j in order[i : i + args.batch_size]]
                step += 1
                metrics = await gateway.train_step(
                    batch,
                    loss_fn="cross_entropy",
                    learning_rate=args.lr,
                    beta1=0.9,
                    beta2=0.95,
                    eps=1e-8,
                    grad_clip_norm=1.0,
                    label=f"sft_step_{step}",
                )
                console.print(
                    f"  Epoch {epoch}/{args.epochs} | Step {step:02d} | bs={len(batch)} | loss={metrics.get('loss:sum', 0.0):.1f}"
                )

        ckpt = await gateway.save_checkpoint(name=f"{args.run_name}_final")
        state = {
            "run_name": args.run_name,
            "state_path": ckpt["state_path"],
            "sampler_path": ckpt["sampler_path"],
            "base_model": cfg.grpo.base_model,
            "num_demos": len(verified),
            "num_datums": len(datums),
            "mean_demo_la": round(mean_la, 4),
        }
        (run_dir / "checkpoint_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        console.print(f"[bold green]Saved SFT checkpoint:[/bold green] {ckpt['state_path']}")
        console.print(f"[bold green]Sampler:[/bold green] {ckpt['sampler_path']}")
    finally:
        await renderer.close()


if __name__ == "__main__":
    asyncio.run(_main())
