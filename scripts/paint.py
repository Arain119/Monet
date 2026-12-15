"""General-purpose freeform watercolor painting & studio screencast CLI for Monet."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from rich.console import Console

from monet.config import MonetConfig
from monet.renderer import SketchRendererPool
from monet.rl import TinkerGateway, run_canvas_inference
from monet.verifier import LocalAestheticScorer, TinkerMultimodalVerifier

console = Console()


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (slug[:max_len] or "painting").strip("_")


def _default_sampler_path(runs_dir: Path) -> str:
    active_file = runs_dir / "ACTIVE_CHECKPOINT.json"
    if active_file.exists():
        data = json.loads(active_file.read_text(encoding="utf-8"))
        sp = data.get("rlvr", {}).get("sampler_path") or data.get("sft", {}).get("sampler_path")
        if sp:
            return str(sp)
    raise RuntimeError("No --sampler-path provided and runs/ACTIVE_CHECKPOINT.json not found.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paint any custom watercolor prompt(s) with Monet.")
    p.add_argument("--prompt", type=str, action="append", help="One or more watercolor painting prompts.")
    p.add_argument(
        "--prompts-json",
        type=str,
        default=None,
        help="Optional JSON file containing a list of {'id', 'title', 'prompt'} dicts.",
    )
    p.add_argument("--out-dir", type=str, default="runs/gallery")
    p.add_argument("--sampler-path", type=str, default=None)
    p.add_argument("--beams", type=str, default="2,2,2,1")
    p.add_argument("--studies", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.78)
    p.add_argument("--record", action="store_true", help="Also record 720p studio screencast MP4 for each painting.")
    return p.parse_args()


async def _main() -> None:
    args = parse_args()
    cfg = MonetConfig()
    cfg.verifier.apply_local_aesthetic_preset(fast_train=False)

    items: list[dict[str, str]] = []
    if args.prompts_json:
        raw = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw, start=1):
            if isinstance(entry, str):
                items.append({"id": f"g{idx:02d}_{_slugify(entry, 24)}", "title": entry[:32], "prompt": entry})
            else:
                pid = entry.get("id") or f"g{idx:02d}_{_slugify(entry['prompt'], 24)}"
                items.append(
                    {
                        "id": pid,
                        "title": entry.get("title") or pid,
                        "prompt": entry["prompt"],
                    }
                )
    if args.prompt:
        for idx, text in enumerate(args.prompt, start=len(items) + 1):
            items.append({"id": f"g{idx:02d}_{_slugify(text, 24)}", "title": text[:32], "prompt": text})

    if not items:
        raise SystemExit("Please pass --prompt '...' or --prompts-json <file>.")

    sampler_path = args.sampler_path or _default_sampler_path(cfg.runs_dir)
    beams = tuple(int(x) for x in args.beams.split(",") if x.strip())
    out_dir = cfg.project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gateway = TinkerGateway(cfg.grpo)
    await gateway.initialize(create_training_client=False, eval_sampler_path=sampler_path)
    renderer = SketchRendererPool(cfg.renderer, project_root=cfg.project_root)
    await renderer.start()

    local_aesthetic = LocalAestheticScorer(
        device=cfg.verifier.local_aesthetic_device,
        reference_images_dir=cfg.reference_pool_dir / "images",
    )
    verifier = TinkerMultimodalVerifier(gateway, cfg.verifier)

    manifest: list[dict] = []
    try:
        for idx, item in enumerate(items, start=1):
            pid, title, prompt = item["id"], item["title"], item["prompt"]
            ep = await run_canvas_inference(
                gateway=gateway,
                renderer=renderer,
                local_aesthetic=local_aesthetic,
                prompt=prompt,
                max_steps=args.max_steps,
                beam_schedule=beams,
                num_studies=args.studies,
                verifier=verifier if args.studies > 1 else None,
                temperature=args.temperature,
            )
            png_path = out_dir / f"{pid}.png"
            js_path = out_dir / f"{pid}.js"
            if ep.final_render and ep.final_render.png_bytes:
                png_path.write_bytes(ep.final_render.png_bytes)
            if ep.final_js:
                js_path.write_text(ep.final_js, encoding="utf-8")

            det = (
                local_aesthetic.score_detailed(
                    ep.final_render.png_bytes, prompt, ep.final_js, ep.final_render.brush_methods
                )
                if ep.final_render and ep.final_render.png_bytes
                else None
            )
            ps = float(det.pickscore_raw) if det is not None else 0.0
            la = float(det.total) if det is not None else 0.0
            passes = sum(1 for s in ep.steps if not s.is_finish)
            console.print(
                f"  [{idx:02d}/{len(items):02d}] [green]{pid}[/green] | passes={passes} | "
                f"LA={la:.4f} | PS={ps:.2f} | {title}"
            )
            manifest.append(
                {
                    "id": pid,
                    "title": title,
                    "prompt": prompt,
                    "png": png_path.name,
                    "js": js_path.name,
                    "passes": passes,
                    "la": round(la, 4),
                    "pickscore": round(ps, 2),
                }
            )

            if args.record and js_path.exists():
                from record_timelapse import record_studio_screencast

                vid_dir = out_dir / "videos"
                vid_dir.mkdir(parents=True, exist_ok=True)
                await record_studio_screencast(renderer, js_path, title, vid_dir / f"{pid}_studio.mp4")

        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        console.print(f"\n[bold green]Gallery complete![/bold green] {len(manifest)} artworks saved to {out_dir}")
    finally:
        await renderer.close()


if __name__ == "__main__":
    asyncio.run(_main())
