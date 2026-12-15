"""Unified Evaluator for Monet Dynamic-Step Incremental Painter."""

from __future__ import annotations

import argparse
import asyncio
import json

from rich.console import Console
from rich.table import Table

from monet.config import MonetConfig
from monet.prompts.dataset import EVAL_PROMPTS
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
    p = argparse.ArgumentParser(description="Evaluate Monet checkpoint on fixed EVAL_PROMPTS.")
    p.add_argument("--label", type=str, required=True)
    p.add_argument("--sampler-path", type=str, default=None)
    p.add_argument("--num-prompts", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--beams", type=str, default="1,1,1,1,1", help="Per-step beam widths, e.g. 1,1,1,1,1 or 2,2,2,1")
    p.add_argument("--root-branches", type=int, default=1, help="Keep top-K Step-1 underwashes through Step 2 before pruning")
    p.add_argument("--studies", type=int, default=1, help="Number of independent parallel watercolor studies to paint and select best")
    p.add_argument("--resume", action="store_true", help="Resume from existing eval_progress.json in output directory")
    p.add_argument("--no-zero-regression", action="store_true")
    return p.parse_args()


async def _main() -> None:
    args = parse_args()
    beams = tuple(int(x.strip()) for x in args.beams.split(",") if x.strip())
    assert len(beams) >= 1, "--beams must specify at least 1 integer"

    cfg = MonetConfig()
    cfg.verifier.apply_local_aesthetic_preset(fast_train=False)

    out_dir = cfg.runs_dir / "evals" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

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

    prompts = EVAL_PROMPTS[: args.num_prompts]
    results: list[dict] = []
    done_indices: set[int] = set()
    progress_file = out_dir / "eval_progress.json"
    if args.resume and progress_file.exists():
        results = json.loads(progress_file.read_text(encoding="utf-8"))
        done_indices = {int(r["idx"]) for r in results}
        console.print(f"[cyan]Resuming {args.label}: {len(done_indices)}/{len(prompts)} prompts already completed.[/cyan]")
    try:
        for idx, prompt in enumerate(prompts):
            if idx in done_indices:
                continue
            ep = await run_canvas_inference(
                gateway=gateway,
                renderer=renderer,
                local_aesthetic=local_aesthetic,
                prompt=prompt,
                max_steps=args.max_steps,
                beam_schedule=beams,
                root_branches=args.root_branches,
                num_studies=args.studies,
                verifier=verifier,
                temperature=args.temperature,
                zero_regression_guard=not args.no_zero_regression,
            )

            assert ep.final_render is not None
            final_rew = await reward_pipe.score_single_render(
                prompt=prompt,
                js_code=ep.final_js,
                render_result=ep.final_render,
            )

            if ep.final_render.png_bytes:
                (out_dir / f"p{idx:02d}.png").write_bytes(ep.final_render.png_bytes)
            for st in ep.steps:
                if not st.is_finish and st.render.png_bytes:
                    (out_dir / f"p{idx:02d}_step{st.step_idx}.png").write_bytes(st.render.png_bytes)
            if ep.final_js:
                (out_dir / f"p{idx:02d}.js").write_text(ep.final_js, encoding="utf-8")

            pass_scores = [round(s.local_score, 4) for s in ep.steps if not s.is_finish]
            results.append(
                {
                    "idx": idx,
                    "prompt": prompt,
                    "beams": list(beams),
                    "num_passes": len(pass_scores),
                    "stopped_early": ep.stopped_early,
                    "best_step_idx": ep.best_step_idx,
                    "pass_scores": pass_scores,
                    "thoughts": [s.thought for s in ep.steps if s.thought],
                    "final_reward": final_rew.to_dict(),
                }
            )
            la_val = final_rew.local_aesthetic_score or 0.0
            ps_val = final_rew.local_aesthetic_details.get("pickscore_raw", 0.0)
            console.print(
                f"  #{idx:02d} R={final_rew.total:.4f} (passes={len(pass_scores)}, scores={pass_scores}, "
                f"crit={final_rew.criteria_mean:.3f}, LA={la_val:.4f}, PS={ps_val:.2f}, pw={final_rew.pairwise_score}) "
                f"| {prompt[:55]}"
            )
            (out_dir / "eval_progress.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    finally:
        await renderer.close()

    n = max(1, len(results))
    mean_r = sum(r["final_reward"]["total"] for r in results) / n
    mean_crit = sum(r["final_reward"]["criteria_mean"] for r in results) / n
    gate_rate = sum(1 for r in results if r["final_reward"]["gate_passed"]) / n
    mean_la = sum((r["final_reward"].get("local_aesthetic_score") or 0.0) for r in results) / n
    ps_vals = [
        r["final_reward"]["local_aesthetic_details"].get("pickscore_raw", 0.0)
        for r in results
        if r["final_reward"]["gate_passed"]
    ]
    mean_ps = sum(ps_vals) / max(1, len(ps_vals))
    pw_vals = [
        r["final_reward"]["pairwise_score"]
        for r in results
        if r["final_reward"]["pairwise_score"] is not None
    ]
    mean_pw = sum(pw_vals) / max(1, len(pw_vals))
    mean_passes = sum(r["num_passes"] for r in results) / n

    summary = {
        "label": args.label,
        "beams": list(beams),
        "sampler_path": args.sampler_path or "base_model",
        "num_prompts": len(results),
        "mean_reward": round(mean_r, 4),
        "mean_criteria": round(mean_crit, 4),
        "mean_local_aesthetic": round(mean_la, 4),
        "mean_pickscore": round(mean_ps, 2),
        "mean_pairwise": round(mean_pw, 4),
        "mean_passes": round(mean_passes, 2),
        "gate_pass_rate": round(gate_rate, 4),
        "results": results,
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tbl = Table(title=f"Monet Eval: {args.label} (beams={beams})")
    tbl.add_column("Metric")
    tbl.add_column("Value")
    tbl.add_row("Mean Reward", f"{mean_r:.4f}")
    tbl.add_row("Mean Criteria", f"{mean_crit:.4f}")
    tbl.add_row("Mean Local Aesthetic", f"{mean_la:.4f}")
    tbl.add_row("Mean PickScore", f"{mean_ps:.2f}")
    tbl.add_row("Mean Pairwise vs Museum", f"{mean_pw:.4f}")
    tbl.add_row("Avg Passes", f"{mean_passes:.2f}")
    tbl.add_row("Gate Pass Rate", f"{gate_rate * 100:.1f}%")
    console.print(tbl)


if __name__ == "__main__":
    asyncio.run(_main())
