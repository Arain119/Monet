"""Unified CLI entry point for Monet RLVR training (Dynamic-Step Incremental Painting + GSPO)."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from monet.config import MonetConfig
from monet.rl.trainer import MonetTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Monet iterative watercolor painter via GSPO RLVR.")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=5, help="Max incremental passes per painting")
    p.add_argument("--lr", type=float, default=1.6e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.82)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--loss-fn", type=str, default="gspo", choices=["gspo", "importance_sampling"])
    p.add_argument("--full-judge", action="store_true")
    p.add_argument("--run-name", type=str, default="monet_rlvr")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-checkpoint", type=str, default=None)
    return p.parse_args()


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    cfg = MonetConfig()
    cfg.grpo.steps = args.steps
    cfg.grpo.batch_size = args.batch_size
    cfg.grpo.group_size = args.group_size
    cfg.grpo.learning_rate = args.lr
    cfg.grpo.lora_rank = args.lora_rank
    cfg.grpo.temperature = args.temperature
    cfg.grpo.seed = args.seed
    cfg.grpo.save_every = args.save_every
    cfg.verifier.apply_local_aesthetic_preset(fast_train=not args.full_judge)

    trainer = MonetTrainer(
        cfg,
        run_name=args.run_name,
        resume_run_dir=args.resume,
        init_checkpoint=args.init_checkpoint,
        loss_fn=args.loss_fn,
        max_steps=args.max_steps,
    )
    await trainer.train()


if __name__ == "__main__":
    asyncio.run(_main())
