"""Configuration management for Monet with strict Tinker free-tier guardrails."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def assert_free_tier_model(model_name: str, strict: bool = True) -> None:
    """Prevent accidental usage of paid Tinker models when free-tier guard is enabled."""
    if not strict:
        return
    if not model_name.endswith(":free"):
        raise ValueError(
            f"Free-tier guardrail blocked model '{model_name}'. "
            f"Only ':free' models (e.g. '{DEFAULT_FREE_MODEL}') are allowed when strict_free_tier=True."
        )


class RendererConfig(BaseModel):
    canvas_width: int = 768
    canvas_height: int = 768
    pool_size: int = 4
    timeout_s: float = 25.0
    settle_ms: int = 350
    min_non_bg_ratio: float = 0.03
    max_non_bg_ratio: float = 1.0


class VerifierConfig(BaseModel):
    # Orthogonal aesthetic criteria
    criteria: list[str] = Field(
        default_factory=lambda: [
            "subject_composition",
            "watercolor_craft",
            "atmosphere_harmony",
        ]
    )
    pairwise_num_refs: int = 2
    pairwise_symmetric: bool = True
    temperature: float = 0.0
    fallback_samples: int = 3
    use_local_aesthetic: bool = False
    local_aesthetic_device: str = "cuda"

    # Pure visual reward weights (unified contract across train & eval)
    w_gate: float = 0.05
    w_criteria: float = 0.45
    w_pairwise: float = 0.50
    w_local_aesthetic: float = 0.0

    def apply_local_aesthetic_preset(self, fast_train: bool = False) -> None:
        """Enable VLM-primary + PickScore_v1-auxiliary visual reward to prevent CLIP reward hacking."""
        self.use_local_aesthetic = True
        self.w_gate = 0.05
        if fast_train:
            # High-throughput RL mode: VLM anatomical form & watercolor craft primary + PickScore_v1 auxiliary
            self.criteria = ["subject_composition", "watercolor_craft"]
            self.pairwise_num_refs = 0
            self.w_criteria = 0.55
            self.w_local_aesthetic = 0.40
            self.w_pairwise = 0.0
        else:
            # Full evaluation mode: all 3 VLM criteria primary + PickScore_v1 + light museum pairwise anchor
            self.pairwise_num_refs = 1
            self.w_criteria = 0.50
            self.w_local_aesthetic = 0.40
            self.w_pairwise = 0.05


class GRPOConfig(BaseModel):
    base_model: str = Field(default_factory=lambda: os.getenv("MONET_BASE_MODEL", DEFAULT_FREE_MODEL))
    verifier_model: str = Field(default_factory=lambda: os.getenv("MONET_BASE_MODEL", DEFAULT_FREE_MODEL))
    strict_free_tier: bool = Field(
        default_factory=lambda: os.getenv("MONET_STRICT_FREE_TIER", "true").lower() in {"1", "true", "yes"}
    )

    lora_rank: int = 32
    learning_rate: float = 1.6e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip_norm: float = 1.0

    steps: int = 10
    batch_size: int = 2
    group_size: int = 6
    temperature: float = 0.82
    top_p: float = 0.95
    min_group_std: float = 1e-4

    # Free-tier rate limiting & checkpointing
    max_concurrent_api_calls: int = 4
    api_retry_attempts: int = 5
    api_retry_base_delay_s: float = 2.0
    save_every: int = 5
    eval_every: int = 10
    seed: int = 42

    @model_validator(mode="after")
    def _validate_free_models(self) -> "GRPOConfig":
        assert_free_tier_model(self.base_model, self.strict_free_tier)
        assert_free_tier_model(self.verifier_model, self.strict_free_tier)
        return self


class MonetConfig(BaseModel):
    project_root: Path = PROJECT_ROOT
    runs_dir: Path = PROJECT_ROOT / "runs"
    reference_pool_dir: Path = PROJECT_ROOT / "data" / "reference_pool"
    vendor_dir: Path = PROJECT_ROOT / "assets" / "vendor"
    renderer: RendererConfig = Field(default_factory=RendererConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
