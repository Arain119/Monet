"""Minimal model-agnostic PolicyBackend protocol for Monet RLVR, SFT, and inference."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from monet.rl.formatting import InklingFormatter


@runtime_checkable
class PolicyBackend(Protocol):
    """
    Minimal backend contract decoupling Monet's canvas protocol, verifier,
    inference search, SFT, and RLVR trainer from any specific serving/training engine.
    """

    @property
    def formatter(self) -> InklingFormatter: ...

    async def initialize(
        self,
        create_training_client: bool = True,
        init_state_path: str | None = None,
        resume_optimizer: bool = False,
        eval_sampler_path: str | None = None,
    ) -> None: ...

    async def sample_policy(
        self,
        prompt: Any,
        num_samples: int,
        max_tokens: int | None = None,
        temperature: float = 0.75,
        top_p: float = 0.95,
    ) -> Any: ...

    async def sample_verifier(
        self,
        prompt: Any,
        num_samples: int = 1,
        max_tokens: int = 8,
        temperature: float = 0.0,
    ) -> Any: ...

    async def compute_verifier_logprobs(self, model_input: Any) -> list[float | None]: ...

    async def train_step(
        self,
        datums: list[Any],
        *,
        loss_fn: str,
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        grad_clip_norm: float = 1.0,
        label: str = "train_step",
    ) -> dict[str, float]: ...

    async def sync_policy_weights(self, name: str) -> str: ...

    async def save_checkpoint(self, name: str) -> dict[str, str]: ...
