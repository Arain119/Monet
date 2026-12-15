"""Async Tinker client wrapper with strict free-tier guardrails, rate limiting, and retry."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Callable, TypeVar

import tinker
from tinker import types
from transformers import AutoTokenizer

from monet.config import GRPOConfig, assert_free_tier_model
from monet.rl.formatting import InklingFormatter

logger = logging.getLogger(__name__)
T = TypeVar("T")


class TinkerGateway:
    """
    Central gateway for all Tinker API calls (training, sampling, logprobs).
    Enforces free-tier model guardrails and smooths out free-tier rate limits.
    """

    def __init__(self, config: GRPOConfig) -> None:
        assert_free_tier_model(config.base_model, config.strict_free_tier)
        assert_free_tier_model(config.verifier_model, config.strict_free_tier)
        self.config = config
        self._sem = asyncio.Semaphore(config.max_concurrent_api_calls)
        self._service: tinker.ServiceClient | None = None
        self._training_client: Any = None
        self._policy_sampler: Any = None
        self._verifier_sampler: Any = None
        self._tokenizer: Any = None
        self._formatter: InklingFormatter | None = None

    async def initialize(
        self,
        create_training_client: bool = True,
        init_state_path: str | None = None,
        resume_optimizer: bool = False,
        eval_sampler_path: str | None = None,
    ) -> None:
        if self._service is None:
            self._service = tinker.ServiceClient()

        if create_training_client and self._training_client is None:
            if init_state_path:
                if resume_optimizer:
                    self._training_client = await self._service.create_training_client_from_state_with_optimizer(
                        path=init_state_path,
                        base_model=self.config.base_model,
                    )
                else:
                    self._training_client = await self._service.create_training_client_from_state(
                        path=init_state_path,
                        base_model=self.config.base_model,
                    )
            else:
                self._training_client = await self._service.create_lora_training_client(
                    base_model=self.config.base_model,
                    rank=self.config.lora_rank,
                )
            info = self._training_client.get_info()
            tokenizer_id = info.model_data.tokenizer_id
        else:
            tokenizer_id = self.config.base_model.split(":")[0]

        if self._tokenizer is None:
            self._tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                tokenizer_id,
                trust_remote_code=True,
            )
            self._formatter = InklingFormatter(self._tokenizer)

        if self._verifier_sampler is None:
            self._verifier_sampler = await self._service.create_sampling_client(
                base_model=self.config.verifier_model
            )

        if self._policy_sampler is None:
            if create_training_client and init_state_path and self._training_client is not None:
                self._policy_sampler = await self._training_client.save_weights_and_get_sampling_client(
                    name="init_from_state"
                )
            elif eval_sampler_path:
                self._policy_sampler = await self._service.create_sampling_client(
                    model_path=eval_sampler_path,
                    base_model=self.config.base_model,
                )
            else:
                self._policy_sampler = await self._service.create_sampling_client(
                    base_model=self.config.base_model
                )

    @property
    def formatter(self) -> InklingFormatter:
        assert self._formatter is not None, "Call initialize() first."
        return self._formatter

    @property
    def training_client(self) -> Any:
        assert self._training_client is not None, "Training client not initialized."
        return self._training_client

    @property
    def policy_sampler(self) -> Any:
        assert self._policy_sampler is not None, "Policy sampler not initialized."
        return self._policy_sampler

    @property
    def verifier_sampler(self) -> Any:
        assert self._verifier_sampler is not None, "Verifier sampler not initialized."
        return self._verifier_sampler

    async def _with_retry(self, fn: Callable[[], Any], label: str) -> Any:
        delay = self.config.api_retry_base_delay_s
        last_exc: Exception | None = None
        for attempt in range(1, self.config.api_retry_attempts + 1):
            try:
                async with self._sem:
                    return await asyncio.wait_for(fn(), timeout=900.0)
            except Exception as exc:
                last_exc = exc
                if attempt >= self.config.api_retry_attempts:
                    break
                jitter = random.uniform(0.0, 0.5 * delay)
                wait_s = min(30.0, delay + jitter)
                logger.warning(
                    "Tinker call '%s' failed (attempt %d/%d): %s. Retrying in %.1fs",
                    label,
                    attempt,
                    self.config.api_retry_attempts,
                    exc,
                    wait_s,
                )
                await asyncio.sleep(wait_s)
                delay *= 1.8
        assert last_exc is not None
        raise last_exc

    async def sample_policy(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        max_tokens: int | None = None,
        temperature: float = 0.75,
        top_p: float = 0.95,
    ) -> types.SampleResponse:
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=self.formatter.stop_token_ids,
        )
        return await self._with_retry(
            lambda: self.policy_sampler.sample(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=params,
            ),
            label="sample_policy",
        )

    async def compute_verifier_logprobs(self, model_input: types.ModelInput) -> list[float | None]:
        return await self._with_retry(
            lambda: self.verifier_sampler.compute_logprobs(model_input),
            label="compute_verifier_logprobs",
        )

    async def sample_verifier(
        self,
        prompt: types.ModelInput,
        num_samples: int = 1,
        max_tokens: int = 8,
        temperature: float = 0.0,
    ) -> types.SampleResponse:
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=self.formatter.stop_token_ids,
        )
        return await self._with_retry(
            lambda: self.verifier_sampler.sample(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=params,
            ),
            label="sample_verifier",
        )

    async def train_step(
        self,
        datums: list[types.Datum],
        *,
        loss_fn: str,
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        grad_clip_norm: float = 1.0,
        label: str = "train_step",
    ) -> dict[str, float]:
        """Run one forward-backward + Adam optimizer step with retry protection."""
        adam = types.AdamParams(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            grad_clip_norm=grad_clip_norm,
        )
        fb_res = await self._with_retry(
            lambda: self.training_client.forward_backward(
                data=datums,
                loss_fn=loss_fn,
            ),
            label=f"{label}_fb",
        )
        _ = await self._with_retry(
            lambda: self.training_client.optim_step(adam),
            label=f"{label}_opt",
        )
        raw_metrics = getattr(fb_res, "metrics", None)
        if isinstance(raw_metrics, dict):
            return {k: float(v) for k, v in raw_metrics.items() if isinstance(v, (int, float))}
        return {}

    async def sync_policy_weights(self, name: str) -> str:
        """Export current LoRA weights to a fresh SamplingClient for on-policy GRPO rollouts."""
        self._policy_sampler = await self._with_retry(
            lambda: self.training_client.save_weights_and_get_sampling_client(name=name),
            label="sync_policy_weights",
        )
        return name

    async def save_checkpoint(self, name: str) -> dict[str, str]:
        """Persist training state and sampler weights on Tinker for resuming and evaluation."""
        state_res = await self._with_retry(
            lambda: self.training_client.save_state(name=name),
            label="save_state",
        )
        sampler_res = await self._with_retry(
            lambda: self.training_client.save_weights_for_sampler(name=f"{name}_sampler"),
            label="save_weights_for_sampler",
        )
        return {
            "state_path": getattr(state_res, "path", name),
            "sampler_path": getattr(sampler_res, "path", f"{name}_sampler"),
        }
