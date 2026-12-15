"""Composite reward computation combining hard gates, continuous Verifier, pairwise refs, and optional local aesthetic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from monet.config import VerifierConfig
from monet.renderer import RenderResult
from monet.verifier.local_aesthetic import LocalAestheticScorer
from monet.verifier.reference_pool import ReferencePool
from monet.verifier.tinker_verifier import TinkerMultimodalVerifier, VerifierOutput


@dataclass
class RewardBreakdown:
    total: float
    gate_passed: bool
    gate_score: float = 0.0
    criteria_mean: float = 0.0
    criteria_scores: dict[str, float] = field(default_factory=dict)
    pairwise_score: float | None = None
    local_aesthetic_score: float | None = None
    local_aesthetic_details: dict[str, Any] = field(default_factory=dict)
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 4),
            "gate_passed": self.gate_passed,
            "gate_score": round(self.gate_score, 4),
            "criteria_mean": round(self.criteria_mean, 4),
            "criteria_scores": self.criteria_scores,
            "pairwise_score": round(self.pairwise_score, 4) if self.pairwise_score is not None else None,
            "local_aesthetic_score": (
                round(self.local_aesthetic_score, 4) if self.local_aesthetic_score is not None else None
            ),
            "local_aesthetic_details": self.local_aesthetic_details,
            "reason": self.reason,
        }


class RewardPipeline:
    """Computes dense, tie-free rewards for rendered p5.brush paintings."""

    def __init__(
        self,
        verifier: TinkerMultimodalVerifier,
        reference_pool: ReferencePool,
        config: VerifierConfig,
        local_aesthetic: LocalAestheticScorer | None = None,
    ) -> None:
        self.verifier = verifier
        self.reference_pool = reference_pool
        self.config = config
        self.local_aesthetic = local_aesthetic

    async def score_single_render(
        self,
        prompt: str,
        js_code: str,
        render_result: RenderResult,
    ) -> RewardBreakdown:
        if not render_result.ok or render_result.png_bytes is None:
            return RewardBreakdown(
                total=0.0,
                gate_passed=False,
                reason=f"render_failed: {render_result.errors[:1]}",
            )
        if not render_result.uses_brush:
            return RewardBreakdown(
                total=0.02,
                gate_passed=False,
                reason="missing_p5_brush_usage",
            )
        if not render_result.visual_gate_passed:
            return RewardBreakdown(
                total=0.03,
                gate_passed=False,
                reason=(
                    f"visual_gate_failed(non_bg={render_result.non_bg_ratio:.3f}, "
                    f"std={render_result.color_std:.1f})"
                ),
            )

        refs = self.reference_pool.sample_references(k=self.config.pairwise_num_refs)
        ver_out: VerifierOutput = await self.verifier.evaluate(
            png_bytes=render_result.png_bytes,
            prompt=prompt,
            references=refs,
        )

        local_score: float | None = None
        local_details: dict[str, Any] = {}
        if self.config.use_local_aesthetic and self.local_aesthetic is not None:
            detailed = self.local_aesthetic.score_detailed(
                png_bytes=render_result.png_bytes,
                prompt=prompt,
            )
            if detailed is not None:
                local_score = detailed.total
                local_details = detailed.to_dict()

        gate_score = 1.0

        # Dynamically re-normalize active pure-visual weights so reward always stays in [0, 1]
        weighted_sum = self.config.w_gate * gate_score
        weight_total = self.config.w_gate

        weighted_sum += self.config.w_criteria * ver_out.criteria_mean
        weight_total += self.config.w_criteria

        if ver_out.pairwise_win_rate is not None and self.config.w_pairwise > 0:
            weighted_sum += self.config.w_pairwise * ver_out.pairwise_win_rate
            weight_total += self.config.w_pairwise

        if local_score is not None and self.config.w_local_aesthetic > 0:
            weighted_sum += self.config.w_local_aesthetic * local_score
            weight_total += self.config.w_local_aesthetic

        total = weighted_sum / max(1e-6, weight_total)

        # Principled multiplicative subject gate: a painting missing its requested subject
        # or collapsed into unrecognizable blobs cannot score high via watercolor paper texture alone.
        subj_score = ver_out.criteria_scores.get("subject_composition")
        if subj_score is not None and subj_score < 0.30:
            total *= max(0.05, subj_score / 0.30)

        return RewardBreakdown(
            total=round(total, 4),
            gate_passed=True,
            gate_score=gate_score,
            criteria_mean=ver_out.criteria_mean,
            criteria_scores=ver_out.criteria_scores,
            pairwise_score=ver_out.pairwise_win_rate,
            local_aesthetic_score=local_score,
            local_aesthetic_details=local_details,
            reason="ok",
        )
