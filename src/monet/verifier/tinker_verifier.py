"""
Continuous-confidence multimodal Verifier using Tinker free-tier Inkling-2-Mini.

Implements the key findings from Surya Narreddi's two papers:
1. Avoids coarse discrete LLM judge ties by computing continuous probability-weighted
   expectations from token logprobs across orthogonal artistic criteria (Scaling RL for Creative Tasks).
2. Performs position-symmetric pairwise comparisons against curated love-tier reference
   paintings to unlock wide dynamic range (Training AI to Paint with Code).
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from monet.config import VerifierConfig
from monet.verifier.reference_pool import ReferenceImage

if TYPE_CHECKING:
    from monet.rl.backend import PolicyBackend

CRITERIA_RUBRICS: dict[str, str] = {
    "subject_composition": (
        "Anatomical Form, Recognizability & Composition (STRICT): Can a human viewer immediately recognize every requested subject "
        "from clear multi-part structure, accurate proportions, and natural organic grouping? "
        "Score 1 if the primary subject is missing, obscured in empty fog/wash, reduced to blurry abstract blobs, crude blocks, or missing key anatomy (e.g. a bird without beak/wings/tail, a boat missing from a lake, a street without perspective/lanterns); "
        "2 if barely recognizable, reduced to single-polygon geometric shapes (e.g. a flower drawn as one hexagon with a hole), mechanically evenly-spaced, or marred by stray floating blotches; "
        "3 if recognizable but somewhat stiff or simplified; "
        "4 if clear, natural, multi-part, and gracefully composed like a skilled human watercolorist; "
        "5 if gallery-worthy expressive anatomy, focal hierarchy, and effortless composition."
    ),
    "watercolor_craft": (
        "Watercolor Edge Control & Brushwork Craft (STRICT): Does the painting combine soft atmospheric wet-on-wet washes "
        "with CRISP, jewel-like subject edges, multi-layered translucent glazes, clean full-bleed framing, and organic tapered strokes? "
        "Score 1 if everything melts into muddy blurry blobs, or shows harsh dark wire outlines, mechanical hatching stripes, or crude circle spam; "
        "2 if amateur flat fills, awkward rounded white gaps at canvas corners where full-bleed washes shrunk inward, or sparse muddy washes; "
        "3 if pleasant watercolor texture but overly blurry, muddy, or repetitive; "
        "4 if convincing soft-vs-crisp watercolor control, clean edges, and layered glazes; "
        "5 if museum-grade luminous watercolor brushwork."
    ),
    "atmosphere_harmony": (
        "Light, Tonal Depth & Atmospheric Harmony: Is there genuine three-value modeling (luminous bare-paper highlights, rich midtones, "
        "grounded deep dark contact shadows) and cohesive color harmony rather than muddy over-washed dark masses or flat pale tints? "
        "(1 = mostly blank or muddy chaotic dark blocks, 2 = weak contrast, awkward stray artifacts, or heavy dull background, 3 = pleasant but shallow, "
        "4 = cohesive light, cast shadows, and airy breathing room, 5 = luminous, atmospheric, museum-quality lighting)"
    ),
}

SCORE_ANCHORS = ["1", "2", "3", "4", "5"]


def logprobs_to_expected_score(anchor_logprobs: dict[str, float]) -> float:
    """Convert logprobs over anchors '1'..'5' into a continuous normalized score in [0, 1]."""
    max_lp = max(anchor_logprobs.values())
    weights = {k: math.exp(v - max_lp) for k, v in anchor_logprobs.items()}
    total = sum(weights.values())
    if total <= 0.0:
        return 0.5
    expected_1_to_5 = sum(float(k) * (w / total) for k, w in weights.items())
    return max(0.0, min(1.0, (expected_1_to_5 - 1.0) / 4.0))


def pairwise_logprobs_to_win_prob(lp_a: float, lp_b: float) -> float:
    """Convert logprobs of choosing 'A' vs 'B' into continuous win probability P(A) in [0, 1]."""
    diff = max(-30.0, min(30.0, lp_a - lp_b))
    return 1.0 / (1.0 + math.exp(-diff))


@dataclass
class VerifierOutput:
    criteria_scores: dict[str, float] = field(default_factory=dict)
    criteria_mean: float = 0.0
    pairwise_win_rate: float | None = None
    pairwise_details: list[dict[str, Any]] = field(default_factory=list)


class TinkerMultimodalVerifier:
    """Evaluates rendered watercolor PNGs via continuous logprob confidence expectations."""

    def __init__(self, gateway: PolicyBackend, config: VerifierConfig) -> None:
        self.gateway = gateway
        self.config = config
        self._anchor_tokens: dict[str, list[int]] | None = None
        self._ab_tokens: dict[str, list[int]] | None = None

    def _ensure_tokens(self) -> None:
        if self._anchor_tokens is None:
            fmt = self.gateway.formatter
            self._anchor_tokens = {a: fmt.encode_text(a) for a in SCORE_ANCHORS}
            self._ab_tokens = {"A": fmt.encode_text("A"), "B": fmt.encode_text("B")}

    async def _score_single_criterion(
        self,
        png_bytes: bytes,
        prompt: str,
        criterion_key: str,
    ) -> float:
        self._ensure_tokens()
        assert self._anchor_tokens is not None
        from monet.rl.formatting import ImagePart, TextPart

        rubric = CRITERIA_RUBRICS[criterion_key]
        fmt = self.gateway.formatter

        base_input = fmt.build_model_input(
            messages=[
                (
                    "system",
                    [
                        TextPart(
                            "You are a strict fine-art watercolor critic. "
                            "Evaluate the painting honestly and reply with a single digit from 1 to 5."
                        )
                    ],
                ),
                (
                    "user",
                    [
                        ImagePart(data=png_bytes, format="png"),
                        TextPart(
                            f"Painting brief: {prompt}\n\n"
                            f"Criterion: {rubric}\n\n"
                            "Output ONLY one digit (1, 2, 3, 4, or 5) with no other text."
                        ),
                    ],
                ),
            ],
            add_generation_prompt=True,
            allow_thinking=False,
        )

        async def _eval_anchor(anchor: str) -> tuple[str, float]:
            toks = self._anchor_tokens[anchor]  # type: ignore[index]
            full_in = fmt.append_tokens(base_input, toks)
            lps = await self.gateway.compute_verifier_logprobs(full_in)
            # Sum logprobs across the anchor token(s) (usually length 1)
            tail = [float(x) for x in lps[-len(toks) :] if x is not None]
            return anchor, sum(tail) if tail else -20.0

        results = await asyncio.gather(*[_eval_anchor(a) for a in SCORE_ANCHORS])
        anchor_lps = dict(results)
        return logprobs_to_expected_score(anchor_lps)

    async def _pairwise_once(
        self,
        img_a: bytes,
        img_b: bytes,
        prompt: str,
    ) -> float:
        """Return P(image A is the better watercolor painting than image B)."""
        self._ensure_tokens()
        assert self._ab_tokens is not None
        from monet.rl.formatting import ImagePart, TextPart

        fmt = self.gateway.formatter

        base_input = fmt.build_model_input(
            messages=[
                (
                    "system",
                    [
                        TextPart(
                            "You are a strict museum watercolor curator. Compare Painting A and Painting B purely on "
                            "artistic mastery, authentic watercolor technique, tonal depth, organic brushwork, and visual beauty. "
                            "Ignore differences in subject matter — judge ONLY painterly quality and craft. "
                            "Never prefer crude geometric circles, flat clip-art, or sparse amateur sketches over rich watercolor."
                        )
                    ],
                ),
                (
                    "user",
                    [
                        TextPart("Painting A:\n"),
                        ImagePart(data=img_a, format="png"),
                        TextPart("\nPainting B:\n"),
                        ImagePart(data=img_b, format="png"),
                        TextPart(
                            "\nIgnoring subject matter, which painting demonstrates superior watercolor craft, "
                            "richer brushwork, better tonal depth, and higher artistic quality? "
                            "Reply with ONLY a single letter: A or B."
                        ),
                    ],
                ),
            ],
            add_generation_prompt=True,
            allow_thinking=False,
        )

        async def _lp_choice(letter: str) -> float:
            toks = self._ab_tokens[letter]  # type: ignore[index]
            lps = await self.gateway.compute_verifier_logprobs(fmt.append_tokens(base_input, toks))
            tail = [float(x) for x in lps[-len(toks) :] if x is not None]
            return sum(tail) if tail else -20.0

        lp_a, lp_b = await asyncio.gather(_lp_choice("A"), _lp_choice("B"))
        return pairwise_logprobs_to_win_prob(lp_a, lp_b)

    async def pairwise_for_prompt(
        self,
        img_a: bytes,
        img_b: bytes,
        prompt: str,
    ) -> float:
        """Return symmetric P(Painting A is better than Painting B for the SAME painting brief)."""
        self._ensure_tokens()
        assert self._ab_tokens is not None
        from monet.rl.formatting import ImagePart, TextPart

        fmt = self.gateway.formatter

        async def _once(first_img: bytes, second_img: bytes) -> float:
            base_input = fmt.build_model_input(
                messages=[
                    (
                        "system",
                        [
                            TextPart(
                                "You are a strict museum watercolor curator comparing two candidate paintings for the SAME brief. "
                                "Judge FIRST on whether every requested subject is unmistakably present with natural organic multi-part form "
                                "(never prefer an empty atmospheric background, missing subject, or crude geometric blocks over a complete recognizable subject), "
                                "and SECOND on authentic watercolor luminosity, soft-vs-crisp edge control, tonal depth, and composition."
                            )
                        ],
                    ),
                    (
                        "user",
                        [
                            TextPart(f"Painting brief: {prompt}\n\nPainting A:\n"),
                            ImagePart(data=first_img, format="png"),
                            TextPart("\nPainting B:\n"),
                            ImagePart(data=second_img, format="png"),
                            TextPart(
                                "\nWhich painting is the superior fine-art watercolor realization of the brief above? "
                                "Reply with ONLY a single letter: A or B."
                            ),
                        ],
                    ),
                ],
                add_generation_prompt=True,
                allow_thinking=False,
            )

            async def _lp_choice(letter: str) -> float:
                toks = self._ab_tokens[letter]  # type: ignore[index]
                lps = await self.gateway.compute_verifier_logprobs(fmt.append_tokens(base_input, toks))
                tail = [float(x) for x in lps[-len(toks) :] if x is not None]
                return sum(tail) if tail else -20.0

            lp_a, lp_b = await asyncio.gather(_lp_choice("A"), _lp_choice("B"))
            return pairwise_logprobs_to_win_prob(lp_a, lp_b)

        p_ab, p_ba = await asyncio.gather(_once(img_a, img_b), _once(img_b, img_a))
        return 0.5 * (p_ab + (1.0 - p_ba))

    async def evaluate(
        self,
        png_bytes: bytes,
        prompt: str,
        references: list[ReferenceImage] | None = None,
    ) -> VerifierOutput:
        """Run orthogonal criteria confidence scoring + optional symmetric pairwise comparisons."""
        crit_tasks = [
            self._score_single_criterion(png_bytes, prompt, key)
            for key in self.config.criteria
            if key in CRITERIA_RUBRICS
        ]
        crit_values = await asyncio.gather(*crit_tasks)
        criteria_scores = {
            k: round(v, 4) for k, v in zip(self.config.criteria, crit_values, strict=False)
        }
        criteria_mean = (
            sum(criteria_scores.values()) / len(criteria_scores) if criteria_scores else 0.0
        )

        pairwise_win_rate: float | None = None
        pairwise_details: list[dict[str, Any]] = []

        if references:
            ref_wins: list[float] = []
            for ref in references:
                ref_bytes = ref.read_bytes()
                if self.config.pairwise_symmetric:
                    p_ab, p_ba = await asyncio.gather(
                        self._pairwise_once(png_bytes, ref_bytes, prompt),
                        self._pairwise_once(ref_bytes, png_bytes, prompt),
                    )
                    # Candidate is A in first call, B in second call
                    win_prob = 0.5 * (p_ab + (1.0 - p_ba))
                else:
                    win_prob = await self._pairwise_once(png_bytes, ref_bytes, prompt)
                ref_wins.append(win_prob)
                pairwise_details.append({"ref_id": ref.id, "win_prob": round(win_prob, 4)})
            pairwise_win_rate = sum(ref_wins) / len(ref_wins)

        return VerifierOutput(
            criteria_scores=criteria_scores,
            criteria_mean=round(criteria_mean, 4),
            pairwise_win_rate=round(pairwise_win_rate, 4) if pairwise_win_rate is not None else None,
            pairwise_details=pairwise_details,
        )
