"""Prompt dataset, unified canvas protocol, and curated teacher demonstrations."""

from .dataset import EVAL_PROMPTS, TRAIN_PROMPTS, PromptDataset
from .system_prompts import (
    CANVAS_SYSTEM_PROMPT,
    build_initial_step_prompt,
    build_next_step_prompt,
    extract_tag,
    is_finish_action,
)

__all__ = [
    "CANVAS_SYSTEM_PROMPT",
    "EVAL_PROMPTS",
    "TRAIN_PROMPTS",
    "PromptDataset",
    "build_initial_step_prompt",
    "build_next_step_prompt",
    "extract_tag",
    "is_finish_action",
]
