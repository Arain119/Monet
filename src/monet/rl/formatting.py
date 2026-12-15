"""Native Inkling-2-Mini multimodal chat formatting and response parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tinker import types

BOS = "<|begin_of_text|>"
MSG_SYS = "<|message_system|>"
MSG_USER = "<|message_user|>"
MSG_MODEL = "<|message_model|>"
END_MSG = "<|end_message|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_IMAGE = "<|content_image|>"
CONTENT_THINK = "<|content_thinking|>"
END_SAMPLING = "<|content_model_end_sampling|>"


@dataclass
class ImagePart:
    data: bytes
    format: str = "png"
    expected_tokens: int | None = None


@dataclass
class TextPart:
    text: str


MessagePart = TextPart | ImagePart


class InklingFormatter:
    """
    Constructs tinker.types.ModelInput sequences matching Inkling-2-Mini's native
    multimodal special-token format (verified on Windows without requiring tml-renderers).
    """

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.stop_token_id: int = int(tokenizer.convert_tokens_to_ids(END_SAMPLING))
        self.end_msg_id: int = int(tokenizer.convert_tokens_to_ids(END_MSG))
        self.stop_token_ids: list[int] = [self.stop_token_id, self.end_msg_id]

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def build_model_input(
        self,
        messages: list[tuple[str, list[MessagePart]]],
        *,
        add_generation_prompt: bool = True,
        allow_thinking: bool = False,
        assistant_prefix: str = "",
    ) -> types.ModelInput:
        """
        Convert structured multimodal messages into a Tinker ModelInput.
        Each message is (role, parts) where role in {'system', 'user', 'assistant'}.
        """
        chunks: list[types.ModelInputChunk] = []
        text_buf: list[str] = [BOS]

        def _flush_text() -> None:
            if not text_buf:
                return
            joined = "".join(text_buf)
            text_buf.clear()
            if joined:
                toks = self.encode_text(joined)
                if toks:
                    chunks.append(types.EncodedTextChunk(tokens=toks))

        role_map = {
            "system": MSG_SYS,
            "user": MSG_USER,
            "assistant": MSG_MODEL,
        }

        for role, parts in messages:
            text_buf.append(role_map[role])
            for part in parts:
                if isinstance(part, TextPart):
                    text_buf.append(CONTENT_TEXT)
                    text_buf.append(part.text)
                elif isinstance(part, ImagePart):
                    text_buf.append(CONTENT_IMAGE)
                    _flush_text()
                    chunks.append(
                        types.ImageChunk(
                            data=part.data,
                            format=part.format,
                            expected_tokens=part.expected_tokens,
                        )
                    )
            text_buf.append(END_MSG)

        if add_generation_prompt:
            text_buf.append(MSG_MODEL)
            if allow_thinking:
                text_buf.append(CONTENT_THINK)
            else:
                text_buf.append(CONTENT_TEXT)
            if assistant_prefix:
                text_buf.append(assistant_prefix)

        _flush_text()
        return types.ModelInput(chunks=chunks)

    def append_tokens(self, model_input: types.ModelInput, tokens: list[int]) -> types.ModelInput:
        """Append raw token IDs to the end of a ModelInput (for compute_logprobs or Datum assembly)."""
        chunks = list(model_input.chunks)
        if tokens:
            chunks.append(types.EncodedTextChunk(tokens=list(tokens)))
        return types.ModelInput(chunks=chunks)

    def decode_response_text(self, tokens: list[int]) -> tuple[str, str]:
        """
        Decode generated tokens into (thinking_text, final_text).
        Handles models that emit <|content_thinking|>...<|content_text|>...
        """
        raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
        for stop_tok in (END_SAMPLING, END_MSG, "<|endoftext|>"):
            raw = raw.replace(stop_tok, "")

        if CONTENT_TEXT in raw:
            parts = raw.split(CONTENT_TEXT)
            thinking = parts[0].replace(CONTENT_THINK, "").strip()
            final = CONTENT_TEXT.join(parts[1:]).strip()
            return thinking, final
        return "", raw.replace(CONTENT_THINK, "").strip()
