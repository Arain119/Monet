"""Read-only probe for Tinker free-tier capabilities, multimodal ImageChunk, and logprobs."""

from __future__ import annotations

import io
import os
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageDraw
import tinker
from tinker import types
from transformers import AutoTokenizer


def make_test_png() -> bytes:
    img = Image.new("RGB", (128, 128), color=(246, 241, 232))
    draw = ImageDraw.Draw(img)
    draw.ellipse((24, 24, 104, 104), fill=(214, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")

    if not os.getenv("TINKER_API_KEY"):
        print("ERROR: TINKER_API_KEY not found in .env or environment.")
        return 1

    print(f"tinker version: {getattr(tinker, '__version__', 'unknown')}")

    rest = tinker.RestClient()
    caps = rest.get_server_capabilities().result()
    models = [m.model_name for m in caps.supported_models]
    free_models = [m for m in models if m.endswith(":free")]
    print(f"Total supported models: {len(models)}")
    print("Free-tier models:", free_models)
    if not free_models:
        return 2

    target_model = os.getenv("MONET_BASE_MODEL", free_models[0])
    assert target_model in free_models, f"{target_model} is not in free_models!"
    print(f"Testing free-tier model: {target_model}")

    service = tinker.ServiceClient()
    tc = service.create_lora_training_client(base_model=target_model, rank=16).result()
    info = tc.get_info()
    tokenizer_id = info.model_data.tokenizer_id
    print(f"TrainingClient ready. tokenizer_id={tokenizer_id}")

    tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    sc = service.create_sampling_client(base_model=target_model)

    # Test 1: Text sampling with reasoning_effort="none"
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": "Reply with one single word: watercolor"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    stop_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    res = sc.sample(
        prompt=types.ModelInput.from_ints(prompt_ids),
        num_samples=1,
        sampling_params=types.SamplingParams(max_tokens=32, temperature=0.1, stop=[stop_id]),
    ).result()
    seq = res.sequences[0]
    print(
        f"[Test 1: Text sample] decoded={tok.decode(seq.tokens, skip_special_tokens=True)!r}, "
        f"len={len(seq.tokens)}, has_logprobs={seq.logprobs is not None}"
    )

    # Test 2: compute_logprobs on candidate score tokens ("1".."5")
    score_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Rate the word 'sunset' from 1 to 5. Reply with ONLY one digit (1, 2, 3, 4, or 5)."}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    score_ids = tok.encode(score_prompt, add_special_tokens=False)
    digit_lps = {}
    for d in ["1", "2", "3", "4", "5"]:
        d_toks = tok.encode(d, add_special_tokens=False)
        lp = sc.compute_logprobs(types.ModelInput.from_ints(score_ids + d_toks)).result()
        digit_lps[d] = round(float(lp[-1]), 4)
    print(f"[Test 2: compute_logprobs digits 1..5] {digit_lps}")

    # Test 3: Multimodal ImageChunk sampling using Inkling-2-Mini special token <|content_image|>
    png_bytes = make_test_png()
    prefix_str = (
        "<|begin_of_text|><|message_user|><|content_image|>"
    )
    suffix_str = (
        "<|content_text|>What color is the circle in this image? Reply in 2 words."
        "<|end_message|><|message_model|><|content_text|>"
    )
    mm_in = types.ModelInput(
        chunks=[
            types.EncodedTextChunk(tokens=tok.encode(prefix_str, add_special_tokens=False)),
            types.ImageChunk(data=png_bytes, format="png"),
            types.EncodedTextChunk(tokens=tok.encode(suffix_str, add_special_tokens=False)),
        ]
    )
    mm_res = sc.sample(
        prompt=mm_in,
        num_samples=1,
        sampling_params=types.SamplingParams(max_tokens=32, temperature=0.1, stop=[stop_id]),
    ).result()
    mm_decoded = tok.decode(mm_res.sequences[0].tokens, skip_special_tokens=True)
    print(f"[Test 3: Multimodal ImageChunk] decoded={mm_decoded!r}")

    # Test 4: Multimodal compute_logprobs
    mm_lp_in = types.ModelInput(
        chunks=[
            types.EncodedTextChunk(tokens=tok.encode(prefix_str, add_special_tokens=False)),
            types.ImageChunk(data=png_bytes, format="png"),
            types.EncodedTextChunk(
                tokens=tok.encode(
                    "<|content_text|>Is the circle red? Reply ONLY Yes or No."
                    "<|end_message|><|message_model|><|content_text|>Yes",
                    add_special_tokens=False,
                )
            ),
        ]
    )
    mm_lp = sc.compute_logprobs(mm_lp_in).result()
    print(f"[Test 4: Multimodal compute_logprobs] P('Yes') logprob={mm_lp[-1]:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
