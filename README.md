English | [简体中文](README_ZH.md)

# Monet

**Monet** is an end-to-end multimodal code-based watercolor painter, inspired by **Surya Narreddi ([surya.website/work](https://surya.website/work))**.

Built on the open-source multimodal model **`thinkingmachines/Inkling-2-Mini`** (trained with SFT + multi-turn GSPO RLVR on the Tinker free tier) and a **`p5.js v2 + p5.brush` (WebGL)** physical watercolor sandbox, Monet paints like a human watercolorist through **pure-delta multi-turn layering** (`wash → render → inspect → glaze → <finish/>`), creating watercolor paintings stroke by stroke with executable code.

![Monet Studio Screencast](docs/assets/studio_timelapse_balloons.gif)

---

## Gallery

### Zero-Shot Unseen Subject Triptych
![Monet Zero-Shot Triptych](docs/assets/zero_shot_triptych.png)

### Benchmark Showcase (Mean PickScore 20.42)
![Monet Benchmark Showcase](docs/assets/benchmark_showcase_3x2.png)

> For a deep dive into the architecture and training details, read the **Technical Blog: [docs/blog_en.md](docs/blog_en.md)** (also available in [简体中文](docs/blog.md)).

---

## Key Features

- **Physical Watercolor Sandbox & Full-Bleed Contract**: Runs `p5.js v2 + p5.brush` (WEBGL) inside headless Chromium via Playwright on a `768 × 768` cold-pressed cotton paper surface, simulating pigment diffusion, wet-on-wet washes, and dry-brush accents.
- **Pure-Delta Multi-Turn Visual Loop**: Outputs only incremental layer code per turn while observing the rendered canvas after each pass—progressing from atmospheric washes to primary forms, transparent glazes, shadow anchors, and final accents (`<finish/>`) with built-in anti-repetition checks.
- **Multiplicative Subject-Gated GSPO RLVR**: Combines multimodal subject fidelity gating, local GPU PickScore aesthetic scoring, and symmetric pairwise comparisons so the model learns both prompt faithfulness and watercolor craft.
- **Unified Modular Architecture**: Decouples the underlying serving/training backend via `PolicyBackend`, sharing a single multi-turn message protocol (`episode.py`) and rendering pipeline across SFT, RLVR, and inference.
- **Studio-Grade Screencast Engine**: Hooks live `p5.brush` stroke metadata to render 1280×720 digital watercolor studio timelapses with an active HSV color wheel, coordinate tracking rulers, Navigator minimap, layer stack, and action history.

---

## Quick Start

### 1. Environment Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
# Clone the repository
git clone https://github.com/Arain119/Monet.git
cd Monet

# Install dependencies (including dev tools & local PickScore aesthetic scorer)
uv sync --extra dev --extra local-aesthetic

# Install Playwright Chromium for WebGL watercolor rendering
uv run playwright install chromium

# Configure environment variables (fill in TINKER_API_KEY as needed)
cp .env.example .env
```

Verify the test suite:

```bash
uv run pytest tests -q
```

### 2. Freeform Watercolor Painting (with Optional Studio Screencast)

`scripts/paint.py` reads `runs/ACTIVE_CHECKPOINT.json` by default after training, or accepts `--sampler-path` directly (requires `TINKER_API_KEY` in `.env`):

```bash
# Paint a custom prompt and record a 720p studio screencast
uv run python scripts/paint.py \
  --prompt "Watercolor painting of a cozy lighthouse on misty cliffs at sunrise" \
  --title "Sunrise Lighthouse" \
  --out-dir runs/my_art \
  --record
```

Batch painting via `--prompts-json`:

```bash
uv run python scripts/paint.py \
  --prompts-json runs/gallery/prompts.json \
  --out-dir runs/gallery \
  --beams 2,2,2,1 --studies 2 --max-steps 5
```

### 3. Record Studio Screencasts for Existing Paintings

```bash
uv run python scripts/record_timelapse.py \
  --eval-dir runs/evals/monet_showcase12 \
  --out-dir runs/videos \
  --ids p10,p09,p03
```

### 4. Reproduce Training from Scratch (SFT + GSPO RLVR)

```bash
# 1) Fetch public-domain museum watercolor reference pool
uv run python scripts/fetch_masterpiece_pool.py

# 2) Multi-turn SFT warm-start
uv run python scripts/sft.py

# 3) Multi-turn GSPO RLVR training
uv run python scripts/train.py --steps 10 --batch-size 2 --group-size 6

# 4) 12-prompt benchmark evaluation
uv run python scripts/eval.py --beams 2,3,2,1 --studies 3
```

---

## Open-Source Model Weights (ModelScope & Hugging Face)

The final SOTA LoRA adapter is open-sourced on both ModelScope and Hugging Face and can be loaded offline with `transformers + peft`, `vLLM`, or `SGLang` (see `models/README.md` for local usage):

- **Base Model**: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Monet RLVR LoRA Adapter**:
  - ModelScope: [`Arain119/Monet`](https://www.modelscope.cn/models/Arain119/Monet)
  - Hugging Face: [`Arain119/Monet`](https://huggingface.co/Arain119/Monet)
  - Config: GSPO step 8, `r=32`, `lora_alpha=32`, `target_modules="all-linear"`

---

## Project Structure

```text
src/monet/
├── config.py              # Global configuration & free-tier guardrails
├── prompts/               # Multi-turn painting prompts & watercolor guidelines
├── renderer/              # Playwright + p5.js + p5.brush WebGL sandbox
├── verifier/              # Local PickScore, multimodal semantic gate & pairwise judge
└── rl/
    ├── backend.py         # Unified PolicyBackend protocol
    ├── episode.py         # Shared multi-turn message builder & anti-repetition guard
    ├── inference.py       # Visual-guided multi-turn beam search engine
    ├── trainer.py         # Multi-turn GSPO RLVR training loop
    └── tinker_client.py   # Tinker gateway implementation
scripts/
├── sft.py                 # Multi-turn SFT warm-start training
├── train.py               # Multi-turn GSPO RLVR entry point
├── eval.py                # 12-prompt benchmark evaluation & visualization
├── paint.py               # General-purpose freeform painting CLI
└── record_timelapse.py    # 1280x720 studio screencast recorder
docs/
├── blog_en.md             # Technical blog (English)
├── blog.md                # Technical blog (简体中文)
└── assets/                # Gallery images, benchmark boards & screencast GIF
```

---

## Acknowledgements

- **[Surya Narreddi](https://surya.website/work)**: Pioneering inspiration on code-based watercolor painting with RLVR.
- **[p5.brush](https://github.com/acamposuribe/p5.brush)** (Alejandro Campos Uribe): Expressive WebGL watercolor and brush physics engine.
- **Thinking Machines Lab**: Open-source `Inkling-2-Mini` multimodal model and Tinker RL platform.
