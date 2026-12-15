[English](blog_en.md) | [简体中文](blog.md)

# Monet: Teaching Multimodal Language Models to Paint Watercolor Stroke by Stroke with Code

> Instead of diffusion models or pixel-level denoising, Monet enables a multimodal language model to write executable `p5.js + p5.brush` code and paint iteratively like a human watercolorist: **wash → observe → glaze → refine → `<finish/>`**.

![Monet Studio Timelapse](assets/studio_timelapse_balloons.gif)

---

## 1. Motivation & Acknowledgements

In an era dominated by pixel-based diffusion models, **Surya Narreddi ([surya.website/work](https://surya.website/work))** introduced an inspiring research direction: training language models with Reinforcement Learning with Verifiable Rewards (RLVR) to paint not by predicting pixels directly, but by writing `p5.brush` code on a physically simulated watercolor canvas.

Inspired by Surya Narreddi's pioneering work, we built **Monet** as an open-source project to answer a foundational question: **With zero compute budget (using only the Tinker free tier with `Inkling-2-Mini` LoRA), how can we design a unified, principled multi-turn RL system from first principles so a model genuinely learns layered watercolor techniques and generalizes to unseen subjects?**

Through systematic design and training, Monet achieves a **Mean PickScore of 20.42** (peaking at **21.67**) across a 12-prompt benchmark suite and demonstrates consistent watercolor texture and compositional control on completely unseen zero-shot prompts (hot air balloons over a sunrise canyon, an aurora-lit snowy cabin, and sunflowers in a cobalt vase).

![Monet Benchmark Showcase](assets/benchmark_showcase_3x2.png)

---

## 2. Core Design

Monet follows a simple principle: **translate a human watercolorist's intuition into clear, verifiable, and optimizable mathematical and engineering contracts for a language model.** The system comprises five tightly coupled components.

### 1. Physical Watercolor Medium & Full-Bleed Canvas Contract

Pixel-prediction models excel at texture synthesis, yet struggle to explain stroke order and artistic intent. Monet defines its action space on top of **`p5.js v2 + p5.brush` (WEBGL)**:

- **Cold-Pressed Cotton Paper Base**: Fixed to a `768 × 768` warm off-white cold-pressed paper surface (`#F6F1E8`). Every `brush.fill()`, `brush.fillBleed()`, `brush.polygon()`, and `brush.spline()` call undergoes real pigment diffusion, edge pooling, and paper-grain granulation in the browser sandbox.
- **Full-Bleed Canvas Contract**: Because `p5.brush` strokes naturally bleed inward and outward, atmospheric background washes are anchored beyond canvas bounds to ensure seamless, borderless full-bleed compositions, while distinguishing **wet-on-wet washes** (soft skies, mist, water reflections) from **wet-on-dry geometric discipline** (crisp architectural edges, stems, hulls, and shadow anchors).

### 2. Pure-Delta Multi-Turn Visual Loop (Incremental Layering)

Human watercolorists rarely finish a painting in one pass; instead, they follow a **light-to-dark, large-to-small, wet-to-dry** glazing workflow. Monet models each painting as a multimodal MDP of up to 5 turns:

```text
Prompt ──▶ [Layer 1: Atmospheric Wash] ──▶ WebGL Render ──▶ Model observes current canvas
                                                                     │
  ◀────────────── Append pure-delta layer (no rewriting) ◀───────────┘
  │
  ├──▶ Layer 2: Primary Subject Form
  ├──▶ Layer 3: Transparent Glazing & Volume
  ├──▶ Layer 4: Dark Anchors & Grounding Shadows
  └──▶ Layer 5: Crisp Highlights & Accents ──▶ Emit <finish/>
```

- **Pure-Delta Protocol**: On each turn, the model outputs only the **newly added layer** code given the current rendered canvas PNG, rather than regenerating the entire sketch. The sandbox composes all layers sequentially and feeds the updated PNG back into the model's multimodal context.
- **Anti-Repetition Guard**: Layer-level delta verification prevents redundant re-painting across turns, ensuring each pass contributes genuine structural or tonal progression.

### 3. Multiplicative Subject-Gated Dual-Signal GSPO RLVR

Defining "a good painting" is the crux of creative RLVR. Single-metric aesthetic scorers can be gamed—soft abstract color fields may score well aesthetically while ignoring the prompt.

Monet uses **GSPO (Group Sequence Policy Optimization)** with a **multiplicative subject-gated dual-signal reward**:

$$R(x, y) = \mathbb{I}_{\text{valid}}(y) \cdot G_{\text{subject}}(x, I) \cdot \Big( w_{\text{aes}} \cdot S_{\text{aesthetic}}(x, I) + w_{\text{pair}} \cdot S_{\text{pairwise}}(x, I) \Big) - P_{\text{dup}}(y)$$

Each term plays a dedicated role:

1. **Executability Gate $\mathbb{I}_{\text{valid}}(y)$**: Code must run error-free in the headless Chromium WebGL sandbox and produce a valid render.
2. **Multiplicative Subject Gate $G_{\text{subject}}(x, I)$**: A multimodal verifier scores fidelity to the prompt's core subject, spatial layout, and atmosphere. Multiplicative coupling prevents off-topic but pretty washes from receiving high reward, forcing the policy to nail subject structure before refining watercolor aesthetics.
3. **Dual Aesthetic Signals**:
   - **Local Aesthetic Scorer $S_{\text{aesthetic}}$**: Local GPU PickScore evaluation providing fine-grained, low-variance text-image alignment and aesthetic scoring;
   - **Symmetric Pairwise Comparison $S_{\text{pairwise}}$**: Position-swapped (`A vs B` and `B vs A` averaged) pairwise comparisons against reference paintings to sharpen composition and negative space.
4. **Delta Discipline Penalty $P_{\text{dup}}(y)$**: Penalizes cross-layer duplication to encourage concise, progressive layering.

The training pipeline follows a two-stage paradigm—**Multi-Turn SFT Warm-Start → Multi-Turn GSPO RLVR**—unified under the `PolicyBackend` protocol so SFT, RLVR, and inference share the exact same message formatting and rendering pipeline.

### 4. Test-Time Visual-Guided Beam Search

At inference time, Monet leverages executable code + observable visual state via configurable beam search (e.g. `--beams 2,3,2,1`):

- Generates multiple candidate layer branches per turn and renders all of them in the local WebGL sandbox;
- Scores candidate renders with the multimodal verifier and local aesthetic model, retaining the strongest compositions for subsequent glazing passes.

### 5. Stroke-Driven Studio Screencast Engine

Because the policy outputs structured `p5.brush` code, every pigment color, opacity, bleed strength, brush type, and vertex trajectory is directly observable.

[`scripts/record_timelapse.py`](../scripts/record_timelapse.py) hooks `brush.fill / fillBleed / polygon / spline / endShape` metadata during sandbox rendering and renders a 1280×720 digital watercolor studio screencast complete with a live HSV color wheel, coordinate ruler tracking lines, progressive stroke masks, layer stack, and action history.

![Monet Studio Screencast](assets/studio_screencast_frame.png)

---

## 3. Results & Zero-Shot Generalization

### 12-Prompt Quantitative Benchmark

Across 12 evaluation prompts spanning flora, landscapes, still life, animals, and architecture:

| Metric | Value |
| :--- | :---: |
| Mean PickScore | **20.42** (Peak **21.67**) |
| Mean Pairwise vs Reference Pool | **+0.0132** |
| Average Layer Passes | **4.42 passes** |

### Zero-Shot Unseen Subject Triptych

To verify generalization beyond training prompts, we evaluated Monet on three completely unseen subjects:

![Monet Zero-Shot Triptych](assets/zero_shot_triptych.png)

Across *Sunrise Canyon Hot Air Balloons* (`PickScore 20.78`), *Aurora Snowy Cabin* (`PickScore 20.38`), and *Sunflowers in Cobalt Vase* (`PickScore 20.45`), Monet consistently transfers multi-turn atmospheric washes, color harmony, and crisp foreground accents to novel scenes.

---

## 4. Reproducibility & Offline Archival

Although trained on Tinker's free tier, the final model weights are archived in standard open-source formats for long-term offline reproducibility:

- **Base Model**: `thinkingmachines/Inkling-2-Mini`
- **Monet RLVR Adapter**: Standard PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`, `r=32, lora_alpha=32, target_modules="all-linear"`)

Combined with `transformers + peft`, `vLLM`, or `SGLang` and Monet's `PolicyBackend` abstraction, the full painting and screencast pipeline can run independently offline.

---

## 5. Closing & Acknowledgements

Shifting from "predicting pixels" to "writing visual programs inside a closed-loop canvas" turns a multimodal LLM into a transparent digital painter—one that lays down washes, pauses to inspect the paper, and refines details layer by layer.

Special thanks to:
- **Surya Narreddi** ([surya.website/work](https://surya.website/work)) for pioneering code-based watercolor painting with RLVR;
- **Alejandro Campos Uribe** ([`p5.brush`](https://github.com/acamposuribe/p5.brush)) for the expressive WebGL watercolor and brush physics engine;
- **Thinking Machines Lab** for open-sourcing `Inkling-2-Mini` and providing the Tinker RL platform.
