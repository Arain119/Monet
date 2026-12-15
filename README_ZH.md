[English](README.md) | 简体中文

# Monet

**Monet** 是一个端到端多模态代码水彩画家项目，致敬并启发自 **Surya Narreddi（[surya.website/work](https://surya.website/work)）** 的水彩代码绘画前沿研究。

本项目基于开源多模态模型 **`thinkingmachines/Inkling-2-Mini`**（通过 Tinker 免费层进行 SFT + 多轮 GSPO RLVR 训练）与 **`p5.js v2 + p5.brush`（WebGL）** 物理水彩渲染沙盒，让模型像人类画师一样通过**多轮纯增量分层作画**（`落笔 → 渲染 → 视觉审视 → 罩染细化 → <finish/>`），用可执行代码一笔一画创作水彩画作。

![Monet Studio 实时作画录屏](docs/assets/studio_timelapse_balloons.gif)

---

## 作品展厅

### 零样本未见题材三联精选
![Monet 零样本未见题材三联水彩](docs/assets/zero_shot_triptych.png)

### 基准评测精选作品（Mean PickScore 20.42）
![Monet 精选水彩作品集](docs/assets/benchmark_showcase_3x2.png)

> 深度技术原理解析请阅读 **技术博客：[docs/blog.md](docs/blog.md)**（英文版：[docs/blog_en.md](docs/blog_en.md)）。

---

## 核心特性

- **物理水彩沙盒与全出血画布契约**：基于 Playwright 无头 Chromium 运行 `p5.js v2 + p5.brush`（WEBGL），在 `768 × 768` 冷压棉纸上真实模拟颜料扩散、湿画法晕染与干湿结合笔触。
- **纯增量多轮视觉闭环**：每轮仅输出新增图层代码并实时回看渲染画布，依次完成大气铺底、主体塑造、透明罩染、暗部锚定与点睛落款（`<finish/>`），内置图层增量防重复保护。
- **乘性主体门控双信号 GSPO RLVR**：将多模态主体忠实度门控与本地 GPU PickScore 美学打分、同题对称成对比较相结合，兼顾“画得对”与“画得美”。
- **统一模块化架构**：通过 `PolicyBackend` 协议解耦底层推理/训练后端，SFT、RLVR 与推理共享统一的 `episode.py` 多轮消息协议与渲染管线。
- **高拟真画室级作画录屏引擎**：直接钩取真实 `p5.brush` 笔触元数据，生成 1280×720 专业数字水彩工作台录屏（实时 HSV 色轮、像素标尺追踪红线、Navigator 小窗、图层面板与操作历史）。

---

## 快速开始

### 1. 环境准备

本项目基于 Python 3.12+，推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理虚拟环境与依赖，并安装 Playwright Chromium 无头浏览器用于 WebGL 水彩渲染：

```bash
# 克隆仓库
git clone https://github.com/Arain119/Monet.git
cd Monet

# 安装基础依赖（含开发测试与本地 PickScore 美学评估可选依赖）
uv sync --extra dev --extra local-aesthetic

# 安装 Playwright Chromium 浏览器内核
uv run playwright install chromium

# 配置环境变量（按需填入 TINKER_API_KEY）
cp .env.example .env
```

验证测试套件是否正常通过：

```bash
uv run pytest tests -q
```

### 2. 自由命题水彩作画（支持一键录屏）

`scripts/paint.py` 默认读取训练后生成的 `runs/ACTIVE_CHECKPOINT.json` 中的检查点，也可以通过 `--sampler-path` 显式指定 Tinker 采样器权重路径（需在 `.env` 中配置 `TINKER_API_KEY`）：

```bash
# 画一幅自定义题材的水彩画，并自动录制 720p 画室软件录屏
uv run python scripts/paint.py \
  --prompt "Watercolor painting of a cozy lighthouse on misty cliffs at sunrise" \
  --title "Sunrise Lighthouse" \
  --out-dir runs/my_art \
  --record
```

也支持通过 `--prompts-json` 批量创作画集：

```bash
uv run python scripts/paint.py \
  --prompts-json runs/gallery/prompts.json \
  --out-dir runs/gallery \
  --beams 2,2,2,1 --studies 2 --max-steps 5
```

### 3. 为任意画作录制高拟真画室录屏

```bash
uv run python scripts/record_timelapse.py \
  --eval-dir runs/evals/monet_showcase12 \
  --out-dir runs/videos \
  --ids p10,p09,p03
```

### 4. 从零复现训练（SFT + GSPO RLVR）

```bash
# 1) 拉取公共领域博物馆水彩参考图池（用于对称成对比较与本地美学打分）
uv run python scripts/fetch_masterpiece_pool.py

# 2) 多轮 SFT 热启动训练
uv run python scripts/sft.py

# 3) 多轮 GSPO RLVR 训练
uv run python scripts/train.py --steps 10 --batch-size 2 --group-size 6

# 4) 12 题基准评测
uv run python scripts/eval.py --beams 2,3,2,1 --studies 3
```

---

## 离线模型归档（ModelScope & Hugging Face 开源，完全脱离 Tinker 可用）

最终 SOTA LoRA 权重已同时开源至 ModelScope 与 Hugging Face，并可与开源基座模型配合在本地通过 `transformers + peft` 或 `vLLM` / `SGLang` 独立加载使用（本地归档说明见 `models/README.md`）：

- **基座模型**：[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Monet RLVR LoRA 适配器**：
  - ModelScope：[`Arain119/Monet`](https://www.modelscope.cn/models/Arain119/Monet)
  - Hugging Face：[`Arain119/Monet`](https://huggingface.co/Arain119/Monet)
  - 规格：GSPO step 8，`r=32`, `lora_alpha=32`, `target_modules="all-linear"`

---

## 项目结构

```text
src/monet/
├── config.py              # 全局配置与免费层护栏
├── prompts/               # 统一多轮绘画提示词与水彩构图规范
├── renderer/              # Playwright + p5.js + p5.brush WebGL 渲染沙盒
├── verifier/              # 本地 PickScore 美学评估、多模态语义门控与对称成对比较
└── rl/
    ├── backend.py         # 统一 PolicyBackend 抽象协议
    ├── episode.py         # 共享多轮消息构建、Datum 组装与防复读检测
    ├── inference.py       # 视觉引导多轮束搜索推理引擎
    ├── trainer.py         # 多轮 GSPO RLVR 训练循环
    └── tinker_client.py   # Tinker 云端网关封装
scripts/
├── sft.py                 # 多轮 SFT 热启动训练
├── train.py               # 多轮 GSPO RLVR 训练入口
├── eval.py                # 12 题基准评测与可视化汇总
├── paint.py               # 通用自由命题水彩创作 CLI
└── record_timelapse.py    # 1280x720 高拟真画室软件录屏引擎
docs/
├── blog.md                # 技术博客（简体中文）
├── blog_en.md             # 技术博客（English）
└── assets/                # 展厅画作、基准拼图与录屏动图
```

---

## 致谢（Acknowledgements）

- **[Surya Narreddi](https://surya.website/work)**：本项目深受其代码水彩与 RLVR 系列研究的启发与指引。
- **[p5.brush](https://github.com/acamposuribe/p5.brush)**（Alejandro Campos Uribe）：提供了自然优美的 WebGL 水彩与笔刷物理模拟引擎。
- **Thinking Machines Lab**：提供了开源多模态模型 `Inkling-2-Mini` 与 Tinker 强化学习训练平台。
