"""Unit tests for the local p5.js v2 + p5.brush (WebGL) Playwright sandbox renderer."""

from __future__ import annotations

import pytest

from monet.config import RendererConfig
from monet.renderer import (
    SketchRendererPool,
    compose_layered_sketch,
    extract_js_code,
    overlay_coordinate_grid,
)

VALID_WATERCOLOR_SKETCH = """
function setup() {
  createCanvas(512, 512, WEBGL);
  background('#f6f1e8');
  randomSeed(42);
  noiseSeed(42);
  brush.scaleBrushes(1.8);

  brush.noStroke();
  brush.fill('#e07a5f', 95);
  brush.fillBleed(0.28, 'out');
  brush.fillTexture(0.55, 0.35);
  brush.circle(0, 0, 120);

  brush.fill('#3d405b', 80);
  brush.fillBleed(0.2, 'out');
  brush.polygon([
    [-120, 80],
    [0, 150],
    [130, 60],
    [20, 10]
  ]);

  brush.set('HB', '#2b2623', 1.2);
  brush.spline([[-140, -120, 0.4], [0, -40, 1.0], [140, 110, 0.3]], 0.5);
  noLoop();
}
"""

NO_BRUSH_SKETCH = """
function setup() {
  createCanvas(512, 512, WEBGL);
  background('#f6f1e8');
  fill(220, 80, 60);
  circle(0, 0, 180);
  noLoop();
}
"""

SYNTAX_ERROR_SKETCH = """
function setup() {
  createCanvas(512, 512, WEBGL);
  let x = [1, 2, ;
}
"""

BLANK_SKETCH = """
function setup() {
  createCanvas(512, 512, WEBGL);
  background('#f6f1e8');
  brush.noStroke();
  noLoop();
}
"""


def test_extract_js_code_fenced_and_raw() -> None:
    fenced = "Here is my painting:\n```javascript\nfunction setup() {}\n```"
    assert extract_js_code(fenced) == "function setup() {}"
    raw = "function setup() { createCanvas(512, 512, WEBGL); }"
    assert extract_js_code(raw) == raw
    assert extract_js_code("just plain prose without code") == ""


@pytest.mark.asyncio
async def test_renderer_valid_watercolor_and_gates() -> None:
    cfg = RendererConfig(canvas_width=512, canvas_height=512, pool_size=2, timeout_s=15.0)
    async with SketchRendererPool(cfg) as pool:
        res_ok = await pool.render_sketch(VALID_WATERCOLOR_SKETCH)
        assert res_ok.ok, f"Expected valid sketch to succeed, errors={res_ok.errors}"
        assert res_ok.png_bytes is not None and len(res_ok.png_bytes) > 5000
        assert res_ok.uses_brush is True
        assert res_ok.brush_call_count >= 5
        assert res_ok.visual_gate_passed is True
        assert res_ok.non_bg_ratio > 0.05

        res_nobrush = await pool.render_sketch(NO_BRUSH_SKETCH)
        assert res_nobrush.uses_brush is False
        assert res_nobrush.visual_gate_passed is False

        res_err = await pool.render_sketch(SYNTAX_ERROR_SKETCH)
        assert res_err.ok is False
        assert res_err.visual_gate_passed is False

        res_blank = await pool.render_sketch(BLANK_SKETCH)
        assert res_blank.visual_gate_passed is False

        # Verify Stage 3 incremental layered composition + coordinate grid overlay
        layered = compose_layered_sketch(
            [
                "brush.set('HB', '#6e655c', 0.9); brush.noFill(); brush.circle(0, 0, 100);",
                "brush.noStroke(); brush.fill('#e07a5f', 90); brush.fillBleed(0.25, 'out'); brush.circle(0, 0, 95);",
                "brush.set('2B', '#2b2623', 1.1); brush.line(-60, 0, 60, 0);",
            ],
            width=512,
            height=512,
        )
        res_layered = await pool.render_sketch(layered)
        assert res_layered.ok and res_layered.visual_gate_passed and res_layered.png_bytes is not None
        grid_png = overlay_coordinate_grid(res_layered.png_bytes)
        assert len(grid_png) > 5000 and grid_png != res_layered.png_bytes
