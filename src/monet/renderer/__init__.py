"""Headless Playwright + p5.js v2 + p5.brush (WebGL) sandbox renderer."""

from .pool import (
    RenderResult,
    SketchRendererPool,
    compose_layered_sketch,
    extract_js_code,
    overlay_coordinate_grid,
)

__all__ = [
    "RenderResult",
    "SketchRendererPool",
    "compose_layered_sketch",
    "extract_js_code",
    "overlay_coordinate_grid",
]
