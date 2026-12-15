"""Record photorealistic human-painter-style studio screen-capture timelapse videos for Monet artworks.

Renders a 1280x720 (16:9 HD) digital watercolor studio workspace modeled after Rebelle / Photoshop / CSP:
- Top menu bar + contextual brush options bar (live Size, Opacity, Wet Bleed, Paper Grain)
- Far-left vertical tool rail with crisp 2x-supersampled tool icons & live Foreground/Background pigment wells
- Left dock: real continuous HSV Color Wheel + SV square with live moving picker rings, Swatches, and Brush preview
- Center viewport: document tab, top & left pixel rulers with live tracking red indicator lines, soft drop-shadowed
  cold-press cotton paper canvas, realistic watercolor brush-tip cursor, and live X/Y coordinate status bar
- Right dock: live Navigator minimap, Layers stack (eye icons, blend mode, thumbnails, lock icon), and live History log
"""

from __future__ import annotations

import argparse
import asyncio
import colorsys
import io
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from monet.config import MonetConfig
from monet.renderer import SketchRendererPool

_LAYER_RE = re.compile(r"//\s*===\s*Layer\s+(\d+)\s*===")

# Professional dark studio palette (Rebelle / Photoshop / CSP inspired)
BG_CANVAS_WELL = (24, 25, 29)
BG_MENU = (34, 36, 41)
BG_OPTS = (41, 43, 49)
BG_RAIL = (36, 38, 44)
BG_PANEL = (38, 40, 46)
BG_PANEL_HDR = (46, 48, 55)
BG_CARD = (45, 48, 55)
BG_CARD_ACTIVE = (54, 65, 84)
BG_INPUT = (30, 32, 37)
BORDER = (56, 59, 68)
BORDER_DARK = (22, 23, 27)
ACCENT = (86, 152, 244)
ACCENT_SOFT = (64, 114, 186)
RULER_BG = (33, 35, 40)
RULER_TICK = (102, 108, 120)
RULER_INDICATOR = (232, 92, 86)
TEXT_MAIN = (232, 235, 240)
TEXT_DIM = (158, 164, 176)
TEXT_MUTED = (112, 118, 130)


def _inject_studio_hooks(js_code: str, max_ops: int | None = None, record_meta: bool = False) -> str:
    """Instrument a composed Monet sketch to either record per-op metadata or truncate at max_ops."""
    tagged = _LAYER_RE.sub(r"// === Layer \1 ===\n  __monet_layer = \1;", js_code)

    max_val = "1e9" if max_ops is None else str(max_ops)
    rec_flag = "true" if record_meta else "false"
    hook = f"""
  let __monet_ops = 0;
  let __monet_layer = 1;
  const __MONET_MAX_OPS = {max_val};
  const __MONET_REC = {rec_flag};
  let __monet_color = '#4a6078';
  let __monet_opac = 140;
  let __monet_bleed = 0.20;
  let __monet_brush = 'watercolor';
  let __monet_shape_pts = [];
  let __monet_in_shape = false;
  window.__MONET_OPS_META = [];

  const __recOp = (fnName, pts) => {{
    if (!__MONET_REC) return;
    const clean = [];
    for (const p of (pts || [])) {{
      if (Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1])) {{
        clean.push([Math.round(p[0]), Math.round(p[1])]);
      }}
    }}
    window.__MONET_OPS_META.push({{
      op: __monet_ops,
      layer: __monet_layer,
      fn: fnName,
      brush: __monet_brush,
      color: __monet_color,
      opacity: __monet_opac,
      bleed: __monet_bleed,
      pts: clean.slice(0, 28),
    }});
  }};

  const __wrapFill = brush.fill.bind(brush);
  brush.fill = function(c, o) {{
    if (typeof c === 'string') __monet_color = c;
    if (typeof o === 'number') __monet_opac = Math.max(0, Math.min(255, Math.round(o)));
    __monet_brush = 'watercolor';
    return __wrapFill(c, o);
  }};
  if (typeof brush.fillBleed === 'function') {{
    const __wrapBleed = brush.fillBleed.bind(brush);
    brush.fillBleed = function(b, dir) {{
      if (typeof b === 'number') __monet_bleed = Math.max(0, Math.min(1, b));
      return __wrapBleed(b, dir);
    }};
  }}
  if (typeof brush.set === 'function') {{
    const __wrapSet = brush.set.bind(brush);
    brush.set = function(name, c, w) {{
      if (typeof name === 'string') __monet_brush = name;
      if (typeof c === 'string') __monet_color = c;
      return __wrapSet(name, c, w);
    }};
  }}
  if (typeof brush.beginShape === 'function' && typeof brush.vertex === 'function' && typeof brush.endShape === 'function') {{
    const __oBegin = brush.beginShape.bind(brush);
    const __oVert = brush.vertex.bind(brush);
    const __oEnd = brush.endShape.bind(brush);
    brush.beginShape = function(...a) {{
      if (__monet_ops >= __MONET_MAX_OPS) {{ __monet_in_shape = false; return; }}
      __monet_in_shape = true;
      __monet_shape_pts = [];
      return __oBegin(...a);
    }};
    brush.vertex = function(x, y, ...rest) {{
      if (!__monet_in_shape) return;
      __monet_shape_pts.push([x, y]);
      return __oVert(x, y, ...rest);
    }};
    brush.endShape = function(...a) {{
      if (!__monet_in_shape) return;
      __monet_in_shape = false;
      __monet_ops++;
      __recOp('endShape', __monet_shape_pts);
      return __oEnd(...a);
    }};
  }}
  for (const __fn of ['polygon', 'spline', 'line', 'circle', 'rect', 'arc']) {{
    if (typeof brush[__fn] === 'function') {{
      const __orig = brush[__fn].bind(brush);
      brush[__fn] = function(...a) {{
        if (__monet_ops >= __MONET_MAX_OPS) return;
        __monet_ops++;
        let pts = [];
        if (__fn === 'polygon' || __fn === 'spline') pts = Array.isArray(a[0]) ? a[0] : [];
        else if (__fn === 'line') pts = [[a[0], a[1]], [a[2], a[3]]];
        else if (__fn === 'circle' || __fn === 'arc') pts = [[a[0], a[1]]];
        else if (__fn === 'rect') pts = [[a[0], a[1]], [a[0] + (a[2]||0), a[1] + (a[3]||0)]];
        __recOp(__fn, pts);
        return __orig(...a);
      }};
    }}
  }}
"""
    anchor = "const SCENE = {};"
    if anchor in tagged:
        return tagged.replace(anchor, anchor + hook, 1)
    return tagged.replace("brush.scaleBrushes(1.8);", "brush.scaleBrushes(1.8);" + hook, 1)


async def _extract_ops_metadata(pool: SketchRendererPool, js_code: str) -> list[dict[str, Any]]:
    """Run the instrumented sketch once inside Chromium sandbox to extract exact stroke metadata."""
    instrumented = _inject_studio_hooks(js_code, max_ops=None, record_meta=True)
    assert pool._browser is not None
    context = await pool._browser.new_context(viewport={"width": 768, "height": 768}, device_scale_factor=1)
    page = await context.new_page()

    async def _route_handler(route: Any) -> None:
        url = route.request.url
        if url.startswith(pool._base_url):
            if "/vendor/" in url and "/assets/vendor/" not in url:
                await route.continue_(url=url.replace("/vendor/", "/assets/vendor/", 1))
            else:
                await route.continue_()
        else:
            await route.abort()

    await page.route("**/*", _route_handler)
    try:
        sandbox_url = f"{pool._base_url}/src/monet/renderer/sandbox.html"
        await page.goto(sandbox_url, wait_until="load", timeout=15000)
        await page.evaluate(
            "([code, w, h]) => window.__MONET_RUN_SKETCH__(code, w, h)",
            [instrumented, 768, 768],
        )
        await page.wait_for_function(
            "() => window.__MONET_STATE__ && window.__MONET_STATE__.done === true",
            timeout=15000,
        )
        meta = await page.evaluate("() => window.__MONET_OPS_META || []")
        return list(meta)
    finally:
        await context.close()


def _hex_to_rgb(hex_str: str, fallback: tuple[int, int, int] = (120, 140, 165)) -> tuple[int, int, int]:
    s = (hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _canvas_to_px(x: float, y: float, size: int = 768) -> tuple[float, float]:
    px = max(8.0, min(size - 8.0, x + size * 0.5))
    py = max(8.0, min(size - 8.0, y + size * 0.5))
    return px, py


def _stroke_path_points(ops_slice: list[dict[str, Any]], canvas_size: int = 768) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for op in ops_slice:
        raw = op.get("pts") or []
        if not raw:
            continue
        if len(raw) <= 4:
            for p in raw:
                pts.append(_canvas_to_px(p[0], p[1], canvas_size))
        else:
            idxs = [0, len(raw) // 3, (2 * len(raw)) // 3, len(raw) - 1]
            for idx in idxs:
                pts.append(_canvas_to_px(raw[idx][0], raw[idx][1], canvas_size))
    if not pts:
        return [(canvas_size * 0.5, canvas_size * 0.5)]
    if len(pts) > 8:
        step = (len(pts) - 1) / 7.0
        pts = [pts[int(round(i * step))] for i in range(8)]
    return pts


def _interp_polyline(pts: list[tuple[float, float]], t: float) -> tuple[float, float]:
    if len(pts) == 1:
        return pts[0]
    t = max(0.0, min(1.0, t))
    seg_f = t * (len(pts) - 1)
    idx = min(len(pts) - 2, int(seg_f))
    local_t = seg_f - idx
    x0, y0 = pts[idx]
    x1, y1 = pts[idx + 1]
    return (x0 + (x1 - x0) * local_t, y0 + (y1 - y0) * local_t)


def _spatial_brush_blend(
    img0: Image.Image,
    img1: Image.Image,
    path_pts: list[tuple[float, float]],
    t: float,
) -> tuple[Image.Image, tuple[float, float]]:
    cx, cy = _interp_polyline(path_pts, t)
    if t >= 0.99:
        return img1, (cx, cy)

    w, h = img0.size
    base_alpha = int(255 * (t**1.6) * 0.65)
    mask = Image.new("L", (w, h), base_alpha)
    mdraw = ImageDraw.Draw(mask)
    radius = int(95 + 145 * t)
    steps = max(2, int(t * 10) + 1)
    for s in range(steps):
        st = (s / max(1, steps - 1)) * t
        px, py = _interp_polyline(path_pts, st)
        mdraw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=38))
    return Image.composite(img1, img0, mask), (cx, cy)


def _build_hsv_ring(size: int, thickness: int) -> Image.Image:
    """Pre-render a crisp anti-aliased continuous HSV hue ring (2x supersampled)."""
    s2 = size * 2
    img = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    px = img.load()
    cx = cy = s2 / 2.0
    r_out = s2 / 2.0 - 2.0
    r_in = r_out - thickness * 2.0
    for y in range(s2):
        dy = y - cy
        for x in range(s2):
            dx = x - cx
            dist = math.hypot(dx, dy)
            if r_in - 1.5 <= dist <= r_out + 1.5:
                hue = (math.atan2(dy, dx) / (2.0 * math.pi)) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, 0.92, 0.96)
                # Smooth edge alpha
                alpha = 1.0
                if dist < r_in:
                    alpha = max(0.0, 1.0 - (r_in - dist) / 1.5)
                elif dist > r_out:
                    alpha = max(0.0, 1.0 - (dist - r_out) / 1.5)
                px[x, y] = (int(r * 255), int(g * 255), int(b * 255), int(alpha * 255))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _build_sv_square(size: int, hue: float) -> Image.Image:
    """Render an HSV Saturation-Value square for the active hue."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    denom = max(1, size - 1)
    for y in range(size):
        v = 1.0 - (y / denom)
        for x in range(size):
            s = x / denom
            r, g, b = colorsys.hsv_to_rgb(hue, s, v)
            px[x, y] = (int(r * 255), int(g * 255), int(b * 255))
    return img


def _build_tool_rail_icons(rail_w: int) -> list[Image.Image]:
    """Build 2x-supersampled crisp monochrome studio tool icons (move, lasso, watercolor, dry, water, dropper, eraser, hand, zoom)."""
    icons: list[Image.Image] = []
    sz = 26
    s2 = sz * 2
    col = (210, 214, 224, 255)
    for kind in ("move", "lasso", "brush", "pen", "drop", "picker", "eraser", "hand", "zoom"):
        im = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if kind == "move":
            d.polygon([(14, 8), (14, 40), (22, 32), (30, 44), (35, 41), (27, 29), (38, 29)], fill=col)
        elif kind == "lasso":
            d.ellipse([10, 10, 42, 34], outline=col, width=3)
            d.line([(20, 34), (16, 44), (24, 42)], fill=col, width=3)
        elif kind == "brush":
            # Classic angled watercolor brush icon
            d.line([(18, 34), (40, 12)], fill=col, width=6)
            d.polygon([(10, 42), (16, 28), (24, 36)], fill=col)
        elif kind == "pen":
            d.polygon([(12, 40), (16, 28), (36, 10), (42, 16), (22, 36)], outline=col, width=3)
            d.line([(31, 15), (37, 21)], fill=col, width=3)
        elif kind == "drop":
            d.polygon([(26, 8), (14, 28), (38, 28)], fill=col)
            d.ellipse([14, 20, 38, 44], fill=col)
        elif kind == "picker":
            d.line([(14, 38), (34, 18)], fill=col, width=4)
            d.line([(28, 14), (38, 24)], fill=col, width=4)
            d.ellipse([32, 10, 42, 20], fill=col)
            d.line([(10, 42), (16, 36)], fill=col, width=3)
        elif kind == "eraser":
            d.polygon([(10, 32), (26, 14), (42, 24), (26, 42)], outline=col, width=3)
            d.line([(18, 23), (34, 33)], fill=col, width=3)
        elif kind == "hand":
            d.rounded_rectangle([14, 22, 38, 42], radius=8, outline=col, width=3)
            for fx in (17, 23, 29, 35):
                d.line([(fx, 12), (fx, 24)], fill=col, width=3)
        elif kind == "zoom":
            d.ellipse([10, 10, 34, 34], outline=col, width=3)
            d.line([(31, 31), (42, 42)], fill=col, width=5)
        icons.append(im.resize((sz, sz), Image.Resampling.LANCZOS))
    return icons


def _draw_eye_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, active: bool) -> None:
    col = TEXT_MAIN if active else TEXT_MUTED
    draw.arc([cx - 7, cy - 4, cx + 7, cy + 4], start=200, end=340, fill=col, width=1)
    draw.arc([cx - 7, cy - 4, cx + 7, cy + 4], start=20, end=160, fill=col, width=1)
    draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=ACCENT if active else col)


def _draw_caret(draw: ImageDraw.ImageDraw, cx: int, cy: int, color: tuple[int, int, int]) -> None:
    """Draw a crisp vector downward triangle caret (avoids missing-glyph boxes)."""
    draw.polygon([(cx - 3, cy - 2), (cx + 3, cy - 2), (cx, cy + 2)], fill=color)


def _draw_lock_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    draw.arc([cx - 3, cy - 6, cx + 3, cy], start=180, end=360, fill=TEXT_MUTED, width=1)
    draw.rounded_rectangle([cx - 4, cy - 2, cx + 4, cy + 4], radius=1, fill=TEXT_MUTED)


def _draw_realistic_brush_cursor(
    frame: Image.Image,
    x: float,
    y: float,
    color_rgb: tuple[int, int, int],
    radius: float,
    painting: bool = True,
) -> None:
    """Draw a sleek studio circular brush reticle + subtle angled wooden watercolor brush nib."""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    r = max(9.0, min(30.0, radius))
    # Outer dark contrast ring + crisp white ring + faint crosshair
    d.ellipse([x - r - 1.2, y - r - 1.2, x + r + 1.2, y + r + 1.2], outline=(18, 20, 24, 185), width=2)
    d.ellipse([x - r, y - r, x + r, y + r], outline=(250, 250, 252, 230), width=1)
    d.line([(x - 4, y), (x + 4, y)], fill=(250, 250, 252, 180), width=1)
    d.line([(x, y - 4), (x, y + 4)], fill=(250, 250, 252, 180), width=1)

    if painting:
        # Soft pigment dab at bristle tip
        d.ellipse([x - 3.5, y - 3.5, x + 3.5, y + 3.5], fill=(*color_rgb, 235), outline=(255, 255, 255, 210), width=1)
        # Tapered watercolor brush: bristle cone -> metallic ferrule -> walnut handle
        d.polygon([(x + 1, y - 1), (x + 7, y - 11), (x + 11, y - 7)], fill=(*color_rgb, 240))
        d.line([(x + 8, y - 8), (x + 17, y - 19)], fill=(196, 200, 208, 245), width=4)  # silver ferrule
        d.line([(x + 16, y - 18), (x + 38, y - 44)], fill=(82, 58, 42, 240), width=5)   # wood handle
        d.line([(x + 17, y - 19), (x + 37, y - 43)], fill=(122, 88, 62, 180), width=2)  # highlight

    frame.paste(Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB"))


class StudioCompositor:
    """Composes photorealistic 1280x720 digital watercolor studio frames."""

    W = 1280
    H = 720
    MENU_H = 26
    OPTS_H = 34
    TOP_H = MENU_H + OPTS_H  # 60
    STATUS_H = 22
    RAIL_W = 42
    LEFT_W = 218
    RIGHT_W = 256
    TAB_H = 24
    RULER_T = 16
    CANVAS_DRAW_SIZE = 576

    def __init__(self, title: str, total_passes: int, total_ops: int) -> None:
        self.title = title
        self.total_passes = total_passes
        self.total_ops = total_ops

        self.work_x0 = self.RAIL_W + self.LEFT_W
        self.work_x1 = self.W - self.RIGHT_W
        self.work_y0 = self.TOP_H + self.TAB_H
        self.work_y1 = self.H - self.STATUS_H

        avail_w = (self.work_x1 - self.work_x0) - self.RULER_T
        avail_h = (self.work_y1 - self.work_y0) - self.RULER_T
        self.canvas_x = self.work_x0 + self.RULER_T + (avail_w - self.CANVAS_DRAW_SIZE) // 2
        self.canvas_y = self.work_y0 + self.RULER_T + (avail_h - self.CANVAS_DRAW_SIZE) // 2

        self.f_menu = _load_font(12, bold=False)
        self.f_brand = _load_font(12, bold=True)
        self.f_ui = _load_font(12, bold=False)
        self.f_ui_b = _load_font(12, bold=True)
        self.f_small = _load_font(11, bold=False)
        self.f_tiny = _load_font(10, bold=False)
        self.f_micro = _load_font(9, bold=False)

        self.layer_names = [
            "Atmospheric Wash",
            "Primary Subject",
            "Glazes & Modeling",
            "Shadow Anchors",
            "Finishing Accents",
        ]

        # Pre-render static chrome, HSV ring, tool icons, and canvas drop shadow
        self.wheel_size = 148
        self.wheel_thick = 16
        self.wheel_cx = self.RAIL_W + self.LEFT_W // 2
        self.wheel_cy = self.TOP_H + 108
        self.sv_size = 76
        self.hsv_ring = _build_hsv_ring(self.wheel_size, self.wheel_thick)
        self.tool_icons = _build_tool_rail_icons(self.RAIL_W)
        self._sv_cache: dict[int, Image.Image] = {}
        self.base_chrome = self._build_static_chrome()

    def _get_sv_square(self, hue: float) -> Image.Image:
        bucket = int(round(hue * 180)) % 180
        if bucket not in self._sv_cache:
            self._sv_cache[bucket] = _build_sv_square(self.sv_size, bucket / 180.0)
        return self._sv_cache[bucket]

    def _build_static_chrome(self) -> Image.Image:
        """Build the static studio shell (menus, tool rail, dock headers, rulers, drop shadow)."""
        base = Image.new("RGB", (self.W, self.H), BG_CANVAS_WELL)
        draw = ImageDraw.Draw(base)

        # 1. Soft Gaussian drop shadow behind canvas
        sh = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        cx0, cy0, cs = self.canvas_x, self.canvas_y, self.CANVAS_DRAW_SIZE
        sd.rectangle([cx0 + 4, cy0 + 8, cx0 + cs + 10, cy0 + cs + 14], fill=(0, 0, 0, 155))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=10))
        base = Image.alpha_composite(base.convert("RGBA"), sh).convert("RGB")
        draw = ImageDraw.Draw(base)

        # 2. Top Menu Bar (26px)
        draw.rectangle([0, 0, self.W, self.MENU_H], fill=BG_MENU)
        draw.line([(0, self.MENU_H), (self.W, self.MENU_H)], fill=BORDER_DARK, width=1)
        for idx, col in enumerate([(230, 96, 86), (236, 186, 72), (88, 192, 102)]):
            mx = 14 + idx * 16
            draw.ellipse([mx - 4, 9, mx + 4, 17], fill=col)
        draw.text((66, 6), "Monet Studio", fill=TEXT_MAIN, font=self.f_brand)
        mx = 158
        for item in ("File", "Edit", "Image", "Layer", "Brush", "Water", "Paper", "View", "Window", "Help"):
            draw.text((mx, 6), item, fill=TEXT_DIM, font=self.f_menu)
            bb = draw.textbbox((0, 0), item, font=self.f_menu)
            mx += (bb[2] - bb[0]) + 16
        right_tag = "Cold-Press 300gsm  ·  WEBGL GPU"
        rb = draw.textbbox((0, 0), right_tag, font=self.f_tiny)
        draw.text((self.W - 14 - (rb[2] - rb[0]), 7), right_tag, fill=TEXT_MUTED, font=self.f_tiny)

        # 3. Options Bar (34px)
        draw.rectangle([0, self.MENU_H + 1, self.W, self.TOP_H], fill=BG_OPTS)
        draw.line([(0, self.TOP_H), (self.W, self.TOP_H)], fill=BORDER_DARK, width=1)

        # 4. Far-left Tool Rail
        draw.rectangle([0, self.TOP_H + 1, self.RAIL_W, self.H - self.STATUS_H], fill=BG_RAIL)
        draw.line([(self.RAIL_W, self.TOP_H + 1), (self.RAIL_W, self.H - self.STATUS_H)], fill=BORDER_DARK, width=1)

        # 5. Left Dock Panel
        lx0 = self.RAIL_W + 1
        lx1 = self.RAIL_W + self.LEFT_W
        draw.rectangle([lx0, self.TOP_H + 1, lx1, self.H - self.STATUS_H], fill=BG_PANEL)
        draw.line([(lx1, self.TOP_H + 1), (lx1, self.H - self.STATUS_H)], fill=BORDER_DARK, width=1)

        # Left Panel Header: Color Wheel
        draw.rectangle([lx0, self.TOP_H + 1, lx1, self.TOP_H + 24], fill=BG_PANEL_HDR)
        draw.line([(lx0, self.TOP_H + 24), (lx1, self.TOP_H + 24)], fill=BORDER_DARK, width=1)
        _draw_caret(draw, lx0 + 13, self.TOP_H + 12, TEXT_DIM)
        draw.text((lx0 + 22, self.TOP_H + 6), "COLOR WHEEL", fill=TEXT_MAIN, font=self.f_tiny)
        draw.text((lx0 + 114, self.TOP_H + 6), "SWATCHES", fill=TEXT_MUTED, font=self.f_tiny)

        # Paste static HSV ring
        wx = self.wheel_cx - self.wheel_size // 2
        wy = self.wheel_cy - self.wheel_size // 2
        base.paste(self.hsv_ring, (wx, wy), self.hsv_ring)

        # Left Panel Second Header: Brush Dynamics
        by_hdr = self.TOP_H + 344
        draw.rectangle([lx0, by_hdr, lx1, by_hdr + 22], fill=BG_PANEL_HDR)
        draw.line([(lx0, by_hdr), (lx1, by_hdr)], fill=BORDER_DARK, width=1)
        draw.line([(lx0, by_hdr + 22), (lx1, by_hdr + 22)], fill=BORDER_DARK, width=1)
        _draw_caret(draw, lx0 + 13, by_hdr + 11, TEXT_DIM)
        draw.text((lx0 + 22, by_hdr + 5), "WATERCOLOR DYNAMICS", fill=TEXT_MAIN, font=self.f_tiny)

        # 6. Right Dock Panel
        rx0 = self.W - self.RIGHT_W
        draw.rectangle([rx0, self.TOP_H + 1, self.W, self.H - self.STATUS_H], fill=BG_PANEL)
        draw.line([(rx0, self.TOP_H + 1), (rx0, self.H - self.STATUS_H)], fill=BORDER_DARK, width=1)

        # Right Header 1: Navigator
        draw.rectangle([rx0 + 1, self.TOP_H + 1, self.W, self.TOP_H + 24], fill=BG_PANEL_HDR)
        draw.line([(rx0 + 1, self.TOP_H + 24), (self.W, self.TOP_H + 24)], fill=BORDER_DARK, width=1)
        _draw_caret(draw, rx0 + 13, self.TOP_H + 12, TEXT_DIM)
        draw.text((rx0 + 22, self.TOP_H + 6), "NAVIGATOR", fill=TEXT_MAIN, font=self.f_tiny)

        # Right Header 2: Layers
        ly_hdr = self.TOP_H + 150
        draw.rectangle([rx0 + 1, ly_hdr, self.W, ly_hdr + 22], fill=BG_PANEL_HDR)
        draw.line([(rx0 + 1, ly_hdr), (self.W, ly_hdr)], fill=BORDER_DARK, width=1)
        draw.line([(rx0 + 1, ly_hdr + 22), (self.W, ly_hdr + 22)], fill=BORDER_DARK, width=1)
        _draw_caret(draw, rx0 + 13, ly_hdr + 11, TEXT_DIM)
        draw.text((rx0 + 22, ly_hdr + 5), "LAYERS", fill=TEXT_MAIN, font=self.f_tiny)
        draw.text((rx0 + 82, ly_hdr + 5), "CHANNELS", fill=TEXT_MUTED, font=self.f_tiny)

        # Right Header 3: History
        hy_hdr = self.H - self.STATUS_H - 122
        draw.rectangle([rx0 + 1, hy_hdr, self.W, hy_hdr + 22], fill=BG_PANEL_HDR)
        draw.line([(rx0 + 1, hy_hdr), (self.W, hy_hdr)], fill=BORDER_DARK, width=1)
        draw.line([(rx0 + 1, hy_hdr + 22), (self.W, hy_hdr + 22)], fill=BORDER_DARK, width=1)
        _draw_caret(draw, rx0 + 13, hy_hdr + 11, TEXT_DIM)
        draw.text((rx0 + 22, hy_hdr + 5), "HISTORY", fill=TEXT_MAIN, font=self.f_tiny)

        # 7. Center Document Tab Bar
        draw.rectangle([self.work_x0 + 1, self.TOP_H + 1, self.work_x1 - 1, self.work_y0], fill=(31, 33, 38))
        draw.line([(self.work_x0 + 1, self.work_y0), (self.work_x1 - 1, self.work_y0)], fill=BORDER_DARK, width=1)
        tab_title = f"{self.title}.mnt  @ 100% (RGB/8)"
        tb = draw.textbbox((0, 0), tab_title, font=self.f_tiny)
        tab_w = min(310, (tb[2] - tb[0]) + 42)
        draw.rectangle([self.work_x0 + 1, self.TOP_H + 2, self.work_x0 + tab_w, self.work_y0], fill=BG_CANVAS_WELL)
        draw.line([(self.work_x0 + 1, self.TOP_H + 2), (self.work_x0 + tab_w, self.TOP_H + 2)], fill=ACCENT, width=2)
        draw.line([(self.work_x0 + tab_w, self.TOP_H + 2), (self.work_x0 + tab_w, self.work_y0)], fill=BORDER_DARK, width=1)
        draw.text((self.work_x0 + 12, self.TOP_H + 7), tab_title, fill=TEXT_MAIN, font=self.f_tiny)
        draw.text((self.work_x0 + tab_w - 16, self.TOP_H + 6), "×", fill=TEXT_MUTED, font=self.f_small)

        # 8. Top & Left Pixel Rulers
        rx_a, rx_b = self.work_x0 + 1, self.work_x1 - 1
        ry_a, ry_b = self.work_y0 + 1, self.work_y1
        draw.rectangle([rx_a, ry_a, rx_b, ry_a + self.RULER_T], fill=RULER_BG)
        draw.rectangle([rx_a, ry_a, rx_a + self.RULER_T, ry_b], fill=RULER_BG)
        draw.line([(rx_a, ry_a + self.RULER_T), (rx_b, ry_a + self.RULER_T)], fill=BORDER_DARK, width=1)
        draw.line([(rx_a + self.RULER_T, ry_a), (rx_a + self.RULER_T, ry_b)], fill=BORDER_DARK, width=1)

        # Ruler ticks aligned to canvas 0..768 px
        scale = self.CANVAS_DRAW_SIZE / 768.0
        for px_val in range(0, 769, 32):
            tx = int(round(self.canvas_x + px_val * scale))
            ty = int(round(self.canvas_y + px_val * scale))
            major = (px_val % 128 == 0)
            tlen = 7 if major else 3
            draw.line([(tx, ry_a + self.RULER_T - tlen), (tx, ry_a + self.RULER_T)], fill=RULER_TICK, width=1)
            draw.line([(rx_a + self.RULER_T - tlen, ty), (rx_a + self.RULER_T, ty)], fill=RULER_TICK, width=1)
            if major and px_val < 768:
                draw.text((tx + 2, ry_a + 1), str(px_val), fill=TEXT_MUTED, font=self.f_micro)

        # 9. Bottom Status Bar
        sy0 = self.H - self.STATUS_H
        draw.rectangle([0, sy0, self.W, self.H], fill=BG_MENU)
        draw.line([(0, sy0), (self.W, sy0)], fill=BORDER_DARK, width=1)

        return base

    def render_frame(
        self,
        canvas_img: Image.Image,
        *,
        active_layer: int,
        stroke_idx: int,
        color_hex: str,
        opacity: int,
        bleed: float,
        brush_name: str,
        recent_colors: list[str],
        layer_thumbs: dict[int, Image.Image],
        history_items: list[str],
        cursor_canvas_xy: tuple[float, float] | None,
        is_complete: bool = False,
    ) -> Image.Image:
        frame = self.base_chrome.copy()
        draw = ImageDraw.Draw(frame)
        rgb = _hex_to_rgb(color_hex)
        h_val, s_val, v_val = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        opac_pct = int(round(opacity / 255.0 * 100))
        brush_sz_px = int(round(18 + bleed * 96))

        # --- 1. Contextual Options Bar (live brush parameters) ---
        oy = self.MENU_H + 7
        is_wet = (brush_name == "watercolor")
        b_label = "Watercolor Round" if is_wet else f"Dry {brush_name.title()}"
        # Brush selector pill
        draw.rounded_rectangle([12, oy, 174, oy + 21], radius=4, fill=BG_INPUT, outline=BORDER, width=1)
        draw.ellipse([19, oy + 5, 29, oy + 15], fill=rgb, outline=(220, 224, 230), width=1)
        draw.text((35, oy + 3), b_label, fill=TEXT_MAIN, font=self.f_small)
        _draw_caret(draw, 163, oy + 11, TEXT_MUTED)

        # Live parameter chips in options bar
        ox = 190
        chips = [
            ("Size", f"{brush_sz_px} px"),
            ("Opacity", f"{opac_pct}%"),
            ("Water", f"{int(round(min(1.0, bleed / 0.5) * 100))}%"),
            ("Pigment", f"{int(round(40 + opac_pct * 0.55))}%"),
            ("Blend", "Multiply" if is_wet else "Normal"),
        ]
        for k, v in chips:
            draw.text((ox, oy + 4), k, fill=TEXT_MUTED, font=self.f_tiny)
            kb = draw.textbbox((0, 0), k, font=self.f_tiny)
            vx = ox + (kb[2] - kb[0]) + 6
            vb = draw.textbbox((0, 0), v, font=self.f_tiny)
            vw = max(44, (vb[2] - vb[0]) + 14)
            draw.rounded_rectangle([vx, oy + 1, vx + vw, oy + 20], radius=3, fill=BG_INPUT, outline=BORDER, width=1)
            draw.text((vx + 7, oy + 4), v, fill=TEXT_MAIN, font=self.f_tiny)
            ox = vx + vw + 14

        # Status pill on right of options bar
        status_pill = "Saved" if is_complete else f"REC  Layer {active_layer}/{self.total_passes}"
        sb = draw.textbbox((0, 0), status_pill, font=self.f_tiny)
        sw = (sb[2] - sb[0]) + 28
        sx = self.W - 14 - sw
        draw.rounded_rectangle(
            [sx, oy + 1, sx + sw, oy + 20],
            radius=10,
            fill=(40, 62, 48) if is_complete else (64, 40, 44),
            outline=(84, 168, 108) if is_complete else (186, 78, 84),
            width=1,
        )
        dot_col = (118, 224, 148) if is_complete else (238, 86, 92)
        draw.ellipse([sx + 8, oy + 7, sx + 14, oy + 13], fill=dot_col)
        draw.text(
            (sx + 19, oy + 4),
            status_pill,
            fill=(164, 236, 184) if is_complete else (245, 168, 172),
            font=self.f_tiny,
        )

        # --- 2. Far-Left Vertical Tool Rail ---
        active_tool_idx = 2 if is_wet else 3  # brush vs pen/dry
        ty = self.TOP_H + 10
        for idx, ico in enumerate(self.tool_icons):
            if idx == active_tool_idx and not is_complete:
                draw.rounded_rectangle([5, ty - 2, self.RAIL_W - 5, ty + 28], radius=5, fill=ACCENT_SOFT, outline=ACCENT, width=1)
            frame.paste(ico, (8, ty), ico)
            ty += 34

        # Foreground / Background overlapping pigment swatches at bottom of rail
        sw_y = self.H - self.STATUS_H - 46
        draw.rectangle([17, sw_y + 12, 34, sw_y + 29], fill=(246, 241, 232), outline=(140, 144, 152), width=1)
        draw.rectangle([7, sw_y + 2, 24, sw_y + 19], fill=rgb, outline=(245, 246, 250), width=1)

        # --- 3. Left Dock: Live HSV Color Wheel + SV Square + Swatches ---
        lx0 = self.RAIL_W + 1
        lx1 = self.RAIL_W + self.LEFT_W
        sv_img = self._get_sv_square(h_val)
        sv_x0 = self.wheel_cx - self.sv_size // 2
        sv_y0 = self.wheel_cy - self.sv_size // 2
        frame.paste(sv_img, (sv_x0, sv_y0))
        draw.rectangle([sv_x0 - 1, sv_y0 - 1, sv_x0 + self.sv_size, sv_y0 + self.sv_size], outline=(24, 25, 29), width=1)

        # Hue indicator ring on wheel
        ring_r = (self.wheel_size / 2.0) - (self.wheel_thick / 2.0) - 1.0
        ang = h_val * 2.0 * math.pi
        hx_pt = self.wheel_cx + math.cos(ang) * ring_r
        hy_pt = self.wheel_cy + math.sin(ang) * ring_r
        draw.ellipse([hx_pt - 6, hy_pt - 6, hx_pt + 6, hy_pt + 6], outline=(20, 20, 24), width=2)
        draw.ellipse([hx_pt - 5, hy_pt - 5, hx_pt + 5, hy_pt + 5], outline=(255, 255, 255), width=2)

        # SV indicator ring inside square
        sx_pt = sv_x0 + s_val * (self.sv_size - 1)
        sy_pt = sv_y0 + (1.0 - v_val) * (self.sv_size - 1)
        draw.ellipse([sx_pt - 5, sy_pt - 5, sx_pt + 5, sy_pt + 5], outline=(20, 20, 24), width=2)
        draw.ellipse([sx_pt - 4, sy_pt - 4, sx_pt + 4, sy_pt + 4], outline=(255, 255, 255), width=2)

        # Active Hex + HSB telemetry bar
        cy = self.wheel_cy + self.wheel_size // 2 + 12
        draw.rounded_rectangle([lx0 + 10, cy, lx1 - 10, cy + 32], radius=5, fill=BG_INPUT, outline=BORDER, width=1)
        draw.rounded_rectangle([lx0 + 15, cy + 5, lx0 + 37, cy + 27], radius=3, fill=rgb, outline=(210, 214, 222), width=1)
        draw.text((lx0 + 44, cy + 4), color_hex.upper(), fill=TEXT_MAIN, font=self.f_ui_b)
        draw.text(
            (lx0 + 44, cy + 18),
            f"H {int(h_val*360)}°  S {int(s_val*100)}%  B {int(v_val*100)}%",
            fill=TEXT_MUTED,
            font=self.f_micro,
        )

        # Recent Swatches grid (3 rows x 7 cols)
        sy = cy + 42
        draw.text((lx0 + 12, sy), "RECENT PALETTE", fill=TEXT_MUTED, font=self.f_micro)
        sy += 15
        sw_sz, sw_gap = 22, 6
        for i in range(21):
            row, col = divmod(i, 7)
            px0 = lx0 + 12 + col * (sw_sz + sw_gap)
            py0 = sy + row * (sw_sz + sw_gap)
            if i < len(recent_colors):
                c_hex = recent_colors[i]
                is_cur = (c_hex.upper() == color_hex.upper())
                draw.rounded_rectangle(
                    [px0, py0, px0 + sw_sz, py0 + sw_sz],
                    radius=3,
                    fill=_hex_to_rgb(c_hex),
                    outline=(245, 246, 250) if is_cur else (66, 70, 80),
                    width=2 if is_cur else 1,
                )
            else:
                draw.rounded_rectangle([px0, py0, px0 + sw_sz, py0 + sw_sz], radius=3, fill=(32, 34, 39), outline=(48, 50, 58), width=1)

        # Watercolor Dynamics section (live brush dab preview + sliders)
        dy = self.TOP_H + 374
        # Live stroke preview box (looks like Rebelle/Photoshop brush preview)
        draw.rounded_rectangle([lx0 + 10, dy, lx1 - 10, dy + 44], radius=5, fill=(244, 239, 230), outline=BORDER, width=1)
        # Render soft tinted watercolor wave inside preview box
        pv = Image.new("RGBA", (lx1 - lx0 - 22, 42), (244, 239, 230, 255))
        pvd = ImageDraw.Draw(pv)
        pw = pv.size[0]
        wave_pts = [(14 + int((pw - 28) * (k / 20.0)), 21 + int(8 * math.sin(k * 0.45))) for k in range(21)]
        pvd.line(wave_pts, fill=(*rgb, max(70, min(220, opacity))), width=max(5, int(6 + bleed * 18)))
        if bleed >= 0.15:
            pv = pv.filter(ImageFilter.GaussianBlur(radius=min(3.0, bleed * 5.0)))
        frame.paste(pv.convert("RGB"), (lx0 + 11, dy + 1))

        dy += 56
        for lbl, val, disp in [
            ("Brush Size", min(1.0, brush_sz_px / 90.0), f"{brush_sz_px} px"),
            ("Flow / Opacity", opacity / 255.0, f"{opac_pct}%"),
            ("Water Bleed", min(1.0, bleed / 0.50), f"{bleed:.2f}"),
            ("Granulation", 0.62 if is_wet else 0.35, "62%" if is_wet else "35%"),
        ]:
            draw.text((lx0 + 12, dy), lbl, fill=TEXT_DIM, font=self.f_tiny)
            db = draw.textbbox((0, 0), disp, font=self.f_tiny)
            draw.text((lx1 - 12 - (db[2] - db[0]), dy), disp, fill=TEXT_MAIN, font=self.f_tiny)
            dy += 15
            bx0, bx1 = lx0 + 12, lx1 - 12
            draw.rounded_rectangle([bx0, dy, bx1, dy + 5], radius=2, fill=BG_INPUT)
            fx = bx0 + int((bx1 - bx0) * max(0.06, min(1.0, val)))
            draw.rounded_rectangle([bx0, dy, fx, dy + 5], radius=2, fill=ACCENT)
            draw.ellipse([fx - 4, dy - 2, fx + 4, dy + 7], fill=TEXT_MAIN, outline=(30, 32, 38), width=1)
            dy += 20

        # --- 4. Right Dock: Navigator + Layers + History ---
        rx0 = self.W - self.RIGHT_W
        # 4a. Navigator preview (108x108 centered)
        nav_sz = 104
        nav_x = rx0 + (self.RIGHT_W - nav_sz) // 2
        nav_y = self.TOP_H + 34
        nav_img = canvas_img.resize((nav_sz, nav_sz), Image.Resampling.BILINEAR)
        frame.paste(nav_img, (nav_x, nav_y))
        # Red viewport box (signature Photoshop/CSP Navigator cue)
        draw.rectangle([nav_x, nav_y, nav_x + nav_sz - 1, nav_y + nav_sz - 1], outline=(224, 72, 72), width=2)
        draw.text((rx0 + 14, nav_y + nav_sz + 3), "100%", fill=TEXT_DIM, font=self.f_micro)

        # 4b. Layers toolbar (Blend mode + Opacity)
        ly = self.TOP_H + 178
        draw.rounded_rectangle([rx0 + 10, ly, rx0 + 132, ly + 20], radius=3, fill=BG_INPUT, outline=BORDER, width=1)
        draw.text((rx0 + 17, ly + 3), "Multiply", fill=TEXT_MAIN, font=self.f_tiny)
        _draw_caret(draw, rx0 + 121, ly + 10, TEXT_MUTED)
        draw.rounded_rectangle([rx0 + 140, ly, self.W - 10, ly + 20], radius=3, fill=BG_INPUT, outline=BORDER, width=1)
        draw.text((rx0 + 147, ly + 3), "Opacity  100%", fill=TEXT_DIM, font=self.f_tiny)
        ly += 26

        # Layer rows (top to bottom)
        for l_idx in range(self.total_passes, 0, -1):
            if l_idx > active_layer and not is_complete:
                continue
            is_act = (l_idx == active_layer) and not is_complete
            row_bg = BG_CARD_ACTIVE if is_act else BG_CARD
            row_bd = ACCENT if is_act else BORDER
            draw.rounded_rectangle([rx0 + 10, ly, self.W - 10, ly + 40], radius=4, fill=row_bg, outline=row_bd, width=1)
            _draw_eye_icon(draw, rx0 + 23, ly + 20, active=True)

            thumb_src = layer_thumbs.get(l_idx, canvas_img if is_act else None)
            if thumb_src is not None:
                th = thumb_src.resize((30, 30), Image.Resampling.BILINEAR)
                frame.paste(th, (rx0 + 38, ly + 5))
            else:
                draw.rectangle([rx0 + 38, ly + 5, rx0 + 68, ly + 35], fill=(246, 241, 232))
            draw.rectangle([rx0 + 38, ly + 5, rx0 + 68, ly + 35], outline=(94, 98, 108), width=1)

            lname = self.layer_names[min(l_idx - 1, len(self.layer_names) - 1)]
            draw.text((rx0 + 76, ly + 6), f"Layer {l_idx} · {lname}", fill=TEXT_MAIN, font=self.f_tiny)
            draw.text((rx0 + 76, ly + 21), "Multiply · 100%" if l_idx > 1 else "Normal · Wash", fill=ACCENT if is_act else TEXT_MUTED, font=self.f_micro)
            ly += 44

        # Locked Cotton Paper Base Layer
        draw.rounded_rectangle([rx0 + 10, ly, self.W - 10, ly + 34], radius=4, fill=(40, 42, 48), outline=BORDER, width=1)
        _draw_eye_icon(draw, rx0 + 23, ly + 17, active=True)
        draw.rectangle([rx0 + 38, ly + 5, rx0 + 62, ly + 29], fill=(246, 241, 232), outline=(94, 98, 108), width=1)
        draw.text((rx0 + 70, ly + 5), "Cotton Paper (300g)", fill=TEXT_DIM, font=self.f_tiny)
        draw.text((rx0 + 70, ly + 19), "#F6F1E8 · Background", fill=TEXT_MUTED, font=self.f_micro)
        _draw_lock_icon(draw, self.W - 22, ly + 17)

        # 4c. Live History Panel
        hy = self.H - self.STATUS_H - 96
        visible_hist = history_items[-4:]
        for idx, entry in enumerate(visible_hist):
            is_last = (idx == len(visible_hist) - 1)
            if is_last:
                draw.rectangle([rx0 + 8, hy, self.W - 8, hy + 20], fill=BG_CARD_ACTIVE)
            draw.text((rx0 + 14, hy + 4), entry, fill=TEXT_MAIN if is_last else TEXT_DIM, font=self.f_micro)
            hy += 22

        # --- 5. Center Watercolor Canvas ---
        cx0, cy0, cs = self.canvas_x, self.canvas_y, self.CANVAS_DRAW_SIZE
        resized = canvas_img.resize((cs, cs), Image.Resampling.LANCZOS)
        frame.paste(resized, (cx0, cy0))
        draw.rectangle([cx0 - 1, cy0 - 1, cx0 + cs, cy0 + cs], outline=(76, 80, 88), width=1)

        # --- 6. Live Ruler Tracking Indicators + Brush Cursor ---
        cur_x_px, cur_y_px = 384, 384
        if cursor_canvas_xy is not None and not is_complete:
            cur_x_px = int(round(cursor_canvas_xy[0]))
            cur_y_px = int(round(cursor_canvas_xy[1]))
            scale = cs / float(canvas_img.size[0])
            bx = cx0 + cursor_canvas_xy[0] * scale
            by = cy0 + cursor_canvas_xy[1] * scale

            # Red tracking indicator lines on top and left rulers
            ry_a = self.work_y0 + 1
            rx_a = self.work_x0 + 1
            draw.line([(bx, ry_a), (bx, ry_a + self.RULER_T)], fill=RULER_INDICATOR, width=2)
            draw.line([(rx_a, by), (rx_a + self.RULER_T, by)], fill=RULER_INDICATOR, width=2)

            cursor_r = 9.0 + bleed * 40.0
            _draw_realistic_brush_cursor(frame, bx, by, rgb, cursor_r, painting=True)

        # --- 7. Bottom Status Bar (live telemetry) ---
        sy0 = self.H - self.STATUS_H
        draw = ImageDraw.Draw(frame)
        status_left = (
            f"100%   |   Doc: 768 × 768 px (300 ppi)   |   "
            f"X: {cur_x_px:3d} px   Y: {cur_y_px:3d} px   |   "
            f"Stroke: {stroke_idx}/{self.total_ops}"
        )
        draw.text((12, sy0 + 5), status_left, fill=TEXT_DIM, font=self.f_micro)
        status_right = "Finished (<finish/>)" if is_complete else f"Monet RLVR Painter  ·  Pass {active_layer}/{self.total_passes}"
        srb = draw.textbbox((0, 0), status_right, font=self.f_micro)
        draw.text((self.W - 14 - (srb[2] - srb[0]), sy0 + 5), status_right, fill=ACCENT if is_complete else TEXT_MUTED, font=self.f_micro)

        return frame


def _encode_frames_to_mp4(frames: list[Image.Image], out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for i, img in enumerate(frames):
            img.save(tmp / f"frame_{i:05d}.png", format="PNG")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


async def record_studio_screencast(
    pool: SketchRendererPool,
    js_path: Path,
    title: str,
    out_mp4: Path,
    *,
    max_keyframes: int = 44,
    fps: int = 30,
    frames_per_stroke: int = 6,
    hold_start_s: float = 0.6,
    hold_end_s: float = 2.8,
) -> None:
    """Record a 1280x720 photorealistic human-painter studio screen-capture timelapse."""
    js_code = js_path.read_text(encoding="utf-8")
    ops_meta = await _extract_ops_metadata(pool, js_code)
    total_ops = len(ops_meta)
    if total_ops == 0:
        raise RuntimeError(f"No brush operations recorded for {js_path}")

    layer_ends: dict[int, int] = {}
    for idx, m in enumerate(ops_meta, start=1):
        layer_ends[int(m.get("layer", 1))] = idx
    total_passes = max(layer_ends.keys()) if layer_ends else 1

    must_have = {0, total_ops} | set(layer_ends.values())
    if total_ops <= max_keyframes:
        op_points = sorted(set(range(0, total_ops + 1)) | must_have)
    else:
        step = total_ops / max_keyframes
        sampled = {int(round(i * step)) for i in range(max_keyframes + 1)}
        op_points = sorted((sampled | must_have) & set(range(0, total_ops + 1)))

    async def _render_k(k: int) -> tuple[int, Image.Image]:
        if k == 0:
            return 0, Image.new("RGB", (768, 768), (246, 241, 232))
        if k >= total_ops:
            res = await pool.render_sketch(js_code)
        else:
            res = await pool.render_sketch(_inject_studio_hooks(js_code, max_ops=k, record_meta=False))
        if not res.ok or res.png_bytes is None:
            raise RuntimeError(f"Render failed for {js_path.name} at op={k}: {res.errors}")
        return k, Image.open(io.BytesIO(res.png_bytes)).convert("RGB")

    rendered = await asyncio.gather(*[_render_k(k) for k in op_points])
    rendered.sort(key=lambda x: x[0])

    comp = StudioCompositor(title=title, total_passes=total_passes, total_ops=total_ops)
    frames: list[Image.Image] = []
    recent_colors: list[str] = []
    layer_thumbs: dict[int, Image.Image] = {}
    history_items: list[str] = ["New Canvas · Cold-Press 300g"]

    first_meta = ops_meta[0]
    first_col = str(first_meta.get("color", "#8aa4b8"))
    recent_colors.append(first_col.upper())

    start_f = comp.render_frame(
        rendered[0][1],
        active_layer=1,
        stroke_idx=0,
        color_hex=first_col,
        opacity=int(first_meta.get("opacity", 120)),
        bleed=float(first_meta.get("bleed", 0.35)),
        brush_name=str(first_meta.get("brush", "watercolor")),
        recent_colors=recent_colors,
        layer_thumbs=layer_thumbs,
        history_items=history_items,
        cursor_canvas_xy=_stroke_path_points([first_meta])[0],
        is_complete=False,
    )
    for _ in range(int(fps * hold_start_s)):
        frames.append(start_f)

    fn_labels = {
        "polygon": "Wet Wash Polygon",
        "endShape": "Watercolor Glaze Shape",
        "spline": "Brush Spline Stroke",
        "circle": "Pigment Bloom",
        "line": "Fine Brush Line",
        "rect": "Wash Block",
        "arc": "Curved Stroke",
    }

    for i in range(len(rendered) - 1):
        k0, img0 = rendered[i]
        k1, img1 = rendered[i + 1]
        batch_ops = ops_meta[k0:k1] or [ops_meta[min(total_ops - 1, k1 - 1)]]
        cur_meta = batch_ops[-1]
        cur_layer = int(cur_meta.get("layer", 1))
        cur_col = str(cur_meta.get("color", first_col))
        cur_opac = int(cur_meta.get("opacity", 140))
        cur_bleed = float(cur_meta.get("bleed", 0.15))
        cur_brush = str(cur_meta.get("brush", "watercolor"))
        cur_fn = str(cur_meta.get("fn", "polygon"))

        for m in batch_ops:
            hx = str(m.get("color", "")).upper()
            if hx.startswith("#") and hx not in recent_colors:
                recent_colors.append(hx)

        hist_label = f"L{cur_layer} · {fn_labels.get(cur_fn, cur_fn)} (#{k1})"
        history_items.append(hist_label)

        path_pts = _stroke_path_points(batch_ops, canvas_size=768)
        for f_i in range(1, frames_per_stroke + 1):
            t = f_i / frames_per_stroke
            t_ease = 0.5 - 0.5 * math.cos(math.pi * t)
            blended, cursor_xy = _spatial_brush_blend(img0, img1, path_pts, t_ease)
            frames.append(
                comp.render_frame(
                    blended,
                    active_layer=cur_layer,
                    stroke_idx=k1,
                    color_hex=cur_col,
                    opacity=cur_opac,
                    bleed=cur_bleed,
                    brush_name=cur_brush,
                    recent_colors=recent_colors,
                    layer_thumbs=layer_thumbs,
                    history_items=history_items,
                    cursor_canvas_xy=cursor_xy,
                    is_complete=False,
                )
            )

        layer_thumbs[cur_layer] = img1
        if k1 == layer_ends.get(cur_layer) and k1 < total_ops:
            history_items.append(f"Pass {cur_layer} Complete")
            pause_f = comp.render_frame(
                img1,
                active_layer=cur_layer,
                stroke_idx=k1,
                color_hex=cur_col,
                opacity=cur_opac,
                bleed=cur_bleed,
                brush_name=cur_brush,
                recent_colors=recent_colors,
                layer_thumbs=layer_thumbs,
                history_items=history_items,
                cursor_canvas_xy=path_pts[-1],
                is_complete=False,
            )
            for _ in range(max(2, fps // 3)):
                frames.append(pause_f)

    final_meta = ops_meta[-1]
    history_items.append("Artwork Finalized")
    end_f = comp.render_frame(
        rendered[-1][1],
        active_layer=total_passes,
        stroke_idx=total_ops,
        color_hex=str(final_meta.get("color", first_col)),
        opacity=int(final_meta.get("opacity", 140)),
        bleed=float(final_meta.get("bleed", 0.12)),
        brush_name=str(final_meta.get("brush", "watercolor")),
        recent_colors=recent_colors,
        layer_thumbs=layer_thumbs,
        history_items=history_items,
        cursor_canvas_xy=None,
        is_complete=True,
    )
    for _ in range(int(fps * hold_end_s)):
        frames.append(end_f)

    _encode_frames_to_mp4(frames, out_mp4, fps=fps)
    print(f"Saved Studio Screencast: {out_mp4} | ops={total_ops} | passes={total_passes} | duration={len(frames)/fps:.1f}s")


async def _main() -> None:
    p = argparse.ArgumentParser(description="Record Monet human-painter-style studio screencasts.")
    p.add_argument("--eval-dir", type=str, default="runs/evals/monet_showcase12")
    p.add_argument("--out-dir", type=str, default="runs/videos")
    p.add_argument("--ids", type=str, default="p10,p03,p06,p09")
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    cfg = MonetConfig()
    eval_dir = cfg.project_root / args.eval_dir
    out_dir = cfg.project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = {
        "p00": "Peach Hibiscus",
        "p01": "Monet Water Lilies",
        "p02": "Lemons & Rosemary",
        "p03": "Misty Mountain Sunrise",
        "p04": "Kingfisher on a Reed",
        "p05": "Mediterranean Blue Doorway",
        "p06": "Two Koi in Clear Pond",
        "p07": "Wooden Rowboat on Foggy Lake",
        "p08": "Wildflowers in Glass Jar",
        "p09": "Red Lighthouse on Cliffs",
        "p10": "Red Poppies in Breezy Meadow",
        "p11": "Rain-Washed Cobblestone Street",
    }

    ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    pool = SketchRendererPool(cfg.renderer, project_root=cfg.project_root)
    await pool.start()
    try:
        for pid in ids:
            js_path = eval_dir / f"{pid}.js"
            if not js_path.exists():
                print(f"Skip missing {js_path}")
                continue
            title = titles.get(pid, pid)
            slug = title.lower().replace(" ", "_").replace("&", "and")
            await record_studio_screencast(
                pool,
                js_path,
                title,
                out_dir / f"{pid}_{slug}_studio.mp4",
                fps=args.fps,
            )
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(_main())
