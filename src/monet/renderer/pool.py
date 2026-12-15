"""Async Playwright pool for rendering p5.brush sketches into PNG images with visual diagnostics."""

from __future__ import annotations

import asyncio
import io
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from playwright.async_api import Browser, Playwright, async_playwright

from monet.config import PROJECT_ROOT, RendererConfig

_CODE_FENCE_RE = re.compile(r"```(?:javascript|js|p5)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BRUSH_STATIC_RE = re.compile(r"\bbrush\s*\.\s*[a-zA-Z_]\w*\s*\(")


def extract_js_code(text: str) -> str:
    """Extract the last JavaScript fenced block from model output, or fall back to raw/unclosed JS."""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    # Handle truncated/unclosed fenced code block (e.g. ```javascript\n... without closing ```)
    open_m = re.search(r"```(?:javascript|js|p5)?\s*\n(.*)", text, re.DOTALL | re.IGNORECASE)
    if open_m:
        cand = open_m.group(1).strip()
        if "brush." in cand or "function setup" in cand:
            return cand
    stripped = text.strip()
    if "function setup" in stripped or "createCanvas" in stripped or "brush." in stripped:
        return stripped
    return ""


@dataclass
class RenderResult:
    ok: bool
    png_bytes: bytes | None = None
    width: int = 0
    height: int = 0
    uses_brush: bool = False
    brush_call_count: int = 0
    brush_methods: dict[str, int] = field(default_factory=dict)
    render_time_s: float = 0.0
    errors: list[str] = field(default_factory=list)
    non_bg_ratio: float = 0.0
    color_std: float = 0.0
    edge_density: float = 0.0
    visual_gate_passed: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "uses_brush": self.uses_brush,
            "brush_call_count": self.brush_call_count,
            "render_time_s": round(self.render_time_s, 3),
            "non_bg_ratio": round(self.non_bg_ratio, 4),
            "color_std": round(self.color_std, 2),
            "edge_density": round(self.edge_density, 4),
            "visual_gate_passed": self.visual_gate_passed,
            "errors": self.errors[:3],
        }


def overlay_coordinate_grid(png_bytes: bytes) -> bytes:
    """
    Overlay a subtle WEBGL coordinate grid (-300..+300) onto an intermediate canvas PNG
    so the multimodal model can read exact (x, y) coordinates during incremental painting.
    Never applied to final artwork sent to Verifier or saved as final output.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx, cy = w // 2, h // 2
    step = 100

    for offset in range(-300, 301, step):
        x = cx + offset
        y = cy + offset
        color = (180, 70, 50, 85) if offset == 0 else (90, 90, 100, 55)
        if 0 <= x < w:
            draw.line([(x, 0), (x, h)], fill=color, width=1)
            draw.text((x + 3, 6), f"x={offset}", fill=(80, 60, 50, 175))
        if 0 <= y < h:
            draw.line([(0, y), (w, y)], fill=color, width=1)
            draw.text((6, y + 3), f"y={offset}", fill=(80, 60, 50, 175))

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    return buf.getvalue()


def compose_layered_sketch(layers: list[str], width: int = 768, height: int = 768) -> str:
    """Combine unified incremental layers (wash -> subject -> detail) into a runnable p5.brush script."""
    body_parts = []
    reset_stmt = (
        "  brush.noStroke(); brush.noFill(); brush.noHatch(); brush.noField(); brush.fillBleed(0);\n"
    )
    for idx, code in enumerate(layers, start=1):
        cleaned = code.strip()
        if cleaned:
            body_parts.append(
                f"// === Layer {idx} ===\n(function() {{\n{reset_stmt}{cleaned}\n}})();"
            )
    joined = "\n\n".join(body_parts)
    return f"""
function setup() {{
  createCanvas({width}, {height}, WEBGL);
  background('#f6f1e8');
  randomSeed(42);
  noiseSeed(42);
  brush.scaleBrushes(1.8);
  const __origFill = brush.fill.bind(brush);
  brush.fill = function(...args) {{ brush.noStroke(); return __origFill(...args); }};
  const SCENE = {{}};
  {joined}
  noLoop();
}}
"""


def analyze_rendered_png(
    png_bytes: bytes,
    min_non_bg_ratio: float = 0.03,
    max_non_bg_ratio: float = 0.985,
) -> tuple[int, int, float, float, float, bool]:
    """Compute fast deterministic visual diagnostics to catch blank, solid, or collapsed outputs."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32)

    # Estimate paper/background color from the 4 corners
    corners = np.concatenate(
        [
            arr[:8, :8].reshape(-1, 3),
            arr[:8, -8:].reshape(-1, 3),
            arr[-8:, :8].reshape(-1, 3),
            arr[-8:, -8:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(arr - bg_color[None, None, :], axis=-1)
    non_bg_ratio = float(np.mean(dist > 14.0))

    color_std = float(np.std(arr))

    # Simple Sobel-like gradient magnitude for brushstroke / detail density
    gray = np.mean(arr, axis=-1)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (np.mean(gx > 6.0) + np.mean(gy > 6.0)))

    visual_ok = (
        min_non_bg_ratio <= non_bg_ratio <= max_non_bg_ratio
        and color_std >= 4.0
        and edge_density >= 0.005
    )
    return w, h, non_bg_ratio, color_std, edge_density, visual_ok


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


class _LocalAssetServer:
    """Serves sandbox.html and local vendor JS libraries over 127.0.0.1 for fast offline rendering."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        root_str = str(self.root_dir)

        class Handler(_QuietStaticHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=root_str, **kwargs)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class SketchRendererPool:
    """Persistent Chromium pool for concurrent, sandboxed p5.brush sketch rendering."""

    def __init__(
        self,
        config: RendererConfig | None = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.config = config or RendererConfig()
        self.project_root = project_root
        self._server: _LocalAssetServer | None = None
        self._base_url: str = ""
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._sem = asyncio.Semaphore(self.config.pool_size)

    async def __aenter__(self) -> "SketchRendererPool":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def start(self) -> None:
        if self._browser is not None:
            return
        # Serve from project root so /assets/vendor/... and /src/monet/renderer/sandbox.html are reachable.
        # Also mirror /vendor/ path via custom handler below.
        self._server = _LocalAssetServer(self.project_root)
        self._base_url = self._server.start()

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=d3d11",
                "--ignore-gpu-blocklist",
                "--disable-dev-shm-usage",
            ],
        )

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        if self._server is not None:
            self._server.stop()
            self._server = None

    async def render_sketch(self, js_code: str, timeout_s: float | None = None) -> RenderResult:
        """Execute p5.brush JS code in an isolated browser context and return PNG + diagnostics."""
        if self._browser is None:
            await self.start()
        assert self._browser is not None

        t0 = time.perf_counter()
        effective_timeout = timeout_s or self.config.timeout_s

        if not js_code or not js_code.strip():
            return RenderResult(ok=False, errors=["Empty JavaScript code"], render_time_s=0.0)

        static_uses_brush = bool(_BRUSH_STATIC_RE.search(js_code))

        async with self._sem:
            context = await self._browser.new_context(
                viewport={"width": self.config.canvas_width, "height": self.config.canvas_height},
                device_scale_factor=1,
            )
            page = await context.new_page()
            console_errors: list[str] = []

            page.on(
                "pageerror",
                lambda err: console_errors.append(f"PageError: {err}"),
            )
            page.on(
                "console",
                lambda msg: console_errors.append(f"ConsoleError: {msg.text}")
                if (msg.type == "error" and "Failed to load resource" not in msg.text)
                else None,
            )

            # Block external network requests so sketches cannot hang or exfiltrate
            async def _route_handler(route: Any) -> None:
                url = route.request.url
                if url.startswith(self._base_url):
                    # Remap /vendor/... -> /assets/vendor/...
                    if "/vendor/" in url and "/assets/vendor/" not in url:
                        await route.continue_(url=url.replace("/vendor/", "/assets/vendor/", 1))
                    else:
                        await route.continue_()
                else:
                    await route.abort()

            await page.route("**/*", _route_handler)

            try:
                sandbox_url = f"{self._base_url}/src/monet/renderer/sandbox.html"
                await page.goto(sandbox_url, wait_until="load", timeout=int(effective_timeout * 1000))

                await page.evaluate(
                    "([code, w, h]) => window.__MONET_RUN_SKETCH__(code, w, h)",
                    [js_code, self.config.canvas_width, self.config.canvas_height],
                )

                await page.wait_for_function(
                    "() => window.__MONET_STATE__ && window.__MONET_STATE__.done === true",
                    timeout=int(effective_timeout * 1000),
                )

                if self.config.settle_ms > 0:
                    await page.wait_for_timeout(self.config.settle_ms)

                state = await page.evaluate("() => window.__MONET_STATE__")
                all_errors = list(state.get("errors", [])) + console_errors
                brush_calls = int(state.get("brushCalls", 0))
                brush_methods = dict(state.get("brushMethods", {}))
                canvas_ready = bool(state.get("canvasReady", False))

                if not canvas_ready:
                    return RenderResult(
                        ok=False,
                        uses_brush=static_uses_brush and brush_calls > 0,
                        brush_call_count=brush_calls,
                        brush_methods=brush_methods,
                        errors=all_errors or ["Canvas element was not created"],
                        render_time_s=time.perf_counter() - t0,
                    )

                canvas_locator = page.locator("canvas").first
                png_bytes = await canvas_locator.screenshot(type="png")
                w, h, non_bg, color_std, edge_density, visual_ok = analyze_rendered_png(
                    png_bytes,
                    min_non_bg_ratio=self.config.min_non_bg_ratio,
                    max_non_bg_ratio=self.config.max_non_bg_ratio,
                )

                uses_brush = static_uses_brush and brush_calls > 0
                ok = len(all_errors) == 0 and canvas_ready

                return RenderResult(
                    ok=ok,
                    png_bytes=png_bytes,
                    width=w,
                    height=h,
                    uses_brush=uses_brush,
                    brush_call_count=brush_calls,
                    brush_methods=brush_methods,
                    render_time_s=time.perf_counter() - t0,
                    errors=all_errors,
                    non_bg_ratio=non_bg,
                    color_std=color_std,
                    edge_density=edge_density,
                    visual_gate_passed=ok and uses_brush and visual_ok,
                )
            except Exception as exc:
                return RenderResult(
                    ok=False,
                    errors=console_errors + [f"{type(exc).__name__}: {exc}"],
                    render_time_s=time.perf_counter() - t0,
                )
            finally:
                await context.close()
