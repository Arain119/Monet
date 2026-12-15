"""FastAPI backend for Monet Arena (blind Elo voting, love/okay/nope curation, run gallery, live studio)."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from monet.config import MonetConfig, PROJECT_ROOT
from monet.renderer import SketchRendererPool
from monet.rl import TinkerGateway, run_canvas_inference
from monet.verifier import LocalAestheticScorer, ReferencePool

RUNS_DIR = PROJECT_ROOT / "runs"
STUDIO_DIR = RUNS_DIR / "studio_live"
REF_POOL_DIR = PROJECT_ROOT / "data" / "reference_pool"
ARENA_STATE_PATH = PROJECT_ROOT / "data" / "arena_votes.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Monet Arena", version="0.2.0")

_LIVE_LOCK = asyncio.Lock()
_LIVE_GATEWAY: TinkerGateway | None = None
_LIVE_RENDERER: SketchRendererPool | None = None
_LIVE_SCORER: LocalAestheticScorer | None = None
_LIVE_SAMPLER_PATH: str | None = None

if (PROJECT_ROOT / "assets" / "vendor").exists():
    app.mount("/assets/vendor", StaticFiles(directory=str(PROJECT_ROOT / "assets" / "vendor")), name="vendor")


def _load_votes() -> dict[str, Any]:
    if ARENA_STATE_PATH.exists():
        try:
            return json.loads(ARENA_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"votes": [], "elo": {}}


def _save_votes(data: dict[str, Any]) -> None:
    ARENA_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARENA_STATE_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _collect_all_samples() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return items
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        for step_dir in sorted(run_dir.glob("step_*")):
            samples_file = step_dir / "samples.json"
            if not samples_file.exists():
                continue
            try:
                rows = json.loads(samples_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            for row in rows:
                png_name = row.get("png")
                if not png_name:
                    continue
                png_path = step_dir / png_name
                if not png_path.exists():
                    continue
                js_name = row.get("js")
                js_code = ""
                if js_name and (step_dir / js_name).exists():
                    js_code = (step_dir / js_name).read_text(encoding="utf-8")
                model_tag = f"{run_dir.name} / {step_dir.name}"
                items.append(
                    {
                        "uid": f"{run_dir.name}/{step_dir.name}/{png_name}",
                        "run": run_dir.name,
                        "step": row.get("step", 0),
                        "stage": row.get("stage", 1),
                        "model_tag": model_tag,
                        "prompt": row.get("prompt", ""),
                        "critique": row.get("critique", ""),
                        "image_url": f"/api/run-image/{run_dir.name}/{step_dir.name}/{png_name}",
                        "js_code": js_code,
                        "reward": row.get("reward", {}),
                        "render": row.get("render", {}),
                    }
                )
    # Also include fixed-suite evaluation galleries under runs/evals/
    evals_dir = RUNS_DIR / "evals"
    if evals_dir.exists():
        for eval_dir in sorted(evals_dir.iterdir()):
            if not eval_dir.is_dir():
                continue
            summary_path = eval_dir / "eval_summary.json"
            if not summary_path.exists():
                continue
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for row in summary.get("results", []):
                idx = row.get("idx", 0)
                png_name = f"p{idx:02d}.png"
                png_path = eval_dir / png_name
                if not png_path.exists():
                    continue
                js_path = eval_dir / f"p{idx:02d}.js"
                js_code = js_path.read_text(encoding="utf-8") if js_path.exists() else ""
                items.append(
                    {
                        "uid": f"evals/{eval_dir.name}/{png_name}",
                        "run": f"eval/{eval_dir.name}",
                        "step": idx,
                        "stage": row.get("stage", summary.get("stage", 1)),
                        "model_tag": f"eval / {eval_dir.name}",
                        "prompt": row.get("prompt", ""),
                        "critique": row.get("critique", ""),
                        "image_url": f"/api/eval-image/{eval_dir.name}/{png_name}",
                        "js_code": js_code,
                        "reward": row.get("final_reward", {}),
                        "render": {},
                    }
                )
    return items


class VoteRequest(BaseModel):
    left_uid: str
    right_uid: str
    left_tag: str
    right_tag: str
    winner: Literal["left", "right", "tie"]


class CurateRequest(BaseModel):
    uid: str
    tier: Literal["love", "okay", "nope"]
    prompt: str = ""


class PaintRequest(BaseModel):
    prompt: str
    max_steps: int = 4
    num_studies: int = 3
    temperature: float = 0.80


def _active_sampler_path() -> str | None:
    active_file = RUNS_DIR / "ACTIVE_CHECKPOINT.json"
    if active_file.exists():
        try:
            return json.loads(active_file.read_text(encoding="utf-8")).get("sampler_path")
        except Exception:
            pass
    return None


async def _ensure_live_engine() -> tuple[TinkerGateway, SketchRendererPool, LocalAestheticScorer]:
    global _LIVE_GATEWAY, _LIVE_RENDERER, _LIVE_SCORER, _LIVE_SAMPLER_PATH
    cfg = MonetConfig()
    sampler_path = _active_sampler_path()
    if _LIVE_GATEWAY is None or _LIVE_SAMPLER_PATH != sampler_path:
        gw = TinkerGateway(cfg.grpo)
        await gw.initialize(create_training_client=False, eval_sampler_path=sampler_path)
        _LIVE_GATEWAY = gw
        _LIVE_SAMPLER_PATH = sampler_path
    if _LIVE_RENDERER is None:
        _LIVE_RENDERER = SketchRendererPool(cfg.renderer, project_root=cfg.project_root)
        await _LIVE_RENDERER.start()
    if _LIVE_SCORER is None:
        _LIVE_SCORER = LocalAestheticScorer(
            device=cfg.verifier.local_aesthetic_device,
            reference_images_dir=cfg.reference_pool_dir / "images",
        )
        _LIVE_SCORER._lazy_load()
    return _LIVE_GATEWAY, _LIVE_RENDERER, _LIVE_SCORER


@app.get("/api/studio-image/{filename}")
async def get_studio_image(filename: str) -> FileResponse:
    base = STUDIO_DIR.resolve()
    target = (base / filename).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(status_code=404, detail="Studio image not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/studio/paint")
async def live_paint(req: PaintRequest) -> dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    max_steps = max(2, min(5, req.max_steps))
    studies = max(1, min(5, req.num_studies))

    async with _LIVE_LOCK:
        t0 = time.perf_counter()
        gw, renderer, scorer = await _ensure_live_engine()
        ep = await run_canvas_inference(
            gateway=gw,
            renderer=renderer,
            local_aesthetic=scorer,
            prompt=prompt,
            max_steps=max_steps,
            beam_schedule=(2, 2, 2, 1, 1)[:max_steps],
            num_studies=studies,
            temperature=req.temperature,
        )
        if ep.final_render is None or ep.final_render.png_bytes is None:
            raise HTTPException(status_code=500, detail="Rendering failed during studio generation")

        STUDIO_DIR.mkdir(parents=True, exist_ok=True)
        stamp = f"paint_{int(time.time() * 1000)}"
        final_file = f"{stamp}_final.png"
        (STUDIO_DIR / final_file).write_bytes(ep.final_render.png_bytes)
        (STUDIO_DIR / f"{stamp}.js").write_text(ep.final_js, encoding="utf-8")

        pass_urls: list[str] = []
        pass_scores: list[float] = []
        thoughts: list[str] = []
        for st in ep.steps:
            if st.thought:
                thoughts.append(st.thought)
            if not st.is_finish and st.render.png_bytes is not None:
                fname = f"{stamp}_step{st.step_idx}.png"
                (STUDIO_DIR / fname).write_bytes(st.render.png_bytes)
                pass_urls.append(f"/api/studio-image/{fname}")
                pass_scores.append(round(st.local_score, 4))

        final_det_obj = scorer.score_detailed(
            ep.final_render.png_bytes, prompt, ep.final_js, ep.final_render.brush_methods
        )
        final_det = final_det_obj.to_dict() if final_det_obj is not None else {}

        return {
            "prompt": prompt,
            "num_passes": len(pass_urls),
            "best_step_idx": ep.best_step_idx,
            "stopped_early": ep.stopped_early,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "final_image_url": f"/api/studio-image/{final_file}",
            "pass_image_urls": pass_urls,
            "pass_scores": pass_scores,
            "thoughts": thoughts,
            "final_metrics": final_det,
            "js_code": ep.final_js,
            "sampler_path": _LIVE_SAMPLER_PATH,
        }


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/run-image/{run_name}/{step_name}/{filename}")
async def get_run_image(run_name: str, step_name: str, filename: str) -> FileResponse:
    target = (RUNS_DIR / run_name / step_name / filename).resolve()
    if not str(target).startswith(str(RUNS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(target, media_type="image/png")


@app.get("/api/eval-image/{eval_label}/{filename}")
async def get_eval_image(eval_label: str, filename: str) -> FileResponse:
    base = (RUNS_DIR / "evals").resolve()
    target = (base / eval_label / filename).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(status_code=404, detail="Eval image not found")
    return FileResponse(target, media_type="image/png")


@app.get("/api/ref-image/{filename}")
async def get_ref_image(filename: str) -> FileResponse:
    base = (REF_POOL_DIR / "images").resolve()
    target = (base / filename).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(status_code=404, detail="Reference image not found")
    return FileResponse(target, media_type="image/png")


@app.get("/api/runs")
async def list_runs() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if RUNS_DIR.exists():
        for run_dir in sorted(RUNS_DIR.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            metrics: list[dict[str, Any]] = []
            m_path = run_dir / "metrics.jsonl"
            if m_path.exists():
                for line in m_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        metrics.append(json.loads(line))
            runs.append({"name": run_dir.name, "metrics": metrics})
    samples = _collect_all_samples()
    pool = ReferencePool(REF_POOL_DIR)
    return {"runs": runs, "samples": samples, "reference_stats": pool.stats()}


@app.get("/api/arena/pair")
async def get_arena_pair() -> dict[str, Any]:
    samples = _collect_all_samples()
    if len(samples) < 2:
        return {"pair": None, "message": "Need at least 2 rendered paintings in runs/ to start blind Arena voting."}
    left, right = random.sample(samples, 2)
    return {"pair": [left, right]}


@app.post("/api/arena/vote")
async def submit_vote(req: VoteRequest) -> dict[str, Any]:
    data = _load_votes()
    elo: dict[str, float] = data.setdefault("elo", {})
    r_a = float(elo.get(req.left_tag, 1200.0))
    r_b = float(elo.get(req.right_tag, 1200.0))

    e_a = 1.0 / (1.0 + math.pow(10.0, (r_b - r_a) / 400.0))
    e_b = 1.0 - e_a
    s_a = 1.0 if req.winner == "left" else (0.0 if req.winner == "right" else 0.5)
    s_b = 1.0 - s_a
    k = 24.0
    elo[req.left_tag] = round(r_a + k * (s_a - e_a), 1)
    elo[req.right_tag] = round(r_b + k * (s_b - e_b), 1)

    data["votes"].append(req.model_dump())
    _save_votes(data)
    return {"elo": elo, "total_votes": len(data["votes"])}


@app.get("/api/arena/leaderboard")
async def get_leaderboard() -> dict[str, Any]:
    data = _load_votes()
    elo = data.get("elo", {})
    ranked = sorted(elo.items(), key=lambda kv: kv[1], reverse=True)
    return {"leaderboard": [{"model_tag": k, "elo": v} for k, v in ranked], "total_votes": len(data.get("votes", []))}


@app.post("/api/curate")
async def curate_sample(req: CurateRequest) -> dict[str, Any]:
    parts = req.uid.split("/")
    if len(parts) != 3:
        raise HTTPException(status_code=400, detail="Invalid sample uid")
    png_path = (RUNS_DIR / parts[0] / parts[1] / parts[2]).resolve()
    if not str(png_path).startswith(str(RUNS_DIR.resolve())) or not png_path.exists():
        raise HTTPException(status_code=404, detail="Sample PNG not found")

    pool = ReferencePool(REF_POOL_DIR)
    ref_id = req.uid.replace("/", "_").replace(".png", "")
    pool.add_image(ref_id, png_path.read_bytes(), tier=req.tier, prompt=req.prompt)
    return {"ok": True, "stats": pool.stats()}
