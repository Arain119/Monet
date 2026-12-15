"""Fetch 50+ public-domain watercolor masterpieces from Art Institute of Chicago & Cleveland Museum of Art."""

from __future__ import annotations

import argparse
import io
import time

import httpx
from PIL import Image
from rich.console import Console

from monet.config import MonetConfig
from monet.verifier import ReferencePool

console = Console()

AIC_SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
CLEVELAND_URL = "https://openaccess-api.clevelandart.org/api/artworks/"

AIC_QUERIES = [
    "watercolor flower",
    "watercolor landscape",
    "John Singer Sargent watercolor",
    "Winslow Homer watercolor",
    "watercolor still life",
    "watercolor Venice",
    "watercolor bird",
    "watercolor sea boat",
]


def _normalize_png(raw_bytes: bytes, max_side: int = 768) -> bytes | None:
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
        if min(w, h) < 220:
            return None
        scale = max_side / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return None


EXCLUDED_TITLE_KEYWORDS = (
    "folio",
    "manuscript",
    "shahnama",
    "text page",
    "recto",
    "verso",
    "koran",
    "quran",
    "album leaf",
    "calligraphy",
    "book of kings",
)


def _is_pure_painting(title: str) -> bool:
    low = (title or "").lower()
    return not any(k in low for k in EXCLUDED_TITLE_KEYWORDS)


def fetch_masterpieces(target_count: int = 150) -> None:
    cfg = MonetConfig()
    pool = ReferencePool(cfg.reference_pool_dir)

    # Clean out any manuscript/text-page folios previously pulled
    for img in pool.list_images(tier="love"):
        if not _is_pure_painting(img.prompt):
            pool.set_rating(img.id, "nope")

    existing_master = {
        img.id for img in pool.list_images(tier="love") if img.id.startswith(("aic_", "cma_"))
    }
    added = len(existing_master)
    console.print(f"Existing clean museum masterpieces in love pool: {added}")

    headers = {"User-Agent": "MonetWatercolorResearch/1.0 (open-access-cc0)"}
    with httpx.Client(timeout=25.0, follow_redirects=True, headers=headers) as client:
        # 1. Cleveland Museum of Art Open Access (CC0, direct high-res web URLs)
        for skip in (0, 100, 200):
            if added >= target_count:
                break
            try:
                r = client.get(
                    CLEVELAND_URL,
                    params={
                        "q": "watercolor",
                        "has_image": 1,
                        "cc0": 1,
                        "limit": 100,
                        "skip": skip,
                    },
                )
                r.raise_for_status()
                items = r.json().get("data", [])
                if not items:
                    break
                console.print(f"Cleveland Museum (skip={skip}) returned {len(items)} CC0 candidates")
                for item in items:
                    if added >= target_count:
                        break
                    cid = item.get("id")
                    ref_id = f"cma_{cid}"
                    if ref_id in existing_master:
                        continue
                    title = item.get("title") or "Untitled watercolor"
                    if not _is_pure_painting(title):
                        continue
                    technique = (item.get("technique") or "").lower()
                    if "watercolor" not in technique and "watercolour" not in technique and "gouache" not in technique:
                        continue
                    img_url = (item.get("images") or {}).get("web", {}).get("url")
                    if not img_url:
                        continue
                    try:
                        ir = client.get(img_url)
                        if ir.status_code != 200:
                            continue
                        png_bytes = _normalize_png(ir.content, max_side=768)
                        if png_bytes is None:
                            continue
                        creators = item.get("creators") or []
                        artist = creators[0].get("description", "Unknown") if creators else "Unknown"
                        label = f"{title} — {artist} [CMA CC0]"
                        pool.add_image(ref_id, png_bytes, tier="love", prompt=label)
                        existing_master.add(ref_id)
                        added += 1
                        console.print(f"[green][{added}/{target_count}][/green] {ref_id}: {label[:80]}")
                        time.sleep(0.05)
                    except Exception:
                        continue
            except Exception as exc:
                console.print(f"[yellow]Cleveland API error (skip={skip}): {exc}[/yellow]")

        # 2. Art Institute of Chicago Open Access (CC0 IIIF)
        for q in AIC_QUERIES:
            if added >= target_count:
                break
            try:
                r = client.get(
                    AIC_SEARCH_URL,
                    params={
                        "q": q,
                        "query[term][is_public_domain]": "true",
                        "fields": "id,title,artist_title,medium_display,image_id",
                        "limit": 25,
                    },
                )
                r.raise_for_status()
                payload = r.json()
                iiif_base = payload.get("config", {}).get("iiif_url", "https://www.artic.edu/iiif/2")
                for item in payload.get("data", []):
                    if added >= target_count:
                        break
                    aid = item.get("id")
                    image_id = item.get("image_id")
                    ref_id = f"aic_{aid}"
                    if not image_id or ref_id in existing_master:
                        continue
                    medium = (item.get("medium_display") or "").lower()
                    if "watercolor" not in medium and "watercolour" not in medium and "gouache" not in medium:
                        continue
                    img_url = f"{iiif_base}/{image_id}/full/768,/0/default.jpg"
                    try:
                        ir = client.get(img_url)
                        if ir.status_code != 200:
                            continue
                        png_bytes = _normalize_png(ir.content, max_side=768)
                        if png_bytes is None:
                            continue
                        title = item.get("title") or "Untitled"
                        artist = item.get("artist_title") or "Unknown"
                        label = f"{title} — {artist} [AIC CC0]"
                        pool.add_image(ref_id, png_bytes, tier="love", prompt=label)
                        existing_master.add(ref_id)
                        added += 1
                        console.print(f"[green][{added}/{target_count}][/green] {ref_id}: {label[:80]}")
                        time.sleep(0.1)
                    except Exception:
                        continue
            except Exception as exc:
                console.print(f"[yellow]AIC query {q!r} error: {exc}[/yellow]")

    # Demote non-museum AI seeds to okay once we have a strong museum pool
    if added >= 20:
        for img in pool.list_images(tier="love"):
            if not img.id.startswith(("aic_", "cma_")):
                pool.set_rating(img.id, "okay")

    console.print(f"[bold green]Museum Masterpiece Pool Ready![/bold green] stats={pool.stats()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch CC0 watercolor masterpieces from CMA & AIC.")
    p.add_argument("--count", type=int, default=150)
    args = p.parse_args()
    fetch_masterpieces(target_count=args.count)
