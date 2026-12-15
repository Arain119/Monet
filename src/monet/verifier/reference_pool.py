"""Curated reference painting pool with Surya-style love/okay/nope human ratings."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RatingTier = Literal["love", "okay", "nope"]


@dataclass
class ReferenceImage:
    id: str
    path: Path
    tier: RatingTier
    prompt: str = ""

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()


class ReferencePool:
    """Manages curated reference paintings used for pairwise verifier comparisons."""

    def __init__(self, pool_dir: Path, seed: int = 42) -> None:
        self.pool_dir = pool_dir
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.pool_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.pool_dir / "ratings.json"
        self._rng = random.Random(seed)
        self._entries: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if self.meta_path.exists():
            try:
                return json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self) -> None:
        self.meta_path.write_text(
            json.dumps(self._entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_image(
        self,
        image_id: str,
        png_bytes: bytes,
        tier: RatingTier = "love",
        prompt: str = "",
    ) -> ReferenceImage:
        out_path = self.images_dir / f"{image_id}.png"
        out_path.write_bytes(png_bytes)
        self._entries[image_id] = {
            "file": out_path.name,
            "tier": tier,
            "prompt": prompt,
        }
        self._save()
        return ReferenceImage(id=image_id, path=out_path, tier=tier, prompt=prompt)

    def set_rating(self, image_id: str, tier: RatingTier, prompt: str | None = None) -> None:
        if image_id not in self._entries:
            raise KeyError(f"Unknown reference image id: {image_id}")
        self._entries[image_id]["tier"] = tier
        if prompt is not None:
            self._entries[image_id]["prompt"] = prompt
        self._save()

    def sync_untracked_images(self, default_tier: RatingTier = "love") -> int:
        """Auto-register any PNG/JPG manually dropped into data/reference_pool/images/."""
        added = 0
        for p in sorted(self.images_dir.iterdir()):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            img_id = p.stem
            if img_id not in self._entries:
                self._entries[img_id] = {"file": p.name, "tier": default_tier, "prompt": ""}
                added += 1
        if added:
            self._save()
        return added

    def list_images(self, tier: RatingTier | None = None) -> list[ReferenceImage]:
        self._entries = self._load()
        self.sync_untracked_images()
        result: list[ReferenceImage] = []
        for img_id, meta in self._entries.items():
            if tier is not None and meta.get("tier") != tier:
                continue
            path = self.images_dir / meta["file"]
            if path.exists():
                result.append(
                    ReferenceImage(
                        id=img_id,
                        path=path,
                        tier=meta.get("tier", "okay"),
                        prompt=meta.get("prompt", ""),
                    )
                )
        return result

    def sample_references(self, k: int = 2) -> list[ReferenceImage]:
        """Sample up to k love-tier references (falling back to okay-tier if love pool is empty)."""
        love = self.list_images(tier="love")
        candidates = love if love else self.list_images(tier="okay")
        if not candidates:
            return []
        if len(candidates) <= k:
            return list(candidates)
        return self._rng.sample(candidates, k)

    def stats(self) -> dict[str, int]:
        self.sync_untracked_images()
        counts = {"love": 0, "okay": 0, "nope": 0, "total": 0}
        for meta in self._entries.values():
            t = meta.get("tier", "okay")
            if t in counts:
                counts[t] += 1
            counts["total"] += 1
        return counts
