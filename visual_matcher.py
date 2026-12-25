"""Build a smart, diverse visual plan for narrated study videos."""

from __future__ import annotations

import logging
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL_NAME = "clip-ViT-B-32"
DEFAULT_MIN_SCORE = 0.18
VISUAL_SLOT_SECONDS = 7.5
_MODEL = None


def _cue_value(cue: Any, name: str, default: Any = None) -> Any:
    return cue.get(name, default) if isinstance(cue, dict) else getattr(cue, name, default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _minimum_score() -> float:
    try:
        return max(-1.0, min(1.0, float(os.environ.get("VISUAL_MATCH_MIN_SCORE", DEFAULT_MIN_SCORE))))
    except (TypeError, ValueError):
        return DEFAULT_MIN_SCORE


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        name = os.environ.get("VISUAL_MATCH_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        _MODEL = SentenceTransformer(name, device="cpu")
    return _MODEL


def _normalise_cues(cues: Iterable[Any], duration: float) -> list[dict[str, Any]]:
    result = []
    for cue in cues:
        start = max(0.0, min(duration, _safe_float(_cue_value(cue, "start"))))
        end = max(start, min(duration, _safe_float(_cue_value(cue, "end"), start)))
        text = str(_cue_value(cue, "text", "") or "").strip()
        if end > start and text:
            result.append({"start": start, "end": end, "text": text})
    return sorted(result, key=lambda item: (item["start"], item["end"]))


def _image_quality(path: str) -> float:
    """Return a conservative 0..1 quality score; unreadable test files remain usable."""
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("L")
            width, height = image.size
            if width < 256 or height < 256:
                return 0.25
            sample = np.asarray(image.resize((256, 256)), dtype=np.float32)
            detail = min(1.0, float(sample.var()) / 1800.0)
            brightness = float(sample.mean()) / 255.0
            exposure = max(0.0, 1.0 - abs(brightness - 0.52) / 0.52)
            resolution = min(1.0, (width * height) / (1280.0 * 720.0))
            return round(0.45 * detail + 0.35 * exposure + 0.20 * resolution, 4)
    except Exception:
        return 0.5


def _slot_queries(cues: list[dict[str, Any]], duration: float) -> list[tuple[float, float, str]]:
    """Create contextual narration queries on a stable 7.5-second visual grid."""
    count = max(1, math.ceil(duration / VISUAL_SLOT_SECONDS))
    slots = []
    for index in range(count):
        start = index * VISUAL_SLOT_SECONDS
        end = min(duration, (index + 1) * VISUAL_SLOT_SECONDS)
        nearby = [
            cue["text"] for cue in cues
            if cue["end"] > start - 4.0 and cue["start"] < end + 4.0
        ]
        query = "Narrated visual study scene: " + " ".join(dict.fromkeys(nearby))
        if query.endswith(": "):
            query += " relevant subject, setting, and action"
        slots.append((start, end, query[:1800]))
    return slots


def build_visual_plan(
    image_paths: Iterable[str],
    cues: Iterable[Any],
    *,
    duration_seconds: float,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Select one diverse, quality-checked visual for every timeline slot."""
    duration = max(0.1, _safe_float(duration_seconds, 0.1))
    paths = [
        str(path) for path in image_paths
        if Path(str(path)).suffix.lower() in IMAGE_EXTENSIONS and Path(str(path)).is_file()
    ]
    if not paths:
        raise ValueError("Visual matching requires at least one readable image.")

    rng = random.Random(seed if seed is not None else len(paths) * 7919 + round(duration * 100))
    cue_list = _normalise_cues(cues, duration)
    slots = _slot_queries(cue_list, duration)
    quality = {path: _image_quality(path) for path in paths}
    embeddings: dict[str, np.ndarray] = {}
    semantic: list[dict[str, float]] = []
    model_error = None

    try:
        model = _get_model()
        usable_paths, images = [], []
        for path in paths:
            try:
                with Image.open(path) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB").copy())
                usable_paths.append(path)
            except Exception as exc:
                logger.warning("Skipping unreadable visual %s: %s", path, exc)
        if not images:
            raise RuntimeError("No readable visuals were available for semantic matching.")
        image_vectors = np.asarray(
            model.encode(images, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False),
            dtype=float,
        )
        embeddings = {path: image_vectors[index] for index, path in enumerate(usable_paths)}
        text_vectors = np.asarray(
            model.encode(
                [query for _, _, query in slots],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=float,
        )
        semantic = [
            dict(zip(usable_paths, (image_vectors @ text_vector).reshape(-1).tolist()))
            for text_vector in text_vectors
        ]
        for image in images:
            image.close()
    except Exception as exc:
        model_error = str(exc)
        logger.warning("Semantic visual matching unavailable; using quality fallback: %s", exc)
        semantic = [{} for _ in slots]

    selected_paths: list[str] = []
    plan: list[dict[str, Any]] = []
    threshold = _minimum_score()
    for slot_index, (start, end, query) in enumerate(slots):
        unused = [path for path in paths if path not in selected_paths]
        candidates = unused or paths
        slot_scores = semantic[slot_index] if slot_index < len(semantic) else {}

        def score(path: str) -> float:
            semantic_score = slot_scores.get(path, 0.0)
            diversity_penalty = 0.0
            if path in embeddings and selected_paths:
                similarities = [float(embeddings[path] @ embeddings[used]) for used in selected_paths if used in embeddings]
                diversity_penalty = 0.25 * max(similarities, default=0.0)
            return semantic_score + 0.08 * quality.get(path, 0.5) - diversity_penalty

        ranked = sorted(candidates, key=score, reverse=True)
        if not ranked:
            selected = rng.choice(paths)
        elif slot_scores and score(ranked[0]) < threshold and len(ranked) > 1:
            selected = ranked[1]
        else:
            selected = ranked[0]
        selected_paths.append(selected)
        semantic_score = slot_scores.get(selected)
        plan.append({
            "start": round(start, 4),
            "end": round(end, 4),
            "media": Path(selected).name,
            "score": round(float(semantic_score), 4) if semantic_score is not None else None,
            "quality": quality.get(selected, 0.5),
            "matched": bool(slot_scores),
            "slot": slot_index,
            "query": query,
        })

    if model_error:
        for entry in plan:
            entry["matcher_error"] = model_error[:240]
    return plan
