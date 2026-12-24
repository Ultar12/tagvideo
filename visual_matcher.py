"""Match narrated story sections to uploaded visuals with a safe random fallback."""

from __future__ import annotations

import logging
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
_MODEL = None


def _cue_value(cue: Any, name: str, default: Any = None) -> Any:
    return cue.get(name, default) if isinstance(cue, dict) else getattr(cue, name, default)


def _safe_float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _minimum_score() -> float:
    try:
        return max(-1.0, min(1.0, float(os.environ.get("VISUAL_MATCH_MIN_SCORE", DEFAULT_MIN_SCORE))))
    except ValueError:
        return DEFAULT_MIN_SCORE


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        name = os.environ.get("VISUAL_MATCH_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        _MODEL = SentenceTransformer(name, device="cpu")
    return _MODEL


def _random_choice(rng: random.Random, paths: list[str], previous: str | None, used: set[str]) -> str:
    candidates = [path for path in paths if path != previous]
    unused = [path for path in candidates if path not in used]
    return rng.choice(unused or candidates or paths)


def _normalise_cues(cues: Iterable[Any], duration: float) -> list[dict[str, Any]]:
    result = []
    for cue in cues:
        start = max(0.0, min(duration, _safe_float(_cue_value(cue, "start"), 0.0)))
        end = max(start, min(duration, _safe_float(_cue_value(cue, "end"), start)))
        text = str(_cue_value(cue, "text", "") or "").strip()
        if end > start and text:
            result.append({"start": start, "end": end, "text": text})
    return sorted(result, key=lambda item: (item["start"], item["end"]))


def build_visual_plan(image_paths: Iterable[str], cues: Iterable[Any], *, duration_seconds: float, seed: int | None = None) -> list[dict[str, Any]]:
    duration = max(0.1, _safe_float(duration_seconds, 0.1))
    paths = [str(path) for path in image_paths if Path(str(path)).suffix.lower() in IMAGE_EXTENSIONS and Path(str(path)).is_file()]
    if not paths:
        raise ValueError("Visual matching requires at least one readable image.")
    rng = random.Random(seed if seed is not None else len(paths) * 7919 + round(duration * 100))
    cue_list = _normalise_cues(cues, duration)
    scores: dict[str, list[tuple[str, float]]] = {}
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
            raise RuntimeError("No readable images were available for visual matching.")
        image_embeddings = np.asarray(model.encode(images, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=float)
        for cue in cue_list:
            text_embedding = np.asarray(model.encode(cue["text"], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=float)
            scores[cue["text"]] = list(zip(usable_paths, (image_embeddings @ text_embedding).reshape(-1).tolist()))
        for image in images:
            image.close()
    except Exception as exc:
        model_error = str(exc)
        logger.warning("Semantic visual matching unavailable; using random fallback: %s", exc)

    plan, previous, used, cursor = [], None, set(), 0.0
    threshold = _minimum_score()

    def append(start: float, end: float, path: str, score: float | None, matched: bool) -> None:
        nonlocal previous
        if end <= start:
            return
        media_name = Path(path).name
        if plan and plan[-1]["media"] == media_name and abs(float(plan[-1]["end"]) - start) < 0.01:
            plan[-1]["end"] = round(end, 4)
            previous = path
            used.add(path)
            return
        plan.append({"start": round(start, 4), "end": round(end, 4), "media": media_name, "score": round(float(score), 4) if score is not None else None, "matched": matched})
        previous, _ = path, used.add(path)

    for cue in cue_list:
        start, end = max(cursor, cue["start"]), max(cursor, cue["end"])
        if start > cursor:
            append(cursor, start, _random_choice(rng, paths, previous, used), None, False)
        unused_paths = {path for path in paths if path not in used}
        ranked = sorted(
            (item for item in scores.get(cue["text"], []) if item[0] in unused_paths),
            key=lambda item: item[1],
            reverse=True,
        )
        selected = ranked[0] if ranked and ranked[0][1] >= threshold else None
        if selected and selected[0] == previous and len(ranked) > 1 and ranked[1][1] >= selected[1] - 0.05:
            selected = ranked[1]
        if selected:
            append(start, end, selected[0], selected[1], True)
        elif unused_paths:
            append(start, end, _random_choice(rng, [path for path in paths if path in unused_paths], previous, used), None, False)
        else:
            # Only now may an image be reused. Prefer the best semantic match
            # that is different from the immediately previous image so a
            # repeat never becomes two identical consecutive visual cuts.
            ranked_repeats = sorted(
                (item for item in scores.get(cue["text"], []) if item[0] != previous),
                key=lambda item: item[1],
                reverse=True,
            )
            if ranked_repeats:
                append(start, end, ranked_repeats[0][0], ranked_repeats[0][1], True)
            else:
                append(start, end, _random_choice(rng, paths, previous, set()), None, False)
        cursor = end
    if cursor < duration:
        append(cursor, duration, _random_choice(rng, paths, previous, used), None, False)
    if not plan:
        append(0.0, duration, _random_choice(rng, paths, None, set()), None, False)
    if model_error:
        for entry in plan:
            entry["matcher_error"] = model_error[:240]
    return plan
