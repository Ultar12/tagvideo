"""Build a semantic, narration-aligned visual plan for Bible study videos."""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL_NAME = "clip-ViT-B-32"
DEFAULT_MIN_SCORE = 0.18
# Variable Bible holds (still-image durations): a hold ends at the first
# sentence boundary at/after MIN_HOLD_SECONDS, hard-capped at
# MAX_HOLD_SECONDS. Mirrors TG_TAG bible_storyboard.MIN/MAX_HOLD_SECONDS —
# keep the two in sync. A trailing stub under the minimum is merged into
# the previous hold so no hold is under 5s (whole-video-shorter aside).
MIN_HOLD_SECONDS = 5.0
MAX_HOLD_SECONDS = 15.0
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


def choose_visual_slot_count(duration_seconds: float) -> int:
    """Return one whole-duration slot when no narration cues are supplied."""
    duration = _safe_float(duration_seconds, 0.0)
    if duration <= 0:
        raise ValueError("Narration duration must be positive for Bible visual matching.")
    return 1


def visual_slot_timeline(
    duration_seconds: float,
    slot_count: int | None = None,
    cues: Iterable[Any] | None = None,
) -> list[tuple[float, float]]:
    """Return visual boundaries that cover the voiceover exactly.

    With narration cues, every cue keeps its original start/end time. Explicit
    ``slot_count`` remains available for non-Bible callers that want evenly
    divided slots; otherwise the whole duration is one slot.
    """
    duration = _safe_float(duration_seconds, 0.0)
    if cues is not None and slot_count is None:
        normalised = _normalise_cues(cues, duration)
        if normalised:
            boundaries = [(0.0, normalised[0]["start"])] if normalised[0]["start"] > 1e-6 else []
            boundaries.extend((cue["start"], cue["end"]) for cue in normalised)
            if boundaries and boundaries[-1][1] < duration - 1e-6:
                boundaries.append((boundaries[-1][1], duration))
            return [(start, end) for start, end in boundaries if end - start > 1e-6]
    count = int(slot_count or choose_visual_slot_count(duration))
    if count < 1:
        raise ValueError("The visual-slot count must be positive.")
    return [(duration * index / count, duration * (index + 1) / count) for index in range(count)]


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


def _slot_queries(
    cues: list[dict[str, Any]],
    duration: float,
    slot_count: int | None = None,
) -> list[tuple[float, float, str]]:
    """Build scene queries only from transcript cues overlapping each visual slot."""
    slots = visual_slot_timeline(duration, slot_count, cues)
    result = []
    for start, end in slots:
        overlapping = [cue for cue in cues if cue["end"] > start and cue["start"] < end]
        if not overlapping and cues:
            # For a brief pause, use the nearest spoken cue rather than a broad
            # window that blends content from the prior and following scenes.
            midpoint = (start + end) / 2
            overlapping = [min(cues, key=lambda cue: min(abs(midpoint - cue["start"]), abs(midpoint - cue["end"]))) ]
        narration = " ".join(dict.fromkeys(cue["text"] for cue in overlapping)).strip()
        query = (
            "Photorealistic visual of the specific people, objects, setting, and action described by this narration: "
            + (narration or "continue the immediately surrounding narrated scene")
        )
        result.append((start, end, query[:1000]))
    return result


def _capcut_story_beats(cues: Iterable[Any], duration: float) -> list[dict[str, Any]]:
    """Group short transcript cues into narration-sized editorial beats.

    Same variable-hold rule as the Bible storyboard: flush at the first
    sentence end at/after MIN_HOLD_SECONDS, hard cap MAX_HOLD_SECONDS.
    """
    normalised = _normalise_cues(cues, duration)
    if not normalised:
        return []
    groups: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []

    def flush() -> None:
        if not active:
            return
        groups.append({
            "start": active[0]["start"],
            "end": active[-1]["end"],
            "text": " ".join(cue["text"] for cue in active).strip(),
        })
        active.clear()

    for cue in normalised:
        if active and cue["end"] - active[0]["start"] > MAX_HOLD_SECONDS:
            flush()
        active.append(cue)
        span = active[-1]["end"] - active[0]["start"]
        sentence_end = bool(re.search(r"[.!?][\"’']?$", cue["text"].strip()))
        if span >= MAX_HOLD_SECONDS or (span >= MIN_HOLD_SECONDS and sentence_end):
            flush()
    flush()
    if len(groups) > 1 and groups[-1]["end"] - groups[-1]["start"] < MIN_HOLD_SECONDS:
        groups[-2]["end"] = groups[-1]["end"]
        groups[-2]["text"] = f"{groups[-2]['text']} {groups[-1]['text']}".strip()
        groups.pop()
    return groups


def _capcut_section_type(text: str, index: int) -> str:
    """Classify a beat by its rhetorical job, not by arbitrary rotation."""
    value = str(text or "").strip().lower()
    if index == 0:
        return "hook"
    if re.search(r"\b(?:\d?\s?[a-z][a-z]+\s+\d{1,3}:\d{1,3}|chapter\s+\d+|verse\s+\d+)\b", value):
        return "scripture"
    if re.search(r"\b(?:but|however|whereas|unlike|instead|on the other hand)\b", value):
        return "contrast"
    if re.search(r"\b(?:today|therefore|remember|we can|let us|lesson|apply|in our lives)\b", value):
        return "reflection"
    return "explanation"


def build_capcut_visual_plan(
    image_paths: Iterable[str],
    cues: Iterable[Any],
    *,
    duration_seconds: float,
    seed: int | None = None,
    require_semantic_match: bool = False,
    gemma_cache_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build a CapCut-only, narration-led storyboard with varied compositions.

    Unlike the Bible visual plan, this groups word-level captions into editorial
    beats, preserves semantic image matching, and assigns a layout from each
    beat's rhetorical role. Layouts are never selected from an unbounded set.
    """
    duration = max(0.1, _safe_float(duration_seconds, 0.1))
    beats = _capcut_story_beats(cues, duration)
    if not beats:
        raise RuntimeError("CapCut storyboard generation requires readable narration cues.")
    plan = build_visual_plan(
        image_paths,
        beats,
        duration_seconds=duration,
        seed=seed,
        require_semantic_match=require_semantic_match,
        gemma_cache_path=gemma_cache_path,
    )
    layouts = {
        "hook": "inset_blur",
        "scripture": "split_detail",
        "contrast": "split_detail",
        "reflection": "inset_blur",
        "explanation": "full_bleed",
    }
    previous_layout = None
    for entry in plan:
        midpoint = (float(entry["start"]) + float(entry["end"])) / 2
        beat_index = min(
            range(len(beats)),
            key=lambda position: 0.0 if beats[position]["start"] <= midpoint <= beats[position]["end"]
            else min(abs(midpoint - beats[position]["start"]), abs(midpoint - beats[position]["end"])),
        )
        beat = beats[beat_index]
        section_type = _capcut_section_type(beat["text"], beat_index)
        layout = layouts[section_type]
        if layout == previous_layout:
            # Prefer a different composition when adjacent beats have the same
            # role, while retaining the role's primary treatment otherwise.
            layout = "full_bleed" if layout == "inset_blur" else "inset_blur"
        entry["section_type"] = section_type
        entry["layout"] = layout
        entry["beat_text"] = beat["text"][:280]
        previous_layout = layout
    return plan


def _minimum_cost_assignment(cost: np.ndarray) -> list[int]:
    """Return one unique column per row for a rectangular matrix with rows <= columns."""
    row_count, column_count = cost.shape
    if row_count > column_count:
        raise ValueError("Image-assignment matrix must have at least as many candidates as slots.")
    u = np.zeros(row_count + 1, dtype=float)
    v = np.zeros(column_count + 1, dtype=float)
    matched_row = np.zeros(column_count + 1, dtype=int)
    predecessor = np.zeros(column_count + 1, dtype=int)
    for row in range(1, row_count + 1):
        matched_row[0] = row
        column = 0
        minimum = np.full(column_count + 1, np.inf, dtype=float)
        used = np.zeros(column_count + 1, dtype=bool)
        while True:
            used[column] = True
            active_row = matched_row[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, column_count + 1):
                if used[candidate]:
                    continue
                reduced = cost[active_row - 1, candidate - 1] - u[active_row] - v[candidate]
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    predecessor[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(column_count + 1):
                if used[candidate]:
                    u[matched_row[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break
    assignment = [-1] * row_count
    for column in range(1, column_count + 1):
        if matched_row[column]:
            assignment[matched_row[column] - 1] = column - 1
    return assignment


def _global_assignment(
    paths: list[str],
    semantic: list[dict[str, float]],
    quality: dict[str, float],
) -> list[str]:
    """Maximize total semantic match across all slots instead of greedy reassignment."""
    slot_count = len(semantic)
    repeat_count = max(2, math.ceil(slot_count / max(1, len(paths))))
    candidates = [(path, repeat_index) for repeat_index in range(repeat_count) for path in paths]
    scores = np.asarray(
        [
            [
                semantic[slot].get(path, -1.0) + 0.01 * quality.get(path, 0.5) - 0.04 * repeat_index
                for path, repeat_index in candidates
            ]
            for slot in range(slot_count)
        ],
        dtype=float,
    )
    columns = _minimum_cost_assignment(-scores)
    return [candidates[column][0] for column in columns]


def build_visual_plan(
    image_paths: Iterable[str],
    cues: Iterable[Any],
    *,
    duration_seconds: float,
    seed: int | None = None,
    require_semantic_match: bool = False,
    gemma_cache_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Select narration-matched visuals on the exact voiceover timeline.

    Strict Bible renders set ``require_semantic_match=True`` so confident
    narration matches are preferred. If a slot has no confident match, the
    renderer uses a deterministic random fallback, preferring visuals that do
    not appear to contain people, rather than stopping the whole render.
    """
    duration = max(0.1, _safe_float(duration_seconds, 0.1))
    paths = [
        str(path) for path in image_paths
        if Path(str(path)).suffix.lower() in IMAGE_EXTENSIONS and Path(str(path)).is_file()
    ]
    if not paths:
        raise ValueError("Visual matching requires at least one readable image.")

    rng_seed = seed if seed is not None else len(paths) * 7919 + round(duration * 100)
    cue_list = _normalise_cues(cues, duration)
    if require_semantic_match and not cue_list:
        raise RuntimeError("Bible image study cannot verify scene alignment because narration cues are empty.")
    slots = _slot_queries(cue_list, duration)
    quality = {path: _image_quality(path) for path in paths}
    semantic: list[dict[str, float]] = []
    nonhuman_scores: dict[str, float] = {}
    model_error = None
    images: list[Image.Image] = []

    try:
        model = _get_model()
        usable_paths = []
        for path in paths:
            try:
                with Image.open(path) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB").copy())
                usable_paths.append(path)
            except Exception as exc:
                logger.warning("Skipping unreadable visual %s: %s", path, exc)
        if require_semantic_match and len(usable_paths) != len(paths):
            raise RuntimeError("One or more uploaded Bible images could not be decoded for scene verification.")
        if not images:
            raise RuntimeError("No readable visuals were available for semantic matching.")
        image_vectors = np.asarray(
            model.encode(images, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False),
            dtype=float,
        )
        text_vectors = np.asarray(
            model.encode(
                [query for _, _, query in slots],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=float,
        )
        nonhuman_vectors = np.asarray(
            model.encode(
                [
                    "a photograph of a scene with no people or human figures",
                    "a photograph containing people or human figures",
                ],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=float,
        )
        human_axis = nonhuman_vectors[0] - nonhuman_vectors[1]
        nonhuman_scores = dict(
            zip(usable_paths, (image_vectors @ human_axis).reshape(-1).tolist())
        )
        semantic = [
            dict(zip(usable_paths, (image_vectors @ text_vector).reshape(-1).tolist()))
            for text_vector in text_vectors
        ]
        try:
            from gemma4_matcher import caption_images
            captions = caption_images(paths, gemma_cache_path or os.environ.get("GEMMA_CAPTION_CACHE"))
            if captions:
                caption_vectors = np.asarray(
                    model.encode(
                        [captions.get(path, "") for path in usable_paths],
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    dtype=float,
                )
                caption_scores = [
                    dict(zip(usable_paths, (caption_vectors @ text_vector).reshape(-1).tolist()))
                    for text_vector in text_vectors
                ]
                for index in range(len(semantic)):
                    for path in usable_paths:
                        semantic[index][path] = (
                            0.55 * semantic[index][path] + 0.45 * caption_scores[index][path]
                        )
        except Exception as exc:
            logger.warning("Gemma caption matching unavailable: %s", exc)
    except Exception as exc:
        model_error = str(exc)
        logger.warning("Semantic visual matching unavailable: %s", exc)
        # A matcher outage must not prevent an otherwise renderable video. The
        # caller still receives a complete slot plan and can inspect the
        # matcher_error metadata on each fallback entry.
        semantic = [{} for _ in slots]
    finally:
        for image in images:
            image.close()

    threshold = _minimum_score()
    selected_paths: list[str]
    if semantic and semantic[0]:
        matching_paths = list(semantic[0])
        sequential_scores = [
            semantic[index].get(path, -1.0)
            for index, path in enumerate(matching_paths)
        ] if len(matching_paths) == len(slots) else []
        # The supplied reference maps images sequentially to narration. Keep
        # that chronology when each same-position image passes the confidence
        # threshold; only reorder when semantic evidence shows it is needed.
        if sequential_scores and all(score >= threshold for score in sequential_scores):
            selected_paths = matching_paths
        else:
            selected_paths = _global_assignment(matching_paths, semantic, quality)
        for slot_index, selected in enumerate(selected_paths):
            match_score = semantic[slot_index].get(selected, -1.0)
            if require_semantic_match and match_score < threshold:
                # Keep confident slots intact, but replace only this weak
                # assignment with a random non-human candidate.
                candidates = sorted(
                    paths,
                    key=lambda path: nonhuman_scores.get(path, 0.0),
                    reverse=True,
                )
                best_score = nonhuman_scores.get(candidates[0], 0.0)
                nonhuman_candidates = [
                    path for path in candidates
                    if nonhuman_scores.get(path, 0.0) >= best_score - 1e-9
                ]
                selected_paths[slot_index] = rng_choice(nonhuman_candidates, rng_seed, slot_index)
    else:
        # If matching is unavailable, use the same non-human-preferred random
        # fallback. This keeps narration timing intact without failing render.
        selected_paths = []
        candidates = sorted(
            paths,
            key=lambda path: nonhuman_scores.get(path, 0.0),
            reverse=True,
        )
        for slot_index in range(len(slots)):
            selected_paths.append(rng_choice(candidates, rng_seed, slot_index))

    plan = []
    for slot_index, ((start, end, query), selected) in enumerate(zip(slots, selected_paths)):
        semantic_score = semantic[slot_index].get(selected) if semantic and semantic[slot_index] else None
        plan.append({
            "start": round(start, 4),
            "end": round(end, 4),
            "media": Path(selected).name,
            "score": round(float(semantic_score), 4) if semantic_score is not None else None,
            "quality": quality.get(selected, 0.5),
            "matched": bool(semantic_score is not None and semantic_score >= threshold),
            "slot": slot_index,
            "query": query,
        })
    if model_error:
        for entry in plan:
            entry["matcher_error"] = model_error[:240]
    return plan


def rng_choice(paths: list[str], seed: int, slot_index: int) -> str:
    """Deterministic compatibility fallback used only outside strict Bible rendering."""
    return paths[(seed + slot_index) % len(paths)]
