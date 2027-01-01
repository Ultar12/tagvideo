"""Story mode: prompt/dialogue script + images (+ optional audio) -> video.

This is the multi-character cartoon-story pipeline behind Telegram
``/story`` (alias ``/storyvideo``), rendered with Remotion's StoryVideo
composition. It does NOT burn in captions — the bot's Whisper subtitle
flow stays separate; Whisper is used here only for internal timing.

Audio paths (the LLM itself can never make sound — it only writes text):
  1. ``audio_path`` supplied  -> that master audio paces everything
     (Whisper cues assign lines to speakers/poses).
  2. ``lines`` supplied       -> a dialogue script the caller voices with
     TTS (``voice_line(speaker, text, out_path)``), lines are measured
     with ffprobe and stitched with small natural gaps into one master
     audio; scene timings then use the real per-line durations.
  3. Neither                  -> the LLM writes the dialogue from the
     story prompt, then path (2) voices it.

Images:
  ``images`` maps a logical name to a local file. The first image whose
  name contains "background"/"bg"/"scene" (or the file named exactly
  ``background``) becomes the default background; every other image is a
  character pose the LLM can place per scene (e.g. ``police_happy``,
  ``prisoner_smirk``). Missing poses fall back to the character's first
  image so a render never breaks.

CLI:
    python story_video.py --self-test
    python story_video.py --prompt "A guard teases a prisoner" \\
        --image police.png --image prisoner.png --background jail.png \\
        --out story.mp4 [--audio master.mp3]
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from manim_video import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    MAX_AUDIO_SECONDS,
    ManimVideoError,
    mux_audio,
    normalize_audio,
    normalize_character_image,
    probe_audio_duration,
    transcribe_cues,
)
from remotion_video import (
    FPS,
    REPO_DIR,
    extract_json_object,
    remotion_available,
    remotion_install_hint,
)

STORY_COMPOSITION_ID = "StoryVideo"
MAX_STORY_IMAGES = 12
MAX_STORY_SCENES = 24
MAX_STORY_LINES = 60
MAX_CHARACTERS = 6
LINE_GAP_SECONDS = 0.35
BACKGROUND_HINTS = ("background", "bg", "scene", "backdrop")
MAX_STORY_PROMPT_CHARS = 50_000
MAX_IMAGE_STUDY_IMAGES = 12

AskLLM = Callable[[str], str]
VoiceLine = Callable[[str, str, str], None]  # (speaker, text, out_path) -> mp3/wav
# Vision LLM: (prompt, [(image_name, local_path), ...]) -> text.
AskVisionLLM = Callable[[str, Sequence[tuple[str, str]]], str]


@dataclass(frozen=True)
class CanvasSpec:
    name: str
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.name} ({self.width}x{self.height})"


CANVASES = {
    "9:16": CanvasSpec("9:16", 1080, 1920),
    "16:9": CanvasSpec("16:9", 1920, 1080),
    "1:1": CanvasSpec("1:1", 1080, 1080),
    "4:5": CanvasSpec("4:5", 1080, 1350),
    "3:4": CanvasSpec("3:4", 1080, 1440),
    "9:16_vertical": CanvasSpec("9:16", 1080, 1920),
    "16:9_landscape": CanvasSpec("16:9", 1920, 1080),
    "1:1_square": CanvasSpec("1:1", 1080, 1080),
    "4:5_portrait": CanvasSpec("4:5", 1080, 1350),
    "3:4_portrait": CanvasSpec("3:4", 1080, 1440),
}

_CANVAS_ALIASES = (
    ("9x16", "9:16"),
    ("16x9", "16:9"),
    ("1x1", "1:1"),
    ("4x5", "4:5"),
    ("3x4", "3:4"),
    ("vertical", "9:16"),
    ("portrait", "9:16"),
    ("landscape", "16:9"),
    ("square", "1:1"),
    ("youtube", "16:9"),
    ("yt", "16:9"),
    ("reels", "9:16"),
    ("shorts", "9:16"),
    ("tiktok", "9:16"),
)


def detect_canvas(text: str | None, default: CanvasSpec | None = None) -> CanvasSpec:
    """Detect an explicit canvas ratio in script/prompt text.

    Explicit forms win first (``canvas: 16:9``, ``ratio 1:1``,
    ``1920x1080``). Otherwise the first 1600 chars are scanned for
    ``9:16``, ``16:9``, ``yt``/``youtube``/``landscape`` and
    ``vertical``/``portrait``/``reels``/``shorts``/``tiktok``. The
    default is vertical 9:16 for story videos.
    """
    fallback = default or CANVASES["9:16"]
    sample = str(text or "")[:1600]
    if not sample.strip():
        return fallback
    lowered = sample.lower()
    explicit = re.search(
        r"(?:canvas|ratio|format|size)\s*[:=]?\s*(\d{2,4})\s*[x:]\s*(\d{2,4})",
        lowered,
    )
    if explicit:
        try:
            width, height = int(explicit.group(1)), int(explicit.group(2))
            if width > 0 and height > 0:
                return CanvasSpec(f"{width}:{height}", width, height)
        except ValueError:
            pass
    dimensions = re.search(r"\b(\d{3,4})\s*x\s*(\d{3,4})\b", lowered)
    if dimensions:
        width, height = int(dimensions.group(1)), int(dimensions.group(2))
        if width >= 240 and height >= 240:
            return CanvasSpec(f"{width}:{height}", width, height)
    for ratio in ("9:16", "16:9", "1:1", "4:5", "3:4"):
        if ratio in lowered:
            return CANVASES[ratio]
    for alias, ratio in _CANVAS_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return CANVASES[ratio]
    return fallback


@dataclass
class StoryJobResult:
    video_path: str
    engine: str  # always "remotion"
    duration: float
    scene_count: int
    line_count: int
    character_count: int
    width: int
    height: int
    audio_source: str  # "uploaded" | "tts"
    canvas: str = "9:16"
    image_study: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Dialogue script (text <-> structured lines)
# --------------------------------------------------------------------------

_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _\-]{0,23}?)\s*[:\-]\s*(.+)$")


def parse_dialogue_script(text: str) -> list[dict]:
    """Parse ``Name: line`` / ``Name - line`` scripts into line dicts.

    Blank lines and ``#`` comments are skipped. Lines without a speaker
    prefix continue the previous speaker (or ``Narrator``). Speaker names
    are normalized to a single token (``Policeman``) for plan matching.
    """
    lines: list[dict] = []
    current = "Narrator"
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(raw)
        if match and len(match.group(1).split()) <= 3:
            current = _speaker_token(match.group(1))
            spoken = match.group(2).strip()
        else:
            spoken = stripped.strip("-*• ").strip()
        if spoken:
            lines.append({"speaker": current, "text": spoken[:400]})
    return lines[:MAX_STORY_LINES]


def _speaker_token(name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", " ", str(name or "")).strip()
    token = "".join(part.capitalize() for part in token.split()[:2]) or "Narrator"
    return token[:30]


def format_dialogue_script(lines: Sequence[dict]) -> str:
    return "\n".join(f"{line.get('speaker', 'Narrator')}: {line.get('text', '')}" for line in lines)


def build_script_prompt(story_prompt: str, image_names: Sequence[str]) -> str:
    cast = ", ".join(image_names) if image_names else "(no images supplied)"
    canvas = detect_canvas(story_prompt)
    return f"""You are the writer for a short {canvas.name} cartoon story video ({canvas.width}x{canvas.height}).
Write a funny, human dialogue script from the USER STORY below.

USER STORY:
{story_prompt.strip()[:MAX_STORY_PROMPT_CHARS]}

AVAILABLE CHARACTER/POSE IMAGES (use these exact speaker names when a line
belongs to that character): {cast}

RETURN ONLY JSON:
{{"title": "short title", "lines": [
  {{"speaker": "Policeman", "text": "one spoken line"}},
  {{"speaker": "Prisoner", "text": "reply line"}}
]}}

RULES:
- 4 to 14 lines. Each line is one short spoken sentence (max ~18 words).
- Alternate speakers like a real conversation; give the LAST line the punchline.
- Use speaker names from the image list when they match a character.
- Plain spoken words only: no stage directions, no emojis, no markdown.
- JSON only. No commentary.
"""


def sanitize_script(raw: dict) -> list[dict]:
    lines_in = raw.get("lines") if isinstance(raw, dict) else None
    lines: list[dict] = []
    if isinstance(lines_in, list):
        for item in lines_in[:MAX_STORY_LINES]:
            if not isinstance(item, dict):
                continue
            text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:400]
            if not text:
                continue
            lines.append({"speaker": _speaker_token(item.get("speaker") or "Narrator"), "text": text})
    return lines


def write_dialogue(
    story_prompt: str,
    image_names: Sequence[str],
    ask_llm: AskLLM | None,
) -> tuple[list[dict], list[str]]:
    """LLM-written dialogue (falls back to treating the prompt as narration)."""
    log: list[str] = []
    if ask_llm is not None:
        try:
            raw_text = ask_llm(build_script_prompt(story_prompt, image_names))
            lines = sanitize_script(extract_json_object(raw_text or ""))
            if lines:
                log.append(f"LLM dialogue: {len(lines)} lines")
                return lines, log
            log.append("LLM dialogue empty; treating prompt as narration")
        except Exception as exc:  # never fatal: narration fallback below
            log.append(f"LLM dialogue failed ({exc}); treating prompt as narration")
    narration = re.sub(r"\s+", " ", story_prompt or "").strip()[:1200]
    return ([{"speaker": "Narrator", "text": narration}] if narration else []), log


# --------------------------------------------------------------------------
# Voice the dialogue with TTS and stitch one master audio
# --------------------------------------------------------------------------

def _run_ffmpeg(args: list[str], timeout: int = 600) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args],
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    if proc.returncode != 0:
        raise ManimVideoError("ffmpeg failed: " + ((proc.stderr or "").strip()[-600:] or "unknown error"))


def voice_and_stitch(
    lines: Sequence[dict],
    voice_line: VoiceLine,
    work_dir: str,
) -> tuple[str, list[dict], list[str]]:
    """Voice every line, measure it, and stitch a master mp3 with gaps.

    Returns (master_audio_path, timed_lines, log). Timed lines carry real
    ``start``/``end`` seconds on the stitched master timeline.
    """
    log: list[str] = []
    segment_paths: list[str] = []
    for index, line in enumerate(lines):
        raw_path = os.path.join(work_dir, f"line_{index:03d}.mp3")
        voice_line(str(line.get("speaker", "Narrator")), str(line.get("text", "")), raw_path)
        if not os.path.isfile(raw_path) or os.path.getsize(raw_path) == 0:
            raise ManimVideoError(f"TTS produced no audio for line {index + 1} ({line.get('speaker')}).")
        wav_path = os.path.join(work_dir, f"line_{index:03d}.wav")
        _run_ffmpeg(["-i", raw_path, "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", wav_path])
        segment_paths.append(wav_path)

    gap_path = os.path.join(work_dir, "gap.wav")
    _run_ffmpeg([
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono",
        "-t", str(LINE_GAP_SECONDS), "-c:a", "pcm_s16le", gap_path,
    ])

    concat_list = os.path.join(work_dir, "concat.txt")
    pieces: list[str] = []
    for path in segment_paths:
        pieces.append(path)
        pieces.append(gap_path)
    concat_list = os.path.join(work_dir, "concat.txt")
    Path(concat_list).write_text(
        "".join(f"file '{p.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for p in pieces),
        encoding="utf-8",
    )
    master_wav = os.path.join(work_dir, "master.wav")
    _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", concat_list, "-c:a", "pcm_s16le", master_wav])
    master_mp3 = os.path.join(work_dir, "master.mp3")
    _run_ffmpeg(["-i", master_wav, "-c:a", "libmp3lame", "-b:a", "160k", master_mp3])

    timed: list[dict] = []
    cursor = 0.0
    for line, path in zip(lines, segment_paths):
        seg_duration = probe_audio_duration(path)
        timed.append({
            "speaker": str(line.get("speaker", "Narrator")),
            "text": str(line.get("text", "")),
            "start": round(cursor, 3),
            "end": round(cursor + seg_duration, 3),
        })
        cursor += seg_duration + LINE_GAP_SECONDS
    log.append(f"TTS master audio: {len(timed)} lines, {cursor:.1f}s")
    return master_mp3, timed, log


# --------------------------------------------------------------------------
# Scene plan (LLM or deterministic fallback) + sanitizing
# --------------------------------------------------------------------------

def _clamp(value, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def _image_token(name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", str(name or "")).strip("_").lower()
    return token[:40] or "image"


POSE_SUFFIXES = (
    "_happy", "_talk", "_angry", "_sad", "_shrug", "_smirk", "_laugh",
    "_surprised", "_neutral", "_idle", "_smiling", "_serious", "_worried",
    "_excited", "_pose", "_expression",
)


def _character_base(token: str) -> str:
    base = _image_token(token)
    for suffix in POSE_SUFFIXES:
        if base.endswith(suffix) and len(base) > len(suffix):
            return base[: -len(suffix)]
    return base


def _names_match(a: str, b: str) -> bool:
    """Fuzzy speaker<->pose-base match: Policeman ~ police, Prisoner ~ prisoner."""
    ta, tb = _image_token(a), _image_token(b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    base_a, base_b = _character_base(ta), _character_base(tb)
    if base_a == base_b:
        return True
    return (
        ta.startswith(base_b) or tb.startswith(base_a)
        or base_b in ta or base_a in tb
        or ta in tb or tb in ta
    )


def split_images(images: dict[str, str]) -> tuple[str | None, dict[str, str]]:
    """Return (background_name, {pose_token: character_base}) for ALL poses."""
    background: str | None = None
    poses: dict[str, str] = {}
    for name, path in images.items():
        token = _image_token(name)
        stem = Path(str(path)).stem.lower()
        if background is None and (
            any(hint in token for hint in BACKGROUND_HINTS) or token in {"bg", "background"}
            or any(hint in stem for hint in BACKGROUND_HINTS)
        ):
            background = name
            continue
        poses[token] = _character_base(token) or token
    return background, poses


def image_metadata(images: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Best-effort dimensions/transparency facts for every supplied image."""
    facts: dict[str, dict[str, Any]] = {}
    try:
        from PIL import Image
    except Exception:
        return {name: {} for name in images}
    for name, path in images.items():
        try:
            with Image.open(path) as image:
                width, height = image.size
                facts[name] = {
                    "width": int(width),
                    "height": int(height),
                    "mode": str(image.mode),
                    "has_alpha": bool(image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info)),
                }
        except Exception:
            facts[name] = {}
    return facts


def build_image_study_prompt(image_names: Sequence[str]) -> str:
    labelled = "\n".join(f"- {name}" for name in image_names)
    return f"""Study every image in the order shown below, then describe what each one actually shows.
The images are supplied in this exact order:
{labelled}

RETURN ONLY JSON:
{{"images": [
  {{"name": "exact supplied name", "character": "person/character in this image or empty for a background",
    "expression": "happy/talk/angry/sad/shrug/smirk/laugh/surprised/neutral/other",
    "pose": "short pose/action description", "outfit": "short outfit description",
    "background": "what/where the background shows, or empty if transparent/cut-out",
    "transparent": true/false, "best_for": "which dialogue moment this image suits"}}
]}}

RULES:
- Return one entry for EVERY image, in the same order, using the exact supplied names.
- Judge the picture itself, not just its filename.
- JSON only. No markdown fences, no commentary.
"""


def sanitize_image_study(raw: dict, image_names: Sequence[str]) -> dict[str, dict[str, str]]:
    entries = raw.get("images") if isinstance(raw, dict) else None
    studied: dict[str, dict[str, str]] = {}
    if isinstance(entries, list):
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            # Positional fallback when the model paraphrases a filename.
            if name not in image_names and index < len(image_names):
                name = image_names[index]
            if name not in image_names:
                continue
            studied[name] = {
                "character": re.sub(r"\s+", " ", str(entry.get("character") or "")).strip()[:100],
                "expression": re.sub(r"\s+", " ", str(entry.get("expression") or "")).strip().lower()[:40],
                "pose": re.sub(r"\s+", " ", str(entry.get("pose") or "")).strip()[:160],
                "outfit": re.sub(r"\s+", " ", str(entry.get("outfit") or "")).strip()[:120],
                "background": re.sub(r"\s+", " ", str(entry.get("background") or "")).strip()[:160],
                "transparent": "true" if entry.get("transparent") is True else "false",
                "best_for": re.sub(r"\s+", " ", str(entry.get("best_for") or "")).strip()[:200],
            }
    return studied


def study_images_with_vision(
    images: dict[str, str],
    ask_vision_llm: AskVisionLLM | None,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Have a vision LLM inspect the actual images before scene planning."""
    log: list[str] = []
    if ask_vision_llm is None or not images:
        return {}, log + ["vision image study skipped (no vision LLM)"]
    ordered = list(images.items())[:MAX_IMAGE_STUDY_IMAGES]
    names = [name for name, _ in ordered]
    try:
        raw_text = ask_vision_llm(build_image_study_prompt(names), ordered)
        studied = sanitize_image_study(extract_json_object(raw_text or ""), names)
        if studied:
            log.append(f"vision image study: {len(studied)}/{len(names)} images described")
            return studied, log
        log.append("vision image study returned no usable entries; using filenames/metadata")
    except Exception as exc:
        log.append(f"vision image study failed ({exc}); using filenames/metadata")
    return {}, log


def format_image_study_for_director(
    images: dict[str, str],
    studied: dict[str, dict[str, str]],
) -> str:
    metadata = image_metadata(images)
    lines: list[str] = []
    for name in images:
        token = _image_token(name)
        facts = metadata.get(name) or {}
        size = f"{facts.get('width', '?')}x{facts.get('height', '?')}" if facts else "unknown size"
        alpha = "transparent cut-out" if facts.get("has_alpha") else "opaque/full-frame"
        note = studied.get(name) or {}
        if note:
            lines.append(
                f"- {token} [{size}, {alpha}]: character={note.get('character') or '?'}; "
                f"expression={note.get('expression') or '?'}; pose={note.get('pose') or '?'}; "
                f"outfit={note.get('outfit') or '?'}; background={note.get('background') or 'none'}; "
                f"best for: {note.get('best_for') or '?'}"
            )
        else:
            lines.append(f"- {token} [{size}, {alpha}]: filename only (no visual description)")
    return "\n".join(lines) or "(no images supplied)"


def build_scene_prompt(
    story_prompt: str,
    duration: float,
    timed_lines: Sequence[dict],
    image_names: Sequence[str],
    character_names: Sequence[str],
    has_background: bool,
    canvas: CanvasSpec | None = None,
    image_study: str = "",
) -> str:
    canvas = canvas or CANVASES["9:16"]
    timeline = "\n".join(
        f"[{line['start']:.2f}s -> {line['end']:.2f}s] {line['speaker']}: {line['text']}"
        for line in timed_lines[:60]
    ) or "(no timed lines; pace scenes evenly)"
    return f"""You are the director for a {canvas.name} cartoon story video.
Turn the USER STORY and the TIMED DIALOGUE into a SCENE PLAN (JSON only).

USER STORY:
{story_prompt.strip()[:MAX_STORY_PROMPT_CHARS]}

FACTS:
- Canvas is {canvas.label}. Audio lasts exactly {duration:.2f} seconds. Scenes must stay inside 0..{duration:.2f}.
- Characters (speaker names): {", ".join(character_names) or "(none)"}
- Image files you may place (use these exact names in "image"): {", ".join(image_names) or "(none)"}
- Background image available: {"yes" if has_background else "no (use gradient)"}

IMAGE STUDY (a vision model already inspected the actual pictures; use these
descriptions — not just filenames — to choose poses, expressions and placement):
{image_study or "(no image study available)"}

TIMED DIALOGUE (one scene per line works best; the speaker is in front):
{timeline}

RETURN ONLY THIS JSON SHAPE:
{{"backgroundColor": "#141824", "scenes": [
  {{"start": 0.0, "end": 2.4, "text": "optional top card or empty",
    "camera": {{"scale": 1.08, "x": -0.3, "y": 0.0}},
    "characters": [
      {{"name": "Policeman", "image": "police_talk", "x": -0.45, "y": 0.0, "scale": 1.0}},
      {{"name": "Prisoner", "image": "prisoner_idle", "x": 0.45, "y": 0.05, "scale": 0.95}}
    ]}}
]}}

RULES:
- 3 to {MAX_STORY_SCENES} scenes. Prefer ONE scene per dialogue line, starting exactly at each line's start.
- The SPEAKING character gets the pose/expression from the IMAGE STUDY that matches the line (talk/laugh/angry/shrug/surprised/happy) and a slightly bigger scale; others react quietly.
- Camera: scale 1.0 = wide, 1.15-1.35 = punch-in close-up on the speaker (x/y shift toward them). Vary it like a human editor.
- x/y in [-1, 1] (left/right, up/down). scale 0.7..1.3.
- "text": leave empty unless a short on-screen card helps (max 6 words).
- JSON only. No markdown fences, no commentary.
"""


def sanitize_scenes(
    raw: dict,
    duration: float,
    timed_lines: Sequence[dict],
    pose_tokens: dict[str, str],
    character_names: Sequence[str],
) -> dict:
    """Validate/clamp an LLM scene plan; fill gaps from timed lines."""
    known_images = set(pose_tokens.keys())
    first_image_for: dict[str, str] = {}
    for token, base in pose_tokens.items():
        first_image_for.setdefault(base, token)
    default_image = next(iter(known_images), None)

    def pick_image(char_name: str, wanted: object) -> str | None:
        token = _image_token(str(wanted or ""))
        if token in known_images:
            return token
        # Fuzzy: wanted pose of the same character, then any pose of theirs.
        wanted_base = _character_base(token) if token else ""
        for candidate in known_images:
            if token and _names_match(candidate, token) and _character_base(candidate) == wanted_base:
                return candidate
        for candidate in known_images:
            if _names_match(char_name, pose_tokens.get(candidate, candidate)):
                return candidate
        for base, first in first_image_for.items():
            if _names_match(char_name, base):
                return first
        return default_image

    scenes_in = raw.get("scenes") if isinstance(raw, dict) else None
    scenes: list[dict] = []
    if isinstance(scenes_in, list):
        for item in scenes_in[:MAX_STORY_SCENES]:
            if not isinstance(item, dict):
                continue
            start = _clamp(item.get("start", 0), 0.0, max(0.0, duration - 0.1), 0.0)
            end = _clamp(item.get("end", start + 2.0), start + 0.2, duration, start + 2.0)
            chars: list[dict] = []
            chars_in = item.get("characters") if isinstance(item.get("characters"), list) else []
            for c in chars_in[:MAX_CHARACTERS]:
                if not isinstance(c, dict):
                    continue
                name = _speaker_token(c.get("name") or "Narrator")
                image = pick_image(name, c.get("image"))
                if not image:
                    continue
                chars.append({
                    "name": name,
                    "image": image,
                    "x": round(_clamp(c.get("x"), -1.0, 1.0, 0.0), 3),
                    "y": round(_clamp(c.get("y"), -1.0, 1.0, 0.0), 3),
                    "scale": round(_clamp(c.get("scale"), 0.7, 1.3, 1.0), 3),
                    "flip": bool(c.get("flip")),
                })
            camera_in = item.get("camera") if isinstance(item.get("camera"), dict) else {}
            text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:80]
            scene: dict = {
                "start": round(start, 2),
                "end": round(end, 2),
                "transition": round(_clamp(item.get("transition", 0.35), 0.0, 1.0, 0.35), 2),
                "camera": {
                    "scale": round(_clamp(camera_in.get("scale"), 0.9, 1.5, 1.0), 3),
                    "x": round(_clamp(camera_in.get("x"), -1.0, 1.0, 0.0), 3),
                    "y": round(_clamp(camera_in.get("y"), -1.0, 1.0, 0.0), 3),
                },
                "characters": chars,
            }
            if text:
                scene["text"] = text
            scenes.append(scene)

    scenes.sort(key=lambda s: s["start"])
    if not scenes and timed_lines:
        scenes = fallback_scenes(duration, timed_lines, pose_tokens, character_names)
    # Guarantee full coverage: first scene starts at 0, last ends at duration,
    # and scenes are contiguous (each end meets the next start).
    if scenes:
        scenes[0]["start"] = 0.0
        scenes[-1]["end"] = round(duration, 2)
        for i in range(len(scenes) - 1):
            scenes[i]["end"] = scenes[i + 1]["start"]
            if scenes[i]["end"] - scenes[i]["start"] < 0.2:
                scenes[i]["end"] = round(scenes[i]["start"] + 0.2, 2)

    background_color = str(raw.get("backgroundColor") or "#141824") if isinstance(raw, dict) else "#141824"
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background_color):
        background_color = "#141824"
    title = re.sub(r"\s+", " ", str(raw.get("title") or "")).strip()[:80] if isinstance(raw, dict) else ""
    return {"title": title, "backgroundColor": background_color, "scenes": scenes}


def fallback_scenes(
    duration: float,
    timed_lines: Sequence[dict],
    pose_tokens: dict[str, str],
    character_names: Sequence[str],
) -> list[dict]:
    """One scene per dialogue line: speaker front, others beside, punch-in."""
    first_image_for: dict[str, str] = {}
    for token, base in pose_tokens.items():
        first_image_for.setdefault(base, token)
    names = list(character_names) or sorted(first_image_for.keys())

    def image_for(name: str) -> str | None:
        for base, token in first_image_for.items():
            if _names_match(name, base):
                return token
        return next(iter(first_image_for.values()), None)

    def canonical(name: str) -> str:
        for known in names:
            if _names_match(name, known):
                return known
        return name

    scenes: list[dict] = []
    for line in timed_lines:
        speaker = canonical(_speaker_token(line.get("speaker", "Narrator")))
        chars: list[dict] = []
        if speaker in names:
            chars.append({
                "name": speaker,
                "image": image_for(speaker),
                "x": -0.18 if len(names) > 1 else 0.0,
                "y": 0.0,
                "scale": 1.08,
                "flip": False,
            })
            for other in names:
                if other == speaker:
                    continue
                chars.append({
                    "name": other,
                    "image": image_for(other),
                    "x": 0.48,
                    "y": 0.06,
                    "scale": 0.92,
                    "flip": False,
                })
        elif names:
            chars.append({
                "name": names[0],
                "image": image_for(names[0]),
                "x": 0.0, "y": 0.0, "scale": 1.0, "flip": False,
            })
        chars = [c for c in chars if c.get("image")]
        scenes.append({
            "start": round(float(line.get("start", 0.0)), 2),
            "end": round(float(line.get("end", duration)), 2),
            "transition": 0.35,
            "camera": {
                "scale": 1.16 if speaker in names else 1.0,
                "x": -0.25 if speaker in names and len(names) > 1 else 0.0,
                "y": 0.0,
            },
            "characters": chars,
        })
    if not scenes:
        scenes = [{
            "start": 0.0, "end": round(duration, 2), "transition": 0.0,
            "camera": {"scale": 1.05, "x": 0.0, "y": 0.0},
            "characters": [
                {"name": n, "image": image_for(n), "x": 0.0, "y": 0.0, "scale": 1.0, "flip": False}
                for n in names
            ],
        }]
        scenes[0]["characters"] = [c for c in scenes[0]["characters"] if c.get("image")]
    return scenes


def plan_scenes(
    story_prompt: str,
    duration: float,
    timed_lines: Sequence[dict],
    images: dict[str, str],
    ask_llm: AskLLM | None,
    canvas: CanvasSpec | None = None,
    image_study_text: str = "",
) -> tuple[dict, dict, list[str]]:
    """Return (plan, staged_token_map, log). staged_token_map: token -> source path."""
    log: list[str] = []
    background_name, pose_tokens = split_images(images)
    staged: dict[str, str] = {}
    if background_name and background_name in images:
        staged["background"] = images[background_name]
    for token in pose_tokens:
        for name, path in images.items():
            if _image_token(name) == token:
                staged[token] = path
                break
    image_names = list(staged.keys())
    character_names = sorted({_speaker_token(base) for base in pose_tokens.values()})
    canvas = canvas or CANVASES["9:16"]

    plan: dict | None = None
    if ask_llm is not None:
        try:
            raw_text = ask_llm(build_scene_prompt(
                story_prompt, duration, timed_lines, image_names,
                character_names, background_name is not None,
                canvas=canvas, image_study=image_study_text,
            ))
            plan = sanitize_scenes(
                extract_json_object(raw_text or ""), duration, timed_lines,
                pose_tokens, character_names,
            )
            log.append(f"LLM scene plan: {len(plan['scenes'])} scenes")
        except Exception as exc:
            log.append(f"LLM scene plan failed ({exc}); fallback scenes")
            plan = None
    if not plan or not plan.get("scenes"):
        plan = sanitize_scenes(
            {"scenes": fallback_scenes(duration, timed_lines, pose_tokens, character_names)},
            duration, timed_lines, pose_tokens, character_names,
        )
        log.append(f"fallback scenes: {len(plan['scenes'])}")
    return plan, staged, log


def assign_lines_from_cues(
    cues: Sequence[tuple[float, float, str]],
    script_lines: Sequence[dict] | None,
    duration: float,
) -> list[dict]:
    """Uploaded-audio path: attach Whisper cues to script speakers in order."""
    if script_lines:
        timed: list[dict] = []
        cursor = 0.0
        per_line = max(0.1, duration / max(1, len(script_lines)))
        for line in script_lines:
            start = cursor
            end = min(duration, cursor + per_line)
            timed.append({"speaker": line["speaker"], "text": line["text"], "start": round(start, 2), "end": round(end, 2)})
            cursor = end
        return timed
    return [
        {"speaker": "Narrator", "text": text, "start": round(s, 2), "end": round(e, 2)}
        for s, e, text in cues
    ]


# --------------------------------------------------------------------------
# Remotion render (StoryVideo composition)
# --------------------------------------------------------------------------

STORY_RENDER_SCRIPT = r"""
import fs from 'node:fs/promises';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { renderMedia, selectComposition, ensureBrowser } from '@remotion/renderer';

const repoDir = process.env.REMOTION_REPO_DIR;
const workDir = process.env.REMOTION_WORK_DIR;
const propsPath = path.join(workDir, 'props.json');
const inputProps = JSON.parse(await fs.readFile(propsPath, 'utf8'));
const entryPoint = path.join(repoDir, 'remotion', 'index.jsx');
const publicDir = path.join(workDir, 'public');
await fs.mkdir(publicDir, { recursive: true });
const staged = JSON.parse(await fs.readFile(path.join(workDir, 'staged.json'), 'utf8'));
for (const [token, fileName] of Object.entries(staged)) {
  try { await fs.copyFile(path.join(workDir, fileName), path.join(publicDir, fileName)); } catch {}
}
await ensureBrowser();
const serveUrl = await bundle({ entryPoint, publicDir, webpackOverride: (c) => c });
const composition = await selectComposition({ serveUrl, id: 'StoryVideo', inputProps });
const outputLocation = path.join(workDir, 'rendered.mp4');
await renderMedia({ codec: 'h264', composition, inputProps, outputLocation, serveUrl });
console.log('Rendered ' + outputLocation);
"""


def render_story_with_remotion(
    *,
    staged_images: dict[str, str],  # token -> source path ("background" token = bg)
    audio_path: str,
    output_path: str,
    width: int,
    height: int,
    duration: float,
    plan: dict,
    timed_lines: Sequence[dict],
    caption_mode: str = "none",
    timeout: int = 1800,
) -> str:
    if not remotion_available():
        raise ManimVideoError(remotion_install_hint())
    work_dir = tempfile.mkdtemp(prefix="story_video_")
    try:
        staged_audio = os.path.join(work_dir, "audio.mp3")
        normalize_audio(audio_path, staged_audio)

        staged_files: dict[str, str] = {"audio.mp3": "audio.mp3"}
        for token, src_path in staged_images.items():
            file_name = f"{token}.png"
            normalize_character_image(src_path, os.path.join(work_dir, file_name))
            staged_files[token] = file_name

        def file_for(token: str | None) -> str | None:
            if token and token in staged_files:
                return staged_files[token]
            return None

        scenes: list[dict] = []
        for scene in plan.get("scenes", []):
            scenes.append({
                "start": scene.get("start", 0.0),
                "end": scene.get("end", duration),
                "transition": scene.get("transition", 0.35),
                "camera": scene.get("camera", {"scale": 1.0, "x": 0.0, "y": 0.0}),
                "text": scene.get("text", ""),
                "characters": [
                    {
                        "name": c.get("name", "Narrator"),
                        "image": file_for(c.get("image")),
                        "x": c.get("x", 0.0),
                        "y": c.get("y", 0.0),
                        "scale": c.get("scale", 1.0),
                        "flip": bool(c.get("flip")),
                    }
                    for c in scene.get("characters", [])
                    if file_for(c.get("image"))
                ],
            })

        props = {
            "audioName": "audio.mp3",
            "width": width, "height": height, "fps": FPS,
            "durationSeconds": round(duration, 3),
            "background": file_for("background"),
            "backgroundColor": plan.get("backgroundColor", "#141824"),
            "captionMode": caption_mode if caption_mode in {"none", "word", "line"} else "none",
            "scenes": scenes,
            "lines": [
                {"speaker": l.get("speaker", "Narrator"), "text": l.get("text", ""),
                 "start": round(float(l.get("start", 0.0)), 3), "end": round(float(l.get("end", 0.0)), 3)}
                for l in timed_lines
            ],
        }
        Path(work_dir, "props.json").write_text(json.dumps(props), encoding="utf-8")
        Path(work_dir, "staged.json").write_text(json.dumps(staged_files), encoding="utf-8")
        script_path = os.path.join(work_dir, "render.mjs")
        Path(script_path).write_text(STORY_RENDER_SCRIPT, encoding="utf-8")
        try:
            os.symlink(REPO_DIR / "node_modules", Path(work_dir) / "node_modules")
        except OSError:
            pass
        env = {
            **os.environ,
            "REMOTION_REPO_DIR": str(REPO_DIR),
            "REMOTION_WORK_DIR": work_dir,
            "NODE_PATH": str(REPO_DIR / "node_modules"),
        }
        proc = subprocess.run(
            ["node", script_path], cwd=str(REPO_DIR), env=env,
            capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=timeout, check=False,
        )
        rendered = os.path.join(work_dir, "rendered.mp4")
        if proc.returncode != 0 or not os.path.isfile(rendered) or os.path.getsize(rendered) == 0:
            tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-2000:]
            raise ManimVideoError(f"Remotion story render failed:\n{tail}")
        os.makedirs(str(Path(output_path).parent), exist_ok=True)
        mux_audio(rendered, staged_audio, str(output_path))
        return str(output_path)
    except subprocess.TimeoutExpired as exc:
        raise ManimVideoError(f"Remotion story render timed out after {timeout}s.") from exc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def render_story_from_plan(
    *,
    images: dict[str, str],
    audio_path: str,
    output_path: str,
    plan: dict,
    timed_lines: Sequence[dict],
    canvas: CanvasSpec,
    caption_mode: str = "none",
    timeout: int = 1800,
) -> StoryJobResult:
    """Render-only path used by the tagvideo worker (TG_TAG plans, EC2 renders)."""
    staged: dict[str, str] = {}
    background_name, pose_tokens = split_images(images)
    if background_name and background_name in images:
        staged["background"] = images[background_name]
    for token in pose_tokens:
        for name, path in images.items():
            if _image_token(name) == token:
                staged[token] = path
                break
    duration = probe_audio_duration(audio_path)
    render_story_with_remotion(
        staged_images=staged, audio_path=audio_path, output_path=output_path,
        width=int(canvas.width), height=int(canvas.height), duration=duration,
        plan=plan, timed_lines=timed_lines, caption_mode=caption_mode, timeout=timeout,
    )
    character_count = len({c.get("name") for s in plan.get("scenes", []) for c in s.get("characters", [])})
    return StoryJobResult(
        video_path=str(output_path), engine="remotion", duration=duration,
        scene_count=len(plan.get("scenes", [])), line_count=len(timed_lines),
        character_count=character_count, width=int(canvas.width), height=int(canvas.height),
        audio_source="uploaded", canvas=canvas.name, plan=plan,
        log=[f"canvas {canvas.label}", "render-only (plan supplied by TG_TAG)"],
    )


def transcribe_story_cues(audio_path: str) -> list[dict]:
    """Whisper cues as JSON-safe dicts for the TG_TAG planner."""
    return [
        {"start": round(float(s), 3), "end": round(float(e), 3), "text": str(t)}
        for s, e, t in transcribe_cues(audio_path)
    ]


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_story_video(
    *,
    prompt: str,
    images: dict[str, str] | None = None,
    audio_path: str | None = None,
    script_lines: Sequence[dict] | None = None,
    voice_line: VoiceLine | None = None,
    output_path: str,
    width: int | None = None,
    height: int | None = None,
    canvas: CanvasSpec | str | None = None,
    ask_llm: AskLLM | None = None,
    ask_vision_llm: AskVisionLLM | None = None,
    use_whisper: bool = True,
    caption_mode: str = "none",
    timeout: int = 1800,
) -> StoryJobResult:
    """Build a story video. Exactly one audio source is required:

    - ``audio_path`` (uploaded master audio), or
    - ``voice_line`` TTS callable (script from ``script_lines`` or LLM).

    Canvas: an explicit ``canvas``/``width``+``height`` wins; otherwise the
    ratio is detected from the prompt/script text (default 9:16). When a
    vision LLM is supplied it studies the actual images first and those
    descriptions are given to the scene director.
    """
    images = dict(images or {})
    if len(images) > MAX_STORY_IMAGES:
        raise ManimVideoError(f"Too many images (max {MAX_STORY_IMAGES}).")
    for name, path in images.items():
        if not os.path.isfile(path):
            raise ManimVideoError(f"Image '{name}' not found.")
    if not prompt and not script_lines and not audio_path:
        raise ManimVideoError("Give a story prompt, a dialogue script, or master audio.")
    if not remotion_available():
        raise ManimVideoError(remotion_install_hint())

    log: list[str] = []
    if isinstance(canvas, str):
        canvas = CANVASES.get(canvas.strip().lower()) or detect_canvas(canvas)
    elif canvas is None and width and height:
        canvas = CanvasSpec(f"{width}:{height}", int(width), int(height))
    if canvas is None:
        canvas = detect_canvas(prompt or format_dialogue_script(script_lines or []))
    width, height = int(canvas.width), int(canvas.height)
    log.append(f"canvas {canvas.label}")

    studied_images, study_log = study_images_with_vision(images, ask_vision_llm)
    log += study_log
    image_study_text = format_image_study_for_director(images, studied_images)

    timed_lines: list[dict] = []
    audio_source = ""
    master_audio = audio_path

    if audio_path:
        if not os.path.isfile(audio_path):
            raise ManimVideoError("Audio file not found.")
        duration = probe_audio_duration(audio_path)
        if duration > MAX_AUDIO_SECONDS:
            raise ManimVideoError(
                f"Audio is {duration/60:.1f} minutes; the limit is {MAX_AUDIO_SECONDS//60} minutes."
            )
        cues = transcribe_cues(audio_path) if use_whisper else []
        timed_lines = assign_lines_from_cues(cues, script_lines, duration)
        log.append(f"uploaded audio {duration:.2f}s, whisper cues: {len(cues)}")
        audio_source = "uploaded"
    else:
        if voice_line is None:
            raise ManimVideoError(
                "No audio supplied and no TTS voice configured. Upload your master "
                "audio, or set ELEVENLABS_API_KEY / a saved voice profile."
            )
        lines = list(script_lines or [])
        if not lines:
            lines, write_log = write_dialogue(
                prompt, list(images.keys()), ask_llm,
            )
            log += write_log
        if not lines:
            raise ManimVideoError("No dialogue lines to voice. Send a longer story prompt or a script.")
        work_dir = tempfile.mkdtemp(prefix="story_tts_")
        try:
            master_audio, timed_lines, voice_log = voice_and_stitch(lines, voice_line, work_dir)
            log += voice_log
            duration = probe_audio_duration(master_audio)
            # Keep the stitched master next to the output until render is done.
            keep_audio = os.path.join(tempfile.mkdtemp(prefix="story_master_"), "master.mp3")
            shutil.copyfile(master_audio, keep_audio)
            master_audio = keep_audio
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        audio_source = "tts"

    if duration > MAX_AUDIO_SECONDS:
        raise ManimVideoError(
            f"Story audio is {duration/60:.1f} minutes; the limit is {MAX_AUDIO_SECONDS//60} minutes."
        )

    plan, staged, plan_log = plan_scenes(
        prompt or format_dialogue_script(timed_lines), duration, timed_lines,
        images, ask_llm, canvas=canvas, image_study_text=image_study_text,
    )
    log += plan_log

    render_story_with_remotion(
        staged_images=staged,
        audio_path=master_audio,
        output_path=output_path,
        width=width,
        height=height,
        duration=duration,
        plan=plan,
        timed_lines=timed_lines,
        caption_mode=caption_mode,
        timeout=timeout,
    )
    character_count = len({c.get("name") for s in plan.get("scenes", []) for c in s.get("characters", [])})
    return StoryJobResult(
        video_path=str(output_path),
        engine="remotion",
        duration=duration,
        scene_count=len(plan.get("scenes", [])),
        line_count=len(timed_lines),
        character_count=character_count,
        width=width,
        height=height,
        audio_source=audio_source,
        canvas=canvas.name,
        image_study=studied_images,
        plan=plan,
        log=log,
    )


# --------------------------------------------------------------------------
# CLI / self-test
# --------------------------------------------------------------------------

def _self_test() -> int:
    print("remotion_available:", remotion_available())
    with tempfile.TemporaryDirectory(prefix="story_selftest_") as tmp:
        def color_png(name: str, color: str, size: str = "300x420") -> str:
            path = os.path.join(tmp, name)
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:d=0.04",
                 "-frames:v", "1", path],
                capture_output=True, stdin=subprocess.DEVNULL, check=True,
            )
            return path

        def fake_voice(speaker: str, text: str, out_path: str) -> None:
            freq = 220 if speaker == "Policeman" else 330
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1.2",
                 "-c:a", "libmp3lame", out_path],
                capture_output=True, stdin=subprocess.DEVNULL, check=True,
            )

        images = {
            "background": color_png("jail.png", "slategray", "720x1280"),
            "police_talk": color_png("police_talk.png", "navy"),
            "police_laugh": color_png("police_laugh.png", "royalblue"),
            "prisoner_idle": color_png("prisoner_idle.png", "orange"),
        }
        lines = [
            {"speaker": "Policeman", "text": "Bro, you have been here ten years."},
            {"speaker": "Prisoner", "text": "And I still owe you rent."},
        ]
        out = os.path.join(tmp, "story.mp4")
        result = build_story_video(
            prompt="A policeman teases an old prisoner in a cell.",
            images=images,
            script_lines=lines,
            voice_line=fake_voice,
            output_path=out,
            width=720, height=1280,
            ask_llm=None, use_whisper=False,
        )
        print("engine:", result.engine, "| duration:", round(result.duration, 2),
              "| scenes:", result.scene_count, "| lines:", result.line_count,
              "| audio:", result.audio_source, "| size:", os.path.getsize(out))
        print("log:", result.log)
        assert os.path.getsize(out) > 0
        assert result.scene_count >= 1 and result.line_count == 2
        print("STORY SELF-TEST OK ->", out)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Story prompt/script + images (+ audio or TTS) -> Remotion story video")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--script", default="", help="dialogue script file (Name: line per line)")
    parser.add_argument("--image", action="append", default=[], help="NAME=path or path (repeatable)")
    parser.add_argument("--background", default="", help="background image path")
    parser.add_argument("--audio", default="", help="uploaded master audio (skips TTS)")
    parser.add_argument("--out", default="story_video.mp4")
    # Width/height default to None so detect_canvas(prompt/script) can win;
    # pass --canvas (e.g. 16:9, yt, vertical) or explicit --width/--height to force.
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--canvas", default="", help="e.g. 16:9, 9:16, 1:1, yt, vertical (default: detect from prompt/script)")
    parser.add_argument("--captions", default="none", choices=["none", "word", "line"])
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-whisper", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()

    images: dict[str, str] = {}
    for spec in args.image:
        if "=" in spec:
            name, path = spec.split("=", 1)
            images[name.strip()] = path.strip()
        else:
            images[Path(spec).stem] = spec
    if args.background:
        images["background"] = args.background

    script_lines = None
    if args.script:
        script_lines = parse_dialogue_script(Path(args.script).read_text(encoding="utf-8"))

    ask_llm = None
    voice_line = None
    if not args.no_llm:
        try:
            from manim_video import _cli_ask_llm
            ask_llm = _cli_ask_llm
        except Exception:
            ask_llm = None
    if not args.audio:
        def cli_voice(speaker: str, text: str, out_path: str) -> None:
            # CLI demo voice: sine tones (real bots inject ElevenLabs/cloned TTS).
            freq = 220 if speaker.lower().startswith("police") else 330
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1.2",
                 "-c:a", "libmp3lame", out_path],
                capture_output=True, stdin=subprocess.DEVNULL, check=True,
            )
        voice_line = cli_voice

    result = build_story_video(
        prompt=args.prompt,
        images=images,
        audio_path=args.audio or None,
        script_lines=script_lines,
        voice_line=voice_line,
        output_path=args.out,
        width=args.width,
        height=args.height,
        canvas=args.canvas.strip() or None,
        ask_llm=ask_llm,
        use_whisper=not args.no_whisper,
        caption_mode=args.captions,
    )
    print(json.dumps({
        "video": result.video_path, "engine": result.engine,
        "duration": result.duration, "scenes": result.scene_count,
        "lines": result.line_count, "characters": result.character_count,
        "audio_source": result.audio_source, "log": result.log,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
