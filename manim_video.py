"""Prompt + character-sheet image + audio -> synchronized Manim video.

Pipeline (see README_MANIM.md):
  1. Probe the exact audio duration (ffprobe) -- the audio is the master
     timeline for the whole video.
  2. Transcribe word-timed cues with faster-whisper (auto_caption), so the
     LLM can place actions at exact spoken moments ("at 3.4s, on 'Stop!'").
  3. Ask the configured LLM (Gemini or OpenAI, same helpers as /ai) to write
     ONE Manim scene class that loads the character sheet and animates it
     to those timestamps. The generated code is validated statically and
     never executed unsafely; one automatic repair round is attempted.
  4. Render with `manim render` (headless, no display needed on EC2).
  5. Mux the render with the ORIGINAL audio via ffmpeg (-c:v copy), so the
     final MP4 is perfectly in sync and exactly as long as the audio --
     even if Manim's own timing drifts by a frame or two.

Manim is an OPTIONAL dependency: if it (or its system libraries) are not
installed, importing this module still works and `manim_available()` simply
returns False, so the rest of the bot is unaffected. See README_MANIM.md
for the EC2/Heroku/Render install steps.

CLI (manual test on a server):
    python manim_video.py --self-test
    python manim_video.py --prompt "..." --image character.png \
        --audio voiceover.mp3 --out final.mp4 [--width 1080 --height 1920]
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

SCENE_CLASS = "PromptScene"
CHARACTER_FILENAME = "character.png"
AUDIO_FILENAME = "audio.mp3"
DEFAULT_WIDTH = 1080
DEFAULT_HEIGHT = 1920
DEFAULT_QUALITY = "medium_quality"  # 720p30; use high_quality for 1080p
MAX_AUDIO_SECONDS = 1800  # 30 minutes, matching other long renders
MAX_PROMPT_CHARS = 8000
RENDER_TIMEOUT_SECONDS = 1800

# Words that must never appear in LLM-generated scene code. The scene runs
# in a subprocess, but we still refuse obvious escape hatches.
FORBIDDEN_TOKENS = (
    "__import__", "import os", "import sys", "import subprocess",
    "import shutil", "import socket", "import urllib", "import requests",
    "eval(", "exec(", "open(", "input(", "compile(", "__builtins__",
    "globals(", "locals(", "getattr(", "setattr(", "delattr(",
    "os.", "sys.", "subprocess", "shutil", "pathlib", "socket",
    "urllib", "requests", "eval", "exec",
)

ALLOWED_IMPORTS = ("manim", "numpy")


class ManimVideoError(RuntimeError):
    """User-facing failure in the Manim pipeline."""


@dataclass
class ManimJobResult:
    video_path: str
    scene_path: str
    duration: float
    cue_count: int
    width: int
    height: int
    log: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Environment / availability
# --------------------------------------------------------------------------

def manim_available() -> bool:
    """True when the `manim` CLI is on PATH (or importable as a module)."""
    if shutil.which("manim"):
        return True
    try:
        import manim  # noqa: F401
        return True
    except Exception:
        return False


def manim_install_hint() -> str:
    return (
        "Manim is not installed on this server. On EC2/Ubuntu run:\n"
        "  sudo apt install -y ffmpeg gcc g++ libcairo2-dev "
        "libpango1.0-dev pkg-config python3-dev fonts-dejavu-core\n"
        "  pip install manim\n"
        "Then restart the bot. See README_MANIM.md in the TG_TAG repo."
    )


def probe_audio_duration(audio_path: str) -> float:
    """Exact duration in seconds via ffprobe (falls back to mediainfo-ish)."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
        ],
        capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:
        raise ManimVideoError(
            "Could not read the audio duration: " + (result.stderr or "").strip()[-300:]
        )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise ManimVideoError("Could not read the audio duration.") from exc
    if duration <= 0:
        raise ManimVideoError("The audio file has no playable duration.")
    return duration


# --------------------------------------------------------------------------
# Timing cues (Whisper) -- best effort, never fatal
# --------------------------------------------------------------------------

def transcribe_cues(audio_path: str) -> list[tuple[float, float, str]]:
    """Return (start, end, text) cues; [] when speech/Whisper unavailable."""
    try:
        from auto_caption import transcribe_caption_cues
        cues = transcribe_caption_cues(
            audio_path,
            max_transcription_seconds=max(30, int(MAX_AUDIO_SECONDS)),
        )
        return [(float(c.start), float(c.end), str(c.text).strip()) for c in cues if str(c.text).strip()]
    except Exception:
        return []


def format_cue_timeline(cues: Sequence[tuple[float, float, str]], duration: float) -> str:
    if not cues:
        return (
            f"No clear speech timestamps were detected (music/noise or no "
            f"speech). Pace animations evenly across the full {duration:.1f}s."
        )
    lines = [
        "Timed spoken cues (seconds) -- place actions at these moments:",
        f"Total audio duration: {duration:.2f}s",
    ]
    for start, end, text in cues[:120]:
        lines.append(f"[{start:.2f}s -> {end:.2f}s] {text}")
    if len(cues) > 120:
        lines.append(f"... ({len(cues) - 120} more cues omitted; keep pacing even)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# LLM prompt + code extraction/validation
# --------------------------------------------------------------------------

def build_scene_prompt(
    user_prompt: str,
    duration: float,
    cues: Sequence[tuple[float, float, str]],
    width: int,
    height: int,
    *,
    has_character: bool = True,
    aspect: str = "portrait",
) -> str:
    timeline = format_cue_timeline(cues, duration)
    character_note = (
        f'The character sheet image is saved next to your scene file as '
        f'"{CHARACTER_FILENAME}". Load it with ImageMobject("{CHARACTER_FILENAME}"). '
        "If it has transparency keep it; otherwise it is placed as-is."
        if has_character else
        "No character image was provided; build the scene from shapes/text only."
    )
    return f"""Write ONE complete Manim (Community v0.19+) Python scene for a video.

USER REQUEST:
{user_prompt.strip()[:MAX_PROMPT_CHARS]}

FIXED FACTS (do not change these):
- Canvas: {width}x{height} ({aspect}). Set config.pixel_width={width} and config.pixel_height={height} at module top.
- Master audio file "{AUDIO_FILENAME}" sits next to the scene file and lasts exactly {duration:.2f} seconds. The video MUST end at {duration:.2f}s: make all run_time values and self.wait(...) calls sum to {duration:.2f} (last wait pads to the end). Call self.add_sound("{AUDIO_FILENAME}") as the FIRST line of construct().
- {character_note}
- Coordinate system: x in [-7.11, 7.11], y in [-4, 4] for this canvas ratio. Keep everything on screen. Place the character with .move_to([...]) / .scale(...) / .shift(...). Example: character at [-3.5, 0, 0], scaled to height 3.
- {timeline}

RULES:
- Output ONLY Python code in a single ```python fenced block. No explanation.
- Imports allowed ONLY: `from manim import *` and optionally `import numpy as np`.
- Exactly one class: `class {SCENE_CLASS}(Scene):` with a construct(self) method.
- Use only safe animation APIs: FadeIn/FadeOut, Create, Write, Transform, ReplacementTransform, Indicate, Wiggle, GrowFromCenter, Slide, Succession, AnimationGroup, and mobject methods (move_to, scale, shift, rotate, set_opacity, set_color, next_to, to_edge, arrange). Text(...) is allowed; avoid Tex/MathTex (needs LaTeX).
- NEVER use: open/eval/exec/__import__/os/sys/subprocess/network/file access. Never read files other than the character image and audio named above.
- Pace every action to the cue timestamps above (e.g. character raises/moves exactly when its cue is spoken). End with self.wait(...) so total time = {duration:.2f}s.
- Keep the code short and robust: under 150 lines, no external assets, no random unseeded loops that could run long.
"""


def extract_python_code(text: str) -> str:
    """Pull the first python fenced block (or bare code) out of an LLM reply."""
    if not text:
        return ""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else text
    return code.strip()


def validate_scene_code(code: str) -> list[str]:
    """Static checks. Returns a list of problems ([] means OK to render)."""
    problems: list[str] = []
    if not code.strip():
        return ["empty code"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = ""
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
            elif node.names:
                module = node.names[0].name
            root = module.split(".")[0]
            if root not in ALLOWED_IMPORTS:
                problems.append(f"forbidden import: {module}")
        if isinstance(node, ast.Name) and node.id in {"eval", "exec", "open", "compile", "__import__"}:
            problems.append(f"forbidden call: {node.id}()")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"forbidden dunder access: .{node.attr}")
    scene_classes = [
        n.name for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == SCENE_CLASS
    ]
    if not scene_classes:
        problems.append(f"missing `class {SCENE_CLASS}(Scene)`")
    lowered = code.lower()
    for token in FORBIDDEN_TOKENS:
        if token in lowered:
            # `import os` etc. already covered; still flag the rest.
            if token.startswith("import ") or token in {"os.", "sys."}:
                continue
            problems.append(f"forbidden token present: {token!r}")
            break
    if AUDIO_FILENAME not in code:
        problems.append(f'scene must call self.add_sound("{AUDIO_FILENAME}")')
    if CHARACTER_FILENAME in code and "ImageMobject" not in code:
        problems.append("character image must be loaded with ImageMobject(...)")
    return problems


# --------------------------------------------------------------------------
# Render + mux
# --------------------------------------------------------------------------

def _run(cmd: list[str], *, cwd: str, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=timeout, check=False,
    )


def render_scene(
    scene_path: str,
    work_dir: str,
    *,
    quality: str = DEFAULT_QUALITY,
    timeout: int = RENDER_TIMEOUT_SECONDS,
) -> str:
    """Render with the manim CLI; return the produced mp4 path."""
    # Manim CLI takes -q l|m|h|p|k, not config names like medium_quality.
    quality_flags = {
        "low_quality": "-ql", "l": "-ql",
        "medium_quality": "-qm", "m": "-qm",
        "high_quality": "-qh", "h": "-qh",
        "production_quality": "-qk", "k": "-qk",
    }
    qflag = quality_flags.get(str(quality).strip().lower(), "-qm")
    exe = shutil.which("manim")
    if not exe:
        # Fall back to `python -m manim` when the console script is missing.
        cmd = [os.sys.executable, "-m", "manim", "render", qflag,
               "--media_dir", work_dir, scene_path, SCENE_CLASS]
    else:
        cmd = [exe, "render", qflag, "--media_dir", work_dir,
               scene_path, SCENE_CLASS]
    try:
        proc = _run(cmd, cwd=work_dir, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ManimVideoError(f"Manim render timed out after {timeout}s.") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise ManimVideoError(f"Manim render failed:\n{tail}")
    # manim writes <media_dir>/videos/<scene>/<quality>/PromptScene.mp4
    candidates = sorted(
        Path(work_dir).rglob(f"{SCENE_CLASS}.mp4"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    if not candidates:
        raise ManimVideoError("Manim finished but produced no video file.")
    return str(candidates[0])


def mux_audio(video_path: str, audio_path: str, output_path: str) -> str:
    """Attach the ORIGINAL audio exactly (video copied, no re-encode)."""
    proc = _run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            "-shortest", output_path,
        ],
        cwd=str(Path(output_path).parent), timeout=600,
    )
    if proc.returncode != 0 or not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise ManimVideoError("ffmpeg could not attach the audio: " + (proc.stderr or "")[-800:])
    return output_path


def normalize_character_image(src: str, dst: str) -> str:
    """Copy/convert the sheet to PNG (RGBA preserved). Falls back to copy."""
    try:
        from PIL import Image
        with Image.open(src) as img:
            img.convert("RGBA").save(dst, format="PNG")
        return dst
    except Exception:
        shutil.copyfile(src, dst)
        return dst


def normalize_audio(src: str, dst: str) -> str:
    """Convert any Telegram audio/voice file to MP3 Manim/ffmpeg like."""
    proc = _run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
         "-vn", "-c:a", "libmp3lame", "-b:a", "160k", dst],
        cwd=str(Path(dst).parent), timeout=300,
    )
    if proc.returncode != 0 or not os.path.isfile(dst):
        raise ManimVideoError("Could not convert the audio to MP3: " + (proc.stderr or "")[-500:])
    return dst


# --------------------------------------------------------------------------
# Fallback scene (used when the LLM is unavailable or --no-llm)
# --------------------------------------------------------------------------

def fallback_scene_code(duration: float, width: int, height: int, has_character: bool) -> str:
    character_block = (
        f'        character = ImageMobject("{CHARACTER_FILENAME}")\n'
        f'        character.scale_to_fit_height(3.2).move_to([-3.5, 0, 0])\n'
        "        self.play(FadeIn(character), run_time=0.8)\n"
        "        self.play(character.animate.shift(RIGHT * 3.0), run_time=1.2)\n"
        "        self.play(Wiggle(character), run_time=0.8)\n"
        if has_character else
        '        title = Text("Prompt video", font_size=48).move_to(UP * 2)\n'
        "        self.play(Write(title), run_time=1.0)\n"
    )
    remaining = max(0.5, duration - 2.8)
    return f'''from manim import *

config.pixel_width = {width}
config.pixel_height = {height}

class {SCENE_CLASS}(Scene):
    def construct(self):
        self.add_sound("{AUDIO_FILENAME}")
{character_block}        self.wait({remaining:.2f})
'''


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

# ask_llm(prompt) -> str  (sync callable injected by bot.py / CLI)
AskLLM = Callable[[str], str]


def build_manim_video(
    *,
    prompt: str,
    image_path: str | None,
    audio_path: str,
    output_path: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    quality: str = DEFAULT_QUALITY,
    ask_llm: AskLLM | None = None,
    use_whisper: bool = True,
    timeout: int = RENDER_TIMEOUT_SECONDS,
) -> ManimJobResult:
    """Full pipeline. Raises ManimVideoError with a user-readable message."""
    log: list[str] = []
    if not prompt or not prompt.strip():
        raise ManimVideoError("Please describe what should happen in the video (the prompt).")
    if not os.path.isfile(audio_path):
        raise ManimVideoError("Audio file not found.")
    if image_path and not os.path.isfile(image_path):
        raise ManimVideoError("Character image not found.")
    if not manim_available():
        raise ManimVideoError(manim_install_hint())

    duration = probe_audio_duration(audio_path)
    if duration > MAX_AUDIO_SECONDS:
        raise ManimVideoError(
            f"Audio is {duration/60:.1f} minutes; the limit is {MAX_AUDIO_SECONDS//60} minutes."
        )
    log.append(f"audio duration {duration:.2f}s")

    cues: list[tuple[float, float, str]] = []
    if use_whisper:
        cues = transcribe_cues(audio_path)
        log.append(f"whisper cues: {len(cues)}")

    aspect = "portrait" if height > width else ("landscape" if width > height else "square")
    work_dir = tempfile.mkdtemp(prefix="manim_video_")
    try:
        # Stage inputs next to the scene file.
        staged_audio = os.path.join(work_dir, AUDIO_FILENAME)
        normalize_audio(audio_path, staged_audio)
        has_character = False
        if image_path:
            normalize_character_image(image_path, os.path.join(work_dir, CHARACTER_FILENAME))
            has_character = True

        scene_code: str | None = None
        if ask_llm is not None:
            llm_prompt = build_scene_prompt(
                prompt, duration, cues, width, height,
                has_character=has_character, aspect=aspect,
            )
            try:
                raw_reply = ask_llm(llm_prompt)
                candidate = extract_python_code(raw_reply or "")
                problems = validate_scene_code(candidate)
                if problems:
                    log.append(f"scene validation failed ({problems}); asking for repair")
                    repair_prompt = (
                        llm_prompt
                        + "\n\nYour previous code had these problems:\n- "
                        + "\n- ".join(problems)
                        + "\nPrevious code:\n```python\n" + candidate[:6000] + "\n```\n"
                        + "Return ONLY corrected complete Python code."
                    )
                    candidate = extract_python_code(ask_llm(repair_prompt) or "")
                    problems = validate_scene_code(candidate)
                if not problems and candidate:
                    scene_code = candidate
                    log.append("LLM scene accepted")
                else:
                    log.append(f"LLM scene rejected ({problems}); using fallback scene")
            except Exception as exc:  # LLM down/offline -> fallback keeps flow alive
                log.append(f"LLM scene generation failed ({exc}); using fallback scene")

        if not scene_code:
            scene_code = fallback_scene_code(duration, width, height, has_character)

        scene_path = os.path.join(work_dir, "scene.py")
        Path(scene_path).write_text(scene_code, encoding="utf-8")
        rendered = render_scene(scene_path, work_dir, quality=quality, timeout=timeout)
        log.append(f"rendered {os.path.getsize(rendered)} bytes")

        out = str(output_path)
        os.makedirs(str(Path(out).parent), exist_ok=True)
        mux_audio(rendered, staged_audio, out)
        # Keep the generated scene next to the output for debugging/reuse.
        debug_scene = str(Path(out).with_suffix(".scene.py"))
        try:
            shutil.copyfile(scene_path, debug_scene)
        except OSError:
            debug_scene = scene_path
        return ManimJobResult(
            video_path=out,
            scene_path=debug_scene,
            duration=duration,
            cue_count=len(cues),
            width=width,
            height=height,
            log=log,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# CLI / self-test
# --------------------------------------------------------------------------

def _cli_ask_llm(prompt: str) -> str:
    """Sync LLM call for tagvideo use via the shared endpoint engine.

    endpoint_ai already speaks to OpenAI (or a local Ollama backend) with
    ENDPOINT_MODEL config, so the engines reuse it instead of needing
    their own API keys on the EC2 box.
    """
    import endpoint_ai

    return endpoint_ai.chat_text([{"role": "user", "content": prompt}])


def _self_test() -> int:
    print("manim_available:", manim_available())
    if not manim_available():
        print(manim_install_hint())
        return 1
    with tempfile.TemporaryDirectory(prefix="manim_selftest_") as tmp:
        audio = os.path.join(tmp, "voice.mp3")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
             "-c:a", "libmp3lame", audio],
            capture_output=True, stdin=subprocess.DEVNULL, check=True,
        )
        image = os.path.join(tmp, "character.png")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=200x300:d=0.04",
             "-frames:v", "1", image],
            capture_output=True, stdin=subprocess.DEVNULL, check=True,
        )
        out = os.path.join(tmp, "final.mp4")
        result = build_manim_video(
            prompt="Character slides in from the left, wiggles, then settles.",
            image_path=image, audio_path=audio, output_path=out,
            width=720, height=1280, ask_llm=None, use_whisper=False,
        )
        print("duration:", result.duration, "size:", os.path.getsize(out))
        print("log:", result.log)
        assert os.path.getsize(out) > 0
        print("SELF-TEST OK ->", out)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Prompt + character image + audio -> Manim video")
    parser.add_argument("--self-test", action="store_true", help="render a tiny built-in test video")
    parser.add_argument("--prompt", default="", help="what should happen in the video")
    parser.add_argument("--image", default="", help="character sheet image (optional)")
    parser.add_argument("--audio", default="", help="master audio file (.mp3/.wav/voice note)")
    parser.add_argument("--out", default="manim_output.mp4")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--quality", default=DEFAULT_QUALITY)
    parser.add_argument("--no-llm", action="store_true", help="skip LLM, use fallback scene")
    parser.add_argument("--no-whisper", action="store_true", help="skip Whisper timing cues")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.audio:
        parser.error("--audio is required (or use --self-test)")
    ask_llm = None if args.no_llm else _cli_ask_llm
    result = build_manim_video(
        prompt=args.prompt or "Character introduces the topic, moves with the narration, and ends centered.",
        image_path=args.image or None,
        audio_path=args.audio,
        output_path=args.out,
        width=args.width, height=args.height, quality=args.quality,
        ask_llm=ask_llm, use_whisper=not args.no_whisper,
    )
    print(json.dumps({
        "video": result.video_path, "scene": result.scene_path,
        "duration": result.duration, "cues": result.cue_count, "log": result.log,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
