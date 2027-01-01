"""Prompt + character-sheet image + audio -> sharp, human-feel video (Remotion).

Why Remotion for the character video (and Manim as backup):
  Remotion renders React at exact frames, so motion can use spring physics,
  easing curves, drop shadows, blur and layered type -- the visual language
  of edited social video. Manim is excellent for math/diagrams but its
  default look reads as "explainer template". Strategy:
    engine="remotion" (default): character + karaoke captions + beat cards
    engine="manim"              : LLM-written Manim scene (diagrams/text)
    engine="auto"               : remotion when Node deps exist, else manim

Human-feel rules baked in (no generic template look):
  - LLM plans BEATS (enter/move/punch-in/emphasis/text cards) timed to real
    Whisper cue timestamps -- actions land on the exact spoken word.
  - Character has spring entrance, breathing/sway/blink micro-motion, and a
    speech bob while cues are active, so it never looks frozen or robotic.
  - Word-by-word karaoke captions (active word highlighted) like edited
    vertical reels; punch-in zooms on emphasis words; soft vignette floor.
  - The ORIGINAL audio is muxed in by Remotion's <Audio> AND re-attached
    with ffmpeg -c:v copy afterwards, so sync/duration are exact.

Node side: reuses the repo's existing remotion/ project (Root.jsx now also
registers the CharacterVideo composition). Requires `npm install` once
(Chrome Headless Shell is auto-downloaded by @remotion/renderer on first
render). If Node/remotion is unavailable, manim_available() path is used.

CLI:
    python remotion_video.py --self-test
    python remotion_video.py --prompt "..." --image character.png \\
        --audio voiceover.mp3 --out final.mp4 [--engine auto|remotion|manim]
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
from typing import Callable, Sequence

from manim_video import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    MAX_AUDIO_SECONDS,
    MAX_PROMPT_CHARS,
    ManimVideoError,
    build_manim_video,
    manim_available,
    normalize_audio,
    normalize_character_image,
    probe_audio_duration,
    transcribe_cues,
)

REPO_DIR = Path(__file__).resolve().parent
REMOTION_DIR = REPO_DIR / "remotion"
COMPOSITION_ID = "CharacterVideo"
FPS = 30

# LLM beat-plan schema (validated/clamped before it ever reaches React).
BEAT_KINDS = {"enter", "move", "punch", "emphasize", "card", "exit"}


@dataclass
class RemotionJobResult:
    video_path: str
    engine: str  # "remotion" | "manim"
    duration: float
    cue_count: int
    beat_count: int
    width: int
    height: int
    plan: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


AskLLM = Callable[[str], str]


# --------------------------------------------------------------------------
# Availability
# --------------------------------------------------------------------------

def remotion_available(repo_dir: Path | None = None) -> bool:
    """True when node + the repo's remotion deps are installed."""
    base = repo_dir or REPO_DIR
    if not shutil.which("node"):
        return False
    if not (base / "node_modules" / "remotion" / "package.json").is_file():
        return False
    if not (base / "remotion" / "CharacterVideo.jsx").is_file():
        return False
    return True


def remotion_install_hint() -> str:
    return (
        "Remotion is not installed here yet. Run once on the server:\n"
        "  cd <TG_TAG repo> && npm install\n"
        "(Node 22 is already required by this repo; the first render also "
        "downloads Chrome Headless Shell automatically.)"
    )


# --------------------------------------------------------------------------
# LLM beat plan
# --------------------------------------------------------------------------

def build_plan_prompt(
    user_prompt: str,
    duration: float,
    cues: Sequence[tuple[float, float, str]],
    width: int,
    height: int,
) -> str:
    if cues:
        timeline = "\n".join(
            f"[{s:.2f}s -> {e:.2f}s] {t}" for s, e, t in cues[:120]
        )
    else:
        timeline = f"(no speech cues detected; pace evenly across {duration:.1f}s)"
    return f"""You are the director for a vertical talking-character video.
Turn the USER REQUEST into a timed BEAT PLAN (JSON only, no prose).

USER REQUEST:
{user_prompt.strip()[:MAX_PROMPT_CHARS]}

FACTS:
- Canvas {width}x{height}. Audio lasts exactly {duration:.2f} seconds. Beats must stay inside 0..{duration:.2f}.
- The character sheet image will be animated with spring physics, breathing/blink micro-motion and a speech bob automatically. Your beats add DIRECTION: entrances, moves, punch-in zooms, emphasis moments and on-screen text cards.
- Coordinate x/y are relative: -1 = left/top edge of the safe zone, 0 = center, 1 = right/bottom. scale 1.0 = normal, 1.25 = punch-in close, 0.85 = pull back.

TIMED SPOKEN CUES (place moves/emphasis/punch-ins ON these moments):
{timeline}

RETURN ONLY THIS JSON SHAPE:
{{"title": "short title or empty", "background": "#10131c",
  "beats": [
    {{"at": 0.0, "until": 2.0, "kind": "enter", "x": -0.2, "y": 0.1, "scale": 1.0}},
    {{"at": 3.4, "until": 5.0, "kind": "punch", "scale": 1.22}},
    {{"at": 6.0, "until": 9.0, "kind": "card", "text": "Key on-screen text"}},
    {{"at": 12.0, "kind": "move", "x": 0.35, "y": 0.0, "scale": 1.0}},
    {{"at": {max(0.0, duration - 1.2):.1f}, "kind": "exit"}}
  ]}}

RULES:
- 4 to 12 beats total. Always start with enter at 0.0. End with exit in the last 1.5s.
- Put punch/emphasize beats on the most important spoken words from the cues.
- Cards: max 6 words each, max 3 cards. No emojis unless the user asked.
- Vary x/y/scale like a human editor would; avoid repeating the same pose.
- JSON only. No markdown fences, no commentary.
"""


def extract_json_object(text: str) -> dict:
    if not text:
        return {}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _clamp(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def sanitize_plan(raw: dict, duration: float) -> dict:
    """Validate/clamp an LLM plan so bad output can never break the render."""
    from typing import Any  # local to keep module import light

    beats_in = raw.get("beats") if isinstance(raw, dict) else None
    beats: list[dict] = []
    if isinstance(beats_in, list):
        for item in beats_in[:16]:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "move").strip().lower()
            if kind not in BEAT_KINDS:
                continue
            at = _clamp(item.get("at", 0), 0.0, max(0.0, duration - 0.05), 0.0)
            beat: dict = {"at": round(at, 2), "kind": kind}
            if item.get("until") is not None:
                beat["until"] = round(_clamp(item.get("until"), at + 0.1, duration, at + 1.0), 2)
            if kind in {"enter", "move", "punch", "emphasize", "exit"}:
                if item.get("x") is not None:
                    beat["x"] = round(_clamp(item.get("x"), -1.0, 1.0, 0.0), 3)
                if item.get("y") is not None:
                    beat["y"] = round(_clamp(item.get("y"), -1.0, 1.0, 0.0), 3)
                if item.get("scale") is not None:
                    beat["scale"] = round(_clamp(item.get("scale"), 0.6, 1.45, 1.0), 3)
            if kind == "card":
                text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:80]
                if not text:
                    continue
                beat["text"] = text
                beat.setdefault("until", round(min(duration, at + 3.0), 2))
            beats.append(beat)
    beats.sort(key=lambda b: b["at"])
    if not any(b["kind"] == "enter" for b in beats):
        beats.insert(0, {"at": 0.0, "kind": "enter", "x": -0.18, "y": 0.08, "scale": 1.0})
    if not any(b["kind"] == "exit" for b in beats):
        beats.append({"at": round(max(0.0, duration - 1.0), 2), "kind": "exit"})
    background = str(raw.get("background") or "#10131c") if isinstance(raw, dict) else "#10131c"
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        background = "#10131c"
    title = re.sub(r"\s+", " ", str(raw.get("title") or "")).strip()[:80] if isinstance(raw, dict) else ""
    return {"title": title, "background": background, "beats": beats}


def fallback_plan(duration: float) -> dict:
    """Sensible human-paced default plan when no LLM is available."""
    mid = max(0.5, duration * 0.45)
    return sanitize_plan({
        "background": "#10131c",
        "beats": [
            {"at": 0.0, "kind": "enter", "x": -0.22, "y": 0.08, "scale": 1.0},
            {"at": round(mid, 2), "kind": "punch", "scale": 1.18},
            {"at": round(min(duration - 0.5, mid + 1.5), 2), "kind": "move", "x": 0.18, "y": 0.0, "scale": 1.0},
            {"at": round(max(0.0, duration - 1.0), 2), "kind": "exit"},
        ],
    }, duration)


def plan_beats(
    user_prompt: str,
    duration: float,
    cues: Sequence[tuple[float, float, str]],
    width: int,
    height: int,
    ask_llm: AskLLM | None,
) -> tuple[dict, list[str]]:
    log: list[str] = []
    if ask_llm is None:
        return fallback_plan(duration), log + ["no LLM supplied; fallback beat plan"]
    try:
        raw_text = ask_llm(build_plan_prompt(user_prompt, duration, cues, width, height))
        plan = sanitize_plan(extract_json_object(raw_text or ""), duration)
        log.append(f"LLM beat plan: {len(plan['beats'])} beats")
        return plan, log
    except Exception as exc:
        return fallback_plan(duration), log + [f"LLM plan failed ({exc}); fallback plan"]


# --------------------------------------------------------------------------
# Remotion render (node render script driven by env/args)
# --------------------------------------------------------------------------

RENDER_SCRIPT = r"""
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
for (const name of ['character.png', 'audio.mp3']) {
  try { await fs.copyFile(path.join(workDir, name), path.join(publicDir, name)); } catch {}
}
await ensureBrowser();
const serveUrl = await bundle({ entryPoint, publicDir, webpackOverride: (c) => c });
const composition = await selectComposition({ serveUrl, id: 'CharacterVideo', inputProps });
const outputLocation = path.join(workDir, 'rendered.mp4');
await renderMedia({ codec: 'h264', composition, inputProps, outputLocation, serveUrl });
console.log('Rendered ' + outputLocation);
"""


def render_with_remotion(
    *,
    image_path: str | None,
    audio_path: str,
    output_path: str,
    width: int,
    height: int,
    duration: float,
    cues: Sequence[tuple[float, float, str]],
    plan: dict,
    timeout: int = 1800,
) -> str:
    if not remotion_available():
        raise ManimVideoError(remotion_install_hint())
    work_dir = tempfile.mkdtemp(prefix="remotion_video_")
    try:
        staged_audio = os.path.join(work_dir, "audio.mp3")
        normalize_audio(audio_path, staged_audio)
        image_name = None
        if image_path:
            normalize_character_image(image_path, os.path.join(work_dir, "character.png"))
            image_name = "character.png"
        props = {
            "imageName": image_name,
            "audioName": "audio.mp3",
            "width": width, "height": height, "fps": FPS,
            "durationSeconds": round(duration, 3),
            "background": plan.get("background", "#10131c"),
            "captionStyle": "karaoke" if cues else "none",
            "cues": [{"start": round(s, 3), "end": round(e, 3), "text": t} for s, e, t in cues],
            "beats": plan.get("beats", []),
            "title": plan.get("title", ""),
        }
        Path(work_dir, "props.json").write_text(json.dumps(props), encoding="utf-8")
        script_path = os.path.join(work_dir, "render.mjs")
        Path(script_path).write_text(RENDER_SCRIPT, encoding="utf-8")
        # ESM ignores NODE_PATH and resolves from the script's directory,
        # so link the repo's node_modules into the work dir.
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
        # Run with cwd=repo so `remotion`/`@remotion/*` resolve from repo node_modules.
        proc = subprocess.run(
            ["node", script_path], cwd=str(REPO_DIR), env=env,
            capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=timeout, check=False,
        )
        rendered = os.path.join(work_dir, "rendered.mp4")
        if proc.returncode != 0 or not os.path.isfile(rendered) or os.path.getsize(rendered) == 0:
            tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-2000:]
            raise ManimVideoError(f"Remotion render failed:\n{tail}")
        # Re-attach original audio losslessly (video copy) for exact sync.
        from manim_video import mux_audio
        os.makedirs(str(Path(output_path).parent), exist_ok=True)
        mux_audio(rendered, staged_audio, str(output_path))
        return str(output_path)
    except subprocess.TimeoutExpired as exc:
        raise ManimVideoError(f"Remotion render timed out after {timeout}s.") from exc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_character_video(
    *,
    prompt: str,
    image_path: str | None,
    audio_path: str,
    output_path: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    engine: str = "auto",  # auto | remotion | manim
    ask_llm: AskLLM | None = None,
    use_whisper: bool = True,
    timeout: int = 1800,
) -> RemotionJobResult:
    if not prompt or not prompt.strip():
        raise ManimVideoError("Please describe what should happen in the video (the prompt).")
    if not os.path.isfile(audio_path):
        raise ManimVideoError("Audio file not found.")
    if image_path and not os.path.isfile(image_path):
        raise ManimVideoError("Character image not found.")

    duration = probe_audio_duration(audio_path)
    if duration > MAX_AUDIO_SECONDS:
        raise ManimVideoError(
            f"Audio is {duration/60:.1f} minutes; the limit is {MAX_AUDIO_SECONDS//60} minutes."
        )
    cues = transcribe_cues(audio_path) if use_whisper else []
    log = [f"audio {duration:.2f}s", f"whisper cues: {len(cues)}"]

    chosen = engine.strip().lower()
    if chosen == "auto":
        chosen = "remotion" if remotion_available() else ("manim" if manim_available() else "remotion")
    log.append(f"engine={chosen}")

    if chosen == "remotion":
        if not remotion_available():
            if engine.strip().lower() == "auto" and manim_available():
                log.append("remotion unavailable; falling back to manim")
                chosen = "manim"
            else:
                raise ManimVideoError(remotion_install_hint())
    if chosen == "manim":
        result = build_manim_video(
            prompt=prompt, image_path=image_path, audio_path=audio_path,
            output_path=output_path, width=width, height=height,
            ask_llm=ask_llm, use_whisper=False, timeout=timeout,
        )
        return RemotionJobResult(
            video_path=result.video_path, engine="manim", duration=result.duration,
            cue_count=len(cues), beat_count=0, width=width, height=height,
            plan={}, log=log + result.log,
        )

    plan, plan_log = plan_beats(prompt, duration, cues, width, height, ask_llm)
    log += plan_log
    render_with_remotion(
        image_path=image_path, audio_path=audio_path, output_path=output_path,
        width=width, height=height, duration=duration, cues=cues, plan=plan,
        timeout=timeout,
    )
    return RemotionJobResult(
        video_path=str(output_path), engine="remotion", duration=duration,
        cue_count=len(cues), beat_count=len(plan.get("beats", [])),
        width=width, height=height, plan=plan, log=log,
    )


# --------------------------------------------------------------------------
# CLI / self-test
# --------------------------------------------------------------------------

def _self_test() -> int:
    print("remotion_available:", remotion_available(), "| manim_available:", manim_available())
    with tempfile.TemporaryDirectory(prefix="character_selftest_") as tmp:
        audio = os.path.join(tmp, "voice.mp3")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=4",
             "-c:a", "libmp3lame", audio], capture_output=True, stdin=subprocess.DEVNULL, check=True,
        )
        image = os.path.join(tmp, "character.png")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=purple:s=300x420:d=0.04",
             "-frames:v", "1", image], capture_output=True, stdin=subprocess.DEVNULL, check=True,
        )
        out = os.path.join(tmp, "final.mp4")
        result = build_character_video(
            prompt="Character enters, talks to camera, punch in on the key line, then exits.",
            image_path=image, audio_path=audio, output_path=out,
            width=720, height=1280, engine="auto", ask_llm=None, use_whisper=False,
        )
        print("engine:", result.engine, "| duration:", result.duration,
              "| beats:", result.beat_count, "| size:", os.path.getsize(out))
        print("log:", result.log)
        assert os.path.getsize(out) > 0
        print("SELF-TEST OK ->", out)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Prompt + character image + audio -> Remotion/Manim video")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--audio", default="")
    parser.add_argument("--out", default="character_video.mp4")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--engine", default="auto", choices=["auto", "remotion", "manim"])
    parser.add_argument("--no-llm", action="store_true", help="skip LLM director, use fallback plan/scene")
    parser.add_argument("--no-whisper", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if not args.audio:
        parser.error("--audio is required (or use --self-test)")
    ask_llm = None
    if not args.no_llm:
        from manim_video import _cli_ask_llm
        ask_llm = _cli_ask_llm
    result = build_character_video(
        prompt=args.prompt or "Character talks to camera and emphasizes the key lines.",
        image_path=args.image or None, audio_path=args.audio, output_path=args.out,
        width=args.width, height=args.height, engine=args.engine,
        ask_llm=ask_llm, use_whisper=not args.no_whisper,
    )
    print(json.dumps({
        "video": result.video_path, "engine": result.engine,
        "duration": result.duration, "cues": result.cue_count,
        "beats": result.beat_count, "plan": result.plan, "log": result.log,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
