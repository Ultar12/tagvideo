"""Automatic dialogue transcription and movie-style burned-in subtitles."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_MODEL_CACHE: dict[tuple[str, str], WhisperModel] = {}


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _probe_media(path: Path) -> tuple[bool, bool]:
    """Return (has_audio, is_vertical) accounting for phone rotation metadata."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,width,height:stream_side_data=rotation:stream_tags=rotate",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return False, False

    data = json.loads(result.stdout)
    has_audio = False
    is_vertical = False

    for stream in data.get("streams", []):
        ctype = stream.get("codec_type")
        if ctype == "audio":
            has_audio = True
        elif ctype == "video" and "width" in stream and "height" in stream:
            w, h = int(stream["width"]), int(stream["height"])
            rot = 0
            if "tags" in stream and "rotate" in stream["tags"]:
                rot = abs(int(stream["tags"]["rotate"]))
            for sd in stream.get("side_data_list", []):
                if "rotation" in sd:
                    rot = abs(int(sd["rotation"]))
            if rot in (90, 270):
                w, h = h, w
            is_vertical = h > w

    return has_audio, is_vertical


def _get_whisper_model(model_size: str, cache_dir: str) -> WhisperModel:
    key = (model_size, cache_dir)
    if key not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        # Strip stale/expired HF tokens so public Whisper models download anonymously
        for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            os.environ.pop(env_key, None)

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        _MODEL_CACHE[key] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=cache_dir,
        )
    return _MODEL_CACHE[key]


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def _wrap_caption(text: str, max_chars: int = 42) -> str:
    lines = textwrap.wrap(
        " ".join(text.split()),
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(lines) > 2:
        lines = [" ".join(lines[:-1]), lines[-1]]
    return "\n".join(lines[:2])


def _escape_ffmpeg_filter_path(path: Path) -> str:
    return (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )


def burn_dialogue_subtitles(
    input_video: str | Path,
    output_video: str | Path,
    *,
    mute_audio: bool = False,
) -> bool:
    """Transcribe the joined clip and burn white outlined captions into its lower edge.

    Returns True when speech captions were added. For clips without an audio
    stream or recognized speech, the video is copied through (silently if asked).
    """
    source, output = Path(input_video), Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    has_audio, is_vertical = _probe_media(source)
    max_chars = 30 if is_vertical else 42

    with tempfile.TemporaryDirectory(prefix="subtitle-work-", dir=str(output.parent)) as temp_dir:
        temp_path = Path(temp_dir)
        subtitles_path: Path | None = None

        if has_audio:
            try:
                model_size = os.getenv("WHISPER_MODEL", "base.en").strip() or "base.en"
                cache_dir = os.getenv("WHISPER_CACHE_DIR", "/app/model_cache")
                language = os.getenv("WHISPER_LANGUAGE", "en").strip() or None
                model = _get_whisper_model(model_size, cache_dir)

                audio_path = temp_path / "audio.wav"
                _run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(audio_path),
                ])

                # Guard against 0-duration or corrupt audio streams that crash faster-whisper
                if audio_path.exists() and audio_path.stat().st_size > 1600:
                    transcribe_options = {
                        "beam_size": 5,
                        "vad_filter": False,
                        "condition_on_previous_text": False,
                    }
                    if language:
                        transcribe_options["language"] = language

                    segments, _info = model.transcribe(str(audio_path), **transcribe_options)
                    subtitles: list[str] = []
                    for index, segment in enumerate(segments, start=1):
                        caption = _wrap_caption(segment.text, max_chars=max_chars)
                        if caption:
                            subtitles.append(
                                f"{index}\n{_srt_time(segment.start)} --> {_srt_time(segment.end)}\n{caption}\n"
                            )

                    if subtitles:
                        subtitles_path = temp_path / f"{output.stem}.captions.srt"
                        subtitles_path.write_text("\n".join(subtitles), encoding="utf-8")
                        print(f"Subtitle transcription produced {len(subtitles)} caption segments", file=sys.stderr, flush=True)
                    else:
                        print("WARNING: subtitle transcription produced zero caption segments", file=sys.stderr, flush=True)
                else:
                    print("WARNING: extracted audio stream is empty; skipping subtitles", file=sys.stderr, flush=True)

            except Exception as exc:
                print(
                    f"WARNING: subtitle transcription skipped: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if os.getenv("SUBTITLE_STRICT", "0").strip().lower() in {"1", "true", "yes"}:
                    raise

        # Fast-path copy when no subtitles were generated and audio doesn't need stripping
        if subtitles_path is None and not mute_audio:
            if source.resolve() != output.resolve():
                shutil.copy2(source, output)
            return False

        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
        if subtitles_path is not None:
            escaped_srt = _escape_ffmpeg_filter_path(subtitles_path)
            if is_vertical:
                force_style = (
                    "FontName=DejaVu Sans,FontSize=14,PrimaryColour=&H00FFFFFF,"
                    "OutlineColour=&H00101010,BorderStyle=1,Outline=2,Shadow=1,"
                    "Alignment=2,MarginL=24,MarginR=24,MarginV=55"
                )
            else:
                force_style = (
                    "FontName=DejaVu Sans,FontSize=18,PrimaryColour=&H00FFFFFF,"
                    "OutlineColour=&H00101010,BorderStyle=1,Outline=2,Shadow=1,"
                    "Alignment=2,MarginL=24,MarginR=24,MarginV=32"
                )
            vf = f"scale=trunc(iw/2)*2:trunc(ih/2)*2,subtitles='{escaped_srt}':force_style='{force_style}'"
            command += ["-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        else:
            command += ["-map", "0:v:0", "-c:v", "copy"]

        if mute_audio:
            command += ["-an"]
        else:
            command += ["-map", "0:a?", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]

        command += ["-movflags", "+faststart", str(output)]
        _run(command)
        return subtitles_path is not None
