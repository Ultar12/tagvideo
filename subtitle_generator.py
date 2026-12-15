"""Automatic dialogue transcription and movie-style burned-in subtitles."""
from __future__ import annotations

import os
import subprocess
import tempfile
import textwrap
from pathlib import Path


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _has_audio(path: Path) -> bool:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def _wrap_caption(text: str) -> str:
    lines = textwrap.wrap(" ".join(text.split()), width=42, break_long_words=False, break_on_hyphens=False)
    if len(lines) > 2:
        lines = [" ".join(lines[:-1]), lines[-1]]
    return "\n".join(lines[:2])


def burn_dialogue_subtitles(input_video: str | Path, output_video: str | Path, *, mute_audio: bool = False) -> bool:
    """Transcribe the joined clip and burn white outlined captions into its lower edge.

    Returns True when speech captions were added. For clips without an audio
    stream or recognized speech, the video is copied through (silently if asked).
    """
    source, output = Path(input_video), Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    has_audio = _has_audio(source)
    subtitles_path: Path | None = None

    if has_audio:
        try:
            # Lazy import avoids loading the ASR runtime for non-join worker jobs.
            from faster_whisper import WhisperModel

            model_size = os.getenv("WHISPER_MODEL", "base.en").strip() or "base.en"
            cache_dir = os.getenv("WHISPER_CACHE_DIR", "/app/model_cache")
            hf_token = os.getenv("HF_TOKEN", "").strip() or None
            language = os.getenv("WHISPER_LANGUAGE", "en").strip() or None
            model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                download_root=cache_dir,
                use_auth_token=hf_token,
            )

            # Decode through the system FFmpeg first. This avoids PyAV failures on
            # unusual MP4/AAC streams produced by the clip-joining step.
            with tempfile.TemporaryDirectory(prefix="subtitle-audio-", dir=str(output.parent)) as temp_dir:
                audio_path = Path(temp_dir) / "audio.wav"
                _run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(audio_path),
                ])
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
                    caption = _wrap_caption(segment.text)
                    if caption:
                        subtitles.append(
                            f"{index}\n{_srt_time(segment.start)} --> {_srt_time(segment.end)}\n{caption}\n"
                        )
            if subtitles:
                subtitles_path = output.parent / f"{output.stem}.captions.srt"
                subtitles_path.write_text("\n".join(subtitles), encoding="utf-8")
                print(f"Subtitle transcription produced {len(subtitles)} caption segments", flush=True)
            else:
                print("WARNING: subtitle transcription produced zero caption segments", flush=True)
        except Exception as exc:
            print(
                f"WARNING: subtitle transcription skipped: {type(exc).__name__}: {exc}",
                flush=True,
            )
            if os.getenv("SUBTITLE_STRICT", "0").strip().lower() in {"1", "true", "yes"}:
                raise

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
    if subtitles_path:
        subtitle_filter = (
            f"subtitles={subtitles_path}:force_style='FontName=DejaVu Sans,FontSize=20,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00101010,BorderStyle=1,"
            "Outline=2,Shadow=1,Alignment=2,MarginV=42'"
        )
        command += ["-vf", subtitle_filter]
    else:
        command += ["-map", "0:v:0"]
    if mute_audio:
        command += ["-an"]
    else:
        command += ["-map", "0:a?", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    command += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    _run(command)
    if subtitles_path:
        subtitles_path.unlink(missing_ok=True)
    return subtitles_path is not None
