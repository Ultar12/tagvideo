"""Offline Whisper dialogue transcription and guaranteed burned-in PNG captions."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_WHISPER_MODEL = None
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny").strip() or "tiny"
CAPTION_START_DELAY = 0.06
CAPTION_END_PADDING = 0.10


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _probe_video(path: Path) -> tuple[bool, int, int]:
    """Return (has_audio, display_width, display_height) accounting for phone rotation."""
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
        return False, 1920, 1080

    data = json.loads(result.stdout)
    has_audio = False
    width, height = 1920, 1080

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
            width, height = w, h

    # Ensure even dimensions for libx264 yuv420p
    width -= width % 2
    height -= height % 2
    return has_audio, max(width, 2), max(height, 2)


def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    with _MODEL_LOCK:
        if _WHISPER_MODEL is not None:
            return _WHISPER_MODEL
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Remote subtitles require faster-whisper on tagvideo.") from exc
        cache_dir = os.getenv("WHISPER_CACHE_DIR") or "/app/model_cache"
        _WHISPER_MODEL = WhisperModel(
            _MODEL_NAME,
            device="cpu",
            compute_type="int8",
            cpu_threads=max(1, min(int(os.getenv("WHISPER_CPU_THREADS", "8")), 32)),
            download_root=cache_dir,
        )
    return _WHISPER_MODEL


def _transcribe_words(wav_path: Path) -> list[dict]:
    """Transcribe 16kHz mono PCM WAV with Whisper and return word timestamps."""
    model = _get_whisper_model()
    words: list[dict] = []
    with _INFERENCE_LOCK:
        segments, _info = model.transcribe(
            str(wav_path),
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            no_speech_threshold=0.6,
        )
        for segment in segments:
            for word in getattr(segment, "words", None) or []:
                text = str(getattr(word, "word", "") or "").strip()
                if text:
                    words.append({
                        "word": text,
                        "start": float(getattr(word, "start", 0.0) or 0.0),
                        "end": float(getattr(word, "end", 0.0) or 0.0),
                    })
    return words


def _group_words_into_captions(words: list[dict], is_vertical: bool) -> list[dict]:
    """Group timed words into clean 1-2 line phrases that clear during speech pauses."""
    if not words:
        return []

    # Some recognizers return punctuation as its own timestamped token. Merge it
    # before applying character/word limits so a full stop never starts a new cue.
    punctuation_only = re.compile(r"^[\s.,!?;:%…()\[\]{}]+$")
    merged_words: list[dict] = []
    for word in words:
        value = str(word.get("word", "")).strip()
        if merged_words and punctuation_only.fullmatch(value):
            merged_words[-1] = {
                **merged_words[-1],
                "word": f"{merged_words[-1]['word']}{value}",
                "end": max(float(merged_words[-1]["end"]), float(word["end"])),
            }
        else:
            merged_words.append({**word, "word": value})
    words = [word for word in merged_words if word["word"]]

    max_words = 5 if is_vertical else 8
    max_chars = 26 if is_vertical else 42
    captions: list[dict] = []
    bucket: list[dict] = []

    for w in words:
        if bucket:
            pause_gap = float(w["start"]) - float(bucket[-1]["end"])
            current_len = sum(len(x["word"]) + 1 for x in bucket) + len(w["word"])
            sentence_end = str(bucket[-1]["word"]).endswith((".", "!", "?", "…"))
            if len(bucket) >= max_words or current_len > max_chars or pause_gap > 0.65 or sentence_end:
                captions.append({
                    # Add a small onset safety delay so captions do not lead
                    # the speaker when recognizer timestamps run early.
                    "start": float(bucket[0]["start"]) + CAPTION_START_DELAY,
                    "end": float(bucket[-1]["end"]) + CAPTION_END_PADDING,
                    "text": " ".join(x["word"] for x in bucket),
                })
                bucket = []
        bucket.append(w)

    if bucket:
        captions.append({
            "start": float(bucket[0]["start"]) + CAPTION_START_DELAY,
            "end": float(bucket[-1]["end"]) + CAPTION_END_PADDING,
            "text": " ".join(x["word"] for x in bucket),
        })

    # Prevent boundary overlap between consecutive captions
    for i in range(len(captions)):
        captions[i]["end"] = max(captions[i]["end"], captions[i]["start"] + 0.35)
        if i + 1 < len(captions) and captions[i]["end"] > captions[i + 1]["start"] - 0.02:
            captions[i]["end"] = max(captions[i]["start"] + 0.15, captions[i + 1]["start"] - 0.02)

    return captions


def _load_bold_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, font_size)

    font_root = Path("/usr/share/fonts")
    if font_root.exists():
        for ttf in font_root.rglob("*.ttf"):
            return ImageFont.truetype(str(ttf), font_size)

    return ImageFont.load_default()


def _render_caption_png(text: str, width: int, height: int, out_png: Path) -> None:
    """Render crisp white text with a thick black border onto a transparent PNG strip."""
    is_vertical = height > width
    wrap_width = 24 if is_vertical else 38
    lines = textwrap.wrap(text.strip(), width=wrap_width, break_long_words=False)
    if len(lines) > 2:
        lines = [" ".join(lines[:-1]), lines[-1]]
    formatted = "\n".join(lines[:2])

    font_size = max(26, int(min(width, height) * (0.046 if is_vertical else 0.050)))
    stroke_w = max(3, font_size // 11)
    font = _load_bold_font(font_size)

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.multiline_textbbox(
        (0, 0), formatted, font=font, spacing=8, stroke_width=stroke_w, align="center"
    )
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    strip_h = text_h + stroke_w * 2 + 24
    strip = Image.new("RGBA", (width, strip_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(strip)

    draw_x = max(12, (width - text_w) // 2 - bbox[0])
    draw_y = 12 + stroke_w - bbox[1]

    sdraw.multiline_text(
        (draw_x, draw_y),
        formatted,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=stroke_w,
        stroke_fill=(0, 0, 0, 255),
        spacing=8,
        align="center",
    )
    strip.save(out_png, "PNG")


def burn_dialogue_subtitles(
    input_video: str | Path,
    output_video: str | Path,
    *,
    mute_audio: bool = False,
    strict: bool = False,
) -> bool:
    """Transcribe dialogue offline with Whisper and overlay burned-in PNG captions."""
    source, output = Path(input_video), Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    has_audio, width, height = _probe_video(source)
    is_vertical = height > width

    with tempfile.TemporaryDirectory(prefix="whisper-subs-", dir=str(output.parent)) as temp_dir:
        temp_path = Path(temp_dir)
        captions: list[dict] = []

        if has_audio:
            try:
                wav_path = temp_path / "audio_16k.wav"
                _run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                    "-af", "dialoguenhance=original=0.25:enhance=2:voice=8,"
                           "highpass=f=80,lowpass=f=7800,afftdn=nr=12:nf=-25,"
                           "acompressor=threshold=-24dB:ratio=3:attack=5:release=80",
                    "-c:a", "pcm_s16le", str(wav_path),
                ])

                if wav_path.exists() and wav_path.stat().st_size > 1600:
                    words = _transcribe_words(wav_path)
                    captions = _group_words_into_captions(words, is_vertical=is_vertical)
                    print(f"Whisper produced {len(captions)} caption segments", file=sys.stderr, flush=True)
                else:
                    print("WARNING: extracted audio stream is empty; skipping subtitles", file=sys.stderr, flush=True)
            except Exception as exc:
                print(
                    f"WARNING: Whisper transcription skipped: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if strict or os.getenv("SUBTITLE_STRICT", "0").strip().lower() in {"1", "true", "yes"}:
                    raise

        if not captions:
            if strict:
                raise RuntimeError("No clear speech was detected or subtitle transcription failed.")
            if not mute_audio:
                if source.resolve() != output.resolve():
                    shutil.copy2(source, output)
                return False
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-map", "0:v:0", "-c:v", "copy", "-an",
                "-movflags", "+faststart", str(output),
            ])
            return False

        # Render transparent PNG strips for each caption and composite via FFmpeg overlay
        margin_v = int(height * (0.14 if is_vertical else 0.065))
        inputs = ["-i", str(source)]
        filters = ["[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2[v0]"]

        for idx, cap in enumerate(captions, start=1):
            png_path = temp_path / f"cap_{idx:04d}.png"
            _render_caption_png(cap["text"], width, height, png_path)
            inputs.extend(["-i", str(png_path)])

            prev_label = f"v{idx - 1}"
            next_label = "vout" if idx == len(captions) else f"v{idx}"
            start_t = f"{cap['start']:.3f}"
            end_t = f"{cap['end']:.3f}"
            filters.append(
                f"[{prev_label}][{idx}:v]overlay=x=0:y=H-h-{margin_v}:enable='between(t,{start_t},{end_t})'[{next_label}]"
            )

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        ]
        if mute_audio:
            command += ["-an"]
        else:
            command += ["-map", "0:a?", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]

        command += ["-movflags", "+faststart", str(output)]
        _run(command)
        return True
