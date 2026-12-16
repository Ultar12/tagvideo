"""Word-timed ASS caption generation for supplied audio tracks using faster-whisper."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MIN_WORDS_PER_CUE = 3
MAX_WORDS_PER_CUE = 8
MAX_CUE_SECONDS = 3.6
PAUSE_BREAK_SECONDS = 0.65
# Use Whisper's onset directly. A positive delay makes short words appear after
# the speaker has already started talking, which is especially noticeable when
# narration is mixed with music.
CAPTION_START_DELAY = 0.0
# Keep the cue visible through the end of the spoken word without making it
# linger long enough to collide with the next cue.
CAPTION_END_PADDING = 0.18
# Keep all local subtitle/transcription paths on the lightweight Whisper model.
DEFAULT_MODEL_SIZE = "tiny"
# Caption analysis should never hold a video request indefinitely on a long
# soundtrack. Five minutes covers normal songs and voiceovers while keeping
# CPU Whisper work bounded; the audio itself is still preserved in the output.
MAX_TRANSCRIPTION_SECONDS = 300

_MODEL = None
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


@dataclass(frozen=True)
class CaptionCue:
    start: float
    end: float
    text: str


def _field(value, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _normalise_word(value) -> tuple[float, float, str] | None:
    text = str(_field(value, "word", "") or "").strip()
    if not text:
        return None
    try:
        start = max(0.0, float(_field(value, "start")))
        end = max(start + 0.08, float(_field(value, "end")))
    except (TypeError, ValueError):
        return None
    return start, end, text


def _merge_punctuation_tokens(words: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Keep standalone punctuation attached to the word immediately before it."""
    merged: list[tuple[float, float, str]] = []
    punctuation_only = re.compile(r"^[\s.,!?;:%…()\[\]{}]+$")
    for start, end, text in words:
        if merged and punctuation_only.fullmatch(text):
            previous_start, _previous_end, previous_text = merged[-1]
            merged[-1] = (previous_start, max(end, merged[-1][1]), f"{previous_text}{text}")
        else:
            merged.append((start, end, text))
    return merged


def group_words_into_cues(
    words: Iterable[object],
    *,
    min_words: int = MIN_WORDS_PER_CUE,
    max_words: int = MAX_WORDS_PER_CUE,
    max_duration: float = MAX_CUE_SECONDS,
    pause_break: float = PAUSE_BREAK_SECONDS,
) -> list[CaptionCue]:
    """Group Whisper word timestamps into compact, pause-aware caption cues."""
    if min_words < 1 or max_words < min_words:
        raise ValueError("word limits must satisfy 1 <= min_words <= max_words")

    normalized = _merge_punctuation_tokens(
        [item for value in words if (item := _normalise_word(value))]
    )
    cues: list[CaptionCue] = []
    current: list[tuple[float, float, str]] = []

    def flush() -> None:
        if not current:
            return
        cues.append(CaptionCue(
            # Whisper onset timestamps can be a little early; delay the
            # display slightly so a caption never leads the speaker.
            start=current[0][0] + CAPTION_START_DELAY,
            end=current[-1][1] + CAPTION_END_PADDING,
            text=" ".join(item[2] for item in current),
        ))
        current.clear()

    def short_sentence_tail(start_index: int) -> bool:
        """Allow a nearly complete sentence to keep its final words together."""
        tail = 0
        for future in normalized[start_index:]:
            tail += 1
            if future[2].endswith((".", "!", "?", "…")):
                return tail <= 2
        return False

    for index, item in enumerate(normalized):
        if current:
            gap = item[0] - current[-1][1]
            duration = item[1] - current[0][0]
            sentence_end = current[-1][2].endswith((".", "!", "?", "…"))
            if (
                (len(current) >= max_words and not short_sentence_tail(index))
                or (gap >= pause_break and len(current) >= min_words)
                or duration > max_duration
                or (sentence_end and len(current) >= min_words)
            ):
                flush()

        current.append(item)
        if (
            (len(current) >= max_words and not short_sentence_tail(index + 1))
            or (
                len(current) >= min_words
                and current[-1][2].endswith((".", "!", "?", "…"))
            )
            or current[-1][1] - current[0][0] >= max_duration
        ):
            flush()

    flush()
    return cues


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, int(round(float(seconds) * 100)))
    total_seconds, cs = divmod(centiseconds, 100)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds_part:02d}.{cs:02d}"


def _ass_text(text: str) -> str:
    return (
        str(text).replace("\r", " ").replace("\\", "\\\\")
        .replace("{", "\\{").replace("}", "\\}")
        .replace("\n", r"\N")
    )


def _wrap_caption_text(text: str, *, max_line_chars: int) -> str:
    """Use two balanced lines without separating punctuation from its word."""
    words = str(text).split()
    if not words:
        return ""
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > max_line_chars:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    if len(lines) <= 2:
        return "\n".join(lines)
    # Keep the caption readable and never split a punctuation token onto a new cue.
    return "\n".join((" ".join(lines[:-1]), lines[-1]))


def write_ass_file(
    cues: Iterable[CaptionCue],
    output_path: str | os.PathLike[str],
    *,
    playres_width: int = 1920,
    playres_height: int = 1080,
    font_size: int = 54,
    margin_v: int = 48,
    outline: int = 3,
) -> int:
    """Write styled, bottom-centered ASS captions and return the cue count."""
    cue_list = list(cues)
    if not cue_list:
        return 0

    header = f"""[Script Info]
Title: TG_TAG audio captions
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: {int(playres_width)}
PlayResY: {int(playres_height)}

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Default,DejaVu Sans,{max(12, int(font_size))},&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{max(0, int(outline))},1.5,2,80,80,{max(0, int(margin_v))},1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    lines = [header.rstrip()]
    # Size wrapping from the actual canvas instead of using a narrow fixed
    # limit. This keeps captions to two balanced lines while using the width
    # available on both portrait and landscape videos.
    width = max(2, int(playres_width))
    size = max(12, int(font_size))
    estimated_chars = int(width / max(1.0, size * 0.55))
    max_line_chars = max(24, min(52 if width >= int(playres_height) else 38, estimated_chars))
    # Whisper can occasionally return adjacent word groups whose padded end
    # times overlap. Clamp each cue against the next cue so two subtitle
    # events are never visible at the same time.
    adjusted: list[tuple[float, float, str]] = []
    for index, cue in enumerate(cue_list):
        start = max(0.0, float(cue.start))
        end = max(start + 0.08, float(cue.end))
        caption_text = _wrap_caption_text(cue.text, max_line_chars=max_line_chars)
        if index + 1 < len(cue_list):
            next_start = max(0.0, float(cue_list[index + 1].start))
            if next_start < end:
                end = max(start + 0.08, next_start - 0.02)
        adjusted.append((start, end, caption_text))
    for start, end, caption_text in adjusted:
        lines.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{_ass_text(caption_text)}"
        )
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return len(cue_list)


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Audio captions require faster-whisper. Install the TG_TAG requirements."
            ) from exc

        model_size = os.environ.get("WHISPER_MODEL", DEFAULT_MODEL_SIZE).strip() or DEFAULT_MODEL_SIZE
        cache_dir = os.environ.get("WHISPER_MODEL_CACHE") or None
        try:
            cpu_threads = max(1, min(int(os.environ.get("WHISPER_CPU_THREADS", "8")), 32))
        except ValueError:
            cpu_threads = 8
        _MODEL = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            download_root=cache_dir,
        )
    return _MODEL


def generate_ass_captions(
    audio_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    language: str | None = None,
    playres_width: int = 1920,
    playres_height: int = 1080,
    font_size: int = 54,
    margin_v: int = 100,
    outline: int = 3,
) -> int:
    """Transcribe speech and write timed ASS captions.

    ``language=None`` keeps the historical environment-variable behavior. Pass
    an empty string to force faster-whisper to detect the spoken language.
    """
    cues = transcribe_caption_cues(audio_path, language=language)
    return write_ass_file(
        cues,
        output_path,
        playres_width=playres_width,
        playres_height=playres_height,
        font_size=font_size,
        margin_v=margin_v,
        outline=outline,
    )


def transcribe_text(
    audio_path: str | os.PathLike[str],
    *,
    language: str | None = None,
) -> tuple[str, str | None]:
    """Transcribe an audio file locally and return (text, detected language)."""
    model = _get_model()
    if language is None:
        language = os.environ.get("WHISPER_LANGUAGE", "").strip() or None
    else:
        language = language.strip() or None
    with _INFERENCE_LOCK:
        segments, info = model.transcribe(
            os.fspath(audio_path), language=language, word_timestamps=False,
            vad_filter=True, beam_size=1, best_of=1, temperature=0,
            condition_on_previous_text=False, no_speech_threshold=0.6,
        )
        text = " ".join(str(getattr(segment, "text", "") or "").strip() for segment in segments)
    detected = getattr(info, "language", None)
    return text.strip(), (str(detected) if detected else None)


def transcribe_caption_cues(
    audio_path: str | os.PathLike[str],
    *,
    language: str | None = None,
) -> list[CaptionCue]:
    """Return timed caption cues, optionally auto-detecting the source language."""
    model = _get_model()
    if language is None:
        language = os.environ.get("WHISPER_LANGUAGE", "").strip() or None
    else:
        language = language.strip() or None
    words = []
    source_path = os.fspath(audio_path)
    with tempfile.TemporaryDirectory(prefix="tg-speech-") as temp_dir:
        speech_path = os.path.join(temp_dir, "speech.wav")
        transcription_path = source_path
        if os.path.isfile(source_path):
            # Dialogue enhancement suppresses centered music/background vocals;
            # the denoise and band-pass stages make VAD less likely to follow music.
            process = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-t", str(MAX_TRANSCRIPTION_SECONDS), "-i", source_path,
                    "-vn", "-ac", "1", "-ar", "16000",
                    "-af", "dialoguenhance=original=0.25:enhance=2:voice=8,"
                           "highpass=f=80,lowpass=f=7800,afftdn=nr=12:nf=-25,"
                           "acompressor=threshold=-24dB:ratio=3:attack=5:release=80",
                    "-c:a", "pcm_s16le", speech_path,
                ],
                capture_output=True,
                text=True,
            )
            if process.returncode == 0 and os.path.isfile(speech_path):
                transcription_path = speech_path

        with _INFERENCE_LOCK:
            # First run a cheap speech gate without word timestamps. Pure
            # instrumental music normally produces no usable text here, so it
            # exits before the more expensive timed-caption pass. A clear
            # voice over quiet background music still produces text and moves
            # on to the full word-timestamp transcription below.
            speech_segments, _info = model.transcribe(
                transcription_path,
                language=language,
                word_timestamps=False,
                vad_filter=True,
                beam_size=1,
                best_of=1,
                temperature=0,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            speech_segments = list(speech_segments)
            clear_speech = any(
                str(getattr(segment, "text", "") or "").strip()
                and float(getattr(segment, "no_speech_prob", 1.0) or 1.0) < 0.60
                for segment in speech_segments
            )
            if not clear_speech:
                return []

            segments, _info = model.transcribe(
                transcription_path,
                language=language,
                word_timestamps=True,
                vad_filter=True,
                beam_size=1,
                best_of=1,
                temperature=0,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            for segment in segments:
                words.extend(getattr(segment, "words", None) or [])

    return group_words_into_cues(words)
