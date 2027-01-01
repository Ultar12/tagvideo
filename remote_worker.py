"""Non-Telegram worker used by TG_TAG over SSH.

The worker receives a JSON spec inside the mounted /app/temp job directory and
prints one JSON object on the final stdout line so the SSH bridge can retrieve
its result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from renderer import render_scene_clip, stitch_clips_chunked, finalize_youtube_video
from video_stitcher import stitch_clips_join
from subtitle_generator import burn_dialogue_subtitles
from rhythm_sync import stitch_rhythm_movie
from beat_montage import (
    build_beat_montage,
    build_mixed_media_montage,
    build_single_video_beat_edit,
)
from auto_caption import generate_ass_captions
from photo_video import (
    SECONDS_PER_PHOTO,
    detect_first_audible_start,
    build_bible_photo_video_ffmpeg_command,
    build_bible_video_montage_ffmpeg_command,
    build_photo_video_ffmpeg_command,
    render_bible_video_chunked,
)
from video_enhancer import build_enhance_filter, strip_metadata_flags
from visual_matcher import (
    build_capcut_visual_plan,
    build_visual_plan,
    MAX_HOLD_SECONDS,
    MIN_HOLD_SECONDS,
)
from video_dimensions import get_dimensions_for_aspect, probe_media_dimensions

# /story + /manim engines live here on EC2 (Remotion/Node/Whisper are too
# heavy for TG_TAG's Heroku dyno). TG_TAG sends finished plans; these
# modules only render them.
from story_video import CANVASES, CanvasSpec, detect_canvas, render_story_from_plan, transcribe_story_cues
from remotion_video import render_with_remotion

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Variable Bible still holds: 5-15s, ending at sentence boundaries (see
# visual_matcher.MIN/MAX_HOLD_SECONDS and TG_TAG bible_storyboard). The old
# fixed 8.0s hold forced every photo change onto an even mechanical grid.
BIBLE_MIN_HOLD_SECONDS = MIN_HOLD_SECONDS
BIBLE_MAX_HOLD_SECONDS = MAX_HOLD_SECONDS
# Back-compat alias (older imports/tests referenced the fixed 8s name).
BIBLE_STILL_HOLD_SECONDS = BIBLE_MAX_HOLD_SECONDS
AI_DIRECTOR_LAYOUTS = {"full_bleed", "inset_blur", "split_detail"}
AI_DIRECTOR_MOTIONS = {
    "push_in", "pull_out", "pan_left", "pan_right", "pan_up", "pan_down", "hold",
}
# Calm xfade family (mirrors TG_TAG bible_storyboard.ALLOWED_TRANSITIONS and
# photo_video._AI_TRANSITIONS). Only these ever reach the ffmpeg xfade filter.
AI_DIRECTOR_TRANSITIONS = {
    "fade", "fadeblack", "dissolve",
    "fadewhite", "fadegrays", "squeezev", "squeezeh",
    "smoothleft", "smoothright", "smoothup", "smoothdown",
}
AI_DIRECTOR_GRADES = {"natural", "warm", "cool", "muted", "high_contrast"}
HVID_AUDIO_FILTER = (
    "equalizer=f=100:t=q:w=1:g=1.5,equalizer=f=3500:t=q:w=1:g=1.2,"
    "acompressor=threshold=-20dB:ratio=2:attack=20:release=250:makeup=1dB,"
    "loudnorm=I=-16:TP=-1.5:LRA=11"
)


def report_progress(percent: int, message: str) -> None:
    """Publish best-effort progress for the HTTP job API."""
    status_path = os.getenv("VIDEO_JOB_STATUS_PATH")
    if not status_path:
        return
    payload = {"status": "processing", "progress": max(0, min(100, int(percent))), "message": message}
    temporary = f"{status_path}.tmp"
    try:
        Path(temporary).write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, status_path)
    except OSError:
        pass


def run_ffmpeg(args: list[str]) -> None:
    process = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if process.returncode:
        detail = process.stderr.strip()
        if not detail:
            detail = (
                f"FFmpeg exited with status {process.returncode} without diagnostics. "
                "The remote worker may have reached its memory or process limit."
            )
        # A 4K Bible filter graph can be tens of thousands of characters long.
        # Including it in the exception causes the API's error-size limit to
        # discard the useful FFmpeg diagnostic from the beginning.
        if len(args) > 12:
            command = shlex.join([*args[:6], "...", *args[-4:]])
        else:
            command = shlex.join(args)
        raise RuntimeError(f"{detail}\nCommand summary: {command}")


def build_continuous_video_command(
    video_path: str,
    output_path: str,
    *,
    audio_path: str | None = None,
    keep_source_audio: bool = False,
    subtitle_path: str | None = None,
    video_tempo_factor: float | None = None,
    target_duration: float | None = None,
    width: int = 1920,
    height: int = 1080,
    youtube_canvas: bool = False,
) -> list[str]:
    """Render one source video continuously, without beat analysis or cuts."""
    if audio_path and keep_source_audio:
        raise ValueError("Choose either a supplied soundtrack or the source audio.")
    if video_tempo_factor is not None and video_tempo_factor <= 0:
        raise ValueError("Video tempo factor must be greater than zero.")
    if target_duration is not None and target_duration <= 0:
        raise ValueError("Target duration must be greater than zero.")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", video_path]
    if audio_path:
        command.extend(["-stream_loop", "-1", "-i", audio_path])
    escaped_subtitle = None
    if subtitle_path:
        escaped_subtitle = str(subtitle_path).replace("\\", "\\\\")
        for char in (":", ",", "'", "[", "]"):
            escaped_subtitle = escaped_subtitle.replace(char, "\\" + char)

    if youtube_canvas:
        video_filter = (
            "[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={int(width)}:{int(height)},gblur=sigma=32:steps=2,"
            "eq=brightness=-0.06:contrast=1.08:saturation=0.90[bg];"
            "[fgsrc]"
            "crop=trunc(iw*0.80/2)*2:trunc(ih*0.80/2)*2:(iw-ow)/2:(ih-oh)/2,"
            f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=decrease:flags=lanczos,"
            "eq=brightness=0.035:contrast=1.10:saturation=1.12,"
            "unsharp=5:5:0.45:5:5:0.0[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2[canvas]"
        )
        current_video = "canvas"
        if escaped_subtitle:
            video_filter += f";[{current_video}]ass=filename='{escaped_subtitle}'[captioned]"
            current_video = "captioned"
        if video_tempo_factor is not None:
            video_filter += f";[{current_video}]setpts=PTS*{float(video_tempo_factor):.9f}[timed]"
            current_video = "timed"
        video_filter += f";[{current_video}]setsar=1,format=yuv420p[vout]"
        command.extend(["-filter_complex", video_filter, "-map", "[vout]"])
    else:
        video_filter = (
            "crop=trunc(iw*0.80/2)*2:trunc(ih*0.80/2)*2:(iw-ow)/2:(ih-oh)/2,"
            f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={int(width)}:{int(height)}:(ow-iw)/2:(oh-ih)/2:color=black,"
            "eq=brightness=0.035:contrast=1.10:saturation=1.12,"
            "unsharp=5:5:0.45:5:5:0.0"
        )
        if escaped_subtitle:
            video_filter += f",ass=filename='{escaped_subtitle}'"
        if video_tempo_factor is not None:
            video_filter += f",setpts=PTS*{float(video_tempo_factor):.9f}"
        video_filter += ",setsar=1,format=yuv420p"
        command.extend(["-vf", video_filter, "-map", "0:v:0"])
    if audio_path:
        command.extend([
            "-map", "1:a:0", "-af", HVID_AUDIO_FILTER,
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
        ])
    elif keep_source_audio:
        # A source audio stream can be shorter than its video stream; pad it so
        # -shortest does not cut the continuous picture off at the audio end.
        command.extend([
            "-map", "0:a:0?", "-af", f"apad,{HVID_AUDIO_FILTER}",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
        ])
    else:
        command.append("-an")
    command.extend([
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-profile:v", "main",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ])
    if target_duration is not None:
        command.extend(["-t", f"{float(target_duration):.6f}"])
    else:
        command.append("-shortest")
    command.append(output_path)
    return command


def probe_media_duration(media_path: str) -> float:
    """Return a media container's full duration in seconds."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", media_path,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-1000:] or "Could not read the audio duration.")
    try:
        duration = float(result.stdout.strip())
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Could not read the audio duration.") from exc
    if duration <= 0:
        raise RuntimeError("The audio file has no playable duration.")
    return duration


def load_visual_plan(
    job_dir: Path,
    plan_name: str,
    media_paths: list[str],
    duration: float,
    *,
    timeline_offset: float = 0.0,
    include_layout: bool = False,
) -> list[tuple]:
    """Preserve matched scene assignments on the exact voiceover timeline."""
    plan_path = job_dir / plan_name
    if not plan_path.is_file():
        return []
    try:
        entries = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"The visual matching plan could not be read: {exc}") from exc
    if not isinstance(entries, list):
        raise RuntimeError("The visual matching plan must contain a list.")
    by_name = {Path(path).name: path for path in media_paths}
    planned: list[tuple] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        path = by_name.get(Path(str(entry.get("media", ""))).name)
        if not path:
            continue
        try:
            source_start = float(entry.get("start", 0.0))
            source_end = float(entry.get("end", source_start))
            start = max(0.0, source_start - timeline_offset)
            end = min(float(duration), source_end - timeline_offset)
        except (TypeError, ValueError):
            continue
        length = end - start
        if length <= 0.05:
            continue
        is_video = Path(path).suffix.lower() not in IMAGE_EXTS
        layout = str(entry.get("layout", "full_bleed"))
        if layout not in {"full_bleed", "inset_blur", "split_detail"}:
            layout = "full_bleed"
        planned.append((path, start, end, is_video, layout) if include_layout else (path, start, end, is_video))
    if not planned:
        raise RuntimeError("The visual matching plan did not contain usable visuals.")

    segments: list[tuple] = []
    cursor = 0.0
    for item in sorted(planned, key=lambda value: (value[1], value[2])):
        path, start, end, is_video = item[:4]
        layout = item[4] if include_layout else "full_bleed"
        if start > cursor + 1e-6:
            nearest = min(planned, key=lambda item: abs((item[1] + item[2]) / 2 - (cursor + start) / 2))
            segments.append((nearest[0], 0.0, start - cursor, nearest[3], nearest[4]) if include_layout else (nearest[0], 0.0, start - cursor, nearest[3]))
        actual_start = max(cursor, start)
        actual_end = min(float(duration), end)
        if actual_end > actual_start + 0.05:
            segments.append((path, 0.0, actual_end - actual_start, is_video, layout) if include_layout else (path, 0.0, actual_end - actual_start, is_video))
            cursor = actual_end
        if cursor >= duration - 1e-6:
            break
    if cursor < duration - 1e-6:
        nearest = min(planned, key=lambda item: abs((item[1] + item[2]) / 2 - cursor))
        segments.append((nearest[0], 0.0, duration - cursor, nearest[3], nearest[4]) if include_layout else (nearest[0], 0.0, duration - cursor, nearest[3]))
    return segments


def validate_ai_scene_directions(payload: object) -> dict | None:
    """Validate the exact, allowlisted Gemini scene-direction contract."""
    if not isinstance(payload, dict) or set(payload) != {"version", "story_thesis", "beats"}:
        return None
    if type(payload.get("version")) is not int or payload["version"] != 1:
        return None
    if not isinstance(payload.get("story_thesis"), str) or not isinstance(payload.get("beats"), list):
        return None
    if not payload["beats"]:
        return None
    normalized = {"version": 1, "story_thesis": payload["story_thesis"], "beats": []}
    style_keys = {"start", "end", "layout", "motion", "transition", "grade"}
    for beat in payload["beats"]:
        # v1 style-only beats have exactly the style keys; the upgraded
        # TG_TAG assignment plan also carries "image" (still index or null).
        if not isinstance(beat, dict) or set(beat) not in (style_keys, style_keys | {"image"}):
            return None
        start, end = beat.get("start"), beat.get("end")
        if (isinstance(start, bool) or not isinstance(start, (int, float)) or
                isinstance(end, bool) or not isinstance(end, (int, float))):
            return None
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            return None
        if (not isinstance(beat.get("layout"), str) or
                not isinstance(beat.get("motion"), str) or
                not isinstance(beat.get("transition"), str) or
                not isinstance(beat.get("grade"), str) or
                beat.get("layout") not in AI_DIRECTOR_LAYOUTS or
                beat.get("motion") not in AI_DIRECTOR_MOTIONS or
                beat.get("transition") not in AI_DIRECTOR_TRANSITIONS or
                beat.get("grade") not in AI_DIRECTOR_GRADES):
            return None
        # Optional LLM image assignment: index into the uploaded stills in
        # upload order. Anything unusable becomes None (matcher keeps beat).
        image_index = beat.get("image")
        if isinstance(image_index, bool) or not isinstance(image_index, int) or image_index < 0:
            image_index = None
        normalized["beats"].append({
            "start": start, "end": end, "layout": beat["layout"],
            "motion": beat["motion"], "transition": beat["transition"], "grade": beat["grade"],
            "image": image_index,
        })
    return normalized


def load_ai_scene_directions(job_dir: Path, filename: str | None) -> dict | None:
    """Load optional direction JSON; malformed or out-of-contract files are ignored."""
    if not filename:
        return None
    try:
        return validate_ai_scene_directions(json.loads((job_dir / filename).read_text(encoding="utf-8")))
    except (OSError, UnicodeError, ValueError, TypeError):
        return None


def merge_ai_scene_directions(
    segments: list[tuple], directions: dict, *, timeline_offset: float = 0.0,
    image_paths: list[str] | None = None,
) -> list[tuple]:
    """Attach the best time-overlapping direction to each matched visual segment.

    When the LLM assignment plan gives a beat an ``image`` index, that still
    (in upload order) replaces the segment's media — so the image shown is
    the one depicting what is being spoken at that moment. Segments keep
    their (path, start, length, is_video[, ...]) shape; a still assignment
    always sets is_video=False. Out-of-range/missing indexes keep the
    matcher's segment untouched (safe fallback).
    """
    if not directions or not directions.get("beats"):
        return segments
    beats = [
        {**beat, "start": max(0.0, float(beat["start"]) - timeline_offset),
         "end": float(beat["end"]) - timeline_offset}
        for beat in directions["beats"]
        if float(beat["end"]) - timeline_offset > 0
    ]
    cursor = 0.0
    merged = []
    for segment in segments:
        length = max(0.0, float(segment[2]))
        scene_start, scene_end = cursor, cursor + length
        scene_midpoint = (scene_start + scene_end) / 2
        cursor = scene_end
        ranked = []
        for beat in beats:
            overlap = max(0.0, min(scene_end, beat["end"]) - max(scene_start, beat["start"]))
            if overlap > 0:
                midpoint_match = beat["start"] <= scene_midpoint < beat["end"]
                beat_midpoint_distance = abs((beat["start"] + beat["end"]) / 2 - scene_midpoint)
                ranked.append((overlap, midpoint_match, -beat_midpoint_distance, beat))
        if ranked:
            beat = max(ranked, key=lambda item: item[:3])[3]
            scene = {key: beat[key] for key in ("layout", "motion", "transition", "grade")}
            assigned = beat.get("image")
            if (image_paths and isinstance(assigned, int) and not isinstance(assigned, bool)
                    and 0 <= assigned < len(image_paths)):
                segment = (image_paths[assigned], segment[1], segment[2], False, *segment[4:])
            merged.append((*segment, scene))
        else:
            merged.append(segment)
    return merged


def retime_still_segments(
    segments: list[tuple],
    duration: float,
    hold_seconds: float | None = None,
    *,
    cues: Iterable | None = None,
    min_hold_seconds: float = BIBLE_MIN_HOLD_SECONDS,
    max_hold_seconds: float = BIBLE_MAX_HOLD_SECONDS,
) -> list[tuple]:
    """Retime stills to variable 5-15s holds following sentence boundaries.

    Boundaries come from ``cues`` when given (the same grouping TG_TAG's
    ``build_story_beats`` and ``visual_matcher._capcut_story_beats`` use);
    otherwise they are derived from the segments' own boundaries, snapped
    forward to the first boundary at/after the minimum hold and never
    exceeding the maximum hold. A trailing stub under the minimum is
    merged into the previous hold. ``hold_seconds`` is kept for callers
    that still pass it: it now sets the *maximum* hold (``6.0`` in tests
    therefore means 5-6s holds).
    """
    if not segments or duration <= 0:
        return segments
    if any(segment[3] for segment in segments):
        return segments
    duration = float(duration)
    if hold_seconds is not None:
        max_hold_seconds = max(float(min_hold_seconds), float(hold_seconds))
    min_hold = max(0.1, float(min_hold_seconds))
    max_hold = max(min_hold, float(max_hold_seconds))
    if duration < min_hold:
        return segments

    timeline: list[tuple] = []
    cursor = 0.0
    for segment in segments:
        path, _, length = segment[:3]
        end = cursor + max(0.0, float(length))
        timeline.append((path, cursor, end, *segment[3:]))
        cursor = end

    # Candidate cut points: sentence ends from the narration cues when we
    # have them, else the segments' own boundaries (the matcher already
    # aligned those to narration).
    cuts: list[float] = []
    if cues:
        for cue in cues:
            try:
                text = str(cue.get("text", "") if isinstance(cue, dict) else getattr(cue, "text", "") or "")
                end = float(cue.get("end", 0.0) if isinstance(cue, dict) else getattr(cue, "end", 0.0))
            except (TypeError, ValueError):
                continue
            if end > 0 and re.search(r"[.!?][\"’']?$", text.strip()):
                cuts.append(end)
    if not cuts:
        cuts = [item[2] for item in timeline]
    cuts = sorted({round(min(duration, max(0.0, cut)), 6) for cut in cuts})

    boundaries = [0.0]
    while boundaries[-1] < duration - 1e-6:
        start = boundaries[-1]
        hard_cap = min(duration, start + max_hold)
        nxt = next(
            (cut for cut in cuts if start + min_hold - 1e-6 <= cut <= hard_cap + 1e-6),
            hard_cap,
        )
        if nxt <= start + 1e-6:
            nxt = hard_cap
        boundaries.append(round(float(nxt), 6))
    # Merge a trailing stub under the minimum into the previous hold.
    if len(boundaries) > 2 and duration - boundaries[-2] < min_hold - 1e-6:
        boundaries.pop(-2)

    retimed: list[tuple] = []
    for slot_start, slot_end in zip(boundaries, boundaries[1:]):
        chosen = max(
            timeline,
            key=lambda item: max(0.0, min(slot_end, item[2]) - max(slot_start, item[1])),
        )
        retimed.append((chosen[0], 0.0, round(slot_end - slot_start, 6), False, *chosen[4:]))
    return retimed


def build_static_photo_audio_command(
    image_paths: list[str],
    output_path: str,
    *,
    audio_path: str | None = None,
    seconds_per_photo: float = 5.0,
    subtitle_path: str | None = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    youtube_canvas: bool = False,
) -> list[str]:
    """Render a calm photo slideshow with very slow motion and fade transitions."""
    if not image_paths:
        raise ValueError("At least one photo is required for a slideshow.")
    if not isinstance(fps, int) or not 1 <= fps <= 60:
        raise ValueError("Output frame rate must be between 1 and 60 FPS.")
    total_duration = probe_media_duration(audio_path) if audio_path else max(1.0, float(seconds_per_photo)) * len(image_paths)
    # Extend the still-picture timeline slightly beyond the audio so frame-rate
    # rounding cannot make -shortest shave off the end of the supplied track.
    segment_duration = (total_duration + 0.25) / len(image_paths)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for image_path in image_paths:
        command.extend([
            "-loop", "1", "-framerate", str(fps), "-t", f"{segment_duration:.6f}",
            "-i", image_path,
        ])
    if audio_path:
        command.extend(["-i", audio_path])

    filters = []
    transition_seconds = min(1.5, max(0.25, segment_duration * 0.35))
    zoom_frames = max(1, round(segment_duration * fps) - 1)
    progress = f"min(on/{zoom_frames},1)"
    eased = f"(({progress})*({progress})*(3-2*({progress})))"
    for index in range(len(image_paths)):
        motion = index % 4
        x_expression = (
            f"(iw-iw/zoom)*{eased}" if motion in (0, 2) else
            f"(iw-iw/zoom)*(1-{eased})"
        )
        y_expression = (
            f"(ih-ih/zoom)*{eased}" if motion in (0, 1) else
            f"(ih-ih/zoom)*(1-{eased})"
        )
        zoom = f"zoompan=z='1+0.06*on/{zoom_frames}':x='{x_expression}':y='{y_expression}':d=1"
        if youtube_canvas:
            source_width, source_height = probe_media_dimensions(image_paths[index])
            contain_scale = min(int(width) / source_width, int(height) / source_height)
            foreground_width = max(2, int(source_width * contain_scale) // 2 * 2)
            foreground_height = max(2, int(source_height * contain_scale) // 2 * 2)
            filters.extend([
                f"[{index}:v]split=2[bgsrc{index}][fgsrc{index}]",
                f"[bgsrc{index}]scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={int(width)}:{int(height)},setsar=1,fps={int(fps)},format=yuv420p,"
                f"{zoom}:s={int(width)}x{int(height)}:fps={int(fps)},"
                f"settb=expr=1/{int(fps)},setpts=PTS-STARTPTS,fps={int(fps)},format=yuv420p,"
                f"gblur=sigma=32:steps=2[bg{index}]",
                f"[fgsrc{index}]scale={foreground_width}:{foreground_height}:flags=lanczos,"
                f"setsar=1,fps={int(fps)},format=yuv420p,{zoom}:"
                f"s={foreground_width}x{foreground_height}:fps={int(fps)},"
                f"settb=expr=1/{int(fps)},setpts=PTS-STARTPTS,fps={int(fps)},format=yuv420p[fg{index}]",
                f"[bg{index}][fg{index}]overlay=(W-w)/2:(H-h)/2:shortest=1,"
                f"settb=expr=1/{int(fps)},setpts=PTS-STARTPTS,fps={int(fps)},format=yuv420p[v{index}]",
            ])
        else:
            filters.append(
                f"[{index}:v]scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={int(width)}:{int(height)},setsar=1,fps={int(fps)},format=yuv420p,"
                f"{zoom}:s={int(width)}x{int(height)}:fps={int(fps)},"
                f"settb=expr=1/{int(fps)},setpts=PTS-STARTPTS,fps={int(fps)},format=yuv420p[v{index}]"
            )
    # FFmpeg 7.x may clear the negotiated rate after setpts; keep fps last
    # before each xfade and after every chained xfade output.
    video_label = "v0"
    for index in range(1, len(image_paths)):
        next_label = f"joined{index}"
        offset = (segment_duration - transition_seconds) * index
        filters.append(
            f"[{video_label}][v{index}]xfade=transition="
            f"{('fade', 'fadeblack', 'fadewhite', 'dissolve')[(index - 1) % 4]}:"
            f"duration={transition_seconds:.3f}:offset={offset:.6f},"
            f"settb=expr=1/{int(fps)},setpts=PTS-STARTPTS,fps={int(fps)},format=yuv420p[{next_label}]"
        )
        video_label = next_label
    if subtitle_path:
        escaped = str(subtitle_path).replace("\\", "\\\\")
        for char in (":", ",", "'", "[", "]"):
            escaped = escaped.replace(char, "\\" + char)
        filters.append(f"[{video_label}]ass=filename='{escaped}'[captioned]")
        video_label = "captioned"

    command.extend(["-filter_complex", ";".join(filters), "-map", f"[{video_label}]"])
    if audio_path:
        command.extend([
            "-map", f"{len(image_paths)}:a:0", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-shortest",
        ])
    else:
        command.append("-an")
    command.extend([
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-r", str(fps), "-fps_mode", "cfr", "-movflags", "+faststart", output_path,
    ])
    return command


def normalize_join_audio(source: Path, output: Path) -> Path:
    """Normalize joined dialogue/native audio to a consistent -14 LUFS level."""
    run_ffmpeg([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "copy",
        "-af", "loudnorm=I=-14:TP=-1.0:LRA=11",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(output),
    ])
    return output


def render_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    source = job_dir / files["input"]
    output = job_dir / "output.mp4"
    duration = max(1.0, float(options.get("duration_per_image", 4.0)))
    fps = 30
    clips = []
    inputs = options.get("media") or options.get("images") or [source.name]
    audio_name = files.get("audio")
    audio_path = str(job_dir / audio_name) if audio_name else None
    # Music-only album renders must never invoke Whisper. Captions are reserved
    # for an explicitly selected voiceover workflow.
    captions_enabled = bool(options.get("captions", False)) and bool(options.get("voiceover"))
    supplied_subtitles = files.get("subtitles") or files.get("captions")
    subtitle_path = (
        str(job_dir / supplied_subtitles)
        if supplied_subtitles and (job_dir / supplied_subtitles).is_file()
        else None
    )

    # This is the canonical TG_TAG slideshow path. Heroku owns voiceover
    # transcription; tagvideo owns rendering and burns the supplied ASS file.
    all_images = all(Path(str(name)).suffix.lower() in IMAGE_EXTS - {".bmp"} for name in inputs)
    if options.get("bible_mode"):
        voiceover_name = files.get("voiceover")
        background_music_name = files.get("background_music")
        if not voiceover_name or not background_music_name:
            raise RuntimeError("Bible mode requires both voiceover and background music.")
        if not subtitle_path or not Path(subtitle_path).is_file():
            raise RuntimeError("Bible mode requires burned-in voiceover subtitles.")
        voiceover_path = job_dir / voiceover_name
        background_music_path = job_dir / background_music_name
        if not voiceover_path.is_file() or not background_music_path.is_file():
            raise RuntimeError("The uploaded voiceover or background music file is missing.")
        raw_voiceover_duration = probe_media_duration(str(voiceover_path))
        # Preserve the supplied voiceover from 0:00. Do not automatically
        # trim leading silence: it can contain the opening breath, first word,
        # or intentional timing that must remain aligned with the visuals.
        voiceover_start = 0.0
        music_duration = probe_media_duration(str(background_music_path))
        music_trim_start = detect_first_audible_start(
            str(background_music_path), total_duration=music_duration
        )
        if music_duration - music_trim_start <= 0.5:
            music_trim_start = 0.0
        voiceover_duration = max(0.1, raw_voiceover_duration)
        maximum_duration = max(1.0, float(options.get("max_output_seconds", 1800.0)))
        if voiceover_duration > maximum_duration:
            raise RuntimeError(
                f"Voiceover is longer than the {maximum_duration / 60:.0f}-minute Bible video limit."
            )
        media_paths = [str(job_dir / str(name)) for name in inputs]
        capcut_storyboard = bool(options.get("capcut_storyboard", False))
        video_durations = {
            path: probe_media_duration(path)
            for path in media_paths
            if Path(path).suffix.lower() not in IMAGE_EXTS - {".bmp"}
        }
        segments: list[tuple] = []
        visual_plan_name = files.get("visual_plan")
        visual_cues_name = files.get("visual_cues")
        bible_cues: list | None = None
        generated_plan_on_trimmed_timeline = False
        if not visual_plan_name and visual_cues_name:
            cues_path = job_dir / visual_cues_name
            try:
                cues = json.loads(cues_path.read_text(encoding="utf-8"))
                if voiceover_start > 0 and isinstance(cues, list):
                    shifted = []
                    for cue in cues:
                        if not isinstance(cue, dict):
                            continue
                        try:
                            c_start = float(cue.get("start", 0.0)) - voiceover_start
                            c_end = float(cue.get("end", 0.0)) - voiceover_start
                        except (TypeError, ValueError):
                            continue
                        if c_end <= 0:
                            continue
                        shifted.append({**cue, "start": max(0.0, c_start), "end": c_end})
                    cues = shifted
                if isinstance(cues, list):
                    bible_cues = cues
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"The narration cue file could not be read: {exc}") from exc
            image_paths = [path for path in media_paths if Path(path).suffix.lower() in IMAGE_EXTS]
            if image_paths:
                planner = build_capcut_visual_plan if capcut_storyboard else build_visual_plan
                generated_plan = planner(
                    image_paths,
                    cues,
                    duration_seconds=voiceover_duration,
                    seed=len(image_paths) * 7919 + round(voiceover_duration * 100),
                    require_semantic_match=True,
                    gemma_cache_path=job_dir / "image_captions.json",
                )
                generated_plan_path = job_dir / "generated_visual_plan.json"
                generated_plan_path.write_text(json.dumps(generated_plan, ensure_ascii=False), encoding="utf-8")
                visual_plan_name = generated_plan_path.name
                generated_plan_on_trimmed_timeline = True
        if visual_plan_name:
            timeline_offset = 0.0 if generated_plan_on_trimmed_timeline else voiceover_start
            segments = load_visual_plan(
                job_dir, visual_plan_name, media_paths, voiceover_duration,
                timeline_offset=timeline_offset,
                include_layout=capcut_storyboard,
            )
        ai_directions_applied = False
        if (options.get("ai_director") is True and not capcut_storyboard and visual_plan_name and segments):
            scene_directions = load_ai_scene_directions(job_dir, files.get("creative_directions"))
            if scene_directions:
                segments = merge_ai_scene_directions(
                    segments, scene_directions, timeline_offset=timeline_offset,
                    # LLM "image" indexes refer to stills in upload order;
                    # media_paths preserves the TG_TAG upload order.
                    image_paths=[
                        path for path in media_paths
                        if Path(path).suffix.lower() in IMAGE_EXTS
                    ],
                )
                ai_directions_applied = any(len(segment) > 4 for segment in segments)
        if not segments:
            if any(Path(path).suffix.lower() in IMAGE_EXTS for path in media_paths):
                raise RuntimeError(
                    "Bible still images require narration cues and a verified visual match; "
                    "the renderer will not substitute an unverified image sequence."
                )
            remaining = voiceover_duration
            # Legacy fallback: process the ordered collection repeatedly when no
            # matching plan was supplied (for example, a video-only album).
            while remaining > 0.05:
                progressed = False
                for path in media_paths:
                    if remaining <= 0.05:
                        break
                    is_video = path in video_durations
                    length = min(remaining, video_durations[path] if is_video else 15.0)
                    if length <= 0.05:
                        continue
                    segments.append((path, 0.0, length, is_video))
                    remaining -= length
                    progressed = True
                if not progressed:
                    raise RuntimeError("Bible visuals have no usable duration.")
        if all(Path(path).suffix.lower() in IMAGE_EXTS for path in media_paths) and not capcut_storyboard:
            segments = retime_still_segments(
                segments, voiceover_duration, cues=bible_cues,
            )
        render_bible_video_chunked(
            segments, str(output), str(voiceover_path), str(background_music_path),
            duration_seconds=voiceover_duration,
            subtitle_path=subtitle_path,
            work_dir=str(job_dir / "bible_chunked_work"),
            music_volume=float(options.get("music_volume", 1.08)),
            voice_volume=float(options.get("voice_volume", 1.0)),
            music_tail_seconds=float(options.get("music_tail_seconds", 3.0)),
            width=int(options.get("width", 1280)),
            height=int(options.get("height", 720)),
            fps=int(options.get("fps", 24)),
            progress_callback=report_progress,
            voiceover_start_seconds=voiceover_start,
            music_trim_start_seconds=music_trim_start,
            capcut_layouts=capcut_storyboard,
            ai_director=ai_directions_applied,
        )
        return output

    if options.get("no_beat_cut"):
        if all_images:
            if audio_path and captions_enabled and subtitle_path is None:
                candidate = job_dir / "audio_captions.ass"
                subtitle_count = generate_ass_captions(
                    audio_path,
                    str(candidate),
                    playres_width=int(options.get("width", 1920)),
                    playres_height=int(options.get("height", 1080)),
                )
                if not subtitle_count:
                    raise RuntimeError("No clear speech was detected in the voiceover.")
                subtitle_path = str(candidate)
            run_ffmpeg(build_static_photo_audio_command(
                [str(job_dir / name) for name in inputs],
                str(output),
                audio_path=audio_path,
                seconds_per_photo=max(SECONDS_PER_PHOTO, float(options.get("duration_per_image", SECONDS_PER_PHOTO))),
                subtitle_path=subtitle_path,
                width=int(options.get("width", 1920)),
                height=int(options.get("height", 1080)),
                youtube_canvas=bool(options.get("youtube_canvas", False)),
            ))
            return output
        if len(inputs) != 1:
            raise RuntimeError("No-beat mode supports one video clip or a photo album.")
        video_tempo_factor = None
        target_duration = None
        if audio_path:
            source_duration = probe_media_duration(str(job_dir / str(inputs[0])))
            target_duration = probe_media_duration(audio_path)
            video_tempo_factor = target_duration / source_duration
        run_ffmpeg(build_continuous_video_command(
            str(job_dir / str(inputs[0])),
            str(output),
            audio_path=audio_path,
            keep_source_audio=bool(options.get("keep_source_audio")),
            subtitle_path=subtitle_path,
            video_tempo_factor=video_tempo_factor,
            target_duration=target_duration,
            width=int(options.get("width", 1920)),
            height=int(options.get("height", 1080)),
            youtube_canvas=bool(options.get("youtube_canvas", False)),
        ))
        return output

    if all_images:
        output = job_dir / "output.mp4"
        if audio_path and captions_enabled and subtitle_path is None:
            candidate = job_dir / "audio_captions.ass"
            subtitle_count = generate_ass_captions(
                audio_path,
                str(candidate),
                playres_width=int(options.get("width", 1920)),
                playres_height=int(options.get("height", 1080)),
            )
            if not subtitle_count:
                raise RuntimeError("No clear speech was detected in the voiceover.")
            subtitle_path = str(candidate)
        if audio_name and not options.get("voiceover"):
            build_beat_montage(
                [str(job_dir / name) for name in inputs],
                audio_path,
                str(output),
                work_dir=str(job_dir / "beat_work"),
                music_speed=float(options.get("beat_speed", 0.88)),
                width=int(options.get("width", 1920)),
                height=int(options.get("height", 1080)),
                fps=fps,
                cut_mode="bass",
                subtitle_path=subtitle_path,
                clean_cuts=bool(options.get("clean_cuts", False)),
            )
            return output

        duration = max(SECONDS_PER_PHOTO, float(options.get("duration_per_image", SECONDS_PER_PHOTO)))
        duration = min(duration, max(1.0, float(options.get("max_output_seconds", 60.0))) / max(1, len(inputs)))
        command = build_photo_video_ffmpeg_command(
            [str(job_dir / name) for name in inputs],
            str(output),
            audio_path,
            loop_audio=not bool(options.get("voiceover")),
            seconds_per_photo=duration,
            subtitle_path=subtitle_path,
            width=int(options.get("width", 1920)),
            height=int(options.get("height", 1080)),
        )
        run_ffmpeg(command)
        return output

    # Mixed albums need a different timeline from beat montage: beat-sized
    # excerpts were repeatedly reopening the same video and effectively cut
    # source clips in half. Keep each video item in full chronological order,
    # then use varied safe xfades only at item boundaries.
    if audio_name and not options.get("voiceover") and len(inputs) > 1:
        max_seconds = max(1.0, float(options.get("max_output_seconds", 60.0)))
        subtitle_path = None
        if captions_enabled:
            candidate = job_dir / "audio_captions.ass"
            subtitle_count = generate_ass_captions(
                audio_path,
                str(candidate),
                playres_width=int(options.get("width", 3840)),
                playres_height=int(options.get("height", 2160)),
            )
            if subtitle_count:
                subtitle_path = str(candidate)
        build_mixed_media_montage(
            [str(job_dir / name) for name in inputs],
            audio_path,
            str(output),
            work_dir=str(job_dir / "mixed_media_work"),
            duration_per_image=duration,
            max_output_seconds=max_seconds,
            width=int(options.get("width", 3840)),
            height=int(options.get("height", 2160)),
            fps=fps,
            cut_mode=str(options.get("cut_mode", "motif")),
            subtitle_path=subtitle_path,
        )
        return output

    if options.get("single_video_beat_edit") and len(inputs) == 1:
        video_path = str(job_dir / str(inputs[0]))
        if audio_name:
            beat_audio_path = audio_path
            loop_audio = True
            # The user asked for montage cuts synced to the original track,
            # not a tempo-shifted soundtrack or slowed source video.
            music_speed = 1.0
            add_reverb = False
        elif options.get("keep_source_audio"):
            beat_audio = job_dir / "source_audio.wav"
            run_ffmpeg([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", video_path, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "48000",
                "-c:a", "pcm_s16le", str(beat_audio),
            ])
            beat_audio_path = str(beat_audio)
            loop_audio = False
            music_speed = 1.0
            add_reverb = False
        else:
            raise RuntimeError("Choose Music only or Skip audio to edit a single video on its detected beats.")
        build_single_video_beat_edit(
            video_path,
            str(beat_audio_path),
            str(output),
            work_dir=str(job_dir / "single_video_beat_work"),
            music_speed=music_speed,
            add_reverb=add_reverb,
            loop_audio=loop_audio,
            width=int(options.get("width", 1920)),
            height=int(options.get("height", 1080)),
            fps=fps,
        )
        return output

    motion = str(options.get("script", "")).lower()
    if "zoom out" in motion or "zoom-out" in motion:
        action = "reveal_zoom_out"
    elif "pan left" in motion:
        action = "pan_left"
    elif "pan right" in motion:
        action = "pan_right"
    else:
        action = "pan_right"
    pace = "fast" if "fast" in motion or "quick" in motion else "slow" if "slow" in motion else "medium"
    max_seconds = max(1.0, float(options.get("max_output_seconds", 60.0)))
    duration = min(duration, max_seconds / max(1, len(inputs)))
    for index, name in enumerate(inputs):
        image = job_dir / str(name)
        clip = job_dir / f"scene_{index:04d}.mp4"
        render_scene_clip(
            scene={"duration": duration, "pace": options.get("pace", pace), "action": action},
            asset_path=str(image), out_clip=str(clip),
            width=int(options.get("width", 3840)), height=int(options.get("height", 2160)), fps=fps,
        )
        clips.append(str(clip))
    silent = stitch_clips_chunked(
        clips, str(job_dir), width=int(options.get("width", 3840)),
        height=int(options.get("height", 2160)), fps=fps,
    )
    audio_path = None
    audio_name = files.get("audio")
    if audio_name:
        audio_path = str(job_dir / audio_name)
    elif options.get("keep_source_audio"):
        if len(inputs) != 1 or source.suffix.lower() in IMAGE_EXTS:
            raise RuntimeError("Keep original audio requires one video clip.")
        extracted_audio = job_dir / "source_audio.wav"
        run_ffmpeg([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "48000",
            "-c:a", "pcm_s16le", str(extracted_audio),
        ])
        audio_path = str(extracted_audio)

    # Music-only montages use beat/motif analysis rather than fixed-duration
    # scenes. This keeps cuts aligned to the soundtrack and crops every source
    # to the requested output frame without letterboxing.
    if audio_name and not options.get("voiceover"):
        subtitle_path = None
        if supplied_subtitles and (job_dir / supplied_subtitles).is_file():
            subtitle_path = str(job_dir / supplied_subtitles)
        elif audio_path and captions_enabled:
            candidate = job_dir / "audio_captions.ass"
            subtitle_count = generate_ass_captions(
                audio_path,
                str(candidate),
                playres_width=int(options.get("width", 3840)),
                playres_height=int(options.get("height", 2160)),
            )
            if subtitle_count:
                subtitle_path = str(candidate)
        build_beat_montage(
            [str(job_dir / name) for name in inputs],
            audio_path,
            str(output),
            work_dir=str(job_dir / "beat_work"),
            width=int(options.get("width", 3840)),
            height=int(options.get("height", 2160)),
            fps=fps,
            cut_mode=str(options.get("cut_mode", "motif")),
            subtitle_path=subtitle_path,
        )
        return output

    combined = job_dir / "with_audio.mp4"
    finalize_youtube_video(
        silent,
        audio_path,
        str(job_dir / "missing.ass"),
        str(combined),
        burn_subtitles=False,
    )
    if options.get("voiceover") and audio_path:
        burn_dialogue_subtitles(str(combined), str(output), mute_audio=False)
    else:
        combined.replace(output)
    return output


def upscale_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    source = job_dir / files["input"]
    is_image = source.suffix.lower() in IMAGE_EXTS
    output = job_dir / ("upscaled_4k.jpg" if is_image else "upscaled_4k.mp4")
    # 4K means a 3840-pixel longest edge at the SOURCE aspect ratio. The old
    # fixed 3840x2160 canvas either cropped the picture (increase+crop) or
    # letterboxed it (decrease+pad); both are gone.
    resolution = str(options.get("resolution") or "4k").strip().lower()
    try:
        source_width, source_height = probe_media_dimensions(str(source))
    except Exception:
        source_width, source_height = 1920, 1080
    target_width, target_height = get_dimensions_for_aspect(
        source_width, source_height, resolution
    )
    if is_image:
        run_ffmpeg([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", f"scale={target_width}:{target_height}:flags=lanczos,unsharp=5:5:0.35:5:5:0",
            "-frames:v", "1", "-q:v", "2", str(output),
        ])
    else:
        run_ffmpeg([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-fflags", "+genpts", "-i", str(source),
            "-vf", f"scale={target_width}:{target_height}:flags=lanczos,unsharp=5:5:0.35:5:5:0,format=yuv420p,setpts=PTS-STARTPTS",
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-fps_mode", "cfr",
            "-af", "aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS",
            "-c:a", "aac", "-b:a", "384k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", str(output),
        ])
    return output


def edit_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    source = job_dir / files["input"]
    output = job_dir / "edited.mp4"
    start = max(0.0, float(options.get("start", 0)))
    duration = options.get("duration")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start), "-i", str(source)]
    if duration is not None:
        command += ["-t", str(max(0.1, float(duration)))]
    # Keep the source aspect ratio (3840px longest edge); never pad onto a
    # fixed 3840x2160 canvas.
    try:
        _sw, _sh = probe_media_dimensions(str(source))
        _tw, _th = get_dimensions_for_aspect(_sw, _sh, "4k")
    except Exception:
        _tw, _th = 3840, 2160
    command += ["-vf", f"scale={_tw}:{_th}:flags=lanczos,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-profile:v", "high", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "384k", "-ar", "48000", "-movflags", "+faststart", str(output)]
    run_ffmpeg(command)
    return output


def enhance_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Apply the cinema visual pass to one video while preserving its audio."""
    source = job_dir / files["input"]
    output = job_dir / "enhanced.mp4"
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(source),
        ], capture_output=True, text=True, check=False,
    )
    try:
        width, height = (int(value) for value in probe.stdout.strip().split("x", 1))
    except (TypeError, ValueError):
        width, height = 1920, 1080
    # UHD master at the source aspect ratio: 3840px longest edge, no fixed
    # 3840x2160 canvas and no crop/pad (portrait stays portrait, square
    # stays square).
    width, height = get_dimensions_for_aspect(width, height, "4k")
    vf = build_enhance_filter(
        width, height,
        preset=str(options.get("preset", "cinema_warm")),
        zoom=float(options.get("zoom", 1.06)),
        mirror=bool(options.get("mirror", False)),
    ) + ",setpts=PTS-STARTPTS"
    # Use a higher target bitrate for the new visual encode while keeping 4K
    # jobs bounded. This is quality-oriented, not a way to restore detail
    # already lost in a compressed source.
    video_bitrate = max(12_000_000, min(60_000_000, int(width * height * 0.006)))
    max_video_bitrate = min(75_000_000, int(video_bitrate * 1.25))
    buffer_size = min(120_000_000, video_bitrate * 2)
    run_ffmpeg([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-fflags", "+genpts",
        "-i", str(source), "-vf", vf,
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "slow", "-b:v", str(video_bitrate),
        "-maxrate", str(max_video_bitrate), "-bufsize", str(buffer_size),
        "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-fps_mode", "cfr",
        "-af", "aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS,loudnorm=I=-16:TP=-1.5:LRA=11,alimiter=limit=0.95",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2",
        "-shortest", *strip_metadata_flags(), "-avoid_negative_ts", "make_zero", str(output),
    ])
    return output


def burn_subtitle_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Burn Heroku-generated ASS captions into a video without transcribing."""
    source = job_dir / files["input"]
    ass_path = job_dir / files["captions"]
    if ass_path.suffix.lower() != ".ass":
        raise ValueError("captions must be an ASS subtitle file")
    output = job_dir / "captioned.mp4"
    escaped_ass = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    run_ffmpeg([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source),
        "-vf", f"ass=filename='{escaped_ass}'",
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", str(output),
    ])
    return output


def subtitle_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Use the same Whisper, ASS, and FFmpeg subtitle path as TG_TAG/Heroku."""
    source = job_dir / files["input"]
    output = job_dir / "captioned.mp4"
    ass_path = job_dir / "captions.ass"
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        raise RuntimeError(probe.stderr[-500:] or "Could not inspect the video.")
    try:
        width, height = (int(value) for value in probe.stdout.strip().split("x", 1))
    except (TypeError, ValueError):
        width, height = 1920, 1080

    subtitle_count = generate_ass_captions(
        str(source),
        str(ass_path),
        playres_width=max(2, width),
        playres_height=max(2, height),
        font_size=max(20, min(42, round(width * 0.018))),
        margin_v=max(24, min(72, round(height * 0.045))),
        outline=2,
    )
    if not subtitle_count:
        raise RuntimeError("No clear speech was detected in the video.")

    escaped_ass = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    run_ffmpeg([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source),
        "-vf", f"ass=filename='{escaped_ass}'",
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", str(output),
    ])
    return output


def join_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Join clips in action/story mode, then burn dialogue subtitles."""
    names = files.get("clips") or []
    if len(names) < 2:
        raise RuntimeError("join requires at least two video clips")
    clips = [str(job_dir / name) for name in names]
    voiceover = job_dir / files["voiceover"] if files.get("voiceover") else None
    stitched = job_dir / "stitched.mp4"
    output = job_dir / "joined.mp4"
    output_format = str(options.get("output_format") or "").strip().lower()
    format_dimensions = {
        "t": (2160, 3840),
        "yt": (3840, 2160),
    }
    if output_format and output_format not in format_dimensions:
        raise ValueError("output_format must be 't' or 'yt'.")
    width, height = format_dimensions.get(output_format, (None, None))
    mode = str(options.get("mode") or ("story" if options.get("dissolve") else "action")).strip().lower()
    if mode not in {"action", "story"}:
        raise ValueError("mode must be 'action' or 'story'.")
    default_duration = 0.70 if mode == "story" else 0.60
    if voiceover and voiceover.is_file():
        rhythm_output = stitch_rhythm_movie(
            clips,
            voiceover,
            output,
            mode=mode,
            fps=int(options.get("fps", 30)),
            width=width,
            height=height,
            keep_ambient=not bool(options.get("mute_audio", False)),
            burn_subtitles=True,
        )
        normalized_output = job_dir / "joined_normalized.mp4"
        normalize_join_audio(Path(rhythm_output), normalized_output)
        return normalized_output

    stitch_clips_join(
        clips,
        stitched,
        mode=mode,
        trans_dur=float(options.get("transition_seconds", default_duration)),
        fps=int(options.get("fps", 30)),
        voiceover_path=voiceover,
        # Keep source audio through stitching so subtitle transcription still
        # sees the original dialogue; burn_dialogue_subtitles mutes afterward.
        mute_audio=False,
        width=width,
        height=height,
    )
    normalized_stitched = job_dir / "stitched_normalized.mp4"
    normalize_join_audio(stitched, normalized_stitched)
    subtitles_added = burn_dialogue_subtitles(
        normalized_stitched, output, mute_audio=bool(options.get("mute_audio", False)),
        strict=True,
    )
    if not subtitles_added:
        raise RuntimeError("Speech was present but no subtitles were generated for the joined video.")
    stitched.unlink(missing_ok=True)
    normalized_stitched.unlink(missing_ok=True)
    return output


def _canvas_from_options(options: dict) -> CanvasSpec:
    canvas_name = str(options.get("canvas") or "").strip()
    if canvas_name and canvas_name.lower() in CANVASES:
        return CANVASES[canvas_name.lower()]
    if canvas_name:
        return detect_canvas(canvas_name)
    width = int(options.get("width") or 1080)
    height = int(options.get("height") or 1920)
    return CanvasSpec(f"{width}:{height}", width, height)


def story_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Render a TG_TAG-planned story (Remotion StoryVideo) on EC2."""
    audio_name = files.get("audio")
    if not audio_name:
        raise RuntimeError("story requires a master audio file")
    plan = options.get("plan") or {}
    if not plan.get("scenes"):
        raise RuntimeError("story requires a plan with scenes")
    image_files = options.get("image_files") or {}
    images = {
        str(name): str(job_dir / str(fname))
        for name, fname in image_files.items()
        if (job_dir / str(fname)).is_file()
    }
    if not images:
        raise RuntimeError("story requires at least one uploaded image")
    timed_lines = [
        {
            "speaker": str(line.get("speaker", "Narrator")),
            "text": str(line.get("text", "")),
            "start": float(line.get("start", 0.0)),
            "end": float(line.get("end", 0.0)),
        }
        for line in (options.get("timed_lines") or [])
        if isinstance(line, dict)
    ]
    canvas = _canvas_from_options(options)
    output = job_dir / "story_video.mp4"
    result = render_story_from_plan(
        images=images,
        audio_path=str(job_dir / audio_name),
        output_path=str(output),
        plan=plan,
        timed_lines=timed_lines,
        canvas=canvas,
        caption_mode=str(options.get("caption_mode") or "none"),
        timeout=int(options.get("timeout") or 1800),
    )
    report_progress(100, "Story rendered")
    return Path(result.video_path)


def character_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Render a TG_TAG-planned single-character video (Remotion CharacterVideo)."""
    audio_name = files.get("audio")
    if not audio_name:
        raise RuntimeError("character requires a master audio file")
    plan = options.get("plan") or {}
    if not plan.get("beats"):
        raise RuntimeError("character requires a plan with beats")
    canvas = _canvas_from_options(options)
    image_name = files.get("image") or files.get("character")
    image_path = str(job_dir / image_name) if image_name and (job_dir / image_name).is_file() else None
    audio_path = str(job_dir / audio_name)
    duration = probe_media_duration(audio_path)
    cues = [
        (float(c.get("start", 0.0)), float(c.get("end", 0.0)), str(c.get("text", "")))
        for c in (options.get("cues") or [])
        if isinstance(c, dict)
    ]
    output = job_dir / "character_video.mp4"
    render_with_remotion(
        image_path=image_path, audio_path=audio_path, output_path=str(output),
        width=int(canvas.width), height=int(canvas.height), duration=duration,
        cues=cues, plan=plan, timeout=int(options.get("timeout") or 1800),
    )
    report_progress(100, "Character video rendered")
    return output


def story_cues_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Whisper-transcribe uploaded audio; TG_TAG plans scenes from the cues."""
    audio_name = files.get("audio")
    if not audio_name:
        raise RuntimeError("story_cues requires an audio file")
    cues = transcribe_story_cues(str(job_dir / audio_name))
    output = job_dir / "story_cues.json"
    output.write_text(json.dumps({"cues": cues}), encoding="utf-8")
    report_progress(100, "Whisper cues ready")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec_path = Path(args.spec)
    job_dir = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    operation = spec["operation"]
    if operation == "render":
        output = render_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "subtitle":
        output = subtitle_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "burn_subtitle":
        output = burn_subtitle_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "upscale":
        output = upscale_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "edit":
        output = edit_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "enhance":
        output = enhance_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "join":
        output = join_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "story":
        output = story_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "character":
        output = character_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "story_cues":
        output = story_cues_job(job_dir, spec["files"], spec.get("options") or {})
    else:
        raise RuntimeError(f"Unsupported operation: {operation}")
    print(json.dumps({"output": output.name}))


if __name__ == "__main__":
    main()
