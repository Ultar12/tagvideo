"""FFmpeg command construction for photo-album slideshow videos."""

from __future__ import annotations

import math
import os
import random
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path


VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 24
SECONDS_PER_PHOTO = 5.0
TRANSITION_SECONDS = 1.2
VIDEO_CRF = 18
VIDEO_GAMMA = 1.0
VIDEO_CONTRAST = 1.0

# Keep the complete image visible, then vary transitions between consecutive images.
XFADE_TRANSITIONS = (
    "fade",
    "dissolve",
    "wipeleft",
    "wiperight",
    "slideleft",
    "slideright",
    "circleopen",
    "circleclose",
    "circlecrop",
    "rectcrop",
    "radial",
    "smoothleft",
    "smoothright",
    "smoothup",
    "smoothdown",
    "vertopen",
    "vertclose",
    "horzopen",
    "horzclose",
)


def _escape_filter_path(path: str | os.PathLike[str]) -> str:
    """Escape a path for use as a quoted FFmpeg filter option value."""
    escaped = os.fspath(path).replace("\\", "\\\\")
    for char in (":", ",", "'", "[", "]"):
        escaped = escaped.replace(char, "\\" + char)
    return escaped


_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_first_audible_start(stderr_text: str, *, total_duration: float | None = None) -> float:
    """Return where the first audible sound starts, from silencedetect output.

    ``silencedetect`` reports ``silence_end`` for each silent stretch. When the
    file opens with silence the first ``silence_end`` is the first audible
    sample; when sound starts immediately the first event is a ``silence_start``
    after speech, so the start is 0. Anything unusable falls back to 0 so the
    narration is never cut by accident.
    """
    events = list(_SILENCE_END_RE.finditer(stderr_text or ""))
    if not events:
        # No silence ended: either sound runs from t=0, or detection failed.
        # Either way the safe start is the beginning of the file.
        return 0.0
    # An opening silence_start: 0 paired with the first silence_end IS the
    # leading silence, so its end is the first audible sample. Speech at
    # t=0 produces a silence_start > 0 (after speech) as the first event,
    # which never reaches this branch because no silence_end precedes it.
    try:
        start = float(events[0].group(1))
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(start) or start <= 0:
        return 0.0
    if total_duration is not None and total_duration > 0:
        # Never trim away the whole narration.
        start = min(start, max(0.0, float(total_duration) - 0.5))
    return start


def detect_first_audible_start(media_path: str, *, total_duration: float | None = None) -> float:
    """Probe leading silence with FFmpeg and return the first audible start.

    This is the Bible start rule: the video must begin where the voice is
    actually heard, not after a fixed skip. Detection failures return 0.0 so
    rendering still proceeds from the beginning of the file.
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostdin", "-i", str(media_path),
                "-af", "silencedetect=noise=-50dB:d=0.05", "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=300, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    return parse_first_audible_start(result.stderr or "", total_duration=total_duration)


def build_photo_video_ffmpeg_command(
    image_paths: Sequence[str],
    output_path: str,
    music_path: str | None = None,
    *,
    transition_picker: Callable[[Sequence[str]], str] | None = None,
    loop_audio: bool = True,
    seconds_per_photo: float = SECONDS_PER_PHOTO,
    subtitle_path: str | os.PathLike[str] | None = None,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
) -> list[str]:
    """Build an FFmpeg command for an animated photo slideshow.

    Inputs are normalized before crossfading. Still images fit inside the output
    canvas, then receive a safe subtle zoom and light per-image effect without
    cropping the source. Audio loops for music; voiceover can be
    passed with ``loop_audio=False`` and a duration-matched slide length.
    Optional ASS subtitles are burned into the final video.
    """
    if not image_paths:
        raise ValueError("At least one image is required to make a video.")
    seconds_per_photo = float(seconds_per_photo)
    if not math.isfinite(seconds_per_photo) or seconds_per_photo <= TRANSITION_SECONDS:
        raise ValueError("Each photo must remain visible longer than the transition.")

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for image_path in image_paths:
        command.extend([
            "-framerate", str(VIDEO_FPS),
            "-loop", "1",
            "-t", f"{seconds_per_photo:.3f}",
            "-i", str(image_path),
        ])
    if music_path:
        # Input options and inputs must come before output-only options such as -map.
        if loop_audio:
            command.extend(["-stream_loop", "-1"])
        command.extend(["-i", str(music_path)])

    filter_parts: list[str] = []
    zoom_frames = max(int(round(seconds_per_photo * VIDEO_FPS)) - 1, 1)
    transition_sequence = list(XFADE_TRANSITIONS)
    random.Random(len(image_paths) * 7919 + int(seconds_per_photo * 100)).shuffle(transition_sequence)
    # Keep source colors stable; alternating tints/sharpening looked like a
    # flash between consecutive stills.
    effect_filters = ("null",)
    for index in range(len(image_paths)):
        effect_filter = effect_filters[index % len(effect_filters)]
        filter_parts.append(
            f"[{index}:v]"
            f"scale={int(width * 0.95)}:{int(height * 0.95)}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"eq=gamma={VIDEO_GAMMA}:contrast={VIDEO_CONTRAST},{effect_filter},"
            f"fps={VIDEO_FPS},setsar=1,format=yuv420p,"
            f"zoompan=z='min(1+0.04*on/{zoom_frames},1.04)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={width}x{height}:fps={VIDEO_FPS},"
            f"setsar=1,setpts=PTS-STARTPTS,fps={VIDEO_FPS},"
            f"settb=AVTB,format=yuv420p"
            f"[photo{index}]"
        )

    current_label = "photo0"
    for index in range(1, len(image_paths)):
        transition = (
            transition_picker(XFADE_TRANSITIONS)
            if transition_picker is not None
            else transition_sequence[(index - 1) % len(transition_sequence)]
        )
        if transition not in XFADE_TRANSITIONS:
            raise ValueError(f"Unsupported FFmpeg transition: {transition}")
        next_label = f"joined{index}"
        offset = (seconds_per_photo - TRANSITION_SECONDS) * index
        filter_parts.append(
            f"[{current_label}][photo{index}]"
            f"xfade=transition={transition}:duration={TRANSITION_SECONDS}:offset={offset:.3f}"
            f"[{next_label}]"
        )
        current_label = next_label

    if subtitle_path:
        escaped_path = _escape_filter_path(subtitle_path)
        filter_parts.append(f"[{current_label}]ass=filename='{escaped_path}'[captioned]")
        current_label = "captioned"

    # Keep every output option after all media inputs. In particular, -map must
    # not precede the optional voiceover/music -i.
    command.extend(["-filter_complex", ";".join(filter_parts), "-map", f"[{current_label}]"])
    if music_path:
        command.extend(["-map", f"{len(image_paths)}:a:0"])
        if not loop_audio:
            # Pad short narration, then let -shortest end with the slideshow.
            command.extend(["-af", "apad"])
        command.extend([
            "-shortest",
            "-c:a", "aac", "-b:a", "384k", "-ar", "48000",
        ])
    else:
        command.append("-an")

    command.extend([
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(VIDEO_CRF),
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-movflags", "+faststart",
        output_path,
    ])
    return command


# Default Bible output remains a compact streaming copy; Telegram can request
# the 4K profile for the downloadable Bible result.
BIBLE_STREAM_WIDTH = 1280
BIBLE_STREAM_HEIGHT = 720
BIBLE_VIDEO_BITRATE = "1500k"
BIBLE_VIDEO_MAXRATE = "1800k"
BIBLE_VIDEO_BUFSIZE = "3600k"
BIBLE_AUDIO_BITRATE = "128k"


BIBLE_XFADE_TRANSITIONS = (
    "fade",
    "fadeblack",
    "dissolve",
)
BIBLE_TRANSITION_SECONDS = 6.0
BIBLE_EFFECT_FILTERS = (
    "eq=saturation=1.03:contrast=1.02",
    "eq=saturation=0.96:contrast=1.03",
    "unsharp=5:5:0.25:5:5:0",
    "eq=brightness=0.012:saturation=1.02",
    "null",
)


def _capcut_layout_graph(
    layout: str,
    width: int,
    height: int,
    fps: int,
    render_frames: int,
    *,
    is_video: bool,
) -> str | None:
    """Build an opt-in CapCut composition graph; Bible keeps its legacy filters."""
    if layout not in {"inset_blur", "split_detail"}:
        return None
    half_width = max(2, (int(width) // 2) // 2 * 2)
    inset_width = max(2, int(width * 0.80) // 2 * 2)
    inset_height = max(2, int(height * 0.80) // 2 * 2)
    if layout == "inset_blur":
        graph = (
            f"[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},gblur=sigma=24:steps=2,eq=brightness=-0.08:saturation=0.82[bg];"
            f"[fgsrc]scale={inset_width}:{inset_height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={inset_width}:{inset_height}:(ow-iw)/2:(oh-ih)/2:color=black[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    else:
        graph = (
            f"[0:v]split=2[wholesrc][detailsrc];"
            f"[wholesrc]scale={half_width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={half_width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x101820[left];"
            f"[detailsrc]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={half_width}:{height}:(iw-ow)/2:(ih-oh)/2[right];"
            f"[left][right]hstack=inputs=2,setsar=1"
        )
    if is_video:
        graph += (
            f",fps={fps},settb=AVTB,setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop_duration={BIBLE_TRANSITION_SECONDS:.3f},format=yuv420p[v]"
        )
    else:
        graph += (
            f",fps={fps},zoompan=z='1+0.08*on/{max(1, render_frames - 1)}':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={render_frames}:"
            f"s={width}x{height}:fps={fps},setsar=1,format=yuv420p[v]"
        )
    return graph


_AI_LAYOUTS = {"full_bleed", "inset_blur", "split_detail"}
_AI_MOTIONS = {"push_in", "pull_out", "pan_left", "pan_right", "pan_up", "pan_down", "hold"}
_AI_GRADES = {"natural", "warm", "cool", "muted", "high_contrast"}
# Calm xfade family the LLM director may choose per beat (mirrors TG_TAG
# bible_storyboard.ALLOWED_TRANSITIONS). Default fallback cycle stays the
# gentle fade/fadeblack/dissolve trio in BIBLE_XFADE_TRANSITIONS.
_AI_TRANSITIONS = {
    "fade", "fadeblack", "dissolve",
    "fadewhite", "fadegrays", "squeezev", "squeezeh",
    "smoothleft", "smoothright", "smoothup", "smoothdown",
}


def _ai_director_graph(
    layout: str,
    motion: str,
    grade: str,
    width: int,
    height: int,
    fps: int,
    render_frames: int,
) -> str | None:
    """Create a deterministic graph using only renderer-owned allowlist values."""
    if (not isinstance(layout, str) or layout not in _AI_LAYOUTS or
            not isinstance(motion, str) or motion not in _AI_MOTIONS or
            not isinstance(grade, str) or grade not in _AI_GRADES):
        return None
    if layout == "full_bleed":
        graph = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height}[base]"
        )
    elif layout == "inset_blur":
        inset_width = max(2, int(width * 0.80) // 2 * 2)
        inset_height = max(2, int(height * 0.80) // 2 * 2)
        graph = (
            f"[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},gblur=sigma=24:steps=2,eq=brightness=-0.08:saturation=0.82[bg];"
            f"[fgsrc]scale={inset_width}:{inset_height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={inset_width}:{inset_height}:(ow-iw)/2:(oh-ih)/2:color=black[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
        )
    else:
        half_width = max(2, (int(width) // 2) // 2 * 2)
        graph = (
            f"[0:v]split=2[wholesrc][detailsrc];"
            f"[wholesrc]scale={half_width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={half_width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x101820[left];"
            f"[detailsrc]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={half_width}:{height}:(iw-ow)/2:(ih-oh)/2[right];"
            f"[left][right]hstack=inputs=2[base]"
        )

    grade_filter = {
        "natural": "eq=saturation=1.00:contrast=1.00",
        "warm": "colorbalance=rs=0.04:gs=0.01:bs=-0.03",
        "cool": "colorbalance=rs=-0.03:gs=0.01:bs=0.04",
        "muted": "eq=saturation=0.75:contrast=0.98",
        "high_contrast": "eq=saturation=1.08:contrast=1.15",
    }[grade]
    progress = f"min(on/{max(1, render_frames - 1)},1)"
    eased = f"(({progress})*({progress})*(3-2*({progress})))"
    zoom = "1" if motion == "hold" else (
        f"1+0.08*{progress}" if motion == "push_in" else f"1.08-0.08*{progress}"
    )
    x_expression = {
        "pan_left": f"(iw-iw/zoom)*(1-{eased})",
        "pan_right": f"(iw-iw/zoom)*{eased}",
    }.get(motion, "iw/2-(iw/zoom/2)")
    y_expression = {
        "pan_up": f"(ih-ih/zoom)*(1-{eased})",
        "pan_down": f"(ih-ih/zoom)*{eased}",
    }.get(motion, "ih/2-(ih/zoom/2)")
    graph += (
        f";[base]{grade_filter},fps={fps},zoompan=z='{zoom}':x='{x_expression}':"
        f"y='{y_expression}':d=1:s={width}x{height}:fps={fps},setsar=1,"
        f"settb=AVTB,setpts=PTS-STARTPTS,tpad=stop_mode=clone:"
        f"stop_duration={BIBLE_TRANSITION_SECONDS:.3f},format=yuv420p[v]"
    )
    return graph


def render_bible_video_chunked(
    segments: Sequence[tuple],
    output_path: str,
    voiceover_path: str,
    background_music_path: str,
    *,
    duration_seconds: float,
    subtitle_path: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
    music_volume: float = 1.08,
    voice_volume: float = 1.0,
    music_tail_seconds: float = 3.0,
    width: int = BIBLE_STREAM_WIDTH,
    height: int = BIBLE_STREAM_HEIGHT,
    fps: int = 24,
    progress_callback: Callable[[int, str], None] | None = None,
    voiceover_start_seconds: float = 0.0,
    music_trim_start_seconds: float = 0.0,
    capcut_layouts: bool = False,
    ai_director: bool = False,
) -> None:
    """Render Bible visuals in bounded-memory chunks instead of one huge xfade graph.

    ``voiceover_start_seconds`` is where the first audible voice begins in
    the source narration. The voiceover (and its subtitle timeline) is
    shifted by that amount so the finished video starts at the first sound
    instead of sitting through leading silence; music still starts at 0.
    """
    if not segments:
        raise ValueError("At least one Bible visual segment is required.")
    duration_seconds = float(duration_seconds)
    music_tail_seconds = float(music_tail_seconds)
    if duration_seconds <= 0 or not 1 <= fps <= 60:
        raise ValueError("Invalid Bible duration or frame rate.")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    def run(command: list[str]) -> None:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-3000:] or "FFmpeg failed")

    rendered: list[Path] = []
    rendered_lengths: list[float] = []
    total_segments = len(segments)
    for index, segment in enumerate(segments):
        source, start, length, is_video = segment[:4]
        layout = str(segment[4]) if capcut_layouts and len(segment) > 4 else "full_bleed"
        scene_direction = (
            segment[4] if ai_director and not capcut_layouts and len(segment) > 4
            and isinstance(segment[4], dict) else None
        )
        clip = work / f"bible_segment_{index:04d}.mp4"
        length = max(0.05, float(length))
        render_length = length + BIBLE_TRANSITION_SECONDS
        render_frames = max(1, round(render_length * fps))
        layout_graph = _capcut_layout_graph(
            layout, width, height, fps, render_frames, is_video=bool(is_video)
        ) if capcut_layouts else None
        if layout_graph:
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            ]
            if is_video:
                command.extend(["-ss", f"{max(0.0, float(start)):.6f}", "-t", f"{render_length:.6f}"])
            command.extend([
                "-i", source, "-filter_complex", layout_graph, "-map", "[v]",
            ])
            if not is_video:
                command.extend(["-frames:v", str(render_frames)])
            command.extend([
                "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "22", "-threads", "0",
                "-pix_fmt", "yuv420p", "-r", str(fps), str(clip),
            ])
            run(command)
            rendered.append(clip)
            rendered_lengths.append(length)
            if progress_callback:
                progress_callback(round((index + 1) / total_segments * 55), "Rendering CapCut storyboard layouts")
            continue
        ai_graph = None
        if scene_direction:
            ai_graph = _ai_director_graph(
                scene_direction.get("layout"), scene_direction.get("motion"),
                scene_direction.get("grade"), width, height, fps, render_frames,
            )
        if ai_graph:
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
            if is_video:
                command.extend(["-ss", f"{max(0.0, float(start)):.6f}", "-t", f"{render_length:.6f}"])
            else:
                command.extend(["-loop", "1", "-framerate", str(fps), "-t", f"{render_length:.6f}"])
            command.extend(["-i", source, "-filter_complex", ai_graph, "-map", "[v]"])
            if not is_video:
                command.extend(["-frames:v", str(render_frames)])
            command.extend([
                "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "22", "-threads", "0",
                "-pix_fmt", "yuv420p", "-r", str(fps), str(clip),
            ])
            run(command)
            rendered.append(clip)
            rendered_lengths.append(length)
            if progress_callback:
                progress_callback(round((index + 1) / total_segments * 55), "Rendering AI-directed scenes")
            continue
        if is_video:
            # Give video segments the same motion tail as stills so a short
            # narration cue cannot force FFmpeg to shorten the next dissolve.
            effect_filter = BIBLE_EFFECT_FILTERS[index % len(BIBLE_EFFECT_FILTERS)]
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", f"{max(0.0, float(start)):.6f}", "-t", f"{render_length:.6f}",
                "-i", source,
                "-vf", (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop={width}:{height},{effect_filter},fps={fps},settb=AVTB,setpts=PTS-STARTPTS,"
                    f"tpad=stop_mode=clone:stop_duration={BIBLE_TRANSITION_SECONDS:.3f},format=yuv420p"
                ),
                "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "22", "-threads", "0",
                "-pix_fmt", "yuv420p", "-r", str(fps), str(clip),
            ]
        else:
            # Render a moving tail beyond the semantic hold. The tail is used
            # during the crossfade so the zoom continues while the next image
            # enters instead of freezing on the last frame.
            motion = index % 8
            progress = f"min(on/{max(1, render_frames - 1)},1)"
            # Smoothstep easing removes the linear-motion jerk at the start
            # and end of each Ken Burns move.
            eased_progress = f"(({progress})*({progress})*(3-2*({progress})))"
            # Every still gets a continuous pan as well as the 100%->120%
            # zoom. There are no centered/static cases: cycle through
            # diagonals, horizontal pans, and vertical pans for variety.
            pan_expressions = (
                (f"(iw-iw/zoom)*{eased_progress}", f"(ih-ih/zoom)*{eased_progress}"),
                (f"(iw-iw/zoom)*(1-{eased_progress})", f"(ih-ih/zoom)*{eased_progress}"),
                (f"(iw-iw/zoom)*{eased_progress}", f"(ih-ih/zoom)*(1-{eased_progress})"),
                (f"(iw-iw/zoom)*(1-{eased_progress})", f"(ih-ih/zoom)*(1-{eased_progress})"),
                (f"(iw-iw/zoom)*{eased_progress}", "ih/2-(ih/zoom/2)"),
                (f"(iw-iw/zoom)*(1-{eased_progress})", "ih/2-(ih/zoom/2)"),
                ("iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*{eased_progress}"),
                ("iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*(1-{eased_progress})"),
            )
            x_expression, y_expression = pan_expressions[motion]
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", source,
                "-vf", (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop={width}:{height},{BIBLE_EFFECT_FILTERS[index % len(BIBLE_EFFECT_FILTERS)]},"
                    f"zoompan=z='1+0.20*on/{max(1, render_frames - 1)}':"
                    f"x='{x_expression}':y='{y_expression}':d={render_frames}:"
                    f"s={width}x{height}:fps={fps},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p"
                ),
                "-frames:v", str(render_frames),
                "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "22", "-threads", "0",
                "-pix_fmt", "yuv420p", "-r", str(fps), str(clip),
            ]
        run(command)
        rendered.append(clip)
        rendered_lengths.append(length)
        if progress_callback:
            progress_callback(round((index + 1) / total_segments * 55), "Rendering visual segments")

    # Merge adjacent clips as a balanced tree. The old left-fold joined the
    # accumulated movie with one new clip at every step, re-encoding the full
    # movie repeatedly (quadratic work). A balanced tree keeps each frame in
    # only O(log N) encodes while preserving a crossfade at every boundary.
    # The first visual must remain fully visible until its narration cue ends;
    # the transition starts immediately at that boundary instead of beginning
    # early and eating into the cue's display time.
    current = [(path, length, index) for index, (path, length) in enumerate(zip(rendered, rendered_lengths))]
    completed_merges = 0
    round_index = 0
    while len(current) > 1:
        next_round: list[tuple[Path, float]] = []
        for pair_index in range(0, len(current), 2):
            if pair_index + 1 >= len(current):
                next_round.append(current[pair_index])
                continue
            first_path, first_duration, first_scene = current[pair_index]
            second_path, second_duration, second_scene = current[pair_index + 1]
            # The first input is padded before xfade, so the transition can
            # use the full available visual window instead of being limited
            # to half of each clip. This gives the calm, slow Bible dissolve
            # while still starting at the narration boundary.
            # Keep the first still fully readable for its complete hold, then
            # use a slow overlap while both stills continue their zoom motion.
            # Every boundary uses the full calm Bible dissolve. Each source
            # has a rendered tail, so a short narration cue never shortens it.
            transition_duration = BIBLE_TRANSITION_SECONDS
            incoming_direction = (
                segments[second_scene][4]
                if ai_director and not capcut_layouts and len(segments[second_scene]) > 4
                and isinstance(segments[second_scene][4], dict) else None
            )
            selected_transition = incoming_direction.get("transition") if incoming_direction else None
            transition = (
                selected_transition if isinstance(selected_transition, str) and selected_transition in _AI_TRANSITIONS else
                BIBLE_XFADE_TRANSITIONS[completed_merges % len(BIBLE_XFADE_TRANSITIONS)]
            )
            joined = work / f"bible_joined_r{round_index:02d}_{pair_index // 2:04d}.mp4"
            run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(first_path), "-i", str(second_path),
                "-filter_complex", (
                    f"[0:v]tpad=stop_mode=clone:stop_duration={transition_duration:.3f}[first];"
                    f"[first][1:v]xfade=transition={transition}:duration={transition_duration:.3f}:"
                    f"offset={first_duration:.3f},"
                    f"fps={fps},settb=AVTB,format=yuv420p[v]"
                ),
                "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "22", "-threads", "0",
                "-pix_fmt", "yuv420p", "-r", str(fps), str(joined),
            ])
            first_path.unlink(missing_ok=True)
            second_path.unlink(missing_ok=True)
            # The transition begins at the exact end of the first timeline
            # and occupies the start of the second timeline, so no narration
            # time is removed by the visual join.
            merged_duration = first_duration + second_duration
            next_round.append((joined, merged_duration, first_scene))
            completed_merges += 1
            if progress_callback:
                progress_callback(
                    55 + round(completed_merges / max(1, len(rendered) - 1) * 20),
                    "Joining visual segments",
                )
        current = next_round
        round_index += 1

    silent, _, _ = current[0]
    video_bitrate = "20M" if width >= 3840 or height >= 2160 else BIBLE_VIDEO_BITRATE
    video_maxrate = "24M" if width >= 3840 or height >= 2160 else BIBLE_VIDEO_MAXRATE
    video_bufsize = "48M" if width >= 3840 or height >= 2160 else BIBLE_VIDEO_BUFSIZE

    escaped_subtitle = _escape_filter_path(subtitle_path)
    total = duration_seconds + music_tail_seconds
    # Preserve the complete voiceover timeline. The music source may have a
    # silent lead-in; remove only that source silence, then restart music at 0.
    voice_start = max(0.0, float(voiceover_start_seconds or 0.0))
    if voice_start >= duration_seconds:
        voice_start = 0.0
    music_trim_start = max(0.0, float(music_trim_start_seconds or 0.0))
    if music_trim_start >= total:
        music_trim_start = 0.0
    voice_trim = f"atrim=start={voice_start:.6f}," if voice_start > 0 else ""
    voice_delay = f"adelay={int(round(voice_start * 1000))}:all=1," if voice_start > 0 else ""
    music_trim = f"atrim=start={music_trim_start:.6f},asetpts=PTS-STARTPTS," if music_trim_start > 0 else ""
    audio_graph = (
        # Do not use aresample=async here: async compensation inserts silence
        # for timestamp gaps in voice notes, which becomes an artificial pause
        # in the Bible narration. Rebuild a continuous sample timeline instead.
        "[1:a:0]aresample=48000:first_pts=0,"
        "aformat=sample_fmts=fltp:channel_layouts=stereo,"
        "asetpts=N/SR/TB,"
        f"{voice_trim}volume={voice_volume:.4f},atrim=duration={duration_seconds:.6f},"
        f"{voice_delay}asetpts=PTS-STARTPTS[voice];"
        "[2:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"{music_trim}volume={music_volume:.4f},atrim=duration={total:.6f},"
        f"afade=t=out:st={duration_seconds:.6f}:d={music_tail_seconds:.6f}[music];"
        "[voice][music]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )
    if progress_callback:
        progress_callback(80, "Mixing narration and background music")
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(silent), "-i", voiceover_path, "-stream_loop", "-1", "-i", background_music_path,
        "-filter_complex", f"[0:v]tpad=stop_mode=clone:stop_duration={music_tail_seconds:.6f},ass=filename='{escaped_subtitle}'[vout];{audio_graph}",
        "-map", "[vout]", "-map", "[aout]", "-t", f"{total:.6f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "0", "-pix_fmt", "yuv420p",
        "-b:v", video_bitrate, "-maxrate", video_maxrate, "-bufsize", video_bufsize,
        "-r", str(fps), "-c:a", "aac", "-b:a", BIBLE_AUDIO_BITRATE, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", output_path,
    ])
    silent.unlink(missing_ok=True)
    if progress_callback:
        progress_callback(100, "Render complete")


def build_bible_photo_video_ffmpeg_command(
    image_paths: Sequence[str],
    output_path: str,
    voiceover_path: str,
    background_music_path: str,
    *,
    duration_seconds: float,
    subtitle_path: str | os.PathLike[str],
    transition_picker: Callable[[Sequence[str]], str] | None = None,
    transition_seconds: float = 10.0,
    music_volume: float = 1.08,
    voice_volume: float = 1.0,
    music_tail_seconds: float = 3.0,
    image_interval_seconds: float = 18.0,
    width: int = BIBLE_STREAM_WIDTH,
    height: int = BIBLE_STREAM_HEIGHT,
    fps: int = 24,
    voiceover_start_seconds: float = 0.0,
) -> list[str]:
    """Build a calm long-form slideshow with narration, ducked music and captions.

    ``voiceover_start_seconds`` shifts the narration so playback begins at
    its first audible sound (see ``render_bible_video_chunked``).
    """
    if not image_paths:
        raise ValueError("At least one image is required for a Bible video.")
    duration_seconds = float(duration_seconds)
    transition_seconds = float(transition_seconds)
    music_volume = float(music_volume)
    voice_volume = float(voice_volume)
    music_tail_seconds = float(music_tail_seconds)
    image_interval_seconds = float(image_interval_seconds)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Voiceover duration must be greater than zero.")
    if not math.isfinite(transition_seconds) or transition_seconds <= 0:
        raise ValueError("Transition duration must be greater than zero.")
    if not math.isfinite(image_interval_seconds) or image_interval_seconds <= 0:
        raise ValueError("Image interval must be greater than zero.")
    if not 0.0 <= music_volume <= 1.2 or not 0.1 <= voice_volume <= 2.0:
        raise ValueError("Audio levels are outside the supported range.")
    if not 0.0 <= music_tail_seconds <= 30.0:
        raise ValueError("Music tail must be between 0 and 30 seconds.")
    if width < 2 or height < 2 or not 1 <= fps <= 60:
        raise ValueError("Invalid output dimensions or frame rate.")

    if len(image_paths) < 2:
        raise ValueError("At least two images are required for Bible crossfades.")
    transition_seconds = min(transition_seconds, duration_seconds * 0.4)
    available_duration = max(duration_seconds - transition_seconds, 0.01)
    segment_count = max(
        len(image_paths),
        math.ceil(available_duration / image_interval_seconds),
    )
    # Keep every supplied image. When a short narration contains many images,
    # reduce the crossfade duration so each image still gets a valid segment
    # instead of dropping images or failing the render.
    image_step_budget = duration_seconds / (segment_count + 1)
    transition_seconds = min(transition_seconds, max(image_step_budget * 0.45, 0.01))
    image_step_seconds = (duration_seconds - transition_seconds) / segment_count
    # Never create a visual source shorter than five seconds. The final output
    # is still bounded by the voiceover duration, while normal-length Bible
    # narrations show every image for the full minimum hold.
    seconds_per_photo = max(5.0, image_step_seconds + transition_seconds)
    render_image_paths = [image_paths[index % len(image_paths)] for index in range(segment_count)]

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for image_path in render_image_paths:
        command.extend([
            "-loop", "1", "-framerate", str(fps),
            "-t", f"{seconds_per_photo:.6f}", "-i", str(image_path),
        ])
    command.extend(["-i", str(voiceover_path), "-stream_loop", "-1", "-i", str(background_music_path)])

    total_frames = max(1, round(seconds_per_photo * fps))
    zoom_frames = max(1, round(min(18.0, seconds_per_photo) * fps))
    filters: list[str] = []
    for index in range(len(render_image_paths)):
        motion = index % 4
        effect_filter = BIBLE_EFFECT_FILTERS[index % len(BIBLE_EFFECT_FILTERS)]
        progress = f"min(on/{total_frames},1)"
        x_expr = (
            f"(iw-iw/zoom)*{progress}" if motion == 0 else
            f"(iw-iw/zoom)*(1-{progress})" if motion == 1 else
            "iw/2-(iw/zoom/2)"
        )
        y_expr = (
            f"(ih-ih/zoom)*{progress}" if motion == 2 else
            f"(ih-ih/zoom)*(1-{progress})" if motion == 3 else
            "ih/2-(ih/zoom/2)"
        )
        filters.append(
            # Normalize the still to the exact output canvas first. The zoom
            # must happen only after this step; the old 97% scale plus padding
            # made the opening frame start at the wrong apparent size.
            f"[{index}:v]scale={width}:{height}:"
            f"force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},"
            f"fps={fps},setsar=1,format=yuv420p,{effect_filter},"
            f"zoompan=z='1+0.20*on/{max(1, zoom_frames - 1)}':"
            f"x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={fps},"
            f"setpts=PTS-STARTPTS,fps={fps},settb=AVTB,format=yuv420p,fps={fps},settb=AVTB[v{index}]"
        )

    current = "v0"
    # Shuffle the full safe transition pool for varied but deterministic output.
    transition_order = list(BIBLE_XFADE_TRANSITIONS)
    random.Random(len(image_paths) * 3571 + round(duration_seconds)).shuffle(transition_order)
    for index in range(1, len(render_image_paths)):
        transition = (
            transition_picker(BIBLE_XFADE_TRANSITIONS)
            if transition_picker is not None
            else transition_order[(index - 1) % len(transition_order)]
        )
        if transition not in BIBLE_XFADE_TRANSITIONS:
            raise ValueError(f"Unsupported calm transition: {transition}")
        next_label = f"joined{index}"
        offset = (seconds_per_photo - transition_seconds) * index
        filters.append(
            f"[{current}][v{index}]xfade=transition={transition}:"
            f"duration={transition_seconds:.6f}:offset={offset:.6f}[{next_label}]"
        )
        current = next_label

    subtitle_filter_path = _escape_filter_path(subtitle_path)
    filters.append(f"[{current}]ass=filename='{subtitle_filter_path}'[captioned]")
    # Audio inputs follow the expanded image list, not the original list.
    # Long narrations repeat supplied images to fill the full duration.
    voice_index = len(render_image_paths)
    music_index = voice_index + 1
    filters.extend([
        f"[{voice_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"acompressor=threshold=0.08:ratio=2.5:attack=15:release=400:makeup=2,"
        f"{(f'atrim=start={float(voiceover_start_seconds):.6f},' if float(voiceover_start_seconds or 0) > 0 else '')}"
        f"volume={voice_volume:.4f},"
        f"atrim=duration={duration_seconds:.6f}[voiceclean]",
        "[voiceclean]anull[voicemix]",
        f"[{music_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume={music_volume:.4f},atrim=duration={duration_seconds + music_tail_seconds:.6f},"
        f"afade=t=out:st={duration_seconds:.6f}:d={music_tail_seconds:.6f}[music]",
        "[voicemix][music]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
        "alimiter=limit=0.95[aout]",
    ])
    command.extend([
        # Keep filter work serial because every supplied image remains in the
        # single continuous xfade graph.
        "-filter_complex_threads", "1",
        "-filter_complex", ";".join(filters), "-map", "[captioned]", "-map", "[aout]",
        "-t", f"{duration_seconds + music_tail_seconds:.6f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "0", "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-b:v", BIBLE_VIDEO_BITRATE, "-maxrate", BIBLE_VIDEO_MAXRATE,
        "-bufsize", BIBLE_VIDEO_BUFSIZE, "-r", str(fps), "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", BIBLE_AUDIO_BITRATE, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", output_path,
    ])
    return command


def build_bible_video_montage_ffmpeg_command(
    segments: Sequence[tuple[str, float, float, bool]],
    output_path: str,
    voiceover_path: str,
    background_music_path: str,
    *,
    duration_seconds: float,
    subtitle_path: str | os.PathLike[str],
    transition_seconds: float = 20.0,
    music_volume: float = 1.08,
    voice_volume: float = 1.0,
    music_tail_seconds: float = 3.0,
    width: int = BIBLE_STREAM_WIDTH,
    height: int = BIBLE_STREAM_HEIGHT,
    fps: int = 24,
    voiceover_start_seconds: float = 0.0,
) -> list[str]:
    """Build a Bible montage from randomized video/photo segments.

    Each segment is independently normalized to the 16:9 YouTube canvas. Video
    segments use ``(path, start, length, True)`` and photo segments use the same
    tuple with ``False``; portrait sources are padded rather than cropped.
    """
    if not segments:
        raise ValueError("At least one visual segment is required for a Bible video.")
    duration_seconds = float(duration_seconds)
    transition_seconds = float(transition_seconds)
    if duration_seconds <= 0 or width < 2 or height < 2 or not 1 <= fps <= 60:
        raise ValueError("Invalid Bible montage duration or output settings.")
    if not math.isfinite(transition_seconds) or transition_seconds <= 0:
        raise ValueError("Transition duration must be greater than zero.")
    if not 0.0 <= float(music_volume) <= 1.2 or not 0.1 <= float(voice_volume) <= 2.0:
        raise ValueError("Audio levels are outside the supported range.")
    if not 0.0 <= float(music_tail_seconds) <= 30.0:
        raise ValueError("Music tail must be between 0 and 30 seconds.")

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for path, start, length, is_video in segments:
        if is_video:
            command.extend(["-ss", f"{max(0.0, float(start)):.6f}", "-t", f"{float(length):.6f}", "-i", path])
        else:
            command.extend(["-loop", "1", "-framerate", str(fps), "-t", f"{float(length):.6f}", "-i", path])
    voice_index = len(segments)
    music_index = voice_index + 1
    command.extend(["-i", voiceover_path, "-stream_loop", "-1", "-i", background_music_path])

    filters: list[str] = []
    segment_lengths = [max(0.05, float(length)) for _, _, length, _ in segments]
    for index, (_, _, length, is_video) in enumerate(segments):
        label = f"seg{index}"
        base = (
            f"[{index}:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},"
            f"fps={fps},setsar=1,setpts=PTS-STARTPTS,format=yuv420p,fps={fps},settb=AVTB"
        )
        if is_video:
            # Fill the 16:9 canvas at native scale and crop only excess edges.
            # Do not shrink the source into a padded mini-video or apply a
            # second zoom that hides the beginning and ending of the clip.
            effect_filter = BIBLE_EFFECT_FILTERS[index % len(BIBLE_EFFECT_FILTERS)]
            video_filter = f"{base},{effect_filter},setpts=PTS-STARTPTS,fps={fps},settb=AVTB"
        else:
            # Restore the slow Ken Burns motion for still Bible visuals.
            zoom_frames = max(1, round(float(length) * fps))
            video_filter = (
                f"{base},{BIBLE_EFFECT_FILTERS[index % len(BIBLE_EFFECT_FILTERS)]},"
                f"zoompan=z='1+0.20*on/{max(1, zoom_frames - 1)}':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d=1:s={width}x{height}:fps={fps},setpts=PTS-STARTPTS,fps={fps},settb=AVTB"
            )
        filters.append(f"{video_filter}[{label}]")
    # Use long, calm crossfades instead of concat's hard cuts. The duration is
    # capped per pair so a short final segment remains valid.
    transition_order = list(BIBLE_XFADE_TRANSITIONS)
    random.Random(len(segments) * 3571 + round(duration_seconds)).shuffle(transition_order)
    current = "seg0"
    running_duration = segment_lengths[0]
    for index in range(1, len(segments)):
        transition = transition_order[(index - 1) % len(transition_order)]
        fade_duration = min(
            transition_seconds,
            segment_lengths[index - 1] * 0.45,
            segment_lengths[index] * 0.45,
        )
        fade_duration = max(0.05, fade_duration)
        next_label = f"joined{index}"
        offset = max(0.0, running_duration - fade_duration)
        filters.append(
            f"[{current}][seg{index}]xfade=transition={transition}:"
            f"duration={fade_duration:.6f}:offset={offset:.6f}[{next_label}]"
        )
        current = next_label
        running_duration = running_duration + segment_lengths[index] - fade_duration
    filters.append(f"[{current}]setpts=PTS-STARTPTS[montage]")
    subtitle_filter_path = _escape_filter_path(subtitle_path)
    filters.append(f"[montage]ass=filename='{subtitle_filter_path}'[captioned]")
    filters.extend([
        f"[{voice_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"acompressor=threshold=0.08:ratio=2.5:attack=15:release=400:makeup=2,"
        f"{(f'atrim=start={float(voiceover_start_seconds):.6f},' if float(voiceover_start_seconds or 0) > 0 else '')}volume={float(voice_volume):.4f},atrim=duration={duration_seconds:.6f}[voiceclean]",
        "[voiceclean]anull[voicemix]",
        f"[{music_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume={float(music_volume):.4f},atrim=duration={duration_seconds + float(music_tail_seconds):.6f},"
        f"afade=t=out:st={duration_seconds:.6f}:d={float(music_tail_seconds):.6f}[music]",
        "[voicemix][music]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
        "alimiter=limit=0.95[aout]",
    ])
    command.extend([
        "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
        "-map", "[captioned]", "-map", "[aout]", "-t", f"{duration_seconds + float(music_tail_seconds):.6f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "0",
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-b:v", BIBLE_VIDEO_BITRATE,
        "-maxrate", BIBLE_VIDEO_MAXRATE, "-bufsize", BIBLE_VIDEO_BUFSIZE, "-r", str(fps),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", BIBLE_AUDIO_BITRATE, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", output_path,
    ])
    return command
