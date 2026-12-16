"""FFmpeg command construction for photo-album slideshow videos."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Callable, Sequence


VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 24
SECONDS_PER_PHOTO = 5.0
TRANSITION_SECONDS = 1.2
VIDEO_CRF = 18
VIDEO_GAMMA = 1.12
VIDEO_CONTRAST = 1.05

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
    effect_filters = (
        "null",
        "colorbalance=rs=0.04:gs=0.02:bs=-0.02",
        "colorbalance=rs=-0.02:gs=0.01:bs=0.05",
        "unsharp=5:5:0.22:5:5:0",
    )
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
