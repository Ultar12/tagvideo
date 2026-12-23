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


BIBLE_XFADE_TRANSITIONS = (
    "fade", "dissolve", "smoothleft", "smoothright", "smoothup", "smoothdown",
)
BIBLE_XFADE_BATCH_SIZE = 8


def build_bible_photo_video_ffmpeg_command(
    image_paths: Sequence[str],
    output_path: str,
    voiceover_path: str,
    background_music_path: str,
    *,
    duration_seconds: float,
    subtitle_path: str | os.PathLike[str],
    transition_picker: Callable[[Sequence[str]], str] | None = None,
    transition_seconds: float = 2.5,
    music_volume: float = 0.06,
    voice_volume: float = 1.0,
    image_interval_seconds: float = 18.0,
    width: int = 3840,
    height: int = 2160,
    fps: int = 24,
) -> list[str]:
    """Build a calm long-form slideshow with narration, ducked music and captions."""
    if not image_paths:
        raise ValueError("At least one image is required for a Bible video.")
    duration_seconds = float(duration_seconds)
    transition_seconds = float(transition_seconds)
    music_volume = float(music_volume)
    voice_volume = float(voice_volume)
    image_interval_seconds = float(image_interval_seconds)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Voiceover duration must be greater than zero.")
    if not math.isfinite(transition_seconds) or transition_seconds <= 0:
        raise ValueError("Transition duration must be greater than zero.")
    if not math.isfinite(image_interval_seconds) or image_interval_seconds <= 0:
        raise ValueError("Image interval must be greater than zero.")
    if not 0.0 <= music_volume <= 1.0 or not 0.1 <= voice_volume <= 2.0:
        raise ValueError("Audio levels are outside the supported range.")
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
    seconds_per_photo = image_step_seconds + transition_seconds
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
            f"[{index}:v]scale={int(width * 0.97)}:{int(height * 0.97)}:"
            f"force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps={fps},setsar=1,format=yuv420p,"
            f"zoompan=z='min(1+0.05*on/{zoom_frames},1.05)':"
            f"x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={fps},"
            f"setpts=PTS-STARTPTS,fps={fps},settb=AVTB,format=yuv420p[v{index}]"
        )

    transition_order = list(BIBLE_XFADE_TRANSITIONS)
    random.Random(len(image_paths) * 3571 + round(duration_seconds)).shuffle(transition_order)
    batch_outputs: list[str] = []
    for batch_start in range(0, len(render_image_paths), BIBLE_XFADE_BATCH_SIZE):
        batch_end = min(batch_start + BIBLE_XFADE_BATCH_SIZE, len(render_image_paths))
        current = f"v{batch_start}"
        for index in range(batch_start + 1, batch_end):
            transition_index = index - 1
            transition = (
                transition_picker(BIBLE_XFADE_TRANSITIONS)
                if transition_picker is not None
                else transition_order[transition_index % len(transition_order)]
            )
            if transition not in BIBLE_XFADE_TRANSITIONS:
                raise ValueError(f"Unsupported calm transition: {transition}")
            next_label = f"joined{index}"
            local_index = index - batch_start
            offset = (seconds_per_photo - transition_seconds) * local_index
            filters.append(
                f"[{current}][v{index}]xfade=transition={transition}:"
                f"duration={transition_seconds:.6f}:offset={offset:.6f}[{next_label}]"
            )
            current = next_label
        batch_outputs.append(current)

    if len(batch_outputs) > 1:
        concat_inputs = "".join(f"[{label}]" for label in batch_outputs)
        filters.append(
            f"{concat_inputs}concat=n={len(batch_outputs)}:v=1:a=0[slideshow]"
        )
        current = "slideshow"
    else:
        current = batch_outputs[0]

    subtitle_filter_path = _escape_filter_path(subtitle_path)
    filters.append(f"[{current}]ass=filename='{subtitle_filter_path}'[captioned]")
    voice_index = len(image_paths)
    music_index = voice_index + 1
    filters.extend([
        f"[{voice_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"acompressor=threshold=0.08:ratio=2.5:attack=15:release=400:makeup=2,"
        f"volume={voice_volume:.4f},"
        f"atrim=duration={duration_seconds:.6f}[voiceclean]",
        "[voiceclean]asplit=2[voicemix][voicesidechain]",
        f"[{music_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume={music_volume:.4f},atrim=duration={duration_seconds:.6f}[music]",
        "[music][voicesidechain]sidechaincompress=threshold=0.025:ratio=10:attack=80:release=1200:makeup=1[ducked]",
        "[voicemix][ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
        "alimiter=limit=0.95[aout]",
    ])
    command.extend([
        # Limit parallel filter work and cap each xfade chain. Large Bible
        # albums are concatenated from small transition batches so FFmpeg does
        # not have to maintain one enormous sequential xfade graph.
        "-filter_complex_threads", "1",
        "-filter_complex", ";".join(filters), "-map", "[captioned]", "-map", "[aout]",
        "-t", f"{duration_seconds:.6f}", "-shortest",
        "-c:v", "libx264", "-threads", "2", "-preset", "medium", "-crf", "20", "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-r", str(fps), "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", output_path,
    ])
    return command
