"""Two-mode FFmpeg stitcher for action and documentary-style video joins."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


STORY_PATTERN = [
    ("fade", 0.04),       # Sharp visual cut with a smooth audio bridge.
    ("fade", 0.04),       # Sharp visual cut with a smooth audio bridge.
    ("dissolve", 1.0),    # Classic cross-dissolve.
    ("fadeblack", 1.0),   # Dramatic dip-to-black chapter beat.
]


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _concat_fallback(clip_paths: list[Path], output_path: Path, keep_audio: bool) -> None:
    """Join already-normalized clips when a complex xfade graph is rejected."""
    concat_file = output_path.with_suffix(".fallback.concat.txt")
    concat_file.write_text(
        "\n".join(f"file '{path.resolve()}'" for path in clip_paths) + "\n",
        encoding="utf-8",
    )
    try:
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        ]
        if keep_audio:
            command += ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"]
        else:
            command += ["-an"]
        command += ["-movflags", "+faststart", str(output_path)]
        _run(command)
    finally:
        concat_file.unlink(missing_ok=True)


def _probe_clip(path: str | Path) -> tuple[int, int, float, bool]:
    """Return (width, height, duration_seconds, has_audio)."""
    source = str(path)
    video = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", source,
        ], capture_output=True, text=True, check=True,
    ).stdout.strip().split("x")
    duration = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", source,
        ], capture_output=True, text=True, check=True,
    ).stdout.strip()
    audio = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", source,
        ], capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(video[0]), int(video[1]), float(duration), bool(audio)


def _blend_batch(
    clip_paths: list[Path],
    durations: list[float],
    output_path: Path,
    mode: str,
    trans_dur: float,
    keep_audio: bool,
    start_index: int = 0,
) -> float:
    """Blend a bounded batch and return its resulting duration."""
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_path)
        return durations[0]

    inputs: list[str] = []
    for path in clip_paths:
        inputs.extend(["-i", str(path)])

    filters: list[str] = []
    prev_v, prev_a = "0:v", "0:a"
    running_dur = durations[0]

    for index in range(1, len(clip_paths)):
        max_safe = min(running_dur - 0.25, durations[index] - 0.25)
        overlap_dur = round(min(trans_dur, max_safe), 4)
        if overlap_dur <= 0:
            raise ValueError("Each clip must be longer than 0.25 seconds.")

        if mode == "story":
            transition, scale = STORY_PATTERN[(start_index + index - 1) % len(STORY_PATTERN)]
            visual_dur = scale * overlap_dur if scale == 1.0 else scale
            visual_dur = round(min(visual_dur, overlap_dur), 4)
        else:
            transition = "fade"
            visual_dur = round(min(0.04, overlap_dur), 4)

        offset = round(running_dur - overlap_dur, 4)
        out_v = "vout" if index == len(clip_paths) - 1 else f"v{index}"
        filters.append(
            f"[{prev_v}][{index}:v]xfade=transition={transition}:duration={visual_dur}:offset={offset}[{out_v}]"
        )

        if keep_audio:
            out_a = "aout" if index == len(clip_paths) - 1 else f"a{index}"
            filters.append(
                f"[{prev_a}][{index}:a]acrossfade=d={overlap_dur}:c1=tri:c2=tri[{out_a}]"
            )
            prev_a = out_a

        prev_v = out_v
        running_dur = offset + durations[index]

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters), "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    if keep_audio:
        command += ["-map", "[aout]", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    command += ["-movflags", "+faststart", str(output_path)]
    try:
        _run(command)
    except RuntimeError:
        # Some source combinations still make FFmpeg reject the transition
        # graph despite normalized streams. A clean hard-cut fallback keeps
        # the job usable and lets the subtitle pass run.
        output_path.unlink(missing_ok=True)
        _concat_fallback(clip_paths, output_path, keep_audio)
    return running_dur


def stitch_clips_join(
    clip_paths: list[str | Path],
    output_video: str | Path,
    *,
    mode: str = "action",
    trans_dur: float = 0.60,
    fps: int = 30,
    voiceover_path: str | Path | None = None,
    mute_audio: bool = False,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """Join clips in action or story mode at the requested output dimensions."""
    if len(clip_paths) < 2:
        raise ValueError("Send at least 2 video clips to join.")
    if not 0.05 <= trans_dur <= 2:
        raise ValueError("Transition duration must be between 0.05 and 2 seconds.")
    if fps < 1 or fps > 120:
        raise ValueError("FPS must be between 1 and 120.")

    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    active_mode = "story" if str(mode).strip().lower() == "story" else "action"
    voiceover = Path(voiceover_path) if voiceover_path else None
    work_dir = Path(tempfile.mkdtemp(prefix=f"join_{active_mode}_", dir=str(output.parent)))

    try:
        source_w, source_h, _, _ = _probe_clip(clip_paths[0])
        target_w = int(width or source_w)
        target_h = int(height or source_h)
        if target_w < 2 or target_h < 2 or target_w % 2 or target_h % 2:
            raise ValueError("Output dimensions must be positive even numbers.")

        keep_audio = voiceover is None and not mute_audio
        filter_video = (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},setsar=1,fps={fps},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p"
        )
        normalized: list[Path] = []
        durations: list[float] = []

        for index, clip in enumerate(clip_paths):
            _, _, duration, has_audio = _probe_clip(clip)
            if duration <= 0.3:
                raise ValueError(f"Clip {index + 1} is too short to join.")
            durations.append(duration)
            normalized_path = work_dir / f"norm_{index:04d}.mp4"

            if keep_audio and has_audio:
                fade_out_start = max(0.0, duration - 0.018)
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip),
                    "-vf", filter_video,
                    "-af", (
                        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_start:.4f}:d=0.018"
                    ),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", str(normalized_path),
                ]
            elif keep_audio:
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip),
                    "-f", "lavfi", "-t", f"{duration:.4f}", "-i", "anullsrc=r=48000:cl=stereo",
                    "-map", "0:v:0", "-map", "1:a:0", "-vf", filter_video,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", str(normalized_path),
                ]
            else:
                command = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip),
                    "-vf", filter_video, "-an",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    str(normalized_path),
                ]
            _run(command)
            normalized.append(normalized_path)

        batch_files: list[Path] = []
        batch_durations: list[float] = []
        batch_size = 12
        for start in range(0, len(normalized), batch_size):
            batch_out = work_dir / f"batch_{start // batch_size:03d}.mp4"
            batch_duration = _blend_batch(
                normalized[start:start + batch_size], durations[start:start + batch_size],
                batch_out, active_mode, trans_dur, keep_audio, start_index=start,
            )
            batch_files.append(batch_out)
            batch_durations.append(batch_duration)

        merged = work_dir / "merged.mp4"
        _blend_batch(batch_files, batch_durations, merged, active_mode, trans_dur, keep_audio)

        if voiceover:
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(merged), "-i", str(voiceover),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                "-movflags", "+faststart", str(output),
            ])
        else:
            shutil.move(str(merged), str(output))
        return str(output)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# Compatibility wrappers for callers that used the previous public helpers.
def stitch_clips_fast(
    clip_paths: list[str | Path], output_video: str | Path,
    voiceover_path: str | Path | None = None,
) -> str:
    return stitch_clips_join(clip_paths, output_video, mode="action", trans_dur=0.60, voiceover_path=voiceover_path)


def stitch_clips_with_dissolve(
    clip_paths: list[str | Path], output_video: str | Path,
    trans_dur: float = 0.40, fps: int = 30,
    voiceover_path: str | Path | None = None, mute_audio: bool = False,
    width: int | None = None, height: int | None = None,
) -> str:
    return stitch_clips_join(
        clip_paths, output_video, mode="story", trans_dur=trans_dur, fps=fps,
        voiceover_path=voiceover_path, mute_audio=mute_audio, width=width, height=height,
    )
