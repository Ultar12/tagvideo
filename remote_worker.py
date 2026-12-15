"""Non-Telegram worker used by TG_TAG over SSH.

The worker receives a JSON spec inside the mounted /app/temp job directory and
prints one JSON object on the final stdout line so the SSH bridge can retrieve
its result.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from renderer import render_scene_clip, stitch_clips_chunked, finalize_youtube_video
from video_stitcher import stitch_clips_join
from subtitle_generator import burn_dialogue_subtitles
from rhythm_sync import stitch_rhythm_movie

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def run_ffmpeg(args: list[str]) -> None:
    process = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if process.returncode:
        raise RuntimeError(process.stderr[-2000:])


def render_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    source = job_dir / files["input"]
    output = job_dir / "output.mp4"
    duration = max(1.0, float(options.get("duration_per_image", 4.0)))
    fps = 30
    clips = []
    inputs = options.get("media") or options.get("images") or [source.name]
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
    if is_image:
        run_ffmpeg([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", "scale=3840:2160:force_original_aspect_ratio=increase:flags=lanczos,crop=3840:2160:(iw-3840)/2:(ih-2160)/2,unsharp=5:5:0.35:5:5:0",
            "-frames:v", "1", "-q:v", "2", str(output),
        ])
    else:
        run_ffmpeg([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", "scale=3840:2160:force_original_aspect_ratio=increase:flags=lanczos,crop=3840:2160:(iw-3840)/2:(ih-2160)/2,unsharp=5:5:0.35:5:5:0,format=yuv420p",
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "384k", "-ar", "48000", "-movflags", "+faststart", str(output),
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
    command += ["-vf", "scale=3840:2160:force_original_aspect_ratio=decrease,pad=3840:2160:(ow-iw)/2:(oh-ih)/2,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-profile:v", "high", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "384k", "-ar", "48000", "-movflags", "+faststart", str(output)]
    run_ffmpeg(command)
    return output


def subtitle_job(job_dir: Path, files: dict[str, str], options: dict) -> Path:
    """Transcribe and burn dialogue subtitles on the tagvideo machine."""
    source = job_dir / files["input"]
    output = job_dir / "captioned.mp4"
    burn_dialogue_subtitles(str(source), str(output), mute_audio=False)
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
        return stitch_rhythm_movie(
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
    burn_dialogue_subtitles(
        stitched, output, mute_audio=bool(options.get("mute_audio", False)),
    )
    stitched.unlink(missing_ok=True)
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
    elif operation == "upscale":
        output = upscale_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "edit":
        output = edit_job(job_dir, spec["files"], spec.get("options") or {})
    elif operation == "join":
        output = join_job(job_dir, spec["files"], spec.get("options") or {})
    else:
        raise RuntimeError(f"Unsupported operation: {operation}")
    print(json.dumps({"output": output.name}))


if __name__ == "__main__":
    main()
