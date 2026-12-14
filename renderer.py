import os
import subprocess
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_stream_duration(file_path: str, stream_selector: str = "v:0") -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", stream_selector,
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    if not out or out == "N/A":
        cmd_fmt = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path,
        ]
        out = subprocess.check_output(cmd_fmt).decode().strip()
    return float(out)


def render_scene_clip(
    scene: dict,
    asset_path: str,
    out_clip: str,
    width: int = 3840,
    height: int = 2160,
    fps: int = 30,
):
    duration = scene["duration"]
    pace = scene["pace"]
    action = scene["action"]
    impact_offset = scene.get("impact_offset")
    ext = Path(asset_path).suffix.lower()

    if ext in IMAGE_EXTS:
        frames = max(1, int(round(duration * fps)))
        speed = {"fast": 0.0022, "medium": 0.0011, "slow": 0.0005}[pace]

        if action == "reveal_zoom_out":
            z_expr = f"max(1.14-{speed}*on,1.0)"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif action == "pan_right":
            z_expr = "1.10"
            x_expr = f"min((iw-iw/zoom)*(on/{frames}),iw-iw/zoom)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif action == "impact_beat" and impact_offset is not None:
            imp_f = max(1, int(impact_offset * fps))
            z_expr = (
                f"if(between(on,{imp_f},{imp_f+5}),1.02+0.01*(on-{imp_f}),"
                f"if(between(on,{imp_f+6},{imp_f+14}),1.07-0.005*(on-{imp_f+5}),1.02+0.0004*on))"
            )
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            z_expr = f"min(1.0+{speed}*on,1.16)"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"

        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={width}x{height}:fps={fps},"
            f"eq=gamma=1.10,setsar=1,fps={fps},format=yuv420p"
        )

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps), "-loop", "1",
            "-t", str(duration), "-i", asset_path,
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            out_clip,
        ]
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},eq=gamma=1.10,setsar=1,fps={fps},format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1",
            "-i", asset_path,
            "-t", str(duration),
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-an",
            out_clip,
        ]

    subprocess.run(cmd, check=True)


def _stitch_single_batch(
    clips: list[str],
    out_batch: str,
    trans_dur: float = 0.4,
    width: int = 3840,
    height: int = 2160,
    fps: int = 30,
):
    if len(clips) == 1:
        subprocess.run(["ffmpeg", "-y", "-i", clips[0], "-c", "copy", out_batch], check=True)
        return

    inputs = []
    filter_parts = []
    durations = []

    for i, clip in enumerate(clips):
        dur = get_stream_duration(clip, "v:0")
        durations.append(dur)
        inputs.extend(["-i", clip])
        filter_parts.append(
            f"[{i}:v]scale={width}:{height},setsar=1,setpts=PTS-STARTPTS,fps={fps},settb=AVTB,format=yuv420p[v{i}]"
        )

    prev_label = "v0"
    running_dur = durations[0]

    for i in range(1, len(clips)):
        effective_trans = min(trans_dur, max(0.15, durations[i] * 0.35), max(0.15, running_dur * 0.35))
        offset = round(running_dur - effective_trans, 4)
        out_label = f"xf{i}" if i < len(clips) - 1 else "vout"
        filter_parts.append(
            f"[{prev_label}][v{i}]xfade=transition=dissolve:duration={effective_trans}:offset={offset}[{out_label}]"
        )
        prev_label = out_label
        running_dur = offset + durations[i]

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(fps),
        out_batch,
    ]
    subprocess.run(cmd, check=True)


def stitch_clips_chunked(
    clips: list[str],
    work_dir: str,
    trans_dur: float = 0.4,
    batch_size: int = 12,
    width: int = 3840,
    height: int = 2160,
    fps: int = 30,
) -> str:
    batch_files = []
    for b_idx in range(0, len(clips), batch_size):
        group = clips[b_idx : b_idx + batch_size]
        batch_out = os.path.join(work_dir, f"batch_{b_idx // batch_size:04d}.mp4")
        _stitch_single_batch(group, batch_out, trans_dur=trans_dur, width=width, height=height, fps=fps)
        batch_files.append(batch_out)
        for c in group:
            if os.path.exists(c):
                os.remove(c)

    merged_silent = os.path.join(work_dir, "merged_silent.mp4")
    if len(batch_files) == 1:
        os.replace(batch_files[0], merged_silent)
        return merged_silent

    concat_list = os.path.join(work_dir, "concat_list.txt")
    with open(concat_list, "w", encoding="utf-8") as f:
        for bf in batch_files:
            f.write(f"file '{os.path.abspath(bf)}'\n")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_list,
            "-c", "copy",
            merged_silent,
        ],
        check=True,
    )

    for bf in batch_files:
        if os.path.exists(bf):
            os.remove(bf)

    return merged_silent


def finalize_youtube_video(
    silent_video: str,
    audio_path: str | None,
    ass_path: str,
    output_path: str,
    burn_subtitles: bool = True,
):
    video_options = [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ]
    if burn_subtitles:
        escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
        cmd = [
            "ffmpeg", "-y",
            "-i", silent_video,
            "-i", audio_path,
            "-vf", f"ass={escaped_ass}",
            *video_options,
            "-c:a", "aac", "-b:a", "384k", "-ar", "48000",
            "-shortest", "-movflags", "+faststart",
            output_path,
        ]
    elif audio_path:
        cmd = [
            "ffmpeg", "-y",
            "-i", silent_video,
            "-i", audio_path,
            *video_options,
            "-c:a", "aac", "-b:a", "384k", "-ar", "48000",
            "-shortest", "-movflags", "+faststart",
            output_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", silent_video,
            *video_options,
            "-an", "-movflags", "+faststart",
            output_path,
        ]

    subprocess.run(cmd, check=True)
