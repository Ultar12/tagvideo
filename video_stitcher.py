"""FFmpeg helpers for joining Telegram-uploaded video clips."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _probe(path: str | Path) -> tuple[int, int, float, bool]:
    video = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(path),
    ], text=True).strip().split("x")
    duration = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True).strip()
    audio = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path),
    ], capture_output=True, text=True, check=True).stdout.strip()
    return int(video[0]), int(video[1]), float(duration), bool(audio)


def _concat_file(paths: list[str | Path], destination: Path) -> None:
    # Escape apostrophes according to the concat demuxer's quoting rules.
    lines = []
    for path in paths:
        escaped = str(Path(path).resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _xfade_chain(
    paths: list[Path], durations: list[float], output: Path,
    trans_dur: float, keep_audio: bool,
) -> float:
    """Crossfade a bounded list of normalized clips and return its duration."""
    if len(paths) == 1:
        shutil.copy2(paths[0], output)
        return durations[0]
    inputs: list[str] = []
    for path in paths:
        inputs.extend(["-i", str(path)])
    filters: list[str] = []
    prev_v, prev_a = "0:v", "0:a"
    running = durations[0]
    for index in range(1, len(paths)):
        offset = max(0.0, running - trans_dur)
        last = index == len(paths) - 1
        next_v = "vout" if last else f"v{index}"
        filters.append(
            f"[{prev_v}][{index}:v]xfade=transition=dissolve:duration={trans_dur}:offset={offset:.4f}[{next_v}]"
        )
        if keep_audio:
            next_a = "aout" if last else f"a{index}"
            filters.append(f"[{prev_a}][{index}:a]acrossfade=d={trans_dur}:c1=tri:c2=tri[{next_a}]")
            prev_a = next_a
        prev_v = next_v
        running = offset + durations[index]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters), "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    if keep_audio:
        command += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    command += ["-movflags", "+faststart", str(output)]
    _run(command)
    return running


def stitch_clips_fast(
    clip_paths: list[str | Path], output_video: str | Path,
    voiceover_path: str | Path | None = None,
) -> str:
    """Join compatible clips using stream copy; optionally replace audio with TTS."""
    if len(clip_paths) < 2:
        raise ValueError("Send at least 2 video clips to join.")
    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="tagvideo_join_"))
    try:
        audio_flags = [_probe(path)[3] for path in clip_paths]
        listing = work / "clips.txt"
        _concat_file(clip_paths, listing)
        joined = work / "joined.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v:0"]
        # Stream-copy video; only retain audio when the inputs have a consistent audio layout.
        if voiceover_path or len(set(audio_flags)) > 1:
            command += ["-an"]
        else:
            command += ["-map", "0:a?", "-c:a", "copy"]
        command += ["-c:v", "copy", "-movflags", "+faststart", str(joined)]
        _run(command)
        if voiceover_path:
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(joined), "-i", str(voiceover_path),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", str(output),
            ])
        else:
            shutil.move(str(joined), str(output))
        return str(output)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def stitch_clips_with_dissolve(
    clip_paths: list[str | Path], output_video: str | Path,
    trans_dur: float = 0.40, fps: int = 30,
    voiceover_path: str | Path | None = None,
    mute_audio: bool = False,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """Normalize and blend clip boundaries, adding silence for silent source clips."""
    if len(clip_paths) < 2:
        raise ValueError("Send at least 2 video clips to join.")
    if not 0 < trans_dur <= 2:
        raise ValueError("Dissolve duration must be between 0 and 2 seconds.")
    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="tagvideo_dissolve_"))
    try:
        source_w, source_h, _, _ = _probe(clip_paths[0])
        target_w = int(width or source_w)
        target_h = int(height or source_h)
        if target_w < 2 or target_h < 2 or target_w % 2 or target_h % 2:
            raise ValueError("Output dimensions must be positive even numbers.")
        normalized: list[Path] = []
        durations: list[float] = []
        keep_audio = voiceover_path is None and not mute_audio
        for index, source in enumerate(clip_paths):
            _, _, duration, has_audio = _probe(source)
            if duration <= trans_dur + 0.05:
                raise ValueError(f"Clip {index + 1} is too short for a {trans_dur:g}s dissolve.")
            durations.append(duration)
            dest = work / f"clip_{index:04d}.mp4"
            vf = f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1,fps={fps},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p"
            if keep_audio and has_audio:
                _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vf", vf,
                      "-af", "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
                      "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                      "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dest)])
            elif keep_audio:
                _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                      "-f", "lavfi", "-t", f"{duration:.4f}", "-i", "anullsrc=r=48000:cl=stereo",
                      "-map", "0:v:0", "-map", "1:a:0", "-vf", vf,
                      "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                      "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dest)])
            else:
                _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vf", vf, "-an",
                      "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(dest)])
            normalized.append(dest)

        # Bound filter-graph size and RAM: crossfade at most 12 clips per batch,
        # then crossfade the batch outputs so no hard cut is introduced at seams.
        batches: list[Path] = []
        batch_durations: list[float] = []
        for batch_start in range(0, len(normalized), 12):
            paths = normalized[batch_start:batch_start + 12]
            durs = durations[batch_start:batch_start + 12]
            batch_out = work / f"batch_{batch_start // 12:03d}.mp4"
            batch_duration = _xfade_chain(paths, durs, batch_out, trans_dur, keep_audio)
            batches.append(batch_out)
            batch_durations.append(batch_duration)

        merged = work / "merged.mp4"
        _xfade_chain(batches, batch_durations, merged, trans_dur, keep_audio)
        if voiceover_path:
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(merged), "-i", str(voiceover_path),
                  "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                  "-shortest", "-movflags", "+faststart", str(output)])
        else:
            shutil.move(str(merged), str(output))
        return str(output)
    finally:
        shutil.rmtree(work, ignore_errors=True)
