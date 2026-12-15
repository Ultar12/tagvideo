"""Voiceover-driven cinematic rhythm editing, audio ducking, and synchronized subtitles."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from subtitle_generator import (
    _get_vosk_model,
    _group_words_into_captions,
    _render_caption_png,
)


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2500:] or "FFmpeg failed")


def _probe_media(path: str | Path) -> tuple[int, int, float, bool]:
    """Returns (width, height, duration_sec, has_audio)."""
    raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height:stream_side_data=rotation:stream_tags=rotate",
        "-of", "json", str(path),
    ]).decode()
    data = json.loads(raw)

    dur = float(data.get("format", {}).get("duration") or 0.0)
    width, height = 1920, 1080
    has_audio = False

    for s in data.get("streams", []):
        ctype = s.get("codec_type")
        if ctype == "video" and "width" in s and "height" in s:
            width, height = int(s["width"]), int(s["height"])
            rotation = 0
            if "tags" in s and "rotate" in s["tags"]:
                rotation = abs(int(s["tags"]["rotate"]))
            for side_data in s.get("side_data_list", []):
                if "rotation" in side_data:
                    rotation = abs(int(side_data["rotation"]))
            if rotation % 180 == 90:
                width, height = height, width
        elif ctype == "audio":
            has_audio = True

    return width, height, dur, has_audio


def _transcribe_voiceover(wav_path: Path) -> list[dict]:
    """Extract word-level timestamps from the clean master voiceover WAV."""
    from vosk import KaldiRecognizer

    model = _get_vosk_model()
    words: list[dict] = []

    with wave.open(str(wav_path), "rb") as wf:
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                words.extend(res.get("result") or [])
        final_res = json.loads(rec.FinalResult())
        words.extend(final_res.get("result") or [])

    return [w for w in words if str(w.get("word", "")).strip()]


def _extract_pause_candidates(words: list[dict], total_duration: float) -> list[tuple[float, float]]:
    """
    Returns [(cut_timestamp, pause_length), ...] at natural breathing/sentence gaps
    between spoken words so visual cuts never interrupt mid-word.
    """
    pauses: list[tuple[float, float]] = []
    for i in range(len(words) - 1):
        end_curr = float(words[i]["end"])
        start_next = float(words[i + 1]["start"])
        gap = start_next - end_curr
        if gap >= 0.22:
            # Cut slightly into the silence (35% after word ends) so the new shot leads the next phrase
            cut_t = round(end_curr + min(gap * 0.35, 0.25), 3)
            pauses.append((cut_t, gap))

    if words:
        last_word_end = float(words[-1]["end"])
        if total_duration - last_word_end >= 0.25:
            pauses.append((round(last_word_end + 0.25, 3), total_duration - last_word_end))

    return pauses


def _plan_rhythm_timeline(
    clip_durations: list[float],
    vo_duration: float,
    words: list[dict],
    transition_budget: float = 0.0,
) -> list[dict]:
    """
    Distributes all clips across the full voiceover timeline, snapping each cut
    to the strongest nearby vocal pause while keeping clip speeds natural (0.84x - 1.15x).
    """
    if not clip_durations:
        raise ValueError("At least one clip is required to plan a rhythm timeline.")
    num_clips = len(clip_durations)
    pauses = _extract_pause_candidates(words, vo_duration)

    # Leave an ending hold and compensate for story crossfades, which shorten
    # the rendered visual timeline by their overlap durations.
    target_total = vo_duration + 1.20 + max(0.0, transition_budget)
    ideal_step = target_total / num_clips
    min_segment = max(0.30, min(1.5, target_total / (num_clips * 2)))

    cut_points = [0.0]
    pause_strengths: list[float] = []
    search_radius = max(1.6, ideal_step * 0.42)

    for idx in range(1, num_clips):
        prev_t = cut_points[-1]
        remaining_clips = num_clips - idx
        remaining_time = target_total - prev_t
        # Include the segment ending at this cut as well as all later clips.
        nominal_t = prev_t + (remaining_time / (remaining_clips + 1))

        min_allowed = prev_t + min_segment
        latest_allowed = target_total - min_segment * remaining_clips
        max_allowed = min(
            prev_t + max(2.20, clip_durations[idx - 1] / 0.84),
            latest_allowed,
        )
        if max_allowed < min_allowed:
            max_allowed = min_allowed

        best_t = min(max(nominal_t, min_allowed), max_allowed)
        best_score = -1.0
        chosen_gap = 0.0

        for p_time, p_gap in pauses:
            if p_time < min_allowed or p_time > max_allowed:
                continue
            dist = abs(p_time - nominal_t)
            if dist <= search_radius:
                # Favor longer sentence pauses close to the ideal pacing mark
                score = (p_gap * 2.5) - (dist * 0.45)
                if score > best_score:
                    best_score = score
                    best_t = p_time
                    chosen_gap = p_gap

        cut_points.append(round(best_t, 3))
        pause_strengths.append(chosen_gap)

    cut_points.append(round(target_total, 3))
    pause_strengths.append(1.0)

    plan: list[dict] = []
    for i in range(num_clips):
        seg_dur = max(min_segment, round(cut_points[i + 1] - cut_points[i], 3))
        raw_dur = clip_durations[i]

        if seg_dur > raw_dur:
            # Subtle cinematic slow-motion (0.84x - 0.99x) so the clip fills the sentence
            speed = max(0.84, raw_dur / seg_dur)
        elif raw_dur / seg_dur <= 1.12:
            # Tiny speed nudge (up to 1.12x) preserves the entire camera move
            speed = raw_dur / seg_dur
        else:
            # Play at 1.0x and cleanly trim excess tail frames on the pause
            speed = 1.0

        plan.append({
            "index": i,
            "target_dur": seg_dur,
            "speed": round(speed, 5),
            "pause_after": pause_strengths[i],
        })

    return plan


def _build_timed_clip(
    src_clip: str,
    out_clip: str,
    target_dur: float,
    speed: float,
    width: int,
    height: int,
    fps: int,
    keep_ambient: bool,
    has_audio: bool,
) -> None:
    """Renders a single rhythm-timed clip with normalized framing, FPS, and optional ambient audio."""
    vf = (
        f"setpts=PTS/{speed},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps},"
        f"tpad=stop_mode=clone:stop_duration={target_dur:.3f},"
        f"trim=duration={target_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p"
    )

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src_clip]

    if keep_ambient and has_audio:
        af = (
            f"atempo={speed},"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={target_dur:.3f},atrim=duration={target_dur:.3f},"
            "asetpts=PTS-STARTPTS"
        )
        cmd += [
            "-vf", vf, "-af", af,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            out_clip,
        ]
    elif keep_ambient:
        cmd += [
            "-f", "lavfi", "-t", f"{target_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest", out_clip,
        ]
    else:
        cmd += [
            "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            out_clip,
        ]

    _run(cmd)


def _concat_with_cinema_fades(
    timed_clips: list[str],
    plan: list[dict],
    out_video: str,
    mode: str,
    has_ambient: bool,
) -> float:
    """
    Joins rhythm-timed clips:
      - 'action': razor-sharp cuts on every vocal pause
      - 'story':  cross-dissolves on major paragraph pauses (>0.65s), crisp cuts on quick breaths
      - Adds 0.6s theatrical fade-in from black and 1.2s fade-out to black
    """
    if mode == "action" or len(timed_clips) == 1:
        concat_txt = Path(out_video).with_suffix(".concat.txt")
        concat_txt.write_text(
            "\n".join(f"file '{Path(p).resolve()}'" for p in timed_clips),
            encoding="utf-8",
        )
        total_dur = sum(item["target_dur"] for item in plan)
        fade_out_start = max(0.5, total_dur - 1.20)

        vf = f"fade=t=in:st=0:d=0.60,fade=t=out:st={fade_out_start:.3f}:d=1.20"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        ]
        if has_ambient:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        else:
            cmd += ["-an"]
        cmd.append(out_video)
        _run(cmd)
        concat_txt.unlink(missing_ok=True)
        return total_dur

    # 'story' mode: process in batches of 12 with pause-aware dissolves
    batch_size = 12
    batch_outputs: list[str] = []
    batch_durations: list[float] = []
    work_dir = Path(out_video).parent

    for b_start in range(0, len(timed_clips), batch_size):
        b_clips = timed_clips[b_start:b_start + batch_size]
        b_plan = plan[b_start:b_start + batch_size]
        if len(b_clips) == 1:
            batch_outputs.append(b_clips[0])
            batch_durations.append(b_plan[0]["target_dur"])
            continue

        b_out = str(work_dir / f"rhythm_batch_{b_start // batch_size:03d}.mp4")
        inputs = []
        for p in b_clips:
            inputs.extend(["-i", p])

        filters = []
        prev_v, prev_a = "0:v", "0:a"
        running_dur = b_plan[0]["target_dur"]

        for j in range(1, len(b_clips)):
            pause_gap = b_plan[j - 1]["pause_after"]
            # Major sentence pause -> gentle 0.55s dissolve; quick breath -> crisp 0.04s cut
            trans_dur = 0.55 if pause_gap >= 0.65 else 0.04
            trans_dur = max(
                0.04,
                min(trans_dur, running_dur - 0.3, b_plan[j]["target_dur"] - 0.3),
            )
            offset = round(running_dur - trans_dur, 4)
            out_v = f"v{j}" if j < len(b_clips) - 1 else "vout"

            filters.append(
                f"[{prev_v}][{j}:v]xfade=transition=dissolve:duration={trans_dur:.3f}:offset={offset}[{out_v}]"
            )
            if has_ambient:
                out_a = f"a{j}" if j < len(b_clips) - 1 else "aout"
                filters.append(
                    f"[{prev_a}][{j}:a]acrossfade=d={trans_dur:.3f}:c1=tri:c2=tri[{out_a}]"
                )
                prev_a = out_a

            prev_v = out_v
            running_dur = offset + b_plan[j]["target_dur"]

        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        ]
        if has_ambient:
            cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        cmd.append(b_out)
        _run(cmd)
        batch_outputs.append(b_out)
        batch_durations.append(running_dur)

    # Final stitch of batches + theatrical fade-in / fade-out
    concat_txt = work_dir / "batches.concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{Path(p).resolve()}'" for p in batch_outputs),
        encoding="utf-8",
    )
    total_dur = sum(batch_durations)
    fade_out_start = max(0.5, total_dur - 1.20)
    vf = f"fade=t=in:st=0:d=0.60,fade=t=out:st={fade_out_start:.3f}:d=1.20"

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    if has_ambient:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    else:
        cmd += ["-an"]
    cmd.append(out_video)
    _run(cmd)
    concat_txt.unlink(missing_ok=True)
    return total_dur


def stitch_rhythm_movie(
    clip_paths: list[str],
    voiceover_path: str | Path,
    output_video: str | Path,
    *,
    mode: str = "story",
    fps: int = 30,
    width: int | None = None,
    height: int | None = None,
    keep_ambient: bool = True,
    burn_subtitles: bool = True,
) -> Path:
    """
    Creates a movie-paced video by synchronizing every clip cut to the voiceover's
    natural breathing/sentence pauses, auto-ducking clip ambient audio underneath
    the narrator, and burning synchronized Pillow PNG subtitles.
    """
    if len(clip_paths) < 2:
        raise ValueError("Send at least 2 video clips to create a rhythm-synced movie.")

    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active_mode = "action" if str(mode).strip().lower() == "action" else "story"

    work_dir = Path(tempfile.mkdtemp(prefix="rhythm_movie_", dir=str(out_path.parent)))
    try:
        src_w, src_h, _, _ = _probe_media(clip_paths[0])
        target_w = (width or src_w) - ((width or src_w) % 2)
        target_h = (height or src_h) - ((height or src_h) % 2)
        is_vertical = target_h > target_w

        # 1. Decode voiceover to 16kHz mono WAV and extract word timestamps via Vosk
        vo_wav = work_dir / "voiceover_16k.wav"
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(voiceover_path), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(vo_wav),
        ])
        _, _, vo_dur, _ = _probe_media(vo_wav)
        if vo_dur <= 0.5:
            raise ValueError("Voiceover audio is empty or unreadable.")

        words = _transcribe_voiceover(vo_wav)
        print(f"Rhythm sync transcribed {len(words)} words across {vo_dur:.1f}s voiceover", file=sys.stderr, flush=True)

        # 2. Probe all clips and compute pause-snapped shot durations
        clip_durs: list[float] = []
        clip_has_audio: list[bool] = []
        for c in clip_paths:
            _, _, c_dur, c_aud = _probe_media(c)
            clip_durs.append(max(1.0, c_dur))
            clip_has_audio.append(c_aud)

        any_ambient = keep_ambient and any(clip_has_audio)
        story_batches = (len(clip_paths) + 11) // 12
        transition_budget = (
            0.55 * max(0, len(clip_paths) - story_batches)
            if active_mode == "story"
            else 0.0
        )
        plan = _plan_rhythm_timeline(
            clip_durs, vo_dur, words, transition_budget=transition_budget
        )

        # 3. Render each rhythm-timed clip
        timed_clips: list[str] = []
        for idx, item in enumerate(plan):
            t_clip = str(work_dir / f"timed_{idx:04d}.mp4")
            _build_timed_clip(
                clip_paths[idx],
                t_clip,
                target_dur=item["target_dur"],
                speed=item["speed"],
                width=target_w,
                height=target_h,
                fps=fps,
                keep_ambient=any_ambient,
                has_audio=clip_has_audio[idx],
            )
            timed_clips.append(t_clip)

        # 4. Stitch timed clips with cinematic fades
        visual_master = str(work_dir / "visual_master.mp4")
        total_dur = _concat_with_cinema_fades(
            timed_clips, plan, visual_master, active_mode, has_ambient=any_ambient
        )

        # 5. Mix master voiceover + auto-ducked clip ambient SFX
        audio_master = str(work_dir / "audio_master.mp4")
        if any_ambient:
            # Ambient audio sits at 18% baseline and ducks automatically whenever voiceover speaks
            audio_filter = (
                "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=whole_dur={total_dur:.3f},asplit=2[vo_main][vo_sc];"
                "[0:a]volume=0.22[amb];"
                "[amb][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350[amb_ducked];"
                "[vo_main][amb_ducked]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", visual_master, "-i", str(voiceover_path),
                "-filter_complex", audio_filter,
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", audio_master,
            ])
        else:
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", visual_master, "-i", str(voiceover_path),
                "-filter_complex", f"[1:a]apad=whole_dur={total_dur:.3f}[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", audio_master,
            ])

        # 6. Burn synchronized Pillow PNG subtitles directly from the clean voiceover words
        captions = _group_words_into_captions(words, is_vertical=is_vertical) if burn_subtitles else []
        if not captions:
            shutil.move(audio_master, out_path)
            return out_path

        margin_v = int(target_h * (0.14 if is_vertical else 0.065))
        inputs = ["-i", audio_master]
        filters = ["[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2[v0]"]

        for idx, cap in enumerate(captions, start=1):
            png_path = work_dir / f"cap_{idx:04d}.png"
            _render_caption_png(cap["text"], target_w, target_h, png_path)
            inputs.extend(["-i", str(png_path)])
            prev_l = f"v{idx - 1}"
            next_l = "vout" if idx == len(captions) else f"v{idx}"
            filters.append(
                f"[{prev_l}][{idx}:v]overlay=x=0:y=H-h-{margin_v}:"
                f"enable='between(t,{cap['start']:.3f},{cap['end']:.3f})'[{next_l}]"
            )

        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart", str(out_path),
        ])
        return out_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
