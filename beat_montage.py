"""Beat-synced montage rendering for mixed Telegram photos and video clips."""

from __future__ import annotations

import math
import logging
import random
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np

try:
    from librosa_grid import analyze_beat_grid, snap_cuts_to_grid
except Exception:  # Librosa optional; custom detectors still run
    def analyze_beat_grid(audio_path, *, sr=22050):
        return {"bpm": 0.0, "beats": [], "downbeats": []}
    def snap_cuts_to_grid(cut_times, grid_beats, *, max_shift_sec=0.09):
        return list(cut_times)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BEATS = 80
EFFECT_COOLDOWN_SECONDS = 3.0
logger = logging.getLogger(__name__)


def _run(command: list[str], *, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        logger.error(
            "Beat montage media command failed (return code %s).\nCommand:\n%s\nFull stderr:\n%s",
            result.returncode,
            shlex.join(command),
            detail or "<no stderr output>",
        )
        raise RuntimeError((detail[-1600:] if detail else "FFmpeg failed.").strip())
    return result


def _build_atempo(speed: float) -> str:
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Music speed must be greater than zero.")
    parts: list[str] = []
    remaining = speed
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    parts.append(f"atempo={remaining:.6f}")
    return ",".join(parts)


def _get_duration(path: str) -> float:
    result = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], timeout=60)
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("Could not read media duration.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Media has no usable duration.")
    return duration


def prepare_music_track(
    music_path: str,
    out_audio_path: str,
    speed: float = 0.88,
    add_reverb: bool = True,
) -> float:
    """Render one continuous soundtrack and return its duration."""
    filters = ["asetpts=PTS-STARTPTS", _build_atempo(speed)]
    if add_reverb:
        filters.append("aecho=0.8:0.88:55:0.22")
    filters.extend(["aresample=48000", "loudnorm=I=-14:TP=-1.0:LRA=11"])
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", music_path, "-vn", "-af", ",".join(filters),
        "-c:a", "aac", "-b:a", "384k", "-ar", "48000", "-ac", "2",
        out_audio_path,
    ], timeout=900)
    return _get_duration(out_audio_path)


def _select_spaced_cut_times(
    candidate_peaks: list[tuple[float, float]],
    *,
    min_gap_sec: float = 2.0,
    max_gap_sec: float = 3.0,
    max_count: int = MAX_BEATS,
) -> list[float]:
    """Choose strong real music hits in rolling 2–3 second cut windows."""
    if min_gap_sec <= 0 or max_gap_sec < min_gap_sec:
        raise ValueError("Beat cut spacing must have a positive minimum and a maximum no smaller than it.")
    remaining = sorted(candidate_peaks, key=lambda item: item[0])
    selected: list[float] = []
    last_cut = 0.0
    target_gap = (min_gap_sec + max_gap_sec) / 2.0
    while remaining and len(selected) < max_count:
        eligible = [item for item in remaining if item[0] >= last_cut + min_gap_sec]
        if not eligible:
            break
        in_window = [item for item in eligible if item[0] <= last_cut + max_gap_sec]
        if not in_window:
            break
        pool = in_window
        chosen = max(pool, key=lambda item: (item[1], -abs(item[0] - (last_cut + target_gap))))
        selected.append(chosen[0])
        last_cut = chosen[0]
        remaining = [item for item in remaining if item[0] > last_cut]
    return [round(timestamp, 3) for timestamp in selected]


def detect_bass_beats(
    audio_path: str,
    min_gap_sec: float = 2.0,
    sensitivity: float = 0.86,
    max_gap_sec: float = 3.0,
) -> list[float]:
    """Detect strong bass hits, then keep them roughly 2–3 seconds apart."""
    if not 0.0 < sensitivity < 1.0:
        raise ValueError("Beat sensitivity must be between 0 and 1.")
    if min_gap_sec <= 0 or max_gap_sec < min_gap_sec:
        raise ValueError("Beat cut spacing must have a positive minimum and a maximum no smaller than it.")
    sample_rate = 8000
    raw = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", audio_path,
        "-vn", "-af", "highpass=f=30,lowpass=f=130",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ], capture_output=True, timeout=900, check=False)
    if raw.returncode:
        detail = (raw.stderr or "").strip()
        logger.error("Bass analysis FFmpeg command failed:\n%s", detail or "<no stderr output>")
        raise RuntimeError(
            f"Could not analyze the bass track: {detail[-800:]}" if detail else "Could not analyze the bass track."
        )
    samples = np.frombuffer(raw.stdout, dtype=np.float32)
    if samples.size == 0:
        return []
    hop = 80  # 10 ms at 8 kHz
    usable = (samples.size // hop) * hop
    if usable == 0:
        return []
    frames = samples[:usable].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    # Smooth the very short kick transient, then measure its positive onset.
    rms = np.convolve(rms, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    peak = float(np.max(flux))
    if peak <= 0:
        return []
    threshold = float(np.quantile(flux, sensitivity))
    candidates = [
        index for index in range(1, len(flux) - 1)
        if flux[index] >= threshold
        and flux[index] >= flux[index - 1]
        and flux[index] > flux[index + 1]
    ]
    peaks = [(index * hop / sample_rate, float(flux[index])) for index in candidates]
    return _select_spaced_cut_times(
        peaks,
        min_gap_sec=min_gap_sec,
        max_gap_sec=max_gap_sec,
    )


def detect_percussive_beats(
    audio_path: str,
    *,
    min_gap_sec: float = 0.25,
    max_gap_sec: float = 0.85,
    sensitivity: float = 0.68,
) -> list[float]:
    """Detect dense kick/snare onsets for true jump-cut edits.

    Single-video dance edits cut on the repeating percussion pulse, not only
    on the strongest sub-bass hits. Use a wider percussive band and a shorter
    refractory period so eighth-note/half-beat rhythms are not discarded.
    """
    if not 0.0 < sensitivity < 1.0 or min_gap_sec <= 0 or max_gap_sec < min_gap_sec:
        raise ValueError("Invalid percussive beat detector settings.")
    sample_rate = 16000
    raw = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", audio_path,
        "-vn", "-af", "highpass=f=70,lowpass=f=4200",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ], capture_output=True, timeout=900, check=False)
    if raw.returncode:
        detail = (raw.stderr or b"").decode(errors="replace").strip()
        raise RuntimeError(f"Could not analyze percussion: {detail[-800:]}")
    samples = np.frombuffer(raw.stdout, dtype=np.float32)
    hop = 160  # 10 ms at 16 kHz
    usable = (samples.size // hop) * hop
    if usable == 0:
        return []
    frames = samples[:usable].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rms = np.convolve(rms, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    peak = float(np.max(flux))
    if peak <= 0:
        return []
    threshold = float(np.quantile(flux, sensitivity))
    candidates = [
        (index * hop / sample_rate, float(flux[index]))
        for index in range(1, len(flux) - 1)
        if flux[index] >= threshold
        and flux[index] >= flux[index - 1]
        and flux[index] > flux[index + 1]
    ]
    return _select_spaced_cut_times(
        candidates,
        min_gap_sec=min_gap_sec,
        max_gap_sec=max_gap_sec,
        max_count=MAX_BEATS,
    )


def find_repeating_music_cuts(
    music_path: str,
    min_loop_sec: float = 2.0,
    max_loop_sec: float = 3.0,
    similarity_threshold: float = 0.62,
) -> dict:
    """Find recurring melodic/harmonic phrase starts, ignoring bass-hit loudness."""
    sample_rate = 16000
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", music_path,
        "-vn", "-af", "highpass=f=140,lowpass=f=3000", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ], capture_output=True, timeout=900, check=False)
    if result.returncode:
        detail = (result.stderr or b"").decode(errors="replace")
        raise RuntimeError(f"Could not analyze music motifs: {detail[-800:]}")
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    total_seconds = samples.size / sample_rate
    if total_seconds < min_loop_sec * 2:
        return {"loop_sec": None, "pattern_confidence": 0.0, "cut_times": []}

    hop, window_size = 800, 2048
    frame_count = max(0, (samples.size - window_size) // hop)
    if frame_count < int(min_loop_sec * sample_rate / hop) * 2:
        return {"loop_sec": None, "pattern_confidence": 0.0, "cut_times": []}
    window = np.hanning(window_size).astype(np.float32)
    frequencies = np.fft.rfftfreq(window_size, d=1.0 / sample_rate)
    edges = np.geomspace(140.0, 3000.0, 25)
    masks = [(frequencies >= edges[index]) & (frequencies < edges[index + 1]) for index in range(24)]
    features = np.zeros((frame_count, 24), dtype=np.float32)
    energies = np.zeros(frame_count, dtype=np.float32)
    for index in range(frame_count):
        chunk = samples[index * hop:index * hop + window_size] * window
        spectrum = np.abs(np.fft.rfft(chunk))
        vector = np.array([np.mean(spectrum[mask]) if np.any(mask) else 0.0 for mask in masks], dtype=np.float32)
        vector = np.log1p(vector * 100.0)
        norm = float(np.linalg.norm(vector))
        energies[index] = norm
        if norm > 1e-6:
            features[index] = vector / norm

    fps = sample_rate / hop
    min_lag = max(1, int(min_loop_sec * fps))
    max_lag = min(int(max_loop_sec * fps), frame_count // 2)
    if min_lag > max_lag:
        return {"loop_sec": None, "pattern_confidence": 0.0, "cut_times": []}
    lag_scores = {
        lag: float(np.mean(np.sum(features[:-lag] * features[lag:], axis=1)))
        for lag in range(min_lag, max_lag + 1)
    }
    best_lag = max(lag_scores, key=lag_scores.get)
    confidence = lag_scores[best_lag]
    loop_seconds = round(best_lag / fps, 3)
    if confidence < 0.35:
        return {"loop_sec": loop_seconds, "pattern_confidence": round(confidence, 3), "cut_times": []}

    best_offset, best_score, template = 0, -1.0, None
    for offset in range(0, best_lag, 2):
        blocks = [features[start:start + best_lag] for start in range(offset, frame_count - best_lag, best_lag)]
        if len(blocks) < 2:
            continue
        similarities = [float(np.mean(np.sum(blocks[i] * blocks[i + 1], axis=1))) for i in range(len(blocks) - 1)]
        score = float(np.percentile(similarities, 75))
        if score > best_score:
            best_score = score
            best_offset = offset
            template = blocks[int(np.argmax(similarities))]
    if template is None or best_score < similarity_threshold:
        return {"loop_sec": loop_seconds, "pattern_confidence": round(best_score, 3), "cut_times": []}

    cut_times = []
    active_energy = float(np.percentile(energies, 15))
    for start in range(best_offset + best_lag, frame_count - best_lag, best_lag):
        block = features[start:start + best_lag]
        similarity = float(np.mean(np.sum(block * template, axis=1)))
        if similarity < similarity_threshold or float(np.mean(energies[start:start + best_lag])) <= active_energy:
            break
        cut_times.append(round(start / fps, 3))
        if len(cut_times) >= MAX_BEATS:
            break
    return {"loop_sec": loop_seconds, "pattern_confidence": round(best_score, 3), "cut_times": cut_times}


def _escape_expr(expression: str) -> str:
    return expression.replace("\\", "\\\\").replace(",", "\\,")


def _escape_filter_path(path: str) -> str:
    """Escape a filesystem path for FFmpeg's ass filter."""
    escaped = str(path).replace("\\", "\\\\")
    for char in (":", ",", "'", "[", "]"):
        escaped = escaped.replace(char, "\\" + char)
    return escaped


def _render_beat_segment(
    media_path: str,
    out_clip_path: str,
    duration: float,
    width: int,
    height: int,
    fps: int,
    clip_speed: float = 0.85,
    clip_offset: float = 0.0,
    intro_tint: bool = False,
    effect: str | None = None,
    transition: str = "none",
) -> None:
    """Render one muted CFR segment with an optional beat-entry effect."""
    if duration <= 0:
        raise ValueError("Segment duration must be positive.")
    ext = Path(media_path).suffix.lower()
    effect = effect or "none"
    tint = ",colorbalance=rs=0.14:gs=0.12:bs=-0.16" if intro_tint or effect == "warm" else ""
    if transition not in {"none", "fadeblack", "fadewhite"}:
        raise ValueError(f"Unsupported segment transition: {transition}")
    transition_color = {"fadeblack": "black", "fadewhite": "white"}.get(transition)
    dip = (
        f",fade=t=in:st=0:d=0.125:color={transition_color},"
        f"fade=t=out:st={max(0.0, duration - 0.125):.3f}:d=0.125:color={transition_color}"
        if transition_color else ""
    )
    if ext in IMAGE_EXTS:
        frame_count = max(1, round(duration * fps))
        effect_filter = {
            "cool": "hue=s=0.88",
            "soft": "unsharp=5:5:0.12:5:5:0",
        }.get(effect, "null")
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"{tint}{effect_filter},"
            f"zoompan=z='1+0.30*sin(PI*on/{max(1, frame_count - 1)})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps={fps}"
            f"{dip},eq=brightness=0.12:enable='lt(t,0.07)',"
            f"setsar=1,fps={fps},settb=AVTB,format=yuv420p"
        )
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-loop", "1", "-framerate", str(fps),
            "-i", media_path, "-vf", vf, "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-frames:v", str(frame_count), out_clip_path,
        ]
    else:
        frame_count = max(1, round(duration * fps))
        source_duration = _get_duration(media_path)
        needed_source = duration * clip_speed
        max_offset = max(0.0, source_duration - needed_source)
        # For sequential montage rendering this is a real source offset, not
        # a cyclic excerpt selector. Clamp at the last usable source position
        # so the final beat segment is not accidentally wrapped to frame zero.
        start = min(max(0.0, clip_offset), max_offset) if max_offset else 0.0
        zoom_amount = "0.30" if effect in {"punch", "warm"} else "0.12"
        zoom = _escape_expr(f"1+{zoom_amount}*if(lt(t,0.22),pow(1-t/0.22,2),0)")
        shake_x = _escape_expr(
            f"max(0,min(in_w-{width},(in_w-{width})/2+6*sin(t*45)*"
            "if(lt(t,0.15),1-t/0.15,0)))"
        )
        shake_y = _escape_expr(
            f"max(0,min(in_h-{height},(in_h-{height})/2+6*cos(t*45)*"
            "if(lt(t,0.15),1-t/0.15,0)))"
        )
        vf = (
            f"setpts=(PTS-STARTPTS)/{clip_speed:.6f},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"scale=w='trunc({width}*({zoom})/2)*2':h='trunc({height}*({zoom})/2)*2':eval=frame,"
            f"crop=w={width}:h={height}:x='{shake_x}':y='{shake_y}',"
            f"{tint}{dip}"
            f"{',' if (tint or dip) else ''}setsar=1,fps={fps},settb=AVTB,format=yuv420p"
        )
        input_args = ["-stream_loop", "-1"] if source_duration < needed_source else ["-ss", f"{start:.4f}"]
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            *input_args, "-t", f"{needed_source:.4f}", "-i", media_path,
            "-vf", vf, "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-frames:v", str(frame_count), out_clip_path,
        ]
    _run(command, timeout=900)


def _render_original_video_segment(
    video_path: str,
    output_path: str,
    start_frame: int,
    frame_count: int,
    width: int,
    height: int,
    fps: int,
    motion_blur: bool = False,
) -> None:
    """Render a source excerpt with a hard-cut beat impact.

    The reference /video style uses no dissolves, wipes, or flashes: every
    music cut is clean, with only a short 10% punch-in that settles back to
    the normal framing. Keep the source motion intact after that impact
    instead of adding a slideshow transition.
    """
    start = start_frame / fps
    base = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},fps={fps},setsar=1,settb=AVTB,format=yuv420p"
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.6f}", "-i", video_path,
        "-an",
    ]
    if motion_blur and frame_count > 4:
        filters = (
            f"[0:v]{base},split=2[blur_source][clean_source];"
            "[blur_source]trim=end_frame=4,setpts=PTS-STARTPTS,"
            "tmix=frames=4:weights='1 1 1 1'[blurred];"
            "[clean_source]trim=start_frame=4,setpts=PTS-STARTPTS[clean];"
            "[blurred][clean]concat=n=2:v=1:a=0[vout]"
        )
        command.extend(["-filter_complex", filters, "-map", "[vout]"])
    else:
        command.extend(["-vf", base])
    command.extend([
        "-frames:v", str(frame_count),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(fps), output_path,
    ])
    _run(command, timeout=900)


def build_single_video_beat_edit(
    video_path: str,
    audio_path: str,
    output_video: str,
    work_dir: str = "temp_single_video_beat_edit",
    *,
    music_speed: float = 0.88,
    add_reverb: bool = True,
    loop_audio: bool = True,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> dict:
    """Cut one video on the music's pattern and join the pieces in order.

    The music is studied first (repeating phrase / bar downbeats on the
    Librosa grid - see _resolve_pattern_cuts); cuts land only on those
    organized beats, not on every percussive hit. The video is sliced at
    each chosen beat, a small forward jump is skipped at every boundary
    so the cut is visible, and the slices are joined back in order.

    The source cursor moves STRICTLY forward and never wraps: the
    output timeline is shortened by the total skipped amount, so the
    edit ends exactly when the source ends - the video can never repeat
    itself while the music is still playing. Music (looped when asked)
    is trimmed to that same timeline and stays beat-synced throughout.
    """
    if not 1 <= fps <= 60:
        raise ValueError("Output frame rate must be between 1 and 60 FPS.")
    if width < 2 or height < 2:
        raise ValueError("Output dimensions must be at least 2 pixels.")
    source_duration = _get_duration(video_path)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    prepared_audio = work / "prepared_audio.m4a"
    if loop_audio or music_speed != 1.0 or add_reverb:
        prepare_music_track(audio_path, str(prepared_audio), music_speed, add_reverb)
    else:
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", audio_path, "-vn", "-af", "aresample=48000",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", str(prepared_audio),
        ], timeout=900)
    prepared_duration = _get_duration(str(prepared_audio))

    # Study the music's pattern (phrase repeats / bar downbeats), not
    # every percussive hit. Cuts are in prepared-audio time.
    beats, pattern_info = _resolve_pattern_cuts(str(prepared_audio))
    if loop_audio and prepared_duration > 0:
        # The track loops under a longer video: the same pattern repeats
        # every loop, so extend the chosen cuts by whole loop lengths.
        loop_start = 0.0
        extended: list[float] = []
        while loop_start < source_duration:
            extended.extend(beat + loop_start for beat in beats)
            loop_start += prepared_duration
        beats = sorted(set(round(beat, 3) for beat in extended))
    elif prepared_duration > 0:
        beats = [beat for beat in beats if beat < prepared_duration]

    source_total_frames = max(1, round(source_duration * fps))
    # Forward jump at every cut, so each cut visibly advances. The jump
    # is a fraction of the average pattern interval (capped), and the
    # total skipped amount is capped so the output keeps most of the
    # source. The timeline is shortened by exactly the total skip -
    # segments still land on the music beats, and the source cursor
    # ends at the source end instead of wrapping/repeating.
    provisional_cuts = [beat for beat in beats if 0.5 <= beat < source_duration - 0.25]
    n_boundaries = len(provisional_cuts)
    if n_boundaries:
        avg_interval = source_duration / (n_boundaries + 1)
        desired_skip = min(avg_interval * 0.5, 0.5)
        max_total_skip = 0.34 * source_duration
        skip_per_boundary = min(desired_skip, max_total_skip / n_boundaries)
    else:
        skip_per_boundary = 0.0
    skip_frames = max(0, round(skip_per_boundary * fps))
    timeline_frames = max(1, source_total_frames - skip_frames * n_boundaries)
    timeline_duration = timeline_frames / fps

    beat_frames = sorted({
        round(beat * fps)
        for beat in beats
        if 0.5 <= beat < timeline_duration - 0.25
        and 0 < round(beat * fps) < timeline_frames
    })
    boundaries = [0, *beat_frames, timeline_frames]
    segments: list[Path] = []
    intervals = [(start, end) for start, end in zip(boundaries, boundaries[1:]) if end > start]
    # Strictly monotonic source cursor: starts only ever move forward,
    # each slice is clamped to the frames actually left in the source,
    # and rendering stops at the source end. No modulo, no wrap, no
    # repeats - the last slice ends at (or just before) the final frame.
    source_cursor_frame = 0
    rendered_frames = 0
    for index, (start_frame, end_frame) in enumerate(intervals):
        frame_count = end_frame - start_frame
        if frame_count <= 0 or source_cursor_frame >= source_total_frames:
            continue
        frame_count = min(frame_count, source_total_frames - source_cursor_frame)
        segment_path = work / f"source_segment_{index:04d}.mp4"
        _render_original_video_segment(
            video_path,
            str(segment_path),
            source_cursor_frame,
            frame_count,
            width,
            height,
            fps,
            motion_blur=False,
        )
        segments.append(segment_path)
        rendered_frames += frame_count
        source_cursor_frame += frame_count
        if index < len(intervals) - 1:
            source_cursor_frame = min(source_total_frames, source_cursor_frame + skip_frames)
    if not segments:
        raise RuntimeError("Could not render any source-video segments.")
    # Music timeline matches the frames actually rendered (after any
    # clamping at the source end), so audio and video end together.
    timeline_duration = rendered_frames / fps

    timeline_audio = work / "timeline_audio.m4a"
    fit_audio_command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if loop_audio:
        fit_audio_command.extend(["-stream_loop", "-1"])
    fit_audio_command.extend([
        "-i", str(prepared_audio), "-vn", "-af", "aresample=48000,apad",
        "-t", f"{timeline_duration:.6f}", "-c:a", "aac", "-b:a", "256k",
        "-ar", "48000", str(timeline_audio),
    ])
    _run(fit_audio_command, timeout=900)

    silent_video = work / "video_hard_cuts.mp4"
    concat_list = work / "source_segments.txt"
    with concat_list.open("w", encoding="utf-8") as list_file:
        for segment in segments:
            escaped_path = str(segment.resolve()).replace("'", "'\\''")
            list_file.write(f"file '{escaped_path}'\n")
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-movflags", "+faststart", str(silent_video),
    ], timeout=1800)

    output_command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(silent_video)]
    if loop_audio:
        output_command.extend(["-stream_loop", "-1"])
    output_command.extend([
        "-i", str(timeline_audio), "-map", "0:v:0", "-map", "1:a:0",
        "-t", f"{timeline_duration:.6f}", "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart", output_video,
    ])
    _run(output_command, timeout=900)
    return {
        "output": output_video,
        "duration_sec": round(timeline_duration, 2),
        "beat_cuts": len(beat_frames),
        "beats": [round(frame / fps, 3) for frame in beat_frames],
        "selected_highlights": 0,
        "cut_mode": "pattern_sequential_slice",
        "pattern_mode": pattern_info.get("pattern_mode"),
        "bpm": pattern_info.get("bpm"),
        "detected_loop_sec": pattern_info.get("loop_sec"),
        "pattern_confidence": pattern_info.get("pattern_confidence"),
        "transition": "video sliced on organized music-pattern beats and joined back in order with a forward jump at each cut; source never repeats",
        "skip_per_cut_sec": round(skip_per_boundary, 3),
    }


def _find_highlight_offsets(
    video_path: str,
    *,
    window_seconds: float = 0.85,
    max_candidates: int = 48,
    min_gap_seconds: float | None = None,
) -> list[float]:
    """Score motion peaks and return non-overlapping highlight start offsets."""
    duration = _get_duration(video_path)
    sample_fps, sample_width, sample_height = 8, 160, 90
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", video_path,
        "-an", "-vf", f"fps={sample_fps},scale={sample_width}:{sample_height},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ], capture_output=True, check=False, timeout=900)
    frame_size = sample_width * sample_height
    fallback_step = max(window_seconds, min_gap_seconds or 0.0)
    if result.returncode or len(result.stdout) < frame_size * 2:
        return [max(0.0, min(duration - window_seconds, index * fallback_step))
                for index in range(max(1, min(max_candidates, int(duration / window_seconds))))]
    frames = np.frombuffer(result.stdout, dtype=np.uint8)
    frames = frames[: (frames.size // frame_size) * frame_size].reshape(-1, sample_height, sample_width)
    motion = np.mean(np.abs(np.diff(frames.astype(np.float32), axis=0)), axis=(1, 2))
    if motion.size == 0 or float(np.max(motion)) <= 0.0:
        return [max(0.0, min(duration - window_seconds, index * fallback_step))
                for index in range(max(1, min(max_candidates, int(duration / window_seconds))))]
    order = np.argsort(motion)[::-1]
    starts: list[float] = []
    min_gap = max(0.45, min_gap_seconds or window_seconds * 0.70)
    for frame_index in order:
        center = (float(frame_index) + 1.0) / sample_fps
        start = max(0.0, min(duration - window_seconds, center - window_seconds / 2.0))
        if all(abs(start - previous) >= min_gap for previous in starts):
            starts.append(round(start, 3))
        if len(starts) >= max_candidates:
            break
    return sorted(starts) or [0.0]


def _build_highlight_montage(
    media_files: list[str], master_audio: str, output_video: str, work: Path,
    target_duration: float, beats: list[float], width: int, height: int, fps: int,
    subtitle_path: str | None = None,
) -> dict:
    """Select motion highlights from videos and place them on music cuts."""
    video_files = [media for media in media_files if Path(media).suffix.lower() not in IMAGE_EXTS]
    highlight_offsets = {media: _find_highlight_offsets(media) for media in video_files}
    # Motif/bass cuts can be too sparse (or empty) for a highlight edit.
    # Fall back to the full Librosa grid so cuts actually land on beats.
    if len(beats) < 2:
        beats = _resolve_beat_cuts(master_audio)
    cut_points = sorted({0.0, *(beat for beat in beats if 0.15 < beat < target_duration - 0.15), target_duration})
    intervals = [(start, end) for start, end in zip(cut_points, cut_points[1:]) if end - start > 0.12]
    if not intervals:
        intervals = [(0.0, target_duration)]

    plan: list[tuple[str, float, float]] = []
    video_index = 0
    for index, (start, end) in enumerate(intervals):
        if video_files:
            media = video_files[video_index % len(video_files)]
            candidates = highlight_offsets[media]
            offset = candidates[(video_index // len(video_files)) % len(candidates)]
            video_index += 1
        else:
            media, offset = media_files[index % len(media_files)], 0.0
        plan.append((media, end - start, offset))

    segment_paths: list[str] = []
    segment_durations: list[float] = []
    for index, (media, base_duration, offset) in enumerate(plan):
        overlap = 0.0
        segment_duration = base_duration + overlap
        segment = str(work / f"highlight_{index:04d}.mp4")
        is_image = Path(media).suffix.lower() in IMAGE_EXTS
        if not is_image:
            source_duration = _get_duration(media)
            offset = min(max(0.0, offset), max(0.0, source_duration - segment_duration))
        _render_beat_segment(
            media, segment, segment_duration, width, height, fps,
            clip_speed=1.0, clip_offset=offset if not is_image else 0.0,
            intro_tint=False, effect="punch", transition="none",
        )
        segment_paths.append(segment)
        segment_durations.append(segment_duration)

    inputs: list[str] = []
    filters: list[str] = []
    for index, path in enumerate(segment_paths):
        inputs.extend(["-i", path])
        filters.append(f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={fps},format=yuv420p[v{index}]")
    # Hard cuts on every beat (concat, no xfade smoothing that hid cuts).
    if len(segment_paths) == 1:
        filters.append("[v0]null[vout]")
    else:
        filters.append(
            "".join(f"[v{index}]" for index in range(len(segment_paths)))
            + f"concat=n={len(segment_paths)}:v=1:a=0[vout]"
        )
    running_duration = sum(segment_durations)

    silent = work / "highlight_silent.mp4"
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *inputs,
          "-filter_complex", ";".join(filters), "-map", "[vout]", "-an",
          "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
          "-movflags", "+faststart", str(silent)], timeout=1800)
    final = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
             "-i", str(silent), "-i", master_audio, "-map", "0:v:0", "-map", "1:a:0"]
    if subtitle_path:
        final.extend(["-vf", f"ass=filename='{_escape_filter_path(subtitle_path)}'", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p"])
    else:
        final.extend(["-c:v", "copy"])
    final.extend(["-c:a", "copy", "-shortest", "-movflags", "+faststart", output_video])
    _run(final, timeout=900)
    return {"output": output_video, "duration_sec": round(min(running_duration, target_duration), 2), "selected_highlights": len(plan), "transition_count": max(0, len(plan) - 1), "cut_mode": "music-beat-highlight"}


def _build_montage_cut_boundaries(
    total_duration: float,
    beats: list[float],
    fps: int,
    minimum_segments: int,
) -> list[float]:
    """Keep detected beat cuts and add balanced cuts if needed for all media."""
    frame_count = max(1, round(total_duration * fps))
    boundaries = {0, frame_count}
    for beat in beats:
        if 0 < beat < total_duration - 0.25:
            frame = round(beat * fps)
            if 0 < frame < frame_count:
                boundaries.add(frame)

    target_segments = min(max(1, minimum_segments), frame_count)
    while len(boundaries) - 1 < target_segments:
        ordered = sorted(boundaries)
        gaps = [
            (right - left, left, right)
            for left, right in zip(ordered, ordered[1:])
            if right - left > 1
        ]
        if not gaps:
            break
        _, left, right = max(gaps)
        boundaries.add(left + (right - left) // 2)

    return [frame / fps for frame in sorted(boundaries)]


def _resolve_beat_cuts(master_audio: str) -> list[float]:
    """Organized, pattern-aware beat cuts for /video.

    The song is studied first; cuts are NOT taken from every percussive
    hit (that felt random and shredded the edit):

    1. Repeating-phrase (motif) starts, when the pattern is confident -
       the cuts follow the part of the music that actually repeats.
    2. Otherwise the Librosa grid: bar downbeats, with the downbeat
       phase chosen by scoring each possible phase against the strong
       bass hits, the motif starts and the percussion. When a repeating
       loop length was found, cuts land every whole loop (rounded to
       whole bars) instead of on every bar.
    3. Strong bass hits snapped to the grid.
    4. Last resort (no grid): percussion thinned to a regular stride
       (~1.75s apart) so the rhythm stays even instead of random.
    """
    cuts, _info = _resolve_pattern_cuts(master_audio)
    return cuts


def _resolve_pattern_cuts(master_audio: str) -> tuple[list[float], dict]:
    """Return (organized cut times, music-pattern info)."""
    info: dict = {
        "pattern_mode": "none",
        "bpm": 0.0,
        "loop_sec": None,
        "pattern_confidence": 0.0,
        "bars_per_loop": None,
    }
    try:
        grid = analyze_beat_grid(master_audio) or {}
    except Exception:
        grid = {}
    grid_beats = sorted({round(float(b), 3) for b in (grid.get("beats") or []) if float(b) >= 0})
    bpm = float(grid.get("bpm") or 0.0)
    info["bpm"] = round(bpm, 2)
    beat_interval = 60.0 / bpm if bpm > 0 else 0.0
    if not beat_interval and len(grid_beats) >= 2:
        gaps = [b - a for a, b in zip(grid_beats, grid_beats[1:]) if b > a]
        if gaps:
            beat_interval = float(np.median(gaps))

    percussive: list[float] = []
    bass: list[float] = []
    motif: dict = {"loop_sec": None, "pattern_confidence": 0.0, "cut_times": []}
    try:
        percussive = [float(t) for t in detect_percussive_beats(master_audio) or []]
    except Exception:
        percussive = []
    try:
        bass = [float(t) for t in detect_bass_beats(master_audio) or []]
    except Exception:
        bass = []
    try:
        motif = find_repeating_music_cuts(master_audio) or motif
    except Exception:
        pass
    motif_cuts = [float(t) for t in (motif.get("cut_times") or [])]
    loop_sec = motif.get("loop_sec")
    confidence = float(motif.get("pattern_confidence") or 0.0)
    info["loop_sec"] = loop_sec
    info["pattern_confidence"] = round(confidence, 3)

    def _clean(cuts: list[float], *, min_gap: float = 0.4) -> list[float]:
        out: list[float] = []
        for cut in sorted(round(float(c), 3) for c in cuts):
            if cut < 0.4:
                continue
            if out and cut - out[-1] < min_gap:
                continue
            out.append(cut)
        return out

    # 1. Confident repeating phrase starts win outright.
    if len(motif_cuts) >= 2 and confidence >= 0.62:
        chosen = snap_cuts_to_grid(motif_cuts, grid_beats) if grid_beats else motif_cuts
        chosen = _clean(chosen)
        if len(chosen) >= 2:
            info["pattern_mode"] = "motif_phrase"
            return chosen, info

    # 2. Librosa grid: organized bar/phrase cuts on the best downbeat phase.
    if len(grid_beats) >= 8 and beat_interval > 0:
        def _near(hit: float, times: list[float], tol: float) -> bool:
            return bool(times) and min(abs(hit - t) for t in times) <= tol

        best_phase, best_score = 0, -1.0
        for phase in range(4):
            downbeats = grid_beats[phase::4]
            score = 0.0
            score += 3.0 * sum(1 for h in bass if _near(h, downbeats, 0.12))
            score += 4.0 * sum(1 for h in motif_cuts if _near(h, downbeats, max(0.12, beat_interval * 0.4)))
            score += 1.0 * sum(1 for h in percussive if _near(h, downbeats, 0.09))
            if score > best_score:
                best_phase, best_score = phase, score

        bars_per_loop = 1
        if loop_sec:
            bars_per_loop = max(1, round(float(loop_sec) / (beat_interval * 4.0)))
            info["bars_per_loop"] = bars_per_loop
        step_beats = 4 * bars_per_loop
        chosen = _clean(grid_beats[best_phase::step_beats])
        # Too sparse for this track length: fall back one level at a time.
        if len(chosen) < 2 and step_beats > 4:
            chosen = _clean(grid_beats[best_phase::4])
            bars_per_loop = 1
        if len(chosen) < 2:
            chosen = _clean(grid_beats[best_phase::2])
        # Follow the active beat part only: don't cut through a silent
        # intro/outro where no percussion or bass was detected at all.
        active_hits = percussive or bass
        if active_hits and len(chosen) >= 2:
            active_start = min(active_hits) - beat_interval
            active_end = max(active_hits) + beat_interval * 2.0
            active = [c for c in chosen if active_start <= c <= active_end]
            if len(active) >= 2:
                chosen = active
        if len(chosen) >= 2:
            info["pattern_mode"] = "grid_phrase" if bars_per_loop > 1 else "grid_downbeats"
            info["downbeat_phase"] = best_phase
            return chosen, info

    # 3. Strong bass hits, snapped to the grid when there is one.
    if len(bass) >= 2:
        chosen = snap_cuts_to_grid(bass, grid_beats) if grid_beats else list(bass)
        chosen = _clean(chosen)
        if len(chosen) >= 2:
            info["pattern_mode"] = "bass_snapped"
            return chosen, info

    # 4. No grid: thin percussion to an even stride instead of every hit.
    if len(percussive) >= 2:
        gaps = [b - a for a, b in zip(percussive, percussive[1:]) if b > a]
        median_gap = float(np.median(gaps)) if gaps else 0.5
        stride = max(1, round(1.75 / median_gap)) if median_gap > 0 else 1
        chosen = _clean(percussive[::stride])
        if len(chosen) >= 2:
            info["pattern_mode"] = "percussive_even_stride"
            info["stride"] = stride
            return chosen, info
        info["pattern_mode"] = "percussive"
        return _clean(percussive), info

    if grid_beats:
        info["pattern_mode"] = "grid"
        return _clean(grid_beats), info
    return _clean(bass), info


def build_beat_montage(
    media_files: list[str],
    music_path: str,
    output_video: str,
    work_dir: str = "temp_montage",
    music_speed: float = 0.88,
    add_reverb: bool = True,
    clip_speed: float = 0.85,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    cut_mode: str = "bass",
    subtitle_path: str | None = None,
    clean_cuts: bool = False,
) -> dict:
    """Build a mixed-media montage synced to one uninterrupted music track."""
    if not media_files:
        raise ValueError("At least one photo or video is required.")
    if len(media_files) > MAX_BEATS + 1:
        media_files = media_files[: MAX_BEATS + 1]
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    master_audio = str(work / "master_audio.m4a")
    total_duration = prepare_music_track(music_path, master_audio, music_speed, add_reverb)
    if cut_mode == "motif":
        motif = find_repeating_music_cuts(master_audio)
        beats = motif["cut_times"]
    elif cut_mode == "bass":
        motif = None
        beats = _resolve_beat_cuts(master_audio)
    else:
        raise ValueError("cut_mode must be 'bass' or 'motif'.")
    # Keep beat-derived cuts, but never let a sparse beat detector collapse a
    # multi-photo album to one interval (which would use only media_files[0]).
    # Boundaries are frame-aligned so cumulative CFR rounding stays exact.
    boundaries = _build_montage_cut_boundaries(
        total_duration, beats, fps, minimum_segments=len(media_files)
    )
    intervals = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]
    segment_paths: list[str] = []
    segment_durations: list[float] = []
    # Keep the picture stable. The old tint/sharpen cycle could read as a
    # distracting flash when consecutive shots had different source colors.
    effect_cycle = ["none"]
    random.Random(len(media_files) * 7919 + len(intervals)).shuffle(effect_cycle)
    # Reference-style transitions: fast zoom impact plus directional whip/slide
    # motion. These are short beat accents, not slow slideshow dissolves.
    transition_cycle = [
        "zoomin", "smoothleft", "smoothright", "slideleft", "slideright",
    ]
    effect_index = 0
    last_effect_start = -EFFECT_COOLDOWN_SECONDS
    for index, (start, end) in enumerate(intervals):
        base_duration = end - start
        media = media_files[index % len(media_files)]
        is_image = Path(media).suffix.lower() in IMAGE_EXTS
        # Hard beat cuts: no overlap. The 0.28s overlap + xfade below was
        # smoothing every cut into a soft blend, hiding the beat edits.
        overlap = 0.0
        render_duration = base_duration + overlap
        effect = effect_cycle[effect_index % len(effect_cycle)]
        effect_index += 1
        last_effect_start = start
        segment = str(work / f"segment_{index:04d}.mp4")
        _render_beat_segment(
            media, segment, render_duration, width, height, fps, clip_speed,
            clip_offset=(index // len(media_files)) * 1.5,
            intro_tint=False,
            effect=effect,
            transition="none",
        )
        segment_paths.append(segment)
        segment_durations.append(render_duration)

    silent_path = work / "video_silent.mp4"
    if clean_cuts or len(segment_paths) > 32:
        concat_list = work / "clean_segments.txt"
        with concat_list.open("w", encoding="utf-8") as list_file:
            for path in segment_paths:
                escaped_path = str(Path(path).resolve()).replace("'", "'\\''")
                list_file.write(f"file '{escaped_path}'\n")
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", "-movflags", "+faststart", str(silent_path),
        ], timeout=1800)
    elif len(segment_paths) == 1:
        shutil.copyfile(segment_paths[0], silent_path)
    else:
        # Hard cuts on every beat: concat with NO xfade. The previous
        # xfade chain (zoomin/smoothleft/...) blended each cut over
        # ~0.2s, so the beat edits were invisible in the output.
        inputs: list[str] = []
        filters: list[str] = []
        for index, path in enumerate(segment_paths):
            inputs.extend(["-i", path])
            filters.append(
                f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={fps},format=yuv420p[v{index}]"
            )
        filters.append(
            "".join(f"[v{index}]" for index in range(len(segment_paths)))
            + f"concat=n={len(segment_paths)}:v=1:a=0[vout]"
        )
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            *inputs, "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(silent_path),
        ], timeout=1800)
    silent_video = str(silent_path)
    final_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", silent_video, "-i", master_audio, "-map", "0:v:0", "-map", "1:a:0",
    ]
    if subtitle_path:
        final_command.extend([
            "-vf", f"ass=filename='{_escape_filter_path(subtitle_path)}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        ])
    else:
        final_command.extend(["-c:v", "copy"])
    final_command.extend(["-c:a", "copy", "-shortest", "-movflags", "+faststart", output_video])
    _run(final_command, timeout=900)
    return {
        "output": output_video,
        "duration_sec": round(total_duration, 2),
        "beat_cuts": len(intervals) - 1,
        "beats": beats,
        "cut_mode": cut_mode,
        "detected_loop_sec": motif["loop_sec"] if motif else None,
        "pattern_confidence": motif["pattern_confidence"] if motif else None,
    }


def build_mixed_media_montage(
    media_files: list[str],
    music_path: str,
    output_video: str,
    work_dir: str = "temp_mixed_montage",
    music_speed: float = 0.88,
    add_reverb: bool = True,
    duration_per_image: float = 5.0,
    max_output_seconds: float = 60.0,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    cut_mode: str = "bass",
    subtitle_path: str | None = None,
) -> dict:
    """Render mixed photos and videos without shortening video source items.

    Each video is consumed once, in chronological order, for its complete
    usable duration (or until the soundtrack/output limit). Music beat
    boundaries split that sequential source timeline into cuts, rather than
    selecting repeated short excerpts from the video. Images occupy the
    configured still duration and can also be cut on soundtrack beats.
    """
    if not media_files:
        raise ValueError("At least one photo or video is required.")
    duration_per_image = max(0.5, float(duration_per_image))
    max_output_seconds = max(1.0, float(max_output_seconds))
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    master_audio = str(work / "master_audio.m4a")
    audio_duration = prepare_music_track(music_path, master_audio, music_speed, add_reverb)
    target_duration = min(audio_duration, max_output_seconds)
    if cut_mode == "motif":
        motif = find_repeating_music_cuts(master_audio)
        beats = motif["cut_times"]
    elif cut_mode == "bass":
        motif = None
        beats = _resolve_beat_cuts(master_audio)
    else:
        raise ValueError("cut_mode must be 'bass' or 'motif'.")

    # Videos are sliced on the beats and joined back IN ORDER (sequential
    # timeline below) - no motion-highlight jumping between excerpts.
    # _build_highlight_montage is kept for direct callers only.

    timeline: list[tuple[str, float]] = []
    remaining = target_duration
    for media in media_files:
        if remaining <= 0.05:
            break
        if Path(media).suffix.lower() in IMAGE_EXTS:
            item_duration = min(duration_per_image, remaining)
        else:
            item_duration = min(_get_duration(media), remaining)
        if item_duration > 0.05:
            timeline.append((media, item_duration))
            remaining -= item_duration
    if not timeline:
        raise RuntimeError("Could not create a usable mixed-media timeline.")

    # Turn the source-item timeline into sequential beat intervals. A video
    # that spans several beats is rendered from increasing source offsets, so
    # every original frame remains available exactly once.
    item_starts: list[float] = []
    cursor = 0.0
    for _, item_duration in timeline:
        item_starts.append(cursor)
        cursor += item_duration
    cut_points = sorted({
        round(point, 6)
        for point in [0.0, *beats, *(start + duration for start, (_, duration) in zip(item_starts, timeline)), cursor]
        if 0.0 <= point <= cursor
    })
    intervals = [
        (start, end) for start, end in zip(cut_points, cut_points[1:])
        if end - start > 1.0 / fps
    ]

    segment_paths: list[str] = []
    segment_durations: list[float] = []
    segment_item_indices: list[int] = []
    for index, (start, end) in enumerate(intervals):
        item_index = next(
            (
                candidate
                for candidate, (item_start, (_, item_duration)) in enumerate(zip(item_starts, timeline))
                if item_start <= start < item_start + item_duration
            ),
            len(timeline) - 1,
        )
        media, item_duration = timeline[item_index]
        source_offset = max(0.0, start - item_starts[item_index])
        segment = str(work / f"segment_{index:04d}.mp4")
        is_image = Path(media).suffix.lower() in IMAGE_EXTS
        _render_beat_segment(
            media, segment, end - start, width, height, fps,
            clip_speed=1.0,
            clip_offset=source_offset if not is_image else 0.0,
            intro_tint=False, effect="none", transition="none",
        )
        segment_paths.append(segment)
        segment_durations.append(end - start)
        segment_item_indices.append(item_index)

    silent_path = work / "video_silent.mp4"
    inputs: list[str] = []
    filters: list[str] = []
    for index, path in enumerate(segment_paths):
        inputs.extend(["-i", path])
        filters.append(
            f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={fps},format=yuv420p[v{index}]"
        )
    # First join beat slices belonging to the same source item with hard cuts.
    # This preserves every source interval. Transitions are applied only when
    # changing from one album item to the next, where a short overlap is safe.
    item_labels: list[str] = []
    item_durations: list[float] = []
    for item_index in range(len(timeline)):
        members = [
            segment_index
            for segment_index, owner in enumerate(segment_item_indices)
            if owner == item_index
        ]
        if not members:
            continue
        if len(members) == 1:
            item_labels.append(f"v{members[0]}")
        else:
            joined_label = f"item{item_index}"
            filters.append(
                "".join(f"[v{member}]" for member in members)
                + f"concat=n={len(members)}:v=1:a=0[{joined_label}]"
            )
            item_labels.append(joined_label)
        item_durations.append(sum(segment_durations[member] for member in members))

    current = item_labels[0]
    running_duration = item_durations[0]
    transition_cycle = ["zoomin", "smoothleft", "smoothright", "slideleft", "slideright"]
    for index in range(1, len(item_labels)):
        transition = transition_cycle[(index - 1) % len(transition_cycle)]
        overlap = min(0.28, item_durations[index] * 0.30, running_duration * 0.30)
        output_label = f"xf{index}"
        filters.append(
            f"[{current}][{item_labels[index]}]xfade=transition={transition}:duration={overlap:.3f}:"
            f"offset={max(0.0, running_duration - overlap):.3f}[{output_label}]"
        )
        current = output_label
        running_duration = running_duration - overlap + item_durations[index]

    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        *inputs, "-filter_complex", ";".join(filters), "-map", f"[{current}]",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent_path),
    ], timeout=1800)

    final_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(silent_path), "-i", master_audio,
        "-map", "0:v:0", "-map", "1:a:0",
    ]
    if subtitle_path:
        final_command.extend([
            "-vf", f"ass=filename='{_escape_filter_path(subtitle_path)}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        ])
    else:
        final_command.extend(["-c:v", "copy"])
    final_command.extend(["-c:a", "copy", "-shortest", "-movflags", "+faststart", output_video])
    _run(final_command, timeout=900)
    return {
        "output": output_video,
        "duration_sec": round(min(running_duration, target_duration), 2),
        "media_items": len(timeline),
        "transition_count": max(0, len(item_labels) - 1),
        "source_cut_count": max(0, len(intervals) - len(timeline)),
        "cut_mode": cut_mode,
    }
