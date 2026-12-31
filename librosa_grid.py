"""Shared Librosa beat-grid helper (copied into TG_TAG and tagvideo)."""
from __future__ import annotations
from typing import Any

try:
    import librosa
except ImportError:
    librosa = None

def _tempo_float(tempo: Any) -> float:
    try:
        return float(tempo[0])
    except (TypeError, IndexError, KeyError):
        return float(tempo)

def analyze_beat_grid(audio_path: str, *, sr: int = 22050) -> dict[str, Any]:
    """Study the musical grid with Librosa: BPM, downbeats, beat frames.

    Returns {"bpm": float, "beats": [sec...], "downbeats": [sec...]}.
    Downbeats are estimated by grouping beats in 4s (best effort when the
    phase is unknown); empty lists when Librosa is unavailable or no
    clear tempo is found. Callers must fall back to their own detector.
    """
    if librosa is None:
        return {"bpm": 0.0, "beats": [], "downbeats": []}
    try:
        y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
        if len(y) == 0:
            return {"bpm": 0.0, "beats": [], "downbeats": []}
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        bpm = _tempo_float(tempo)
        beats = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)] if len(beat_frames) else []
        downbeats = beats[::4] if len(beats) >= 4 else []
        return {"bpm": round(bpm, 2), "beats": beats, "downbeats": downbeats}
    except Exception:
        return {"bpm": 0.0, "beats": [], "downbeats": []}

def snap_cuts_to_grid(cut_times: list[float], grid_beats: list[float], *, max_shift_sec: float = 0.09) -> list[float]:
    """Snap each detected bass/percussive hit to the nearest Librosa grid
    beat when within max_shift_sec; otherwise keep the original hit.
    Preserves order and spacing (duplicates removed, order kept)."""
    if not grid_beats or not cut_times:
        return list(cut_times)
    snapped: list[float] = []
    for cut in cut_times:
        nearest = min(grid_beats, key=lambda b: abs(b - cut))
        snapped.append(round(nearest, 3) if abs(nearest - cut) <= max_shift_sec else round(float(cut), 3))
    out: list[float] = []
    for t in snapped:
        if not out or t > out[-1]:
            out.append(t)
    return out
