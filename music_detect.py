"""Music detection worker for tagvideo: Librosa beat study + ShazamIO song ID.

This module runs on the tagvideo host (not TG_TAG) so TG_TAG's Heroku slug
stays small. TG_TAG uploads a short WAV and receives a JSON report.

Usage:
    python music_detect.py --input audio.wav --output report.json

The report JSON contains:
    analysis: duration, BPM, beat/onset counts + timestamps, music activity
    song:     Shazam match (title/artist/album/url/cover) or null
    error:    optional error string when a step failed
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

try:  # Optional at import time; clear errors are raised per-step instead.
    import librosa
except ImportError:  # pragma: no cover
    librosa = None  # type: ignore[assignment]

try:  # Optional at import time.
    from shazamio import Shazam
except ImportError:  # pragma: no cover
    Shazam = None  # type: ignore[assignment,misc]


def _tempo_float(tempo: Any) -> float:
    """Librosa >=0.10 returns an array, 1.x returns a float - handle both."""
    try:
        return float(tempo[0])  # type: ignore[index]
    except (TypeError, IndexError, KeyError):
        return float(tempo)


def analyze_music(path: str | Path, *, sr: int = 22050) -> dict[str, Any]:
    """Analyze an audio file with Librosa (BPM, beats, onsets, activity)."""
    if librosa is None:
        raise RuntimeError("Librosa is not installed on tagvideo. Add 'librosa' to tagvideo/requirements.txt and redeploy.")
    path = str(path)
    y, sr = librosa.load(path, sr=sr, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr)) if len(y) else 0.0

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    bpm = _tempo_float(tempo)
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beats, sr=sr)] if len(beats) else []
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    onset_times = [round(float(t), 3) for t in onsets]

    rms = float(librosa.feature.rms(y=y)[0].mean()) if len(y) else 0.0
    onset_density = (len(onset_times) / duration) if duration > 0 else 0.0
    energy_score = min(1.0, rms * 6.0)
    density_score = min(1.0, onset_density / 3.0)
    music_pct = round(100.0 * (0.5 * energy_score + 0.5 * density_score), 1) if duration else 0.0

    return {
        "duration_seconds": round(duration, 2),
        "bpm": round(bpm, 1),
        "beat_count": len(beat_times),
        "beats": beat_times,
        "onset_count": len(onset_times),
        "onsets": onset_times,
        "music_activity_percent": music_pct,
        "has_music": bool(bpm > 0 or len(onset_times) >= 3),
    }


async def identify_song(path: str | Path) -> dict[str, Any] | None:
    """Fingerprint audio with ShazamIO. Returns track info or ``None``."""
    if Shazam is None:
        raise RuntimeError("ShazamIO is not installed on tagvideo. Add 'shazamio' to tagvideo/requirements.txt and redeploy.")
    shazam = Shazam()
    try:
        result = await asyncio.wait_for(shazam.recognize(str(path)), timeout=60)
    finally:
        try:
            await shazam.close()
        except Exception:
            pass
    track = (result or {}).get("track") if isinstance(result, dict) else None
    if not track:
        return None
    sections = track.get("sections") or []
    album = ""
    if sections:
        metadata = sections[0].get("metadata") or []
        if metadata:
            album = str(metadata[0].get("text") or "")
    return {
        "title": str(track.get("title") or "").strip(),
        "artist": str(track.get("subtitle") or "").strip(),
        "album": album,
        "shazam_url": str(track.get("url") or "").strip(),
        "cover": str((track.get("images") or {}).get("coverart") or "").strip(),
    }


async def build_report(path: str | Path) -> dict[str, Any]:
    """Run Librosa analysis + Shazam identification; never raises."""
    report: dict[str, Any] = {"analysis": None, "song": None, "error": ""}
    errors: list[str] = []
    try:
        report["analysis"] = await asyncio.to_thread(analyze_music, str(path))
    except Exception as exc:  # keep going: song ID may still succeed
        errors.append(f"Beat analysis failed: {exc}")
    try:
        report["song"] = await identify_song(path)
    except Exception as exc:  # keep going: beat report may still succeed
        errors.append(f"Song identification failed: {exc}")
    report["error"] = " ".join(errors)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="tagvideo music detection worker")
    parser.add_argument("--input", required=True, help="Audio file to analyze (WAV recommended)")
    parser.add_argument("--output", required=True, help="Where to write the JSON report")
    args = parser.parse_args()
    report = asyncio.run(build_report(args.input))
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": args.output}))


if __name__ == "__main__":
    main()
