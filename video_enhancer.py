"""FFmpeg visual enhancement and transformation filter builder."""
from __future__ import annotations


def build_enhance_filter(
    width: int,
    height: int,
    *,
    preset: str = "cinema_warm",
    zoom: float = 1.06,
    mirror: bool = False,
) -> str:
    """Return a subtle cinematic FFmpeg video filter chain."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if zoom < 1.0:
        raise ValueError("zoom must be at least 1.0")

    scale_w = int(round(width * zoom))
    scale_h = int(round(height * zoom))
    scale_w += scale_w % 2
    scale_h += scale_h % 2

    parts = [
        f"scale={scale_w}:{scale_h}:force_original_aspect_ratio=increase",
        f"crop={width}:{height}",
        "setsar=1",
    ]
    if mirror:
        parts.append("hflip")

    presets = {
        "cinema_warm": [
            "eq=contrast=1.07:brightness=0.01:saturation=1.10:gamma=1.02",
            "colorbalance=rs=0.04:gs=0.01:bs=-0.04:rm=0.03:bm=-0.03",
            "unsharp=5:5:0.45:5:5:0.0",
            "vignette=PI/6",
            "noise=alls=4:allf=t+u",
        ],
        "crisp": [
            "eq=contrast=1.06:brightness=0.0:saturation=1.08",
            "unsharp=5:5:0.6:5:5:0.0",
            "noise=alls=3:allf=t+u",
        ],
        "dark_room": [
            "eq=contrast=1.05:brightness=-0.04:saturation=0.92:gamma=0.95",
            "colorbalance=rs=0.03:bs=-0.02:rm=0.02:bm=-0.02",
            "vignette=PI/4.5",
            "noise=alls=5:allf=t+u",
        ],
    }
    parts.extend(presets.get(preset, presets["cinema_warm"]))
    parts.append("format=yuv420p")
    return ",".join(parts)


def strip_metadata_flags() -> list[str]:
    """Remove source metadata and write fresh MP4 container headers."""
    return ["-map_metadata", "-1", "-fflags", "+bitexact", "-movflags", "+faststart"]
