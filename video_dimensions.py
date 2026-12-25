"""Resolution sizing that preserves the source aspect ratio.

4K output must never force media onto a fixed 3840x2160 canvas: padding adds
black bars and ``force_original_aspect_ratio=increase`` + crop cuts the
picture. Instead the source aspect ratio is kept and the longest edge is
scaled to 3840 px (4K) or 2560 px (2K), mirroring TG_TAG's helper.
"""

from __future__ import annotations

import json
import subprocess


def get_dimensions_for_aspect(
    source_width: int,
    source_height: int,
    resolution: str = "4k",
) -> tuple[int, int]:
    """Scale the source aspect ratio so its longest edge is 2560 or 3840 pixels."""
    width, height = int(source_width), int(source_height)
    resolution_name = str(resolution or "").strip().lower()
    max_edge = {"2k": 2560, "4k": 3840}.get(resolution_name)
    if width <= 0 or height <= 0 or max_edge is None:
        raise ValueError("Source dimensions must be positive and resolution must be 2k or 4k.")

    def nearest_even(value: float) -> int:
        return max(2, int(round(value / 2.0)) * 2)

    if width >= height:
        return max_edge, nearest_even(height * max_edge / width)
    return nearest_even(width * max_edge / height), max_edge


def probe_media_dimensions(media_path: str) -> tuple[int, int]:
    """Read display dimensions from an image/video, accounting for 90° rotation."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", media_path],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-800:] or "Could not inspect the source media dimensions.")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Could not read the source media dimensions.") from exc
    if width <= 0 or height <= 0:
        raise RuntimeError("The source media has invalid dimensions.")

    rotation = stream.get("tags", {}).get("rotate")
    for side_data in stream.get("side_data_list", []):
        if side_data.get("rotation") is not None:
            rotation = side_data["rotation"]
            break
    try:
        if rotation is not None and abs(round(float(rotation))) % 180 == 90:
            width, height = height, width
    except (TypeError, ValueError):
        pass
    return width, height
