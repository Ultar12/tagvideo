"""Optional Ollama Gemma 4 image captioning for narration-to-image matching."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Iterable

import requests

logger = logging.getLogger(__name__)
DEFAULT_OLLAMA_URL = "http://localhost:11434"
MODEL = "gemma4:e4b"


def _cache_key(path: str) -> str:
    source = Path(path)
    stat = source.stat()
    digest = hashlib.sha256()
    digest.update(str(source.resolve()).encode("utf-8"))
    digest.update(str(stat.st_size).encode("ascii"))
    digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def _settings() -> tuple[str, str, dict[str, int]]:
    base_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    # Bible image study intentionally uses Gemma 4B only; smaller models are
    # not substituted because biblical-era visual accuracy is the priority.
    model = MODEL
    options = {
        "num_ctx": int(os.environ.get("GEMMA_MATCHER_NUM_CTX", "2048")),
        "num_predict": int(os.environ.get("GEMMA_MATCHER_NUM_PREDICT", "40")),
        "num_thread": int(os.environ.get("GEMMA_MATCHER_NUM_THREAD", "8")),
    }
    return base_url, model, options


def caption_images(
    image_paths: Iterable[str],
    cache_path: str | Path | None = None,
) -> dict[str, str]:
    """Caption images once with Gemma, reusing a JSON cache on later renders.

    Ollama is optional. If it is unavailable or a caption request fails, an
    empty mapping is returned so the existing embedding matcher remains the
    safe fallback and rendering is never blocked.
    """
    paths = [str(path) for path in image_paths]
    if not paths:
        return {}
    base_url, model, options = _settings()
    cache_file = Path(cache_path) if cache_path else None
    cached: dict[str, dict[str, str]] = {}
    if cache_file and cache_file.is_file():
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cached = raw
        except (OSError, ValueError):
            logger.warning("Ignoring unreadable Gemma caption cache %s", cache_file)

    result: dict[str, str] = {}
    pending: list[tuple[str, str]] = []
    for path in paths:
        try:
            key = _cache_key(path)
        except OSError:
            continue
        entry = cached.get(key)
        if isinstance(entry, dict) and entry.get("path") == path and entry.get("caption"):
            result[path] = str(entry["caption"]).strip()
        else:
            pending.append((path, key))

    if pending:
        try:
            requests.get(f"{base_url}/api/tags", timeout=2).raise_for_status()
        except Exception as exc:
            logger.info("Ollama/Gemma unavailable; using embedding-only image matching: %s", exc)
            return result

    for index, (path, key) in enumerate(pending, start=1):
        try:
            encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "options": options,
                    "messages": [{
                        "role": "user",
                        "content": (
                            "Describe what is in this image in one short sentence for Bible video "
                            "matching: characters, action, setting, and lighting. No extra commentary."
                        ),
                        "images": [encoded],
                    }],
                },
                timeout=180,
            )
            response.raise_for_status()
            caption = str(response.json().get("message", {}).get("content", "")).strip()
            if not caption:
                continue
            result[path] = caption
            cached[key] = {"path": path, "caption": caption}
            logger.info("Gemma captioned image %d/%d: %s", index, len(pending), Path(path).name)
        except Exception as exc:
            logger.warning("Gemma could not caption %s: %s", path, exc)

    try:
        requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=15,
        )
    except Exception:
        pass

    if cache_file and cached:
        try:
            cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write Gemma caption cache %s: %s", cache_file, exc)
    return result
