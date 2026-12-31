"""HTTP job API for the tagvideo renderer.

TG_TAG talks to this service over HTTPS. The service never needs TG_TAG's
Telegram token, EC2 SSH key, or EC2 IP in the bot configuration.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from flask import Flask, jsonify, request, send_file

app = Flask(__name__)
ROOT = Path(os.getenv("VIDEO_JOBS_DIR", "/app/temp/http_jobs"))
ROOT.mkdir(parents=True, exist_ok=True)
TOKEN = os.getenv("VIDEO_ENGINE_TOKEN", "").strip()
MAX_UPLOAD_BYTES = int(os.getenv("VIDEO_MAX_UPLOAD_BYTES", str(1024 * 1024 * 1024)))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
executor = ThreadPoolExecutor(max_workers=int(os.getenv("VIDEO_WORKERS", "1")))
lock = threading.Lock()


def authorized() -> bool:
    supplied = request.headers.get("Authorization", "")
    return bool(TOKEN) and supplied == f"Bearer {TOKEN}"


def job_path(job_id: str) -> Path:
    if not job_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in job_id):
        raise ValueError("invalid job id")
    return ROOT / job_id


def cleanup_job_artifacts(directory: Path, keep: set[str]) -> None:
    """Remove uploaded inputs and render intermediates while retaining status/output."""
    for child in directory.iterdir():
        if child.name in keep:
            continue
        try:
            shutil.rmtree(child) if child.is_dir() else child.unlink()
        except OSError:
            pass


def cleanup_failed_jobs() -> None:
    """Clear failed jobs left by older workers, including disk-full attempts."""
    for directory in ROOT.iterdir():
        if not directory.is_dir():
            continue
        status_file = directory / "status.json"
        try:
            status = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if status.get("status") == "failed":
            shutil.rmtree(directory, ignore_errors=True)


cleanup_failed_jobs()


def run_job(job_id: str) -> None:
    directory = job_path(job_id)
    spec_path = directory / "job.json"
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        command = ["python", "remote_worker.py", "--spec", f"/app/temp/http_jobs/{job_id}/job.json"]
        worker_env = os.environ.copy()
        worker_env["VIDEO_JOB_STATUS_PATH"] = str(directory / "status.json")
        job_timeout = int(os.getenv("VIDEO_JOB_TIMEOUT", "0"))
        # A 4K Bible render can contain many independently encoded visual
        # segments followed by serial crossfades. Let it run to completion;
        # the generic timeout remains enabled for other operations.
        if spec.get("options", {}).get("bible_mode"):
            job_timeout = 0
        run_options = {
            "capture_output": True,
            "text": True,
            "env": worker_env,
        }
        # A non-positive timeout means that long renders are allowed to finish.
        # HTTP status/download requests still have their own network timeouts.
        if job_timeout > 0:
            run_options["timeout"] = job_timeout
        process = subprocess.run(command, **run_options)
        if process.returncode:
            raise RuntimeError((process.stderr or process.stdout)[-3000:])
        result = json.loads(process.stdout.strip().splitlines()[-1])
        output_name = Path(result["output"]).name
        if not (directory / output_name).is_file():
            raise RuntimeError("worker reported an output that does not exist")
        (directory / "status.json").write_text(json.dumps({"status": "complete", "output": output_name, "progress": 100, "message": "Render complete"}), encoding="utf-8")
        cleanup_job_artifacts(directory, {"job.json", "status.json", output_name})
    except Exception as exc:
        (directory / "status.json").write_text(json.dumps({"status": "failed", "error": str(exc)[-3000:]}), encoding="utf-8")
        cleanup_job_artifacts(directory, {"job.json", "status.json"})


def status_for(job_id: str) -> dict:
    directory = job_path(job_id)
    status_file = directory / "status.json"
    if not status_file.exists():
        return {"job_id": job_id, "status": "queued"}
    return {"job_id": job_id, **json.loads(status_file.read_text(encoding="utf-8"))}


@app.get("/health")
def health():
    return jsonify({"ok": True, "service": "tagvideo", "api": "v1"})


@app.post("/v1/ollama/api/chat")
def ollama_chat_proxy():
    """Relay authenticated chat requests to Ollama reachable by this host."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True)
    if payload is None:
        try:
            payload = json.loads(request.get_data(as_text=True))
        except (TypeError, ValueError):
            payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return jsonify({"error": "a JSON chat payload with messages is required"}), 400
    model = str(payload.get("model") or "")
    if not model or len(model) > 200 or payload.get("stream"):
        return jsonify({"error": "a valid model and stream=false are required"}), 400
    ollama_url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
    try:
        response = requests.post(
            f"{ollama_url}/api/chat",
            json=payload,
            timeout=max(30, int(os.getenv("OLLAMA_PROXY_TIMEOUT", "900"))),
        )
        return (response.content, response.status_code, {
            "Content-Type": response.headers.get("Content-Type", "application/json")
        })
    except requests.RequestException as exc:
        return jsonify({"error": f"Could not reach Ollama on the video host: {str(exc)[:500]}"}), 502



@app.post("/v1/music-detect")
def music_detect():
    """Run Librosa beat study + ShazamIO song ID on an uploaded audio file.

    TG_TAG delegates here so its Heroku slug stays small (Librosa pulls in
    numba/scipy/scikit-learn). Expects multipart: file=@audio.wav.
    Returns JSON: {"analysis": {...}|null, "song": {...}|null, "error": str}
    """
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "an audio file upload is required (field: file)"}), 400
    job_id = uuid.uuid4().hex
    directory = ROOT / f"music_{job_id}"
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded.filename).name or "audio.wav"
    audio_path = directory / safe_name
    report_path = directory / "report.json"
    try:
        uploaded.save(audio_path)
        command = ["python", "music_detect.py", "--input", str(audio_path), "--output", str(report_path)]
        timeout = int(os.getenv("MUSIC_DETECT_TIMEOUT", "300"))
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if process.returncode or not report_path.is_file():
            detail = (process.stderr or process.stdout or "music detection failed")[-1500:]
            return jsonify({"error": detail}), 502
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return jsonify(report)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Music detection timed out on tagvideo."}), 504
    except Exception as exc:
        return jsonify({"error": str(exc)[-1500:]}), 502
    finally:
        shutil.rmtree(directory, ignore_errors=True)

@app.post("/v1/jobs")
def create_job():
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    operation = (request.form.get("operation") or "").strip().lower()
    if operation not in {"render", "subtitle", "burn_subtitle", "upscale", "edit", "enhance", "join"}:
        return jsonify({"error": "operation must be render, subtitle, burn_subtitle, upscale, edit, enhance, or join"}), 400
    job_id = uuid.uuid4().hex
    directory = ROOT / job_id
    directory.mkdir(parents=True)
    saved = {}
    for field, uploaded in request.files.items():
        if not uploaded.filename:
            continue
        safe_name = Path(uploaded.filename).name
        destination = directory / safe_name
        uploaded.save(destination)
        saved[field] = safe_name
    if "input" not in saved and operation not in {"render", "join"}:
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify({"error": "an input file is required"}), 400
    if operation == "burn_subtitle" and (
        "captions" not in saved or Path(saved["captions"]).suffix.lower() != ".ass"
    ):
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify({"error": "burn_subtitle requires a captions ASS file"}), 400
    options = json.loads(request.form.get("options") or "{}")
    if operation == "render":
        media = [
            name for field, name in saved.items()
            if field.startswith("image") or field.startswith("media")
        ]
        if not media:
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "render requires at least one image or video file"}), 400
        saved["input"] = media[0]
        options["media"] = media
    if operation == "join":
        clips = [name for field, name in saved.items() if field.startswith("clip")]
        if len(clips) < 2:
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "join requires at least two clip files"}), 400
        saved["clips"] = clips
    spec = {"operation": operation, "files": saved, "options": options}
    (directory / "job.json").write_text(json.dumps(spec), encoding="utf-8")
    (directory / "status.json").write_text(json.dumps({"status": "processing"}), encoding="utf-8")
    executor.submit(run_job, job_id)
    return jsonify({"job_id": job_id, "status": "processing"}), 202


@app.get("/v1/jobs/<job_id>")
def get_job(job_id: str):
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    try:
        return jsonify(status_for(job_id))
    except ValueError:
        return jsonify({"error": "invalid job id"}), 400
    except FileNotFoundError:
        return jsonify({"error": "job not found"}), 404


@app.get("/v1/jobs/<job_id>/download")
def download_job(job_id: str):
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    try:
        status = status_for(job_id)
        if status.get("status") != "complete":
            return jsonify(status), 409
        output = job_path(job_id) / Path(status["output"]).name
        return send_file(output, as_attachment=True, download_name=output.name)
    except (ValueError, FileNotFoundError):
        return jsonify({"error": "result not found"}), 404
