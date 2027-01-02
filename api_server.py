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
        # Remotion story/character renders are likewise long-running (minutes
        # per scene on CPU); a hard job timeout would kill them mid-render.
        if spec.get("options", {}).get("bible_mode") or spec.get("operation") in {"story", "character"}:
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
    if operation not in {"render", "subtitle", "burn_subtitle", "upscale", "edit", "enhance", "join", "story", "character", "story_cues"}:
        return jsonify({"error": "operation must be render, subtitle, burn_subtitle, upscale, edit, enhance, join, story, character, or story_cues"}), 400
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
    if "input" not in saved and operation not in {"render", "join", "story", "character", "story_cues"}:
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify({"error": "an input file is required"}), 400
    if operation == "burn_subtitle" and (
        "captions" not in saved or Path(saved["captions"]).suffix.lower() != ".ass"
    ):
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify({"error": "burn_subtitle requires a captions ASS file"}), 400
    options = json.loads(request.form.get("options") or "{}")
    if operation == "story":
        # TG_TAG plans on Heroku (LLM + vision + TTS) and sends the finished
        # plan here; EC2 only renders. Require master audio + the plan JSON.
        if "audio" not in saved:
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "story requires a master audio file (field: audio)"}), 400
        if not isinstance(options.get("plan"), dict) or not options["plan"].get("scenes"):
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "story requires options.plan with scenes (planned by TG_TAG)"}), 400
        image_fields = [f for f in saved if f.startswith("image")]
        if not image_fields:
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "story requires at least one image file (fields: image0, image1, ...)"}), 400
        # Logical image names ride in options so filenames cannot collide.
        names = options.get("image_names") or []
        if not isinstance(names, list) or len(names) != len(image_fields):
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "story requires options.image_names matching the uploaded images"}), 400
        options["image_files"] = {str(n): saved[f] for f, n in zip(sorted(image_fields), names)}
    if operation == "character":
        if "audio" not in saved:
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "character requires a master audio file (field: audio)"}), 400
        if not isinstance(options.get("plan"), dict) or not options["plan"].get("beats"):
            shutil.rmtree(directory, ignore_errors=True)
            return jsonify({"error": "character requires options.plan with beats (planned by TG_TAG)"}), 400
    if operation == "story_cues" and "audio" not in saved:
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify({"error": "story_cues requires an audio file (field: audio)"}), 400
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


# ---------------------------------------------------------------------------
# AI endpoints (Instructor structured outputs) + RAG
#   endpoint_ai.py -> shared Instructor engine (client/model/retries/cap)
#   ai_chat.py     -> general /ai chat (Telegram /ai + UI chat) ONLY
#   novel_ai.py    -> novel drafting/outline/proofread/RAG-ask ONLY
#   rag_store.py   -> chunk/embed/retrieve
# ---------------------------------------------------------------------------
def _novel_error(exc: Exception, status: int = 502):
    return jsonify({"error": str(exc)[-1500:], "type": type(exc).__name__}), status


def _rag_hits(collection: str, query: str, top_k: int) -> list[dict]:
    from rag_store import RagCollection

    coll = RagCollection(collection)
    if not coll.load():
        raise FileNotFoundError(f"RAG collection '{collection}' not found; index it first")
    return coll.search(query, top_k=top_k)


@app.get("/v1/novel/status")
def novel_status():
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    import endpoint_ai
    from rag_store import list_collections

    return jsonify({
        "ok": True,
        "backend": endpoint_ai.backend(),
        "model": endpoint_ai.MODEL,
        "instructor": True,
        "sampling": {
            "temperature": endpoint_ai.TEMPERATURE,
            "creative_temperature": endpoint_ai.CREATIVE_TEMPERATURE,
            "top_p": endpoint_ai.TOP_P,
            "top_k": endpoint_ai.TOP_K,
            "frequency_penalty": endpoint_ai.FREQUENCY_PENALTY,
            "presence_penalty": endpoint_ai.PRESENCE_PENALTY,
            "validate_passes": endpoint_ai.VALIDATE_PASSES,
            "grounding_native_gemini": endpoint_ai.GROUNDING_ENABLED,
        },
        "modules": {"engine": "endpoint_ai", "novel": "novel_ai", "ai_chat": "ai_chat"},
        "rag_collections": list_collections(),
        "chat_memory": _chat_memory_status(),
        "web_search": _web_search_status(),
    })


def _web_search_status() -> dict:
    try:
        import web_search

        return {
            "enabled": web_search.search_enabled(),
            "provider": web_search.configured_provider(),
            "max_results": web_search.max_results(),
        }
    except Exception:  # noqa: BLE001
        return {"enabled": False}


def _chat_memory_status() -> dict:
    try:
        import chat_memory

        return {
            "enabled": chat_memory.memory_enabled(),
            "database": str(chat_memory.database_path()),
            "max_turns": chat_memory.max_turns(),
        }
    except Exception:  # noqa: BLE001
        return {"enabled": False}


@app.get("/v1/ai/memory")
@app.post("/v1/ai/memory")
def ai_memory():
    """Inspect or clear a saved /ai conversation (auth required)."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    import chat_memory

    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        key = chat_memory.normalize_key(
            payload.get("conversation_key"),
            payload.get("chat_id") or payload.get("chatId"),
        )
        if not key:
            return jsonify({"error": "conversation_key or chat_id is required"}), 400
        chat_memory.reset_conversation(key)
        return jsonify({"ok": True, "memory_key": key, "cleared": True})
    key = chat_memory.normalize_key(
        request.args.get("conversation_key"),
        request.args.get("chat_id") or request.args.get("chatId"),
    )
    if not key:
        return jsonify({"error": "conversation_key or chat_id is required"}), 400
    return jsonify({"memory_key": key, "history": chat_memory.get_history(key)})


@app.post("/v1/ai/chat")
def ai_chat():
    """General /ai chat (Telegram /ai + browser UI) as structured output.

    Accepts OpenAI-style ``messages`` plus optional persistent memory and
    RAG grounding. With ``conversation_key`` (or ``chat_id``), saved turns
    are loaded from the chat-memory database, merged with any history the
    caller sent, and the new exchange is stored after answering, so the
    endpoint remembers across restarts. ``resetHistory=true`` clears the
    stored conversation first. RAG grounding:
    ``collection`` + ``top_k`` retrieve passages for the last user message
    and inject them in the middle of the prompt (critical instructions and
    the user's latest question stay first/last — lost-in-the-middle guard).
    Returns a ChatReply: {answer, follow_up_questions, used_context,
    memory_key}.
    Implemented by ai_chat.py (general chat only — no novel logic).
    """
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "messages (non-empty list) is required"}), 400
    import chat_memory

    memory_key = chat_memory.normalize_key(
        payload.get("conversation_key"), payload.get("chat_id") or payload.get("chatId")
    )
    reset_history = payload.get("resetHistory")
    reset_history = reset_history is True or str(reset_history).lower() in {"1", "true", "yes"}
    if memory_key and reset_history:
        chat_memory.reset_conversation(memory_key)
    # Safety-net token cap: ~4 chars/token, default 12k tokens of history.
    max_chars = int(os.getenv("AI_CHAT_MAX_TOKENS", "12000")) * 4
    cleaned: list[dict] = []
    total = 0
    for msg in messages[-40:]:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip()
        content = str(msg.get("content") or "").strip()
        if role not in {"system", "user", "assistant"} or not content:
            continue
        total += len(content)
        if total > max_chars:
            break
        cleaned.append({"role": role, "content": content})
    if not cleaned or cleaned[-1]["role"] != "user":
        return jsonify({"error": "messages must end with a user message"}), 400
    if memory_key and not reset_history:
        stored = chat_memory.get_history(memory_key)
        if stored:
            system_msgs = [m for m in cleaned if m["role"] == "system"]
            chat_msgs = [m for m in cleaned if m["role"] != "system"]
            merged = chat_memory.merge_history(stored, chat_msgs)
            cleaned = system_msgs + merged
    try:
        import ai_chat as ai_chat_module

        hits: list[dict] = []
        collection = str(payload.get("collection") or "").strip()
        if collection:
            hits = _rag_hits(collection, cleaned[-1]["content"],
                             int(payload.get("top_k") or 4))
        if hits:
            passages = "\n\n".join(
                f"[{h.get('chunk_id')}] {h.get('text', '')}" for h in hits
            )
            cleaned.insert(
                len(cleaned) - 1,
                {"role": "system",
                 "content": f"Relevant retrieved passages (use only if helpful):\n{passages}"},
            )
        # Live web search (web_search.py): searched outside the model call
        # and injected as cited context, so current/external facts are
        # grounded even when Gemini's native search quota is exhausted.
        # ``search`` payload flag: true = always, false = never, absent =
        # auto (only when the prompt looks like it needs live facts).
        web_results: list[dict] = []
        search_flag = payload.get("search")
        if search_flag is None:
            search_explicit = None
        elif search_flag is True or str(search_flag).lower() in {"1", "true", "yes"}:
            search_explicit = True
        elif search_flag is False or str(search_flag).lower() in {"0", "false", "no"}:
            search_explicit = False
        else:
            search_explicit = None
        if search_explicit is not False:
            try:
                import web_search as _web_search

                # Structured ground truth first: for a live-score question
                # naming both teams, ESPN's scoreboard (football_scores.py)
                # beats every web preview snippet, which only says
                # "scheduled for 5:30 PM today" even mid-match.
                _fixture = None
                try:
                    _fixture = _web_search.sports_fixture_context(
                        cleaned[-1]["content"],
                        [
                            {"role": m.get("role"), "content": m.get("content")}
                            for m in cleaned[:-1]
                            if m.get("role") in {"user", "assistant"}
                        ],
                    )
                except Exception:  # noqa: BLE001 - fixture lookup is best-effort
                    _fixture = None
                if _fixture is not None:
                    web_results = [_web_search.fixture_result(_fixture)]
                elif _web_search.should_search(
                    cleaned[-1]["content"], explicit=search_explicit
                ):
                    # TG_TAG may forward its own Tavily key per-request
                    # (SHARE_TAVILY_KEY_WITH_ENDPOINT=1 on TG_TAG) so EC2
                    # reuses the same key without separate EC2 config.
                    # Used only for this call; never stored or logged.
                    forwarded_key = str(payload.get("tavily_api_key") or "").strip() or None
                    _history_for_search = [
                        {"role": m.get("role"), "content": m.get("content")}
                        for m in cleaned[:-1]
                        if m.get("role") in {"user", "assistant"}
                    ]
                    web_results = _web_search.search_web(
                        _web_search.build_search_query(
                            cleaned[-1]["content"], _history_for_search
                        ),
                        tavily_api_key=forwarded_key,
                    )
            except Exception as exc:  # noqa: BLE001 - search must never break chat
                app.logger.warning("Web search skipped: %s", str(exc)[:200])
                web_results = []
        if web_results:
            context_text = _web_search.format_search_context(
                web_results, query=cleaned[-1]["content"]
            )
            cleaned.insert(
                len(cleaned) - 1,
                {"role": "system",
                 "content": f"{context_text}\n\n{_web_search.SEARCH_CONTEXT_RULES}"},
            )
        # Deterministic short-circuit: a known fixture's score/status is a
        # fact, not something to ask a model to paraphrase from previews.
        # Answer directly and skip the model call entirely.
        try:
            import football_scores as _football_scores

            _direct = locals().get("_fixture") if search_explicit is not False else None
        except Exception:  # noqa: BLE001 - lookup must never break chat
            _direct = None
        if _direct is not None:
            _direct_answer = _football_scores.format_fixture_answer(_direct)
            result = ai_chat_module.ChatReply(answer=_direct_answer, used_context=True)
            try:
                import web_search as _ws_strip

                result.answer = _ws_strip.strip_citation_markers(result.answer or "")
            except Exception:  # noqa: BLE001
                pass
            if memory_key:
                chat_memory.remember_turn(
                    memory_key, cleaned[-1]["content"], result.answer
                )
            return jsonify({**result.model_dump(), "context_chunks": hits,
                            "web_results": web_results,
                            "memory_key": memory_key or None})
        result = ai_chat_module.chat_structured(
            cleaned, model=payload.get("model") or None,
            used_context=bool(hits or web_results),
        )
        # Normal-chat answers: no [1]/[1, 5] markers, no Sources list.
        # The prompt already forbids them; strip any strays so Telegram
        # /ai and the browser UI never show them.
        try:
            import web_search as _ws_strip

            result.answer = _ws_strip.strip_citation_markers(result.answer or "")
        except Exception:  # noqa: BLE001 - cleanup must never break chat
            pass
        if memory_key:
            chat_memory.remember_turn(
                memory_key, cleaned[-1]["content"], result.answer
            )
        return jsonify({**result.model_dump(), "context_chunks": hits,
                        "web_results": web_results,
                        "memory_key": memory_key or None})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.post("/v1/novel/extract")
def novel_extract():
    """Instructor structured extraction (reference example: receipt schema)."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        import novel_ai

        result = novel_ai.extract_receipt(text, model=payload.get("model") or None)
        return jsonify(result.model_dump())
    except Exception as exc:  # noqa: BLE001 - surface upstream/model errors clearly
        return _novel_error(exc)


@app.post("/v1/novel/outline")
def novel_outline():
    """Structured chapter outline; optionally RAG-grounded in a collection."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    premise = str(payload.get("premise") or "").strip()
    if not premise:
        return jsonify({"error": "premise is required"}), 400
    try:
        import novel_ai

        hits: list[dict] = []
        collection = str(payload.get("collection") or "").strip()
        if collection:
            hits = _rag_hits(collection, premise, int(payload.get("top_k") or 4))
        result = novel_ai.outline_chapter(premise, context_chunks=hits,
                                          model=payload.get("model") or None)
        return jsonify({"outline": result.model_dump(), "context_chunks": hits})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.post("/v1/novel/draft")
def novel_draft():
    """Structured chapter draft (Instructor NovelDraft schema).

    Accepts premise + optional beat outline (TG_TAG chapter_plan dict or a
    ChapterOutline), chapter_number/assigned_title, word-range hints, a
    word-count correction note, system_prompt, and RAG collection/top_k.
    With ``mode="proofread"`` + ``draft`` dict, returns a proofread draft
    in the same schema instead of generating fresh prose.
    """
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    try:
        import novel_ai

        model = payload.get("model") or None
        if str(payload.get("mode") or "").strip().lower() == "proofread":
            draft_data = payload.get("draft")
            if not isinstance(draft_data, dict):
                return jsonify({"error": "proofread mode requires a draft dict"}), 400
            draft_obj = novel_ai.NovelDraft(**draft_data)
            result = novel_ai.proofread_chapter(
                draft_obj,
                min_words=payload.get("min_words"),
                max_words=payload.get("max_words"),
                model=model,
            )
            return jsonify({"draft": result.model_dump(), "context_chunks": []})

        premise = str(payload.get("premise") or "").strip()
        if not premise:
            return jsonify({"error": "premise is required"}), 400
        outline = payload.get("outline") if isinstance(payload.get("outline"), dict) else None
        hits: list[dict] = []
        collection = str(payload.get("collection") or "").strip()
        if collection:
            hits = _rag_hits(collection, premise, int(payload.get("top_k") or 4))
        result = novel_ai.draft_chapter(
            premise,
            outline=outline,
            context_chunks=hits,
            model=model,
            chapter_number=payload.get("chapter_number"),
            assigned_title=payload.get("assigned_title") or None,
            system_prompt=str(payload.get("system_prompt") or "") or None,
            min_words=payload.get("min_words"),
            max_words=payload.get("max_words"),
            target_words=payload.get("target_words"),
            correction=str(payload.get("correction") or "") or None,
        )
        return jsonify({"draft": result.model_dump(), "context_chunks": hits})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.post("/v1/rag/index")
def rag_index():
    """Index documents into a collection: chunk -> embed -> store vectors."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    collection = str(payload.get("collection") or "").strip()
    documents = payload.get("documents")
    if not collection:
        return jsonify({"error": "collection is required"}), 400
    if not isinstance(documents, list) or not documents:
        return jsonify({"error": "documents (non-empty list) is required"}), 400
    try:
        from rag_store import RagCollection

        info = RagCollection(collection).index_documents(documents)
        return jsonify(info)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.post("/v1/rag/search")
def rag_search():
    """Retrieve top-k chunks for a query without calling the LLM."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    collection = str(payload.get("collection") or "").strip()
    query = str(payload.get("query") or "").strip()
    if not collection or not query:
        return jsonify({"error": "collection and query are required"}), 400
    try:
        hits = _rag_hits(collection, query, int(payload.get("top_k") or 4))
        return jsonify({"collection": collection, "query": query, "hits": hits})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.post("/v1/rag/ask")
def rag_ask():
    """RAG answer: retrieve top-k chunks, then structured Instructor answer."""
    if not authorized():
        return jsonify({"error": "unauthorized"}), 401
    payload = request.get_json(silent=True) or {}
    collection = str(payload.get("collection") or "").strip()
    question = str(payload.get("question") or payload.get("query") or "").strip()
    if not collection or not question:
        return jsonify({"error": "collection and question are required"}), 400
    try:
        import novel_ai

        hits = _rag_hits(collection, question, int(payload.get("top_k") or 4))
        result = novel_ai.answer_from_rag(question, hits, model=payload.get("model") or None)
        return jsonify({"answer": result.model_dump(), "hits": hits})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:  # noqa: BLE001
        return _novel_error(exc)


@app.get("/ui")
def novel_ui():
    """Minimal browser UI for the novel/RAG endpoints (token kept server-side
    via the page's own fetch is not possible without exposing it, so the UI
    asks the operator to paste the token once and stores it in sessionStorage)."""
    return send_file(Path(__file__).resolve().parent / "novel_ui.html")
