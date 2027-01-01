# tagvideo HTTP video engine

`tagvideo` runs the video renderer on an EC2 server. TG_TAG connects to it through an authenticated HTTP endpoint. TG_TAG does not need the EC2 SSH key after deployment.

## One-command setup on a fresh Ubuntu EC2 server

After connecting to the server, run:

```bash
git clone https://github.com/Ultar12/tagvideo.git ~/tagvideo
cd ~/tagvideo
chmod +x install-and-start.sh
./install-and-start.sh
```

`install-and-start.sh` installs Docker, Docker Compose, FFmpeg, fonts, and Ollama; enables both services at boot; pulls the configured Ollama model (`gemma4:e4b` by default); creates `.env` with a random `VIDEO_ENGINE_TOKEN` if it does not already exist; builds and starts the container; and waits for `/health` to become ready. The model download is about 6.5 GB and is reused on later runs. It is safe to run again after pulling updates.

After it succeeds, copy the generated token from `~/tagvideo/.env`, expose the service through HTTPS, and configure TG_TAG with the HTTPS endpoint and the same token:

```env
VIDEO_ENGINE_URL=https://your-tagvideo-host.example.com
VIDEO_ENGINE_TOKEN=the-value-from-tagvideo-.env
```

The authenticated `POST /v1/jobs` endpoint accepts `operation=join` for video clips, `operation=render` for image/video sequences, `operation=subtitle` for remote transcription plus subtitle burn-in, and `operation=burn_subtitle` to burn a Heroku-generated `.ass` captions file without running Whisper on tagvideo. TG_TAG's `/subtitle` command transcribes on Heroku, then sends the source video and ASS captions to tagvideo for rendering. TG_TAG exposes video joining through `/edit`: use `/edit t` for 2160x3840 4K TikTok portrait or `/edit yt` for 3840x2160 4K YouTube landscape; bare `/edit` keeps the first clip's aspect ratio. Send 2 or more clips in order, optionally upload a music or voiceover track, then send `/done` for sharp action cuts or `/done story` for documentary pacing. Add `t`, `yt`, `tts`, or `mute` to `/done` as needed. Spoken audio is transcribed remotely with cached Whisper tiny word timestamps and burned in as crisp white, outlined PNG captions along the bottom of the video. `/done mute` produces a silent video but still transcribes the original clip audio and burns in the subtitles. The finished video is returned to the Telegram chat.

## Story / character rendering for TG_TAG (`/story`, `/manim`)

TG_TAG on Heroku stays lightweight: it collects prompt/script/images/audio,
voices TTS, studies images with a vision LLM and plans dialogue/scenes/beats.
All heavy work — Whisper and Remotion rendering — runs **here on EC2**,
because Heroku dynos have a small slug/RAM and an ephemeral disk wiped on
restart (Chrome Headless Shell, Manim and Whisper models cannot live there).

New `POST /v1/jobs` operations (same Bearer auth):

- `operation=story_cues` — multipart field `audio`. Returns `story_cues.json`
  (`{"cues": [{"start","end","text"}, ...]}`); TG_TAG plans scenes from the cues.
- `operation=story` — fields `audio` + `image0`, `image1`, … and options
  `{plan: {scenes: [...]}, timed_lines: [...], canvas: "9:16"|"16:9"|..., image_names: [...matching the images...], caption_mode: "none"}`.
  `image_names` are the logical names (`background`, `police_talk`, …) so
  filenames cannot collide. Renders the Remotion `StoryVideo` composition.
- `operation=character` — fields `audio` + optional `image`, options
  `{plan: {beats: [...]}, cues: [...], canvas/width/height}`. Renders the
  Remotion `CharacterVideo` composition (single-character `/manim`).

`story`/`character` jobs are exempt from `VIDEO_JOB_TIMEOUT` (CPU Remotion
renders take minutes). The Docker image now installs Node 22, runs
`npm install` for the copied Remotion deps, runs `npx remotion browser
ensure`, and includes the Manim fallback (`pip manim` + cairo/pango libs).
Redeploy after pulling:

```bash
cd ~/tagvideo
git pull
docker compose up -d --build
```

The first story/character render downloads Chrome Headless Shell once
(~150 MB) inside the container and reuses it on later renders/restarts.

## Bible image study and timing

Bible photo changes are guided by the supplied voiceover visual matches, then
grouped into roughly 8-second holds (usually 7–9 seconds) so the slideshow does
not switch images on every short narration cue. The audio and subtitle timeline
remain unchanged.

TG_TAG's `/bible` flow now asks its LLM to **study the uploaded images**
(vision descriptions of what each one shows) and then assigns each narration
beat the image matching the words being spoken at that moment, together with
that beat's layout, motion, grade, and the fade used to enter it. The plan
rides in the existing `creative_directions` file (`image` = still index in
upload order, or null); this renderer validates every value again against
the calm xfade allowlist (fade, fadeblack, dissolve, fadewhite, fadegrays,
squeezev/h, smoothleft/right/up/down) and only then honours it. Any missing,
malformed, or out-of-range assignment falls back to the CLIP/Gemma visual
matcher below — the render never fails because of the plan. Remotion is
deliberately **not** used for Bible renders: a 30-minute 4K/60 slideshow
through React would be slower and riskier than this chunked FFmpeg renderer,
which stays the Bible engine (Remotion serves `/story` and `/manim`).

The installer places Ollama on the EC2 host, enables its system service, and
pulls `gemma4:e4b` (or the model selected by `OLLAMA_MODEL`). Bible image study
uses Gemma for local image captioning; the authenticated relay also lets a
remote TG_TAG app generate novel text through the same local model. The Compose
service uses Linux host networking to reach Ollama at `127.0.0.1:11434`, so
Ollama stays bound to loopback and port 11434 does not need to be exposed to the
internet. This setup targets Ubuntu/Debian on Linux EC2; Docker Desktop is not
supported by this host-network configuration.

The authenticated `POST /v1/ollama/api/chat` relay lets a remote TG_TAG app,
including a Heroku dyno, use this host's Ollama without exposing port 11434.
It uses the same `VIDEO_ENGINE_TOKEN` as the video-job API. Set that same token
and `VIDEO_ENGINE_URL` on TG_TAG; when `OLLAMA_URL` is not set, TG_TAG routes
novel-model calls through `${VIDEO_ENGINE_URL}/v1/ollama` automatically.
This relay is for novel text generation; Bible image captioning continues to
call Ollama locally from the tagvideo container.
Set `OLLAMA_MODEL` in `.env` before running setup to choose a different model;
set the same model name in TG_TAG.

The renderer captions each uploaded image once and caches the results in the
job directory as `image_captions.json`. It uses `num_ctx=2048`,
`num_predict=40`, and `num_thread=8`, then unloads Gemma before FFmpeg starts.
If Ollama is unavailable, rendering continues with the built-in visual matcher
and the non-human fallback behavior.

Container startup automatically downloads and caches the configured faster-whisper model, `tiny` by default, in `./model_cache` before Gunicorn starts; later restarts reuse it. Ensure the EC2 instance has outbound internet access for the initial model download. Set `WHISPER_MODEL` to another supported model when needed, or `WHISPER_PRELOAD=0` to skip startup preload.

## Three Termius setup steps

### 1. Connect to EC2 and clone the repository

Open your EC2 host in Termius using the EC2 username and `.pem` key. Then run:

```bash
cd ~
git clone https://github.com/Ultar12/tagvideo.git
cd tagvideo
```

If the repository already exists, update it instead:

```bash
cd ~/tagvideo
git pull --ff-only origin main
```

### 2. Create the endpoint configuration

Create the environment file:

```bash
nano .env
```

Paste one long random secret. Use the same secret in TG_TAG:

```env
VIDEO_ENGINE_TOKEN=replace-with-a-long-random-secret
VIDEO_JOBS_DIR=/app/temp/http_jobs
VIDEO_WORKERS=1
VIDEO_JOB_TIMEOUT=3600
VIDEO_MAX_UPLOAD_BYTES=1073741824
```

Save with `CTRL+O`, press `ENTER`, then exit with `CTRL+X`.

### 3. Install, start, and test the endpoint

Run the setup script and start Docker:

```bash
chmod +x setup-ec2.sh deploy-ec2.sh
sudo ./setup-ec2.sh
sudo docker compose up -d --build
```

Check that the endpoint is alive:

```bash
curl http://127.0.0.1:8000/health
```

The response should contain:

```json
{"ok":true,"service":"tagvideo","api":"v1"}
```

For the first test, allow inbound TCP port `8000` in the EC2 security group. Then set these TG_TAG environment variables:

```env
VIDEO_ENGINE_URL=http://YOUR_EC2_PUBLIC_DNS:8000
VIDEO_ENGINE_TOKEN=the-same-secret-from-tagvideo-env
```

For production, put the service behind HTTPS and use the HTTPS address as `VIDEO_ENGINE_URL`.

## Termius troubleshooting commands

View live renderer logs:

```bash
sudo docker compose logs -f --tail=100
```

Check the container:

```bash
sudo docker compose ps
```

Inspect job states:

```bash
find ~/tagvideo/temp/http_jobs \
  -name status.json \
  -print \
  -exec sh -c 'echo "---"; cat "$1"' _ {} \;
```

Restart after a repository update:

```bash
cd ~/tagvideo
git pull --ff-only origin main
sudo docker compose up -d --build
```

## Novel AI (Instructor) + RAG endpoints

`endpoint_ai.py` is the shared [Instructor](https://github.com/567-labs/instructor) engine
(client, model, retries, token cap). On top of it, `novel_ai.py` holds novel-only
schemas (`ChapterOutline`, `NovelDraft`, `RagAnswer`) and `ai_chat.py` holds the
general `/ai` chat schema (`ChatReply`) — separate brains, one engine. Schemas are passed
as `response_model=...`, so callers get native Python objects
(`result.title`) instead of unparseable strings, with automatic re-prompting on
validation failure. `rag_store.py` implements retrieval-augmented generation:
documents are sentence-chunked (~900 chars, 150 overlap), embedded
(sentence-transformers locally, pure-NumPy TF-IDF fallback), and only the top-k
relevant chunks are sent to the model per request — never the whole manuscript.
This keeps token cost low (~4 chars/token) and avoids lost-in-the-middle misses.

All endpoints use the same `Authorization: Bearer $VIDEO_ENGINE_TOKEN` auth:

| Endpoint | Purpose |
|---|---|
| `GET /v1/novel/status` | Backend/model + RAG collections |
| `POST /v1/novel/extract` | Structured extraction demo (`{text}` → receipt schema) |
| `POST /v1/novel/outline` | `{premise, collection?, top_k?}` → structured outline |
| `POST /v1/novel/draft` | `{premise, outline?, collection?, top_k?}` → structured draft |
| `POST /v1/rag/index` | `{collection, documents:[{id,title,text}]}` → chunk+embed+store |
| `POST /v1/rag/search` | `{collection, query, top_k?}` → retrieved chunks only |
| `POST /v1/rag/ask` | `{collection, question, top_k?}` → structured grounded answer |
| `POST /v1/ai/chat` | `{messages, collection?, top_k?}` → structured general `/ai` reply (Telegram `/ai` + UI chat) |
| `GET /ui` | Minimal browser UI for the above |

Configuration (see `.env.example`): `ENDPOINT_BACKEND=openai|ollama`
(legacy `NOVEL_BACKEND` still works), `ENDPOINT_MODEL` (legacy `NOVEL_MODEL`),
`RAG_DIR`, `RAG_EMBEDDER=auto|local|tfidf`, `RAG_CHUNK_CHARS`.
On EC2 the default backend can route through Ollama
(`NOVEL_BACKEND=ollama`, `OLLAMA_OPENAI_URL`); elsewhere the OpenAI-compatible
client (`OPENAI_API_KEY`/`OPENAI_API_BASE`) is used.
