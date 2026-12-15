# tagvideo HTTP video engine

`tagvideo` runs the video renderer on an EC2 server. TG_TAG connects to it through an authenticated HTTP endpoint. TG_TAG does not need the EC2 SSH key after deployment.

The authenticated `POST /v1/jobs` endpoint accepts `operation=join` for video clips and `operation=render` for image sequences. TG_TAG exposes video joining through `/edit`: use `/edit t` for 1080x1920 TikTok portrait or `/edit yt` for 1920x1080 YouTube landscape; bare `/edit` keeps the first clip's aspect ratio. Send 2 or more clips in order, optionally upload a music or voiceover track, then send `/done` for smooth 0.40-second visual dissolves and audio crossfades. The joined speech is automatically transcribed with CPU Whisper and burned in as white, outlined subtitles along the bottom of the video. `/done mute` produces a silent video but still transcribes the original clip audio and burns in the subtitles. The finished video is returned to the Telegram chat.

The first join after deployment downloads the configured Whisper model (default `small`) into `./model_cache`; later jobs reuse it. Set `WHISPER_MODEL` in `.env` to choose another faster-whisper model size. Ensure the EC2 instance has enough memory and outbound internet access for the initial model download.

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
