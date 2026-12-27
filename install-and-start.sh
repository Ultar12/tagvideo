#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

if [ "${EUID:-$(id -u)}" -eq 0 ]; then
  SUDO=""
  RUN_USER="${SUDO_USER:-root}"
else
  SUDO="sudo"
  RUN_USER="$(id -un)"
fi

if [ -n "$SUDO" ]; then
  DOCKER_CMD=(sudo docker)
else
  DOCKER_CMD=(docker)
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "This bootstrap script currently supports Ubuntu/Debian systems with apt-get." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker and runtime prerequisites..."
  $SUDO apt-get update
  $SUDO apt-get install -y docker.io docker-compose-v2 ffmpeg fonts-dejavu-core fontconfig git curl openssl
else
  echo "Docker is already installed."
  $SUDO apt-get update
  $SUDO apt-get install -y docker-compose-v2 ffmpeg fonts-dejavu-core fontconfig git curl openssl
fi

$SUDO fc-cache -fv >/dev/null 2>&1 || true
$SUDO systemctl enable --now docker
$SUDO usermod -aG docker "$RUN_USER" || true

mkdir -p temp model_cache

if [ ! -f .env ]; then
  token="$(openssl rand -hex 32)"
  cat > .env <<EOF
VIDEO_ENGINE_TOKEN=$token
VIDEO_JOBS_DIR=/app/temp/http_jobs
VIDEO_WORKERS=1
VIDEO_JOB_TIMEOUT=3600
VIDEO_MAX_UPLOAD_BYTES=1073741824
OLLAMA_MODEL=gemma4:e4b
EOF
  chmod 600 .env
  echo "Created .env with a new VIDEO_ENGINE_TOKEN. Save this token for TG_TAG."
else
  echo "Using existing .env."
fi

if ! grep -q '^OLLAMA_MODEL=' .env; then
  printf '\nOLLAMA_MODEL=gemma4:e4b\n' >> .env
fi
OLLAMA_MODEL="$(sed -n 's/^OLLAMA_MODEL=//p' .env | tail -n 1)"
export OLLAMA_MODEL
chmod +x ./install-ollama.sh
./install-ollama.sh

# Use the selected Docker command because the current shell may not yet have
# the newly added docker group. Future runs work with or without sudo.
"${DOCKER_CMD[@]}" compose up -d --build

for attempt in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/tmp/tagvideo-health.json 2>/dev/null; then
    echo "tagvideo is running: $(cat /tmp/tagvideo-health.json)"
    echo "Set TG_TAG VIDEO_ENGINE_URL to this server's HTTPS URL."
    echo "Set TG_TAG VIDEO_ENGINE_TOKEN to the value in $APP_DIR/.env."
    exit 0
  fi
  sleep 2
done

echo "tagvideo did not become healthy. Recent container logs:" >&2
"${DOCKER_CMD[@]}" compose logs --tail=100 >&2
exit 1
