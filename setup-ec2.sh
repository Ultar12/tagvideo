#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${EUID:-$(id -u)}" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo"
fi

if [ ! -f /swapfile ]; then
  $SUDO fallocate -l 4G /swapfile
  $SUDO chmod 600 /swapfile
  $SUDO mkswap /swapfile
  $SUDO swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | $SUDO tee -a /etc/fstab >/dev/null
fi

$SUDO apt-get update
$SUDO apt-get install -y docker.io docker-compose-v2 ffmpeg fonts-dejavu-core fontconfig git curl
$SUDO fc-cache -fv
$SUDO systemctl enable --now docker
$SUDO usermod -aG docker "$USER" || true
mkdir -p "$APP_DIR/temp"
if [ -f "$APP_DIR/.env" ] && grep -q '^OLLAMA_MODEL=' "$APP_DIR/.env"; then
  OLLAMA_MODEL="$(sed -n 's/^OLLAMA_MODEL=//p' "$APP_DIR/.env" | tail -n 1)"
else
  OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:e4b}"
fi
export OLLAMA_MODEL
chmod +x "$APP_DIR/install-ollama.sh"
"$APP_DIR/install-ollama.sh"
printf 'Docker, Ollama, and tagvideo prerequisites are installed.\n'
printf 'If Docker permission is denied for your current shell, log out and back in once.\n'
