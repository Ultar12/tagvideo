#!/usr/bin/env bash
set -euo pipefail

if [ "${EUID:-$(id -u)}" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo"
fi

MODEL="${OLLAMA_MODEL:-gemma4:e4b}"
if [[ ! "$MODEL" =~ ^[A-Za-z0-9][A-Za-z0-9._:-]*$ ]]; then
  echo "Invalid OLLAMA_MODEL value: $MODEL" >&2
  exit 1
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "Ollama bootstrap currently supports Ubuntu/Debian systems with apt-get." >&2
  exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Installing Ollama on the host..."
  if [ -n "$SUDO" ]; then
    curl -fsSL https://ollama.com/install.sh | sudo sh
  else
    curl -fsSL https://ollama.com/install.sh | sh
  fi
else
  echo "Ollama is already installed."
fi

if [ -n "$SUDO" ]; then
  sudo systemctl enable --now ollama
else
  systemctl enable --now ollama
fi

echo "Pulling Ollama model $MODEL (this may download several gigabytes)..."
ollama pull "$MODEL"

for attempt in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Ollama is ready at http://127.0.0.1:11434 with model $MODEL."
    exit 0
  fi
  sleep 2
done

echo "Ollama did not become ready at http://127.0.0.1:11434." >&2
if [ -n "$SUDO" ]; then
  sudo systemctl status ollama --no-pager >&2 || true
else
  systemctl status ollama --no-pager >&2 || true
fi
exit 1
