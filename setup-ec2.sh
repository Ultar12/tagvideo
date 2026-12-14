#!/usr/bin/env bash
set -euo pipefail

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
mkdir -p "$HOME/tagvideo/temp"
printf 'Docker and tagvideo prerequisites are installed.\n'
printf 'If Docker permission is denied for your current shell, log out and back in once.\n'
