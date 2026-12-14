#!/usr/bin/env bash
set -euo pipefail

# Run this once from your local computer after setting EC2_HOST, EC2_USER,
# and EC2_KEY_PATH. This script deploys the HTTP endpoint; TG_TAG only needs
# the resulting HTTPS URL and VIDEO_ENGINE_TOKEN.
: "${EC2_HOST:?Set EC2_HOST to your EC2 DNS name or IP}"
: "${EC2_USER:=ubuntu}"
: "${EC2_KEY_PATH:?Set EC2_KEY_PATH to your local .pem file}"
: "${VIDEO_ENGINE_TOKEN:?Set VIDEO_ENGINE_TOKEN to the shared API secret}"

REMOTE_DIR="${EC2_APP_DIR:-$HOME/tagvideo}"
SSH=(ssh -i "$EC2_KEY_PATH" -o StrictHostKeyChecking=accept-new "$EC2_USER@$EC2_HOST")

"${SSH[@]}" "mkdir -p '$REMOTE_DIR/temp'"
if ! "${SSH[@]}" "test -d '$REMOTE_DIR/.git'"; then
  "${SSH[@]}" "git clone https://github.com/Ultar12/tagvideo.git '$REMOTE_DIR'"
else
  "${SSH[@]}" "cd '$REMOTE_DIR' && git pull --ff-only origin main"
fi
printf 'VIDEO_ENGINE_TOKEN=%s\nVIDEO_JOBS_DIR=/app/temp/http_jobs\nVIDEO_WORKERS=1\nVIDEO_JOB_TIMEOUT=3600\nVIDEO_MAX_UPLOAD_BYTES=1073741824\n' "$VIDEO_ENGINE_TOKEN" | "${SSH[@]}" "cat > '$REMOTE_DIR/.env'"
"${SSH[@]}" "cd '$REMOTE_DIR' && chmod +x setup-ec2.sh && ./setup-ec2.sh && sudo docker compose up -d --build"
"${SSH[@]}" "curl -fsS http://127.0.0.1:8000/health"
printf '\nEndpoint is running on EC2. Put it behind HTTPS and set VIDEO_ENGINE_URL in TG_TAG.\n'
