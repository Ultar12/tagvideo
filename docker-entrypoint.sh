#!/bin/sh
set -eu

if [ "${WHISPER_PRELOAD:-1}" = "1" ] || [ "${WHISPER_PRELOAD:-1}" = "true" ] || [ "${WHISPER_PRELOAD:-1}" = "yes" ]; then
    echo "Preloading Whisper speech model..."
    python3 -c 'from subtitle_generator import _get_whisper_model; print("WHISPER_READY:", _get_whisper_model())'
fi

exec "$@"
