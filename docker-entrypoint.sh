#!/bin/sh
set -eu

if [ "${VOSK_PRELOAD:-1}" = "1" ] || [ "${VOSK_PRELOAD:-1}" = "true" ] || [ "${VOSK_PRELOAD:-1}" = "yes" ]; then
    echo "Preloading offline Vosk speech model..."
    python3 -c 'from subtitle_generator import _get_vosk_model; print("VOSK_READY:", _get_vosk_model())'
fi

exec "$@"
