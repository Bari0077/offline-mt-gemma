#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

OWNER=${OWNER:-hugoaslund}
VERSION=${VERSION:-m3}
IMAGE=ghcr.io/$OWNER/offline-translator:$VERSION
SOURCE=https://github.com/Bari0077/offline-mt-gemma

if [ ! -f models/manifest.json ]; then
    echo "models/ is missing or incomplete (no manifest.json)" >&2
    exit 1
fi

docker build \
    --platform linux/arm64,linux/amd64 \
    --label "org.opencontainers.image.source=$SOURCE" \
    --label "org.opencontainers.image.description=Offline translator (Gemma 3 270M + LoRA, OPUS-MT Marian), en-es, es-en, en-fr, fr-en" \
    -t "$IMAGE" \
    --push \
    .

echo "Pushed $IMAGE"
echo "Install with: docker pull $IMAGE"
