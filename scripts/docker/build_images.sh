#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

NAME=offline-translator
VERSION=${VERSION:-m3}
OUT=image-export
PLATFORMS=${PLATFORMS:-"arm64 amd64"}

if [ ! -f models/manifest.json ]; then
    echo "models/ is missing or incomplete (no manifest.json)" >&2
    exit 1
fi

mkdir -p "$OUT"

for arch in $PLATFORMS; do
    tag="$NAME:$VERSION-$arch"
    tar="$OUT/$NAME-$VERSION-$arch.tar"
    echo "==> Building $tag"
    docker build --platform "linux/$arch" -t "$tag" .
    echo "==> Saving $tar"
    docker save -o "$tar" "$tag"
done

(cd "$OUT" && shasum -a 256 "$NAME-$VERSION"-*.tar > SHA256SUMS && cat SHA256SUMS)
ls -lh "$OUT"
