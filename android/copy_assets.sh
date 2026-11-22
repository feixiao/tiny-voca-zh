#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST="$SCRIPT_DIR/app/src/main/assets"

mkdir -p "$DEST"

echo "Syncing model and frontend assets to $DEST..."
if [ -f "$ROOT_DIR/web/public/assets/model.onnx" ]; then
    cp "$ROOT_DIR/web/public/assets/model.onnx" "$DEST/model.onnx"
elif [ -f "$ROOT_DIR/weights/tiny-voca-zh.onnx" ]; then
    cp "$ROOT_DIR/weights/tiny-voca-zh.onnx" "$DEST/model.onnx"
else
    echo "ERROR: model.onnx not found in web/public/assets or weights/" >&2
    exit 1
fi

cp "$ROOT_DIR/web/public/assets/pinyin_dict.json" "$DEST/pinyin_dict.json"
if [ -f "$ROOT_DIR/web/public/assets/config.json" ]; then
    cp "$ROOT_DIR/web/public/assets/config.json" "$DEST/config.json"
elif [ -f "$ROOT_DIR/weights/tiny-voca-zh.json" ]; then
    cp "$ROOT_DIR/weights/tiny-voca-zh.json" "$DEST/config.json"
fi

echo "Successfully synced assets:"
ls -lh "$DEST"
