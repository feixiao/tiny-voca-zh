#!/usr/bin/env bash
# ==============================================================================
# Full 16k Speech Data Generation & Feature Preparation Pipeline for Mac Studio
# ==============================================================================
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export OMP_NUM_THREADS=$(sysctl -n hw.ncpu)
export PYTHONUNBUFFERED=1

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE_ROOT"

PYTHON=".venv/bin/python"
DATA_DIR="$WORKSPACE_ROOT/data"
CORPUS="$DATA_DIR/corpus_zh_16k.jsonl"
SYNTH_DIR="$DATA_DIR/qwen_synthetic_dataset"
FEAT_DIR="$DATA_DIR/features"
ANNOTATIONS_DIR="$DATA_DIR/annotations"

mkdir -p "$DATA_DIR"

echo "======================================================================"
echo " Starting Full 16k Data Pipeline for tiny-voca-zh"
echo " Timestamp: $(date)"
echo " CPU Cores: $(sysctl -n hw.ncpu) | Memory: $(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024)) GB"
echo "======================================================================"

# Stage 1: Generate 16k text sentences if missing
if [ ! -f "$CORPUS" ]; then
    echo "[Stage 1/4] Generating 16,000 Chinese sentences..."
    $PYTHON scripts/build_text_zh.py \
        --count 16000 \
        --seed 20261116 \
        --output "$CORPUS"
    echo "[Stage 1/4] Done -> $CORPUS"
else
    echo "[Stage 1/4] Existing corpus found -> $CORPUS ($(wc -l < "$CORPUS" | tr -d ' ') sentences)"
fi

# Stage 2: Qwen3-TTS 1.7B generation with ASR screening
echo ""
echo "[Stage 2/4] Synthesizing teacher audio (F1/M1) with Qwen3-TTS on MPS..."
$PYTHON scripts/generate_audio_qwen.py \
    --scripts "$CORPUS" \
    --root "$SYNTH_DIR" \
    --device "mps" \
    --batch-size 32 \
    --cer-threshold 0.05 \
    --speaker-f1 "serena" \
    --speaker-m1 "uncle_fu"

MANIFEST="$SYNTH_DIR/manifest.jsonl"
echo "[Stage 2/4] Audio synthesis complete -> $MANIFEST ($(wc -l < "$MANIFEST" | tr -d ' ') accepted clips)"

# Stage 3: Acoustic feature extraction (Mel spectrograms, pyin F0, energy)
echo ""
echo "[Stage 3/4] Extracting acoustic features (24kHz 80-Mel, pyin F0, Energy)..."
$PYTHON -m tiny_voca_zh.prepare \
    --inputs "$SYNTH_DIR/audio" \
    --output "$FEAT_DIR"
echo "[Stage 3/4] Acoustic feature extraction complete -> $FEAT_DIR"

# Stage 4: Mandarin phoneme alignment & duration annotation with strict QC
echo ""
echo "[Stage 4/4] Annotating phoneme durations (train, validation, test) with strict QC..."
$PYTHON -m tiny_voca_zh.annotate \
    --features "$FEAT_DIR" \
    --transcripts "$MANIFEST" \
    --output "$ANNOTATIONS_DIR" \
    --split train \
    --strict-qc

$PYTHON -m tiny_voca_zh.annotate \
    --features "$FEAT_DIR" \
    --transcripts "$MANIFEST" \
    --output "$ANNOTATIONS_DIR" \
    --split validation \
    --strict-qc

$PYTHON -m tiny_voca_zh.annotate \
    --features "$FEAT_DIR" \
    --transcripts "$MANIFEST" \
    --output "$ANNOTATIONS_DIR" \
    --split test \
    --strict-qc

echo "======================================================================"
echo " 16k Data Pipeline Completed Successfully!"
echo " Timestamp: $(date)"
echo " Train annotations:      $ANNOTATIONS_DIR/train.jsonl"
echo " Validation annotations: $ANNOTATIONS_DIR/validation.jsonl"
echo " Test annotations:       $ANNOTATIONS_DIR/test.jsonl"
echo "======================================================================"
