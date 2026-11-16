#!/usr/bin/env bash
# ==============================================================================
# tiny-voca-zh: End-to-End Training Pipeline for Apple Silicon Mac Studio (M4 Max)
# ==============================================================================
set -euo pipefail

# 1. Performance optimizations for Apple Silicon MPS & Unified Memory
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export OMP_NUM_THREADS=$(sysctl -n hw.ncpu)
export PYTHONUNBUFFERED=1

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE_ROOT"

DATA_DIR="$WORKSPACE_ROOT/data"
SCRIPTS_FILE="$DATA_DIR/corpus_zh_16k.jsonl"
DATASET_DIR="$DATA_DIR/qwen_synthetic_dataset"
FEATURES_DIR="$DATA_DIR/features"
ANNOTATIONS_DIR="$DATA_DIR/annotations"
RUNS_DIR="$WORKSPACE_ROOT/runs/m4max_zh_v1"
EXPORTS_DIR="$WORKSPACE_ROOT/weights"

PYTHON=".venv/bin/python"

if [ ! -f "$PYTHON" ]; then
    echo "[ERROR] Python virtual environment not found at .venv. Please initialize it first."
    exit 1
fi

echo "======================================================================"
echo " Starting tiny-voca-zh Training Pipeline on Apple Silicon Mac Studio"
echo " Hardware: $(sysctl -n machdep.cpu.brand_string) | $(sysctl -n hw.ncpu) CPU Cores"
echo " Memory:   $(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024)) GB Unified Memory"
echo " Workspace: $WORKSPACE_ROOT"
echo "======================================================================"

mkdir -p "$DATA_DIR" "$RUNS_DIR" "$EXPORTS_DIR"

# ------------------------------------------------------------------------------
# Stage 1: Build Chinese Text Corpus (16,000 sentences)
# ------------------------------------------------------------------------------
if [ ! -f "$SCRIPTS_FILE" ]; then
    echo ""
    echo "[Stage 1/5] Generating 16,000 Chinese sentences corpus..."
    $PYTHON scripts/build_text_zh.py \
        --count 16000 \
        --output "$SCRIPTS_FILE"
    echo "[Stage 1/5] Done -> $SCRIPTS_FILE"
else
    echo "[Stage 1/5] Found existing corpus -> $SCRIPTS_FILE"
fi

# ------------------------------------------------------------------------------
# Stage 2: Qwen-TTS Teacher Generation & Quality Screening
# ------------------------------------------------------------------------------
MANIFEST_FILE="$DATASET_DIR/manifest.jsonl"
if [ ! -f "$MANIFEST_FILE" ]; then
    echo ""
    echo "[Stage 2/5] Synthesizing 24kHz speech with Qwen-TTS teacher model..."
    echo "This synthesizes standard Chinese female (ZH_F1) and male (ZH_M1) voices."
    $PYTHON scripts/generate_audio_qwen.py \
        --scripts "$SCRIPTS_FILE" \
        --root "$DATASET_DIR" \
        --device "mps"
    echo "[Stage 2/5] Audio generation complete -> $MANIFEST_FILE"
else
    echo "[Stage 2/5] Found existing dataset -> $MANIFEST_FILE"
fi

# ------------------------------------------------------------------------------
# Stage 3: Acoustic Feature Preparation
# ------------------------------------------------------------------------------
FEAT_JSON="$FEATURES_DIR/features.jsonl"
if [ ! -f "$FEAT_JSON" ]; then
    echo ""
    echo "[Stage 3/5] Extracting acoustic features (24kHz 80-Mel, pyin F0, Energy)..."
    $PYTHON -m tiny_voca_zh.prepare \
        --inputs "$DATASET_DIR/audio" \
        --output "$FEATURES_DIR"
    echo "[Stage 3/5] Feature extraction complete -> $FEATURES_DIR"
else
    echo "[Stage 3/5] Found existing acoustic features -> $FEAT_JSON"
fi

# ------------------------------------------------------------------------------
# Stage 4: Mandarin G2P & Duration Forced Alignment Annotation
# ------------------------------------------------------------------------------
TRAIN_JSONL="$ANNOTATIONS_DIR/train.jsonl"
if [ ! -f "$TRAIN_JSONL" ]; then
    echo ""
    echo "[Stage 4/5] Aligning Chinese phonemes and frame durations..."
    $PYTHON -m tiny_voca_zh.annotate \
        --features "$FEATURES_DIR" \
        --transcripts "$MANIFEST_FILE" \
        --output "$ANNOTATIONS_DIR" \
        --split train
    echo "[Stage 4/5] Annotation complete -> $TRAIN_JSONL"
else
    echo "[Stage 4/5] Found existing annotations -> $TRAIN_JSONL"
fi

# ------------------------------------------------------------------------------
# Stage 5: Two-Phase Adversarial GAN Training on Apple Silicon MPS
# ------------------------------------------------------------------------------
echo ""
echo "[Stage 5/5] Launching Two-Phase GAN Training on Apple Silicon GPU (mps)..."
echo "  - Total Steps: 104,000"
echo "  - Phase 1 (0 ~ 8,000): Spectral & Acoustic Warmup"
echo "  - Phase 2 (8,000 ~ 104,000): Multi-Period & Spectrogram GAN Discriminators"
echo "  - Frame Budget: 2400 frames/batch"
echo "  - Checkpoint Interval: every 5000 steps"
echo "----------------------------------------------------------------------"

$PYTHON -m tiny_voca_zh.train \
    --train "$TRAIN_JSONL" \
    --output "$RUNS_DIR" \
    --device "mps" \
    --steps 104000 \
    --lr 2e-4 \
    --warmup 1000 \
    --half-life 50000 \
    --gan-start 8000 \
    --gan-ratio 0.7 \
    --teacher-hold 10000 \
    --teacher-ramp 50000 \
    --teacher-final 0.0 \
    --frame-budget 2400 \
    --max-batch 32 \
    --save-every 5000 \
    --log-every 50

# ------------------------------------------------------------------------------
# Export Trained Weights to PyTorch & ONNX
# ------------------------------------------------------------------------------
LATEST_CKPT="$RUNS_DIR/checkpoint_latest.pt"
ONNX_EXPORT="$EXPORTS_DIR/tiny_voca_zh.onnx"

echo ""
echo "======================================================================"
echo " Training finished! Exporting production ONNX model..."
echo "======================================================================"

$PYTHON -m tiny_voca_zh.export \
    --checkpoint "$LATEST_CKPT" \
    --output "$ONNX_EXPORT"

echo "[SUCCESS] ONNX model exported to $ONNX_EXPORT"
echo "Testing synthesis on Mac Studio..."
$PYTHON -m tiny_voca_zh.infer \
    --checkpoint "$LATEST_CKPT" \
    --voice "F2" \
    --text "你好！这是在苹果 Mac Studio 上从零训练完成的中文 tiny-voca。" \
    --output "$WORKSPACE_ROOT/output_mac_studio.wav"

echo "Generated sample audio at $WORKSPACE_ROOT/output_mac_studio.wav"
