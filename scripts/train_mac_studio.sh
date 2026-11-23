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

# Default smoke-run configuration. Pass explicit options for a full training run.
COUNT=1000
STEPS=2000
GAN_START=500
RESUME_CKPT=""
OUTPUT_DIR=""
NAME="qwen_1.7b_v3"
CORPUS_PATH=""
BATCH_SIZE=8
VOICES="${VOICES:-F1,M1,F2,F3}"
while [[ $# -gt 0 ]]; do
  case $1 in
    --count)
      COUNT="$2"
      shift 2
      ;;
    --steps)
      STEPS="$2"
      shift 2
      ;;
    --gan-start)
      GAN_START="$2"
      shift 2
      ;;
    --resume)
      RESUME_CKPT="$2"
      shift 2
      ;;
    --output)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --name)
      NAME="$2"
      shift 2
      ;;
    --corpus)
      CORPUS_PATH="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --voices)
      VOICES="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE_ROOT"

DATA_DIR="$WORKSPACE_ROOT/data"
if [ -n "$CORPUS_PATH" ]; then
    SCRIPTS_FILE="$CORPUS_PATH"
else
    SCRIPTS_FILE="$DATA_DIR/corpus_zh_${COUNT}.jsonl"
fi
DATASET_DIR="$DATA_DIR/${NAME}_dataset"
FEATURES_DIR="$DATA_DIR/${NAME}_features"
ANNOTATIONS_DIR="$DATA_DIR/${NAME}_annotations"
if [ -n "$OUTPUT_DIR" ]; then
    RUNS_DIR="$OUTPUT_DIR"
elif [ -n "$RESUME_CKPT" ]; then
    RUNS_DIR="$WORKSPACE_ROOT/runs/${NAME}_finetune"
else
    RUNS_DIR="$WORKSPACE_ROOT/runs/${NAME}"
fi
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
echo " Sentences: $COUNT | Training Steps: $STEPS (GAN start: $GAN_START)"
echo " Workspace: $WORKSPACE_ROOT"
echo "======================================================================"

mkdir -p "$DATA_DIR" "$RUNS_DIR" "$EXPORTS_DIR"

# ------------------------------------------------------------------------------
# Stage 1: Build Chinese Text Corpus
# ------------------------------------------------------------------------------
if [ ! -f "$SCRIPTS_FILE" ]; then
    echo ""
    echo "[Stage 1/5] Generating $COUNT Chinese sentences corpus..."
    $PYTHON scripts/build_text_zh.py \
        --count "$COUNT" \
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
    VOICES="${VOICES:-F1,M1,F2,F3}"
    echo "[Stage 2/5] Synthesizing 24kHz speech ($VOICES) with Qwen-TTS teacher model..."
    $PYTHON scripts/generate_audio_qwen.py \
        --scripts "$SCRIPTS_FILE" \
        --root "$DATASET_DIR" \
        --batch-size "$BATCH_SIZE" \
        --device "mps" \
        --cer-threshold 0.05 \
        --voices "$VOICES" \
        --speaker-f1 "serena" \
        --speaker-m1 "uncle_fu" \
        --speaker-f2 "vivian" \
        --speaker-f3 "${SPEAKER_F3:-ono_anna}"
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
VAL_JSONL="$ANNOTATIONS_DIR/validation.jsonl"
if [ ! -f "$TRAIN_JSONL" ]; then
    echo ""
    echo "[Stage 4/5] Aligning Chinese phonemes and frame durations..."
    $PYTHON -m tiny_voca_zh.annotate \
        --features "$FEATURES_DIR" \
        --transcripts "$MANIFEST_FILE" \
        --output "$ANNOTATIONS_DIR" \
        --split train \
        --strict-qc
    $PYTHON -m tiny_voca_zh.annotate \
        --features "$FEATURES_DIR" \
        --transcripts "$MANIFEST_FILE" \
        --output "$ANNOTATIONS_DIR" \
        --split validation \
        --strict-qc
    echo "[Stage 4/5] Annotation complete -> $TRAIN_JSONL (and $VAL_JSONL)"
else
    echo "[Stage 4/5] Found existing annotations -> $TRAIN_JSONL"
fi

# ------------------------------------------------------------------------------
# Stage 5: Two-Phase Adversarial GAN Training on Apple Silicon MPS
# ------------------------------------------------------------------------------
echo ""
echo "[Stage 5/5] Launching Two-Phase GAN Training on Apple Silicon GPU (mps)..."
echo "  - Total Steps: $STEPS"
echo "  - Phase 1 (0 ~ $GAN_START): Spectral & Acoustic Warmup"
echo "  - Phase 2 ($GAN_START ~ $STEPS): Multi-Period & Spectrogram GAN Discriminators"
echo "  - Frame Budget: 2400 frames/batch"
echo "----------------------------------------------------------------------"

LEGACY_CKPT="$EXPORTS_DIR/tiny-voca-zh-legacy.pt"
EXTRA_ARGS=()
if [ -n "$RESUME_CKPT" ]; then
    EXTRA_ARGS+=(--resume "$RESUME_CKPT" --fine-tune)
elif [ -f "$LEGACY_CKPT" ]; then
    echo "  - Warm Start: $LEGACY_CKPT (vocoder frozen for first 2000 steps)"
    EXTRA_ARGS+=(--legacy-warm-start "$LEGACY_CKPT" --freeze-vocoder-steps 2000)
fi
if [ -f "$VAL_JSONL" ]; then
    EXTRA_ARGS+=(--validation "$VAL_JSONL")
fi

if [ "$STEPS" -gt 5000 ]; then
    WARMUP=1000
    HALF_LIFE=50000
    TEACHER_HOLD=10000
    TEACHER_RAMP=50000
    SAVE_EVERY=5000
    LOG_EVERY=50
else
    WARMUP=200
    HALF_LIFE=20000
    TEACHER_HOLD=500
    TEACHER_RAMP=2000
    SAVE_EVERY=200
    LOG_EVERY=20
fi

$PYTHON -m tiny_voca_zh.train \
    --train "$TRAIN_JSONL" \
    --output "$RUNS_DIR" \
    --device "mps" \
    --steps "$STEPS" \
    --lr 2e-4 \
    --warmup "$WARMUP" \
    --half-life "$HALF_LIFE" \
    --gan-start "$GAN_START" \
    --gan-ratio 0.7 \
    --teacher-hold "$TEACHER_HOLD" \
    --teacher-ramp "$TEACHER_RAMP" \
    --teacher-final 0.0 \
    --frame-budget 2400 \
    --max-batch 32 \
    --save-every "$SAVE_EVERY" \
    --log-every "$LOG_EVERY" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

# ------------------------------------------------------------------------------
# Export Trained Weights to PyTorch & ONNX
# ------------------------------------------------------------------------------
LATEST_CKPT="$RUNS_DIR/checkpoint_latest.pt"
PT_EXPORT="$EXPORTS_DIR/tiny-voca-zh.pt"
ONNX_EXPORT="$EXPORTS_DIR/tiny-voca-zh.onnx"

echo ""
echo "======================================================================"
echo " Training finished! Exporting production ONNX model..."
echo "======================================================================"

cp "$LATEST_CKPT" "$PT_EXPORT"
$PYTHON -m tiny_voca_zh.export \
    --checkpoint "$PT_EXPORT" \
    --output "$ONNX_EXPORT"

echo "[SUCCESS] PyTorch & ONNX models exported to $PT_EXPORT and $ONNX_EXPORT"
echo "Testing synthesis on Mac Studio (F1, M1, F2, F3)..."
$PYTHON -m tiny_voca_zh.infer \
    --checkpoint "$PT_EXPORT" \
    --voice "F1" \
    --text "你好！欢迎使用在苹果电脑上训练完成的汉语超轻量级语音合成系统。" \
    --output "$WORKSPACE_ROOT/output_mac_studio.wav"
$PYTHON -m tiny_voca_zh.infer \
    --checkpoint "$PT_EXPORT" \
    --voice "M1" \
    --text "稳健前行，不负韶华，标准男声测试完毕。" \
    --output "$WORKSPACE_ROOT/output_m1.wav"
$PYTHON -m tiny_voca_zh.infer \
    --checkpoint "$PT_EXPORT" \
    --voice "F2" \
    --text "职场决策需要沉着冷静，御姐音合成测试完毕。" \
    --output "$WORKSPACE_ROOT/output_f2.wav"
$PYTHON -m tiny_voca_zh.infer \
    --checkpoint "$PT_EXPORT" \
    --voice "F3" \
    --text "今天天气真好呀，少女音合成测试完毕！" \
    --output "$WORKSPACE_ROOT/output_f3.wav"
echo ""
echo "Running Golden Test benchmark evaluation..."
$PYTHON scripts/evaluate.py \
    --model "$LATEST_CKPT" \
    --test-set "data/golden_test_set.jsonl" \
    --output-dir "$RUNS_DIR/eval_golden"
echo "[EVAL COMPLETE] Evaluation report saved to $RUNS_DIR/eval_golden/report.json"
echo "Generated sample audio at $WORKSPACE_ROOT/output_mac_studio.wav"
