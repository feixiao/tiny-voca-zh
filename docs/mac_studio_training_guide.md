# tiny-voca-zh：Apple Silicon Mac Studio 训练基线指南

本文档描述仓库当前可执行的 Mac 训练流程、默认行为和已知限制。它不是已验证的音质保证；发布模型前仍需执行独立验证与人工试听。

## 适用范围与前置条件

- Apple Silicon Mac（`arm64`）且 PyTorch 可用 MPS；Mac Studio 只是推荐硬件，不是流程的前提。
- 使用 Python 3.10+，并在仓库根目录创建 `.venv`。`scripts/train_mac_studio.sh` 固定调用 `.venv/bin/python`。
- 基础与导出依赖：`uv pip install -e ".[dev]"`。
- 教师数据流程还直接导入 `qwen_tts`、`faster_whisper`、`librosa`、`scipy` 和 `zhconv`。当前项目元数据未声明这些依赖，需单独安装；`qwen_tts` 默认加载旗舰级教师模型 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`，专为 Mac Studio（128GB/24GB+ 统一内存）打造，首次运行会自动从 HuggingFace 缓存模型（约 3.5GB 权重）。

```bash
uv pip install qwen-tts faster-whisper librosa scipy zhconv
.venv/bin/python -c 'import qwen_tts, faster_whisper, librosa, scipy, zhconv; print("training dependencies ready")'
```

为 MPS 设置如下变量：

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export OMP_NUM_THREADS="$(sysctl -n hw.ncpu)"
```

`PYTORCH_ENABLE_MPS_FALLBACK=1` 允许不支持的算子回退到 CPU，因此 `--device mps` 不代表所有算子都在 GPU 上执行。`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` 会移除 MPS 内存水位保护；内存压力或系统不稳定时，先移除该设置或降低 `--frame-budget` / `--max-batch`。

## 当前训练管线

```mermaid
flowchart LR
    A[生成带固定 split 的中文文本] --> B[Qwen3-TTS 生成 F1/M1 音频]
    B --> C[ASR 与声学校验]
    C --> D[特征提取]
    D --> E[基于 Whisper 时间戳的时长标注]
    E --> F[两阶段 GAN 训练]
    F --> G[PyTorch / ONNX 导出与 F1/M1 试听]
```

当前生成器会为每条源文本分别生成 `F1` 与 `M1`，所以 16,000 条文本对应最多 32,000 个候选音频。有效时长取决于实际接受的条目，不能仅由文本条数推断；应以 `manifest.jsonl` 中的 `duration` 汇总结果为准。

## 逐步训练

### 1. 生成文本

文本生成器以固定 seed 创建 train/validation/test 标签（90% / 5% / 5%）：

```bash
.venv/bin/python scripts/build_text_zh.py \
  --count 16000 \
  --seed 20261116 \
  --output data/corpus_zh_16k.jsonl
```

### 2. 生成教师音频并质检

当前实现使用 Qwen3-TTS CustomVoice 的内置 speaker `serena`（`F1`）和 `uncle_fu`（`M1`），并非从参考音频训练新的音色。生成器以 Faster-Whisper `base` 重转录；默认 CER 阈值为 **8%**，峰值归一化为 `0.95`。

```bash
.venv/bin/python scripts/generate_audio_qwen.py \
  --scripts data/corpus_zh_16k.jsonl \
  --root data/qwen_synthetic_dataset \
  --device mps \
  --cer-threshold 0.08
```

SQLite 状态库支持中断后重跑。Faster-Whisper 不可用时，当前实现会拒绝未完成 ASR 筛查的音频；不要将这种结果当作已质检数据集。开始下一阶段前，检查 `manifest.jsonl` 具有有效条目且没有未筛查条目。

### 3. 提取声学特征

输出包含 24 kHz 单声道波形、80 维 Slaney log-Mel（hop 256、FFT 1024）、能量和 F0/voicing：

```bash
.venv/bin/python -m tiny_voca_zh.prepare \
  --inputs data/qwen_synthetic_dataset/audio \
  --output data/features
```

安装 `librosa` 时，F0 来自 `librosa.pyin`；导入或运行失败时，代码会退化为基于能量的 F0 代理。后者不应作为完整训练的特征质量基线。

### 4. 声韵母与时长标注

```bash
.venv/bin/python -m tiny_voca_zh.annotate \
  --features data/features \
  --transcripts data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/annotations \
  --split train \
  --strict-qc
```

这里的时长来自 Faster-Whisper 词级时间戳和启发式声韵母分配；它不是已验证的音素级 CTC 强制对齐。缺少 Faster-Whisper 时会退化为权重分配。应检查 `train.rejected.jsonl`，并在对齐质量探针不达标时停止训练。

当前生成与标注命令不会把文本的 `validation` / `test` 标签传递成独立 annotation 文件。因此下面的命令只能训练基线，不能证明泛化质量。完成数据切分传递前，不应根据训练损失或单次试听发布模型。

### 5. 两阶段 GAN 训练

以下是完整训练配方。第 0–8,000 步使用频谱与声学回归损失；之后引入 MPD（周期 2、3、5、7、11）与 MRD 对抗损失。对抗训练旨在改善高频细节，实际音质必须由独立指标与试听验证。

```bash
.venv/bin/python -m tiny_voca_zh.train \
  --train data/annotations/train.jsonl \
  --output runs/m4max_zh_v1 \
  --device mps \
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
```

训练器支持 `--validation`。在独立 validation annotation 流程就绪后，必须传入该参数，并按固定黄金文本的 CER、时长异常率与人工试听选择 checkpoint，而不是只按训练损失选择。

## 自动化脚本：冒烟运行与完整运行

`scripts/train_mac_studio.sh` 默认运行 **1,000 条文本、2,000 步、GAN 从第 500 步开始**，用途是检查本机依赖和端到端连通性：

```bash
chmod +x scripts/train_mac_studio.sh
./scripts/train_mac_studio.sh
```

要运行与上文一致的完整配方，显式传参：

```bash
./scripts/train_mac_studio.sh \
  --count 16000 \
  --steps 104000 \
  --gan-start 8000 \
  --output runs/m4max_zh_v1
```

## 导出与推理检验

```bash
.venv/bin/python -m tiny_voca_zh.export \
  --checkpoint runs/m4max_zh_v1/checkpoint_latest.pt \
  --output weights/tiny_voca_zh.onnx

.venv/bin/python -m tiny_voca_zh.infer \
  --checkpoint runs/m4max_zh_v1/checkpoint_latest.pt \
  --voice F1 \
  --text "你好！这是在苹果 Mac Studio 上从零训练完成的中文 tiny-voca。" \
  --output test_mac_studio.wav
```

当前发布接口只支持已训练的 `F1` 与 `M1`；`F2/M2` 为保留名称，推理会显式报错。

## 最低验收清单

- `manifest.jsonl` 中的样本均通过 ASR 与声学校验，且 F1/M1 数量与时长平衡。
- `features.jsonl` 和 `train.jsonl` 均存在；`train.rejected.jsonl` 已人工抽查。
- 训练跨过 `--gan-start`，并能从所选 checkpoint 用 F1 和 M1 生成无截断音频。
- ONNX 可导出并在目标运行时加载。
- 产物发布前补齐独立 validation/test 流程，以及固定文本的 CER 和人工听测记录。
