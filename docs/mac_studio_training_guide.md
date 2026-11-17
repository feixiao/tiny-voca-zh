# tiny-voca-zh: Apple Silicon Mac Studio 完整训练方案

本方案专为 **Apple Silicon Mac Studio**（搭载 M4 Max / M2 / M1 Ultra 芯片与统一内存）定制，完整复现 `tiny-voca` 的蒸馏训练管线。

---

## 硬件与环境配置要求

- **操作系统**：macOS Sequoia / Sonoma (arm64)
- **处理器**：Apple M4 Max / M3 / M2 Max / Ultra（实测 16 核 CPU + 40 核 GPU，128 GB 统一内存）
- **加速后端**：Apple Metal Performance Shaders (`mps`)
- **关键环境变量**：
  ```bash
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
  export OMP_NUM_THREADS=$(sysctl -n hw.ncpu)
  ```

---

## 架构概览与训练管线

```mermaid
flowchart TD
    A["1. 语料构建<br/>16,000 条中文文本 (18小时)"] --> B["2. 教师蒸馏 (Qwen-TTS)<br/>生成 24kHz 单声道音频"]
    B --> C["3. 质检过滤<br/>CER ≤ 10% 筛选 + 0.95 归一化"]
    C --> D["4. 声学特征提取 (prepare.py)<br/>80-Mel / Pyin F0 / Voicing / Energy"]
    D --> E["5. 声韵母与时长打标 (annotate.py)<br/>G2P + 强制对齐生成 train.jsonl"]
    E --> F["6. 两阶段对抗训练 (train.py)<br/>0~8k 步: 频谱预热<br/>8k~104k 步: MPD + MRD GAN"]
    F --> G["7. 权重与 ONNX 导出 (export.py)<br/>生成 18MB .pt 和 21MB model.onnx"]
```

---

## 五大执行阶段详解

### 第一阶段：构建高质量中文训练文本语料
目标：生成涵盖日常会话、数字货币、时间日期、多音字及唐诗等典型场景的 16,000 条文本（约 18 小时语音等效长度）。

```bash
python scripts/build_text_zh.py \
    --count 16000 \
    --output data/corpus_zh_16k.jsonl
```

### 第二阶段：Qwen-TTS 教师模型合成与质检
利用阿里通义开源的 **Qwen3-TTS**（默认 `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`）定制两套标准中文播音音色：
- **`F1`**：温和清晰、节奏平稳的标准普通话女声播音员（对应 custom voice "serena"）。
- **`M1`**：浑厚稳重、吐字饱满的标准普通话男声播音员（对应 custom voice "uncle_fu"）。
使用内置的 Faster-Whisper ASR 计算字错率（Character Error Rate, CER ≤ 10%），剔除幻觉音频，并做 0.95 峰值归一化：

```bash
python scripts/generate_audio_qwen.py \
    --scripts data/corpus_zh_16k.jsonl \
    --root data/qwen_synthetic_dataset \
    --device mps
```
> **断点续传支持**：脚本内置 SQLite 任务跟踪，即使中断也可随时重新运行继续生成。

### 第三阶段：提取声学特征（80-Mel、F0、能量）
计算全量波形特征，生成 `features.jsonl`：
- **采样率**：24,000 Hz 单声道
- **梅尔谱**：80 通道 Slaney 刻度对数梅尔谱（Hop = 256，FFT = 1024）
- **基频 F0 与清浊音**：`librosa.pyin` 高精度基频检测与清浊音连续化插值

```bash
python -m tiny_voca_zh.prepare \
    --inputs data/qwen_synthetic_dataset/audio \
    --output data/features
```

### 第四阶段：中文声韵母与时长对齐打标
将文本转为拼音、处理三声变调与轻声规律，并对齐每个音素对应的确切帧数：

```bash
python -m tiny_voca_zh.annotate \
    --features data/features \
    --transcripts data/qwen_synthetic_dataset/manifest.jsonl \
    --output data/annotations \
    --split train
```

### 第五阶段：在 Mac Studio (MPS) 上执行两阶段 GAN 训练

得益于 Mac Studio 的 M4 Max 强悍算力与统一内存架构，训练在 `mps` 上执行：

```bash
python -m tiny_voca_zh.train \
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

#### 两阶段训练损失机制
1. **阶段 1：0 ~ 8,000 步（频谱预热）**
   - 损失项：多分辨率 STFT 损失 + Mel 距离损失 + 时长、基频、能量 L1 回归损失。
   - 目标：让 4.5M Transformer 骨干与倒谱生成头建立基础的人声共振峰，使谐波脉冲激励与声道响应初步贴合。
2. **阶段 2：8,000 ~ 104,000 步（对抗训练）**
   - 引入 5 个多周期判别器（MPD，周期 2, 3, 5, 7, 11）与 3 个多分辨率频域判别器（MRD）。
   - 逐步退火 Teacher Forcing 概率至 0，彻底消除机械嗡嗡声与金属混响。

---

## 一键自动化执行

我们已经为您编写了开箱即用的一键训练脚本：

```bash
chmod +x scripts/train_mac_studio.sh
./scripts/train_mac_studio.sh
```

---

## 导出与推理检验

训练完成后，执行导出命令：
```bash
python -m tiny_voca_zh.export \
    --checkpoint runs/m4max_zh_v1/checkpoint_latest.pt \
    --output weights/tiny_voca_zh.onnx
```

使用生成的模型进行试听合成：
```bash
python -m tiny_voca_zh.infer \
    --checkpoint runs/m4max_zh_v1/checkpoint_latest.pt \
    --voice F2 \
    --text "你好！这是在苹果 Mac Studio 上从零训练完成的中文 tiny-voca。" \
    --output test_mac_studio.wav
```
