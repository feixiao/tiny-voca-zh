# tiny-voca-zh 训练方案与复现手册 (Training Recipe)

本项目完整复现并改进了 [tiny-voca](https://github.com/n4ze3m/tiny-voca) 的端到端自监督蒸馏与物理源-滤波训练流水线。默认推荐教师模型为阿里巴巴开源旗舰级 **Qwen3-TTS (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`)**，专为 Mac Studio（统一内存 24GB+ / 128GB）与高性能 GPU 定制，音质极其稳定自然。

```mermaid
flowchart TD
    A["文本语料生成 (scripts/build_text_zh.py)"] --> B["Qwen-TTS 教师模型合成 (scripts/generate_audio_qwen.py)"]
    B --> C["Whisper ASR 质量筛查 (CER <= 10%)"]
    C --> D["声学特征提取 (python -m tiny_voca_zh.prepare)"]
    C --> E["CTC 强制音素对齐 (python -m tiny_voca_zh.annotate)"]
    D --> F["端到端对抗训练 (python -m tiny_voca_zh.train)"]
    E --> F
    F --> G["ONNX 导出与浏览器部署 (python -m tiny_voca_zh.export)"]
```

---

## 步骤一：生成训练文本语料 (Build Text Scripts)

生成覆盖现代汉语日常对话、数字/日期/时间/货币、多音字及变调模式的训练句子：

```bash
python scripts/build_text_zh.py \
  --output data/chinese_sentences.jsonl \
  --count 10000 \
  --seed 20261116
```

输出文件包含 `id`, `text`, `character_count`, `split` (train/validation/test)。

---

## 步骤二：使用 Qwen-TTS 教师模型合成高质量音频 (Generate Teacher Audio)

训练音频使用 Qwen-TTS 教师模型合成（默认 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`）：

```bash
python scripts/generate_audio_qwen.py \
  --scripts data/chinese_sentences.jsonl \
  --root data/qwen_recordings \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --backend qwen \
  --device mps
```

### 核心机制：
1. **发音人配置与音色克隆 (Speaker & Voice Cloning)**：默认使用 `CustomVoice` 内置发音人（`serena` 为 F1 女声，`uncle_fu` 为 M1 成熟普通话男声）；亦可使用 `Base` 模型传入 3~5 秒参考音频（`F1.wav`、`M1.wav`）进行零样本音色克隆（详见 [mac_studio_training_guide.md](mac_studio_training_guide.md#21-qwen3-tts-customvoice-内置-speaker-清单与选型依据)）。
2. **ASR 自动筛查 (Screening)**：利用 Whisper 或 FunASR 识别合成出的音频，剔除字错误率（CER）高于阈值的幻觉或含混片段。
3. **峰值标准化 (Peak Normalization)**：标准化到 `0.95`，保存为 24 kHz 采样率的 PCM WAV/FLAC。
4. **断点续跑 (Resumable)**：内部使用 SQLite 数据库记录已生成条目，随时可安全中断与恢复。

> 注：若在没有 24GB 显存显卡的本地 Mac 机器上进行流程测试，脚本内置了 `--backend auto` 兼容回退模式，可自动调用系统高品质发音引擎完成小规模试跑。

---

## 步骤三：声学特征提取 (Acoustic Feature Preparation)

提取 24 kHz 原始波形、80 维对数 Mel 频谱、连续基频（F0 / Pitch）、清浊音标志（Voiced）与能量曲线（RMS Energy）：

```bash
python -m tiny_voca_zh.prepare \
  --inputs data/qwen_recordings/audio \
  --output features \
  --speaker F1
```

输出保存在 `features/` 目录，包含每条语音的 `.pt` 声学张量与汇总索引 `features.jsonl`。

---

## 步骤四：音素标注与 CTC 强制对齐 (Forced Alignment & Annotation)

运行汉语 G2P（文本归一化 + 声母韵母切分 + 变调处理），并使用 CTC 对齐算法计算每个音素精确的帧时长（Durations）：

```bash
python -m tiny_voca_zh.annotate \
  --features features \
  --transcripts data/qwen_recordings/manifest.jsonl \
  --output annotations \
  --split train
```

生成供训练使用的 `annotations/train.jsonl` 与 `annotations/annotations.json`。

---

## 迁移微调旧 IPA 底座（Legacy Warm Start）

旧版 `tiny-voca-zh-legacy.pt` 使用 76 个 IPA token、3 档重音和 F2/M2 说话人嵌入，不能作为当前中文前端的普通 `--resume` 检查点。使用 `--legacy-warm-start` 时，训练器会加载所有形状兼容的共享层；将中文 token embedding 初始化为对应 IPA 行的均值；将 6 个声调映射至旧 3 档重音；并把 F1/M1 的说话人嵌入初始化为旧 F2/M2。

先冻结继承的 SourceFilter 声码器，再逐步解冻：

```bash
python -m tiny_voca_zh.train \
  --train data/qwen_annotations_414/train.jsonl \
  --validation data/qwen_annotations_414/validation.jsonl \
  --output runs/legacy_warm_start_374 \
  --legacy-warm-start weights/tiny-voca-zh-legacy.pt \
  --freeze-vocoder-steps 200 \
  --teacher-hold 200 \
  --teacher-ramp 1200 \
  --teacher-final 0.0 \
  --steps 3000 \
  --lr 8e-5 \
  --warmup 150 \
  --half-life 4000 \
  --gan-start 1500
```

这只是迁移可行性实验，不是自然中文质量承诺。比较该运行与随机初始化基线时，应固定训练/验证划分、未见文本和 ASR CER；不可信的时长标注必须先修复并重新生成。

---

## 步骤五：两阶段端到端模型训练 (Two-Phase Training)

`tiny-voca` 的核心创新在于两阶段训练法，在大幅减少参数量的同时保证音质饱满无杂音：

```bash
python -m tiny_voca_zh.train \
  --train annotations/train.jsonl \
  --validation annotations/validation.jsonl \
  --output runs/tiny_voca_zh_run1 \
  --steps 104000 \
  --gan-start 8000 \
  --lr 2e-4
```

### 训练阶段解析：
1. **阶段 1：纯谱回归阶段（步骤 0 ~ 8,000）**
   - 目标：让时长预测器、基频预测器、文本编码器与源-滤波复倒谱头快速建立基本的语音轮廓。
   - 损失项：多分辨率 STFT 损失 + 80 维 Mel 谱 L1 损失 + 时长 MSE + 基频与清浊度交叉熵。
2. **阶段 2：加入多尺度 GAN 对抗训练（步骤 8,000 ~ 104,000）**
   - 启用 **多周期判别器 (Multi-Period Discriminators, 周期 2, 3, 5, 7, 11)** 与 **多分辨率频谱判别器 (Multi-Resolution Spectrogram Discriminators)**。
   - 消除声学模型常见的均方误差平滑效应（模糊与发闷），使辅音爆破音清脆、元音共振峰清晰。

---

## 步骤六：导出并部署到 ONNX / Web

训练完成后，一键将生成器导出为无外部依赖的静态 ONNX 计算图：

```bash
python -m tiny_voca_zh.export \
  --checkpoint runs/tiny_voca_zh_run1/inference.pt \
  --output web/public/assets/model.onnx
```

启动纯静态 Web 演示页验证效果：
```bash
python3 -m http.server -d web/public 8080
```
