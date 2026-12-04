# tiny-voca-zh 训练方案与复现手册 (Training Recipe)

本项目完整复现并改进了 [tiny-voca](https://github.com/n4ze3m/tiny-voca) 的端到端自监督蒸馏与物理源-滤波训练流水线。默认推荐教师模型为阿里巴巴开源旗舰级 **Qwen3-TTS (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`)**，专为 Mac Studio（统一内存 24GB+ / 128GB）与高性能 GPU 定制，音质极其稳定自然。

```mermaid
flowchart TD
    A["文本语料生成 (scripts/build_text_zh.py)"] --> B["Qwen-TTS 教师模型合成 (scripts/generate_audio_qwen.py)"]
    B --> C["FunASR Paraformer-zh 盲测质量筛查 (CER <= 5%)"]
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
  --output data/corpus_zh_16k.jsonl \
  --count 16000 \
  --seed 20261116
```
输出文件包含 `id`, `text`, `character_count`, `split` (train/validation/test)。

---

## 步骤二：使用 Qwen-TTS 教师模型合成高质量音频 (Generate Teacher Audio)

训练音频使用 Qwen-TTS 教师模型合成（默认 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`）：

```bash
python scripts/generate_audio_qwen.py \
  --scripts data/corpus_zh_16k.jsonl \
  --root data/qwen_synthetic_dataset \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voices F1,M1,F2,F3 \
  --batch-size 16 \
  --asr-workers 4 \
  --cer-threshold 0.05 \
  --device mps
```

### 核心机制：
1. **发音人配置与自动路由**：默认使用 `CustomVoice` 内置发音人（`F1 -> serena` 标准女声、`M1 -> uncle_fu` 成熟男声、`F2 -> vivian` 成熟御姐音、`F3 -> mia`，当模型不含 `mia` 时自动路由至 `ono_anna`；详见 [mac_studio_training_guide.md](mac_studio_training_guide.md#阶段-2教师音频合成与智能-asr-质检发音人选型)）。亦可配合 `scripts/design_voice_candidates.py`（`make design-voices`）做候选音色盲测。
2. **长度分桶与异步质检**：默认按归一化后文本长度排序分桶以降低自回归推理尾部 padding 延迟（可用 `--no-sort` 关闭），并通过后台异步线程队列并行执行 ASR 质检与落盘。
3. **无提示 ASR 自动筛查**：通过统一接口 `load_asr(backend="auto")`（优先 `FunASR paraformer-zh`，不传 `initial_prompt`）识别合成音频，两侧统一数字归一化后计算 CER，剔除超过 `--cer-threshold`（默认 `0.05`）的幻觉或含混片段。
4. **峰值标准化与断点续跑**：通过质检的音频峰值归一化至 `0.95` 并保存为 24 kHz 单声道 `.wav`；内部由 `state.sqlite` 追踪每条状态与重试次数（`--max-attempts`），随时可安全中断与恢复。

> 一键串联步骤一至步骤四（支持后台运行与断点续跑）：执行 `make pipeline-16k` 并通过 `make pipeline-status` 观察进度。

---

## 步骤三：声学特征提取 (Acoustic Feature Preparation)

提取 24 kHz 原始波形、80 维对数 Mel 频谱、连续基频（F0 / Pitch）、清浊音标志（Voiced）与能量曲线（RMS Energy）：

```bash
python -m tiny_voca_zh.prepare \
  --inputs data/qwen_synthetic_dataset/audio \
  --manifest data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/features
  # 可选：指定 --speaker F1|M1|F2|F3；默认优先读取 manifest 或根据音频文件名后缀自动识别
```

输出保存在 `data/features/` 目录，包含每条语音的 `.pt` 声学张量、校验指纹 `preparation.json`（支持增量缓存跳过已完成条目）与汇总索引 `features.jsonl`。

---

## 步骤四：音素标注与 CTC 强制对齐 (Forced Alignment & Annotation)

运行汉语 G2P（文本归一化 + 声母韵母切分 + 变调处理），并使用 CTC 对齐算法计算每个音素精确的帧时长（Durations）：

```bash
python -m tiny_voca_zh.annotate \
  --features data/features \
  --transcripts data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/annotations \
  --split all \
  --strict-qc
```

生成供训练使用的 `data/annotations/{train,validation,test}.jsonl` 与质量报告 `data/annotations/annotations.json`（同样具备指纹感知增量缓存）。

---

## 步骤五：训练正确性验证门禁 (Verification Gates: G0–G3)

禁止跳过数据校验直接全量开训，也禁止基于旧权重做短微调充当“快速验证”。请按门禁顺序验证数据底座、训练链路与对齐配方：

1. **G0 + G1 数据与对齐体检**：
   ```bash
   make verify-data SNAP=data/snapshots/baseline
   # 对 16k 全量语料：
   make verify-data SNAP=data/snapshots/qwen_16k_v1 AUDIO_ROOT=data/qwen_synthetic_dataset
   ```
   包含：无 prompt 重新筛查（`rescreen`）、manifest/features/annotations 三方对齐与跨集防泄漏校验（`provenance`）、验证集教师底线与 step-0 随机初始化检查（`asr-floor`）、以及不依赖 pyin 的独立信号对齐体检（`alignment`）。
2. **G2 从零过拟合 32 条（排查代码与尺度 Bug）**：
   ```bash
   make verify-overfit SNAP=data/snapshots/baseline
   ```
   在 32 条均衡（F1、M1、F2、F3 各 8 条，或双音色各 16 条）多样化干净样本上从零训练 2000 步（关闭 GAN），并对比三种推理模式（A 全部给真实值 / B 只给真实时长 / C 完全由模型预测）的 CER。
3. **G3 干净对齐 vs 脏对齐对照实验（验证训练方式）**：
   ```bash
   make verify-ablation SNAP=data/snapshots/baseline
   ```
   在完全相同的文本与随机种子下对比修复前后的对齐标注，确认未见验证集上的 `duration_length_error` 与 `mel` 稳定改善且各音色（F1/M1/F2/F3）同步收益。

---

## 步骤六：两阶段端到端模型训练 (Two-Phase Training)

`tiny-voca` 的核心在于两阶段训练法，在大幅减少参数量的同时保证音质饱满无杂音：

```bash
# 前台启动（自动校验 SNAP 下的 G0+G1 门禁，默认 SNAP=data/snapshots/baseline，输出 runs/baseline）
make train

# 后台启动（日志写入 runs/baseline/train.out、PID 写入 runs/baseline/train.pid）
make train-bg
make train-status

# 断点续训（--resume 自动保留原 checkpoint 的 config.speakers）
make train-resume RESUME=runs/baseline/checkpoint_latest.pt

# 16k 全量语料通过 make verify-data 后，切换至 104k 步配方：
make train-bg SNAP=data/snapshots/qwen_16k_v1 STEPS=104000 GAN_START=8000 HALF_LIFE=50000 TEACHER_HOLD=10000 TEACHER_RAMP=50000
```

### 训练阶段解析：
1. **阶段 1：纯谱回归阶段（步骤 0 ~ 8,000）**
   - 目标：让时长预测器、基频预测器、文本编码器与源-滤波复倒谱头快速建立基本的语音轮廓。
   - 损失项：多分辨率 STFT 损失 + 80 维 Mel 谱 L1 损失 + 时长 MSE + 基频与清浊度交叉熵。
2. **阶段 2：多尺度 GAN 对抗精调（步骤 8,000 ~ 60,000 / 104,000）**
   - 启用 **多周期判别器 (MPD, 周期 2, 3, 5, 7, 11)** 与 **多分辨率频谱判别器 (MRD)**，并配合 `2000` 步 GAN Warmup、特征匹配权重 `20.0` 与动态梯度范数平衡（`--gan-ratio 0.5`）。
   - 消除纯均方误差回归导致的发闷与平滑效应，使辅音爆破音清脆、元音共振峰清晰。

---

## 步骤七：金标评测、ONNX 导出与多端部署

训练完成后，运行 12 句 4 音色金标盲测，并一键导出静态 ONNX 计算图同步至 Web 与 Android：

```bash
# 12 句金标测试集评测（覆盖 F1/M1/F2/F3，输出分音色 CER 与 RTF）
make eval-golden CHECKPOINT=runs/baseline/checkpoint_best.pt

# 导出静态 ONNX 并同步至 Web 静态资源目录
make export-web CHECKPOINT=runs/baseline/checkpoint_best.pt

# 同步模型与词典资产至 Android 工程
make export-android

# 启动本地 8080 端口静态 Web 演示页试听
make web-serve
```

---

## 附录：迁移微调旧 IPA 底座（Legacy Warm Start）

旧版 `tiny-voca-zh-legacy.pt` 使用 76 个 IPA token、3 档重音和 `F2/M2` 说话人嵌入，不能作为当前中文前端的普通 `--resume` 检查点。使用 `--legacy-warm-start` 时，训练器会加载所有形状兼容的共享层，将中文 token embedding 初始化为对应 IPA 行的均值，将 6 个声调映射至旧 3 档重音，并将说话人嵌入迁移至当前中文音色空间。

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

> 这仅用于迁移可行性对照实验，并非生产质量配方。比较迁移运行与随机初始化基线时，应固定训练/验证划分、未见文本和 ASR CER。
