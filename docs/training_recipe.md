# tiny-voca-zh 训练方案与 Apple Silicon 实战手册 (Training Recipe)

本项目采用端到端知识蒸馏与物理源-滤波两阶段训练流水线，默认教师模型为 **`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`**，针对 Apple Silicon Mac Studio（统一内存 24GB+ / 128GB, MPS）与 CUDA GPU 深度优化。

```mermaid
flowchart TD
    A["1. 16k 汉语文料生成<br/>scripts/build_text_zh.py"] --> B["2. Qwen3-TTS 4音色合成 + 异步无提示 ASR 筛查<br/>scripts/generate_audio_qwen.py (CER <= 5%)"]
    B --> C["3. 声学特征提取<br/>tiny_voca_zh.prepare (80-Mel / 分说话人 F0 / RMS)"]
    C --> D["4. 汉语 G2P 与强制对齐<br/>tiny_voca_zh.annotate (--split all --strict-qc)"]
    D --> E["5. 验证门禁 G0–G3<br/>make verify-data / verify-overfit / verify-ablation"]
    E --> F["6. 两阶段端到端训练<br/>make train / train-bg (0-8k 预热, 8k+ MPD/MRD GAN)"]
    F --> G["7. 金标评测与多端导出<br/>make eval-golden / export-web / export-android"]
```

---

## 0. 环境准备与 Apple Silicon (MPS) 调优

### 安装核心依赖

```bash
# 1. 项目基础与测试依赖（Python >= 3.10）
uv pip install -e ".[dev]"

# 2. 教师模型蒸馏、无提示 ASR 筛查与声学特征提取依赖
uv pip install qwen-tts funasr faster-whisper librosa scipy zhconv

# 3. 验证环境与 MPS 可用性
.venv/bin/python -c 'import qwen_tts, librosa, scipy, zhconv, torch; print("MPS:", torch.backends.mps.is_available())'
```

### Apple Silicon MPS 必备环境变量

在 macOS（M1/M2/M3/M4 Max/Ultra 统一内存）上运行流水线或训练前导出以下环境变量（`scripts/run_16k_pipeline.sh` 与 `scripts/train_mac_studio.sh` 已内置）：

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1          # 稀有未实现 MPS 算子自动回退 CPU，防崩溃
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0   # 释放统一内存上限（突破默认 70% 水位限制）
export OMP_NUM_THREADS="$(sysctl -n hw.ncpu)" # 跑满 CPU 多核进行音频预处理与对齐
export PYTHONUNBUFFERED=1                     # 禁用输出缓冲，tail -f 实时可见进度
```

---

## 步骤一：生成训练文本语料 (Build Text Scripts)

生成 16,000 句覆盖日常对话、数字/日期/时间/货币、多音字与变调模式的中文文本（固定种子切分 90% Train / 5% Validation / 5% Test）：

```bash
python scripts/build_text_zh.py \
  --output data/corpus_zh_16k.jsonl \
  --count 16000 \
  --seed 20261116
```

---

## 步骤二：Qwen3-TTS 教师合成与无提示 ASR 质检

### Qwen3-TTS CustomVoice 内置发音人实测选型

| Speaker | 定位与语言 | 实测基频 $F_0$ | ASR 表现 | 选型结论 |
|---|---|---|---|---|
| **`serena`** | 普通话标准女声 | ~245 Hz | CER < 2.5% | **采用为 `F1`**，吐字规整、声韵母边界稳定 |
| **`uncle_fu`** | 成熟普通话男声 | ~180 Hz | CER < 5.0% | **采用为 `M1`**，发音扎实、无口音吞字 |
| **`vivian`** | 成熟御姐音 | ~185 Hz | CER < 2.5% | **采用为 `F2`**，低沉磁性、胸腔共鸣丰富 |
| **`ono_anna` / `mia`** | 清脆少女音 | ~285 Hz | CER < 5.0% | **采用为 `F3`**（模型不含 `mia` 时自动路由至 `ono_anna`） |
| `dylan` | 北京口音男声 | ~148 Hz | CER 15%–50% | **弃用**：北京腔儿化音与吞字严重，Prompt 无法消除 |
| `eric` | 四川方言男声 | ~165 Hz | CER 50%–67% | **弃用**：方言口音无法作为普通话基准 |

> **定制全新非内置音色**：运行 `make design-voices`（`scripts/design_voice_candidates.py`）生成候选干声并盲听固化参考 WAV，再使用 `Qwen3-TTS-12Hz-1.7B-Base` 克隆模式批量生成，杜绝句间音色漂移。

### 执行合成与后台一键流水线

```bash
# 单步执行教师音频合成与质检（支持 F1/M1/F2/F3 平行语料）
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

**核心机制**：
1. **长度排序分桶与异步质检**：默认按归一化文本长度排序减少自回归 padding 尾延迟（`--no-sort` 可关闭），后台线程队列并行执行 ASR 筛查与落盘。
2. **声学 + 无提示 ASR 双层质检**：校验时长（0.5s–35s）、峰值（< 0.999）与 RMS（≥ 0.005），再经统一接口 `load_asr(backend="auto")`（优先 `FunASR paraformer-zh`，不传 `initial_prompt`）识别，两侧统一数字归一化后仅保留 `CER <= 5%`。
3. **峰值归一化与断点续跑**：通过样本峰值归一化至 `0.95` 保存为 24 kHz 单声道 `.wav`；`state.sqlite` 记录每条状态与重试次数（`--max-attempts`），中断后重跑自动续接。

**推荐：一键后台串联步骤一至步骤四**：

```bash
# 全量 16k 后台流水线（支持断点续跑）与状态查看
make pipeline-16k
make pipeline-status

# 小规模试跑（自动隔离至 data/*pilot* 目录，不污染全量数据）
make pipeline-16k VOICES=F1,M1,F2,F3 LIMIT=200

# 查询 SQLite 入库统计（accepted / rejected）
.venv/bin/python -c 'import sqlite3; db=sqlite3.connect("data/qwen_synthetic_dataset/state.sqlite"); print(dict(db.execute("SELECT status, count(*) FROM clips GROUP BY status").fetchall()))'
```

---

## 步骤三：声学特征提取 (`prepare.py`)

提取 24 kHz 波形、80 维 Slaney Log-Mel（`n_fft=1024, hop=256`）、分说话人自适应 `pyin` + 归一化 FFT 自相关救援 $F_0$、清浊标志与中心对齐 Hann 加窗时域 RMS 能量：

```bash
python -m tiny_voca_zh.prepare \
  --inputs data/qwen_synthetic_dataset/audio \
  --manifest data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/features
```

| 说话人 | $f_{0,\min}$ | $f_{0,\max}$ | 参考 $f_0$ | `pyin` 窗长 | 设计目的 |
|---|---:|---:|---:|---:|---|
| **`F1`** | 100 Hz | 420 Hz | 220 Hz | 1024 | 标准女声中正音域 |
| **`M1`** | 55 Hz | 320 Hz | 160 Hz | 2048 | 提升低频男声频域分辨率，防次谐波锁死 |
| **`F2`** | 85 Hz | 360 Hz | 180 Hz | 1536 | 兼顾御姐音低频下探与浊音召回 |
| **`F3`** | 130 Hz | 520 Hz | 280 Hz | 1024 | 防止少女音高频上冲被截断或半频误判 |

- 输出目录包含 `.pt` 张量、`features.jsonl` 与指纹 `preparation.json`（支持指纹一致时增量跳过已完成条目）。
- **能量量纲注意**：帧能量采用 Hann 加窗时域 RMS（正常语音 $\log(\text{RMS}) \approx -2.0$，对齐 `Config(energy_mean=-4.0, energy_scale=2.0)`），严禁将历史旧特征缓存与新代码混用。

---

## 步骤四：音素标注与强制对齐 (`annotate.py`)

运行汉语 G2P（文本归一化 + 声韵母切分 + 变调），结合时间戳、能量谷静音切分与 CTC Viterbi 解码计算每音素帧时长：

```bash
python -m tiny_voca_zh.annotate \
  --features data/features \
  --transcripts data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/annotations \
  --split all \
  --strict-qc
```

- `--strict-qc` 质量探针自动将单帧音素过多、辅音超长（> 7 帧）、清浊翻转错位等异常样本隔离至 `*.rejected.jsonl`。
- 自适应静音谷门限 `min(p30_energy, p95_energy - 2.4)` 与标点停顿上限（训练 120 帧 / 推理 80 帧）可防止吞尾音或长停顿挤压下一字。
- 输出 `data/annotations/{train,validation,test}.jsonl` 与 `annotations.json`（同样支持指纹增量缓存）。

---

## 步骤五：训练正确性验证门禁 (Verification Gates: G0–G3)

禁止跳过数据校验直接全量开训，也禁止基于旧权重做短微调充当“快速验证”。请按序执行：

1. **G0 + G1 数据与对齐体检**：
   ```bash
   make verify-data SNAP=data/snapshots/baseline
   # 对 16k 全量语料：
   make verify-data SNAP=data/snapshots/qwen_16k_v1 AUDIO_ROOT=data/qwen_synthetic_dataset
   ```
   执行无 prompt 重新筛查（`rescreen`）、三方对齐与跨集防泄漏校验（`provenance`）、教师 ASR 底线与 step-0 检查（`asr-floor`）以及独立信号对齐体检（`alignment`）。
2. **G2 32 条从零过拟合（排查代码与尺度 Bug）**：
   ```bash
   make verify-overfit SNAP=data/snapshots/baseline
   ```
   在 32 条均衡样本上从零训练 2000 步（无 GAN），对比 A（全真值）/ B（真时长）/ C（全预测）三档推理 CER。
3. **G3 干净对齐 vs 脏对齐对照实验**：
   ```bash
   make verify-ablation SNAP=data/snapshots/baseline
   ```
   固定同文本与种子验证干净对齐在未见验证集与各音色上稳定带来 `duration_length_error` 与 `mel` 改善。

---

## 步骤六：两阶段端到端模型训练 (`train.py`)

```bash
# 前台启动（自动检查 SNAP 下的 G0+G1 门禁，默认 60k 步，输出 runs/baseline）
make train

# 后台启动与日志/状态查看
make train-bg
make train-status

# 断点续训（--resume 自动保留原 checkpoint 的 config.speakers）
make train-resume RESUME=runs/baseline/checkpoint_latest.pt

# 16k 全量语料 104k 步配方
make train-bg SNAP=data/snapshots/qwen_16k_v1 STEPS=104000 GAN_START=8000 HALF_LIFE=50000 TEACHER_HOLD=10000 TEACHER_RAMP=50000
```

**两阶段训练配方**：
1. **阶段 1：频谱回归预热（0 ~ 8,000 步）**：多分辨率 STFT + 80 维 Mel L1 + 时长 MSE + 基频/清浊/能量损失，`FRAME_BUDGET=4800`，`BucketSampler` 多说话人均衡采样。
2. **阶段 2：多尺度 GAN 对抗精调（8,000 ~ 60,000 / 104,000 步）**：启用 MPD（周期 2, 3, 5, 7, 11）+ MRD，配合 `2000` 步 GAN Warmup、冻结 Critic 同权重重算 Feature Matching（权重 `20.0`）、基于输出波形梯度范数的自适应 GAN 缩放（`--gan-ratio 0.5`）及 Teacher Forcing 退火（`1.0 -> 0.1`），有效消除高频金属杂音与发闷感。

> **Legacy 一键调度脚本**：`./scripts/train_mac_studio.sh` 默认仅做冒烟运行（1,000 句、2,000 步、500 步开 GAN）；完整训练请优先使用上方 `make verify-data` + `make train-bg` 门禁流程，或显式传参 `--count 16000 --steps 104000 --gan-start 8000`。

---

## 步骤七：金标评测、ONNX 导出与多端部署

```bash
# 12 句 4 音色金标测试集评测（输出分音色 CER 与 RTF；单音色可用 eval-f1/m1/f2/f3）
make eval-golden CHECKPOINT=runs/baseline/checkpoint_best.pt

# 导出静态 ONNX（自动同步 weights/tiny-voca-zh.pt）并更新 Web 与 Android 资产
make export-web CHECKPOINT=runs/baseline/checkpoint_best.pt
make export-android

# 启动本地 8080 端口静态 Web 演示页试听
make web-serve
```

---

## 排错手册与常见 FAQ

### Q1：合成语音出现杂音、电音、沙哑或爆音，按什么顺序排查？
1. **削波爆音**：确认输出峰值经过 `limit_peak(..., 0.99)` 限幅（Python `infer.py`、Web `worker.js`、Android `TtsEngine.kt` 均已内置；Web 端注意静态资源缓存版本）。
2. **F0 异常或半频劈叉**：抽查特征 `.pt` 中的 `f0` 与 `voiced`，确认未退化为恒定值且使用了对应说话人的 `prepare.py` 音域/窗长；严禁混用旧版 STFT 幅度能量特征缓存。
3. **训练步数不足或 GAN 震荡**：未过 `--gan-start`（8,000 步）前声音偏闷属正常现象；开启 GAN 后若发炸，确认已启用 `--gan-ratio 0.5` 与 `--gan-warmup 2000`。
4. **对齐错位与教师口音**：检查 `data/annotations/*.rejected.jsonl`，若剔除率过高（> 10%），排查教师发音人口音或重跑 `make verify-data`。

### Q2：数据生成或训练中途断电/中断怎么办？
- **数据阶段**：重跑 `make pipeline-16k`，`state.sqlite` 及 `prepare`/`annotate` 指纹缓存会自动跳过已完成条目。
- **训练阶段**：使用 `make train-resume RESUME=runs/<name>/checkpoint_latest.pt` 无损续训。

### Q3：如何新增自定义发音人？
1. 准备 3–5 秒纯净干声（或通过 `make design-voices` 试听固化），用 `Qwen3-TTS-12Hz-1.7B-Base` 克隆生成语料并在 `manifest.jsonl` 中标记目标 speaker（如预留槽位 `M2`）。
2. 完成 `prepare` → `annotate` → `make verify-data` → `make train`（`train.py` 会自动扩展 `Config.speakers`）。
3. 在 `src/tiny_voca_zh/infer.py` 登记 `AVAILABLE_VOICES` / `VOICE_PROFILES` 后重新执行 `make export-web && make export-android`。

### Q4：Mac Studio 长时间满载训练的温控是否正常？
MPS GPU 占用 80%–95%、温度 65°C–80°C 属正常工况，可用 `sudo powermetrics --samplers gpu_power` 监控功耗。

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
