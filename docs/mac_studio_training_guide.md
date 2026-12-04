# tiny-voca-zh：Apple Silicon Mac Studio 训练与实战全指南（新手精讲版）

本文档专为**首次接触语音合成（TTS）、知识蒸馏与深度学习训练的新手开发者**编写。文档基于 Apple Silicon Mac Studio 平台，系统性拆解 `tiny-voca-zh` 的技术原理、环境搭建、数据生成、模型训练与推理导出的完整生命周期，并详细记录声音杂音排查与发音人选型的工程实践。

---

## 目录
- [1. 核心概念科普：什么是 tiny-voca-zh？](#1-核心概念科普什么是-tiny-voca-zh)
  - [1.1 传统 TTS vs tiny-voca-zh](#11-传统-tts-vs-tiny-voca-zh)
  - [1.2 为什么采用“知识蒸馏”？](#12-为什么采用知识蒸馏)
  - [1.3 核心技术术语大白话解析](#13-核心技术术语大白话解析)
  - [1.4 为什么以前合成的声音会有“杂音”？](#14-为什么以前合成的声音会有杂音)
- [2. 硬件环境与 MPS 参数全景解析](#2-硬件环境与-mps-参数全景解析)
  - [2.1 Apple Silicon 统一内存的优势](#21-apple-silicon-统一内存的优势)
  - [2.2 核心依赖安装](#22-核心依赖安装)
  - [2.3 MPS 环境变量逐行详解](#23-mps-环境变量逐行详解)
- [3. 全流程五大阶段逐步拆解与避坑指南](#3-全流程五大阶段逐步拆解与避坑指南)
  - [阶段 1：汉语文料构建（Text Corpus）](#阶段-1汉语文料构建text-corpus)
  - [阶段 2：教师音频合成与智能 ASR 质检（发音人选型）](#阶段-2教师音频合成与智能-asr-质检发音人选型)
  - [阶段 3：声学特征提取（Mel / F0 / Energy）](#阶段-3声学特征提取mel--f0--energy)
  - [阶段 4：声韵母切分与强制时长对齐（Annotation）](#阶段-4声韵母切分与强制时长对齐annotation)
  - [阶段 5：两阶段 GAN 训练（从基础发音到高保真）](#阶段-5两阶段-gan-训练从基础发音到高保真)
- [4. 一键自动化脚本运行指南](#4-一键自动化脚本运行指南)
  - [4.1 数据流水线一键脚本（`run_16k_pipeline.sh`）](#41-数据流水线一键脚本run_16k_pipelinesh)
  - [4.2 训练调度脚本（`train_mac_studio.sh`）](#42-训练调度脚本train_mac_studiosh)
- [5. 模型导出与推理试听](#5-模型导出与推理试听)
- [6. 新手常见排错手册与音质调优 FAQ](#6-新手常见排错手册与音质调优-faq)

---

## 1. 核心概念科普：什么是 tiny-voca-zh？

### 1.1 传统 TTS vs tiny-voca-zh
在传统的语音合成或者当红的大语言模型语音系统（如 Qwen3-TTS 1.7B、CosyVoice、ChatTTS）中，模型体积动辄数 GB，需要高端独立显卡，且生成一段语音需要几十秒甚至数秒的“首包延迟（TTFT）”，无法直接嵌入到手机、扫地机器人、车载设备或本地浏览器中离线运行。

**`tiny-voca-zh` 的定位是极端轻量化（仅 4.54M 参数，约 18 MB PyTorch / 21 MB ONNX 体积）的中文神经语音合成系统**：
- **极小**：模型权重仅 ~18 MB（ONNX ~21 MB），声码器仅 25.8k 参数，内存占用极低。
- **极快**：在 Apple Silicon 与主流 CPU 上单核实时率（RTF）低于 `0.015`（>70 倍实时率，生成 1 秒语音不到 15 毫秒）。
- **纯本地**：不需要联网、不需要调用云端 API，完全在设备本地或浏览器离线执行。

### 1.2 为什么采用“知识蒸馏”？
一个只有 4.54M 参数的轻量模型，如果直接用杂乱的人工录音去训练，由于参数容量受限，很难拟合复杂多变的录音室差异与底噪。

因此，本项目采用**知识蒸馏（Knowledge Distillation）**策略：
1. **教师模型（Teacher）**：使用通义千问 `Qwen3-TTS-12Hz-1.7B-CustomVoice`。它发音标准、语调平稳、无外界环境底噪。
2. **生成语料**：让教师模型按 4 个音色（`F1/M1/F2/F3`）朗读 16,000 句精选中文语料，生成最多 64,000 段纯净的 24 kHz 音频（双音色模式为 32,000 段）。
3. **质检过滤**：用统一无提示中文 ASR（`FunASR paraformer-zh`，不传参考文本 prompt）当“考官”，将 CER > 5% 的漏字、多字或含混音频自动剔除。
4. **学生模型（Student，tiny-voca-zh）**：让 `tiny-voca-zh` 拟合教师的声学特征与强制对齐音素时长，在极低参数量下达到清晰自然的普通话发音。

#### 端到端知识蒸馏与双层质检全流程图

```mermaid
flowchart TD
    subgraph S1["阶段 1：汉语文料构建 (build_text_zh.py)"]
        A["生成 16,000 句中文文料<br/>(日常对话 / 数字金额 / 变调 / 多音字)"] --> A1["固定种子切分 90% Train / 5% Val / 5% Test<br/>输出: data/corpus_zh_16k.jsonl"]
    end

    subgraph S2["阶段 2：教师合成与双层质检 (generate_audio_qwen.py)"]
        A1 --> B["教师模型: Qwen3-TTS-12Hz-1.7B-CustomVoice<br/>F1: serena | M1: uncle_fu | F2: vivian | F3: ono_anna (mia自动路由)"]
        B --> C["按长度分桶批量生成 24kHz 候选音频 (4音色最多64,000段)"]
        C --> D{"第 1 层：声学硬性筛查<br/>0.5s ≤ 时长 ≤ 35s<br/>峰值 < 0.999 & RMS ≥ 0.005"}
        D -- "不达标 (静音/爆音/过长)" --> REJ1["标记 rejected<br/>记录至 state.sqlite"]
        D -- "通过" --> E{"第 2 层：无提示中文 ASR 质检 (FunASR)<br/>数字归一化后计算字错误率 CER ≤ 5%"}
        E -- "CER > 5% (吞字/多字/幻觉)" --> REJ1
        E -- "通过 (CER ≤ 5%)" --> F["峰值归一化至 0.95<br/>落盘 audio/*.wav + manifest.jsonl"]
    end

    subgraph S3["阶段 3：声学特征提取 (prepare.py)"]
        F --> G["提取 4 大声学物理特征"]
        G --> G1["1. 原始波形 wave (24kHz)"]
        G --> G2["2. 80 维 Slaney Log-Mel 频谱 (n_fft=1024, hop=256)"]
        G --> G3["3. 说话人自适应 pyin 基频 F0 & 自相关救援<br/>(F1: 100~420Hz / M1: 55~320Hz / F2: 85~360Hz / F3: 130~520Hz)"]
        G --> G4["4. 帧级对数有效值能量 (Log RMS Energy)"]
        G1 & G2 & G3 & G4 --> H["打包保存 features/feat_*.pt + features.jsonl"]
    end

    subgraph S4["阶段 4：声韵母切分与强制时长对齐 (annotate.py + align.py)"]
        H --> I["中文前端处理 (tn + jieba + pypinyin)<br/>文本归一化 → 声母/韵母 + 6 声调变调序列"]
        I --> J["Whisper 词级时间戳 + LCS 动态规划字符锚定<br/>结合清浊音跳变点切分声母/韵母帧时长"]
        J --> K{"第 3 层：对齐质量探针 (--strict-qc)<br/>单帧比例 ≤ 5% | 句尾静音占比 ≤ 15%<br/>清浊音翻转吻合率 ≥ 20%"}
        K -- "对齐异常" --> REJ2["移入 *.rejected.jsonl 隔离"]
        K -- "通过质检" --> L["生成训练/验证/测试标注集<br/>annotations/{train,validation,test}.jsonl"]
    end

    subgraph S5["阶段 5：学生模型两阶段蒸馏训练与导出 (train.py + export.py)"]
        L --> M["学生模型: tiny-voca-zh (4.54M 参数)"]
        M --> M1["阶段 A (0~8,000 步): 纯声学回归预热<br/>(时长 + 基频 + 清浊音 + 能量 + Mel + 多分辨率 STFT)"]
        M1 --> M2["阶段 B (8,000~104,000 步): 引入 MPD + MRD 对抗判别器<br/>+ 动态梯度范数平衡 + Teacher Forcing 退火"]
        M2 --> N["导出生产级权重<br/>checkpoint_best.pt & weights/tiny-voca-zh.onnx"]
    end
```

### 1.3 核心技术术语大白话解析

如果你第一次接触音频处理，以下术语会贯穿整个项目：
- **采样率（Sample Rate，本项目为 24000 Hz / 24kHz）**：声音本质是机械波。采样率表示每秒钟在波形上采样的点数。24kHz 意味着 1 秒钟有 24,000 个浮点数。采样率越高，声音细节越丰富。
- **Mel 频谱（Mel-Spectrogram）**：人耳对高频和低频的声音敏感度是非线性的。Mel 频谱将复杂的声波按人类听觉特性切分为 80 个频段的“能量热力图”。模型的核心任务就是把文本预测成这张 Mel 频谱。
- **基频（Fundamental Frequency / $F_0$ / 音调）**：声带振动的基准频率，决定了声音听起来是高亢还是低沉。
  - 男声基频通常在 70 Hz ~ 250 Hz 之间；
  - 女声基频通常在 130 Hz ~ 380 Hz 之间。
- **清浊音（Voiced / Unvoiced）**：
  - **浊音（Voiced）**：声带振动发出的声音（如汉语所有的韵母 `a, o, e, i, u, v` 以及声母 `m, n, l, r`），有明确的 $F_0$ 音高。
  - **清音（Unvoiced）**：声带不振动、仅靠气流摩擦发出的声音（如声母 `s, sh, f, c, ch, p, t, k`），没有固定音调。
- **声码器（Vocoder / SourceFilter）**：将预测出的二维 Mel 频谱与基频 $F_0$ 还原为人类可听的一维空气振动波形（WAV）。tiny-voca 采用超轻量源-滤波器（Source-Filter）架构，包含一个声带脉冲发生器与全极点滤波器。

### 1.4 为什么以前合成的声音会有“杂音”？

在开发初期，你可能会听到“金属嗡鸣”、“电流杂音”或“失真爆音”，核心技术排查结论如下：

1. **基频提取切片越界导致“假常数”**：
   - 提取 $F_0$ 时，旧版代码因维度切片未对齐（406 帧 vs 405 帧）悄悄触发异常，回退为全时段恒定 230Hz 与伪能量浊音标记（浊音率达 98.5%）。清音声母（如 `s, sh`）被强行注入 230Hz 蜂鸣，导致声音如同“电子机器人蜂鸣杂音”。修复后使用真实的 `pyin` 提取动态音高，杂音彻底消失。
2. **发音人口音与吞音（Dylan 的北京口音缺陷）**：
   - 如果教师音频有吞音（如将“冰糖葫芦”读成“冰糖糊弄/糊涂”）、儿化音泛滥，强制对齐时声韵母边界会发生严重错位。学生模型拟合了这种错位，就会在字与字衔接处产生断音与杂音。
3. **声码器极低频共振**：
   - 当男性声音基频低于 80Hz 时，极低频的二次谐波若增益过大，轻量声码器极易产生气流爆破音。

---

## 2. 硬件环境与 MPS 参数全景解析

### 2.1 Apple Silicon 统一内存的优势
Mac Studio（M1/M2/M3/M4 Max/Ultra，配备 32GB、64GB 或 128GB 统一内存）是进行语音合成模型训练的理想工作站：
- **零数据拷贝**：CPU、GPU（Metal）和神经引擎（Neural Engine）共享同一块物理内存池。传统 PC 在 GPU 和 CPU 之间传输几百 MB 的音频数据会成为性能瓶颈，而在 Mac Studio 上无需跨总线拷贝。
- **超大显存可用**：128GB 统一内存可以允许 PyTorch MPS 直接调度高达上百 GB 的显存，无论加载 1.7B 教师模型还是以 32 的大 Batch 训练，都不会发生 CUDA OOM（显存溢出）。

### 2.2 核心依赖安装

在仓库根目录下确保 Python 虚拟环境已激活，安装所需的所有第三方计算库：

```bash
# 1. 基础开发与测试依赖
uv pip install -e ".[dev]"

# 2. 教师模型合成、无提示 ASR 质检与声学特征提取依赖
uv pip install qwen-tts funasr faster-whisper librosa scipy zhconv

# 3. 快速健康检查
.venv/bin/python -c 'import qwen_tts, librosa, scipy, zhconv, torch; print("PyTorch MPS可用:", torch.backends.mps.is_available())'
```

### 2.3 MPS 环境变量逐行详解

在运行任何 Python 脚本前，必须在终端中导出以下环境变量（脚本 `run_16k_pipeline.sh` 和 `train_mac_studio.sh` 已内置集成）：

```bash
# 允许未适配 MPS 的稀有 PyTorch 算子自动回退到 CPU 执行，避免程序直接报错崩溃
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 移除 MPS 默认的内存水位配额保护（默认约占用 70% 物理内存就会报错），让 128GB 内存完全被 PyTorch 调度
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

# 强制 OpenMP 多线程匹配 Mac Studio 的全部 CPU 核心数（如 16 核），加速数据解压缩与预处理
export OMP_NUM_THREADS="$(sysctl -n hw.ncpu)"

# 禁用 Python 标准输出缓冲，确保 tail -f 查看实时日志时每一行进度即刻刷新
export PYTHONUNBUFFERED=1
```

---

## 3. 全流程五大阶段逐步拆解与避坑指南

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者 / Mac Studio
    participant T as 文本生成器 (build_text_zh.py)
    participant Q as 教师模型 (generate_audio_qwen.py)
    participant A as 无提示 ASR 质检 (FunASR)
    participant F as 特征提取 (prepare.py)
    participant N as 强制对齐 (annotate.py)
    participant M as 模型训练 (train.py)

    Dev->>T: 生成 16,000 句汉语文料 (固定种子)
    T-->>Dev: 输出 corpus_zh_16k.jsonl
    Dev->>Q: 长度分桶批量合成 (F1/M1/F2/F3)
    Q->>A: 异步线程队列识别并计算 CER
    A-->>Q: 筛选保留 CER <= 5% 的优质音频
    Q-->>Dev: 写入 state.sqlite 与 manifest.jsonl
    Dev->>F: 提取 80-Mel + 分说话人 pyin F0 + RMS 能量
    F-->>Dev: 存储为 features.jsonl 与 .pt 向量
    Dev->>N: 拼音声韵母对齐与严苛质检 (--split all)
    N-->>Dev: 输出 train / validation / test.jsonl
    Dev->>M: 通过 G0-G1 门禁后执行两阶段 GAN 训练
    M-->>Dev: 产出模型 Checkpoint 并导出 ONNX
```

### 阶段 1：汉语文料构建（Text Corpus）

**目的**：为模型准备 16,000 句结构多样、词汇丰富、覆盖各种数字、时间、问候语和长短句的中文文本。

```bash
.venv/bin/python scripts/build_text_zh.py \
  --count 16000 \
  --seed 20261116 \
  --output data/corpus_zh_16k.jsonl
```

- **文料分布**：内置 90% 训练集（14,400 句）、5% 验证集（800 句）、5% 测试集（800 句）。
- **文本归一化（Text Normalization, TN）**：文本中的“128元5角”会被正确转换为“一百二十八元五角”，避免读法歧义。

---

### 阶段 2：教师音频合成与智能 ASR 质检（发音人选型）

**目的**：调用通义千问 Qwen3-TTS 1.7B 模型按长度分桶批量合成 4 音色语音，并通过后台异步线程队列调用无提示中文 ASR（优先 `FunASR paraformer-zh`）进行质检筛选。

#### 官方 Speaker 实测声学校验对比

| Speaker | 推荐语言 / 口音 | 平均基频 $F_0$ | 实测 ASR 表现 | 选型结论 |
| :--- | :--- | :--- | :--- | :--- |
| **`serena`** | **中文（普通话女声）** | **~245 Hz** | **CER < 2.5%** | **【采用为 F1】温柔清澈，吐字规整中正，声韵母边界稳定** |
| **`uncle_fu`** | **中文（成熟男声）** | **~180 Hz** | **CER < 5.0%** | **【采用为 M1】发音极其扎实，无任何口音与吞音** |
| **`vivian`** | **中文（成熟御姐音）** | **~185 Hz** | **CER 0.0%** | **【采用为 F2】沉稳干练，胸腔共鸣丰富，声线磁性成熟** |
| **`ono_anna` / `mia`** | **中文（清脆少女音）** | **~285 Hz** | **CER < 5.0%** | **【采用为 F3】清澈灵动；当模型无 `mia` 时自动路由至 `ono_anna`** |
| `dylan` | 中文（北京口音青年男声） | ~148 Hz | CER 15%~50% | **【弃用】北京腔极重，严重吞字、儿化音，Prompt 无法消除** |
| `eric` | 中文（四川方言男声） | ~165 Hz | CER 50%~67% | **【弃用】成都市井方言，无法作为标准普通话基准** |

> [!IMPORTANT]
> **为什么不用 Dylan？**
> Dylan 的官方定义就是 `Chinese (Beijing Dialect)`。在实际测试中，“冰糖葫芦”会被读成“冰糖糊弄/糊弱”，哪怕输入强提示词要求“一级甲等新闻联播播音”，其底层的声学先验依然会顽固出现儿化与吞音，导致对齐错乱与杂音。因此，M1 必须选用稳重标准的 **`uncle_fu`**。

#### 执行合成命令

```bash
.venv/bin/python scripts/generate_audio_qwen.py \
  --scripts data/corpus_zh_16k.jsonl \
  --root data/qwen_synthetic_dataset \
  --device mps \
  --batch-size 16 \
  --asr-workers 4 \
  --cer-threshold 0.05 \
  --voices "F1,M1,F2,F3"
```

- **断点自愈机制（Resumable）**：内部使用 `state.sqlite` 数据库追踪每一段音频的处理状态。若中途按 `Ctrl+C` 或电脑关机，**再次运行完全相同的命令，会自动跳过已通过的音频，精准断点续跑**。

---

### 阶段 3：声学特征提取（Mel / F0 / Energy）

**目的**：从生成的 24kHz WAV 音频中，逐帧提取模型训练所需的全部声学物理量。

```bash
.venv/bin/python -m tiny_voca_zh.prepare \
  --inputs data/qwen_synthetic_dataset/audio \
  --manifest data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/features
```

#### 关键声学参数说明
- **Log-Mel 频谱**：采用 Slaney 刻度，FFT 窗口大小 1024，帧移（Hop Size）256（约每 10.67 毫秒提取一帧），共 80 个频带通道。
- **连续基频跟踪（`pyin` + 归一化 FFT 自相关救援，按说话人自适应窗长与音域）**：
  - 女声（`F1`，Serena）：$F_0$ 搜索范围 `100.0 Hz ~ 420.0 Hz`，参考基准 `220 Hz`，窗长 `1024`。
  - 男声（`M1`，Uncle_Fu）：$F_0$ 搜索范围 `55.0 Hz ~ 320.0 Hz`，参考基准 `160 Hz`，窗长 `2048`。
  - 御姐音（`F2`，Vivian）：$F_0$ 搜索范围 `85.0 Hz ~ 360.0 Hz`，参考基准 `180 Hz`，窗长 `1536`。
  - 少女音（`F3`，Mia/Anna）：$F_0$ 搜索范围 `130.0 Hz ~ 520.0 Hz`，参考基准 `280 Hz`，窗长 `1024`。
- **清浊音标志与帧能量**：结合 `pyin` 概率、自相关峰值与 Hann 加窗时域 RMS 能量门限，仅在有效浊音帧内做 3 点中值滤波。

---

### 阶段 4：声韵母切分与强制时长对齐（Annotation）

**目的**：将文本拆解为汉语声母和韵母（如“汉”-> `h`, `an4`），并将音频的帧数精确对应到每个音素上。

```bash
# 一次标注全部划分（train / validation / test），支持指纹增量缓存
.venv/bin/python -m tiny_voca_zh.annotate \
  --features data/features \
  --transcripts data/qwen_synthetic_dataset/manifest.jsonl \
  --output data/annotations \
  --split all \
  --strict-qc
```

- **`--strict-qc` 严苛质检**：自动剔除音素时长为 0、单字时长超过 1.5 秒、对齐抖动过大的坏样本，并将不良数据移入 `*.rejected.jsonl`，确保进入训练的数据 100% 干净。

---

### 阶段 5：两阶段 GAN 训练（从基础发音到高保真）

**目的**：训练学生模型，前 8,000 步学习基本发音规律，8,000 步后引入判别器（GAN）消除高频毛刺与发闷感。

```bash
# 推荐：先运行 G0+G1 数据与对齐验证门禁，再通过 Makefile 启动后台训练
make verify-data SNAP=data/snapshots/qwen_16k_v1 AUDIO_ROOT=data/qwen_synthetic_dataset
make train-bg SNAP=data/snapshots/qwen_16k_v1 STEPS=104000 GAN_START=8000 HALF_LIFE=50000 TEACHER_HOLD=10000 TEACHER_RAMP=50000
make train-status

# 或直接调用训练 CLI（当前默认配方：gan-ratio=0.5, gan-warmup=2000, frame-budget=4800）
.venv/bin/python -m tiny_voca_zh.train \
  --train data/annotations/train.jsonl \
  --validation data/annotations/validation.jsonl \
  --output runs/mac_studio_zh_v1 \
  --device mps \
  --steps 104000 \
  --lr 2e-4 \
  --warmup 1000 \
  --half-life 50000 \
  --gan-start 8000 \
  --gan-ratio 0.5 \
  --gan-warmup 2000 \
  --frame-budget 4800 \
  --save-every 5000 \
  --log-every 50
```

#### 学生模型内部蒸馏监督信号与两阶段训练流程图

```mermaid
flowchart LR
    subgraph Input["1. 语言学前端输入"]
        T["拼音声韵母 Token (80词表)<br/>+ 6 声调 Embedding<br/>+ 发音人 (F1/M1/F2/F3)"] --> ENC["Transformer 文本编码器<br/>(4 层 RoPE 自注意力)"]
    end

    subgraph DurStage["2. 时长蒸馏与帧展开"]
        ENC --> DP["时长与停顿预测器<br/>(Duration Predictor)"]
        DP -. "L2 回归 + BCE 损失" .-> TD["教师监督信号 1:<br/>Whisper 强制对齐帧时长"]
        ENC & TD --> EXP["长度调节器 (Length Regulator)<br/>按帧时长展开为帧级序列"]
    end

    subgraph ProsodyStage["3. 韵律蒸馏与 Teacher Forcing"]
        EXP --> PS["韵律 Transformer (2 层)<br/>预测: log_F0 / 清浊音 / 能量"]
        PS -. "L1 + BCE + 音高方差损失" .-> TP["教师监督信号 2:<br/>pyin 真实 F0 / Voiced / Energy"]
        PS & TP --> TF{"Teacher Forcing 门控<br/>(前1万步 100% 用真实值,<br/>随后 5万步退火至 0%)"}
    end

    subgraph AcousticStage["4. 声学解码与声码器波形蒸馏"]
        TF --> AS["声学 Transformer (5 层)"]
        AS -. "Mel 线性头 L1 损失" .-> TM["教师监督信号 3:<br/>80 维真实 Log-Mel 频谱"]
        AS --> VOC["Source-Filter 源-滤波器声码器<br/>(谐波脉冲串 + 噪声倒谱滤波)"]
        VOC --> WAVE["合成 24kHz 语音波形"]
        WAVE -. "0~104k 步全程:<br/>多分辨率 STFT + Mel 频谱损失" .-> TW["教师监督信号 4:<br/>Qwen3-TTS 真实 24kHz 波形"]
        WAVE -. "8,000 步开启:<br/>MPD (多周期) + MRD (多分辨率)<br/>GAN 对抗与特征匹配损失" .-> TW
    end
```

#### 训练阶段解析
1. **预热阶段（0 ~ 8,000 步）**：
   - 仅使用 Mel 频谱 L1 损失、多分辨率 STFT 损失、时长损失和基频音高损失。
   - 此时模型开始学会开口说话，吐字清晰度逐渐提升，但声音可能偏闷、略带机械味。
2. **对抗打磨阶段（8,000 ~ 104,000 步）**：
   - 引入 **多周期判别器（MPD，周期 2/3/5/7/11）** 与 **多分辨率频谱判别器（MRD）**。
   - 同时通过 Teacher Forcing 概率退火（如 `1.0 -> 0.1` 或 `0.0`），使声码器从“依赖真实教师基频”平滑过渡到“适应学生自己预测的基频”，消除推理时的音色割裂与高频毛刺。

---

## 4. 一键自动化脚本运行指南

为了免去手动执行每个阶段命令的繁琐，仓库提供了高度自动化的脚本。

### 4.1 数据流水线一键脚本（`run_16k_pipeline.sh`）

该脚本将**阶段 1（文本生成）、阶段 2（教师合成与 ASR 质检）、阶段 3（特征提取）、阶段 4（严格对齐与全划分标注）**全自动串联执行，全程支持断点续跑：

```bash
# 推荐通过 Makefile 一键后台启动并观察进度
make pipeline-16k
make pipeline-status

# 亦可指定音色或限制句数进行小规模试跑（自动路由至 data/*pilot* 隔离目录）
make pipeline-16k VOICES=F1,M1,F2,F3 LIMIT=200
```

#### 实用监控命令
```bash
# 查看实时生成与质检日志
tail -f data/pipeline_16k.log

# 查询当前入库音频数量（accepted / rejected）
.venv/bin/python -c '
import sqlite3
db = sqlite3.connect("data/qwen_synthetic_dataset/state.sqlite")
print(dict(db.execute("SELECT status, count(*) FROM clips GROUP BY status").fetchall()))
'
```

### 4.2 训练调度脚本（`train_mac_studio.sh`）

支持**快速冒烟测试**（用来验证环境能否跑通）与**全量完整训练**：

```bash
# 1. 快速冒烟测试（1000 句，2000 步，5 分钟完成）
./scripts/train_mac_studio.sh

# 2. 全量完整训练（16000 句，104000 步）
./scripts/train_mac_studio.sh \
  --count 16000 \
  --steps 104000 \
  --gan-start 8000 \
  --output runs/mac_studio_zh_v1
```

---

## 5. 模型导出与推理试听

训练达到预期步数后（例如 50,000 步或 104,000 步），即可导出为通用的 ONNX 格式并在本地极速试听：

```bash
# 1. 导出静态 ONNX 并同步 Web 与 Android 资产
make export-web CHECKPOINT=runs/mac_studio_zh_v1/checkpoint_best.pt
make export-android

# 或直接调用导出 CLI
.venv/bin/python -m tiny_voca_zh.export \
  --checkpoint runs/mac_studio_zh_v1/checkpoint_latest.pt \
  --output weights/tiny-voca-zh.onnx

# 2. 试听 4 个角色音色（亦可使用 make speak-f1 / speak-m1 / speak-f2 / speak-f3）
.venv/bin/python -m tiny_voca_zh.infer \
  --checkpoint runs/mac_studio_zh_v1/checkpoint_latest.pt \
  --voice F1 \
  --text "你好！这是在苹果 Mac Studio 上从零训练完成的中文超轻量级语音合成系统。" \
  --output test_f1.wav

.venv/bin/python -m tiny_voca_zh.infer \
  --checkpoint runs/mac_studio_zh_v1/checkpoint_latest.pt \
  --voice M1 \
  --text "欢迎使用汉语超轻量级语音模型，今天的天气真不错。" \
  --output test_m1.wav

.venv/bin/python -m tiny_voca_zh.infer \
  --checkpoint runs/mac_studio_zh_v1/checkpoint_latest.pt \
  --voice F2 \
  --text "成熟沉稳，明辨笃行；欢迎体验超轻量级汉语御姐音色。" \
  --output test_f2.wav

.venv/bin/python -m tiny_voca_zh.infer \
  --checkpoint runs/mac_studio_zh_v1/checkpoint_latest.pt \
  --voice F3 \
  --text "你好呀！我是灵动可爱的少女音，今天一起开心地学习吧！" \
  --output test_f3.wav
```

---

## 6. 新手常见排错手册与音质调优 FAQ

### Q1：训练中断、关机或终端意外关闭怎么办？
**答**：所有流程均具备原生断点保护，无需恐慌：
- **数据生成阶段**：直接重新运行 `./scripts/run_16k_pipeline.sh`，SQLite 状态库会自动比对已完成条目，立即从最后一条未完成音频继续向下执行。
- **模型训练阶段**：训练器每 5,000 步保存一次权重（`checkpoint_latest.pt`），重新运行训练脚本会自动读取最新 Checkpoint 继续训练，不会从 0 开始。

### Q2：合成出来的音频有杂音或机械声，排查优先级是什么？
**答**：遵循以下四个维度的黄金排查顺序：
1. **检查 F0 是否恒定**：使用 `librosa.pyin` 检测生成的音频，观察 F0 是否为一条死板的横线（如固定 230Hz）。如果是，说明特征提取阶段报错回退了默认值。
2. **检查训练步数是否太少**：如果训练步数还没跨过 `--gan-start`（8,000 步），模型还在纯回归阶段，声音必定带有机械毛刺和发闷感，属于正常现象。
3. **检查发音人口音与对齐质量**：查看 `data/annotations/train.rejected.jsonl`，如果被剔除的样本比例超过 10%，说明教师音频口音过重或杂音过多（如使用了 Dylan 或外部嘈杂录音）。
4. **检查音频振幅是否过载**：确保推理出的 WAV 文件峰值未超过 `1.0`（无削波失真）。

### Q3：我想增加自己的声音或定制发音人，怎么做？
**答**：`tiny-voca-zh` 当前开放 `F1, M1, F2, F3` 四个角色（`AVAILABLE_VOICES`），并将 `M2` 保留为扩展槽位（`RESERVED_VOICES`），且训练器 `train.py` 支持在读取新说话人标注时自动扩展 `Config.speakers`：
1. 准备 3~5 秒清晰录制的普通话参考 WAV（或使用 `make design-voices` 生成候选干声）。
2. 在教师端调用 `Qwen3-TTS-12Hz-1.7B-Base` 克隆接口生成语料，并在 `manifest.jsonl` 中标记对应 speaker（如 `M2`）。
3. 完成特征提取、对齐、G0+G1 门禁与训练后，在 `src/tiny_voca_zh/infer.py` 的 `AVAILABLE_VOICES` / `VOICE_PROFILES` 中登记该音色并重新导出 ONNX 即可。

### Q4：Mac Studio 训练时发热或风扇转动正常吗？如何监控？
**答**：Mac Studio 的散热规格非常充裕。训练时 MPS GPU 占用率通常在 80%~95%，温度稳定在 65°C~80°C，属于完全正常的安全工况。可以使用终端工具 `sudo powermetrics --samplers gpu_power` 或第三方应用观察 GPU 功率与能耗。
