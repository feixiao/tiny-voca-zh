# Repository Guidelines

## 项目概述 (Project Overview)

`tiny-voca-zh` 是一个超轻量级（约 4.54M 参数，PyTorch 权重约 18 MB / ONNX 模型约 21 MB）端到端汉语文本转语音（TTS）系统。该系统在标准 CPU 上能够以大于 70 倍实时率（RTF < 0.015）合成 24 kHz 音频，并针对 Apple Silicon (MPS)、零 Python 依赖的 WebAssembly 纯浏览器端以及 Android 原生端进行了深度优化与适配。

与传统 TTS 架构的核心区别在于：本项目彻底废弃了高显存、高算力开销的神经声码器（如 HiFi-GAN、BigVGAN、Vocos），采用 FastSpeech 2 风格的 Feed-forward Transformer 主干网络，搭配仅约 25.8k 参数的可微物理**源-滤波器声码器 (Source-Filter Vocoder)**。声码器通过基频驱动的谐波脉冲序列、高斯噪声源以及复倒谱滤波器在频域实现高质量声学生成。

默认发音人支持：
- `F1` (Serena)：标准女声播音员。
- `M1` (Uncle_Fu)：标准男声角色音。
- `F2` (Vivian/Elena)：成熟御姐音（基频 185 Hz，胸腔共鸣）。
- `F3` (Mia/Anna)：清脆少女音（基频 285 Hz，轻快明亮）。
- 配置支持扩展：`M2`。
---

## 架构与数据流 (Architecture & Data Flow)

### 系统架构

```
[原始中文文本]
       │
       ▼ 文本正则化 (tn.py)
[标准化文本：数字、日期、时间、货币、百分比展开]
       │
       ▼ 分词与 G2P (g2p.py + jieba + pypinyin)
[拼音音节 + 变调处理 (三声连读变调、“一/不”变调、轻声弱化)]
       │
       ▼ 音素映射 (text.py)
[Token IDs (80 字符词表) + Tone IDs (0-5 调值)]
       │
       ▼ 文本编码器 (model.py: 4 层 RoPE Transformer Blocks)
[编码器隐层表征 (192-dim)]
       │
       ▼ 时长预测器 (model.py: Predictor)
[每个音素的离散帧数]
       │
       ▼ 序列对齐展开 (按时长重复 + 3 维帧相对位置编码)
[帧级隐藏表征]
       │
       ▼ 韵律前馈网络 (model.py: 2 层 RoPE Transformer Blocks)
[连续 F0 曲线、清浊音概率、帧级 RMS 能量]
       │ (元音与响音施加清浊约束)
       ▼ 声学前馈网络 (model.py: 5 层 RoPE Transformer Blocks)
[滤波器参数与倒谱系数]
       │
       ▼ 源-滤波器声码器 (model.py: SourceFilter, 约 25.8k 参数)
       ├─ 浊音频段激励：基于连续 F0 的带限谐波脉冲序列
       ├─ 清音频段激励：滤波高斯白噪声
       ├─ 声道响应滤波：STFT/iSTFT 复倒谱卷积滤波
       └─ 静音门控：非发音停顿帧衰减 (Pause Gate)
       │
       ▼ 峰值限制器 (infer.py: limit_peak)
[24 kHz 单声道 1D 音频波形]
```

### 核心模块职责

| 模块 | 源文件 | 核心职责 |
|---|---|---|
| **全局配置** | [`src/tiny_voca_zh/config.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/config.py) | 单一真实源配置类 `Config` (`frozen=True`)，版本标识 (`CHECKPOINT_FORMAT=4`, `ANNOTATION_VERSION=3`)，特征校验指纹。 |
| **中文前端** | [`src/tiny_voca_zh/text.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/text.py), [`tn.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/tn.py), [`g2p.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/g2p.py) | 中文文本正则化（TN）、Jieba 中文分词、拼音转音素（G2P）、连续三声变调与“一/不”变调规则、80 符号音素集。 |
| **神经网络主干** | [`src/tiny_voca_zh/model.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/model.py) | `TinyVocaZh`、`SourceFilter` 声码器、`Stack`、`Block`、带旋转位置编码（RoPE）的 `Attention`、`Predictor`。 |
| **推理运行时** | [`src/tiny_voca_zh/infer.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/infer.py) | 长句拆分 (`sentences`)、标点感知分片、波形峰值限幅 (`limit_peak`)、高层合成 API (`speak_text`)。 |
| **ONNX 导出** | [`src/tiny_voca_zh/export.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/export.py) | 导出单图静态 ONNX 模型，使用静态卷积 (`nn.Conv1d` / `nn.ConvTranspose1d`) 替换动态 STFT/iSTFT 算子。 |
| **训练与判别器** | [`src/tiny_voca_zh/train.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/train.py), [`losses.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/losses.py) | 两阶段 GAN 训练编排、多周期判别器 (MPD)、多分辨率频谱判别器 (MRD)、多尺度 STFT 谱损失与 Slaney Mel L1 损失。 |
| **数据与对齐** | [`src/tiny_voca_zh/prepare.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/prepare.py), [`align.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/align.py) | 80 通道 Slaney 对数梅尔谱抽取、`librosa.pyin` 音高跟踪、基于 CTC Viterbi 算法与质量探针 (`quality_probe`) 的音素强制对齐。 |
| **历史模型迁移** | [`src/tiny_voca_zh/warm_start.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/warm_start.py) | 从上游英语/IPA 历史权重热启动迁移至中文前端音素空间的映射。 |
| **日志与安全** | [`src/tiny_voca_zh/journal.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/journal.py) | 崩溃安全的追加式日志记录、原子化 JSON 文件写入 (`atomic_json`) 与 SHA-256 数据一致性校验。 |

### 知识蒸馏训练流水线

1. **语料构建**：构建 16,000 句标准汉语文料 (`scripts/build_text_zh.py`)。
2. **教师模型合成**：使用 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` 生成 24 kHz 教师语音音频 (`scripts/generate_audio_qwen.py`)。
3. **ASR 严格质检**：基于 Faster-Whisper 进行双重校验，剔除字错误率（CER）$> 5\%$ 的不可靠音频样本。
4. **特征提取**：抽取 24 kHz 波形、80 维对数梅尔谱以及 `librosa.pyin` 基频与清浊状态。
5. **强制对齐**：通过 Whisper 词级时间戳锚定结合 CTC 维特比算法生成逐音素帧级时长，并执行质量探针约束（辅音持续帧数 $\le 7$ 帧）。
6. **两阶段 GAN 训练**：
   - **第一阶段（0 ～ 8,000 步）**：频谱预热，纯基于多尺度 STFT 损失与 Slaney Mel L1 重构损失。
   - **第二阶段（8,000 ～ 104,000 步）**：激活 MPD（周期 2, 3, 5, 7, 11）与 MRD 判别器进行对抗微调。

---

## 关键目录结构 (Key Directories)

```
tiny-voca-zh/
├── src/tiny_voca_zh/        # Python 核心代码库（声学模型、前端处理、声码器、训练、导出）
├── tests/                   # 单元测试集（纯 CPU、无外部音频硬件与权重依赖、快速运行）
├── scripts/                 # CLI 辅助工具、数据流水线脚本、蒸馏生成、模型评测
├── docs/                    # 架构深度解析、训练指南、Apple Silicon MPS 调优说明
├── weights/                 # 模型产物（PyTorch 权重 *.pt、ONNX 模型 *.onnx、配置 JSON）
├── data/                    # 文本语料、合成数据索引、提取的声学特征张量与标注文件
├── runs/                    # 实验产物、TensorBoard 日志、检查点、金标评测集输出
├── web/                     # 纯前端无 Python 网页演示（基于 ONNX Runtime Web 与 Web Audio API）
│   ├── wrangler.jsonc       # Cloudflare Workers 静态托管配置
│   └── public/              # 静态网页资源 (index.html, worker.js, player.js, assets/)
└── android/                 # Android 原生应用（Jetpack Compose + ONNX Runtime Mobile）
    ├── copy_assets.sh       # 资产同步脚本（将 web 产物模型和词典复制至 Android assets）
    └── app/                 # Kotlin 应用工程模块
```

---

## 常用开发命令 (Development Commands)

所有日常开发、构建、测试与运行命令均通过根目录 [`Makefile`](file:///Users/fx/wk/github/tiny-voca-zh/Makefile) 进行调度。

### 环境与安装
```bash
# 创建 Python 虚拟环境 (.venv)
make venv

# 以可编辑模式安装当前包及开发依赖
make install

# 或使用 uv 进行加速安装：
uv pip install -e ".[dev]"
```

### 编译检查与测试
```bash
# 全局静态语法与字节码编译检查 (src/, tests/, scripts/)
make check

# 运行所有单元测试（基于 pytest，纯 CPU 运行）
make test

# 运行详细测试模式（打印标准输出）
make test-v

# 运行 5 步合成烟雾测试（验证训练闭环）
make smoke-test
```

### 语音合成与评估
```bash
# 交互式语音合成（默认生成至 output.wav）
make speak TEXT="你好！欢迎使用汉语超轻量级语音合成系统。" VOICE=F1 OUTPUT="output.wav"

# 快捷角色语音合成
make speak-f1 TEXT="你好，我是女声主播。" OUTPUT="output_f1.wav"
make speak-m1 TEXT="你好，我是男声主播。" OUTPUT="output_m1.wav"
make speak-f2 TEXT="职场如战场，保持沉稳才是取胜之道。" OUTPUT="output_f2.wav"
make speak-f3 TEXT="今天天气真好呀，我们一起去公园散步吧！" OUTPUT="output_f3.wav"

# 音色试听与参考音频固化（御姐音与少女音候选试听）
make design-voices

# 运行 12 句金标测试集评测（涵盖 F1, M1, F2, F3，使用无 prompt Paraformer-zh 计算字错误率 CER 与实时率 RTF）
make eval-golden
```

### 训练验证门禁、数据流水线与模型训练
```bash
# G0+G1: 冻结快照、无 prompt 重新筛查、防泄漏校验、ASR 底线与信号对齐体检
make verify-data SNAP=data/snapshots/baseline

# G2: 32 条均衡样本从零过拟合 (2000 步, 无 GAN) 与 A/B/C 三档推理链路排查
make verify-overfit SNAP=data/snapshots/baseline

# G3: 干净对齐 vs 脏对齐同文对照实验 (各 3000 步, 固定未见验证集)
make verify-ablation SNAP=data/snapshots/baseline

# 构建 16,000 句汉语文料集
make corpus

# 后台启动全量 16k 教师合成与质检流水线
make pipeline-16k

# 查看后台数据流水线状态与实时日志
make pipeline-status

# 基于已通过 G0+G1 门禁的干净快照从零启动训练（前台 / 后台 / 状态）
make train
make train-bg
make train-status

# 从指定检查点断点恢复训练（默认作用于当前 SNAP）
make train-resume RESUME=runs/baseline/checkpoint_latest.pt

# 旧版 Mac Studio 端到端调度脚本（legacy）
make train-mac
```

### 模型导出与多端同步
```bash
# 将 PyTorch Checkpoint 导出为静态 ONNX 模型
make export-onnx

# 导出 ONNX 并同步至 Web 静态资源目录 (web/public/assets/)
make export-web

# 同步模型与拼音词典资产至 Android 项目 (android/app/src/main/assets/)
make export-android

# 本地启动 8080 端口 HTTP 服务试听 Web 端效果
make web-serve

# 编译 Android 项目 Debug APK
make android-build
```

### 清理维护
```bash
# 清理 Python 字节码缓存、pytest 缓存与临时音频
make clean

# 清理训练临时目录（保留最优权重）
make clean-runs
```

---

## 代码规范与设计模式 (Code Conventions & Common Patterns)

### 张量维度与命名约定
所有涉及张量计算的函数与模型方法必须在文档字符串中声明维度规范：
- 隐层特征表征：`[B, T, C]`（Batch, Time 帧数, Channels=192）。
- 帧级特征标量：`[B, T]`（Batch, Time 帧数）。
- 时域音频波形：`[B, S]`（Batch, Samples 采样点，采样率 24 kHz）。
- 声学帧步长关系：第 $i$ 帧声学特征的中心对齐于音频采样的 $i \times \text{hop}$（`hop = 256`，对应约 93.75 帧/秒）。

### 不可变配置与版本指纹
- 全局模型配置定义于 [`src/tiny_voca_zh/config.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/config.py)，采用不可变 `@dataclass(frozen=True)`。
- 配置通过 `config.to_dict()` 序列化，加载时使用 `Config.from_dict()` 并自动剔除历史遗留无效字段。
- 特征缓存与前端字典变更通过 SHA-256 签名防止污染：
  - `config.acoustic_fingerprint`：计算 `sample_rate`, `hop`, `n_fft`, `n_mels`, `f0_min`, `f0_max` 哈希。
  - `text.frontend_fingerprint()`：计算 `SYMBOLS` 音素表和变调规则集合的哈希。

### 异常处理规范
- 输入异常时严禁静默返回空音频或零张量。
- 必须抛出明确的领域自定义异常：
  - `NothingToPronounce`：当输入文本不包含任何可发音汉字或有效标点时抛出（由 `infer.py` 和 `text.py` 触发）。
  - `UtteranceTooLong`：当输入单句预测帧数超过上限 `max_frames=3000`（约 32 秒）时抛出，上层必须使用 `infer.py` 的 `sentences()` 分句分片处理。

### 硬件加速与设备适配
- **设备优先级**：按 `CUDA` $\to$ `MPS` (Apple Silicon) $\to$ `CPU` 自动顺序回退。
- **MPS 浮点精度适配**：Apple Silicon 的 Metal Performance Shaders (MPS) 原生不支持部分 `float64` 操作。在 [`src/tiny_voca_zh/model.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/model.py#L121) 中，`pulse_train()` 在 `mps` 设备上显式采用 `float32` 累加相位，在 CPU/CUDA 上保持 `float64`。
- **防止 Autocast 产生溢出**：在 [`model.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/model.py) 的 `SourceFilter.forward()` 内部，必须显式声明 `with torch.autocast(..., enabled=False):`，强制使用 FP32 计算复倒谱指数变换，避免混合精度数值溢出引发爆音。
- **Mac MPS 环境变量配置**：
  在 macOS MPS 上运行训练或流水线时，需配置以下环境变量：
  ```bash
  export PYTORCH_ENABLE_MPS_FALLBACK=1         # 遇到未实现 MPS 算子时自动回退 CPU
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0   # 突破 70% 统一内存限制，释放全部物理内存
  export OMP_NUM_THREADS=$(sysctl -n hw.ncpu)  # 跑满 CPU 多核数据预处理
  export PYTHONUNBUFFERED=1                    # 实时输出控制台日志
  ```

### 静态 ONNX 导出模式
ONNX Runtime Web 和 Android 移动端执行动态 `torch.stft` 与 `torch.istft` 时存在算子兼容性及性能瓶颈。[`src/tiny_voca_zh/export.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/export.py) 使用包装类 `Exportable` 将频域变换重写为权重固定的 1D 卷积 (`Conv1d`) 与转置卷积 (`ConvTranspose1d`)。

ONNX 输入输出契约：
- **输入张量**：
  - `tokens`: `int64[1, N]`（含 `<bos>` / `<eos>` 音素索引）
  - `stress`: `int64[1, N]`（音调等级，取值 0–5）
  - `voice`: `int64[1]`（发音人索引，`0: F1`, `1: M1`, `2: F2`, `3: F3`）
  - `speed`: `float32[1]`（语速倍率，默认 `1.0`）
  - `pitch_shift`: `float32[1]`（对数 F0 偏移，默认 `0.0`）
  - `pitch_range`: `float32[1]`（音高动态范围缩放，默认 `1.0`）
- **输出张量**：
  - `audio`: `float32[1, num_samples]`（24 kHz 音频波形）
  - `durations`: `int64[1, N]`（各音素预测占用帧数）

### 状态持久化与崩溃恢复
- 训练检查点持久化存储包含模型参数、优化器状态、判别器状态、全局步数、格式版本 (`CHECKPOINT_FORMAT = 4`) 与配置字典。
- 标注数据和日志写入通过 [`src/tiny_voca_zh/journal.py`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/journal.py) 实现原子化写入：`atomic_json()` 先写临时文件再进行原子重命名，杜绝断电或训练中断导致的数据文件损坏。

---

## 重要文件索引 (Important Files)

### 系统入口点
- `tiny-voca-zh-speak`：CLI 语音合成命令，映射到 [`src/tiny_voca_zh/infer.py:main`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/infer.py#L190)。
- `tiny-voca-zh-export`：CLI 模型导出命令，映射到 [`src/tiny_voca_zh/export.py:main`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/export.py#L250)。
- `tiny-voca-zh-train`：CLI 训练启动命令，映射到 [`src/tiny_voca_zh/train.py:main`](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/train.py#L280)。
- `web/public/worker.js`：浏览器 Web Worker，运行 ONNX Runtime Web 并内置轻量级纯 JS 中文分词与 G2P。
- `android/app/src/main/java/com/fx/tinyvocazh/MainActivity.kt`：Android 原生 UI 与 TTS 引擎入口。

### 核心配置与权重资产
- [`pyproject.toml`](file:///Users/fx/wk/github/tiny-voca-zh/pyproject.toml)：Python 包元数据、依赖项分组、CLI 入口定义。
- [`Makefile`](file:///Users/fx/wk/github/tiny-voca-zh/Makefile)：全工程统一构建、测试、运行与运维脚本。
- [`weights/tiny-voca-zh.pt`](file:///Users/fx/wk/github/tiny-voca-zh/weights/tiny-voca-zh.pt)：正式发布的 PyTorch 权重文件（约 18 MB）。
- [`weights/tiny-voca-zh.onnx`](file:///Users/fx/wk/github/tiny-voca-zh/weights/tiny-voca-zh.onnx)：正式发布的纯静态 ONNX 模型（约 21 MB）。
- [`weights/tiny-voca-zh.json`](file:///Users/fx/wk/github/tiny-voca-zh/weights/tiny-voca-zh.json)：伴随模型的音素表、发音人映射及超参数元数据。

---

## 运行时与工具链偏好 (Runtime/Tooling Preferences)

- **Python 环境**：必须满足 Python `>=3.10`（测试覆盖 3.10 至 3.12）。
- **包管理器**：推荐使用 `uv` 或标准 `pip`。本地开发安装必须使用可编辑模式：`pip install -e ".[dev]"`。
- **语法检查与格式化**：工程未引入 `black`、`ruff` 或 `flake8` 配置文件，全局语法质量依靠 `make check`（执行 `python -m compileall src/ tests/ scripts/`）作为首要卡点。
- **Web 运行时**：完全脱离 Python 环境，依靠纯原生 JavaScript、ONNX Runtime Web (`ort.min.js`) 和 Web Audio API，前端通过 Cloudflare Workers (`wrangler.jsonc`) 或静态 HTTP 服务器托管。
- **Android 工具链**：Android Gradle Plugin `8.7.3`，Kotlin `2.0.21`，Jetpack Compose `2.0.21`，Java 17，`minSdk = 26`（Android 8.0+），`targetSdk = 35`，ONNX Runtime Mobile `1.20.0` / `1.32.0`。

---

## 测试与质量保证 (Testing & QA)

### 测试框架与执行
所有自动化单元与集成测试均基于 **`pytest`**（要求 `pytest>=8.0.0`）。

```bash
# 执行全部 Python 单元与集成测试
pytest tests/

# 详细输出模式
pytest -v -s tests/

# Makefile 命令
make test
```

### 测试策略与边界要求
- **环境自包含与确定性**：测试集 (`tests/`) 绝不依赖 GPU/MPS 显卡、声卡或实际音频播放设备。所有输入音频、梅尔谱及音高曲线均在内存中通过正弦波或随机数合成。
- **免权重文件依赖**：`test_model.py`、`test_infer.py` 和 `test_export.py` 在未提供正式权重文件时，会自动初始化随机权重模型并打桩偏置项，确保新检出仓库立即可测。
- **测试覆盖模块**：
  - [`tests/test_text.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_text.py)：中文正则化（数字、日期、货币）、拼音音素划分、三声变调与轻声、“一/不”变调、80 符号集完整性、`NothingToPronounce` 边界测试。
  - [`tests/test_model.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_model.py)：总参数量范围校验（$4.4\text{M} < \theta < 4.7\text{M}$）、脉冲序列生成、源-滤波器声码器合成维度、元音响音清浊约束、静音衰减门控、语速音高调节。
  - [`tests/test_align.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_align.py)：CTC 维特比算法解码、DP 字符对齐、回退持续时间分配、辅音持续帧数保护（$\le 7$ 帧）、`quality_probe` 质量探针校验。
  - [`tests/test_export.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_export.py)：ONNX 导出以及基于 `onnxruntime.InferenceSession` 的全链路真实推理验证。
  - [`tests/test_infer.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_infer.py)：分句分词逻辑、标点切分、波形峰值限幅保护 (`limit_peak`)、4 角色发音人解析 (`F1`, `M1`, `F2` 御姐, `F3` 少女) 与未开放角色拦截 (`M2`)。
  - [`tests/test_data.py`](file:///Users/fx/wk/github/tiny-voca-zh/tests/test_data.py)：清音段连续音高插值 (`continuous_pitch`)、音素持续时间离散化分布、动态分桶采样器 (`BucketSampler`) 的状态保存与可复现性。

### 提交前质量卡点
任何代码修改提交前，必须确保语法检查与全量单元测试通过：
```bash
make check && make test
```
