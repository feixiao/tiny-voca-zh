# 小模型中文语音质量改进工程方案 (Speech Quality Improvement Plan)

> **文档定位与当前进度**：本方案立项于早期基线（414 条样本 / step 6,000 / 仅粗对齐阶段），用于指导系统性质量攻坚。截至当前 `main` 分支：
> - **已完成**：阶段一（CTC/能量谷强制对齐与 QC 探针）、阶段二（4 音色全链路支持、未开放音色 `M2` 拦截、统一 1.7B 教师规格）、G0–G3 验证门禁、12 句金标评测脚本（当前 CER `2.61%`）、静态 ONNX + Web + Android 同步交付。
> - **进行中**：阶段三/四的 16k × 4 音色全量蒸馏生产（`make pipeline-16k`）与 104k 步原生多音色全量训练。

## 1. 立项初期基线与根因诊断（历史背景）

### 1.1 立项基线 vs 上游英文参考对比

| 维度 | 上游英文发布版本 (`tiny-voca`) | 立项初期基线（历史） | 当前 `main` 进展 |
|---|---|---|---|
| **训练样本量** | 16,018 条（17.6 小时） | 414 条（约 37 分钟） | 16k 语料构建与后台 4 音色合成流水线已就绪 |
| **音色覆盖** | 4 音色 | 仅 F1/M1，未训练槽位无拦截 | 支持 F1/M1/F2/F3（物理声码器解耦分离，余弦距 0.0744），`M2` 显式拦截 |
| **音素对齐机制** | 预训练 CTC 强制对齐 + 偏移校准 + 探针 | Whisper 词级粗对齐 + 3:1 经验切分 | 已接入 `align.py` CTC Viterbi、能量谷静音切分、辅音时长保护与 `quality_probe` |
| **训练步数与阶段** | 104,737 步（两阶段 GAN） | 仅训练至 step 6,000（未进 GAN） | 已落地动态 GAN 梯度平衡、`gan_ratio=0.5`、2000 步 Warmup 与 60k/104k 配方 |
| **验证与选模机制** | 独立验证集与 WER 监控 | 无独立验证集与客观选模 | 已落地 G0–G3 门禁、`split_dataset.py` 防泄漏划分与 12 句金标评测 |
| **教师模型规格** | Qwen3-TTS 1.7B | 文档与脚本不统一（混用 0.6B） | 已统一为 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| **声码器物理特性** | 4.5M 参数，25.8k 源-滤波器 | 同架构复现 | 新增 `timbre_tilt` 谱倾斜与脉冲/缓存优化，CPU RTF < 0.015（>70x） |

---

### 1.2 核心根因优先级归因

```mermaid
flowchart TD
    A["中文语音合成效果差"] --> B["P0: 标注错位<br/>Whisper词级粗对齐 + 经验分帧"]
    A --> C["P0: 数据极度匮乏<br/>仅 37 分钟 (414条)"]
    A --> D["P1: 训练严重不充分<br/>仅 6k 步，未进 GAN 阶段"]
    A --> E["P1: 缺乏独立验证集<br/>无选模依据与听感回归体系"]
    A --> F["P2: 声码器物理上限<br/>源-滤波对声学参数误差零容忍"]
```

1. **根因一：音素时长标注系统性错位（P0）**
   - 立项初期实现（[`src/tiny_voca_zh/align.py`](../src/tiny_voca_zh/align.py)）依赖 Faster-Whisper 词级时间戳加经验 3:1 比例分摊帧数。
   - 只要 Whisper 出现幻觉、漏字、标点误判或前后漂移，对齐逻辑便触发降级分支（整句等分 fallback），或者累积时移。时长预测器（Duration Predictor）学习到的是充满噪声甚至完全错误的时长标签，导致生成时“吃字”、“粘连”、“时值怪异”。
2. **根因二：训练语料规模相差 28 倍（P0）**
   - 当前训练数据仅 414 条（37 分钟）。汉语包含 21 个声母、39 个韵母、5 个声调以及连读变调，数十万种音素组合在 414 条样本中大量处于零覆盖或一次覆盖状态。
3. **根因三：训练步数不足且未触发对抗训练（P1）**
   - 源码配置 `gan_start = 8000`。当前模型仅迭代至 6,000 步，处于纯 STFT/Mel 预热阶段，判别器（MPD 与 MRD）尚未介入，导致人声共振峰发闷、发虚，缺乏清脆度。
4. **根因四：缺乏无泄漏的独立验证集（P1）**
   - 缺少验证集与自动化 ASR CER 监控，盲目按训练损失保存 checkpoint，无法感知过拟合与发音退化。

---

## 2. 阶段化执行方案

### 阶段一：音素级强制对齐系统改造（P0 - 已完成基础改造）

#### 目标
弃用 Whisper 词级启发式拆分，引入真正的中文音素/声韵母级强制对齐器（Forced Aligner），建立标注质检探针。

#### 任务清单
1. **强制对齐器选型与集成**：
   - 方案 A（推荐）：集成 FunASR 的中文 CTC 强制对齐器（`damo/speech_char_ctc_forced_aligner`），支持字级精确毫秒边界，结合声韵母声学模型拆分。
   - 方案 B：基于 Wav2Vec2/MMS 中文 CTC 模型的 Viterbi 算法解码（复用 [`src/tiny_voca_zh/align.py`](../src/tiny_voca_zh/align.py) 的 `ctc_viterbi`）。
2. **音素边界时间校准**：
   - 测量模型发射偏置（Offset Calibration），补偿声门开启与辅音起始时间差（默认校准窗约 -15ms ~ -20ms）。
   - 静音切分：基于信号能量与 VAD 分割真实静音，严格分配给 `<bos>`, `<eos>`, 标点符号与词间停顿 `<sp>`，禁止静音污染有效音素。
3. **数据标注质检探针 (QC Probe)**：
   - 单帧音素比例（`one_frame_phone_fraction`）必须 $< 1\%$。
   - 元音到清辅音的清浊跳变（Voicing Flip）在 2 帧（21.3ms）内的吻合率必须 $> 80\%$。
   - 异常条目自动隔离至 `<split>.rejected.jsonl` 并输出剔除原因。

#### 验收指标
- 运行 `python -m tiny_voca_zh.annotate` 处理全量音频，无断言失败。
- 生成的 `durations` 中，单帧音素占比 $< 0.8\%$，无负值，且每条记录的总时长与音频帧数严格一致。

---

### 阶段二：音色权限治理与教师模型规整（P0 - 已完成）

#### 目标
解决请求未训练/未开放音色导致杂音的问题，完成 4 音色全链路权限收敛并统一教师模型规格。

#### 任务清单
1. **推理权限收敛与 4 音色支持**：
   - [`src/tiny_voca_zh/infer.py`](../src/tiny_voca_zh/infer.py) 明确区分 `AVAILABLE_VOICES`（`F1`, `M1`, `F2`, `F3`）与 `RESERVED_VOICES`（`M2`），请求未开放音色抛出明确异常。
   - 同步 Web 端 [`web/public/worker.js`](../web/public/worker.js)、[`web/public/index.html`](../web/public/index.html) 与 Android 端 `TtsEngine.kt`。
2. **统一教师模型规格**：
   - 脚本 [`scripts/generate_audio_qwen.py`](../scripts/generate_audio_qwen.py) 统一默认为 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`（充分释放 Mac Studio 统一内存高保真教师音质）。
   - 同步更新 [training_recipe.md](training_recipe.md) 与 [mac_studio_training_guide.md](mac_studio_training_guide.md)。
#### 验收指标
- 运行 `pytest tests/test_infer.py` 覆盖所有合法与非法发音人分支，全数通过。
- 元数据文件 `weights/*.json` 明确标注已训练音色样本统计。

---

### 阶段三：大规模数据生成与三级质检流水线（P1 - 管线已就绪，全量生产进行中）

#### 目标
将训练音频从 37 分钟扩充至 16,000 句级大规模平行语料，建立无泄漏的数据集划分。

#### 任务清单
1. **文本语料扩充 ([`scripts/build_text_zh.py`](../scripts/build_text_zh.py))**：
   - 目标：生成 16,000+ 条高覆盖文本（涵盖日常口语、成语、数字读法、多音字变调）。
   - 划分：固定种子切分 90% Train / 5% Validation / 5% Test，并通过 [`scripts/split_dataset.py`](../scripts/split_dataset.py) 与 G1 `provenance` 禁止跨集文本泄漏。
2. **三级音频质检过滤流水线**：
   - **L1 级（无提示 ASR 识别一致性）**：使用统一无提示中文 ASR（`FunASR paraformer-zh`）识别，归一化后 CER $> 5\%$ 直接丢弃。
   - **L2 级（声学校验）**：检验峰值电平（防削波）、时长区间与有效 RMS 门限。
   - **L3 级（音素对齐质量）**：`--strict-qc` 探针将异常条目隔离至 `<split>.rejected.jsonl`。
3. **特征并行抽取 ([`src/tiny_voca_zh/prepare.py`](../src/tiny_voca_zh/prepare.py))**：
   - 提取 80-Mel、说话人自适应 `pyin` + 自相关救援基频 F0、Voicing、时域 RMS Energy，生成指纹 `preparation.json` 支持断点增量缓存。
#### 验收指标
- `train.jsonl` 规模 $\ge 15,000$ 条（有效音频 $\ge 16$ 小时），F1 与 M1 比例 1:1。
- `validation.jsonl` 独立固定（$\ge 500$ 条），且经人工抽听确认无发音异常。

---

### 阶段四：端到端两阶段对抗训练与科学选模（P1 - 配方与评测已就绪，16k 全量训练待执行）

#### 目标
在通过 G0–G3 验证门禁的 16k 快照上完成 104,000 步两阶段训练，以独立验证集与金标盲测客观选模。

#### 任务清单
1. **训练超参数与阶段控制 ([`src/tiny_voca_zh/train.py`](../src/tiny_voca_zh/train.py))**：
   - 步骤目标：基线 `60,000` 步 / 16k 全量 `104,000` 步。
   - 阶段一（0 ~ 8,000 步）：多分辨率 STFT + Mel + 时长/基频/能量损失。
   - 阶段二（8,000 ~ 104,000 步）：接入 MPD 与 MRD，采用动态梯度范数平衡（`--gan-ratio 0.5`、`--gan-warmup 2000`、Feature Matching 权重 `20.0`）。
   - 学习率调度：Warmup 1,000 步，初始 $2\times 10^{-4}$，半衰期 50,000 步（16k 配方）。
2. **验证集在线评估系统**：
   - 定期在 `validation.jsonl` 上评估验证损失，生成 `val_log.jsonl`。
   - 使用 `make eval-golden` 在 12 句 4 音色金标测试集（`data/golden_test_set.jsonl`）上执行无提示 ASR 评估。
3. **选模与早停标准**：
   - 严禁以单一训练 loss 作为发布标准，结合验证集 Mel Loss 极小值与金标 ASR CER $\le 3\%$ 选模。

#### 验收指标
- 训练平稳跑满 104,000 步，判别器与生成器处于动态平衡。
- 12 句 4 音色金标测试集 CER $\le 3\%$，盲听清晰无杂音与吞字。

---

### 阶段五：ONNX 导出与声码器演进评估（P2 - ONNX/Web/Android 交付已完成）

#### 目标
验证导出产物在 Web 与 Android 生产环境的一致性；如后续自然度遇瓶颈，再评估轻量神经声码器方案。

#### 任务清单
1. **ONNX 导出与多端验证 ([`src/tiny_voca_zh/export.py`](../src/tiny_voca_zh/export.py))**：
   - 已导出单文件静态算子 ONNX 模型（~21 MB），并同步至 Web（ORT Web）与 Android（ORT Mobile），CPU 推理 RTF $< 0.015$。
2. **物理声码器 vs 神经声码器客观评估**：
   - 当前 Source-Filter 声码器优势是仅 2.5 万参数、无显存依赖、超高速度。
   - 若阶段四完成后听感仍显生硬，启动备选评估：集成轻量级预训练神经声码器（如 1.5MB 的 Vocos 或轻量 HiFi-GAN），对比音质提升（MOS）与推理延迟代价。

---

## 3. 跨 Agent 任务分工与执行依赖 (Work Packages)

为方便其他 agent 并行推进，任务拆分为 5 个独立的工作包（Work Package, WP）：

```mermaid
graph TD
    WP2["WP-2: 语料扩充与质检<br/>(16k文本 + 1.7B 4音色蒸馏)"] --> WP1["WP-1: 音素强制对齐器改造<br/>(CTC 对齐 + 探针)"]
    WP1 --> WP3["WP-3: 独立验证集与基准构建<br/>(固定验证集 + ASR 评估)"]
    WP1 --> WP4["WP-4: 全量训练与选模<br/>(104k 步 MPS/CUDA 训练)"]
    WP3 --> WP4
    WP4 --> WP5["WP-5: ONNX 导出与交付<br/>(Web 运行时 + 元数据)"]
```

### WP-1: 对齐工具链升级 (Alignment Owner) — 已完成
- **负责文件**：`src/tiny_voca_zh/align.py`, `src/tiny_voca_zh/annotate.py`, `tests/test_align.py`
- **核心产出**：可靠的 `durations` 列表与质量报告 `annotations.json`

### WP-2: 大规模数据生产 (Data Owner) — 管线已完成，16k 全量运行中
- **负责文件**：`scripts/build_text_zh.py`, `scripts/generate_audio_qwen.py`, `scripts/run_16k_pipeline.sh`, `src/tiny_voca_zh/prepare.py`
- **核心产出**：`data/qwen_synthetic_dataset/`（16k × 4 音色 WAV）与声学特征 `data/features/`
- **质量门禁**：CER $\le 5\%$，4 音色（F1/M1/F2/F3）均衡覆盖

### WP-3: 评测基准与回归体系 (Evaluation Owner) — 已完成
- **负责文件**：`scripts/evaluate.py`, `scripts/verify_training.py`, `scripts/benchmark_multi_voice.py`, `data/golden_test_set.jsonl`
- **核心产出**：自动化 G0–G3 门禁与 12 句 4 音色金标评测（当前 CER `2.61%`）

### WP-4: 训练调度与实验选模 (Training Owner) — 配方已完成，待 16k 数据就绪后全量训练
- **负责文件**：`src/tiny_voca_zh/train.py`, `Makefile`
- **核心产出**：`runs/<exp>/checkpoint_best.pt`（104k 步收敛权重）与 `val_log.jsonl`
- **运行平台**：Mac Studio Apple Silicon (MPS) 或单卡 CUDA GPU

### WP-5: 推理导出与工程上线 (Inference/Export Owner) — 已完成
- **负责文件**：`src/tiny_voca_zh/export.py`, `web/public/*`, `android/*`, `weights/*`
- **核心产出**：静态 ONNX 模型（~21 MB）、同步元数据配置及 Web/Android 全链路单元测试

---

## 4. 关键指标验收矩阵

| 阶段 | 验收项 | 判定通过标准 | 验证命令/方法 | 当前状态 |
|---|---|---|---|---|
| **阶段一** | 音素时长对齐精度 | 单帧音素 $< 1\%$；清浊跳变与长停顿边界准确 | `pytest tests/test_align.py` & `make verify-data` | 已通过 |
| **阶段二** | 多音色支持与未开放拦截 | F1/M1/F2/F3 全链路支持与音色分离；`M2` 显式拦截 | `pytest tests/test_infer.py` | 已通过 |
| **阶段三** | 16k 训练数据集就绪 | 样本数达标、4 音色均衡、跨集零泄漏 | `make pipeline-status` & `make verify-data` | 进行中 |
| **阶段四** | 训练与合成效果 | 跑满 104,000 步；12 句金标 ASR CER $\le 3.0\%$ | `make eval-golden` | 基线已达 2.61%，待 16k 全量训练 |
| **阶段五** | 多端部署性能 | ONNX 体积 $\le 21\text{ MB}$；CPU RTF $< 0.015$ | `pytest tests/test_export.py` & `make web-serve` | 已通过 |
