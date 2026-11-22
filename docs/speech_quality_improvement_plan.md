# 小模型中文语音质量改进工程方案 (Speech Quality Improvement Plan)

## 1. 现状、对比与根因诊断

### 1.1 现状与上游英文参考对比

| 维度 | 上游英文发布版本 (`tiny-voca`) | 当前中文版本 (`tiny-voca-zh`) | 差距与影响 |
|---|---|---|---|
| **训练样本量** | 16,018 条（17.6 小时） | 414 条（约 **37 分钟**） | 数据规模约差 **28 倍**；模型严重欠拟合 |
| **音色覆盖** | 原生支持 F1 (标准女声)、M1 (标准男声)、F2 (成熟御姐音)、F3 (清脆少女音) 4 种音色，保留 M2 为预留扩展槽 | 经由物理源-滤波器音色分离机制，F2 (185Hz, tilt=+0.35) 与 F3 (285Hz, tilt=-0.52) 达到 0.0744 谱余弦距离清晰分离 |
| **音素对齐机制** | 预训练 CTC 音素识别器强制对齐 (`wav2vec2-lv-60-espeak-cv-ft`) + 负偏移时序校准 (-19ms) + 清浊翻转探针质检 | Faster-Whisper `base` 词级时间戳 + 字符平均切分 + 经验声韵母比例切分 (3:1) | **核心瓶颈**：声韵母时长严重错位或降级为均分 |
| **训练步数与阶段** | 104,737 步（两阶段：0~8k 频谱预热，8k~104k MPD+MRD 对抗训练） | 当前仅训练至 **step 6,000** | 尚未进入 GAN 阶段，缺乏高频泛音与共振峰建模 |
| **验证与选模机制** | 独立验证集 (714条) 与测试集 (590条)；Whisper WER 持续评估 | 仅单份 `train.jsonl`，无独立验证集，无 `val_log.jsonl` | 无法监控泛化误差，选模缺乏客观依据 |
| **教师模型规格** | Qwen3-TTS 1.7B Base (VoiceDesign) | 早期文档写 1.7B，实际脚本使用 0.6B CustomVoice | 教师模型提示词、生成稳定性需标准化 |
| **声码器物理特性** | 4.5M 参数，25k 参数源-滤波（Source-Filter）合成器 | 同架构复现 | 对时长、基频和清浊错误极度敏感，容错率低 |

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
   - 现行实现 [align.py:97](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/align.py#L97-L249) 使用 Faster-Whisper 提取词级时间戳，再通过结巴分词将时间均分给单字，最后按辅音 1.0、元音 3.0 的粗暴比例分摊帧数。
   - 只要 Whisper 出现幻觉、漏字、标点误判或前后漂移，对齐逻辑便触发降级分支（整句等分 fallback），或者累积时移。时长预测器（Duration Predictor）学习到的是充满噪声甚至完全错误的时长标签，导致生成时“吃字”、“粘连”、“时值怪异”。
2. **根因二：训练语料规模相差 28 倍（P0）**
   - 当前训练数据仅 414 条（37 分钟）。汉语包含 21 个声母、39 个韵母、5 个声调以及连读变调，数十万种音素组合在 414 条样本中大量处于零覆盖或一次覆盖状态。
3. **根因三：训练步数不足且未触发对抗训练（P1）**
   - 源码配置 `gan_start = 8000`。当前模型仅迭代至 6,000 步，处于纯 STFT/Mel 预热阶段，判别器（MPD 与 MRD）尚未介入，导致人声共振峰发闷、发虚，缺乏清脆度。
4. **根因四：缺乏无泄漏的独立验证集（P1）**
   - 缺少验证集与自动化 ASR CER 监控，盲目按训练损失保存 checkpoint，无法感知过拟合与发音退化。

---

## 2. 阶段化执行方案

### 阶段一：音素级强制对齐系统改造（P0 - 关键阻断项）

#### 目标
弃用 Whisper 词级启发式拆分，引入真正的中文音素/声韵母级强制对齐器（Forced Aligner），建立标注质检探针。

#### 任务清单
1. **强制对齐器选型与集成**：
   - 方案 A（推荐）：集成 FunASR 的中文 CTC 强制对齐器（`damo/speech_char_ctc_forced_aligner`），支持字级精确毫秒边界，结合声韵母声学模型拆分。
   - 方案 B：基于 Wav2Vec2/MMS 中文 CTC 模型的 Viterbi 算法解码（复用 [align.py:21](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/align.py#L21-L66) 的 `ctc_viterbi`）。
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

### 阶段二：音色权限收敛与教师模型规整（P0 - 已落地基线）

#### 目标
解决线上请求未训练音色导致杂音的问题，统一教师模型规格与数据生成入口。

#### 任务清单
1. **推理权限硬拦截**：
   - [infer.py](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/infer.py) 仅允许 F1 与 M1；对 F2/M2 请求抛出明确异常，禁止回退到未训练随机向量。
   - 同步 Web 端 [worker.js](file:///Users/fx/wk/github/tiny-voca-zh/web/public/worker.js) 与 [index.html](file:///Users/fx/wk/github/tiny-voca-zh/web/public/index.html)，移除未训练选项。
2. **统一教师模型规格**：
   - 脚本 [generate_audio_qwen.py](file:///Users/fx/wk/github/tiny-voca-zh/scripts/generate_audio_qwen.py) 统一默认升级为 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`（充分释放 Mac Studio 128GB 内存高保真教师音质）。
   - 文档 [training_recipe.md](file:///Users/fx/wk/github/tiny-voca-zh/docs/training_recipe.md) 与 [mac_studio_training_guide.md](file:///Users/fx/wk/github/tiny-voca-zh/docs/mac_studio_training_guide.md) 全面纠偏。

#### 验收指标
- 运行 `pytest tests/test_infer.py` 覆盖所有合法与非法发音人分支，全数通过。
- 元数据文件 `weights/*.json` 明确标注已训练音色样本统计。

---

### 阶段三：大规模数据生成与三级质检流水线（P1 - 泛化基础）

#### 目标
将训练音频从 37 分钟扩充至 18 小时（与原版对标），建立无泄漏的数据集划分。

#### 任务清单
1. **文本语料扩充 ([build_text_zh.py](file:///Users/fx/wk/github/tiny-voca-zh/scripts/build_text_zh.py))**：
   - 目标：生成 16,000+ 条高覆盖文本（涵盖日常口语、成语、数字读法、多音字变调）。
   - 划分：Train 15,000 条、Validation 600 条、Test 400 条。
   - 泄漏防护：基于文本去标点哈希，禁止同句或相似句在 train/validation 间重叠。
2. **三级音频质检过滤流水线**：
   - **L1 级（ASR 识别一致性）**：使用 Whisper `base`/`small` 重新转录，汉字字错误率（CER）$> 5\%$ 直接丢弃。
   - **L2 级（声学校验）**：检验峰值电平（裁剪检测）、静音占比（首尾静音 $\le 300\text{ms}$，内部连续异常静音丢弃）、有效语音 SNR $\ge 20\text{dB}$。
   - **L3 级（音素对齐质量）**：对齐置信度得分过低或丢帧过多的条目直接隔离。
3. **特征并行抽取 ([prepare.py](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/prepare.py))**：
   - 提取 80-Mel、Pyin 基频 F0、Voicing、Energy 特征，生成完整校验指纹 `preparation.json`。

#### 验收指标
- `train.jsonl` 规模 $\ge 15,000$ 条（有效音频 $\ge 16$ 小时），F1 与 M1 比例 1:1。
- `validation.jsonl` 独立固定（$\ge 500$ 条），且经人工抽听确认无发音异常。

---

### 阶段四：端到端两阶段对抗训练与科学选模（P1 - 效果收敛）

#### 目标
完成完整 104,000 步训练，跨过预热阶段，引入 GAN 对抗损失与独立验证集评估。

#### 任务清单
1. **训练超参数与阶段控制 ([train.py](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/train.py))**：
   - 步骤目标：`steps = 104000`
   - 阶段一（0 ~ 8,000 步）：多分辨率 STFT + Mel + 时长/基频/能量损失（学习基础人声共振峰）。
   - 阶段二（8,000 ~ 104,000 步）：接入 MPD（多周期判别器）与 MRD（多分辨率判别器），对抗损失权重比率设为 0.7。
   - 学习率调度：Warmup 1,000 步，初始 $2\times 10^{-4}$，半衰期 50,000 步。
2. **验证集在线评估系统**：
   - 每 1,000 步在 `validation.jsonl` 上评估一次验证损失，生成 `val_log.jsonl`。
   - 每 5,000 步对固定的 10 句黄金测试集进行推理合成，保存音频至 `runs/<exp>/eval_samples/step_<N>/`。
3. **选模与早停标准**：
   - 严禁以单一训练 loss 作为发布标准。
   - 最佳 Checkpoint 选取规则：结合验证集 Mel Loss 极小值与测试音频的 ASR CER $\le 3\%$。

#### 验收指标
- 训练平稳跑满 104,000 步，判别器损失与生成器对抗损失处于对抗动态平衡。
- 10 句黄金测试句盲听发音清晰，无明显机器电流杂音与吞字现象。

---

### 阶段五：ONNX 导出与声码器演进评估（P2）

#### 目标
验证导出产物在 Web 生产环境的一致性；若物理声码器自然度遇到架构瓶颈，评估轻量神经声码器升级方案。

#### 任务清单
1. **ONNX 导出与 Web 验证 ([export.py](file:///Users/fx/wk/github/tiny-voca-zh/src/tiny_voca_zh/export.py))**：
   - 导出单文件静态算子 ONNX 模型，并测试 ORT Web 运行时。
   - 保持体积在 20MB 以内，CPU 推理 RTF $< 0.1$。
2. **物理声码器 vs 神经声码器客观评估**：
   - 当前 Source-Filter 声码器优势是仅 2.5 万参数、无显存依赖、超高速度。
   - 若阶段四完成后听感仍显生硬，启动备选评估：集成轻量级预训练神经声码器（如 1.5MB 的 Vocos 或轻量 HiFi-GAN），对比音质提升（MOS）与推理延迟代价。

---

## 3. 跨 Agent 任务分工与执行依赖 (Work Packages)

为方便其他 agent 并行推进，任务拆分为 5 个独立的工作包（Work Package, WP）：

```mermaid
graph TD
    WP2["WP-2: 语料扩充与质检<br/>(16k文本 + 0.6B蒸馏)"] --> WP1["WP-1: 音素强制对齐器改造<br/>(CTC 对齐 + 探针)"]
    WP1 --> WP3["WP-3: 独立验证集与基准构建<br/>(固定验证集 + ASR 评估)"]
    WP1 --> WP4["WP-4: 全量训练与选模<br/>(104k 步 MPS/CUDA 训练)"]
    WP3 --> WP4
    WP4 --> WP5["WP-5: ONNX 导出与交付<br/>(Web 运行时 + 元数据)"]
```

### WP-1: 对齐工具链升级 (Alignment Owner)
- **负责文件**：`src/tiny_voca_zh/align.py`, `src/tiny_voca_zh/annotate.py`, `tests/test_align.py`
- **核心输入**：24kHz 干净音频 + 文本
- **核心产出**：可靠的 `durations` 列表与质量报告 `annotations.json`
- **阻塞依赖**：无，可先用当前 414 条样本完成单元测试与探针验证

### WP-2: 大规模数据生产 (Data Owner)
- **负责文件**：`scripts/build_text_zh.py`, `scripts/generate_audio_qwen.py`, `src/tiny_voca_zh/prepare.py`
- **核心产出**：`data/recordings/` (16,000+ 条 WAV) 与声学特征 `data/features/`
- **质量门禁**：CER $\le 5\%$，有效时长 $\ge 16$ 小时，F1:M1 均衡

### WP-3: 评测基准与回归体系 (Evaluation Owner)
- **负责文件**：`scripts/evaluate.py` (新建), 黄金测试集 `data/golden_test_set.jsonl`
- **核心产出**：自动化评测脚本（输出 CER、时序对齐误差、音频生成看板）

### WP-4: 训练调度与实验选模 (Training Owner)
- **负责文件**：`src/tiny_voca_zh/train.py`, 训练配置
- **核心产出**：`runs/<exp>/best_model.pt`（104k 步收敛权重）与 `val_log.jsonl`
- **运行平台**：Mac Studio M4 Max (MPS) 或 单卡 RTX 4090 (CUDA)

### WP-5: 推理导出与工程上线 (Inference/Export Owner)
- **负责文件**：`src/tiny_voca_zh/export.py`, `web/public/*`, `weights/*`
- **核心产出**：验证合格的 `model.onnx`、更新后的 `config.json` 与网页端实时播放验证

---

## 4. 关键指标验收矩阵

| 阶段 | 验收项 | 判定通过标准 | 验证命令/方法 |
|---|---|---|---|
| **阶段一** | 音素时长对齐精度 | 单帧音素 $< 1\%$；Voicing Flip 误差在 2 帧内 $\ge 80\%$ | `python -m pytest tests/test_align.py` |
| **阶段二** | 多音色支持与未开放拦截 | F1/M1/F2/F3 全链路支持与音色分离；请求未开放音色 (如 M2) 显式拦截并友好提示；UI 提供 4 音色快速切换 | `python -m pytest tests/test_infer.py` |
| **阶段三** | 训练数据集就绪 | 样本数 $\ge 15,000$ 条；时长 $\ge 16$ 小时；文本无跨集泄漏 | 统计 `train.jsonl` 与 `validation.jsonl` 校验行数与时长 |
| **阶段四** | 训练与合成效果 | 跑满 104,000 步；黄金测试集 ASR CER $\le 3.0\%$；发音无漏字含混 | 运行评估脚本生成 10 句并听测 |
| **阶段五** | Web 端部署性能 | ONNX 体积 $\le 21\text{MB}$；Mac M 系列浏览器 RTF $< 0.1$ | 打开 `web/public/index.html` 本地试听 |
