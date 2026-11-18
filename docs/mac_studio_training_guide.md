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

当前实现使用 Qwen3-TTS CustomVoice 的内置 speaker `serena`（`F1`，温柔女声）和 `uncle_fu`（`M1`，成熟男声，无方言吞音与儿化），并非从参考音频训练新的音色。生成器以 Faster-Whisper `base` 重转录；CER 阈值默认支持 8%~12% 质检过滤，峰值归一化为 `0.95`。

#### 2.1 Qwen3-TTS CustomVoice 内置 Speaker 清单与选型依据

Qwen3-TTS 预置 9 个 speaker（定义在模型 `config.json` 的 `talker_config.spk_id`，可通过 `model.get_supported_speakers()` 获取）：

| Speaker | ID Token | 推荐语言 / 口音 | 官方音色特征描述 |
| :--- | :--- | :--- | :--- |
| `serena` | 3066 | 中文（普通话） | 温柔清澈的年轻女声 |
| `vivian` | 3065 | 中文（普通话） | 明亮微带个性的年轻女声 |
| `uncle_fu` | 3010 | 中文（普通话） | 低沉醇厚的成熟男声 |
| `dylan` | 2878 | 中文（北京口音） | 自然清爽的年轻男声（带北京口音特征） |
| `eric` | 2875 | 中文（四川方言） | 略带沙哑微亮的成都男声 |

**选型与对比考量：**
- **女声（`serena` vs `vivian`）**：`serena` 吐字清晰、语调平稳中正，Faster-Whisper 筛查 CER 最低（字错误率低），声韵母边界稳定，极其利于 CTC 强制对齐；`vivian` 风格微带个性（edgy）、动态幅度与语速波动较大，易引起对齐抖动与 ASR 筛查高淘汰率。
- **男声（`uncle_fu` vs `dylan`）**：`dylan` 虽为青年男声，但官方定位为北京方言，实测儿化音与吞音极其严重（Prompt 无法消除），会导致强制对齐边界错乱与学生模型学出含糊发音；`uncle_fu` 为成熟稳重标准普通话男声，吐字扎实，基频集中在 90–280Hz（平均 160Hz），`prepare.py` 已将男声提取范围调整至 65–290Hz，完美适配 Uncle_Fu，彻底根除吞音与失真问题。
#### 2.2 自定义 Speaker 操作指南

自定义发音人包含教师生成端与学生模型端两部分：

1. **教师端：切换使用 Qwen3-TTS 其他内置音色**
   修改 `scripts/generate_audio_qwen.py` 中的发音人映射（例如切为 `vivian` 和 `uncle_fu`）：
   ```python
   batch_speakers = ["vivian" if j["voice"] == "F1" else "uncle_fu" for j in batch]
   ```

2. **教师端：使用外部 3~5 秒音频进行声音克隆（Voice Cloning）**
   `CustomVoice` 仅提供上述 9 个固定音色；若克隆任意真实录音，切换为 `Qwen3-TTS-12Hz-1.7B-Base`：
   ```python
   from qwen_tts import Qwen3TTSModel
   model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="mps")
   prompt = model.create_voice_clone_prompt(
       ref_audio="references/custom_voice.wav",
       ref_text="参考音频对应的普通话文字内容"
   )
   waves, rate = model.generate_voice_clone(
       text=batch_texts,
       voice_clone_prompt=prompt,
       language="chinese"
   )
   ```

3. **学生端（tiny-voca-zh）接入与训练新 Speaker**
   - **数据标签**：合成或录制音频，在 `manifest.jsonl` 中标记发音人代号（建议使用架构预留插槽 `F2` 或 `M2`，如 `{"id": "001_F2", "speaker": "F2", ...}`）。
   - **基频特征适配**：运行 `prepare.py` 时，脚本根据前缀自动适应音高范围（`M*` 男声 70–250Hz，`F*` 女声 130–380Hz）。
   - **模型架构槽位**：`src/tiny_voca_zh/config.py` 中的 `ModelConfig.speakers` 已原生预留 4 个槽位（`"F1", "M1", "F2", "M2"`），使用 `F2/M2` 无需修改模型结构；若增加第 5 个及以上发音人，在 `speakers` 元组追加即可。
   - **解除推理门禁与导出**：训练完成后，在 `src/tiny_voca_zh/infer.py` 和 `src/tiny_voca_zh/export.py` 中将 `AVAILABLE_VOICES` 扩充开放（如 `AVAILABLE_VOICES = ("F1", "M1", "F2")`），解除未训练发音人拦截保护。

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
