# tiny-voca-zh (汉语超轻量级文本转语音模型)

`tiny-voca-zh` 是参考 [tiny-voca](https://github.com/n4ze3m/tiny-voca) 设计并专门针对**现代汉语（普通话）**定制的超轻量级端到端语音合成（TTS）模型。

它仅有 **4.5M 参数**（~18 MB 权重文件），不需要任何重型神经声码器（如 HiFi-GAN），在普通 CPU 上可达到 **>70倍实时率**，并原生支持在浏览器中借助 WebAssembly/ONNX 纯客户端完全离线运行。

[Mac Studio 专属训练指南 (docs/mac_studio_training_guide.md)](docs/mac_studio_training_guide.md) · [Qwen-TTS 蒸馏复现手册 (docs/training_recipe.md)](docs/training_recipe.md) · [模型架构文档 (docs/model.md)](docs/model.md) · [参考原项目 (tiny-voca)](https://github.com/n4ze3m/tiny-voca)

---

## 特性亮点 (Features)

- **超轻量 (Small)**：整机包含波形合成器仅 **4,539,019 参数**，权重仅约 **18 MB**。
- **超极速 (Fast)**：在主流四核 CPU 或手机端侧可达 **70x 实时率**以上。
- **纯物理源-滤波合成 (Source-Filter Vocoder)**：基于 FastSpeech 2 与可微时变复倒谱滤波，彻底告别数十兆参数的神经声码器。
- **现代汉语专属前端 (Mandarin Frontend)**：
  - 声母（23）+ 韵母（38）+ 五声声调（阴平、阳平、上声、去声、轻声）。
  - 全面的文本归一化（数字、日期、年份、时间、百分比、货币、小数、标点规范化）。
  - 原生汉语变调引擎：完美支持 **“一”字变调**、**“不”字变调**、**3-3 连上变调** 以及词缀/重叠词**轻声**规则。
- **随时随地运行 (Run Anywhere)**：原生提供 PyTorch、ONNX 以及纯浏览器端 ONNX Runtime Web 完整支持。
- **多发音人支持 (Multi-Voice)**：当前发布权重提供 F1（女声1）与 M1（男声1）；F2/M2 预留给后续大规模多发音人扩展。
- **开源友好 (Open)**：代码遵循 Apache-2.0 许可证。

---

## 快速安装 (Install)

```bash
git clone https://github.com/fx/tiny-voca-zh.git
cd tiny-voca-zh

# 使用 uv 或 pip 安装依赖
uv pip install -e ".[dev]"
# 或者普通 pip:
pip install -e ".[dev]"
```

---

## 命令行使用 (CLI Usage)

```bash
# 直接合成汉语语音（已默认自动加载 weights/tiny-voca-zh.pt 已训练权重）
tiny-voca-zh-speak \
  --text "你好！这是 tiny-voca-zh 汉语超轻量级语音合成系统。" \
  --voice F1 \
  --output hello.wav
```

### 常用参数说明

| 参数 | 默认值 | 作用说明 |
|---|---|---|
| `--text` | | 需要朗读的汉字文本 |
| `--voice` | `F1` | 发音人：`F1` (女声，默认)、`M1` (男声) |
| `--speed` | `1.0` | 语速调节（0.5 为慢速，1.5 为快速） |
| `--pitch-shift` | `0.0` | 基频升降调（对数 F0 偏移） |
| `--pitch-range` | `1.0` | 声调起伏范围（缩放声调抑扬顿挫） |
| `--output` | `output.wav` | 输出音频文件路径（24 kHz WAV） |
| `--checkpoint` | `weights/tiny-voca-zh.pt` | 加载自定义 `.pt` 训练权重 |

---

## Python API 使用

```python
from tiny_voca_zh import Config, TinyVocaZh, speak_text
import soundfile as sf

# 初始化或加载模型
cfg = Config()
model = TinyVocaZh(cfg).eval()

# 朗读长文本（自动分句合成并无缝拼接）
text = "你好，世界！今天天气真不错，我们一起去公园散步吧。"
audio, sentences = speak_text(model, text, voice="F1", speed=1.0)

# 保存为 24kHz 单声道 WAV
sf.write("chinese_speech.wav", audio.numpy(), cfg.sample_rate)
print(f"成功合成 {len(sentences)} 句话，音频时长: {len(audio)/cfg.sample_rate:.2f} 秒")
```

---

## ONNX 导出 (ONNX Export)

可以将训练或初始化的模型一键导出为标准的单体 ONNX 模型文件：

```bash
python -m tiny_voca_zh.export \
  --checkpoint weights/tiny-voca-zh.pt \
  --output weights/tiny-voca-zh.onnx
```

导出的 ONNX 模型接受 `tokens`, `tones`, `voice`, `speed`, `pitch_shift`, `pitch_range` 六个标准输入张量，直接输出 24 kHz 波形与时长，可在 C++、Android、iOS 或网页端无缝部署。

---

## 浏览器 Demo (Web Demo)

`tiny-voca-zh` 配备了 100% 运行在浏览器内部的纯前端 Demo：

- 使用 ONNX Runtime Web (WebAssembly)
- 内置纯 JavaScript 汉语拼音引擎与 267KB 拼音词典，**不需要下载庞大的 Pyodide（~30MB），秒级瞬间加载**！
- 借助 Web Audio API 边合成边播放，体验极致流畅。

```bash
cd web
# 可以使用任何静态文件服务器启动：
npx serve public -p 8080
# 或者使用 Python 内置服务器：
python3 -m http.server -d public 8080
```

打开浏览器访问 `http://localhost:8080` 即可体验完全离线的纯客户端语音合成！

---

## 模型训练与流程 (Training Pipeline)

详细训练手册请阅读：
- **Mac Studio 专属指南**：[docs/mac_studio_training_guide.md](docs/mac_studio_training_guide.md)
- **Qwen-TTS 教师蒸馏手册**：[docs/training_recipe.md](docs/training_recipe.md)

### 1. Mac Studio 一键全自动训练流水线
针对 Apple Silicon（M4 Max / M3 / M2 Max / Ultra），我们提供了全自动化执行脚本：

```bash
chmod +x scripts/train_mac_studio.sh
./scripts/train_mac_studio.sh
```

该脚本将依次自动执行：
1. 生成 16,000 句多领域中文训练语料（约 18 小时语音等效）。
2. 调用 Qwen3-TTS 教师模型合成 24kHz 单声道纯净音频并做 ASR 质检与 0.95 峰值归一。
3. 提取 80 通道 Mel 谱、pyin 连续基频 F0 与能量曲线。
4. 运行汉语声韵母 G2P 与时长对齐生成 `train.jsonl`。
5. 在 Apple Silicon GPU (`mps`) 上启动 104,000 步两阶段对抗训练。
6. 自动导出精简 18MB PyTorch 权重与 21MB 生产级 `model.onnx`。

### 2. 手动逐步执行流程

```bash
# 1. 生成 16,000 句训练语料
python scripts/build_text_zh.py --count 16000 --output data/corpus_zh.jsonl

# 2. Qwen-TTS 教师蒸馏（两套音色，CER ≤ 10% 筛选）
python scripts/generate_audio_qwen.py --scripts data/corpus_zh.jsonl --root data/qwen_synthetic_dataset --device mps

# 3. 提取声学特征（波形、Mel谱、F0基频与能量）
python -m tiny_voca_zh.prepare --inputs data/qwen_synthetic_dataset/audio --output data/features

# 4. 生成拼音与音素帧时长对齐标注
python -m tiny_voca_zh.annotate --features data/features --transcripts data/qwen_synthetic_dataset/manifest.jsonl --output data/annotations --split train

# 5. 启动端到端对抗训练 (Mac Studio mps)
python -m tiny_voca_zh.train \
  --train data/annotations/train.jsonl \
  --output runs/m4max_zh_v1 \
  --device mps \
  --steps 104000 \
  --gan-start 8000 \
  --gan-ratio 0.7 \
  --teacher-final 0.0
```

---

## 自动化测试 (Tests)

本项目包含针对拼音分词、变调系统、神经网络模型、语音推理、ONNX导出与数据处理的全套单元测试：

```bash
pytest tests/
```

测试覆盖点包括：
- `tests/test_text.py`: 文本数字规范化、拼音切分、3-3变调、“一/不”变调、轻声规则
- `tests/test_model.py`: 网络各模块前向传递、时长与音素展开、源-滤波波形合成头、数值稳定性
- `tests/test_infer.py`: 长文本断句分句、标点平滑、防爆音限幅峰值控制
- `tests/test_export.py`: ONNX 导出合法性、ONNX Runtime 跨平台推理精度与形状一致性
- `tests/test_data.py`: 基频平滑插值、时长配额分配算法、动态分桶采样器

---

## 架构对比 (Comparison)

| 特性 | tiny-voca (原项目) | tiny-voca-zh (本项目) |
|---|---|---|
| **语言支持** | 仅英语 (American English) | **现代标准汉语 (普通话)** |
| **音素系统** | IPA / CMUdict 76 音素 | **声母 (23) + 韵母 (38) + 标点特殊符 (17)** |
| **韵律特征** | 词重音 Lexical Stress (0, 1, 2) | **汉语五声声调 (1-4声 + 轻声5)** |
| **变调系统** | 无 (英语仅弱读) | **原生 3-3 变调、“一/不”变调、轻声消除** |
| **文本归一化** | 英文数字、货币转换 | **汉语数字、年份、时间、百分比、货币转换** |
| **参数量** | 4.5M 参数 (~18MB) | **4.5M 参数 (~18MB)** |
| **浏览器前端** | 依赖 Pyodide (~30MB) | **纯 JS 拼音引擎 + 267KB 词典 (零臃肿)** |
| **离线推理** | 支持 | **支持** |

---

## 许可证 (License)

Apache-2.0 许可证。
欢迎 Star、Fork 与贡献代码！
