# tiny-voca-zh (汉语超轻量级文本转语音模型)

`tiny-voca-zh` 是参考 [tiny-voca](https://github.com/n4ze3m/tiny-voca) 设计并专门针对**现代汉语（普通话）**定制的超轻量级端到端语音合成（TTS）模型。

它仅有 **4.5M 参数**（~18 MB 权重文件），不需要任何重型神经声码器（如 HiFi-GAN），在普通 CPU 上可达到 **>70倍实时率**，并原生支持在浏览器中借助 WebAssembly/ONNX 纯客户端完全离线运行。

[文档中心 (docs/README.md)](docs/README.md) · [模型架构 (docs/model.md)](docs/model.md) · [蒸馏复现手册 (docs/training_recipe.md)](docs/training_recipe.md) · [Mac Studio 指南 (docs/mac_studio_training_guide.md)](docs/mac_studio_training_guide.md) · [多音色方案 (docs/multi_voice_design.md)](docs/multi_voice_design.md) · [杂音修复记录 (docs/noise_fix_release_notes.md)](docs/noise_fix_release_notes.md) · [原项目 (tiny-voca)](https://github.com/n4ze3m/tiny-voca)

---

## 特性亮点 (Features)

- **超轻量 (Small)**：整机包含波形合成器仅 **4,539,019 参数**，权重仅约 **18 MB**。
- **超极速 (Fast)**：在主流四核 CPU 或手机端侧可达 **70x 实时率**以上。
- **纯物理源-滤波合成 (Source-Filter Vocoder)**：基于 FastSpeech 2 与可微时变复倒谱滤波，彻底告别数十兆参数的神经声码器。
- **现代汉语专属前端 (Mandarin Frontend)**：
  - 声母（23）+ 韵母（40，含舌尖元音 `ir`/`iz`）+ 五声声调（阴平、阳平、上声、去声、轻声）。
  - 全面的文本归一化（数字、日期、年份、时间、百分比、货币、小数、标点规范化）。
  - 原生汉语变调引擎：完美支持 **“一”字变调**、**“不”字变调**、**3-3 连上变调** 以及词缀/重叠词**轻声**规则。
- **随时随地运行 (Run Anywhere)**：原生提供 PyTorch、ONNX 以及纯浏览器端 ONNX Runtime Web 完整支持。
- **多发音人支持 (Multi-Voice)**：支持 `F1`（标准女声）、`M1`（标准男声）、`F2`（成熟御姐音）与 `F3`（清脆少女音），声码器声道倒谱倾斜解耦，防同性别音色串味。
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

# 快捷角色试听
make speak-f1 TEXT="你好，我是女声主播。" OUTPUT="output_f1.wav"
make speak-m1 TEXT="你好，我是男声主播。" OUTPUT="output_m1.wav"
make speak-f2 TEXT="成熟沉稳，我是御姐音主播。" OUTPUT="output_f2.wav"
make speak-f3 TEXT="清脆灵动，我是少女音主播。" OUTPUT="output_f3.wav"

# 批量生成御姐与少女候选盲测样本并固化参考干声
make design-voices
```

### 常用参数说明

| 参数 | 默认值 | 作用说明 |
|---|---|---|
| `--text` | | 需要朗读的汉字文本 |
| `--voice` | `F1` | 发音人：`F1` (标准女声，默认)、`M1` (标准男声)、`F2` (成熟御姐音)、`F3` (清脆少女音) |
| `--speed` | `1.0` | 语速调节（0.5 为慢速，1.5 为快速） |
| `--pitch-shift` | `0.0` | 基频升降调（对数 F0 偏移） |
| `--pitch-range` | `1.0` | 声调起伏范围（缩放声调抑扬顿挫） |
| `--output` | `output.wav` | 输出音频文件路径（24 kHz WAV） |
| `--checkpoint` | `weights/tiny-voca-zh.pt` | 加载自定义 `.pt` 训练权重 |
| `--timbre-tilt` | `None` | 倒谱频响倾斜微调（-1.0 到 1.0，正值增强低频胸腔共鸣/御姐音，负值增强高频空气感/少女音） |
| `--device` | `cpu` | 推理计算设备（`cpu`、`cuda` 或 `mps`） |
| `--peak` | `0.99` | 防爆音限幅峰值门限（默认 0.99，防止波形溢出削顶） |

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

导出的 ONNX 模型接受 `tokens`, `stress`, `voice`, `speed`, `pitch_shift`, `pitch_range` 六个标准输入张量，直接输出 24 kHz 波形与时长，可在 C++、Android、iOS 或网页端无缝部署。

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

## Android App (android/)

`android/` 目录下是与浏览器 Demo 功能一致的**原生 Android 应用**，同样 100% 端侧离线运行：

- **ONNX Runtime Android** 加载内置的 `model.onnx`（20 MB，assets 内置），在 CPU 上完成合成；
- 汉语拼音前端（文本归一化 / 分词 / 声调与变调）**从 Web 客户端 1:1 移植为 Kotlin**，与浏览器 Demo 逐字一致，并经单元测试对照 Web 端参考输出验证；
- Jetpack Compose 界面与 Web 页面同款：示例文本、F1/M1/F2/F3 发音人（标准女声/标准男声/御姐音/少女音）、0.7–1.4× 语速、实时状态、播放/重播与 RTF 统计；
- 24 kHz 单声道音频经 `AudioTrack` 流式播放（边合成边播）。

### 构建

```bash
cd android
./gradlew assembleDebug
# 安装到已连接的设备或模拟器：
adb install app/build/outputs/apk/debug/app-debug.apk
```

构建需要 JDK 17–21（Gradle 8.10 尚不支持更新的 JDK）。若 Android Studio 自带 JDK 版本过新导致构建失败，请在
**Settings → Build, Execution, Deployment → Build Tools → Gradle → Gradle JDK** 中指定 JDK 17/21
（例如 `~/Library/Java/JavaVirtualMachines/jdk-21.0.13+9`）。

### 同步模型资源

模型与词典资源同步自 Web 目录，更新 Web 资源后可直接使用同步脚本：

```bash
cd android
./copy_assets.sh
```

---

## 模型训练与验证门禁 (Training & Verification)

详细训练手册请阅读：
- **Mac Studio 专属指南**：[docs/mac_studio_training_guide.md](docs/mac_studio_training_guide.md)
- **Qwen-TTS 教师蒸馏与门禁手册**：[docs/training_recipe.md](docs/training_recipe.md)

### 1. 数据快照验证与干净从零训练（推荐）

训练前通过 G0–G3 门禁校验数据来源、ASR 底线、静音谷对齐与过拟合通路，禁止未经验证直接开训：

```bash
# 1. G0+G1: 冻结数据快照并运行无 prompt 筛查、防泄漏校验与信号对齐体检
make verify-data SNAP=data/snapshots/baseline

# 2. G2: 32 条均衡样本从零过拟合与三档推理链路（A/B/C）验证
make verify-overfit SNAP=data/snapshots/baseline

# 3. 基于已通过 G0+G1 的干净快照从零全量训练（默认 SNAP=data/snapshots/baseline，输出 runs/baseline）
make train

# 或后台运行并查看日志与进程状态
make train-bg
make train-status

# 断点续训 / 盲测评估 / 导出 Web 资产
make train-resume RESUME=runs/baseline/checkpoint_latest.pt
make eval-golden CHECKPOINT=runs/baseline/checkpoint_best.pt
make export-web CHECKPOINT=runs/baseline/checkpoint_best.pt
```

> 对 16k 全量语料（`make pipeline-16k` 完成后），先运行 `make verify-data SNAP=data/snapshots/qwen_16k_v1 AUDIO_ROOT=data/qwen_synthetic_dataset`，再执行：
> `make train-bg SNAP=data/snapshots/qwen_16k_v1 STEPS=104000 GAN_START=8000 HALF_LIFE=50000 TEACHER_HOLD=10000 TEACHER_RAMP=50000`

### 2. Mac Studio 一键调度脚本（Legacy）

[`scripts/train_mac_studio.sh`](scripts/train_mac_studio.sh) 默认执行 **冒烟运行**（1,000 条文本、2,000 步、第 500 步开启 GAN），完整训练需显式传参。完整的环境要求、Qwen-TTS / FunASR 依赖与排错说明见 [Mac Studio 训练基线指南](docs/mac_studio_training_guide.md)。

---

## 自动化测试 (Tests)

本项目包含针对拼音分词、变调系统、神经网络模型、语音推理、ONNX导出与数据处理的全套单元测试，以及 Android Kotlin 平台测试：

```bash
# 运行 Python 端全量测试与静态语法检查
make test
make check

# 运行 Android 平台前端与引擎单元测试
make android-test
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
| **音素系统** | IPA / CMUdict 76 音素 | **声母 (23) + 韵母 (40) + 标点特殊符 (17)** |
| **韵律特征** | 词重音 Lexical Stress (0, 1, 2) | **汉语五声声调 (1-4声 + 轻声5)** |
| **变调系统** | 无 (英语仅弱读) | **原生 3-3 变调、“一/不”及叠字变调、轻声系统** |
| **文本归一化** | 英文数字、货币转换 | **汉语数字、年份、时间、百分比、货币转换** |
| **参数量** | 4.5M 参数 (~18MB) | **4.5M 参数 (~18MB)** |
| **浏览器前端** | 依赖 Pyodide (~30MB) | **纯 JS 拼音引擎 + 267KB 词典 (零臃肿)** |
| **离线推理** | 支持 | **支持** |

---

## 许可证 (License)

Apache-2.0 许可证。
欢迎 Star、Fork 与贡献代码！
