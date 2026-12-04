# tiny-voca-zh 模型与数据架构 (Model and Architecture)

## 模型架构 (Model Architecture)

```mermaid
flowchart LR
    T["汉字文本 (Chinese Text)"] --> N["文本归一化 (TN: 数字/时间/货币)"]
    N --> P["声母韵母 + 五声声调 (Initials/Finals + Tones)"]
    P --> E["文本编码器 (Text Encoder, 4 层 RoPE)"]
    V["发音人 (Voice F1/M1/F2/F3)"] --> E
    E --> D["时长预测器 (Duration & Pause Predictor)"]
    E --> X["帧级别展开 (Repeat by Duration)"]
    D --> X
    X --> A["帧级变换器 A (Frame Transformer A, 2 层)"]
    A --> R["基频/清浊/能量 (Pitch, Voicing, Energy)"]
    R --> B["帧级变换器 B (Frame Transformer B, 5 层)"]
    A --> B
    B --> H["复倒谱滤波器参数 (Complex Cepstrum Filters)"]
    R --> O["带限脉冲列 + 噪声 (Pulse Train + Noise)"]
    O --> S["时变源-滤波合成 (Source-Filter Synthesis)"]
    H --> S
    S --> W["24 kHz 原始波形 (Waveform)"]
```

`tiny-voca-zh` 是参考并改进 `tiny-voca` 架构专为现代标准汉语（普通话）打造的超轻量级端到端语音合成系统。

文本编码器与帧级变换器采用带有旋转位置编码（RoPE, Rotary Position Embeddings）的预归一化（Pre-LayerNorm）结构，隐藏层通道数为 192，多头注意力为 4 头。时长、基频（F0）、清浊概率与能量均显式建模与预测。

在声码端，`tiny-voca-zh` 完全舍弃了参数量巨大（数十兆至数百兆）、计算繁琐的传统神经声码器（如 HiFi-GAN 或 BigVGAN），而采用基于物理声学可微建模的时变源-滤波合成器（Differentiable Source-Filter Synthesizer）：
由预测的基频驱动生成带限脉冲列（Band-limited Pulse Train）作为浊音源，高斯白噪声作为清音源，并通过网络逐帧预测的时变复倒谱滤波器（Complex Cepstrum Filter）进行谱包络塑造，在 STFT 频域与时域完成 24 kHz 高品质音频合成。整个波形合成头仅有约 2.5 万参数！

### 参数分布 (Parameter Breakdown)

| 组件 (Component) | 参数量 (Parameters) | 说明 (Description) |
|---|---:|---|
| 音素与声调嵌入 (Tokens, Tones, Voices) | 17,280 | 80 符号词表 + 6 声调 (0-5) + 4 发音人槽位 |
| 文本编码器 (Text Encoder) | 1,588,864 | 4 层 Transformer Stack (192-dim, 4 heads) |
| 时长与停顿预测器 (Duration Predictor) | 123,906 | 卷积预测器 (Conv1d + GELU) |
| 帧变换器 A 与韵律预测头 (Prosody Transformer A) | 795,971 | 2 层 Transformer Stack + 基频/清浊/能量预测头 |
| 帧变换器 B (Acoustic Transformer B) | 1,985,984 | 5 层 Transformer Stack 预测谱特征 |
| 源-滤波波形合成头 (Source-Filter Waveform Head) | 25,862 | 谐波与噪声复倒谱线性投影头 |
| **推理时模型总参数 (Total at Inference)** | **4,539,019** | **约 18 MB 权重文件** |

仅在训练期间存在的辅助模块：
- 辅助 Mel 谱回归头（Mel Head）: 15,440 参数
- 多周期与多分辨率波形判别器（Waveform Discriminators）: 2,675,312 参数

---

## 汉语前端 (Mandarin Chinese Frontend)

现代汉语语音与印欧语系存在显著差异，`tiny-voca-zh` 专门针对汉语语音学特点进行了全套前端自研与优化：

1. **文本归一化 (Text Normalization)**：
   - 年份与数字：`2026年` -> `二零二六年`，`123` -> `一百二十三`
   - 时间：`12:30` -> `十二点半`，`15:00` -> `十五点整`
   - 货币与符号：`¥120` -> `一百二十元`，`$50` -> `五十美元`
   - 百分比与小数：`80%` -> `百分之八十`，`3.14` -> `三点一四`
   - 手机号与长数字：`13800138000` -> `一三八零零一三八零零零`
   - 全角标点映射为统一标准半角标点。

2. **声母与韵母音素表 (Initials & Finals)**：
   - 23 个声母：`b`, `p`, `m`, `f`, `d`, `t`, `n`, `l`, `g`, `k`, `h`, `j`, `q`, `x`, `zh`, `ch`, `sh`, `r`, `z`, `c`, `s`, `y`, `w`
   - 40 个韵母：38 个常规韵母（`a`, `o`, `e`, `ê`, `i`, `u`, `v`, `ai`, `ei`, `ao`, `ou`, `ia`, `ie`, `iao`, `iu`, `ua`, `uo`, `uai`, `ui`, `ve`, `io`, `an`, `en`, `ang`, `eng`, `ong`, `ian`, `in`, `iang`, `ing`, `iong`, `uan`, `un`, `uang`, `ueng`, `van`, `vn`, `er`）+ 2 个舌尖元音（`ir` 对应 `zh/ch/sh/r`，`iz` 对应 `z/c/s`）
   - 5 个特殊标记：`<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>`
   - 12 个标点标记：`,`, `.`, `?`, `!`, `;`, `:`, `"`, `'`, `(`, `)`, `—`, `…`
   - 总词表符号数：**80** (`Config.vocab_size = 80`)。

3. **声调与汉语变调 (Tone Sandhi)**：
   - 五度标记声调：1 阴平 (55), 2 阳平 (35), 3 上声 (214), 4 去声 (51), 5 轻声, 0 标点/非音节。
   - **3-3 连上变调**：连续两个三声时，前一个变调为二声（如“你好” `nǐ hǎo` -> `ní hǎo`）。
   - **“一”字变调**：后接四声变二声（“一个” `yí gè`）；后接一/二/三声变四声（“一天” `yì tiān`）；序数/单字保持一声。
   - **“不”字变调**：后接四声变二声（“不是” `bú shì`）；其余情况保持四声（“不好” `bù hǎo`）。
   - **重叠词轻声与助词轻声**：`看看`、`妈妈` 第二字轻声；`的`、`得`、`地`、`了`、`着`、`过`、`吗`、`呢` 等自动轻声。

---

## 多音色架构与声学解耦 (Multi-Voice & Acoustic Decoupling)

`tiny-voca-zh` 在单一静态模型（~4.54M 参数、隐藏层 $C=192$）中支持 4 种鲜明中文人设，无需为每个音色维护独立权重：

- **容量甜点区**：$C=192$ 下 2–4 个音色共享音素与变调表征，清晰度相互增益且区分明确；扩展至 8–10+ 音色时需考虑增宽通道至 $C=256$。
- **槽位与权限机制**：
  - 默认配置（`src/tiny_voca_zh/config.py`）：`Config.speakers = ("F1", "M1", "F2", "M2")`，训练器 `train.py` 加载新说话人数据时自动扩容并在 `--resume` 时保留检查点原槽位。
  - 推理层（`src/tiny_voca_zh/infer.py`）：开放 `AVAILABLE_VOICES = ("F1", "M1", "F2", "F3")` 与 24 个中英文别名（`VOICE_ALIASES`），对未开放音色 `RESERVED_VOICES = ("M2",)` 显式抛错拦截。

### 4 音色人设参数 (`VOICE_PROFILES`)

| 发音人 | 角色人设 | 底层槽位 | 基频目标 ($F_0$) | `speed` / `pitch_shift` / `pitch_range` | 谱倾斜 (`timbre_tilt`) | 听感特征 |
|---|---|---|---|---|---|---|
| **`F1`** | 标准女声播音员 (Serena) | `F1` | $245.0\text{ Hz}$ | `1.000` / `-0.0265` / `1.00` | `0.00` | 均衡稳健，适合新闻与日常对话 |
| **`M1`** | 标准男声播音员 (Uncle Fu) | `M1` | $180.0\text{ Hz}$ | `1.000` / `+0.0710` / `1.00` | `0.00` | 浑厚从容，适合角色朗读与叙事 |
| **`F2`** | 成熟御姐音 (Vivian/Elena) | `F1` | $185.0\text{ Hz}$ | `0.985` / `-0.3036` / `0.95` | `+0.35` | 低沉磁性，胸腔共鸣增强，适合职场/知性 |
| **`F3`** | 清脆少女音 (Mia/Anna) | `F1` | $285.0\text{ Hz}$ | `1.030` / `+0.1165` / `1.20` | `-0.52` | 明亮灵动，高频清晰轻快，适合动漫/生活助手 |

### 复倒谱倾斜解耦 (`timbre_tilt`)

同性别音色（F1/御姐/少女）的基频分布存在重叠区（180–300 Hz），仅做升降调会导致音色串味。在 `SourceFilter.forward()` 的复倒谱域中，第 1 阶倒谱系数 $c_1$ 主导频谱能量对数斜率：
$$\Delta H(\omega) \propto c_1 \cdot \cos(\omega)$$
当前实现同时作用于**谐波支路**（$c_1 + \text{timbre\_tilt}$）与**清音噪声支路**（$n_1 + 0.5 \cdot \text{timbre\_tilt}$）：
- `timbre_tilt > 0`：增强低频共振峰并衰减高频毛刺，呈现温暖厚重磁性声线（御姐音）；
- `timbre_tilt < 0`：能量向高频转移，辅音与元音更加清脆明亮（少女音）。
该调控直接叠加在倒谱张量上，零额外参数与计算开销；韵律层前同时保留 `frame_voices` 帧级说话人嵌入，供多说话人平行蒸馏联合学习。

### 当前多音色基准验证

| 评测维度 | 基线 (Run #1) | 当前交付指标 | 说明 |
|---|---|---|---|
| **综合声学误差 (`voice_error`)** | `105.4744` | **`2.3420`** | 相对误差降幅 **-97.8%** |
| **ASR 字错误率 (`mean_cer`)** | `51.17%` | **`2.73%`**（12 句金标 **`2.61%`**） | F2 / F3 识别准确率高 |
| **目标基频实测 ($F_0$)** | F1 251.6 / M1 167.9 Hz | **F1 245.0 / M1 180.2 / F2 185.1 / F3 285.0 Hz** | 误差 $\le 0.2\text{ Hz}$ |
| **音色余弦间距** | `0.0000` | **F2-F1 `0.0345` / F3-F1 `0.0238` / F2-F3 `0.0744`** | 全部超过安全分离阈值 |
| **CPU 单核推理速度 (RTF)** | `0.0195` | **`0.0143`**（~70× 实时率） | 合成 1s 语音耗时 < 15 ms |

### 未来扩展预案（6–8 槽位，尚未启用）

当未来扩展至 5–8 个原生独立训练音色且观察到同性别共振峰稀释时，可按以下方案演进：
1. **8 槽位静态预留**：将 `Config.speakers` 固定扩展至 `("F1", "M1", "F2", "F3", "M2", "F4", "M3", "F5")`，保持 ONNX 签名稳定。
2. **声学层轻量 FiLM 注入 (`AcousticFiLM`)**：在 `Acoustic Stack` 输入端对帧特征施加 $\mathbf{h}_{\text{out}} = \mathbf{h} \odot (1 + \boldsymbol{\gamma}(\text{voice})) + \boldsymbol{\beta}(\text{voice})$（零初始化，8 槽位增量仅 3,072 参数，纯点乘/加法兼容 ONNX）。

---

## ONNX 与多端离线部署 (ONNX, Web & Android)

`tiny-voca-zh` 通过 `Exportable` 包装器将带限谐波振荡器与 STFT/iSTFT 复倒谱滤波重写为固定权重 `Conv1d` / `ConvTranspose1d` 标准算子，导出为单图静态 ONNX 模型（约 **21 MB**）：

- **输入契约**：`tokens` (`int64[1, N]`), `stress` (`int64[1, N]`), `voice` (`int64[1]`), `speed` (`float32[1]`), `pitch_shift` (`float32[1]`), `pitch_range` (`float32[1]`)（可选 `noise` 用于确定性推理）。
- **输出契约**：`audio` (`float32[1, S]`, 24 kHz 单声道波形), `durations` (`int64[1, N]`)。
- **伴随元数据 (`weights/tiny-voca-zh.json`)**：由 `export.py:metadata()` 自动生成并同步至 `web/public/assets/config.json` 与 `android/app/src/main/assets/config.json`，包含 `sample_rate`、`hop`、`voices`、`available_voices`、`voice_profiles`、`voice_aliases`、`voice_samples` 与 80 符号 `symbols` 表。
- **Web 端 (`web/`)**：ONNX Runtime Web（WebAssembly）+ 纯 JS 汉语拼音前端与 267 KB 词典 + 峰值限幅 `limitPeak`，无需 Pyodide，100% 离线秒级启动。
- **Android 原生端 (`android/`)**：Jetpack Compose + ONNX Runtime Mobile，Kotlin 1:1 移植汉语前端与峰值限幅，端侧 `AudioTrack` 流式播放。
- **通用运行时**：支持 ONNX Runtime（Python、C++、C#、Rust）。
