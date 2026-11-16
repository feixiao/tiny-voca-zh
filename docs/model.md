# tiny-voca-zh 模型与数据架构 (Model and Architecture)

## 模型架构 (Model Architecture)

```mermaid
flowchart LR
    T["汉字文本 (Chinese Text)"] --> N["文本归一化 (TN: 数字/时间/货币)"]
    N --> P["声母韵母 + 五声声调 (Initials/Finals + Tones)"]
    P --> E["文本编码器 (Text Encoder, 4 层 RoPE)"]
    V["发音人 (Voice F1/M1/F2/M2)"] --> E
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
| 音素与声调嵌入 (Tokens, Tones, Voices) | 17,280 | 78 符号词表 + 6 声调 (0-5) + 4 发音人 |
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
   - 38 个韵母：`a`, `o`, `e`, `ê`, `i`, `u`, `v`, `ai`, `ei`, `ao`, `ou`, `ia`, `ie`, `iao`, `iu`, `ua`, `uo`, `uai`, `ui`, `ve`, `io`, `an`, `en`, `ang`, `eng`, `ong`, `ian`, `in`, `iang`, `ing`, `iong`, `uan`, `un`, `uang`, `ueng`, `van`, `vn`, `er`
   - 5 个特殊标记：`<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>`
   - 12 个标点标记：`,`, `.`, `?`, `!`, `;`, `:`, `"`, `'`, `(`, `)`, `—`, `…`
   - 总词表符号数：**78**。

3. **声调与汉语变调 (Tone Sandhi)**：
   - 五度标记声调：1 阴平 (55), 2 阳平 (35), 3 上声 (214), 4 去声 (51), 5 轻声, 0 标点/非音节。
   - **3-3 连上变调**：连续两个三声时，前一个变调为二声（如“你好” `nǐ hǎo` -> `ní hǎo`）。
   - **“一”字变调**：后接四声变二声（“一个” `yí gè`）；后接一/二/三声变四声（“一天” `yì tiān`）；序数/单字保持一声。
   - **“不”字变调**：后接四声变二声（“不是” `bú shì`）；其余情况保持四声（“不好” `bù hǎo`）。
   - **重叠词轻声与助词轻声**：`看看`、`妈妈` 第二字轻声；`的`、`得`、`地`、`了`、`着`、`过`、`吗`、`呢` 等自动轻声。

---

## ONNX 与浏览器客户端 (Web Deployment)

`tiny-voca-zh` 将整个合成流水线（包括带限谐波振荡器和 STFT 时变滤波器）完全用标准 ONNX 算子重写（通过 Conv1d 与 ConvTranspose1d 替代复数 STFT），可以直接导出为单体 ONNX 计算图：

- 支持 ONNX Runtime (C++, Python, C#, Rust)
- 支持 ONNX Runtime Web (WebAssembly / WebGPU)
- 配合前端内置的纯 JavaScript 拼音分词引擎与 267KB 拼音词典，网页端无需下载庞大的 Python 运行时（如 Pyodide），**完全 0 秒秒级启动，100% 离线纯客户端运行**。
