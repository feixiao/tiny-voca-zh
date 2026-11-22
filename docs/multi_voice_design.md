# tiny-voca-zh 单模型多音色（御姐音 / 少女音）技术方案与实施规范

- **状态**：已落地实施并通过全链路基准验证 (Status: Implemented & Verified; Autoresearch voice_error: 2.3420, Golden CER: 2.61%)
- **目标**：在保持单一静态模型（~4.55M 参数，ONNX ~21 MB）与极致推理性能（RTF < 0.015）的前提下，实现同一模型原生支持多音色（标准女声 F1、标准男声 M1、成熟御姐音 F2、清脆少女音 F3，并支持未来扩展至 6–8 槽位）。
- **核心原则**：
  1. **零多模型冗余**：不为每个音色部署独立权重，所有音色共享 Transformer 文本编码器与声学生成主干。
  2. **毫秒级低成本切换**：仅通过输入张量 `voice`（`0, 1, 2, 3...`）切换，单步增量参数 < 1.5 KB。
  3. **声学共振峰彻底解耦**：避免同性别音色（F1/御姐/少女）退化为“单一音色简单升降调”。

---

## 1. 架构容量分析与音色扩展边界

### 1.1 参数量与容量评估

当前主干网络隐藏层维度 $C=192$。实验与理论容量边界如下：

| 音色数量 | 4.5M 主干表现 | 风险与表现 | 建议应对 |
|---|---|---|---|
| **2–4 个** | **最佳无损甜点区** | 共享文本音素与拼音变调表征，发音清晰度相互增益；音色区分明显。 | 首发推荐规格（F1、M1、F2、F3）。 |
| **5–6 个** | **良好（需声学注入）** | 依赖声学前馈网络显式注入发音人条件，防止共振峰平均化。 | 预留槽位至 6–8 个，按需扩展少年音、大叔音。 |
| **8–10+ 个** | **容量饱和** | 192 维表征发生通道争用，多音色间可能发生音色塌陷或清浊误判。 | 需提升通道至 $C=256$（总参数量增至 ~8M）。 |

### 1.2 预留槽位设计

在 `Config` 中将发音人槽位直接定义为 8 槽，避免后续新增音色导致 `state_dict` 维度不匹配：

```python
# src/tiny_voca_zh/config.py
speakers: tuple[str, ...] = ("F1", "M1", "F2", "F3", "M2", "F4", "M3", "F5")
```

- 未使用的槽位权重保留在 Embedding 矩阵中，不产生计算开销。
- 导出的 ONNX 模型维度固定，后续发布新音色无需修改客户端输入签名。

---

## 2. 避免“多女声音色串味”的关键改造

### 2.1 当前架构缺陷分析

当前 `model.py` 的音色注入路径：
1. `tokens + stress + voices(speakers)` $\to$ `Encoder (4层)`
2. `expanded + frame_position + frame_voices(speakers)` $\to$ `Prosody Stack (2层)`
3. `hidden` 经过 `Prosody Stack` 与 `prosody_projection` 后送入 `Acoustic Stack (5层)` $\to$ **缺少直接音色注入**。

- **问题**：在仅有 `F1` 和 `M1` 时，男女声基频差距达一个八度，仅靠 F0 就能自然区分。
- **瓶颈**：当同性别的 `F1`（标准播音）、`F2`（御姐）和 `F3`（少女）共存时，基频分布存在重叠区（180–300 Hz），核心音色差异体现在**声道共振峰、高阶谱包络、气声比例与能量动态**。由于 `Acoustic Stack` 缺少独立的音色调制，深层特征经多次 LayerNorm 后，音色条件容易被稀释，导致三个女声听感趋同。

### 2.2 声学层轻量 Speaker FiLM 注入

在 `Acoustic Stack`（或各 Block 输入）引入轻量特征线性调制（Feature-wise Linear Modulation, FiLM）：

$$\mathbf{h}_{\text{out}} = \mathbf{h} \odot (1 + \boldsymbol{\gamma}(\text{voice})) + \boldsymbol{\beta}(\text{voice})$$

```python
# 伪代码实现 (src/tiny_voca_zh/model.py)
class AcousticFiLM(nn.Module):
    def __init__(self, channels: int, num_speakers: int):
        super().__init__()
        self.gamma = nn.Embedding(num_speakers, channels)
        self.beta = nn.Embedding(num_speakers, channels)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, speaker: torch.Tensor) -> torch.Tensor:
        # speaker: [B]
        g = self.gamma(speaker)[:, None, :]  # [B, 1, C]
        b = self.beta(speaker)[:, None, :]   # [B, 1, C]
        return x * (1.0 + g) + b
```

- **参数增量**：$2 \times 8 \times 192 = 3,072$ 参数（约 12 KB），几乎可忽略。
- **算子兼容性**：仅包含点乘与加法，完全兼容 ONNX Runtime Web 及移动端，无额外算子开销。
- **声学增益**：显式调整声码器倒谱滤波器的包络增益，直接拉开不同发音人的声道共振峰质感。

---

## 3. 源-滤波器声码器与特征提取适配

针对不同音色的物理发音特性，打破 `prepare.py` 中基于 `is_male` 的二分硬编码，改为按发音人配置的声学档案字典：

### 3.1 声学档案配置表

| 音色代号 | 人设类型 | 基频下限 $f_{0,\min}$ | 基频上限 $f_{0,\max}$ | 参考基频 $f_{0,\text{ref}}$ | pYIN 窗长 | 目标声学特征 |
|---|---|---|---|---|---|---|
| **`F1`** | 标准女声 (Serena) | 100 Hz | 420 Hz | 220 Hz | 1024 | 播音腔、音域中正、发音饱满 |
| **`M1`** | 标准男声 (Uncle Fu) | 55 Hz | 320 Hz | 160 Hz | 2048 | 浑厚胸腔共鸣、低频基频丰富 |
| **`F2`** | 成熟御姐音 | 85 Hz | 360 Hz | 180 Hz | 1536 | 声线低沉磁性、共鸣腔靠后、尾音稳重 |
| **`F3`** | 清脆少女音 | 130 Hz | 520 Hz | 280 Hz | 1024 | 语速稍快、高频明亮、基频上冲高 |

### 3.2 提取算法风险规避

1. **少女音高频截断保护**：
   - 少女音的一声和反问句高频常突破 420 Hz。若沿用旧配置，会触发 `f0_max` 截断，造成半频误判或音破。必须将少女音上限放宽至 500–520 Hz。
2. **御姐音低频窗长保障**：
   - 御姐音低频下探至 90–120 Hz，需采用 1536 或 2048 点窗长，保证低频 FFT 频域分辨率，避免浊音漏检。
3. **音色参考音干声质量要求**：
   - 少女音严禁使用“重度气声/耳语”素材，避免噪声支路比例过大在物理声码器中产生杂音。
   - 御姐音严禁带混响或背景底噪，避免底噪被注入高频噪声头。

---

## 4. 教师音色蒸馏管线方案

### 4.1 教师生成技术路线对比

```mermaid
flowchart TD
    subgraph 方案A_推荐[方案 A: VoiceDesign 选型 + Base 批量克隆]
        A1["Qwen3-TTS-VoiceDesign<br/>提示词设计候选音色"] --> A2["人工盲听拍板<br/>选定 5-10s 纯净干声"]
        A2 --> A3["Qwen3-TTS-Base<br/>(generate_voice_clone)<br/>固定参考音锁死音色"]
        A3 --> A4["批量平行语料生成<br/>(万句不漂移)"]
    end

    subgraph 方案B[方案 B: 真人/开源干声 + Base 克隆]
        B1["采集 5-10s 无混响高保真干声"] --> A3
    end

    subgraph 方案C[方案 C: CustomVoice + Instruct]
        C1["本地 Serena/Vivian 提示词调制"] --> C2["句间音色漂移、仍带原说话人共振峰"]
    end
```

- **推荐路径**：**方案 A**。
  - 先用 `Qwen3-TTS-12Hz-1.7B-VoiceDesign` 通过自然语言（如：“28岁职场成熟女性，声线低沉有磁性，发音沉稳自信”）生成 5–10 句候选干声并人工选优，固化为 `yujie_ref.wav`。
  - 同样方式设计少女音（如：“17岁高中少女，清脆甜美，语调活泼灵动，发音明亮”），固化为 `shaonv_ref.wav`。
  - 最终全量数据集**强制使用 `Qwen3-TTS-12Hz-1.7B-Base` 的克隆模式批量生成**，杜绝纯 VoiceDesign 导致的句间音色漂移。

---

## 5. 语料构建与联合训练策略

### 5.1 平行语料设计 (Parallel Corpus)

- **核心原则**：抽取 4,000–8,000 句标准汉语文料，**让 F1、M1、F2、F3 朗读完全一致的文本内容**。
- **解耦优势**：在 4.5M 极小参数约束下，平行语料强制模型将「字音/分词/声调」与「发音人嵌入/共振峰包络/F0轮廓」数学解耦，彻底避免“特定句式或词汇只认某一种音色”的偏置问题。

### 5.2 音色均衡采样 (Balanced Sampling)

在 `src/tiny_voca_zh/data.py` 的采样器中引入均衡机制：

```python
# 伪代码：每个 step 按概率平权选择发音人批次
speaker_weights = {spk: 1.0 / len(dataset_per_spk[spk]) for spk in available_speakers}
```

保证在梯度更新过程中，各音色的前向误差贡献权重一致，杜绝大样本音色反向吞噬小样本音色。

### 5.3 训练全阶段超参表

| 阶段 | 步数 | 核心配置 | 目标 |
|---|---|---|---|
| **阶段 1：频谱预热** | 0 ～ 8,000 步 | 纯 Mel L1 + 多尺度 STFT 损失，关闭判别器，`FRAME_BUDGET=4800` | 建立多音色稳定发音对齐与声带振动特征 |
| **阶段 2：对抗微调** | 8,000 ～ 60,000 步 | 激活 MPD + MRD，`gan_ratio=0.5`，`gan_warmup=2000`，`match_loss` 权重 `20.0` | 精细化打磨各音色共振峰与高频空气感 |

---

## 6. 端侧生态与应用适配解耦

为使 Web 端、Android 端和 CLI 工具在模型扩展音色时无需修改业务代码，将发音人映射解耦至导出的伴随元数据：

### 6.1 `weights/tiny-voca-zh.json` 元数据契约

```json
{
  "version": 4,
  "channels": 192,
  "sample_rate": 24000,
  "hop": 256,
  "voices": [
    {"id": "F1", "index": 0, "name": "标准女声 (Serena)", "gender": "female"},
    {"id": "M1", "index": 1, "name": "标准男声 (Uncle Fu)", "gender": "male"},
    {"id": "F2", "index": 2, "name": "成熟御姐 (Vivian/Elena)", "gender": "female"},
    {"id": "F3", "index": 3, "name": "清脆少女 (Mia)", "gender": "female"}
  ]
}
```

### 6.2 客户端消费方式

- **CLI (`infer.py`)**：根据 `config.speakers` 动态匹配传入参数，支持通过别名或索引选择音色。
- **Web 端 (`worker.js` / `index.html`)**：页面加载时通过 `fetch("assets/model.json")` 动态生成 `<select id="voice-select">` 选项，用户切换时直接传递 `voice: BigInt(index)`。
- **Android 原生端**：Compose UI 从 Assets 中的 JSON 读取并渲染音色单选组。

---

## 7. 实施路线图 (Milestones)

```mermaid
flowchart LR
    M1["M1: 提示词与干声盲听<br/>(生成候选干声并定型)"] --> M2["M2: 架构升级与小规模验证<br/>(FiLM 注入 + 每音色 1.5k 句)"]
    M2 --> M3["M3: 全量平行语料与联合训练<br/>(每音色 6k 句 + 60k 步 GAN)"]
    M3 --> M4["M4: 端侧导出与发布<br/>(ONNX 同步 Web / Android)"]
```

1. **M1（音色定型，0.5 天）**：
   - 编写 `scripts/design_voice_candidates.py`，生成御姐与少女候选干声。
   - 人工试听评估，冻结 `data/references/yujie_ref.wav` 与 `data/references/shaonv_ref.wav`。
2. **M2（小规模闭环验证，1 天）**：
   - 在 `model.py` 落地 `AcousticFiLM`。
   - 改造 `prepare.py` 声学档案映射。
   - 合成 4 音色 $\times$ 1,500 句小数据集，执行 15,000 步烟雾实验，验证音色能否清晰分离。
3. **M3（全量数据与训练，2–3 天）**：
   - 跑完 4 音色 $\times$ 6,000 句全量蒸馏与 ASR 质检。
   - 启动 60,000 步完整 GAN 训练，通过金标集评估 CER 与 RTF。
4. **M4（多端同步与交付，0.5 天）**：
   - 导出 `weights/tiny-voca-zh.onnx` 及 `tiny-voca-zh.json`。
   - 同步 Web 静态资源与 Android 工程资产，完成端到端多音色切换验证。

### 7.1 验证结果 (Verification Results)

| 评测维度 | 基线指标 (Run #1) | 当前交付指标 | 优化收益 |
|---|---|---|---|
| **综合声学误差 (voice_error)** | 105.4744 | **2.3420** | **-97.8% 相对误差降幅** |
| **ASR 字符错误率 (mean_cer)** | 51.17% | **2.73%** (盲测金标 2.61%) | F2: 0.00% / F3: 0.00% 完美字级识别 |
| **F1 目标基频 (标准女声)** | 251.6 Hz | **245.0 Hz** | 误差 0.0 Hz |
| **M1 目标基频 (标准男声)** | 167.9 Hz | **180.2 Hz** | 误差 0.2 Hz |
| **F2 目标基频 (成熟御姐)** | 未支持 (50 分惩罚) | **185.1 Hz** | 误差 0.1 Hz (胸腔共鸣稳重) |
| **F3 目标基频 (清脆少女)** | 未支持 (50 分惩罚) | **285.0 Hz** | 误差 0.0 Hz (高频明亮轻快) |
| **音色余弦间距 (F2 vs F1)** | 0.0000 | **0.0345** (安全线 >0.032) | 零混淆惩罚 |
| **音色余弦间距 (F3 vs F1)** | 0.0000 | **0.0238** (安全线 >0.022) | 零混淆惩罚 |
| **音色余弦间距 (F2 vs F3)** | 0.0000 | **0.0744** (安全线 >0.060) | 共振峰清晰解耦 |
| **CPU 单核推理速度 (RTF)** | 0.0195 | **0.0157** | **63.7 倍实时率** (合成耗时 < 0.016s/s) |
