# 里程碑变更总结（commit `8a44bb2`）：杂音消除与声学/训练/推理链路优化

- **文档定位**：历史里程碑发布说明（对应早期去噪专项修复，后续多音色与 16k 管线演进见 [multi_voice_design.md](multi_voice_design.md)）
- **对应提交**：`8a44bb2` (`feat(audio): optimize pause alignment, energy extraction, and dynamic GAN balancing`)
- **演进基线**：基于 `19faa63`（step 40000 ONNX 发布）及前置基频/声码器修复（`7ed39e8`、`6794236`）
- **核心成果**：系统定位并解决了早期合成语音中存在的**高频杂音、破音削波、沙哑/嘶嘶声与能量/停顿失真**问题。

---

## 1. 杂音根因与解决对照表

`tiny-voca-zh` 采用约 25.8k 参数的可微物理 **Source-Filter（源-滤波器）声码器**，声学激励直接由连续 $F_0$ 谐波脉冲与白噪声合成，对基频错误、清浊音误判、能量尺度和 GAN 梯度冲击容错率极低。本版本从**特征提取、强制对齐、对抗训练、浏览器端推理**四个环节逐一消除了杂音来源：

| 听感/缺陷现象 | 旧版本根因 | 本版本修复方案 | 涉及文件 |
|---|---|---|---|
| **浏览器端爆音、咔哒声、硬削波** | Python 推理端有 `limit_peak`，但 Web Worker 直接把 ONNX 原始输出送入 Web Audio API，瞬时幅值 $> 1.0$ 时直接削波 | 在 `worker.js` 中实现 `limitPeak(samples, peak = 0.99)` 并在每句合成后限幅；添加静态资源版本参数防止加载旧缓存 | `web/public/worker.js`<br>`web/public/index.html` |
| **电音、金属杂音、GAN 阶段发炸** | 1) Generator 步骤误用 Critic 更新前的 `real_critics` 与更新后的 `fake_critics_gen` 算 Feature Matching；<br>2) FM 权重过小（`2.0`）无法锚定谐波；<br>3) 固定 `gan_ratio=0.7` 导致判别器梯度突变压垮频谱重构损失 | 1) 冻结 Critic 参数并在**同一更新后权重**下重算 `real_critics_gen`；<br>2) FM 权重提升至 `20.0`；<br>3) 引入基于输出波形梯度范数的**自适应 GAN 缩放** `gan_scale` + `2000` 步线性预热 | `src/tiny_voca_zh/train.py`<br>`Makefile` |
| **浊音沙哑、嘶嘶声、男声劈叉/变调** | 1) 男声低频段（~55 Hz）使用 `1024` 点短窗分辨率不足；<br>2) `librosa.pyin` 偶发浊音漏检（脉冲误切白噪声）与半频/倍频锁死；<br>3) 中值滤波跨过未发声填充值 `ref_hz` 污染边界 | 1) 男声 `pyin_frame_length` 扩至 `2048`，音域扩展为男声 `55–320 Hz` / 女声 `100–420 Hz`；<br>2) 新增向量化归一化 FFT 自相关救援（半频消歧 + 浊音补回 + 异常跳变纠偏）；<br>3) 仅在有效浊音帧内做 3 点中值滤波 | `src/tiny_voca_zh/prepare.py` |
| **音量发闷、动态失真、响度发毛** | 帧能量采用未归一化 STFT 幅度谱均方根，正常语音 $\log E \approx +1.0$，与 `Config(energy_mean=-4.0, energy_scale=2.0)` 严重错位，归一化后超过 `+2.5 ~ +3.0` 被截断饱和 | 改为中心对齐于 `i * hop` 的 **Hann 加窗时域波形 RMS**，正常语音 $\log(\text{RMS}) \approx -2.0$，归一化后稳健落在 `[-2, +2]`；同步下调 `energy_gate` 适配真实量纲 | `src/tiny_voca_zh/prepare.py`<br>`tests/test_asr_and_verify.py` |
| **吞尾音、长停顿挤压污染下一字** | 1) 静音门限仅取 `p30_energy`，紧凑语句误切轻声尾音；<br>2) 对齐阶段硬限标点停顿 $\le 36$ 帧，真实长停顿被截断并挤压到下一字音素上；<br>3) 推理端标点上限仅 `20` 帧（~0.21s） | 1) 静音门限改为 `min(p30_energy, p95_energy - 2.4)`；<br>2) 训练对齐放宽至 `min(120, total_frames // 3)`；<br>3) 推理与 ONNX 导出 `max_punct_frames` 放宽至 `80` 帧（~0.85s） | `src/tiny_voca_zh/align.py`<br>`src/tiny_voca_zh/model.py`<br>`src/tiny_voca_zh/export.py`<br>`tests/test_align.py` |

---

## 2. 核心改动详解

### 2.1 对抗训练动态梯度范数平衡 (`src/tiny_voca_zh/train.py`)

此前进入 GAN 阶段后，生成器容易被多周期/多分辨率判别器（MPD/MRD）拉偏，出现金属感与底噪。本次重构了 Generator 更新步骤：

1. **同一权重基准评估**：更新 Critic 后，先冻结 `critics` 参数梯度（`requires_grad_(False)`），在 `torch.no_grad()` 下用更新后的权重重新前向计算 `real_critics_gen = critics(real_crops)`，消除 Feature Matching 中真假特征图版本错位的问题。
2. **强化谐波锚定（Feature Matching）**：判别器特征匹配损失 `match_loss` 在约 35 层上取均值，数值量级约 `0.05`；将其系数由 `2.0` 提升至 `20.0`：
   ```python
   gan_term = adv_loss + 20.0 * match_loss
   ```
   使特征匹配与对抗项保持约 `2:1` 的有效贡献比例，牢牢锚定人声谐波与共振峰。
3. **自适应梯度范数缩放 + GAN Warmup**：针对合成波形 `aux["wave"]` 分别求取频谱重构梯度与 GAN 梯度，按目标比例动态缩放，并在线性预热期内（`--gan-warmup 2000`）平滑引入：
   ```python
   gan_ramp = min(1.0, (step - args.gan_start + 1) / max(args.gan_warmup, 1))
   target_ratio = args.gan_ratio * gan_ramp
   grad_rec = torch.autograd.grad(aux["reconstruction"], aux["wave"], retain_graph=True)[0]
   grad_gan = torch.autograd.grad(gan_term, aux["wave"], retain_graph=True)[0]
   gan_scale = (target_ratio * grad_rec.norm() / grad_gan.norm().clamp_min(1e-6)).clamp(0.0, 10.0).detach()
   gen_loss = loss + gan_scale * gan_term
   ```
   同时在训练日志中新增 `gan_scale` 监控指标。

---

### 2.2 波形 RMS 能量特征尺度修正 (`src/tiny_voca_zh/prepare.py`)

`Config` 中定义的能量归一化常量为 `energy_mean = -4.0`、`energy_scale = 2.0`（对应时域 RMS 尺度）。旧实现误对未归一化的 STFT 幅度谱 `mag` 取均方根，导致数值整体偏高约 `+3.0` 个对数单位，特征归一化后频繁撞顶截断。

- **新实现**：对波形两侧对称填充 `n_fft // 2`，按步长 `hop` 切帧并施加 `window ** 2` 归一化加权计算每帧时域 RMS，再取 `log(clamp_min(1e-5))`。
- **效果验证**：振幅为 `0.2` 的 220 Hz 正弦波（RMS ≈ `0.1414`）提取的 $\log E \approx -1.96$，归一化后约 `+1.02`（不再接近 `3.0` 截断线）。
- **能量门限同步**：`energy_gate` 从 `max(-6.0, p95 - 3.8)` 调整为 `max(-7.5, p95 - 4.2)`，与新的 RMS 对数量纲一致。

---

### 2.3 F0 基频追踪与清浊音救援 (`src/tiny_voca_zh/prepare.py`)

针对源-滤波声码器对基频跳变和浊音丢帧的高敏感性，本次在 `librosa.pyin` 基础上引入了**向量化归一化 FFT 自相关救援管线**：

- **说话人自适应窗长与音域**：
  - 男声（`M*`）：`pyin_frame_length = 2048`、`f0_min = 55.0 Hz`、`f0_max = 320.0 Hz`、`ref_hz = 160.0 Hz`。
  - 女声（`F*`）：`pyin_frame_length = n_fft (1024)`、`f0_min = 100.0 Hz`、`f0_max = 420.0 Hz`、`ref_hz = 220.0 Hz`。
- **半频/次谐波消歧**：若 `half_lag = peak_lag // 2` 处的归一化自相关值满足 `half_val >= 0.92 * peak_val` 且 `half_val > 0.50`，优先取高一倍频的基频，防止锁死在 2 倍周期次谐波。
- **浊音漏检补回**：将强周期性帧（`peak_val > 0.48`）纳入浊音判定：
  ```python
  voiced_bool = ((vf > 0.5) | (vp > 0.15) | (peak_val > 0.48)) & energy_gate
  ```
- **异常跳变纠偏与干净滤波**：当 `pyin` 输出 `NaN`，或在强周期帧（`peak_val > 0.50`）下其对应自相关 $< 0.75 \times \text{peak\_val}$ 或与自相关基频偏差超过 `0.45` 个八度时，回退至 `f0_ac_clean`；最后**仅对 `voiced_bool` 内部帧**执行 `kernel_size=3` 中值滤波。

---

### 2.4 Web 端防爆音限幅与静态资源防缓存 (`web/public/`)

- **`web/public/worker.js`**：
  - 新增 `limitPeak(samples, peak = 0.99)`，当单句合成波形绝对值峰值超过 `0.99` 时整体等比缩放至 `0.99`，与 `src/tiny_voca_zh/infer.py:limit_peak` 保持完全一致，根除浏览器播放超幅削波爆音。
  - 模型请求改为 `fetch("assets/model.onnx?v=" + modelVer)`（优先取 `config.step`），避免更新权重后浏览器命中旧缓存。
- **`web/public/index.html`**：
  - Worker 加载路径更新为 `new Worker("worker.js?v=40001")`，确保用户端及时获取限幅修复。

---

### 2.5 静音底噪门限与标点停顿对齐 (`align.py`, `model.py`, `export.py`)

- **自适应静音谷门限 (`src/tiny_voca_zh/align.py`)**：
  - 由 `valley_thr = p30_energy` 改为 `valley_thr = min(p30_energy, p95_energy - 2.4)`，避免语速紧凑、静音占比低的句子把轻柔尾音误判为静音。
- **标点停顿上限放宽**：
  - 训练对齐（`align.py`）：`max_pause` 从 `min(36, total_frames // 4)` 放宽至 `min(120, total_frames // 3)`，完整承接真实长停顿，不再把溢出停顿强行塞进下一字音素。
  - 推理与 ONNX 导出（`model.py:TinyVocaZh.predict_durations`、`TinyVocaZh.synthesize`、`export.py:Exportable.forward`）：默认 `max_punct_frames` 由 `20` 帧（~0.21 秒）放宽至 `80` 帧（~0.85 秒）。

---

### 2.6 训练超参配方与构建同步 (`Makefile`, `src/tiny_voca_zh/train.py`)

| 参数 | 旧默认值 (`Makefile` / `train.py`) | 新默认值 (`Makefile` / `train.py`) | 调整目的 |
|---|---|---|---|
| `STEPS` | `40000` | `60000` | 延长对抗精调阶段，充分收敛谐波细节 |
| `GAN_START` | `6000` / `8000` | `8000` | 确保频谱预热更充分后再开启判别器 |
| `--gan-ratio` | `0.7` | `0.5` | 配合梯度范数平衡，降低过拟合与高频噪点风险 |
| `--gan-warmup` | 无（突变接入） | `2000` | 平滑爬坡引入 GAN，消除介入瞬间震荡 |
| `HALF_LIFE` | `30000` | `40000` | 匹配 `60k` 训练步数的学习率衰减节奏 |
| `TEACHER_HOLD` / `TEACHER_RAMP` | `4000` / `16000` | `8000` / `24000` | 更平稳地从 Teacher Forcing 过渡至自由预测 |
| `TEACHER_FINAL` | `0.0` | `0.1` | 末尾保留 10% 真实韵律引导，提升长句稳定性 |
| `FRAME_BUDGET` | `2400` / `1200` | `4800` | 增大单步有效帧数，稳定梯度估计与训练吞吐 |

此外，`Makefile` 的 `export-onnx` 目标现在会在导出时自动将指定的 `$(CHECKPOINT)` 同步拷贝到 `weights/tiny-voca-zh.pt`（源路径不同时），减少权重文件版本不一致的风险。

---

## 3. 测试覆盖与质量门禁

本次同步新增两项针对性回归测试，覆盖核心修复点：

- `tests/test_align.py::test_align_audio_durations_preserves_long_comma_pause`：构造含 60 帧真实逗号停顿谷的音频，断言逗号停顿时长 $\ge 55$ 帧，不再被错误截断至 36 帧。
- `tests/test_asr_and_verify.py::test_extract_features_waveform_rms_energy_scale`：验证 220 Hz 标准幅度正弦波提取的帧能量中位数落在 `(-2.2, -1.7)`，且按 `Config` 归一化后的最大值 `< 2.0`，不发生截断。

验证结果：
- `make check`：全仓库 Python 语法编译检查通过。
- `make test`：**40 passed**（全部单元测试通过）。

---

## 4. 升级与复现注意事项

1. **Web 端即时生效**：更新 `web/public/index.html` 与 `web/public/worker.js` 后，峰值限幅与防缓存即刻生效，可直接消除浏览器端播放爆音。
2. **重新训练/微调必须重抽特征**：由于 `prepare.py` 修正了能量量纲（从 STFT 幅度切换为时域加窗 RMS）并增强了 F0/清浊音提取，且 `align.py` 调整了静音门限与长停顿上限，**请勿将旧特征缓存与新代码混用**。完整重训前需重新运行特征提取、对齐及 G0+G1 数据门禁：
   ```bash
   make verify-data SNAP=data/snapshots/baseline
   make train
   ```
