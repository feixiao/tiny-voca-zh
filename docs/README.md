# tiny-voca-zh 文档中心

本目录收录 `tiny-voca-zh` 的模型架构、多音色方案、知识蒸馏训练手册及历史演进记录。

## 文档导航

### 架构与设计
| 文档 | 内容摘要 | 适用读者 |
|---|---|---|
| [模型与数据架构 (`model.md`)](model.md) | 4.54M 主干与 25.8k 物理源-滤波器声码器架构、参数分布、80 符号汉语前端、4 音色声学参数与静态 ONNX 导出契约 | 架构师、二次开发者 |
| [多音色方案 (`multi_voice_design.md`)](multi_voice_design.md) | `F1/M1/F2/F3` 单模型多音色已落地实现（`timbre_tilt` 倒谱倾斜解耦、说话人声学档案、元数据契约、基准指标）与未来 6–8 槽位扩展预案 | 声学与多音色开发者 |

### 训练与复现
| 文档 | 内容摘要 | 适用读者 |
|---|---|---|
| [训练方案与复现手册 (`training_recipe.md`)](training_recipe.md) | 标准命令流参考：语料生成 → Qwen3-TTS 蒸馏与 ASR 筛查 → 特征提取与强制对齐 → G0–G3 验证门禁 → 两阶段 GAN 训练 → 多端导出 | 需要快速复现训练的开发者 |
| [Mac Studio 实战指南 (`mac_studio_training_guide.md`)](mac_studio_training_guide.md) | Apple Silicon Mac Studio（MPS / 统一内存）环境配置、原理解读、16k 后台流水线与排错 FAQ | 首次在 Mac 上从零训练的开发者 |

### 演进与里程碑记录
| 文档 | 内容摘要 | 适用读者 |
|---|---|---|
| [语音质量改进工程方案 (`speech_quality_improvement_plan.md`)](speech_quality_improvement_plan.md) | 从早期 414 条样本基线到 4 音色、强制对齐、验证门禁与 16k 蒸馏的阶段化路线图与当前进度 | 关注项目演进与验收标准的开发者 |
| [杂音消除里程碑总结 (`noise_fix_release_notes.md`)](noise_fix_release_notes.md) | Commit `8a44bb2` 专项修复记录：动态 GAN 梯度平衡、自相关 F0 救援、RMS 能量量纲校准、长停顿对齐与 Web 限幅防爆音 | 排查声学杂音或回溯修复原因的开发者 |

## 快速入口

- 项目总览与快速上手：见根目录 [README.md](../README.md)
- 自动化指令集：运行 `make help` 或查看 [Makefile](../Makefile)
- 开发者规范与模块索引：见 [AGENTS.md](../AGENTS.md)
