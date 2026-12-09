# ==============================================================================
# tiny-voca-zh: Ultra-lightweight Mandarin Chinese TTS (Apple Silicon / Web / Android)
# ==============================================================================

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

# Python & Tooling Environment
VENV ?= .venv
PYTHON := $(shell if [ -f $(VENV)/bin/python ]; then echo $(VENV)/bin/python; else echo python3; fi)
PIP := $(shell if [ -f $(VENV)/bin/pip ]; then echo $(VENV)/bin/pip; else echo pip3; fi)
PYTEST := $(shell if [ -f $(VENV)/bin/pytest ]; then echo $(VENV)/bin/pytest; else echo pytest; fi)

# Audio & Synthesis Defaults
SNAP ?= data/snapshots/baseline
AUDIO_ROOT ?= data/qwen_synthetic_dataset
RUN_DIR ?= runs/$(notdir $(SNAP))
CHECKPOINT ?= $(shell if [ -f $(RUN_DIR)/checkpoint_latest.pt ]; then echo $(RUN_DIR)/checkpoint_latest.pt; elif [ -f weights/tiny-voca-zh.pt ]; then echo weights/tiny-voca-zh.pt; else echo ""; fi)
VOICES ?= F1,M1,F2,F3
VOICE ?= F1
LIMIT ?=
TEXT ?= 你好！欢迎使用汉语超轻量级语音合成系统。
OUTPUT ?= output.wav
DEVICE ?= $(shell [ "$$(uname -s)" = "Darwin" ] && echo mps || echo cpu)
STEPS ?= 60000
GAN_START ?= 8000
HALF_LIFE ?= 40000
TEACHER_HOLD ?= 8000
TEACHER_RAMP ?= 24000
TEACHER_FINAL ?= 0.1
FRAME_BUDGET ?= 4800
RESUME ?=
EVAL_ARGS ?=
# Colors for terminal output
CYAN := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RED := \033[31m
RESET := \033[0m

.PHONY: help venv install test test-v check \
        speak speak-f1 speak-m1 speak-f2 speak-f3 design-voices \
        eval-golden eval-f1 eval-m1 eval-f2 eval-f3 \
        verify-data verify-overfit verify-ablation smoke-test \
        corpus pipeline-16k pipeline-status \
        train train-bg train-status train-mac train-resume _require-verified-snapshot \
        export-onnx export-web export-android web-serve android-build android-test \
        clean clean-runs

##@ 1. 帮助与环境 (Help & Setup)

help: ## 显示 Makefile 核心命令帮助手册
	@echo ""
	@echo -e "$(CYAN)tiny-voca-zh 工程自动化指令集 (Makefile)$(RESET)"
	@echo "======================================================================"
	@awk 'BEGIN {FS = ":.*##"; printf ""} \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  $(GREEN)%-18s$(RESET) %s\n", $$1, $$2 } \
		/^##@/ { printf "\n$(YELLOW)%s$(RESET)\n", substr($$0, 5) } ' $(MAKEFILE_LIST)
	@echo ""
	@echo -e "常用示例:"
	@echo "  make speak TEXT=\"今天天气真好\" VOICE=F1"
	@echo "  make verify-data       # G0+G1: 数据来源一致性、ASR 底线与对齐体检"
	@echo "  make verify-overfit    # G2: 32条从零过拟合与三档推理链路排查"
	@echo "  make train             # 基于已验证快照从零启动全量训练 (支持 SNAP=... STEPS=...)"
	@echo "  make train-bg          # 后台启动全量训练并写入 $(RUN_DIR)/train.out"
	@echo "  make test              # 运行单元测试套件"
	@echo "  make pipeline-status   # 查看后台 16k 数据流水线进度"
	@echo "======================================================================"

venv: ## 创建 Python 虚拟环境 (.venv)
	@if [ ! -d "$(VENV)" ]; then \
		echo -e "$(CYAN)[SETUP] 创建虚拟环境 $(VENV)...$(RESET)"; \
		python3 -m venv $(VENV); \
	fi
	@echo -e "$(GREEN)[SUCCESS] 虚拟环境已就绪: $(VENV)$(RESET)"

install: venv ## 安装开发依赖（含 editable mode、ONNX、Audio 工具库）
	@echo -e "$(CYAN)[INSTALL] 安装项目依赖与开发扩展...$(RESET)"
	@$(PIP) install --upgrade pip setuptools wheel
	@$(PIP) install -e ".[dev]"
	@echo -e "$(GREEN)[SUCCESS] 项目依赖安装完成$(RESET)"

##@ 2. 试听与评估 (Inference & Evaluation)

speak: ## 自由语音合成 (可用参数: TEXT="...", VOICE=F1|M1|F2|F3, OUTPUT=out.wav)
	@echo -e "$(CYAN)[INFER] 使用模型 $(CHECKPOINT) [$(VOICE)] 合成语音...$(RESET)"
	@$(PYTHON) -m tiny_voca_zh.infer \
		--checkpoint "$(CHECKPOINT)" \
		--voice "$(VOICE)" \
		--text "$(TEXT)" \
		--output "$(OUTPUT)"
	@echo -e "$(GREEN)[SUCCESS] 合成成功 -> $(OUTPUT)$(RESET)"

speak-f1: ## 试听女声 (F1 Serena)
	@$(MAKE) speak VOICE=F1 TEXT="$(TEXT)" OUTPUT="$(OUTPUT)"

speak-m1: ## 试听男声 (M1 Uncle_Fu)
	@$(MAKE) speak VOICE=M1 TEXT="$(TEXT)" OUTPUT="$(OUTPUT)"

speak-f2: ## 试听成熟御姐音 (F2 Vivian)
	@$(MAKE) speak VOICE=F2 TEXT="$(TEXT)" OUTPUT="$(OUTPUT)"

speak-f3: ## 试听清脆少女音 (F3 Mia)
	@$(MAKE) speak VOICE=F3 TEXT="$(TEXT)" OUTPUT="$(OUTPUT)"

design-voices: ## 生成御姐音(F2)与少女音(F3)多参数盲听候选音频并冻结基准干声
	@echo -e "$(CYAN)[DESIGN] 正在批量生成御姐音与少女音声学校验候选样本...$(RESET)"
	@$(PYTHON) scripts/design_voice_candidates.py \
		--checkpoint "$(CHECKPOINT)" \
		--output-dir "data/references/candidates" \
		--voices "F2,F3" \
		--freeze-references "data/references"
	@echo -e "$(GREEN)[SUCCESS] 候选样本生成完毕 -> data/references/candidates/$(RESET)"
eval-golden: ## 运行标准金标测试集评估 (FunASR Paraformer-zh CER 识别率 / RTF 实时率)
	@echo -e "$(CYAN)[EVAL] 正在运行统一中文 ASR (Paraformer-zh) 盲测评估...$(RESET)"
	@$(PYTHON) scripts/evaluate.py \
		--model "$(CHECKPOINT)" \
		--output-dir "runs/eval_golden" $(EVAL_ARGS)
	@echo -e "$(GREEN)[SUCCESS] 评估完成，报告保存在 runs/eval_golden/report.json$(RESET)"

eval-f1: ## 运行标准女声 (F1 Serena) 全量金标集盲测评估
	@$(MAKE) eval-golden EVAL_ARGS="--voice F1 --override-voice"

eval-m1: ## 运行标准男声 (M1 Uncle_Fu) 全量金标集盲测评估
	@$(MAKE) eval-golden EVAL_ARGS="--voice M1 --override-voice"

eval-f2: ## 运行成熟御姐音 (F2 Vivian) 全量金标集盲测评估
	@$(MAKE) eval-golden EVAL_ARGS="--voice F2 --override-voice"

eval-f3: ## 运行清脆少女音 (F3 Mia) 全量金标集盲测评估
	@$(MAKE) eval-golden EVAL_ARGS="--voice F3 --override-voice"
##@ 3. 训练正确性验证门禁 (Verification Gates: G0-G3)

verify-data: ## G0+G1: 冻结快照、无prompt重新筛查、检验数据来源/ASR底线/对齐体检
	@echo -e "$(CYAN)[VERIFY G0+G1] 在快照 $(SNAP) 上运行数据与对齐验证...$(RESET)"
	@mkdir -p "$(SNAP)"
	@if [ ! -f "$(SNAP)/manifest.jsonl" ]; then cp "$(AUDIO_ROOT)/manifest.jsonl" "$(SNAP)/manifest.jsonl"; fi
	@if [ ! -f "$(SNAP)/manifest.screened.jsonl" ] || [ "$${FORCE_RESCREEN:-0}" = "1" ]; then \
		$(PYTHON) scripts/verify_training.py rescreen \
			--manifest "$(SNAP)/manifest.jsonl" \
			--audio-root "$(AUDIO_ROOT)" \
			--output "$(SNAP)"; \
	fi
	@$(PYTHON) -m tiny_voca_zh.prepare \
		--inputs "$(AUDIO_ROOT)/audio" \
		--manifest "$(SNAP)/manifest.screened.jsonl" \
		--output "$(SNAP)/features"
	@$(PYTHON) -m tiny_voca_zh.annotate \
		--features "$(SNAP)/features" \
		--transcripts "$(SNAP)/manifest.screened.jsonl" \
		--output "$(SNAP)/annotations" \
		--split all \
		--strict-qc
	@$(PYTHON) scripts/verify_training.py provenance \
		--manifest "$(SNAP)/manifest.screened.jsonl" \
		--features "$(SNAP)/features" \
		--annotations "$(SNAP)/annotations" \
		--output "$(SNAP)/gate0_provenance.json"
	@$(PYTHON) scripts/verify_training.py asr-floor \
		--annotations "$(SNAP)/annotations/validation.jsonl" \
		--features "$(SNAP)/features" \
		--manifest "$(SNAP)/manifest.screened.jsonl" \
		--output "$(SNAP)/gate0_floor.json"
	@$(PYTHON) scripts/verify_training.py alignment \
		--annotations "$(SNAP)/annotations" \
		--features "$(SNAP)/features" \
		--manifest "$(SNAP)/manifest.screened.jsonl" \
		--listen-dir "$(SNAP)/gate1/listen" \
		--output "$(SNAP)/gate1.json"
	@echo -e "$(GREEN)[SUCCESS] G0+G1 通过！报告位于 $(SNAP)/gate*.json$(RESET)"

verify-overfit: ## G2: 32条均衡样本从零过拟合 (2000步, 无GAN) 并评测 A/B/C 三档推理
	@echo -e "$(CYAN)[VERIFY G2] 抽取 32 条样本并从零训练 2000 步...$(RESET)"
	@$(PYTHON) scripts/verify_training.py make-overfit-subset \
		--train "$(SNAP)/annotations/train.jsonl" \
		--output "$(SNAP)/gate2/train32.jsonl" \
		--count 32
	@rm -rf runs/gate2
	@$(PYTHON) -m tiny_voca_zh.train \
		--train "$(SNAP)/gate2/train32.jsonl" \
		--validation "$(SNAP)/gate2/train32.jsonl" \
		--output "runs/gate2" \
		--device "$(DEVICE)" \
		--steps 2000 \
		--lr 3e-4 \
		--warmup 100 \
		--half-life 100000 \
		--gan-start 999999 \
		--teacher-hold 200 \
		--teacher-ramp 400 \
		--teacher-final 0.1 \
		--frame-budget 4800 \
		--eval-every 500 \
		--save-every 500 \
		--seed 20261116
	@$(PYTHON) scripts/verify_training.py overfit-report \
		--checkpoint "runs/gate2/checkpoint_latest.pt" \
		--manifest "$(SNAP)/gate2/train32.jsonl" \
		--features "$(SNAP)/features" \
		--raw-manifest "$(SNAP)/manifest.screened.jsonl" \
		--train-log "runs/gate2/train_log.jsonl" \
		--asr-floor "$(SNAP)/gate0_floor.json" \
		--output "$(SNAP)/gate2.json"
	@echo -e "$(GREEN)[SUCCESS] G2 通过！报告位于 $(SNAP)/gate2.json$(RESET)"

verify-ablation: ## G3: 干净对齐 vs 脏对齐同文对照实验 (各3000步, 固定未见验证集)
	@echo -e "$(CYAN)[VERIFY G3] 运行干净/脏对齐对照实验 (clean vs dirty)...$(RESET)"
	@$(PYTHON) scripts/verify_training.py make-ablation-splits \
		--clean-annotations "$(SNAP)/annotations" \
		--dirty-annotations "$(SNAP)/annotations_dirty" \
		--output "$(SNAP)/gate3" \
		--count 1000
	@for v in clean dirty; do \
		rm -rf "runs/gate3_$$v"; \
		$(PYTHON) -m tiny_voca_zh.train \
			--train "$(SNAP)/gate3/$$v/train.jsonl" \
			--validation "$(SNAP)/gate3/$$v/validation.jsonl" \
			--output "runs/gate3_$$v" \
			--device "$(DEVICE)" \
			--steps 3000 \
			--lr 2e-4 \
			--warmup 300 \
			--half-life 100000 \
			--gan-start 999999 \
			--teacher-hold 1000 \
			--teacher-ramp 1000 \
			--teacher-final 0.0 \
			--frame-budget 2400 \
			--eval-every 500 \
			--save-every 500 \
			--seed 20261116; \
	done
	@$(PYTHON) scripts/verify_training.py ablation-report \
		--clean-dir "runs/gate3_clean" \
		--dirty-dir "runs/gate3_dirty" \
		--clean-val "$(SNAP)/gate3/clean/validation.jsonl" \
		--dirty-val "$(SNAP)/gate3/dirty/validation.jsonl" \
		--clean-features "$(SNAP)/features" \
		--dirty-features "$(SNAP)/features_dirty" \
		--record-cer \
		--output "$(SNAP)/gate3.json"
	@echo -e "$(GREEN)[SUCCESS] G3 对照实验通过！报告位于 $(SNAP)/gate3.json$(RESET)"

smoke-test: ## 快速测试训练代码通路（10 步合成演示）
	@echo -e "$(CYAN)[SMOKE] 运行快速合成训练 Demo...$(RESET)"
	@$(PYTHON) scripts/quick_train_demo.py
	@echo -e "$(GREEN)[SUCCESS] 冒烟测试通路正常$(RESET)"

##@ 4. 测试与代码质量 (Test & Quality)

test: ## 运行所有单元测试 (pytest)
	@echo -e "$(CYAN)[TEST] 运行单元测试...$(RESET)"
	@$(PYTEST) tests/
	@echo -e "$(GREEN)[SUCCESS] 所有测试通过$(RESET)"

test-v: ## 运行单元测试 (详细输出模式)
	@$(PYTEST) -v -s tests/

check: ## Python 语法静态检查与编译校验
	@echo -e "$(CYAN)[CHECK] 校验 Python 模块语法...$(RESET)"
	@$(PYTHON) -m compileall src/ tests/ scripts/ >/dev/null
	@echo -e "$(GREEN)[SUCCESS] 语法编译检查通过$(RESET)"

##@ 5. 数据流水线与训练 (Data Pipeline & Training)

corpus: ## 构建 16,000 句标准汉语文料
	@echo -e "$(CYAN)[DATA] 生成 16k 中文文本语料...$(RESET)"
	@$(PYTHON) scripts/build_text_zh.py \
		--output "data/corpus_zh_16k.jsonl" \
		--count 16000
	@echo -e "$(GREEN)[SUCCESS] 文料构建完成 -> data/corpus_zh_16k.jsonl$(RESET)"

pipeline-16k: ## 后台启动全量 16k 教师合成与质检流水线 (参数: VOICES=F1,M1,F2,F3 LIMIT=...)
	@echo -e "$(CYAN)[PIPELINE] 后台启动 16k 数据全流程流水线 (VOICES=$(VOICES)$(if $(LIMIT), LIMIT=$(LIMIT),))...$(RESET)"
	@nohup env VOICES="$(VOICES)" LIMIT="$(LIMIT)" ./scripts/run_16k_pipeline.sh > data/pipeline_16k.log 2>&1 & echo "$$!" > data/pipeline_16k.pid
	@echo -e "$(GREEN)[SUCCESS] 流水线已在后台启动 (PID: $$(cat data/pipeline_16k.pid))$(RESET)"
	@echo "实时日志查看: tail -f data/pipeline_16k.log"

pipeline-status: ## 查看后台 16k 数据流水线运行状态与进度
	@if [ -f "data/pipeline_16k.pid" ] && ps -p $$(cat data/pipeline_16k.pid) >/dev/null 2>&1; then \
		echo -e "$(GREEN)[RUNNING] 16k 流水线正在运行中 (PID: $$(cat data/pipeline_16k.pid))$(RESET)"; \
		tail -n 15 data/pipeline_16k.log; \
	else \
		echo -e "$(YELLOW)[IDLE] 暂无正在运行的 16k 流水线进程$(RESET)"; \
		if [ -f "data/pipeline_16k.log" ]; then \
			echo "最近一次日志尾部:"; \
			tail -n 10 data/pipeline_16k.log; \
		fi; \
	fi

_TRAIN_ARGS = --train "$(SNAP)/annotations/train.jsonl" \
	--validation "$(SNAP)/annotations/validation.jsonl" \
	--output "$(RUN_DIR)" \
	--device "$(DEVICE)" \
	--steps "$(STEPS)" \
	--lr 2e-4 \
	--warmup 1000 \
	--half-life "$(HALF_LIFE)" \
	--gan-start "$(GAN_START)" \
	--gan-ratio 0.5 \
	--teacher-hold "$(TEACHER_HOLD)" \
	--teacher-ramp "$(TEACHER_RAMP)" \
	--teacher-final "$(TEACHER_FINAL)" \
	--frame-budget "$(FRAME_BUDGET)" \
	--max-batch 32 \
	--log-every 50 \
	--eval-every 1000 \
	--save-every 5000 \
	--seed 20261116 \
	$(if $(RESUME),--resume "$(RESUME)",)

_require-verified-snapshot:
	@$(PYTHON) -c 'import json, sys; from pathlib import Path; snap = Path("$(SNAP)"); gates = [snap/"gate0_provenance.json", snap/"gate0_floor.json", snap/"gate1.json"]; bad = [str(g) for g in gates if not g.exists() or not json.loads(g.read_text()).get("passed")]; sys.exit(f"[ERROR] 快照未通过 G0+G1 门禁，请先运行 make verify-data SNAP=$(SNAP): {bad}" if bad else 0)'

train: _require-verified-snapshot ## 基于已通过 G0+G1 的干净快照从零启动全量训练 (SNAP=... RUN_DIR=... STEPS=...)
	@mkdir -p "$(RUN_DIR)"
	@echo -e "$(CYAN)[TRAIN] 从零训练 -> $(RUN_DIR) (SNAP=$(SNAP), DEVICE=$(DEVICE), STEPS=$(STEPS), GAN_START=$(GAN_START))$(RESET)"
	@PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 PYTHONUNBUFFERED=1 \
		$(PYTHON) -m tiny_voca_zh.train $(_TRAIN_ARGS)

train-bg: _require-verified-snapshot ## 后台启动干净快照全量训练 (日志 $(RUN_DIR)/train.out)
	@mkdir -p "$(RUN_DIR)"
	@PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 PYTHONUNBUFFERED=1 \
		nohup $(PYTHON) -m tiny_voca_zh.train $(_TRAIN_ARGS) $(if $(RESUME),>>,>) "$(RUN_DIR)/train.out" 2>&1 & echo "$$!" > "$(RUN_DIR)/train.pid"
	@echo -e "$(GREEN)[SUCCESS] 全量训练已在后台启动 (PID: $$(cat "$(RUN_DIR)/train.pid"))$(RESET)"
	@echo "实时日志: tail -f $(RUN_DIR)/train.out"
train-status: ## 查看当前快照训练进程状态与最新日志
	@if [ -f "$(RUN_DIR)/train.pid" ] && ps -p $$(cat "$(RUN_DIR)/train.pid") >/dev/null 2>&1; then \
		echo -e "$(GREEN)[RUNNING] 训练正在运行中 (PID: $$(cat "$(RUN_DIR)/train.pid"), RUN_DIR=$(RUN_DIR))$(RESET)"; \
		tail -n 15 "$(RUN_DIR)/train.out"; \
	else \
		echo -e "$(YELLOW)[IDLE] $(RUN_DIR) 暂无运行中的训练进程$(RESET)"; \
		if [ -f "$(RUN_DIR)/train.out" ]; then \
			echo "最近一次日志尾部:"; \
			tail -n 15 "$(RUN_DIR)/train.out"; \
		fi; \
	fi

train-mac: ## 在 Mac Studio MPS 上启动模型训练调度 (legacy)
	@./scripts/train_mac_studio.sh

train-resume: ## 从已有 Checkpoint 断点继续训练 (RESUME=runs/.../checkpoint_latest.pt)
	@if [ -z "$(RESUME)" ]; then \
		echo -e "$(RED)[ERROR] 请指定权重路径: make train-resume RESUME=runs/baseline/checkpoint_latest.pt$(RESET)"; \
		exit 1; \
	fi
	@$(MAKE) train SNAP="$(SNAP)" RUN_DIR="$(RUN_DIR)" DEVICE="$(DEVICE)" STEPS="$(STEPS)" GAN_START="$(GAN_START)" HALF_LIFE="$(HALF_LIFE)" TEACHER_HOLD="$(TEACHER_HOLD)" TEACHER_RAMP="$(TEACHER_RAMP)" RESUME="$(RESUME)"
##@ 6. 模型导出与多端同步 (Export: ONNX / Web / Android)

export-onnx: ## 导出 PyTorch Checkpoint 为纯静态 ONNX 模型
	@echo -e "$(CYAN)[EXPORT] 正在导出 ONNX 模型至 weights/tiny-voca-zh.onnx...$(RESET)"
	@mkdir -p weights
	@$(PYTHON) -m tiny_voca_zh.export \
		--checkpoint "$(CHECKPOINT)" \
		--output "weights/tiny-voca-zh.onnx"
	@if [ -f "$(CHECKPOINT)" ] && [ "$$(cd $$(dirname "$(CHECKPOINT)") && pwd)/$$(basename "$(CHECKPOINT)")" != "$$(cd weights && pwd)/tiny-voca-zh.pt" ]; then \
		cp "$(CHECKPOINT)" weights/tiny-voca-zh.pt 2>/dev/null || true; \
	fi
	@cp weights/tiny-voca-zh.onnx weights/tiny_voca_zh.onnx 2>/dev/null || true
	@cp weights/tiny-voca-zh.json weights/tiny_voca_zh.json 2>/dev/null || true
	@echo -e "$(GREEN)[SUCCESS] ONNX 导出成功: weights/tiny-voca-zh.onnx$(RESET)"

export-web: export-onnx ## 导出 ONNX 模型并同步资产到 web/public/assets
	@echo -e "$(CYAN)[SYNC] 同步模型和前端词典到 web/public/assets...$(RESET)"
	@mkdir -p web/public/assets
	@cp weights/tiny-voca-zh.onnx web/public/assets/model.onnx
	@cp weights/tiny-voca-zh.onnx web/public/assets/tiny-voca-zh.onnx
	@cp weights/tiny-voca-zh.json web/public/assets/config.json
	@echo -e "$(GREEN)[SUCCESS] Web 资产同步完成$(RESET)"
export-android: export-web ## 同步模型和词典资产到 Android 工程 assets
	@echo -e "$(CYAN)[SYNC] 同步资产到 Android app/src/main/assets...$(RESET)"
	@bash android/copy_assets.sh
	@echo -e "$(GREEN)[SUCCESS] Android 资产同步完成$(RESET)"

web-serve: ## 启动本地轻量 Web 服务器试听网页端 TTS (端口: 8080)
	@echo -e "$(CYAN)[WEB] 启动静态资源服务器 http://localhost:8080/ (Ctrl+C 退出)...$(RESET)"
	@$(PYTHON) -m http.server 8080 --directory web/public

android-build: ## 编译 Android 项目 Debug APK
	@echo -e "$(CYAN)[ANDROID] 编译 Android Debug 安装包...$(RESET)"
	@cd android && ./gradlew assembleDebug
	@echo -e "$(GREEN)[SUCCESS] APK 编译完成 -> android/app/build/outputs/apk/debug/app-debug.apk$(RESET)"
android-test: ## 运行 Android 平台单元测试 (Kotlin/JUnit)
	@echo -e "$(CYAN)[ANDROID] 运行 Android 平台单元测试...$(RESET)"
	@cd android && ./gradlew testDebugUnitTest
	@echo -e "$(GREEN)[SUCCESS] Android 单元测试全部通过$(RESET)"

##@ 7. 清理维护 (Clean)

clean: ## 清理 Python 字节码、pytest 缓存与临时音频
	@echo -e "$(CYAN)[CLEAN] 清理编译与测试缓存...$(RESET)"
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .coverage htmlcov
	@rm -f output.wav runs/test_*.wav runs/fast_verify/test_*.wav weights/demo_checkpoint.pt
	@echo -e "$(GREEN)[SUCCESS] 清理完成$(RESET)"

clean-runs: ## 清理 runs 训练临时目录 (保留 checkpoint_best 与 weights)
	@echo -e "$(YELLOW)[CLEAN] 清理 runs/ 目录临时样本...$(RESET)"
	@rm -rf runs/smoke_verify runs/fast_verify runs/eval_golden
	@echo -e "$(GREEN)[SUCCESS] 训练临时记录清理完成$(RESET)"
