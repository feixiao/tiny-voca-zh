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
CHECKPOINT ?= weights/tiny-voca-zh.pt
VOICE ?= F1
TEXT ?= 你好！欢迎使用汉语超轻量级语音合成系统。
OUTPUT ?= output.wav
DEVICE ?= $(shell [ "$$(uname -s)" = "Darwin" ] && echo mps || echo cpu)

# Colors for terminal output
CYAN := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RED := \033[31m
RESET := \033[0m

.PHONY: help venv install test test-v check \
        speak speak-f1 speak-m1 eval-golden \
        verify-fast smoke-test \
        corpus pipeline-16k pipeline-status \
        features annotate train-mac train-resume \
        export-onnx export-web export-android web-serve android-build \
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
	@echo "  make verify-fast       # 3分钟极速闭环微调并试听"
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

speak: ## 自由语音合成 (可用参数: TEXT="...", VOICE=F1|M1, OUTPUT=out.wav)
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

eval-golden: ## 运行标准金标测试集评估 (CER 识别率 / RTF 实时率)
	@echo -e "$(CYAN)[EVAL] 正在运行 Faster-Whisper ASR 盲测评估...$(RESET)"
	@$(PYTHON) scripts/evaluate.py \
		--model "$(CHECKPOINT)" \
		--output-dir "runs/eval_golden"
	@echo -e "$(GREEN)[SUCCESS] 评估完成，报告保存在 runs/eval_golden/report.json$(RESET)"

##@ 3. 极速验证闭环 (Fast Verification)

verify-fast: ## 3分钟极速闭环验证（基于成熟权重微调 1000 步，快速消除杂音并试听）
	@echo -e "$(CYAN)[VERIFY] 启动 1000 步极速 Warm-Start 微调 (Apple Silicon MPS)...$(RESET)"
	@mkdir -p runs/fast_verify
	@$(PYTHON) -m tiny_voca_zh.train \
		--train "data/annotations/train.jsonl" \
		--validation "data/annotations/validation.jsonl" \
		--output "runs/fast_verify" \
		--device "$(DEVICE)" \
		--steps 1000 \
		--lr 1e-4 \
		--warmup 50 \
		--half-life 10000 \
		--gan-start 100 \
		--teacher-hold 100 \
		--teacher-ramp 500 \
		--teacher-final 0.0 \
		--frame-budget 2400 \
		--save-every 500 \
		--resume "$(CHECKPOINT)" \
		--fine-tune
	@echo -e "$(CYAN)[INFER] 正在生成微调验证试听音频...$(RESET)"
	@$(PYTHON) -m tiny_voca_zh.infer \
		--checkpoint "runs/fast_verify/checkpoint_latest.pt" \
		--voice "F1" \
		--text "你好！这是极速验证工作流合成的语音，声音清晰自然。" \
		--output "runs/fast_verify/test_fast_f1.wav"
	@echo -e "$(GREEN)[SUCCESS] 极速验证完成！试听文件: runs/fast_verify/test_fast_f1.wav$(RESET)"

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

pipeline-16k: ## 后台启动全量 16k 教师合成与质检流水线
	@echo -e "$(CYAN)[PIPELINE] 后台启动 16k 数据全流程流水线...$(RESET)"
	@nohup ./scripts/run_16k_pipeline.sh > data/pipeline_16k.log 2>&1 & echo "$$!" > data/pipeline_16k.pid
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

train-mac: ## 在 Mac Studio MPS 上启动模型训练调度
	@./scripts/train_mac_studio.sh

train-resume: ## 从已有 Checkpoint 断点继续训练 (RESUME=runs/.../checkpoint_latest.pt)
	@if [ -z "$(RESUME)" ]; then \
		echo -e "$(RED)[ERROR] 请指定权重路径: make train-resume RESUME=runs/.../checkpoint_latest.pt$(RESET)"; \
		exit 1; \
	fi
	@./scripts/train_mac_studio.sh --resume "$(RESUME)"

##@ 6. 模型导出与多端同步 (Export: ONNX / Web / Android)

export-onnx: ## 导出 PyTorch Checkpoint 为纯静态 ONNX 模型
	@echo -e "$(CYAN)[EXPORT] 正在导出 ONNX 模型至 weights/tiny_voca_zh.onnx...$(RESET)"
	@mkdir -p weights
	@$(PYTHON) -m tiny_voca_zh.export \
		--checkpoint "$(CHECKPOINT)" \
		--output "weights/tiny_voca_zh.onnx"
	@echo -e "$(GREEN)[SUCCESS] ONNX 导出成功: weights/tiny_voca_zh.onnx$(RESET)"

export-web: export-onnx ## 导出 ONNX 模型并同步资产到 web/public/assets
	@echo -e "$(CYAN)[SYNC] 同步模型和前端词典到 web/public/assets...$(RESET)"
	@mkdir -p web/public/assets
	@cp weights/tiny_voca_zh.onnx web/public/assets/model.onnx
	@cp weights/tiny_voca_zh.onnx web/public/assets/tiny-voca-zh.onnx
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

##@ 7. 清理维护 (Clean)

clean: ## 清理 Python 字节码、pytest 缓存与临时音频
	@echo -e "$(CYAN)[CLEAN] 清理编译与测试缓存...$(RESET)"
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .coverage htmlcov
	@rm -f output.wav runs/test_*.wav runs/fast_verify/test_*.wav
	@echo -e "$(GREEN)[SUCCESS] 清理完成$(RESET)"

clean-runs: ## 清理 runs 训练临时目录 (保留 checkpoint_best 与 weights)
	@echo -e "$(YELLOW)[CLEAN] 清理 runs/ 目录临时样本...$(RESET)"
	@rm -rf runs/smoke_verify runs/fast_verify runs/eval_golden
	@echo -e "$(GREEN)[SUCCESS] 训练临时记录清理完成$(RESET)"
