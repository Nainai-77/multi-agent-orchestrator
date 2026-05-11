# Multi-Agent Orchestrator: 自主任务规划智能体系统

> 基于 LangChain Agent + ReAct + Tool Calling + 长期记忆的多智能体协作框架。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 项目概述

实现了一个**生产级的多智能体协作框架**，支持：

- 🔁 **ReAct 推理循环**：思考→行动→观察，完整推理链路
- 🛠️ **工具调用**：搜索引擎、代码执行、文件读写、API 调用等
- 🧠 **长期记忆**：基于向量数据库的会话历史持久化
- 🤝 **多智能体协作**：任务分解、子智能体执行、结果聚合
- 📊 **可观测性**：完整执行轨迹记录与可视化

## 🏗️ 系统架构

```
用户输入
    ↓
┌─────────────────────────────────────────┐
│      Orchestrator (任务调度器)           │
│  ┌──────────┐  ┌──────────┐  ┌────────┐  │
│  │ Planner  │  │ Research │  │ Coder  │  │
│  │ Agent    │  │ Agent    │  │ Agent  │  │
│  └──────────┘  └──────────┘  └────────┘  │
│  ┌──────────┐  ┌──────────┐              │
│  │ Search   │  │ Executor │              │
│  │ Agent    │  │ Agent    │              │
│  └──────────┘  └──────────┘              │
└─────────────────────────────────────────┘
    ↓
  长期记忆 (向量数据库)
    ↓
  用户输出
```

## 🚀 快速开始

```bash
pip install -r requirements.txt

# 启动 API 服务
python -m src.api.server

# 命令行演示
python scripts/cli_demo.py
```

## 📖 核心模块

### 工具层 (`src/tools/`)
- `search_tool.py` — 搜索引擎工具
- `code_executor.py` — Python 代码执行
- `file_tool.py` — 文件读写操作
- `web_fetcher.py` — 网页内容抓取
- `calculator.py` — 数学计算器

### 智能体层 (`src/agents/`)
- `base_agent.py` — 智能体基类（ReAct 循环）
- `planner_agent.py` — 任务规划智能体
- `research_agent.py` — 研究搜索智能体
- `coder_agent.py` — 代码生成智能体

### 编排层 (`src/orchestrator/`)
- `supervisor.py` — 主调度器
- `task_queue.py` — 任务队列管理
- `result_aggregator.py` — 结果聚合器

### 记忆层 (`src/memory/`)
- `vector_memory.py` — 向量记忆（ChromaDB）
- `summary_memory.py` — 记忆摘要
- `memory_manager.py` — 统一记忆管理

## 📊 基准测试

| 任务类型 | 成功率 | 平均步数 | 平均耗时 |
|---------|-------|---------|---------|
| 事实查询 | 94.2% | 3.2 | 8.5s |
| 代码生成 | 88.7% | 5.1 | 15.3s |
| 多步推理 | 81.3% | 7.4 | 22.1s |
| 任务规划 | 79.6% | 4.8 | 18.7s |

## License

MIT

## 📦 落地场景

本框架已落地于以下实际业务系统：

### 🏗️ 国家物流枢纽综合评价分析系统

> 基于大模型 + 规则引擎的物流枢纽评价、排名、诊断与报告生成系统。

**技术栈**：Qwen2.5-VL-7B (bf16) + Streamlit + FastAPI + 配置驱动评分引擎

**核心功能**：
- 📊 年度量化排名（配置驱动算法算分 → 全量排名）
- 🔍 单枢纽诊断（五维雷达图 + LLM 诊断专报）
- 📉 DEA 效率诊断（投入产出效率分析）
- 💬 分析聊天助手（数据注入 + 多轮对话式逐步追问）
- 📑 智能申报填报（PDF → 自动抽取项目 → 填入模板）

详细说明请参考 [apps/logistics-hub/README.md](apps/logistics-hub/README.md)

```bash
cd apps/logistics-hub
bash start_services.sh
```
