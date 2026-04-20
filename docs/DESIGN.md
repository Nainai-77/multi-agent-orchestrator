# Multi-Agent Orchestrator 设计文档

## ReAct 循环原理

ReAct = **Re**asoning + **Act**ing

```
用户任务
   ↓
LLM 推理（Thought）→ 选择工具（Action）→ 工具执行 → 观察结果（Observation）
   ↓（循环）
LLM 判断是否完成 → finish
```

**关键机制：**
- 每次 LLM 调用都附带历史执行步骤（最近5步）
- 工具描述统一注册到 ToolRegistry，供 LLM 理解何时调用
- 最大步数限制（默认15步）防止无限循环

## 工具注册机制

```python
ToolRegistry.register(CalculatorTool())  # 自动注册
ToolRegistry.get("calculator")           # 按名获取
```

## 记忆系统

```
对话窗口（最近20轮）
   ↓ 溢出时持久化
向量记忆（ChromaDB，长期）
   ↓ 语义检索
增强上下文
```

## Supervisor 调度模式

LLM 自主规划模式：Supervisor 不预定义任务分解，而是让 LLM 自己决定调用哪些工具、多轮执行，适合开放式任务。
