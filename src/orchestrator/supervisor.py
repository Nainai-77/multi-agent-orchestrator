"""
Orchestrator Supervisor：多智能体协作调度器
"""
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from ..agents.base_agent import BaseAgent, ResearchAgent
from ..memory.memory_manager import MemoryManager


@dataclass
class Task:
    """任务描述"""
    id: str
    description: str
    assigned_agent: str = ""
    status: str = "pending"  # pending | running | done | failed
    result: Any = None


SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个多智能体任务调度器。

你有以下专业智能体可用：
- planner：任务规划智能体，将复杂任务分解为步骤
- researcher：研究搜索智能体，搜索和综合信息
- python_executor：代码执行智能体，运行 Python 代码
- calculator：计算器，执行数学运算
- search：网络搜索
- web_fetch：网页内容抓取
- file_read / file_write：文件读写

你的职责：
1. 分析用户请求，确定需要的智能体和工具
2. 制定执行计划（分解为子任务）
3. 协调各智能体依次或并行执行
4. 聚合结果，给出最终回答

当前会话上下文：
{context}

用户请求：{task}
"""),
    ("human", "请制定执行计划并完成此任务。"),
])


class Supervisor:
    """
    多智能体调度器

    接收用户请求 → LLM 规划 → 协调子智能体 → 聚合结果
    """

    def __init__(
        self,
        llm_model: str = "gpt-4",
        enable_memory: bool = True,
    ):
        self.llm = ChatOpenAI(model=llm_model, temperature=0.1)
        self.prompt = SUPERVISOR_PROMPT
        self.memory = MemoryManager() if enable_memory else None

        # 子智能体注册表
        self.agents: Dict[str, BaseAgent] = {
            "planner": ResearchAgent(name="planner"),
            "researcher": ResearchAgent(name="researcher"),
        }

    def execute(self, task: str, verbose: bool = True) -> Dict[str, Any]:
        """
        执行用户任务

        支持两种模式：
        1. LLM 自主规划模式（推荐）：LLM 决定调用哪些工具
        2. 显式子任务模式：传入预分解的子任务列表
        """
        # 1. 添加到记忆
        if self.memory:
            self.memory.add_turn("user", task, task)

        # 2. 构建上下文
        context = ""
        if self.memory:
            context = self.memory.get_context(query=task)

        # 3. LLM 自主规划执行
        if verbose:
            print(f"\n{'='*60}")
            print(f"🎯 任务: {task}")
            print(f"{'='*60}")

        result = self._llm_orchestrate(task, context, verbose=verbose)

        # 4. 记录结果到记忆
        if self.memory:
            self.memory.add_turn("assistant", result["answer"], task)

        return result

    def _llm_orchestrate(
        self, task: str, context: str, verbose: bool = False
    ) -> Dict[str, Any]:
        """
        LLM 自主规划模式

        LLM 直接决定调用哪些工具，逐步执行并给出最终答案。
        不需要预定义的子任务分解。
        """
        from ..tools.base import ToolRegistry
        from ..tools.builtin_tools import (
            CalculatorTool, SearchTool, CodeExecutorTool,
            WebFetcherTool, FileReadTool, FileWriteTool
        )

        # 确保工具已注册
        if not ToolRegistry.list_tools():
            CalculatorTool()
            SearchTool()
            CodeExecutorTool()
            WebFetcherTool()
            FileReadTool()
            FileWriteTool()

        tool_descs = "\n".join(
            f"- {t['name']}: {t['description']}\n  参数: {t.get('parameters', {})}"
            for t in ToolRegistry.list_tools()
        )

        # 构造多轮对话，逐步执行
        messages = [
            ("system", f"""你是一个智能助手。使用 ReAct 模式解决用户问题。

可用工具：
{tool_descs}

规则：
- 每次回复包含：thought（思考）、action（工具名）、action_input（参数）
- 用 JSON 格式返回
- 完成任务后 action="finish"，action_input={{"answer": "你的最终回答"}}
- 优先使用工具获取准确信息，不要凭空编造

当前任务：{task}

{'相关记忆：' + context if context else ''}
"""),
            ("human", "开始执行"),
        ]

        steps = []
        max_rounds = 15

        for round_i in range(max_rounds):
            response = self.llm.invoke(messages)
            content = response.content
            messages.append(("assistant", content))

            if verbose:
                print(f"\n[Round {round_i+1}]")
                print(f"  LLM: {content[:200]}...")

            # 解析 LLM 输出
            try:
                import json
                json_match = re.search(r'\{[\s\S]*?\}', content)
                if json_match:
                    parsed = json.loads(json_match.group())
                else:
                    continue

                action = parsed.get("action", "")
                action_input = parsed.get("action_input", {})

                if action == "finish":
                    answer = action_input.get("answer", "")
                    if verbose:
                        print(f"\n✅ 最终答案: {answer[:200]}...")
                    return {
                        "answer": answer,
                        "steps": steps,
                        "success": True,
                    }

                if action in [t["name"] for t in ToolRegistry.list_tools()]:
                    tool = ToolRegistry.get(action)
                    result = tool.run(**action_input)
                    observation = (
                        f"[OK] {result.output}"
                        if result.success
                        else f"[ERROR] {result.error}"
                    )
                    messages.append(("user", f"Observation: {observation}"))
                    steps.append({
                        "action": action,
                        "input": action_input,
                        "observation": observation,
                    })
                    if verbose:
                        print(f"  → {observation[:100]}...")
                else:
                    messages.append(("user", f"[ERROR] Unknown tool: {action}"))
            except Exception as e:
                messages.append(("user", f"[PARSE ERROR] {e}"))
                if verbose:
                    print(f"  ⚠️ 解析错误: {e}")

        return {
            "answer": "任务执行超时，未能完成。",
            "steps": steps,
            "success": False,
        }

    def batch_execute(self, tasks: List[str]) -> List[Dict[str, Any]]:
        """批量执行任务"""
        return [self.execute(t, verbose=False) for t in tasks]
