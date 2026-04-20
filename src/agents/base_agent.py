"""
BaseAgent：ReAct 推理循环智能体基类
"""
import re
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from ..tools.base import ToolRegistry, ToolResult


class AgentState(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    ERROR = "error"


@dataclass
class Step:
    """智能体执行步骤"""
    step_num: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: str = ""
    state: AgentState = AgentState.THINKING
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        return {
            "step": self.step_num,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "state": self.state.value,
            "timestamp": self.timestamp.isoformat(),
        }


# ---------- LLM 输出格式 ----------
class ActOutput(BaseModel):
    thought: str
    action: str
    action_input: Dict[str, Any]


REACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个智能助手，使用 ReAct 模式（Reasoning + Acting）解决问题。

可用工具：
{tool_descriptions}

执行规则：
1. 先思考（thought）：分析当前情况和已有信息
2. 选择工具（action）：从可用工具中选择最合适的一个
3. 观察结果（observation）：分析工具返回结果，决定下一步

当任务完成或有足够信息回答用户时，使用 action: finish 返回最终答案。
每次只执行一个动作。

当前任务：{task}
{history}
"""),
    ("human", "开始执行。"),
])


class BaseAgent(ABC):
    """
    智能体基类

    实现标准的 ReAct 推理循环：
    Thought → Action → Observation → ...
    """

    name: str = "base_agent"
    description: str = "基础智能体"

    def __init__(
        self,
        llm_model: str = "gpt-4",
        temperature: float = 0.0,
        max_steps: int = 15,
        tools: List[str] = None,
    ):
        self.max_steps = max_steps
        self.llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self.parser = PydanticOutputParser(pydantic_object=ActOutput)
        self.prompt = REACT_PROMPT.partial(
            tool_descriptions=self._get_tool_descriptions(),
        )
        self.history: List[Step] = []

    def _get_tool_descriptions(self) -> str:
        tools = ToolRegistry.list_tools()
        return "\n".join(
            f"- {t['name']}: {t['description']}"
            for t in tools
        )

    def _get_history_text(self) -> str:
        if not self.history:
            return "（暂无历史步骤）"
        lines = []
        for s in self.history[-5:]:  # 最近5步
            lines.append(f"[Step {s.step_num}] {s.thought}")
            if s.observation:
                lines.append(f"  → {s.observation}")
        return "\n".join(lines)

    def run(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        执行任务

        Returns:
            {"answer": str, "steps": List[Step], "success": bool}
        """
        self.history = []
        context = context or {}
        step_num = 0
        final_answer = ""

        print(f"\n🤖 [{self.name}] 开始执行任务: {task[:50]}...")

        for step_num in range(1, self.max_steps + 1):
            # 1. LLM 决定下一步动作
            try:
                raw_output = self.llm.invoke(
                    self.prompt.format(
                        task=task,
                        history=self._get_history_text(),
                    )
                )
                content = raw_output.content

                # 提取 JSON（支持带或不带 markdown 块）
                json_match = re.search(
                    r"\{[\s\S]*?\}" if "{" in content else r"\{[\s\S]*",
                    content
                )
                if json_match:
                    import json
                    parsed = json.loads(json_match.group())
                else:
                    # 降级：解析文本格式
                    parsed = self._parse_text_output(content)

                act = ActOutput(**parsed)
            except Exception as e:
                act = ActOutput(
                    thought=f"解析 LLM 输出失败: {e}",
                    action="finish",
                    action_input={"answer": "抱歉，智能体遇到了问题。"}
                )

            thought = act.thought
            action = act.action
            action_input = act.action_input

            print(f"  Step {step_num}: {action} — {thought[:60]}...")

            # 2. 执行动作
            observation = ""
            if action == "finish":
                final_answer = action_input.get("answer", "")
                print(f"  ✅ 任务完成: {final_answer[:100]}...")
                break

            if action in [t["name"] for t in ToolRegistry.list_tools()]:
                tool = ToolRegistry.get(action)
                result = tool.run(**action_input)
                observation = (
                    f"[SUCCESS] {result.output}"
                    if result.success
                    else f"[ERROR] {result.error}"
                )
            else:
                observation = f"[ERROR] 未知工具: {action}"

            # 3. 记录步骤
            step = Step(
                step_num=step_num,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
                state=AgentState.FINISHED if action == "finish" else AgentState.ACTING,
            )
            self.history.append(step)

        else:
            final_answer = "任务未在最大步数内完成。"

        return {
            "answer": final_answer,
            "steps": [s.to_dict() for s in self.history],
            "success": step_num < self.max_steps,
            "steps_count": len(self.history),
        }

    def _parse_text_output(self, content: str) -> Dict:
        """降级解析：从纯文本格式中提取 action"""
        if "finish" in content.lower() or "完成" in content:
            return {"thought": content, "action": "finish", "action_input": {"answer": content}}
        return {"thought": content, "action": "calculator", "action_input": {"expression": "0"}}


class PlannerAgent(BaseAgent):
    """任务规划智能体：负责将复杂任务分解为子任务"""

    name = "planner"
    description = "将复杂任务拆解为可执行的子任务步骤"

    def plan(self, task: str) -> List[Dict[str, str]]:
        """返回子任务列表"""
        result = self.run(task)
        # 简单解析：返回 answer 中的任务列表
        return [{"task": task, "subtask": result["answer"]}]


class ResearchAgent(BaseAgent):
    """研究搜索智能体：搜索和综合信息"""

    name = "researcher"
    description = "搜索网络并综合相关信息"
