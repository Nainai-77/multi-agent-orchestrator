"""
基础工具接口与注册表
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Type
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    output: Any
    error: str = ""
    metadata: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "output": str(self.output)[:500],
            "error": self.error,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class BaseTool(ABC):
    """工具基类"""

    name: str = ""           # 工具唯一名称
    description: str = ""    # 工具描述（供 LLM 理解何时调用）
    parameters: Dict = {}   # 参数 schema（JSON Schema 格式）

    @abstractmethod
    def run(self, **kwargs) -> ToolResult:
        """执行工具逻辑"""
        pass

    def __repr__(self) -> str:
        return f"<Tool: {self.name}>"


class ToolRegistry:
    """全局工具注册表"""

    _tools: Dict[str, BaseTool] = {}

    @classmethod
    def register(cls, tool: BaseTool):
        if not tool.name:
            raise ValueError(f"Tool must have a name, got {type(tool).__name__}")
        cls._tools[tool.name] = tool
        print(f"  🔧 注册工具: {tool.name}")

    @classmethod
    def get(cls, name: str) -> BaseTool:
        if name not in cls._tools:
            raise KeyError(f"Tool '{name}' not found. Available: {list(cls._tools.keys())}")
        return cls._tools[name]

    @classmethod
    def list_tools(cls) -> List[Dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in cls._tools.values()
        ]

    @classmethod
    def clear(cls):
        cls._tools.clear()


def tool(name: str, description: str, parameters: Dict = None):
    """装饰器：快速注册工具"""
    def decorator(cls: Type[BaseTool]):
        cls.name = name
        cls.description = description
        cls.parameters = parameters or {}
        ToolRegistry.register(cls())
        return cls
    return decorator
