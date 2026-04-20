"""内置工具集"""
import re
import math
import json
import os
import subprocess
from typing import Any
from .base import BaseTool, ToolResult, ToolRegistry


@ToolRegistry.register
class CalculatorTool(BaseTool):
    """数学计算器工具"""

    name = "calculator"
    description = "执行数学计算。输入 Python 数学表达式，返回计算结果。"
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学表达式，如 '2**10 + sqrt(16)'"
            }
        },
        "required": ["expression"]
    }

    def run(self, expression: str) -> ToolResult:
        try:
            # 安全：仅允许数学运算
            allowed_names = {
                "abs": abs, "round": round, "min": min, "max": max,
                "pow": pow, "len": len, "sum": sum, "sorted": sorted,
                "math": math, "log": math.log, "log10": math.log10,
                "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
                "pi": math.pi, "e": math.e,
            }
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return ToolResult(success=True, output=result)
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))


@ToolRegistry.register
class SearchTool(BaseTool):
    """网络搜索工具（模拟）"""

    name = "search"
    description = "搜索互联网获取最新信息。输入搜索查询，返回搜索结果摘要。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索查询词"},
            "top_k": {"type": "integer", "default": 5, "description": "返回结果数量"}
        },
        "required": ["query"]
    }

    def run(self, query: str, top_k: int = 5) -> ToolResult:
        # 实际项目中接入 Google/Tavily/SerpAPI
        return ToolResult(
            success=True,
            output=f"[搜索结果] 关于「{query}」的相关信息（模拟）。"
                   f"在真实环境中，这里会返回实际的搜索结果列表。",
            metadata={"query": query, "top_k": top_k, "source": "mock"}
        )


@ToolRegistry.register
class CodeExecutorTool(BaseTool):
    """Python 代码执行工具"""

    name = "python_executor"
    description = "执行 Python 代码并返回输出结果。适用于数据分析、算法验证等任务。"
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "待执行的 Python 代码"},
            "timeout": {"type": "integer", "default": 30, "description": "超时秒数"}
        },
        "required": ["code"]
    }

    def run(self, code: str, timeout: int = 30) -> ToolResult:
        try:
            import io, sys, traceback
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()

            result = eval(code, {"__builtins__": {}}, {})
            stdout = sys.stdout.getvalue()
            stderr = sys.stderr.getvalue()

            sys.stdout = old_stdout
            sys.stderr = old_stderr

            output = stdout if stdout else (str(result) if result is not None else "代码执行完成（无输出）")
            return ToolResult(success=True, output=output, metadata={"execution_time": "simulated"})
        except SyntaxError as e:
            return ToolResult(success=False, output="", error=f"语法错误: {e}")
        except Exception as e:
            return ToolResult(success=False, output="", error=f"执行错误: {e}")


@ToolRegistry.register
class WebFetcherTool(BaseTool):
    """网页内容抓取工具"""

    name = "web_fetch"
    description = "抓取指定 URL 的页面内容，返回可读的文本摘要。"
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "目标网页 URL"},
            "max_chars": {"type": "integer", "default": 2000, "description": "最大字符数"}
        },
        "required": ["url"]
    }

    def run(self, url: str, max_chars: int = 2000) -> ToolResult:
        try:
            import urllib.request
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                content = resp.read().decode("utf-8", errors="ignore")
                # 简单清洗 HTML
                clean = re.sub(r'<[^>]+>', '', content)
                clean = re.sub(r'\s+', ' ', clean).strip()
                return ToolResult(
                    success=True,
                    output=clean[:max_chars] + ("..." if len(clean) > max_chars else ""),
                    metadata={"url": url, "length": len(clean)}
                )
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))


@ToolRegistry.register
class FileReadTool(BaseTool):
    """文件读取工具"""

    name = "file_read"
    description = "读取指定路径的文件内容。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径"},
            "max_lines": {"type": "integer", "default": 100, "description": "最大行数"}
        },
        "required": ["path"]
    }

    def run(self, path: str, max_lines: int = 100) -> ToolResult:
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = [f.readline() for _ in range(max_lines)]
                content = "".join(lines)
            return ToolResult(success=True, output=content, metadata={"path": path})
        except FileNotFoundError:
            return ToolResult(success=False, output=None, error=f"文件不存在: {path}")
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))


@ToolRegistry.register
class FileWriteTool(BaseTool):
    """文件写入工具"""

    name = "file_write"
    description = "向指定路径写入文本内容，自动创建父目录。"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径"},
            "content": {"type": "string", "description": "文件内容"}
        },
        "required": ["path", "content"]
    }

    def run(self, path: str, content: str) -> ToolResult:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return ToolResult(success=True, output=f"已写入 {len(content)} 字符到 {path}")
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))
