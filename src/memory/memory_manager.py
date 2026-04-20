"""
长期记忆模块：基于向量数据库的记忆存储与检索
"""
import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field

from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma


@dataclass
class MemoryEntry:
    """记忆条目"""
    content: str
    memory_type: str  # "conversation" | "fact" | "task" | "preference"
    metadata: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 1.0  # 重要性评分


class VectorMemory:
    """
    向量记忆：使用 ChromaDB 实现长期记忆存储与语义检索
    """

    def __init__(
        self,
        persist_dir: str = "data/memory",
        embedding_model: str = "text-embedding-ada-002",
    ):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self._collection_name = "agent_memory"

        # 懒加载
        self._vectorstore: Optional[Chroma] = None

    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
                collection_name=self._collection_name,
            )
        return self._vectorstore

    def add(
        self,
        content: str,
        memory_type: str = "conversation",
        metadata: Dict = None,
        importance: float = 1.0,
    ):
        """添加记忆"""
        entry = MemoryEntry(
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            importance=importance,
        )
        meta = {
            **entry.metadata,
            "memory_type": memory_type,
            "importance": importance,
            "timestamp": entry.timestamp.isoformat(),
        }
        self.vectorstore.add_texts(
            texts=[content],
            metadatas=[meta],
            ids=[f"{memory_type}_{entry.timestamp.timestamp()}"]
        )
        self.vectorstore.persist()

    def search(
        self,
        query: str,
        top_k: int = 5,
        memory_type: str = None,
        min_importance: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """语义检索记忆"""
        results = self.vectorstore.similarity_search_with_score(
            query, k=top_k * 2
        )

        filtered = []
        for doc, score in results:
            meta = doc.metadata
            if memory_type and meta.get("memory_type") != memory_type:
                continue
            if meta.get("importance", 1.0) < min_importance:
                continue
            filtered.append({
                "content": doc.page_content,
                "metadata": meta,
                "relevance": float(score),
            })
            if len(filtered) >= top_k:
                break

        return filtered

    def recall(self, query: str, top_k: int = 3) -> str:
        """检索相关记忆并格式化为字符串"""
        results = self.search(query, top_k=top_k)
        if not results:
            return ""

        lines = ["【相关记忆】"]
        for r in results:
            lines.append(f"- {r['content']} (相关性: {1-r['relevance']:.2f})")
        return "\n".join(lines)

    def add_conversation(self, role: str, content: str, task: str = ""):
        """快捷方法：添加对话记忆"""
        self.add(
            content=f"[{role.upper()}] {content}",
            memory_type="conversation",
            metadata={"task": task},
        )

    def clear(self):
        """清空所有记忆"""
        self._vectorstore = None
        import shutil
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)


class MemoryManager:
    """
    统一记忆管理器

    整合向量记忆 + 摘要记忆 + 会话窗口记忆
    """

    def __init__(self, vector_memory: VectorMemory = None, max_window: int = 20):
        self.vector = vector_memory or VectorMemory()
        self.max_window = max_window
        self.conversation_window: List[Dict] = []
        self.summary = ""

    def add_turn(self, role: str, content: str, task: str = ""):
        """添加一轮对话"""
        self.conversation_window.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })
        self.vector.add_conversation(role, content, task)

        # 窗口裁剪
        if len(self.conversation_window) > self.max_window:
            old = self.conversation_window.pop(0)
            # 持久化到向量存储
            self.vector.add(
                content=f"[历史] {old['role']}: {old['content']}",
                memory_type="conversation",
                importance=0.5,
            )

    def get_context(self, query: str = "", max_turns: int = 10) -> str:
        """获取检索增强的上下文"""
        parts = []

        # 最近对话窗口
        recent = self.conversation_window[-max_turns:]
        if recent:
            conv_text = "\n".join(
                f"{t['role']}: {t['content']}" for t in recent
            )
            parts.append(f"【当前对话】\n{conv_text}")

        # 相关记忆
        if query:
            recall = self.vector.recall(query, top_k=3)
            if recall:
                parts.append(recall)

        return "\n\n".join(parts)
