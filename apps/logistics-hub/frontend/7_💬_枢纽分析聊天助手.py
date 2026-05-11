"""
💬 枢纽数据分析聊天助手
============================================
新建文件，不覆盖任何已有内容。
对话式逐步分析物流枢纽数据，支持追问。

启动：
  cd /root/autodl-tmp/Agent/scripts
  streamlit run frontend/7_💬_枢纽分析聊天助手.py --server.port 8503
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

# ── 路径 ──────────────────────────────────────────────────────
ROOT = "/root/autodl-tmp/Agent"
SCRIPTS = os.path.join(ROOT, "scripts")
for p in [ROOT, SCRIPTS]:
    if p not in sys.path:
        sys.path.insert(0, p)

from core.ranking_service import calculate_ranking

# ── 常量 ──────────────────────────────────────────────────────
CHAT_API = "http://127.0.0.1:8000/api/v1"
RANKING_API = "http://127.0.0.1:8010/api/v1"

# ── 页面 ──────────────────────────────────────────────────────
st.set_page_config(page_title="💬 枢纽分析聊天助手", page_icon="💬", layout="wide")
st.title("💬 国家物流枢纽数据分析聊天助手")
st.caption("上传数据 → 灌入上下文 → 逐步追问 → 深入分析")


# ── 工具函数 ──────────────────────────────────────────────────

def safe_post(url: str, **kwargs) -> Dict[str, Any]:
    try:
        r = requests.post(url, timeout=300, **kwargs)
        return {"status_code": r.status_code, "body": r.json()}
    except Exception as e:
        return {"status_code": 0, "body": {"error": str(e)}}


@st.cache_data(show_spinner=False)
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    import io
    raw = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw), header=None)
    return pd.read_excel(io.BytesIO(raw), header=None)


def build_data_context(df_sorted: pd.DataFrame, hub_col: str) -> str:
    """将排名结果转为文本上下文，注入对话"""
    lines = ["以下是2023年度全国物流枢纽综合评价数据，共{}家。维度满分：基建20、运行30、辐射20、集聚20、贡献10。\n".format(len(df_sorted))]
    for idx, row in df_sorted.iterrows():
        rank = int(idx + 1)
        name = str(row[hub_col])
        total = float(row.get("总分", 0))
        infra = float(row.get("S_基建", 0))
        oper = float(row.get("S_运行", 0))
        net = float(row.get("S_辐射", 0))
        agg = float(row.get("S_集聚", 0))
        cont = float(row.get("S_贡献", 0))
        lines.append(
            f"第{rank}名: {name} (总分:{total:.2f} | 基建:{infra:.2f} | 运行:{oper:.2f} | 辐射:{net:.2f} | 集聚:{agg:.2f} | 贡献:{cont:.2f})"
        )
    return "\n".join(lines)


def call_chat(messages: List[Dict], temperature: float = 0.3, max_tokens: int = 2000) -> str:
    payload = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    result = safe_post(f"{CHAT_API}/chat", json=payload)
    body = result["body"]
    return body.get("response") or body.get("message") or json.dumps(body, ensure_ascii=False)


# ── 侧边栏 ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 设置")
    temperature = st.slider("temperature", 0.0, 1.0, 0.3, 0.1)
    max_tokens = st.slider("max_tokens", 512, 4096, 2000, 128)
    st.divider()

    st.header("📁 数据上传")
    uploaded = st.file_uploader("上传全国汇总台账 (Excel/CSV)", type=["xlsx", "xls", "csv"])

    # 加载数据到上下文
    data_context = ""
    if uploaded is not None:
        try:
            df_raw = load_uploaded_file(uploaded)
            df_sorted, hub_col, meta = calculate_ranking(df_raw)
            data_context = build_data_context(df_sorted, hub_col)
            st.success(f"✅ 已加载 {len(df_sorted)} 家枢纽数据")
            hub_names = df_sorted[hub_col].tolist()
        except Exception as e:
            st.error(f"加载失败：{e}")
            hub_names = []
    else:
        hub_names = []

    st.divider()

    # 快捷提问按钮
    st.header("⚡ 快捷提问")
    st.caption("点击按钮直接发送")

    quick_questions = []
    if hub_names:
        quick_questions = [
            "请输出完整排名表格",
            "分析大连和营口的核心优势",
            "排名后50%的枢纽有什么共同短板？",
            "兰州为什么集聚分20.0满分但总分不是最高？",
            "后50%的枢纽应该从哪些方面提升？",
        ]
        # 为每个枢纽添加快捷问题
        top_hub = hub_names[0]
        quick_questions.append(f"帮我深入分析{top_hub}")

    for q in quick_questions:
        if st.button(q, key=f"q_{q[:20]}", use_container_width=True):
            st.session_state["_quick_question"] = q

    st.divider()
    st.caption(f"Chat API: {CHAT_API}/chat")


# ── 检查 API ──────────────────────────────────────────────────
try:
    health_r = requests.get(f"{CHAT_API}/health", timeout=10)
    if health_r.status_code == 200:
        st.success(f"✅ 模型服务已就绪 | {health_r.json().get('provider', '')}")
    else:
        st.error("❌ 模型服务不可用")
except Exception:
    st.error("❌ 模型服务不可用，请先启动 api_server.py")


# ── 对话状态初始化 ─────────────────────────────────────────────
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# 系统消息（不显示在 UI 中，但发给模型）
system_msg = (
    "你是一位国家物流枢纽评价分析专家。你的任务是基于用户提供的真实评价数据，"
    "回答关于物流枢纽排名、维度得分、优势短板、改进策略等分析问题。"
    "每次回答都要引用具体数据（分值），不要空泛地用'表现突出''有待提升'等模糊表述。"
    "回答用 Markdown 格式。"
)


# ── 数据注入提示 ──────────────────────────────────────────────
if not data_context:
    st.warning("👆 请先在左侧上传数据文件，否则模型没有数据可分析。")


# ── 展示对话历史 ──────────────────────────────────────────────
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── 处理输入 ──────────────────────────────────────────────────
# 优先使用快捷提问，其次用用户输入
user_input = None
if st.session_state.get("_quick_question"):
    user_input = st.session_state.pop("_quick_question")
else:
    user_input = st.chat_input("例如：帮我分析大连港口型枢纽的短板")


if user_input:
    # 显示用户消息
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 构造发给模型的完整消息列表
    # 第一轮：注入数据上下文
    full_messages = [{"role": "system", "content": system_msg}]

    if data_context and len(st.session_state.chat_messages) == 1:
        # 第一轮对话，注入数据
        full_messages.append({"role": "user", "content": data_context + "\n\n" + user_input})
    else:
        # 后续轮次，正常拼接历史
        for m in st.session_state.chat_messages:
            full_messages.append({"role": m["role"], "content": m["content"]})

    with st.chat_message("assistant"):
        with st.spinner("正在分析..."):
            try:
                reply = call_chat(full_messages, temperature=temperature, max_tokens=max_tokens)
                st.markdown(reply)
                st.session_state.chat_messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"调用失败：{e}")

# ── 清空按钮 ──────────────────────────────────────────────────
if st.session_state.chat_messages:
    with st.sidebar:
        if st.button("🗑️ 清空对话", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()
