from __future__ import annotations

import json
from typing import Any, Dict, List

import requests
import streamlit as st

CHAT_API_BASE = "http://127.0.0.1:8000/api/v1"
RANKING_API_BASE = "http://127.0.0.1:8010/api/v1"

st.set_page_config(page_title="bot聊天助手", page_icon="👴", layout="wide")
st.title("👴 枢纽专家 Bot 聊天助手")
st.caption("面向政策问答与业务解释的聊天页。默认调用 8000 端口大模型接口；业务计算仍建议走 8010 端口标准 API。")


def safe_post(url: str, **kwargs) -> Dict[str, Any]:
    response = requests.post(url, timeout=300, **kwargs)
    try:
        return {"status_code": response.status_code, "body": response.json()}
    except Exception:
        return {"status_code": response.status_code, "body": {"raw": response.text}}


with st.sidebar:
    st.header("⚙️ 对话设置")
    use_rag = st.toggle("开启 RAG 检索", value=True)
    temperature = st.slider("temperature", 0.0, 1.0, 0.4, 0.1)
    max_tokens = st.slider("max_tokens", 256, 4096, 1500, 128)
    mode = st.radio("调用模式", ["chat 多轮对话", "generate 单轮生成"], index=0)
    st.divider()
    st.caption(f"LLM Chat API: {CHAT_API_BASE}/chat")
    st.caption(f"LLM Generate API: {CHAT_API_BASE}/generate")
    st.caption(f"业务 API: {RANKING_API_BASE}")

st.info(
    "如果你要问‘某个枢纽为什么排第一/DEA 怎么解释’，优先让前端先调用 8010 端口业务接口拿结构化结果，再把结果贴进这里做语言润色。"
)

if "bot_messages" not in st.session_state:
    st.session_state.bot_messages = [
        {
            "role": "assistant",
            "content": "您好，我是国家物流枢纽专家助手。您可以问我政策标准、评价逻辑、DEA解释，或让我把结构化结果改写成正式汇报口径。",
        }
    ]

for message in st.session_state.bot_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("例如：为什么 DEA 适合做效率分析而不适合直接替代综合排名？")
if prompt:
    st.session_state.bot_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在思考..."):
            try:
                if mode == "chat 多轮对话":
                    payload = {
                        "messages": st.session_state.bot_messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "use_rag": use_rag,
                    }
                    result = safe_post(f"{CHAT_API_BASE}/chat", json=payload)
                    body = result["body"]
                    reply = body.get("response") or body.get("message") or json.dumps(body, ensure_ascii=False)
                else:
                    payload = {
                        "prompt": prompt,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "use_rag": use_rag,
                    }
                    result = safe_post(f"{CHAT_API_BASE}/generate", json=payload)
                    body = result["body"]
                    reply = body.get("response") or body.get("message") or json.dumps(body, ensure_ascii=False)

                st.markdown(reply)
                st.session_state.bot_messages.append({"role": "assistant", "content": reply})
            except Exception as exc:
                st.error(f"调用失败：{exc}")

with st.expander("给前端/业务同事的使用建议"):
    st.markdown(
        """
1. **事实计算走业务 API**：排名、DEA、单枢纽诊断、报告生成，都先调用 `8010/api/v1/*`。
2. **语言润色走模型 API**：把结构化结果拼进 prompt，再调用 `8000/api/v1/chat` 或 `generate`。
3. **不要让大模型直接算分**：模型负责解释，不负责替代正式评价引擎。
4. **联调顺序建议**：health → ranking → analyze/report → chat 润色。
        """
    )
