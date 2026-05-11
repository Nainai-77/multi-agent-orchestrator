# /root/autodl-tmp/Agent/scripts/frontend/3_🗄️_政策知识库.py
import streamlit as st
import requests
import io

API_BASE = "http://127.0.0.1:8000/api/v1"

st.set_page_config(page_title="RAG 政策知识库", page_icon="🗄️", layout="wide")

st.title("🗄️ 发改委政策记忆库与专家问答")
st.markdown("通过向量检索增强 (RAG)，让模型拥有阅读海量长篇政策和方案的能力。")

# === 左侧：上传记忆 ===
with st.sidebar:
    st.header("🧠 注入新记忆")
    st.info("支持上传国家物流枢纽建设方案、评定标准等 PDF，系统会自动将其存入永久向量库。")
    kb_file = st.file_uploader("上传 PDF", type=["pdf"])
    
    if st.button("🔌 融合进知识库", use_container_width=True) and kb_file:
        with st.spinner("正在提取特征并写入磁盘记忆..."):
            try:
                files = {'file': (kb_file.name, kb_file.getvalue(), kb_file.type)}
                res = requests.post(f"{API_BASE}/build_kb", files=files).json()
                if res.get("status") == "success":
                    st.success(res.get("message"))
                else:
                    st.error(res.get("message"))
            except Exception as e:
                st.error(f"后端未启动或上传失败: {e}")
                
    st.divider()
    st.caption("开关检索功能：如果关闭，助手将仅依靠自身的预训练常识回答。")
    use_rag = st.toggle("🟢 开启 RAG 检索", value=True)

# === 右侧：多轮智能对话 ===
st.subheader("💬 枢纽规划专家 Bot")

# 将对话记录存放在 session_state 中（仅前端暂存，刷新页面会清空）
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "您好！我是您的国家物流枢纽综合决策助手。我已加载了 Qwen2.5-14B 的大脑和您的专属知识库。请提问。"}
    ]

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("例：2025版评价标准中，对‘多式联运’有哪些要求？"):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在检索本地知识库并思考中..."):
            try:
                # 过滤并构建给后端的 messages 数组
                payload = {
                    "messages": st.session_state.chat_history,
                    "temperature": 0.6,
                    "use_rag": use_rag
                }
                res = requests.post(f"{API_BASE}/chat", json=payload).json()
                response_text = res.get("response", "接口返回异常。")
                st.markdown(response_text)
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})
            except Exception as e:
                st.error(f"调用失败，请检查后端是否在 8000 端口运行: {e}")