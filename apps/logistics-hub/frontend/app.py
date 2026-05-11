from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="国家物流枢纽综合管理系统", page_icon="🏢", layout="wide")

st.title("🏢 国家物流枢纽综合管理系统")
st.caption("统一前端入口页：用于说明页面分工、接口边界、启动方式与联调顺序。")

st.info("建议先打开 **🏠 项目总览与演示导航** 页面，再按‘排名页 → DEA页 → 聊天页’顺序演示。")

st.markdown(
    """
本项目当前已经形成 **业务 API + 可选 LLM API + Streamlit 前端页面** 的联调结构。

### 推荐页面入口
- **🏠 项目总览与演示导航**：说明项目定位、演示顺序、方法边界、服务状态。
- **📊 年度量化排名**：上传年度评价数据，调用标准业务 API，返回排名、诊断与报告。
- **📉 DEA效率诊断中心**：独立展示 DEA 抽取、效率测算、前沿分析、冗余/短缺诊断。
- **🧠 评分方法与Agent说明**：解释“综合排名怎么来、DEA是什么、大模型怎么参与”。
- **👴 bot聊天助手**：做政策问答、汇报口径润色、结构化结果改写。
- **📑 智能申报填报**：保留原型能力，用于 PDF→Word 填报场景。
- **🗄️ 政策知识库**：保留 RAG 原型能力。

请优先把这个系统理解为：
**先通过业务 API 产生可信结构化结果，再按需调用大模型做语言增强。**
    """
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("🔌 服务分工")
    st.markdown(
        """
- **8010 端口：业务 API**
  - `/api/v1/health`
  - `/api/v1/ranking/calculate`
  - `/api/v1/dea/extract`
  - `/api/v1/dea/calculate`
  - `/api/v1/hub/analyze`
  - `/api/v1/report/generate`

- **8000 端口：LLM / RAG API**
  - `/api/v1/generate`
  - `/api/v1/chat`
  - `/api/v1/build_kb`（如当前后端实现支持）
        """
    )

with col2:
    st.subheader("🧭 联调顺序")
    st.markdown(
        """
1. 启动 `8010` 业务 API
2. 校验 `/api/v1/health`
3. 走通 ranking / analyze / report 主链路
4. 启动 `8000` 模型服务（如果需要聊天/RAG）
5. 再接入聊天页做解释、润色和问答
        """
    )

st.divider()

st.subheader("🚀 启动命令")
st.code(
    """cd /root/autodl-tmp/Agent
conda run -n agent uvicorn scripts.backend.project_api:app --host 0.0.0.0 --port 8010

# 可选：模型服务
conda run -n agent python scripts/backend/api_server.py

# 前端
conda run -n agent streamlit run scripts/frontend/app.py --server.port 8501 --server.address 0.0.0.0
""",
    language="bash",
)

st.subheader("✅ 当前建议")
st.info(
    "前端和其他部门联调时，优先对接 8010 端口业务 API；不要直接让大模型承担正式评分与 DEA 计算。"
)

st.subheader("📚 相关文档")
st.markdown(
    """
- `docs/API_SPEC.md`
- `docs/DEA_UI_API_GUIDE.md`
- `docs/UI_LLM_INTEGRATION_GUIDE.md`
- `docs/DEPLOYMENT.md`
- `docs/SYSTEM_DESIGN.md`
- `docs/PROJECT_FINAL_LANDING_PLAN.md`
- `docs/VERIFICATION.md`
- `docs/PROJECT_DELIVERY_PLAN.md`
- `docs/ACCEPTANCE_CHECKLIST.md`
    """
)
