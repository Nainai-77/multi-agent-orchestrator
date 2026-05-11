from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import requests
import streamlit as st

RANKING_API_BASE = "http://127.0.0.1:8010/api/v1"
LLM_API_BASE = "http://127.0.0.1:8000/api/v1"

st.set_page_config(page_title="项目总览与演示导航", page_icon="🏠", layout="wide")
st.title("🏠 国家物流枢纽智能评价与诊断平台")
st.caption("项目总览 / 方法说明 / 演示顺序 / 联调入口")


def get_health(url: str) -> Dict[str, Any]:
    try:
        resp = requests.get(url, timeout=10)
        body = resp.json()
        return {"ok": resp.status_code == 200, "status_code": resp.status_code, "body": body}
    except Exception as exc:
        return {"ok": False, "status_code": None, "body": {"error": str(exc)}}


def get_ranking_snapshot() -> Dict[str, Any]:
    sample_path = "/root/autodl-tmp/Agent/data/2023年枢纽年度评价数据汇总表（含2021-2023年数据） - 副本.xlsx"
    try:
        with open(sample_path, "rb") as f:
            resp = requests.post(
                f"{RANKING_API_BASE}/ranking/calculate",
                files={"file": (sample_path.split("/")[-1], f, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
                data={"year": "2023"},
                timeout=60,
            )
        body = resp.json()
        if resp.status_code != 200:
            return {"ok": False, "body": body}
        return {"ok": True, "body": body}
    except Exception as exc:
        return {"ok": False, "body": {"error": str(exc)}}


ranking_health = get_health(f"{RANKING_API_BASE}/health")
llm_health = get_health(f"{LLM_API_BASE}/health")
ranking_snapshot = get_ranking_snapshot() if ranking_health["ok"] else {"ok": False, "body": {}}

st.markdown(
    """
本项目当前不是单一聊天机器人，也不是单一报表工具，而是一个由 **业务评价引擎 + DEA效率分析 + 本地大模型解释层** 组成的综合平台。

### 平台定位
- **业务评价系统**：负责综合排名、结构化诊断、报告生成
- **DEA效率诊断系统**：负责投入产出效率测算、前沿分析、冗余/短缺识别
- **Agent智能解释层**：负责对结构化结果进行解释、问答、汇报口径生成

### 一句话理解
> **8010 算事实，8000 说事实，前端把事实和解释组织成可展示页面。**
"""
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("业务API(8010)", "已就绪" if ranking_health["ok"] else "未就绪")
k2.metric("模型API(8000)", "已就绪" if llm_health["ok"] else "未就绪")
k3.metric("业务事实层", "排名/DEA/报告")
k4.metric("AI增强层", "解释/汇报/问答")

if ranking_snapshot.get("ok"):
    data = ranking_snapshot["body"].get("data", {})
    ranking_rows = data.get("ranking", [])
    rank_df = pd.DataFrame(ranking_rows)
    total_hubs = data.get("total_hubs", 0)
    config_version = data.get("config_version", "-")
    freeze_status = data.get("freeze_status", "-")
    expert_review_status = data.get("expert_review_status", "-")
    backtest_status = data.get("backtest_status", "-")
    warning_text = data.get("warning", "")

    st.subheader("📌 正式总览 KPI")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("参评枢纽数", total_hubs)
    s2.metric("配置版本", config_version)
    s3.metric("冻结状态", freeze_status or "-")
    s4.metric("专家复核", expert_review_status or "-")
    s5.metric("回测状态", backtest_status or "-")

    if warning_text:
        st.warning(warning_text)

    if not rank_df.empty:
        median_score = float(rank_df["total_score"].median())
        top_hub = str(rank_df.iloc[0]["hub_name"])
        top_score = float(rank_df.iloc[0]["total_score"])
        overview1, overview2, overview3 = st.columns(3)
        overview1.metric("榜首枢纽", top_hub)
        overview2.metric("榜首总分", f"{top_score:.4f}")
        overview3.metric("样本总分中位数", f"{median_score:.4f}")

c1, c2 = st.columns(2)
with c1:
    if ranking_health["ok"]:
        st.success(f"8010 健康检查通过：{json.dumps(ranking_health['body'], ensure_ascii=False)}")
    else:
        st.warning(f"8010 当前不可用：{ranking_health['body']}")
with c2:
    if llm_health["ok"]:
        st.success(f"8000 健康检查通过：{json.dumps(llm_health['body'], ensure_ascii=False)}")
    else:
        st.warning(f"8000 当前不可用：{llm_health['body']}")

st.divider()

st.subheader("🎬 推荐演示顺序")
st.markdown(
    """
### 第一步：项目总览
先说明系统不是“大模型直接算分”，而是：
- 8010 负责综合排名、DEA、结构化诊断、报告生成
- 8000 负责问答、解释、汇报口径生成

### 第二步：年度量化排名页
展示：
- 上传真实年度数据
- 生成综合排名
- 查看单枢纽结构化诊断
- 生成排名解释与综合汇报摘要

### 第三步：DEA效率诊断中心
展示：
- DEA 抽取与测算
- 前沿分析 / 四象限 / 低效率识别
- 冗余 / 短缺 / 参考集
- 自动生成 DEA 页面解释与汇报口径

### 第四步：Bot聊天助手
展示：
- 自由问答
- 政策口径
- 结构化结果改写
- 对前两页结果做追问和延伸说明
"""
)

st.subheader("🧭 页面地图")
col1, col2, col3 = st.columns(3)
with col1:
    st.info(
        """
**0. 项目总览与演示导航**
- 平台定位
- 服务状态
- 演示顺序
- 方法说明
        """
    )
    st.info(
        """
**2. 年度量化排名**
- 综合排名
- 单枢纽诊断
- DEA联动
- 排名解释 / 汇报摘要
        """
    )
with col2:
    st.info(
        """
**5. DEA效率诊断中心**
- DEA独立诊断
- 前沿分析
- 冗余/短缺
- DEA解释 / 汇报口径
        """
    )
    st.info(
        """
**4. bot聊天助手**
- 政策问答
- 业务解释
- 口径润色
- 对话式分析
        """
    )
with col3:
    st.info(
        """
**1. 智能申报填报**
- PDF→Word 原型
- 填报辅助
        """
    )
    st.info(
        """
**3. 政策知识库**
- RAG原型
- 文档问答
        """
    )

st.divider()

st.subheader("🧠 方法说明")
tab1, tab2, tab3 = st.tabs(["综合排名", "DEA效率分析", "Agent / 大模型参与方式"])

with tab1:
    st.markdown(
        """
### 综合排名是什么
综合排名是基于年度评价数据、指标体系和配置驱动评分引擎生成的结构化结果。

### 当前实现方式
- 基于业务配置计算总分与维度分
- 输出排名、维度得分、优势/短板、摘要
- 返回 `config_version` 与 `warning`

### 关键边界
- 综合排名属于 **业务事实**
- 不应由大模型直接替代计算
- 当前可用于演示与联调，但正式发布前仍需口径冻结、专家复核与回测
        """
    )

with tab2:
    st.markdown(
        """
### DEA 是什么
DEA（Data Envelopment Analysis，数据包络分析）用于比较多个枢纽在当前样本集合下的投入产出相对效率。

### 它解决什么问题
- 谁资源利用效率更高
- 谁存在投入冗余
- 谁存在产出短缺
- 谁可以作为参考集/对标对象

### 关键边界
- DEA 是 **效率诊断模型**，不是综合排名模型
- DEA 不能直接替代综合排名
- 结果应表述为“当前样本与指标组合下的相对效率”
        """
    )

with tab3:
    st.markdown(
        """
### 大模型怎么参与
正确方式不是“让大模型直接算分”，而是：

1. 前端先调用 8010 拿到真实结构化结果；
2. 再把这些结果组织成 Prompt；
3. 调用 8000 生成解释、问答回复或汇报口径。

### Agent 化体现
- 自动串联 ranking → DEA → analyze → report
- 基于结构化结果生成说明文字
- 提供对话式追问与汇报增强

### 一句话总结
> **业务引擎负责算，Agent/LLM 负责解释和协同。**
        """
    )

st.divider()

st.subheader("🚀 本地启动命令")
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

st.subheader("📚 建议优先阅读文档")
st.markdown(
    """
- `docs/API_SPEC.md`
- `docs/DEA_UI_API_GUIDE.md`
- `docs/UI_LLM_INTEGRATION_GUIDE.md`
- `docs/SYSTEM_DESIGN.md`
- `docs/PROJECT_FINAL_LANDING_PLAN.md`
- `docs/VERIFICATION.md`
"""
)

st.subheader("✅ 当前最适合对外的项目定位")
st.success(
    "国家物流枢纽智能评价与诊断平台：基于业务评分引擎、DEA效率模型与本地大模型解释协同的综合决策系统。"
)
