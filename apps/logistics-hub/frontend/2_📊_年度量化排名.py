from __future__ import annotations

import json
from io import BytesIO
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8010/api/v1"
CHAT_API_BASE = "http://127.0.0.1:8000/api/v1"

st.set_page_config(page_title="年度量化排名", page_icon="📊", layout="wide")
st.title("📊 国家物流枢纽年度量化排名")
st.caption("面向联调与演示的标准业务页：上传年度评价表，调用业务 API，返回排名、诊断与报告。")


def api_error(prefix: str, exc: Exception) -> None:
    st.error(f"{prefix}: {exc}")


def get_llm_health() -> Dict[str, Any]:
    try:
        response = requests.get(f"{CHAT_API_BASE}/health", timeout=15)
        body = response.json()
        return {"ok": response.status_code == 200, "body": body}
    except Exception as exc:
        return {"ok": False, "body": {"error": str(exc)}}


def call_llm_generate(prompt: str, max_tokens: int = 1200) -> str:
    response = requests.post(
        f"{CHAT_API_BASE}/generate",
        json={
            "prompt": prompt,
            "temperature": 0.3,
            "max_tokens": max_tokens,
            "use_rag": False,
        },
        timeout=300,
    )
    body = response.json()
    if response.status_code != 200:
        raise RuntimeError(str(body))
    return body.get("response") or body.get("message") or json.dumps(body, ensure_ascii=False)


@st.cache_data(show_spinner=False)
def load_bytes(uploaded_file) -> bytes:
    return uploaded_file.getvalue()


def post_multipart(path: str, file_name: str, file_bytes: bytes, data: Dict[str, Any]) -> requests.Response:
    files = {
        "file": (
            file_name,
            BytesIO(file_bytes),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    }
    return requests.post(f"{API_BASE}{path}", files=files, data=data, timeout=180)


def to_dataframe(ranking: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in ranking:
        scores = item.get("scores", {})
        rows.append(
            {
                "排名": item.get("rank"),
                "枢纽名称": item.get("hub_name"),
                "综合总分": item.get("total_score"),
                "基础设施": scores.get("infrastructure"),
                "规模运行": scores.get("operation"),
                "网络辐射": scores.get("network"),
                "产业集聚": scores.get("agglomeration"),
                "社会贡献": scores.get("contribution"),
            }
        )
    return pd.DataFrame(rows)


def build_dea_result_df(results: List[Dict[str, Any]], ranking_df: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    ranking_score_map = {}
    ranking_rank_map = {}
    if ranking_df is not None and not ranking_df.empty:
        ranking_score_map = dict(zip(ranking_df["枢纽名称"], ranking_df["综合总分"]))
        ranking_rank_map = dict(zip(ranking_df["枢纽名称"], ranking_df["排名"]))

    for item in results:
        redundancy = item.get("input_redundancy", {}) or {}
        shortage = item.get("output_shortage", {}) or {}
        lambdas = item.get("lambdas", {}) or {}
        main_redundancy = max(redundancy.items(), key=lambda kv: kv[1]) if redundancy else ("-", 0.0)
        main_shortage = max(shortage.items(), key=lambda kv: kv[1]) if shortage else ("-", 0.0)
        ref_text = "、".join([f"{k}({v:.3f})" for k, v in sorted(lambdas.items(), key=lambda kv: kv[1], reverse=True)[:3]]) or "-"
        rows.append(
            {
                "枢纽名称": item.get("dmu"),
                "综合总分": ranking_score_map.get(item.get("dmu")),
                "综合排名": ranking_rank_map.get(item.get("dmu")),
                "DEA效率": item.get("efficiency"),
                "状态": item.get("status"),
                "规模报酬": item.get("returns_to_scale") or "-",
                "是否前沿有效": "是" if float(item.get("efficiency", 0) or 0) >= 0.999999 else "否",
                "主要投入冗余": f"{main_redundancy[0]} ({main_redundancy[1]:.4f})",
                "主要产出短缺": f"{main_shortage[0]} ({main_shortage[1]:.4f})",
                "参考集": ref_text,
                "_main_redundancy_value": float(main_redundancy[1]),
                "_main_shortage_value": float(main_shortage[1]),
            }
        )
    return pd.DataFrame(rows)


def build_input_output_plot_df(decision_units: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for unit in decision_units:
        inputs = unit.get("inputs", {}) or {}
        outputs = unit.get("outputs", {}) or {}
        total_input = sum(float(v or 0) for v in inputs.values())
        total_output = sum(float(v or 0) for v in outputs.values())
        rows.append(
            {
                "枢纽名称": unit.get("hub_name"),
                "总投入代理值": total_input,
                "总产出代理值": total_output,
            }
        )
    return pd.DataFrame(rows)


def build_ranking_explain_prompt(ranking_payload: Dict[str, Any], hub_name: str, analyze_payload: Dict[str, Any] | None = None) -> str:
    ranking_data = ranking_payload.get("data", {})
    ranking_top = ranking_data.get("ranking", [])[:10]
    payload = {
        "year": ranking_data.get("year"),
        "config_version": ranking_data.get("config_version"),
        "warning": ranking_data.get("warning"),
        "hub_name": hub_name,
        "top10": ranking_top,
        "analyze": analyze_payload.get("data") if analyze_payload else None,
    }
    return f"""
你是一位国家物流枢纽评价专家。
请基于以下结构化结果，为页面生成一段“排名结果解释”。
要求：
1. 明确说明综合排名来自业务评分引擎，而不是大模型主观判断；
2. 如果包含单枢纽诊断，请结合优势维度、短板维度和综合排名解释其位置；
3. 输出分成两段：第一段 120 字以内摘要，第二段给出 3-5 条业务解读；
4. 语言专业、克制，不要编造额外数据；
5. 如果存在 warning，要适度提示“结果仍需结合正式口径复核”。

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_ranking_report_prompt(hub_name: str, ranking_payload: Dict[str, Any], analyze_payload: Dict[str, Any] | None = None) -> str:
    payload = {
        "hub_name": hub_name,
        "ranking_context": {
            "year": ranking_payload.get("data", {}).get("year"),
            "config_version": ranking_payload.get("data", {}).get("config_version"),
            "warning": ranking_payload.get("data", {}).get("warning"),
        },
        "analyze": analyze_payload.get("data") if analyze_payload else None,
    }
    return f"""
请基于以下综合排名与单枢纽诊断结构化结果，为“{hub_name}”生成一段适合领导汇报/方案汇报的正式口径。
要求：
1. 风格正式、可汇报；
2. 先概括排名位置和总体判断，再写优势与短板；
3. 如存在配置驱动引擎 warning，要用审慎口径表达；
4. 控制在 220~320 字；
5. 不要输出标题，不要编造数据。

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_dea_explain_prompt(selected_hub: str, dea_row: pd.Series, dea_payload: Dict[str, Any]) -> str:
    payload = {
        "hub_name": selected_hub,
        "efficiency": float(dea_row.get("DEA效率", 0) or 0),
        "rank": dea_row.get("综合排名"),
        "total_score": dea_row.get("综合总分"),
        "reference_set": dea_row.get("参考集"),
        "main_input_redundancy": dea_row.get("主要投入冗余"),
        "main_output_shortage": dea_row.get("主要产出短缺"),
        "model": dea_payload.get("data", {}).get("model"),
        "orientation": dea_payload.get("data", {}).get("orientation"),
    }
    return f"""
你是一位国家物流枢纽 DEA 效率分析专家。
请基于以下结构化结果，生成适合页面展示的 DEA 解读。
要求：
1. 强调 DEA 反映的是当前样本集合下的相对效率；
2. 解释综合排名与 DEA 效率并非同一概念；
3. 输出为一段摘要 + 3-4 条建议；
4. 不编造数据。

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_warning_lists(ranking_df: pd.DataFrame, dea_df: pd.DataFrame | None = None) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    if ranking_df is None or ranking_df.empty:
        return result

    score_mid = float(ranking_df["综合总分"].median()) if ranking_df["综合总分"].notna().any() else 0.0
    result["低分名单"] = ranking_df[ranking_df["综合总分"] < score_mid].sort_values(by="综合总分", ascending=True).head(10)

    if dea_df is not None and not dea_df.empty:
        merged = dea_df.dropna(subset=["综合总分", "DEA效率"]).copy()
        if not merged.empty:
            score_med = float(merged["综合总分"].median())
            eff_med = float(merged["DEA效率"].median())
            result["高分低效"] = merged[(merged["综合总分"] >= score_med) & (merged["DEA效率"] < eff_med)].sort_values(by=["DEA效率", "综合总分"], ascending=[True, False]).head(10)
            result["低分高效"] = merged[(merged["综合总分"] < score_med) & (merged["DEA效率"] >= eff_med)].sort_values(by=["DEA效率", "综合总分"], ascending=[False, True]).head(10)
            result["效率预警"] = merged[merged["DEA效率"] < 0.8].sort_values(by="DEA效率", ascending=True).head(10)
    return result


with st.sidebar:
    st.header("⚙️ 参数设置")
    year = st.number_input("评价年度", min_value=2021, max_value=2035, value=2023, step=1)
    include_dea = st.toggle("生成报告时叠加 DEA 结果", value=True)
    dea_model = st.selectbox("DEA 模型", ["BCC", "CCR"], index=0)
    dea_orientation = st.selectbox("DEA 导向", ["input", "output"], index=0)
    dea_hub_type = st.text_input("DEA 分组过滤（可选，如：港口型）", value="")
    st.divider()
    st.caption(f"Ranking API: {API_BASE}/ranking/calculate")
    st.caption(f"DEA Extract API: {API_BASE}/dea/extract")
    st.caption(f"DEA Calculate API: {API_BASE}/dea/calculate")
    st.caption(f"Report API: {API_BASE}/report/generate")
    st.caption(f"LLM API: {CHAT_API_BASE}/generate")

llm_health = get_llm_health()
if llm_health["ok"]:
    st.success("本地大模型服务（8000）已就绪，可用于结果解释与汇报口径生成。")
else:
    st.warning(f"本地大模型服务（8000）当前不可用：{llm_health['body']}")

uploaded = st.file_uploader("上传年度评价 Excel/CSV", type=["xlsx", "xls", "csv"])

if uploaded is None:
    st.info("请先上传年度评价数据文件。")
    st.stop()

file_bytes = load_bytes(uploaded)

col_a, col_b = st.columns([1, 1])
with col_a:
    run_ranking = st.button("🚀 计算综合排名", type="primary", use_container_width=True)
with col_b:
    run_report = st.button("📝 生成单枢纽报告", use_container_width=True)

if run_ranking:
    with st.spinner("正在调用排名服务..."):
        try:
            response = post_multipart("/ranking/calculate", uploaded.name, file_bytes, {"year": str(year)})
            payload = response.json()
            if response.status_code != 200:
                st.error(payload)
            else:
                data = payload["data"]
                ranking_df = to_dataframe(data["ranking"])
                st.session_state["ranking_payload"] = payload
                st.session_state["ranking_df"] = ranking_df
                st.success(f"排名计算完成，共 {data['total_hubs']} 家枢纽。")
        except Exception as exc:
            api_error("排名计算失败", exc)

ranking_payload = st.session_state.get("ranking_payload")
ranking_df = st.session_state.get("ranking_df")

if ranking_payload and ranking_df is not None:
    data = ranking_payload["data"]
    top3 = ranking_df.head(3)

    c1, c2, c3 = st.columns(3)
    c1.metric("参评枢纽数", data["total_hubs"])
    c2.metric("配置版本", data.get("config_version", "unknown"))
    c3.metric("年份", data.get("year", year))

    c4, c5, c6 = st.columns(3)
    c4.metric("冻结状态", data.get("freeze_status", "-"))
    c5.metric("专家复核", data.get("expert_review_status", "-"))
    c6.metric("回测状态", data.get("backtest_status", "-"))

    warning = data.get("warning")
    if warning:
        st.warning(warning)

    st.subheader("🏆 排名结果")
    st.dataframe(ranking_df, use_container_width=True, hide_index=True)

    st.subheader("🥇 Top 3")
    st.dataframe(top3, use_container_width=True, hide_index=True)

    score_median = float(ranking_df["综合总分"].median()) if ranking_df["综合总分"].notna().any() else 0.0
    high_score_threshold = float(ranking_df["综合总分"].quantile(0.75)) if len(ranking_df) >= 4 else score_median
    st.subheader("📈 前十排名柱状图")
    chart_df = ranking_df.head(10).set_index("枢纽名称")[["综合总分"]]
    st.bar_chart(chart_df)

    selected_hub = st.selectbox("选择需要进一步诊断/出报告的枢纽", ranking_df["枢纽名称"].tolist())
    prev_hub = st.session_state.get("ranking_selected_hub")
    if prev_hub != selected_hub:
        st.session_state["ranking_selected_hub"] = selected_hub
        st.session_state.pop("ranking_llm_explain", None)
        st.session_state.pop("ranking_llm_report", None)
        st.session_state.pop("dea_llm_explain_inline", None)

    c4, c5, c6 = st.columns(3)
    with c4:
        if st.button("🔍 查看单枢纽诊断", use_container_width=True):
            with st.spinner("正在调用单枢纽诊断服务..."):
                try:
                    response = post_multipart(
                        "/hub/analyze",
                        uploaded.name,
                        file_bytes,
                        {"year": str(year), "hub_name": selected_hub},
                    )
                    payload = response.json()
                    if response.status_code != 200:
                        st.error(payload)
                    else:
                        st.session_state["analyze_payload"] = payload
                except Exception as exc:
                    api_error("单枢纽诊断失败", exc)

    with c5:
        if st.button("📉 计算 DEA 效率", use_container_width=True):
            with st.spinner("正在抽取 DEA 单元并测算效率..."):
                try:
                    extract_resp = post_multipart(
                        "/dea/extract",
                        uploaded.name,
                        file_bytes,
                        {"year": str(year), "hub_type": dea_hub_type.strip()},
                    )
                    extract_payload = extract_resp.json()
                    if extract_resp.status_code != 200:
                        st.error(extract_payload)
                    else:
                        units = extract_payload["data"].get("decision_units", [])
                        calc_resp = requests.post(
                            f"{API_BASE}/dea/calculate",
                            json={
                                "model": dea_model,
                                "orientation": dea_orientation,
                                "input_keys": ["investment", "land_area", "warehouse_area", "employees"],
                                "output_keys": ["throughput", "logistics_revenue", "tax", "radiation_cities"],
                                "decision_units": units,
                            },
                            timeout=180,
                        )
                        calc_payload = calc_resp.json()
                        if calc_resp.status_code != 200:
                            st.error(calc_payload)
                        else:
                            st.session_state["dea_extract_payload"] = extract_payload
                            st.session_state["dea_payload"] = calc_payload
                            st.session_state["dea_plot_df"] = build_input_output_plot_df(units)
                            st.success(f"DEA 测算完成，共 {extract_payload['data'].get('total_units', 0)} 个决策单元。")
                except Exception as exc:
                    api_error("DEA 测算失败", exc)

    with c6:
        if run_report:
            with st.spinner("正在生成报告..."):
                try:
                    response = post_multipart(
                        "/report/generate",
                        uploaded.name,
                        file_bytes,
                        {
                            "year": str(year),
                            "hub_name": selected_hub,
                            "include_dea": str(include_dea).lower(),
                            "dea_model": dea_model,
                            "dea_orientation": dea_orientation,
                        },
                    )
                    payload = response.json()
                    if response.status_code != 200:
                        st.error(payload)
                    else:
                        st.session_state["report_payload"] = payload
                        st.success("报告生成成功。")
                except Exception as exc:
                    api_error("报告生成失败", exc)

analyze_payload = st.session_state.get("analyze_payload")
dea_payload = st.session_state.get("dea_payload")
dea_extract_payload = st.session_state.get("dea_extract_payload")
dea_plot_df = st.session_state.get("dea_plot_df")
if analyze_payload:
    d = analyze_payload["data"]
    st.subheader("📌 单枢纽结构化诊断")
    c1, c2, c3 = st.columns(3)
    c1.metric("排名", d.get("rank"))
    c2.metric("综合总分", d.get("total_score"))
    c3.metric("年度", d.get("year"))
    st.write("**优势维度：**", "、".join(d.get("advantages", [])) or "-")
    st.write("**短板维度：**", "、".join(d.get("weaknesses", [])) or "-")
    st.info(d.get("summary", ""))
    dim_df = pd.DataFrame(
        [{"维度": k, "得分": v} for k, v in d.get("dimension_scores", {}).items()]
    ).set_index("维度")
    st.bar_chart(dim_df)

    st.markdown("### 🤖 排名智能解释工作台")
    explain_prompt = build_ranking_explain_prompt(ranking_payload, d.get("hub_name", selected_hub), analyze_payload)
    report_prompt = build_ranking_report_prompt(d.get("hub_name", selected_hub), ranking_payload, analyze_payload)
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        if st.button("🤖 生成排名解释", use_container_width=True, disabled=not llm_health["ok"]):
            try:
                st.session_state["ranking_llm_explain"] = call_llm_generate(explain_prompt, max_tokens=1200)
            except Exception as exc:
                st.error(f"生成排名解释失败：{exc}")
    with rc2:
        if st.button("📝 生成综合汇报摘要", use_container_width=True, disabled=not llm_health["ok"]):
            try:
                st.session_state["ranking_llm_report"] = call_llm_generate(report_prompt, max_tokens=900)
            except Exception as exc:
                st.error(f"生成综合汇报摘要失败：{exc}")
    with rc3:
        if st.button("🧹 清空排名解释", use_container_width=True):
            st.session_state.pop("ranking_llm_explain", None)
            st.session_state.pop("ranking_llm_report", None)

    with st.expander("查看排名解释 Prompt", expanded=False):
        st.markdown("**解释 Prompt**")
        st.code(explain_prompt, language="text")
        st.markdown("**汇报 Prompt**")
        st.code(report_prompt, language="text")

    if st.session_state.get("ranking_llm_explain"):
        st.markdown("### 🤖 排名结果解释")
        st.info(st.session_state["ranking_llm_explain"])

    if st.session_state.get("ranking_llm_report"):
        st.markdown("### 📝 综合汇报摘要")
        st.success(st.session_state["ranking_llm_report"])

    with st.expander("查看原始 JSON"):
        st.code(json.dumps(analyze_payload, ensure_ascii=False, indent=2), language="json")

if dea_payload:
    dea_results = dea_payload["data"].get("results", [])
    dea_df = build_dea_result_df(dea_results, ranking_df)
    st.subheader("📉 DEA 效率诊断")

    c1, c2, c3 = st.columns(3)
    c1.metric("DEA 决策单元数", len(dea_df))
    frontier_count = int((dea_df["是否前沿有效"] == "是").sum()) if not dea_df.empty else 0
    c2.metric("前沿有效数量", frontier_count)
    selected_eff = None
    if not dea_df.empty and ranking_df is not None:
        match = dea_df[dea_df["枢纽名称"] == selected_hub]
        if not match.empty:
            selected_eff = match.iloc[0]["DEA效率"]
    c3.metric("当前选中枢纽 DEA效率", "-" if selected_eff is None else f"{selected_eff:.4f}")

    if dea_extract_payload:
        with st.expander("DEA 抽取说明"):
            st.write("当前 DEA 页面使用真实业务 API：先抽取 DEA 决策单元，再执行 DEA 测算。")
            st.write(f"分组过滤：{dea_extract_payload['data'].get('hub_type') or '未过滤（全样本）'}")
            st.write("说明：若未按枢纽类型过滤，DEA 可比性会弱于同类型分组测算。")

    show_cols = [
        "枢纽名称",
        "综合排名",
        "综合总分",
        "DEA效率",
        "状态",
        "规模报酬",
        "是否前沿有效",
        "参考集",
        "主要投入冗余",
        "主要产出短缺",
    ]
    st.dataframe(
        dea_df[show_cols].sort_values(by=["DEA效率", "综合总分"], ascending=[False, False]),
        use_container_width=True,
        hide_index=True,
    )

    if ranking_df is not None and not dea_df.empty:
        plot_df = dea_df.dropna(subset=["综合总分", "DEA效率"]).copy()
        if not plot_df.empty:
            warning_lists = build_warning_lists(ranking_df, dea_df)
            st.subheader("🚨 自动预警与名单")
            wl1, wl2, wl3 = st.columns(3)
            with wl1:
                high_low = warning_lists.get("高分低效")
                st.metric("高分低效候选", 0 if high_low is None else len(high_low))
                if high_low is not None and not high_low.empty:
                    st.dataframe(high_low[["枢纽名称", "综合总分", "DEA效率"]], use_container_width=True, hide_index=True)
            with wl2:
                low_high = warning_lists.get("低分高效")
                st.metric("低分高效候选", 0 if low_high is None else len(low_high))
                if low_high is not None and not low_high.empty:
                    st.dataframe(low_high[["枢纽名称", "综合总分", "DEA效率"]], use_container_width=True, hide_index=True)
            with wl3:
                low_eff = warning_lists.get("效率预警")
                st.metric("效率预警(<0.8)", 0 if low_eff is None else len(low_eff))
                if low_eff is not None and not low_eff.empty:
                    st.dataframe(low_eff[["枢纽名称", "综合排名", "DEA效率"]], use_container_width=True, hide_index=True)

            st.subheader("🧭 综合得分 × DEA效率 四象限")
            score_mid = float(plot_df["综合总分"].median())
            eff_mid = float(plot_df["DEA效率"].median())
            fig_quad = px.scatter(
                plot_df,
                x="综合总分",
                y="DEA效率",
                hover_name="枢纽名称",
                color="是否前沿有效",
                size="综合总分",
                color_discrete_map={"是": "#10b981", "否": "#ef4444"},
            )
            fig_quad.add_vline(x=score_mid, line_dash="dash", line_color="#94a3b8")
            fig_quad.add_hline(y=eff_mid, line_dash="dash", line_color="#94a3b8")
            st.plotly_chart(fig_quad, use_container_width=True)

            st.subheader("📍 DEA效率散点图")
            fig_eff = px.scatter(
                plot_df.sort_values(by="DEA效率", ascending=False),
                x="综合排名",
                y="DEA效率",
                hover_name="枢纽名称",
                color="是否前沿有效",
                size="综合总分",
                color_discrete_map={"是": "#10b981", "否": "#f59e0b"},
            )
            fig_eff.update_xaxes(autorange="reversed")
            st.plotly_chart(fig_eff, use_container_width=True)

            if dea_plot_df is not None and not dea_plot_df.empty:
                merged_plot_df = dea_plot_df.merge(plot_df[["枢纽名称", "DEA效率", "是否前沿有效"]], on="枢纽名称", how="left")
                st.subheader("📐 DEA投入-产出前沿散点图")
                frontier_df = merged_plot_df.sort_values(by=["总投入代理值", "总产出代理值"], ascending=[True, True])
                frontier_x = []
                frontier_y = []
                current_max = -1.0
                for _, p in frontier_df.iterrows():
                    y = float(p["总产出代理值"])
                    if y >= current_max:
                        frontier_x.append(float(p["总投入代理值"]))
                        frontier_y.append(y)
                        current_max = y
                fig_frontier = px.scatter(
                    merged_plot_df,
                    x="总投入代理值",
                    y="总产出代理值",
                    hover_name="枢纽名称",
                    color="是否前沿有效",
                    size="DEA效率",
                    color_discrete_map={"是": "#10b981", "否": "#ef4444"},
                )
                fig_frontier.add_trace(
                    go.Scatter(
                        x=frontier_x,
                        y=frontier_y,
                        mode="lines",
                        name="前沿包络线（代理）",
                        line=dict(color="#38bdf8", width=3, dash="dash"),
                    )
                )
                st.plotly_chart(fig_frontier, use_container_width=True)

            selected_plot = plot_df[plot_df["枢纽名称"] == selected_hub]
            if not selected_plot.empty:
                st.subheader(f"🎯 {selected_hub} DEA 重点信息")
                row = selected_plot.iloc[0]
                st.info(
                    f"综合排名第 {int(row['综合排名'])}，综合总分 {float(row['综合总分']):.4f}，"
                    f"DEA效率 {float(row['DEA效率']):.4f}，主要投入冗余：{row['主要投入冗余']}，"
                    f"主要产出短缺：{row['主要产出短缺']}。"
                )

                st.markdown("### 🤖 DEA 智能解释工作台")
                dea_prompt = build_dea_explain_prompt(selected_hub, row, dea_payload)
                dc1, dc2 = st.columns(2)
                with dc1:
                    if st.button("🤖 生成 DEA 解读", use_container_width=True, disabled=not llm_health["ok"]):
                        try:
                            st.session_state["dea_llm_explain_inline"] = call_llm_generate(dea_prompt, max_tokens=1000)
                        except Exception as exc:
                            st.error(f"生成 DEA 解读失败：{exc}")
                with dc2:
                    if st.button("🧹 清空 DEA 解读", use_container_width=True):
                        st.session_state.pop("dea_llm_explain_inline", None)

                with st.expander("查看 DEA 解读 Prompt", expanded=False):
                    st.code(dea_prompt, language="text")

                if st.session_state.get("dea_llm_explain_inline"):
                    st.markdown("### 🤖 DEA 解读")
                    st.info(st.session_state["dea_llm_explain_inline"])

    with st.expander("查看 DEA 原始 JSON"):
        st.code(json.dumps(dea_payload, ensure_ascii=False, indent=2), language="json")

report_payload = st.session_state.get("report_payload")
if report_payload:
    d = report_payload["data"]
    st.subheader("📄 诊断报告")
    st.success(d.get("summary", ""))
    st.markdown(d.get("markdown", ""))
    c1, c2 = st.columns(2)
    c1.text_input("Markdown 落盘路径", value=d.get("markdown_path", ""), disabled=True)
    c2.text_input("JSON 落盘路径", value=d.get("json_path", ""), disabled=True)
    with st.expander("查看报告 JSON"):
        st.code(json.dumps(report_payload, ensure_ascii=False, indent=2), language="json")
