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

DEA_PRESETS: Dict[str, Dict[str, Any]] = {
    "港口型": {
        "model": "BCC",
        "orientation": "input",
        "input_keys": ["investment", "land_area", "warehouse_area", "employees"],
        "output_keys": ["throughput", "logistics_revenue", "tax", "radiation_cities"],
    },
    "陆港型": {
        "model": "BCC",
        "orientation": "input",
        "input_keys": ["investment", "land_area", "warehouse_area", "employees"],
        "output_keys": ["throughput", "logistics_revenue", "tax", "train_count"],
    },
    "空港型": {
        "model": "BCC",
        "orientation": "input",
        "input_keys": ["investment", "land_area", "warehouse_area", "employees"],
        "output_keys": ["air_cargo", "logistics_revenue", "tax", "route_count"],
    },
}

st.set_page_config(page_title="DEA效率诊断中心", page_icon="📉", layout="wide")
st.title("📉 DEA效率诊断中心")
st.caption("面向展示、联调和汇报的 DEA 独立页面：使用真实业务 API 完成投入产出效率诊断。")


def post_multipart(path: str, file_name: str, file_bytes: bytes, data: Dict[str, Any]) -> requests.Response:
    files = {
        "file": (
            file_name,
            BytesIO(file_bytes),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    }
    return requests.post(f"{API_BASE}{path}", files=files, data=data, timeout=180)


@st.cache_data(show_spinner=False)
def load_bytes(uploaded_file) -> bytes:
    return uploaded_file.getvalue()


def safe_float(v: Any) -> float:
    try:
        return float(v or 0)
    except Exception:
        return 0.0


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


def ranking_to_df(ranking: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in ranking:
        scores = item.get("scores", {}) or {}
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


def build_input_output_df(decision_units: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for unit in decision_units:
        inputs = unit.get("inputs", {}) or {}
        outputs = unit.get("outputs", {}) or {}
        rows.append(
            {
                "枢纽名称": unit.get("hub_name"),
                "总投入代理值": sum(safe_float(v) for v in inputs.values()),
                "总产出代理值": sum(safe_float(v) for v in outputs.values()),
                "inputs": inputs,
                "outputs": outputs,
            }
        )
    return pd.DataFrame(rows)


def build_dea_df(results: List[Dict[str, Any]], ranking_df: pd.DataFrame | None = None) -> pd.DataFrame:
    score_map, rank_map = {}, {}
    if ranking_df is not None and not ranking_df.empty:
        score_map = dict(zip(ranking_df["枢纽名称"], ranking_df["综合总分"]))
        rank_map = dict(zip(ranking_df["枢纽名称"], ranking_df["排名"]))

    rows = []
    for item in results:
        redundancy = item.get("input_redundancy", {}) or {}
        shortage = item.get("output_shortage", {}) or {}
        lambdas = item.get("lambdas", {}) or {}
        rows.append(
            {
                "枢纽名称": item.get("dmu"),
                "综合排名": rank_map.get(item.get("dmu")),
                "综合总分": score_map.get(item.get("dmu")),
                "DEA效率": safe_float(item.get("efficiency")),
                "状态": item.get("status"),
                "是否前沿有效": "是" if safe_float(item.get("efficiency")) >= 0.999999 else "否",
                "参考集": "、".join(
                    [f"{k}({v:.3f})" for k, v in sorted(lambdas.items(), key=lambda kv: kv[1], reverse=True)[:5]]
                )
                or "-",
                "参考集数量": len(lambdas),
                "_lambdas": lambdas,
                "_redundancy": redundancy,
                "_shortage": shortage,
                "主要投入冗余": max(redundancy.items(), key=lambda kv: kv[1])[0] if redundancy else "-",
                "主要产出短缺": max(shortage.items(), key=lambda kv: kv[1])[0] if shortage else "-",
            }
        )
    return pd.DataFrame(rows)


def dict_to_bar_df(data: Dict[str, Any], name: str) -> pd.DataFrame:
    rows = [{"指标": k, "数值": safe_float(v), "类别": name} for k, v in (data or {}).items()]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["指标", "数值", "类别"])
    return df.sort_values("数值", ascending=False)


def build_dea_explain_prompt(
    hub_name: str,
    row: pd.Series,
    calc_payload: Dict[str, Any],
    ranking_payload: Dict[str, Any] | None = None,
) -> str:
    ranking_text = ""
    if ranking_payload:
        ranking_text = json.dumps(
            {
                "year": ranking_payload.get("data", {}).get("year"),
                "config_version": ranking_payload.get("data", {}).get("config_version"),
                "warning": ranking_payload.get("data", {}).get("warning"),
            },
            ensure_ascii=False,
            indent=2,
        )

    payload = {
        "hub_name": hub_name,
        "dea_model": calc_payload.get("data", {}).get("model"),
        "dea_orientation": calc_payload.get("data", {}).get("orientation"),
        "efficiency": safe_float(row.get("DEA效率")),
        "frontier_effective": row.get("是否前沿有效"),
        "ranking": None if pd.isna(row.get("综合排名")) else int(row.get("综合排名")),
        "total_score": None if pd.isna(row.get("综合总分")) else round(safe_float(row.get("综合总分")), 4),
        "reference_set": row.get("参考集"),
        "input_redundancy": row.get("_redundancy", {}),
        "output_shortage": row.get("_shortage", {}),
    }
    return f"""
你是一位国家物流枢纽评价与 DEA 效率分析专家。
请基于以下结构化结果，生成一段适合汇报页面展示的解释文字。
要求：
1. 明确说明 DEA 反映的是当前样本集合下的相对效率，不要夸大为绝对结论；
2. 用通俗但专业的中文解释 DEA效率、主要投入冗余、主要产出短缺、参考集；
3. 如果有综合排名/综合总分，请结合说明“综合强弱”和“效率高低”不是同一概念；
4. 输出分成两段：第一段是 120 字以内摘要，第二段是 3-5 条要点建议；
5. 不要编造额外数据。

【排名上下文】
{ranking_text or '无'}

【当前枢纽DEA结构化结果】
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_report_prompt(hub_name: str, row: pd.Series, calc_payload: Dict[str, Any]) -> str:
    payload = {
        "hub_name": hub_name,
        "dea_model": calc_payload.get("data", {}).get("model"),
        "dea_orientation": calc_payload.get("data", {}).get("orientation"),
        "efficiency": safe_float(row.get("DEA效率")),
        "ranking": None if pd.isna(row.get("综合排名")) else int(row.get("综合排名")),
        "total_score": None if pd.isna(row.get("综合总分")) else round(safe_float(row.get("综合总分")), 4),
        "reference_set": row.get("参考集"),
        "input_redundancy": row.get("_redundancy", {}),
        "output_shortage": row.get("_shortage", {}),
    }
    return f"""
请基于以下 DEA 结构化结果，为“{hub_name}”生成一段适合领导汇报/方案汇报的正式口径。
要求：
1. 风格正式、克制、可汇报；
2. 先概括效率水平，再指出优化方向；
3. 必须强调 DEA 属于相对效率分析；
4. 控制在 200~300 字；
5. 不要输出标题，不要编造数据。

{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def build_warning_cards(dea_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if dea_df is None or dea_df.empty:
        return {}
    work = dea_df.dropna(subset=["DEA效率"]).copy()
    if work.empty:
        return {}
    score_med = float(work["综合总分"].dropna().median()) if work["综合总分"].notna().any() else 0.0
    eff_med = float(work["DEA效率"].median())
    return {
        "high_score_low_eff": work[(work["综合总分"] >= score_med) & (work["DEA效率"] < eff_med)].sort_values(by=["DEA效率", "综合总分"], ascending=[True, False]).head(10),
        "low_score_high_eff": work[(work["综合总分"] < score_med) & (work["DEA效率"] >= eff_med)].sort_values(by=["DEA效率", "综合总分"], ascending=[False, True]).head(10),
        "eff_warning": work[work["DEA效率"] < 0.8].sort_values(by="DEA效率", ascending=True).head(10),
    }


with st.sidebar:
    st.header("⚙️ DEA参数")
    year = st.number_input("评价年度", min_value=2021, max_value=2035, value=2023, step=1)
    preset_type = st.selectbox("枢纽类型预设", ["港口型", "陆港型", "空港型", "自定义"], index=0)
    default_preset = DEA_PRESETS.get(preset_type if preset_type != "自定义" else "港口型", DEA_PRESETS["港口型"])
    hub_type = st.text_input("DEA样本过滤类型", value="" if preset_type == "自定义" else preset_type)
    model = st.selectbox("模型", ["BCC", "CCR"], index=0 if default_preset["model"] == "BCC" else 1)
    orientation = st.selectbox("导向", ["input", "output"], index=0 if default_preset["orientation"] == "input" else 1)
    input_keys_text = st.text_input("投入指标", value=", ".join(default_preset["input_keys"]))
    output_keys_text = st.text_input("产出指标", value=", ".join(default_preset["output_keys"]))
    st.divider()
    st.caption(f"业务 API: {API_BASE}")
    st.caption(f"LLM API: {CHAT_API_BASE}")
    st.caption("标准流程：ranking → dea/extract → dea/calculate → llm explain")

llm_health = get_llm_health()
if llm_health["ok"]:
    st.success("本地大模型服务（8000）已就绪，可生成 DEA 解释与汇报口径。")
else:
    st.warning(f"本地大模型服务（8000）当前不可用：{llm_health['body']}")

uploaded = st.file_uploader("上传年度评价 Excel/CSV", type=["xlsx", "xls", "csv"])
if uploaded is None:
    st.info("请先上传年度评价数据文件。")
    st.stop()

file_bytes = load_bytes(uploaded)
input_keys = [x.strip() for x in input_keys_text.split(",") if x.strip()]
output_keys = [x.strip() for x in output_keys_text.split(",") if x.strip()]

c1, c2 = st.columns([1, 1])
with c1:
    run_all = st.button("🚀 运行 DEA 诊断", type="primary", use_container_width=True)
with c2:
    run_ranking_only = st.button("📊 仅刷新综合排名参照", use_container_width=True)

if run_ranking_only or run_all:
    try:
        ranking_resp = post_multipart("/ranking/calculate", uploaded.name, file_bytes, {"year": str(year)})
        ranking_payload = ranking_resp.json()
        if ranking_resp.status_code == 200:
            st.session_state["dea_center_ranking_payload"] = ranking_payload
            st.session_state["dea_center_ranking_df"] = ranking_to_df(ranking_payload["data"]["ranking"])
        else:
            st.error(ranking_payload)
    except Exception as exc:
        st.error(f"综合排名接口调用失败：{exc}")

if run_all:
    try:
        extract_resp = post_multipart(
            "/dea/extract",
            uploaded.name,
            file_bytes,
            {"year": str(year), "hub_type": hub_type.strip()},
        )
        extract_payload = extract_resp.json()
        if extract_resp.status_code != 200:
            st.error(extract_payload)
        else:
            units = extract_payload["data"].get("decision_units", [])
            calc_resp = requests.post(
                f"{API_BASE}/dea/calculate",
                json={
                    "model": model,
                    "orientation": orientation,
                    "input_keys": input_keys,
                    "output_keys": output_keys,
                    "decision_units": units,
                },
                timeout=180,
            )
            calc_payload = calc_resp.json()
            if calc_resp.status_code != 200:
                st.error(calc_payload)
            else:
                st.session_state["dea_center_extract_payload"] = extract_payload
                st.session_state["dea_center_calc_payload"] = calc_payload
                st.session_state["dea_center_io_df"] = build_input_output_df(units)
                st.success(f"DEA 诊断完成，共 {extract_payload['data'].get('total_units', 0)} 个决策单元。")
    except Exception as exc:
        st.error(f"DEA 接口调用失败：{exc}")

ranking_df = st.session_state.get("dea_center_ranking_df")
ranking_payload = st.session_state.get("dea_center_ranking_payload")
extract_payload = st.session_state.get("dea_center_extract_payload")
calc_payload = st.session_state.get("dea_center_calc_payload")
io_df = st.session_state.get("dea_center_io_df")

selected_hub = None
if ranking_df is not None and not ranking_df.empty:
    selected_hub = st.selectbox("选择重点查看枢纽", ranking_df["枢纽名称"].tolist())
    prev_hub = st.session_state.get("dea_center_selected_hub")
    if prev_hub != selected_hub:
        st.session_state["dea_center_selected_hub"] = selected_hub
        st.session_state.pop("dea_llm_explain", None)
        st.session_state.pop("dea_llm_report", None)
        st.session_state.pop("dea_llm_prompt_preview", None)

if ranking_payload and ranking_df is not None:
    with st.expander("📊 综合排名参照（用于 DEA 联合解读）", expanded=False):
        st.dataframe(ranking_df, use_container_width=True, hide_index=True)

if calc_payload and extract_payload and io_df is not None:
    dea_df = build_dea_df(calc_payload["data"].get("results", []), ranking_df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("DEA样本数", len(dea_df))
    m2.metric("前沿有效数", int((dea_df["是否前沿有效"] == "是").sum()) if not dea_df.empty else 0)
    m3.metric("模型", calc_payload["data"].get("model"))
    m4.metric("导向", calc_payload["data"].get("orientation"))

    if ranking_payload:
        data_meta = ranking_payload.get("data", {})
        mm1, mm2, mm3, mm4 = st.columns(4)
        mm1.metric("配置版本", data_meta.get("config_version", "-"))
        mm2.metric("冻结状态", data_meta.get("freeze_status", "-"))
        mm3.metric("专家复核", data_meta.get("expert_review_status", "-"))
        mm4.metric("回测状态", data_meta.get("backtest_status", "-"))

    st.info(
        f"当前样本过滤类型：{extract_payload['data'].get('hub_type') or '全样本'}；"
        f"投入指标：{', '.join(calc_payload['data'].get('input_keys', []))}；"
        f"产出指标：{', '.join(calc_payload['data'].get('output_keys', []))}。"
    )

    tab1, tab2, tab3, tab4 = st.tabs(["📋 结果总览", "📐 前沿分析", "🎯 单枢纽穿透", "🧾 原始JSON"])

    with tab1:
        show_cols = [
            "枢纽名称",
            "综合排名",
            "综合总分",
            "DEA效率",
            "状态",
            "是否前沿有效",
            "参考集数量",
            "参考集",
            "主要投入冗余",
            "主要产出短缺",
        ]
        st.dataframe(
            dea_df[show_cols].sort_values(by=["DEA效率", "综合总分"], ascending=[False, False]),
            use_container_width=True,
            hide_index=True,
        )

        warning_cards = build_warning_cards(dea_df)
        st.subheader("🚨 风险预警与自动名单")
        wc1, wc2, wc3 = st.columns(3)
        with wc1:
            df1 = warning_cards.get("high_score_low_eff")
            st.metric("高分低效", 0 if df1 is None else len(df1))
            if df1 is not None and not df1.empty:
                st.dataframe(df1[["枢纽名称", "综合总分", "DEA效率"]], use_container_width=True, hide_index=True)
        with wc2:
            df2 = warning_cards.get("low_score_high_eff")
            st.metric("低分高效", 0 if df2 is None else len(df2))
            if df2 is not None and not df2.empty:
                st.dataframe(df2[["枢纽名称", "综合总分", "DEA效率"]], use_container_width=True, hide_index=True)
        with wc3:
            df3 = warning_cards.get("eff_warning")
            st.metric("效率预警(<0.8)", 0 if df3 is None else len(df3))
            if df3 is not None and not df3.empty:
                st.dataframe(df3[["枢纽名称", "综合排名", "DEA效率"]], use_container_width=True, hide_index=True)

        plot_df = dea_df.dropna(subset=["DEA效率"]).copy()
        if ranking_df is not None and not plot_df.empty and plot_df["综合总分"].notna().any():
            c1, c2 = st.columns(2)
            with c1:
                fig_quad = px.scatter(
                    plot_df.dropna(subset=["综合总分"]),
                    x="综合总分",
                    y="DEA效率",
                    hover_name="枢纽名称",
                    color="是否前沿有效",
                    size="综合总分",
                    color_discrete_map={"是": "#10b981", "否": "#ef4444"},
                )
                if not plot_df.dropna(subset=["综合总分"]).empty:
                    fig_quad.add_vline(x=float(plot_df["综合总分"].dropna().median()), line_dash="dash")
                    fig_quad.add_hline(y=float(plot_df["DEA效率"].median()), line_dash="dash")
                fig_quad.update_layout(title="综合得分 × DEA效率 四象限")
                st.plotly_chart(fig_quad, use_container_width=True)
            with c2:
                fig_rank = px.scatter(
                    plot_df.dropna(subset=["综合排名", "综合总分"]),
                    x="综合排名",
                    y="DEA效率",
                    hover_name="枢纽名称",
                    color="是否前沿有效",
                    size="综合总分",
                    color_discrete_map={"是": "#10b981", "否": "#f59e0b"},
                )
                fig_rank.update_xaxes(autorange="reversed")
                fig_rank.update_layout(title="综合排名 × DEA效率")
                st.plotly_chart(fig_rank, use_container_width=True)

    with tab2:
        merged_df = io_df.merge(dea_df[["枢纽名称", "DEA效率", "是否前沿有效"]], on="枢纽名称", how="left")
        frontier_df = merged_df.sort_values(by=["总投入代理值", "总产出代理值"])
        frontier_x, frontier_y = [], []
        current_max = -1.0
        for _, row in frontier_df.iterrows():
            y = safe_float(row["总产出代理值"])
            if y >= current_max:
                frontier_x.append(safe_float(row["总投入代理值"]))
                frontier_y.append(y)
                current_max = y

        fig_frontier = px.scatter(
            merged_df,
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
        fig_frontier.update_layout(title="DEA投入-产出前沿散点图")
        st.plotly_chart(fig_frontier, use_container_width=True)

        top_inefficient = merged_df.sort_values(by="DEA效率", ascending=True).head(10)
        fig_low = px.bar(
            top_inefficient,
            x="枢纽名称",
            y="DEA效率",
            color="是否前沿有效",
            color_discrete_map={"是": "#10b981", "否": "#ef4444"},
            title="低效率枢纽 Top 10",
        )
        st.plotly_chart(fig_low, use_container_width=True)

    with tab3:
        if selected_hub:
            row = dea_df[dea_df["枢纽名称"] == selected_hub]
            if row.empty:
                st.warning("当前选中枢纽不在本次 DEA 样本中，请调整 DEA 样本过滤类型。")
            else:
                row = row.iloc[0]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("DEA效率", f"{safe_float(row['DEA效率']):.4f}")
                c2.metric("综合排名", "-" if pd.isna(row["综合排名"]) else int(row["综合排名"]))
                c3.metric("综合总分", "-" if pd.isna(row["综合总分"]) else f"{safe_float(row['综合总分']):.4f}")
                c4.metric("是否前沿有效", row["是否前沿有效"])

                st.write(f"**参考集：** {row['参考集']}")

                redundancy_df = dict_to_bar_df(row["_redundancy"], "投入冗余")
                shortage_df = dict_to_bar_df(row["_shortage"], "产出短缺")

                c5, c6 = st.columns(2)
                with c5:
                    if redundancy_df.empty:
                        st.info("该枢纽无显著投入冗余。")
                    else:
                        fig_red = px.bar(
                            redundancy_df.head(10),
                            x="指标",
                            y="数值",
                            color="类别",
                            title="投入冗余诊断",
                            color_discrete_map={"投入冗余": "#f59e0b"},
                        )
                        st.plotly_chart(fig_red, use_container_width=True)
                with c6:
                    if shortage_df.empty:
                        st.info("该枢纽无显著产出短缺。")
                    else:
                        fig_short = px.bar(
                            shortage_df.head(10),
                            x="指标",
                            y="数值",
                            color="类别",
                            title="产出短缺诊断",
                            color_discrete_map={"产出短缺": "#ef4444"},
                        )
                        st.plotly_chart(fig_short, use_container_width=True)

                all_diag = pd.concat([redundancy_df, shortage_df], ignore_index=True)
                if not all_diag.empty:
                    fig_mix = px.bar(
                        all_diag,
                        x="指标",
                        y="数值",
                        color="类别",
                        barmode="group",
                        title="冗余/短缺联合诊断",
                        color_discrete_map={"投入冗余": "#f59e0b", "产出短缺": "#ef4444"},
                    )
                    st.plotly_chart(fig_mix, use_container_width=True)

                st.markdown("### 🤖 DEA 智能解释工作台")
                st.caption("先由 8010 完成 DEA 计算，再调用 8000 对当前选中枢纽做解释与汇报生成。")

                explain_prompt = build_dea_explain_prompt(selected_hub, row, calc_payload, ranking_payload)
                report_prompt = build_report_prompt(selected_hub, row, calc_payload)
                st.session_state["dea_llm_prompt_preview"] = {
                    "explain_prompt": explain_prompt,
                    "report_prompt": report_prompt,
                }

                cc1, cc2, cc3 = st.columns(3)
                with cc1:
                    if st.button("🤖 生成 DEA 页面解释", use_container_width=True, disabled=not llm_health["ok"]):
                        try:
                            reply = call_llm_generate(explain_prompt, max_tokens=1200)
                            st.session_state["dea_llm_explain"] = reply
                        except Exception as exc:
                            st.error(f"生成 DEA 解释失败：{exc}")
                with cc2:
                    if st.button("📝 生成汇报口径", use_container_width=True, disabled=not llm_health["ok"]):
                        try:
                            reply = call_llm_generate(report_prompt, max_tokens=900)
                            st.session_state["dea_llm_report"] = reply
                        except Exception as exc:
                            st.error(f"生成汇报口径失败：{exc}")
                with cc3:
                    if st.button("🧹 清空解释结果", use_container_width=True):
                        st.session_state.pop("dea_llm_explain", None)
                        st.session_state.pop("dea_llm_report", None)

                with st.expander("查看发送给大模型的 Prompt", expanded=False):
                    st.markdown("**解释 Prompt**")
                    st.code(explain_prompt, language="text")
                    st.markdown("**汇报 Prompt**")
                    st.code(report_prompt, language="text")

                if st.session_state.get("dea_llm_explain"):
                    st.markdown("### 🤖 DEA 页面解释")
                    st.info(st.session_state["dea_llm_explain"])

                if st.session_state.get("dea_llm_report"):
                    st.markdown("### 📝 DEA 汇报口径")
                    st.success(st.session_state["dea_llm_report"])

                st.success(
                    f"{selected_hub} 的 DEA效率为 {safe_float(row['DEA效率']):.4f}。"
                    f"若效率低于 1，优先关注：投入冗余中的 {row['主要投入冗余']}，"
                    f"以及产出短缺中的 {row['主要产出短缺']}。"
                )

    with tab4:
        st.markdown("**DEA Extract JSON**")
        st.code(json.dumps(extract_payload, ensure_ascii=False, indent=2), language="json")
        st.markdown("**DEA Calculate JSON**")
        st.code(json.dumps(calc_payload, ensure_ascii=False, indent=2), language="json")
else:
    st.info("上传文件后，点击“运行 DEA 诊断”即可进入独立 DEA 展示视图。")
