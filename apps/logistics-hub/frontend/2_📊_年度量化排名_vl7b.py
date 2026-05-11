"""
📊 国家物流枢纽年度量化排名 — VL-7B 专用版
============================================
不覆盖任何已有文件。

架构：
  排名计算 → 直接调用 core/ranking_service.py（本地，无网络依赖）
  报告生成 → 调用 VL-7B API (端口 8001)
  结构化报告 → 直接调用 core/report_service.py（本地）
  提示词 → 前端可编辑，来自 prompt_templates_v2.py

启动：
  cd /root/autodl-tmp/Agent/scripts
  conda run -n agent --no-capture-output \
    streamlit run frontend/2_📊_年度量化排名_vl7b.py --server.port 8502
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ── 路径 ──────────────────────────────────────────────────────
ROOT = "/root/autodl-tmp/Agent"
SCRIPTS = os.path.join(ROOT, "scripts")
for p in [ROOT, SCRIPTS]:
    if p not in sys.path:
        sys.path.insert(0, p)

from core.ranking_service import calculate_ranking, load_indicator_config
from core.report_service import generate_report_payload
from prompt_templates_v2 import (
    MACRO_REPORT_PROMPT_V2,
    SINGLE_HUB_DIAGNOSIS_PROMPT_V2,
    FULL_RANKING_REPORT_PROMPT_V2,
)

# ── 常量 ──────────────────────────────────────────────────────
VL7B_API = "http://127.0.0.1:8001/api/v1"
OUTPUTS_RANK = os.path.join(ROOT, "outputs_rank")
OUTPUTS_API = os.path.join(ROOT, "outputs_api")
os.makedirs(OUTPUTS_RANK, exist_ok=True)
os.makedirs(OUTPUTS_API, exist_ok=True)

# ── 页面 ──────────────────────────────────────────────────────
st.set_page_config(page_title="📊 年度量化排名 (VL-7B)", page_icon="📊", layout="wide")
st.title("📊 国家物流枢纽年度量化排名")
st.caption("VL-7B bf16 全精度 | 提示词可编辑 | 直接调用 ranking_service")

# ── 工具函数 ──────────────────────────────────────────────────


@st.cache_data(show_spinner=False)
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    import io
    raw = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw), header=None)
    return pd.read_excel(io.BytesIO(raw), header=None)


def check_vl7b() -> dict:
    try:
        r = requests.get(f"{VL7B_API}/health", timeout=10)
        return r.json() if r.status_code == 200 else {"status": "error"}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def call_llm(prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
    r = requests.post(
        f"{VL7B_API}/generate",
        json={"prompt": prompt, "temperature": temperature, "max_tokens": max_tokens},
        timeout=600,
    )
    body = r.json()
    if r.status_code != 200:
        raise RuntimeError(str(body))
    return body.get("response") or body.get("message") or json.dumps(body, ensure_ascii=False)


def build_ranking_df(df_sorted: pd.DataFrame, hub_col: str) -> pd.DataFrame:
    rows = []
    for idx, row in df_sorted.iterrows():
        rows.append({
            "排名": int(idx + 1),
            "枢纽名称": str(row[hub_col]),
            "综合总分": round(float(row.get("总分", 0)), 4),
            "基础设施": round(float(row.get("S_基建", 0)), 4),
            "规模运行": round(float(row.get("S_运行", 0)), 4),
            "网络辐射": round(float(row.get("S_辐射", 0)), 4),
            "产业集聚": round(float(row.get("S_集聚", 0)), 4),
            "社会贡献": round(float(row.get("S_贡献", 0)), 4),
        })
    return pd.DataFrame(rows)


def analyze_hub(df_sorted: pd.DataFrame, hub_col: str, hub_name: str) -> Dict[str, Any]:
    matched = df_sorted[df_sorted[hub_col].astype(str).str.strip() == hub_name.strip()]
    if matched.empty:
        raise ValueError(f"未找到: {hub_name}")
    row = matched.iloc[0]
    rank = int(df_sorted.index[df_sorted[hub_col].astype(str).str.strip() == hub_name.strip()].tolist()[0] + 1)
    dims = {
        "基础设施": round(float(row.get("S_基建", 0)), 4),
        "规模运行": round(float(row.get("S_运行", 0)), 4),
        "网络辐射": round(float(row.get("S_辐射", 0)), 4),
        "产业集聚": round(float(row.get("S_集聚", 0)), 4),
        "社会贡献": round(float(row.get("S_贡献", 0)), 4),
    }
    sd = sorted(dims.items(), key=lambda x: x[1], reverse=True)
    return {
        "hub_name": hub_name, "rank": rank,
        "total_score": round(float(row.get("总分", 0)), 4),
        "dimension_scores": dims,
        "advantages": [k for k, _ in sd[:2]],
        "weaknesses": [k for k, _ in sd[-2:]],
    }


# ── 可视化 ────────────────────────────────────────────────────

def draw_radar(hub_name, dims):
    labels = list(dims.keys())
    vals = list(dims.values())
    maxes = [20, 30, 20, 20, 10]
    stats = np.array(vals) / np.array(maxes) * 100
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    sp = np.concatenate((stats, [stats[0]]))
    ap = np.concatenate((angles, [angles[0]]))
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.fill(ap, sp, color="#3b82f6", alpha=0.25)
    ax.plot(ap, sp, color="#1e40af", linewidth=2.5, marker="o")
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_yticklabels([])
    ax.set_ylim(0, 105)
    plt.title(f"📊 {hub_name}", size=13, pad=25)
    plt.tight_layout()
    return fig


def draw_bar(ranking_df, highlight=""):
    top = ranking_df.head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#ef4444" if n == highlight else "#3b82f6" for n in top["枢纽名称"]]
    bars = ax.barh(top["枢纽名称"], top["综合总分"], color=colors)
    ax.invert_yaxis()
    for bar, s in zip(bars, top["综合总分"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{s:.1f}", va="center", fontsize=9)
    ax.set_xlabel("综合总分")
    plt.title("🏆 全国枢纽排名 TOP 10", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


# ── 侧边栏 ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 设置")
    year = st.number_input("评价年度", 2021, 2035, 2023, 1)
    st.divider()

    st.header("🤖 提示词编辑区")
    st.caption("修改后即时生效，可反复调试。")

    st.subheader("📊 全榜报告 Prompt")
    full_prompt_tpl = st.text_area(
        "全榜报告（{all_hubs_text} 为数据占位符，{year} 为年度）",
        value=FULL_RANKING_REPORT_PROMPT_V2, height=280, key="full_p",
    )

    st.subheader("🌐 宏观报告 Prompt")
    macro_prompt_tpl = st.text_area(
        "宏观报告（{top_hubs_text} / {year} 占位符）",
        value=MACRO_REPORT_PROMPT_V2, height=280, key="macro_p",
    )

    st.subheader("🔍 单枢纽诊断 Prompt")
    single_prompt_tpl = st.text_area(
        "单枢纽诊断（{hub_info_text} 占位符）",
        value=SINGLE_HUB_DIAGNOSIS_PROMPT_V2, height=280, key="single_p",
    )

    st.divider()
    st.caption(f"VL-7B API: {VL7B_API}")

# ── 健康检查 ──────────────────────────────────────────────────
vl7b_info = check_vl7b()
if vl7b_info.get("status") == "ok":
    st.success(f"✅ VL-7B 就绪 | bf16 | {vl7b_info.get('gpu_memory_mb', '?')} MB")
else:
    st.warning(f"⚠️ VL-7B 不可用：{vl7b_info.get('error', vl7b_info)}（排名计算仍可用，报告生成需启动服务）")

# ── 上传 ──────────────────────────────────────────────────────
uploaded = st.file_uploader("📁 上传全国汇总台账 (Excel/CSV)", type=["xlsx", "xls", "csv"])
if uploaded is None:
    st.info("👆 请先上传数据文件。")
    st.stop()

df_raw = load_uploaded_file(uploaded)

# ══════════════════════════════════════════════════════════════
# Step 1: 排名
# ══════════════════════════════════════════════════════════════
st.header("🚀 Step 1：全量排名计算")
if st.button("🚀 计算综合排名", type="primary"):
    with st.spinner("调用 ranking_service ..."):
        try:
            df_sorted, hub_col, meta = calculate_ranking(df_raw)
            ranking_df = build_ranking_df(df_sorted, hub_col)
            st.session_state["df_sorted"] = df_sorted
            st.session_state["hub_col"] = hub_col
            st.session_state["meta"] = meta
            st.session_state["ranking_df"] = ranking_df
            st.success(f"✅ 完成，{len(ranking_df)} 家枢纽。配置版本：{meta.get('config_version')}")
        except Exception as e:
            st.error(f"失败：{e}")

ranking_df = st.session_state.get("ranking_df")
df_sorted = st.session_state.get("df_sorted")
hub_col = st.session_state.get("hub_col")
meta = st.session_state.get("meta")

if ranking_df is None or ranking_df.empty:
    st.stop()

if meta and meta.get("warning"):
    st.warning(f"⚠️ {meta['warning']}")

c1, c2, c3 = st.columns(3)
c1.metric("枢纽数", len(ranking_df))
c2.metric("配置版本", meta.get("config_version", "-"))
c3.metric("年度", year)

st.subheader("🏆 完整排名表")
st.dataframe(ranking_df, use_container_width=True, hide_index=True)

st.subheader("📈 Top 10")
st.pyplot(draw_bar(ranking_df))

st.download_button(
    "📥 排名 CSV", ranking_df.to_csv(index=False).encode("utf-8-sig"),
    f"ranking_{year}.csv", "text/csv",
)

# ══════════════════════════════════════════════════════════════
# Step 2: 单枢纽
# ══════════════════════════════════════════════════════════════
st.divider()
st.header("🔍 Step 2：单枢纽分析")

selected = st.selectbox("选择枢纽", ranking_df["枢纽名称"].tolist())
if not selected:
    st.stop()

ha = analyze_hub(df_sorted, hub_col, selected)

st.subheader(f"📌 {selected}")
cc1, cc2, cc3 = st.columns(3)
cc1.metric("排名", f"第 {ha['rank']} 名")
cc2.metric("总分", f"{ha['total_score']:.4f}")
cc3.metric("年度", year)
st.write(f"**优势：** {'、'.join(ha['advantages'])}　|　**短板：** {'、'.join(ha['weaknesses'])}")

st.pyplot(draw_radar(selected, ha["dimension_scores"]))

dim_df = pd.DataFrame([{"维度": k, "得分": v} for k, v in ha["dimension_scores"].items()]).set_index("维度")
st.bar_chart(dim_df)

# ══════════════════════════════════════════════════════════════
# Step 3: AI 报告
# ══════════════════════════════════════════════════════════════
st.divider()
st.header("🤖 Step 3：AI 报告生成")

tab_full, tab_macro, tab_single, tab_struct = st.tabs([
    "📋 全榜完整报告", "🌐 宏观报告", "🔍 单枢纽诊断", "📄 结构化报告(无需LLM)",
])

# ── Tab: 全榜 ──
with tab_full:
    st.subheader("📋 全国枢纽完整排名 + 逐个分析")
    all_text = ""
    for idx, row in ranking_df.iterrows():
        all_text += (
            f"第{row['排名']}名: {row['枢纽名称']} "
            f"(总分:{row['综合总分']:.2f} | 基建:{row['基础设施']:.2f} | "
            f"运行:{row['规模运行']:.2f} | 辐射:{row['网络辐射']:.2f} | "
            f"集聚:{row['产业集聚']:.2f} | 贡献:{row['社会贡献']:.2f})\n"
        )
    final_full = full_prompt_tpl.replace("{all_hubs_text}", all_text).replace("{year}", str(year))

    with st.expander("👁️ 预览 Prompt", expanded=False):
        st.code(final_full[:2000], language="text")

    if st.button("🚀 生成全榜报告", key="gen_full", type="primary"):
        with st.spinner("VL-7B 生成中（约 1-3 分钟）..."):
            try:
                st.session_state["full_report"] = call_llm(final_full, max_tokens=6000)
            except Exception as e:
                st.error(f"失败：{e}")

    if st.session_state.get("full_report"):
        st.markdown(st.session_state["full_report"])
        st.download_button(
            "📥 下载", st.session_state["full_report"],
            f"{year}_枢纽综合排名评估报告.md", "text/markdown",
        )
        if st.button("💾 保存到 outputs_rank/", key="save_full"):
            p = os.path.join(OUTPUTS_RANK, f"{year}_枢纽综合排名评估报告.md")
            with open(p, "w") as f: f.write(st.session_state["full_report"])
            st.success(f"✅ {p}")

# ── Tab: 宏观 ──
with tab_macro:
    st.subheader("🌐 宏观评估报告")
    top_text = ""
    for idx, row in ranking_df.head(10).iterrows():
        top_text += (
            f"第{row['排名']}名: {row['枢纽名称']} "
            f"(总分:{row['综合总分']:.2f} | 基建:{row['基础设施']:.2f} | "
            f"运行:{row['规模运行']:.2f} | 辐射:{row['网络辐射']:.2f} | "
            f"集聚:{row['产业集聚']:.2f} | 贡献:{row['社会贡献']:.2f})\n"
        )
    final_macro = macro_prompt_tpl.replace("{top_hubs_text}", top_text).replace("{year}", str(year))

    with st.expander("👁️ 预览 Prompt", expanded=False):
        st.code(final_macro[:2000], language="text")

    if st.button("🚀 生成宏观报告", key="gen_macro"):
        with st.spinner("VL-7B 生成中..."):
            try:
                st.session_state["macro_report"] = call_llm(final_macro)
            except Exception as e:
                st.error(f"失败：{e}")

    if st.session_state.get("macro_report"):
        st.markdown(st.session_state["macro_report"])
        st.download_button("📥 下载", st.session_state["macro_report"], f"{year}_宏观报告.md", "text/markdown")

# ── Tab: 单枢纽诊断 ──
with tab_single:
    st.subheader(f"🔍 {selected} 诊断专报")
    hi = (
        f"评估对象：{ha['hub_name']} | 排名：第{ha['rank']}名 | 总分：{ha['total_score']:.4f}\n"
        + "维度得分：\n"
        + "\n".join([f"- {k}：{v:.4f}" for k, v in ha["dimension_scores"].items()])
        + f"\n优势维度：{'、'.join(ha['advantages'])}"
        + f"\n短板维度：{'、'.join(ha['weaknesses'])}"
        + f"\n参评总数：{len(ranking_df)}"
    )
    final_single = single_prompt_tpl.replace("{hub_info_text}", hi)

    with st.expander("👁️ 预览 Prompt", expanded=False):
        st.code(final_single[:2000], language="text")

    if st.button("🚀 生成诊断专报", key="gen_single"):
        with st.spinner("VL-7B 生成中..."):
            try:
                st.session_state["single_report"] = call_llm(final_single)
                st.session_state["single_report_hub"] = selected
            except Exception as e:
                st.error(f"失败：{e}")

    if st.session_state.get("single_report"):
        st.markdown(st.session_state["single_report"])
        h = st.session_state.get("single_report_hub", selected)
        st.download_button("📥 下载", st.session_state["single_report"], f"{h}_诊断专报.md", "text/markdown")
        if st.button("💾 保存到 outputs_rank/", key="save_single"):
            p = os.path.join(OUTPUTS_RANK, f"{h}_国家级综合评价专报.md")
            with open(p, "w") as f: f.write(st.session_state["single_report"])
            st.success(f"✅ {p}")

# ── Tab: 结构化报告 ──
with tab_struct:
    st.subheader(f"📄 {selected} 结构化报告（report_service，无需 LLM）")
    if st.button("📄 生成结构化报告", key="gen_struct"):
        sr = generate_report_payload(
            hub_name=selected, year=year,
            rank=ha["rank"], total_score=ha["total_score"],
            dimension_scores=ha["dimension_scores"],
            advantages=ha["advantages"], weaknesses=ha["weaknesses"],
            dea_result=None,
        )
        st.session_state["struct_report"] = sr

    if st.session_state.get("struct_report"):
        sr = st.session_state["struct_report"]
        st.markdown(sr["markdown"])
        st.download_button("📥 下载", sr["markdown"], f"{year}_{selected}_report.md", "text/markdown")
        if st.button("💾 保存到 outputs_api/", key="save_struct"):
            p = os.path.join(OUTPUTS_API, f"{year}_{selected}_report.md")
            with open(p, "w") as f: f.write(sr["markdown"])
            st.success(f"✅ {p}")
