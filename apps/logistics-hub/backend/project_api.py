from __future__ import annotations

import io
import os
import sys
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

ROOT = "/root/autodl-tmp/Agent"
if ROOT not in sys.path:
    sys.path.append(ROOT)
if os.path.join(ROOT, "scripts") not in sys.path:
    sys.path.append(os.path.join(ROOT, "scripts"))

from core.dea_model import calculate_dea  # noqa: E402
from core.dea_prep import extract_dea_units  # noqa: E402
from core.output_store import save_report  # noqa: E402
from core.ranking_service import calculate_ranking, load_indicator_config  # noqa: E402
from core.report_service import generate_report_payload  # noqa: E402

app = FastAPI(title="国家物流枢纽评价业务API", version="1.2.0")

DEFAULT_DEA_DATASET = "/root/autodl-tmp/Agent/data/2023年枢纽年度评价数据汇总表（含2021-2023年数据） - 副本.xlsx"


class DEAUnit(BaseModel):
    hub_name: str
    inputs: Dict[str, float]
    outputs: Dict[str, float]


class DEARequest(BaseModel):
    model: Literal["CCR", "BCC"] = "BCC"
    orientation: Literal["input", "output"] = "input"
    input_keys: List[str] = Field(..., min_length=1)
    output_keys: List[str] = Field(..., min_length=1)
    decision_units: List[DEAUnit] = Field(..., min_length=2)


class DEARunRequest(BaseModel):
    dataset_path: str = DEFAULT_DEA_DATASET
    year: int = 2023
    hub_type: Optional[str] = None
    model: Literal["CCR", "BCC"] = "BCC"
    orientation: Literal["input", "output"] = "input"
    input_keys: Optional[List[str]] = None
    output_keys: Optional[List[str]] = None
    include_ranking: bool = True


class RankingRow(BaseModel):
    rank: int
    hub_name: str
    total_score: float
    scores: Dict[str, float]


def _load_tabular_upload(file: UploadFile, raw: bytes) -> pd.DataFrame:
    if not file.filename or not file.filename.lower().endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(status_code=400, detail="Only xlsx/xls/csv files are supported")
    try:
        if file.filename.lower().endswith(".csv"):
            return pd.read_csv(io.BytesIO(raw), header=None)
        return pd.read_excel(io.BytesIO(raw), header=None)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"failed to parse uploaded file: {exc}") from exc


def _load_tabular_path(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"dataset not found: {path}")
    if not path.lower().endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(status_code=400, detail="Only xlsx/xls/csv files are supported")
    try:
        if path.lower().endswith(".csv"):
            return pd.read_csv(path, header=None)
        return pd.read_excel(path, header=None)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"failed to parse dataset: {exc}") from exc


def _default_dea_preset() -> Dict[str, List[str]]:
    return {
        "input_keys": ["investment", "land_area", "warehouse_area", "employees"],
        "output_keys": ["throughput", "logistics_revenue", "tax", "radiation_cities"],
    }


def _get_dea_preset(hub_name: str, config: Dict[str, Any]) -> Dict[str, List[str]]:
    presets = ((config.get("dea") or {}).get("presets") or {})
    if "港口型" in hub_name and presets.get("港口型"):
        return presets["港口型"]
    if "陆港型" in hub_name and presets.get("陆港型"):
        return presets["陆港型"]
    if "空港型" in hub_name and presets.get("空港型"):
        return presets["空港型"]
    return presets.get("common", _default_dea_preset())


def _get_dea_preset_by_type(hub_type: Optional[str], config: Dict[str, Any]) -> Dict[str, List[str]]:
    presets = ((config.get("dea") or {}).get("presets") or {})
    if hub_type and presets.get(hub_type):
        return presets[hub_type]
    return presets.get("common", _default_dea_preset())


def _ranking_rows_from_df(df_sorted: pd.DataFrame, hub_col: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, row in df_sorted.iterrows():
        rows.append(RankingRow(
            rank=int(idx + 1),
            hub_name=str(row[hub_col]),
            total_score=round(float(row.get("总分", 0)), 4),
            scores={
                "infrastructure": round(float(row.get("S_基建", 0)), 4),
                "operation": round(float(row.get("S_运行", 0)), 4),
                "network": round(float(row.get("S_辐射", 0)), 4),
                "agglomeration": round(float(row.get("S_集聚", 0)), 4),
                "contribution": round(float(row.get("S_贡献", 0)), 4),
            },
        ).model_dump())
    return rows


def _merge_dea_with_ranking(results: List[Dict[str, Any]], ranking_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranking_map = {str(x["hub_name"]).strip(): x for x in ranking_rows}
    merged: List[Dict[str, Any]] = []
    for item in results:
        hub_name = str(item.get("dmu", "")).strip()
        rank_info = ranking_map.get(hub_name, {})
        merged.append({
            "hub_name": hub_name,
            "rank": rank_info.get("rank"),
            "total_score": rank_info.get("total_score"),
            "scores": rank_info.get("scores"),
            **item,
        })
    return merged


def _analyze_hub_from_df(df_raw: pd.DataFrame, hub_name: str) -> Dict[str, Any]:
    df_sorted, hub_col, meta = calculate_ranking(df_raw)
    matched = df_sorted[df_sorted[hub_col].astype(str).str.strip() == hub_name.strip()]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"hub not found: {hub_name}")
    row = matched.iloc[0]
    rank = int(df_sorted.index[df_sorted[hub_col].astype(str).str.strip() == hub_name.strip()].tolist()[0] + 1)
    dims = {
        "基础设施": float(row.get("S_基建", 0)),
        "规模运行": float(row.get("S_运行", 0)),
        "网络辐射": float(row.get("S_辐射", 0)),
        "产业集聚": float(row.get("S_集聚", 0)),
        "社会贡献": float(row.get("S_贡献", 0)),
    }
    sorted_dims = sorted(dims.items(), key=lambda x: x[1], reverse=True)
    return {
        "hub_name": hub_name,
        "rank": rank,
        "total_score": round(float(row.get("总分", 0)), 4),
        "dimension_scores": {k: round(v, 4) for k, v in dims.items()},
        "advantages": [k for k, _ in sorted_dims[:2]],
        "weaknesses": [k for k, _ in sorted_dims[-2:]],
        "summary": f"{hub_name}当前排名第{rank}，优势维度为{sorted_dims[0][0]}、{sorted_dims[1][0]}，短板维度为{sorted_dims[-2][0]}、{sorted_dims[-1][0]}。",
        "config_version": meta.get("config_version"),
        "warning": meta.get("warning"),
        "freeze_status": meta.get("freeze_status"),
        "expert_review_status": meta.get("expert_review_status"),
        "backtest_status": meta.get("backtest_status"),
        "release_level": meta.get("release_level"),
    }


@app.get("/api/v1/health")
def health() -> Dict[str, Any]:
    return {"code": 0, "message": "ok", "service": "hub-evaluation-api"}


@app.post("/api/v1/ranking/calculate")
async def ranking_calculate(file: UploadFile = File(...), year: int = Form(2023)) -> Dict[str, Any]:
    raw = await file.read()
    df_raw = _load_tabular_upload(file, raw)
    try:
        df_sorted, hub_col, meta = calculate_ranking(df_raw)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ranking calculation failed: {exc}") from exc

    rows = _ranking_rows_from_df(df_sorted, hub_col)
    return {
        "code": 0,
        "message": "success",
        "data": {
            "year": year,
            "total_hubs": len(rows),
            "ranking": rows,
            "config_version": meta.get("config_version"),
            "warning": meta.get("warning"),
            "release_note": meta.get("release_note"),
            "freeze_status": meta.get("freeze_status"),
            "expert_review_status": meta.get("expert_review_status"),
            "backtest_status": meta.get("backtest_status"),
            "release_level": meta.get("release_level"),
            "mapping_status": meta.get("mapping_status"),
            "standard_source": meta.get("standard_source"),
        },
    }


@app.post("/api/v1/dea/extract")
async def dea_extract(file: UploadFile = File(...), year: int = Form(2023), hub_type: Optional[str] = Form(None)) -> Dict[str, Any]:
    raw = await file.read()
    df_raw = _load_tabular_upload(file, raw)
    try:
        units = extract_dea_units(df_raw, year=year, hub_type=hub_type)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DEA extract failed: {exc}") from exc
    return {
        "code": 0,
        "message": "success",
        "data": {
            "year": year,
            "hub_type": hub_type,
            "total_units": len(units),
            "decision_units": units,
        },
    }


@app.post("/api/v1/dea/calculate")
def dea_calculate(req: DEARequest) -> Dict[str, Any]:
    try:
        results = calculate_dea(
            decision_units=[u.model_dump() for u in req.decision_units],
            input_keys=req.input_keys,
            output_keys=req.output_keys,
            model=req.model,
            orientation=req.orientation,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DEA calculation failed: {exc}") from exc

    return {
        "code": 0,
        "message": "success",
        "data": {
            "model": req.model,
            "orientation": req.orientation,
            "input_keys": req.input_keys,
            "output_keys": req.output_keys,
            "results": results,
        },
    }


@app.post("/api/v1/dea/run")
def dea_run(req: DEARunRequest) -> Dict[str, Any]:
    try:
        df_raw = _load_tabular_path(req.dataset_path)
        config = load_indicator_config()
        preset = _get_dea_preset_by_type(req.hub_type, config)
        input_keys = req.input_keys or preset.get("input_keys") or _default_dea_preset()["input_keys"]
        output_keys = req.output_keys or preset.get("output_keys") or _default_dea_preset()["output_keys"]

        decision_units = extract_dea_units(df_raw, year=req.year, hub_type=req.hub_type)
        if len(decision_units) < 2:
            raise HTTPException(status_code=400, detail="DEA requires at least 2 decision units after filtering")

        results = calculate_dea(
            decision_units=decision_units,
            input_keys=input_keys,
            output_keys=output_keys,
            model=req.model,
            orientation=req.orientation,
        )

        ranking_rows: List[Dict[str, Any]] = []
        ranking_meta: Dict[str, Any] = {}
        merged_results = results
        if req.include_ranking:
            df_sorted, hub_col, meta = calculate_ranking(df_raw)
            ranking_rows = _ranking_rows_from_df(df_sorted, hub_col)
            ranking_meta = {
                "config_version": meta.get("config_version"),
                "warning": meta.get("warning"),
                "release_note": meta.get("release_note"),
                "freeze_status": meta.get("freeze_status"),
                "expert_review_status": meta.get("expert_review_status"),
                "backtest_status": meta.get("backtest_status"),
                "release_level": meta.get("release_level"),
                "mapping_status": meta.get("mapping_status"),
                "standard_source": meta.get("standard_source"),
            }
            merged_results = _merge_dea_with_ranking(results, ranking_rows)

        return {
            "code": 0,
            "message": "success",
            "data": {
                "dataset_path": req.dataset_path,
                "year": req.year,
                "hub_type": req.hub_type,
                "model": req.model,
                "orientation": req.orientation,
                "input_keys": input_keys,
                "output_keys": output_keys,
                "total_units": len(decision_units),
                "decision_units": decision_units,
                "results": results,
                "merged_results": merged_results,
                "ranking": ranking_rows,
                **ranking_meta,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DEA run failed: {exc}") from exc


@app.post("/api/v1/hub/analyze")
async def hub_analyze(file: UploadFile = File(...), hub_name: str = Form(...), year: int = Form(2023)) -> Dict[str, Any]:
    raw = await file.read()
    df_raw = _load_tabular_upload(file, raw)
    try:
        result = _analyze_hub_from_df(df_raw, hub_name)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"hub analysis failed: {exc}") from exc

    return {
        "code": 0,
        "message": "success",
        "data": {
            "hub_name": hub_name,
            "year": year,
            **result,
        },
    }


@app.post("/api/v1/report/generate")
async def report_generate(
    file: UploadFile = File(...),
    hub_name: str = Form(...),
    year: int = Form(2023),
    include_dea: bool = Form(True),
    dea_model: Literal["CCR", "BCC"] = Form("BCC"),
    dea_orientation: Literal["input", "output"] = Form("input"),
) -> Dict[str, Any]:
    raw = await file.read()
    df_raw = _load_tabular_upload(file, raw)
    try:
        hub_result = _analyze_hub_from_df(df_raw, hub_name)
        dea_result = None
        if include_dea:
            config = load_indicator_config()
            preset = _get_dea_preset(hub_name, config)
            hub_type = None
            for type_name in ["港口型", "陆港型", "空港型"]:
                if type_name in hub_name:
                    hub_type = type_name
                    break
            units = extract_dea_units(df_raw, year=year, hub_type=hub_type)
            input_keys = preset.get("input_keys", _default_dea_preset()["input_keys"])
            output_keys = preset.get("output_keys", _default_dea_preset()["output_keys"])
            dea_results = calculate_dea(units, input_keys=input_keys, output_keys=output_keys, model=dea_model, orientation=dea_orientation)
            dea_result = next((x for x in dea_results if x.get("dmu") == hub_name), None)
        report_payload = generate_report_payload(
            hub_name=hub_name,
            year=year,
            rank=hub_result["rank"],
            total_score=hub_result["total_score"],
            dimension_scores=hub_result["dimension_scores"],
            advantages=hub_result["advantages"],
            weaknesses=hub_result["weaknesses"],
            dea_result=dea_result,
        )
        paths = save_report(report_payload, hub_name=hub_name, year=year)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"report generation failed: {exc}") from exc

    return {
        "code": 0,
        "message": "success",
        "data": {
            "hub_name": hub_name,
            "year": year,
            "title": report_payload["title"],
            "summary": report_payload["summary"],
            "markdown": report_payload["markdown"],
            "dea_result": dea_result,
            **paths,
        },
    }
