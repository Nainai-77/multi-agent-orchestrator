from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from core.indicator_mapper import DEA_FIELD_MAP, match_columns


def _safe_to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce').fillna(0.0)


def _build_headers(df: pd.DataFrame) -> pd.DataFrame:
    row1_metrics = df.iloc[1].ffill().astype(str).replace('nan', '')
    row2_years = df.iloc[2].fillna('').astype(str).replace('nan', '')
    new_cols = []
    for m, y in zip(row1_metrics, row2_years):
        m = m.strip()
        y = y.strip()
        new_cols.append(f"{m}_{y}" if y else m)
    seen = {}
    dedup_cols = []
    for c in new_cols:
        if c in seen:
            seen[c] += 1
            dedup_cols.append(f"{c}_dup{seen[c]}")
        else:
            seen[c] = 0
            dedup_cols.append(c)
    out = df.copy()
    out.columns = dedup_cols
    return out.iloc[3:].reset_index(drop=True)


def extract_dea_units(file_or_df: Any, year: int = 2023, hub_type: Optional[str] = None) -> List[Dict[str, Any]]:
    if isinstance(file_or_df, pd.DataFrame):
        df = file_or_df.copy()
    else:
        if str(file_or_df).lower().endswith('.csv'):
            df = pd.read_csv(file_or_df, header=None)
        else:
            df = pd.read_excel(file_or_df, header=None)

    df_data = _build_headers(df)
    hub_cols = [c for c in df_data.columns if '枢纽' in str(c) and '_' not in str(c) and 'dup' not in str(c)]
    hub_col = hub_cols[0] if hub_cols else df_data.columns[1]
    df_clean = df_data[df_data[hub_col].notna()].copy()
    df_clean = df_clean[~df_clean[hub_col].astype(str).str.contains(r'nan|None|^\s*$', regex=True)]

    if hub_type:
        df_clean = df_clean[df_clean[hub_col].astype(str).str.contains(hub_type, na=False)]

    columns = [str(c) for c in df_clean.columns]
    units: List[Dict[str, Any]] = []
    for _, row in df_clean.iterrows():
        inputs: Dict[str, float] = {}
        outputs: Dict[str, float] = {}
        for std_key, keywords in DEA_FIELD_MAP.items():
            matched = match_columns(columns, keywords, year=year)
            value = 0.0
            for col in matched:
                try:
                    value += float(_safe_to_numeric(pd.Series([row[col]])).iloc[0])
                except Exception:
                    continue
            if std_key in {'investment', 'land_area', 'operation_area', 'warehouse_area', 'rail_length', 'employees'}:
                inputs[std_key] = value
            else:
                outputs[std_key] = value
        units.append({
            'hub_name': str(row[hub_col]),
            'inputs': inputs,
            'outputs': outputs,
        })
    return units
