from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import yaml

CONFIG_PATH = Path('/root/autodl-tmp/Agent/configs/indicator_config_v1_1.yaml')

DIMENSION_COLUMN_MAP = {
    'infrastructure': 'S_基建',
    'operation': 'S_运行',
    'network': 'S_辐射',
    'agglomeration': 'S_集聚',
    'contribution': 'S_贡献',
}


def load_indicator_config(path: str | Path = CONFIG_PATH) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _safe_to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce').fillna(0.0)


def _load_raw_df(file_or_df: Any) -> pd.DataFrame:
    if isinstance(file_or_df, pd.DataFrame):
        return file_or_df.copy()
    path = str(file_or_df)
    if path.lower().endswith('.csv'):
        try:
            return pd.read_csv(path, header=None, encoding='utf-8')
        except Exception:
            return pd.read_csv(path, header=None, encoding='gbk')
    return pd.read_excel(path, header=None)


def _build_headers(df: pd.DataFrame) -> pd.DataFrame:
    row1_metrics = df.iloc[1].ffill().astype(str).replace('nan', '')
    row2_years = df.iloc[2].fillna('').astype(str).replace('nan', '')
    new_cols: List[str] = []
    for m, y in zip(row1_metrics, row2_years):
        m = m.strip()
        y = y.strip()
        new_cols.append(f"{m}_{y}" if y else m)

    seen: Dict[str, int] = {}
    dedup_cols: List[str] = []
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


def _detect_hub_col(df_data: pd.DataFrame) -> str:
    hub_cols = [c for c in df_data.columns if '枢纽' in str(c) and '_' not in str(c) and 'dup' not in str(c)]
    return str(hub_cols[0] if hub_cols else df_data.columns[1])


def _match_columns(columns: List[str], keywords: List[str], year: int | None = None) -> List[str]:
    matched: List[str] = []
    for col in columns:
        col_text = str(col)
        if year is not None and f'_{year}' not in col_text:
            continue
        if any(keyword in col_text for keyword in keywords):
            matched.append(col_text)
    return matched


def _sum_columns(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    if not columns:
        return pd.Series(0.0, index=df.index, dtype=float)
    total = pd.Series(0.0, index=df.index, dtype=float)
    for col in columns:
        if col in df.columns:
            total += _safe_to_numeric(df[col])
    return total


def _score_max_ratio(df: pd.DataFrame, columns: List[str], points: float) -> pd.Series:
    values = _sum_columns(df, columns)
    max_val = float(values.max()) if not values.empty else 0.0
    if max_val <= 0:
        return pd.Series(0.0, index=df.index, dtype=float)
    return (values / max_val) * points


def _score_growth_ratio(
    df: pd.DataFrame,
    columns: List[str],
    compare_years: List[int],
    points: float,
    clip_range: List[float] | Tuple[float, float] | None = None,
) -> pd.Series:
    if len(compare_years) != 2:
        return pd.Series(0.0, index=df.index, dtype=float)
    y0, y1 = compare_years[0], compare_years[1]
    cols_y0 = [c for c in columns if f'_{y0}' in str(c)]
    cols_y1 = [c for c in columns if f'_{y1}' in str(c)]
    base = _sum_columns(df, cols_y0)
    current = _sum_columns(df, cols_y1)
    if base.empty or current.empty:
        return pd.Series(0.0, index=df.index, dtype=float)
    growth = (current - base) / base.replace(0, 1)
    if clip_range and len(clip_range) == 2:
        growth = growth.clip(lower=float(clip_range[0]), upper=float(clip_range[1]))
    max_g = float(growth.max()) if not growth.empty else 0.0
    if max_g <= 0:
        return pd.Series(0.0, index=df.index, dtype=float)
    return growth.clip(lower=0) / max_g * points


def _score_type_feature(df: pd.DataFrame, hub_col: str, columns: List[str], indicator: Dict[str, Any], points: float) -> pd.Series:
    type_rules = indicator.get('type_rules', {}) or {}
    result = pd.Series(0.0, index=df.index, dtype=float)
    for idx, row in df.iterrows():
        hub_name = str(row[hub_col])
        keywords = type_rules.get('default', [])
        for hub_type, type_keywords in type_rules.items():
            if hub_type == 'default':
                continue
            if hub_type in hub_name:
                keywords = type_keywords
                break
        matched = [c for c in columns if any(keyword in str(c) for keyword in keywords)]
        value = _sum_columns(df.loc[[idx]], matched)
        result.loc[idx] = float(value.iloc[0]) if not value.empty else 0.0

    max_val = float(result.max()) if not result.empty else 0.0
    if max_val <= 0:
        return pd.Series(0.0, index=df.index, dtype=float)
    return result / max_val * points


def _score_indicator(df: pd.DataFrame, hub_col: str, all_columns: List[str], indicator: Dict[str, Any]) -> pd.Series:
    points = float(indicator.get('points', 0) or 0)
    norm = indicator.get('norm', 'max_ratio')
    year = indicator.get('year')
    keywords = indicator.get('field_keywords', []) or []

    if indicator.get('type_rules'):
        year_columns = [c for c in all_columns if year is None or f'_{year}' in str(c)]
        return _score_type_feature(df, hub_col, year_columns, indicator, points)

    matched = _match_columns(all_columns, keywords, year=year)
    if norm == 'max_ratio':
        return _score_max_ratio(df, matched, points)
    if norm == 'growth_ratio':
        return _score_growth_ratio(
            df,
            [c for c in all_columns if any(keyword in str(c) for keyword in keywords)],
            compare_years=[int(y) for y in indicator.get('compare_years', [])],
            points=points,
            clip_range=indicator.get('clip'),
        )
    return pd.Series(0.0, index=df.index, dtype=float)


def _prepare_data(file_or_df: Any) -> Tuple[pd.DataFrame, str]:
    raw_df = _load_raw_df(file_or_df)
    df_data = _build_headers(raw_df)
    hub_col = _detect_hub_col(df_data)
    df_clean = df_data[df_data[hub_col].notna()].copy()
    df_clean = df_clean[~df_clean[hub_col].astype(str).str.contains(r'nan|None|^\s*$', regex=True)]
    return df_clean.reset_index(drop=True), hub_col


def calculate_ranking(file_or_df: Any) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """
    Config-driven ranking engine.

    This version no longer only挂接配置名，而是按 indicator_config_v1.yaml 的维度、指标、
    年份和归一化规则直接计算分值，作为正式落地前的工程化升级版。
    """
    config = load_indicator_config()
    df_clean, hub_col = _prepare_data(file_or_df)
    all_columns = [str(c) for c in df_clean.columns]

    for dim in config.get('ranking', {}).get('dimensions', []):
        dim_key = dim.get('key')
        dim_col = DIMENSION_COLUMN_MAP.get(dim_key, dim.get('name', dim_key))
        dim_score = pd.Series(0.0, index=df_clean.index, dtype=float)
        for indicator in dim.get('indicators', []) or []:
            dim_score += _score_indicator(df_clean, hub_col, all_columns, indicator)
        df_clean[dim_col] = dim_score.round(4)

    score_cols = [col for col in DIMENSION_COLUMN_MAP.values() if col in df_clean.columns]
    df_clean['总分'] = df_clean[score_cols].sum(axis=1).round(4)
    df_sorted = df_clean.sort_values(by='总分', ascending=False).reset_index(drop=True)

    governance = config.get('governance', {}) or {}
    meta = {
        'config_version': config.get('version', 'unknown'),
        'release_note': config.get('release_note', ''),
        'warning': '当前评分引擎已升级为配置驱动版本，但正式发布前仍需完成指标冻结、专家复核与回测校验。',
        'engine_mode': 'config_driven',
        'dimension_columns': score_cols,
        'freeze_status': governance.get('freeze_status'),
        'expert_review_status': governance.get('expert_review_status'),
        'backtest_status': governance.get('backtest_status'),
        'release_level': governance.get('release_level'),
        'mapping_status': governance.get('mapping_status'),
        'standard_source': governance.get('standard_source'),
    }
    return df_sorted, hub_col, meta
