import pandas as pd
import numpy as np

# ==========================================================
# 1. 数学引擎核心逻辑 (遵循 2025 发改委评价体系)
# ==========================================================

def safe_to_numeric(data):
    """
    强力清洗函数：剥离单位(如'亿元')、处理非数字字符并填充空值
    """
    if isinstance(data, pd.DataFrame):
        return data.apply(lambda col: pd.to_numeric(col.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')).fillna(0.0)
    else:
        return pd.to_numeric(data.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce').fillna(0.0)

def calculate_all_hubs(file_or_df):
    """
    全量枢纽算分引擎
    """
    if isinstance(file_or_df, pd.DataFrame):
        df = file_or_df.copy()
    else:
        # 支持 CSV 或 Excel
        if str(file_or_df).endswith('.csv'):
            try: df = pd.read_csv(file_or_df, header=None, encoding='utf-8')
            except: df = pd.read_csv(file_or_df, header=None, encoding='gbk')
        else:
            df = pd.read_excel(file_or_df, header=None)

    # --- 解析复合表头 ---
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
            
    df.columns = dedup_cols
    df_data = df.iloc[3:].reset_index(drop=True)
    
    # 自动识别枢纽名称列
    hub_cols = [c for c in df_data.columns if '枢纽' in str(c) and '_' not in str(c) and 'dup' not in str(c)]
    hub_col = hub_cols[0] if hub_cols else df_data.columns[1]
    
    df_clean = df_data[df_data[hub_col].notna()].copy()
    df_clean = df_clean[~df_clean[hub_col].astype(str).str.contains(r'nan|None|^\s*$', regex=True)]
    
    cols_22 = [str(c) for c in df_clean.columns if '2022' in str(c)]
    cols_23 = [str(c) for c in df_clean.columns if '2023' in str(c)]

    # --- 归一化打分工具函数 ---
    def get_norm_score(keyword, cols_list, max_pts):
        matched = [c for c in cols_list if keyword in c]
        if not matched: return pd.Series(0.0, index=df_clean.index)
        val_series = pd.Series(0.0, index=df_clean.index)
        for c in matched: 
            val_series += safe_to_numeric(df_clean[c])
        max_val = val_series.max()
        if max_val <= 0: return pd.Series(0.0, index=df_clean.index)
        return (val_series / max_val) * max_pts

    def get_growth_score(keyword, max_pts):
        c23 = [c for c in cols_23 if keyword in c]
        c22 = [c for c in cols_22 if keyword in c]
        if not c23 or not c22: return pd.Series(0.0, index=df_clean.index)
        v23, v22 = safe_to_numeric(df_clean[c23[0]]), safe_to_numeric(df_clean[c22[0]])
        growth = (v23 - v22) / v22.replace(0, 1)
        growth = growth.clip(lower=-0.5, upper=2.0) 
        max_g = growth.max()
        return (growth / max_g).clip(lower=0) * max_pts if max_g > 0 else pd.Series(0.0, index=df_clean.index)

    # --- 五维体系计算 ---
    # 1. 基础设施 (30分)
    score_infra = get_norm_score('投资总额', cols_23, 15) + get_norm_score('运营面积', cols_23, 15)

    # 2. 运行规模 (30分)
    score_scale = (get_norm_score('吞吐量', cols_23, 10) + get_growth_score('吞吐量', 5) + 
                   get_norm_score('物流业务总收入', cols_23, 10) + get_growth_score('物流业务总收入', 5))
    
    # 3. 核心业务与多式联运 (20分)
    type_score = pd.Series(0.0, index=df_clean.index)
    for idx, row in df_clean.iterrows():
        name = str(row[hub_col])
        if '港口型' in name: v = safe_to_numeric(df_clean.loc[[idx], [c for c in cols_23 if '铁水' in c or '水水' in c]]).sum(axis=1)
        elif '陆港型' in name: v = safe_to_numeric(df_clean.loc[[idx], [c for c in cols_23 if '班列' in c]]).sum(axis=1)
        else: v = safe_to_numeric(df_clean.loc[[idx], [c for c in cols_23 if '交易额' in c or '入驻' in c]]).sum(axis=1)
        type_score[idx] = v.values[0] if len(v) > 0 else 0
    
    score_core = (type_score / type_score.max() * 10).fillna(0) + get_norm_score('辐射范围', cols_23, 5) + get_norm_score('城市', cols_23, 5)

    # 4. 集聚效应 (10分)
    score_agg = get_norm_score('企业', cols_23, 5) + get_norm_score('库房', cols_23, 5)
    
    # 5. 社会贡献 (10分)
    score_soc = get_norm_score('税收', cols_23, 5) + get_norm_score('从业人员', cols_23, 5)

    # --- 汇总结果 ---
    df_clean['S_基建(30)'] = score_infra.round(2)
    df_clean['S_规模(30)'] = score_scale.round(2)
    df_clean['S_核心(20)'] = score_core.round(2)
    df_clean['S_集聚(10)'] = score_agg.round(2)
    df_clean['S_贡献(10)'] = score_soc.round(2)
    df_clean['总分'] = (score_infra + score_scale + score_core + score_agg + score_soc).round(2)

    return df_clean.sort_values(by='总分', ascending=False).reset_index(drop=True), hub_col

def calculate_single_hub(df_sorted, target_hub):
    """
    单体枢纽深度定位函数
    """
    hub_cols = [c for c in df_sorted.columns if '枢纽' in str(c) and '_' not in str(c) and 'dup' not in str(c)]
    hub_col = hub_cols[0] if hub_cols else df_sorted.columns[1]
    
    target_row = df_sorted[df_sorted[hub_col].astype(str).str.strip() == str(target_hub).strip()]
    if target_row.empty: 
        raise ValueError(f"未找到目标 '{target_hub}'")
        
    rank = df_sorted.index[df_sorted[hub_col].astype(str).str.strip() == str(target_hub).strip()].tolist()[0] + 1
    return target_row.iloc[0], rank, target_row.iloc[0][hub_col], df_sorted, hub_col