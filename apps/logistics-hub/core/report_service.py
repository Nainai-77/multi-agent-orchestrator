from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional


def generate_report_payload(
    hub_name: str,
    year: int,
    rank: int,
    total_score: float,
    dimension_scores: Dict[str, float],
    advantages: List[str],
    weaknesses: List[str],
    dea_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sorted_dims = sorted(dimension_scores.items(), key=lambda x: x[1], reverse=True)
    top_text = "、".join(advantages) if advantages else "暂无"
    weak_text = "、".join(weaknesses) if weaknesses else "暂无"

    dea_text = "本次报告未纳入 DEA 效率测算结果。"
    if dea_result:
        eff = dea_result.get("efficiency")
        status = dea_result.get("status", "unknown")
        redundancy = dea_result.get("input_redundancy", {})
        shortage = dea_result.get("output_shortage", {})
        top_redundancy = sorted(redundancy.items(), key=lambda x: x[1], reverse=True)[:2]
        top_shortage = sorted(shortage.items(), key=lambda x: x[1], reverse=True)[:2]
        red_text = "、".join([f"{k}:{v}" for k, v in top_redundancy]) if top_redundancy else "无明显冗余"
        short_text = "、".join([f"{k}:{v}" for k, v in top_shortage]) if top_shortage else "无明显短缺"
        dea_text = (
            f"DEA测算状态为{status}，在当前样本与指标组合下效率值为{eff}。"
            f"模型未识别出更突出的投入冗余项：{red_text}；产出短缺项：{short_text}。"
            f" 该结果反映的是当前比较集合下的相对效率，正式结论仍建议结合分类型样本、指标口径与人工复核综合判断。"
        )

    markdown = f"""# {year}年度{hub_name}综合评价与诊断报告

## 一、基本结论
- 枢纽名称：{hub_name}
- 年度：{year}
- 综合排名：第{rank}名
- 综合总分：{total_score:.4f}
- 优势维度：{top_text}
- 短板维度：{weak_text}

## 二、维度得分
"""
    for k, v in sorted_dims:
        markdown += f"- {k}：{v:.4f}\n"

    markdown += f"""
## 三、综合判断
{hub_name}当前综合排名第{rank}，从维度表现看，优势主要体现在{top_text}，短板主要集中在{weak_text}。建议围绕短板维度优先补齐能力，同时保持优势维度的持续投入和制度化巩固。

## 四、效率诊断（DEA）
{dea_text}

## 五、建议措施
1. 围绕短板维度制定专项提升计划，明确年度目标、责任主体与考核口径。
2. 将综合排名结果与 DEA 结果结合使用，区分“规模不足”和“效率不足”两类问题。
3. 建议后续持续沉淀年度数据，形成跨年度对比、趋势分析与政策复盘机制。

---
报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    return {
        "title": f"{year}年度{hub_name}综合评价与诊断报告",
        "summary": f"{hub_name}当前排名第{rank}，优势维度为{top_text}，短板维度为{weak_text}。",
        "markdown": markdown,
    }
