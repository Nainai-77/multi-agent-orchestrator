from __future__ import annotations

from typing import Dict, List

DEA_FIELD_MAP: Dict[str, List[str]] = {
    "investment": ["投资总额"],
    "land_area": ["实际占地面积"],
    "operation_area": ["物流运营面积"],
    "warehouse_area": ["库房建筑面积"],
    "rail_length": ["铁路专用线总有效长", "铁路专用线"],
    "employees": ["从业人员"],
    "throughput": ["货物吞吐量"],
    "container_throughput": ["集装箱吞吐量"],
    "logistics_revenue": ["物流业务总收入"],
    "tax": ["税收"],
    "radiation_cities": ["地级及以上城市", "城市"],
    "intermodal_volume": ["铁水联运", "水水中转"],
    "train_count": ["班列"],
    "air_cargo": ["航空邮货吞吐量"],
    "route_count": ["货运航线数量", "航空货运航线数量"],
}


def match_columns(columns: List[str], keywords: List[str], year: int | None = None) -> List[str]:
    matched = []
    year_text = f"_{year}年" if year else None
    for col in columns:
        if year_text and year_text not in str(col):
            continue
        if any(keyword in str(col) for keyword in keywords):
            matched.append(str(col))
    return matched
