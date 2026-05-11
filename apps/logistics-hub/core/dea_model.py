"""
DEA model service for National Logistics Hub evaluation.

Supports CCR/BCC and input/output orientation using scipy.optimize.linprog.
This module is deliberately independent from LLM/report generation so it can be
exposed as a stable business API.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Literal, Optional

import numpy as np
from scipy.optimize import linprog

DEAModelType = Literal["CCR", "BCC"]
DEAOrientation = Literal["input", "output"]


@dataclass
class DEAResult:
    dmu: str
    efficiency: float
    model: str
    orientation: str
    status: str
    returns_to_scale: Optional[str]
    lambdas: Dict[str, float]
    input_redundancy: Dict[str, float]
    output_shortage: Dict[str, float]
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _as_positive_matrix(records: List[Dict[str, Any]], keys: List[str], group: str) -> np.ndarray:
    values = []
    for rec in records:
        row = []
        data = rec.get(group, {}) or {}
        for key in keys:
            try:
                val = float(data.get(key, 0) or 0)
            except Exception:
                val = 0.0
            # DEA cannot handle negative input/output in the common radial model.
            row.append(max(val, 0.0))
        values.append(row)
    arr = np.asarray(values, dtype=float)
    return arr


def _infer_rts(lambda_sum: float, model: str, tol: float = 1e-5) -> Optional[str]:
    """Infer returns to scale for CCR reference solution; BCC constrains sum(lambda)=1."""
    if model.upper() == "BCC":
        return None
    if lambda_sum > 1 + tol:
        return "DRS"  # decreasing returns to scale
    if lambda_sum < 1 - tol:
        return "IRS"  # increasing returns to scale
    return "CRS"      # constant returns to scale


def calculate_dea(
    decision_units: List[Dict[str, Any]],
    input_keys: List[str],
    output_keys: List[str],
    model: DEAModelType = "BCC",
    orientation: DEAOrientation = "input",
    dmu_name_key: str = "hub_name",
    epsilon: float = 1e-9,
) -> List[Dict[str, Any]]:
    """
    Calculate DEA efficiency for a list of DMUs.

    Input-oriented model:
        min theta
        s.t. Xλ <= theta*x0
             Yλ >= y0
             sum(λ)=1 for BCC
             λ >= 0

    Output-oriented model:
        max phi
        s.t. Xλ <= x0
             Yλ >= phi*y0
             sum(λ)=1 for BCC
             λ >= 0
        reported efficiency = 1 / phi, in (0, 1].
    """
    if not decision_units:
        return []
    if not input_keys:
        raise ValueError("input_keys cannot be empty")
    if not output_keys:
        raise ValueError("output_keys cannot be empty")

    model = model.upper()  # type: ignore[assignment]
    orientation = orientation.lower()  # type: ignore[assignment]
    if model not in {"CCR", "BCC"}:
        raise ValueError("model must be CCR or BCC")
    if orientation not in {"input", "output"}:
        raise ValueError("orientation must be input or output")

    names = [str(d.get(dmu_name_key) or d.get("dmu") or f"DMU_{i+1}") for i, d in enumerate(decision_units)]
    X = _as_positive_matrix(decision_units, input_keys, "inputs")
    Y = _as_positive_matrix(decision_units, output_keys, "outputs")

    # Replace all-zero rows/columns with epsilon to avoid infeasible meaningless ratios.
    X = np.where(X <= 0, epsilon, X)
    Y = np.where(Y <= 0, epsilon, Y)

    n = len(decision_units)
    results: List[DEAResult] = []

    for i in range(n):
        x0 = X[i]
        y0 = Y[i]

        # variables: lambda_1..lambda_n + radial_var(theta or phi)
        var_count = n + 1
        radial_idx = n

        if orientation == "input":
            c = np.zeros(var_count)
            c[radial_idx] = 1.0  # min theta

            A_ub = []
            b_ub = []
            # Xλ - theta*x0 <= 0
            for k in range(len(input_keys)):
                row = np.zeros(var_count)
                row[:n] = X[:, k]
                row[radial_idx] = -x0[k]
                A_ub.append(row)
                b_ub.append(0.0)
            # -Yλ <= -y0
            for r in range(len(output_keys)):
                row = np.zeros(var_count)
                row[:n] = -Y[:, r]
                A_ub.append(row)
                b_ub.append(-y0[r])

            bounds = [(0, None)] * n + [(0, 1)]
        else:
            c = np.zeros(var_count)
            c[radial_idx] = -1.0  # max phi == min -phi

            A_ub = []
            b_ub = []
            # Xλ <= x0
            for k in range(len(input_keys)):
                row = np.zeros(var_count)
                row[:n] = X[:, k]
                A_ub.append(row)
                b_ub.append(x0[k])
            # -Yλ + phi*y0 <= 0
            for r in range(len(output_keys)):
                row = np.zeros(var_count)
                row[:n] = -Y[:, r]
                row[radial_idx] = y0[r]
                A_ub.append(row)
                b_ub.append(0.0)

            bounds = [(0, None)] * n + [(1, None)]

        A_eq = None
        b_eq = None
        if model == "BCC":
            A_eq = [np.r_[np.ones(n), 0.0]]
            b_eq = [1.0]

        res = linprog(
            c,
            A_ub=np.asarray(A_ub),
            b_ub=np.asarray(b_ub),
            A_eq=np.asarray(A_eq) if A_eq is not None else None,
            b_eq=np.asarray(b_eq) if b_eq is not None else None,
            bounds=bounds,
            method="highs",
        )

        if not res.success:
            results.append(DEAResult(
                dmu=names[i], efficiency=0.0, model=model, orientation=orientation,
                status="failed", returns_to_scale=None, lambdas={},
                input_redundancy={}, output_shortage={}, message=res.message,
            ))
            continue

        lambdas = np.asarray(res.x[:n])
        radial = float(res.x[radial_idx])
        if orientation == "input":
            efficiency = max(0.0, min(1.0, radial))
            projected_x = X.T @ lambdas
            projected_y = Y.T @ lambdas
            input_redundancy_values = np.maximum(radial * x0 - projected_x, 0)
            output_shortage_values = np.maximum(projected_y - y0, 0)
        else:
            phi = max(radial, 1.0)
            efficiency = max(0.0, min(1.0, 1.0 / phi))
            projected_x = X.T @ lambdas
            projected_y = Y.T @ lambdas
            input_redundancy_values = np.maximum(x0 - projected_x, 0)
            output_shortage_values = np.maximum(projected_y - phi * y0, 0)

        lambda_sum = float(lambdas.sum())
        results.append(DEAResult(
            dmu=names[i],
            efficiency=round(float(efficiency), 6),
            model=model,
            orientation=orientation,
            status="success",
            returns_to_scale=_infer_rts(lambda_sum, model),
            lambdas={names[j]: round(float(v), 6) for j, v in enumerate(lambdas) if v > 1e-6},
            input_redundancy={input_keys[k]: round(float(v), 6) for k, v in enumerate(input_redundancy_values)},
            output_shortage={output_keys[k]: round(float(v), 6) for k, v in enumerate(output_shortage_values)},
        ))

    return [r.to_dict() for r in results]
