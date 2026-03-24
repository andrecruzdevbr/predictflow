"""
Engenharia de atributos para modelos tabulares e metadados para séries temporais.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

DATE_COL = "data"
TARGET_COL = "clientes"


def add_temporal_trend(df: pd.DataFrame, date_col: str = DATE_COL) -> pd.DataFrame:
    """
    Tendência temporal determinística: índice 0..n-1 após ordenação.
    Captura crescimento/queda gradual não explicada por sazonalidade semanal.
    """
    out = df.sort_values(date_col).reset_index(drop=True)
    out["tendencia_temporal"] = np.arange(len(out), dtype=np.float64)
    return out


def cyclical_encoding(
    df: pd.DataFrame,
    col: str,
    period: int,
    suffix: str,
) -> pd.DataFrame:
    """Codificação seno/cosseno para variáveis cíclicas (evita descontinuidade 6->0)."""
    out = df.copy()
    x = 2 * np.pi * out[col].astype(float) / float(period)
    out[f"{suffix}_sin"] = np.sin(x)
    out[f"{suffix}_cos"] = np.cos(x)
    return out


def build_tabular_features(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
    include_cyclical: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constrói matriz de features para sklearn.

    Features:
    - dia_da_semana, mes, is_fim_de_semana (já no pré-processamento)
    - tendencia_temporal
    - opcional: sin/cos para dia da semana e mês
    """
    out = add_temporal_trend(df, date_col=date_col)

    feature_cols: List[str] = [
        "dia_da_semana",
        "mes",
        "is_fim_de_semana",
        "tendencia_temporal",
    ]

    if include_cyclical:
        out = cyclical_encoding(out, "dia_da_semana", 7, "dow")
        out = cyclical_encoding(out, "mes", 12, "month")
        feature_cols.extend(["dow_sin", "dow_cos", "month_sin", "month_cos"])

    missing = [c for c in feature_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Features ausentes após engenharia: {missing}")

    return out, feature_cols


def prophet_frame(df: pd.DataFrame, date_col: str = DATE_COL, target_col: str = TARGET_COL) -> pd.DataFrame:
    """DataFrame no formato exigido pelo Prophet (ds, y)."""
    out = df[[date_col, target_col]].copy()
    out = out.rename(columns={date_col: "ds", target_col: "y"})
    out["ds"] = pd.to_datetime(out["ds"])
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    return out.dropna(subset=["ds", "y"])


def future_feature_row(
    prediction_date: pd.Timestamp,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    include_cyclical: bool = True,
) -> pd.Series:
    """
    Monta uma linha de features para uma data pontual.
    Tendência = dias desde o início do período de treino (consistente para datas passadas e futuras).
    """
    prediction_date = pd.Timestamp(prediction_date).normalize()
    train_start = pd.Timestamp(train_start).normalize()
    pd.Timestamp(train_end).normalize()
    trend_value = float((prediction_date - train_start).days)

    dow = int(prediction_date.dayofweek)
    month = int(prediction_date.month)
    is_wknd = int(dow >= 5)

    row = {
        "dia_da_semana": dow,
        "mes": month,
        "is_fim_de_semana": is_wknd,
        "tendencia_temporal": trend_value,
    }

    if include_cyclical:
        x_d = 2 * np.pi * dow / 7.0
        x_m = 2 * np.pi * month / 12.0
        row["dow_sin"] = np.sin(x_d)
        row["dow_cos"] = np.cos(x_d)
        row["month_sin"] = np.sin(x_m)
        row["month_cos"] = np.cos(x_m)

    return pd.Series(row)


def align_feature_order(row: pd.Series, feature_names: Sequence[str]) -> np.ndarray:
    """Ordem consistente com o treinamento sklearn."""
    return np.array([float(row[k]) for k in feature_names], dtype=np.float64)


def predict_prophet_on_dates(model: Any, dates: pd.Series) -> np.ndarray:
    """Predições Prophet para uma série de datas (ds)."""
    future = pd.DataFrame({"ds": pd.to_datetime(dates)})
    fcst = model.predict(future)
    return np.asarray(fcst["yhat"], dtype=float)
