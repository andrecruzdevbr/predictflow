"""
Métricas de regressão e comparação entre modelos (sem valores hardcoded).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred devem ter o mesmo comprimento.")
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }


def metrics_table(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Monta DataFrame ordenado por MAE (critério principal)."""
    df = pd.DataFrame(list(rows))
    if df.empty:
        return df
    if "mae" in df.columns:
        df = df.sort_values("mae", ascending=True).reset_index(drop=True)
    return df


def print_model_comparison(df: pd.DataFrame) -> None:
    """Log amigável das métricas."""
    if df.empty:
        logger.warning("Nenhum resultado para comparar.")
        return
    logger.info("Comparação de modelos (ordenado por MAE):")
    with pd.option_context("display.max_columns", None, "display.width", 120):
        logger.info("\n%s", df.to_string(index=False))


def select_best(
    metrics_by_model: Mapping[str, Dict[str, float]],
    primary: str = "mae",
    secondary: str = "rmse",
) -> str:
    """
    Seleciona o melhor modelo com desempate por métrica secundária.
    """
    if not metrics_by_model:
        raise ValueError("metrics_by_model vazio.")

    scored: list[tuple[str, float, float]] = []
    for name, m in metrics_by_model.items():
        scored.append((name, float(m[primary]), float(m[secondary])))

    scored.sort(key=lambda x: (x[1], x[2]))
    best = scored[0][0]
    logger.info(
        "Melhor modelo por %s (desempate %s): %s",
        primary.upper(),
        secondary.upper(),
        best,
    )
    return best


def _print_saved_metrics(model_path: Path) -> None:
    import joblib

    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    artifact = joblib.load(model_path)
    metrics = artifact.get("metrics_all", {})
    rows = [{"modelo": k, **v} for k, v in metrics.items()]
    df = metrics_table(rows)
    print_model_comparison(df)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Exibe métricas salvas no artefato joblib.")
    ap.add_argument(
        "--model",
        type=Path,
        default=_ROOT / "models" / "modelo.pkl",
        help="Caminho para models/modelo.pkl",
    )
    args = ap.parse_args()
    _print_saved_metrics(args.model)
