"""
Treinamento de múltiplos modelos, comparação por MAE/RMSE e persistência com joblib.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.evaluate import compute_regression_metrics, print_model_comparison, select_best
from src.feature_engineering import (
    DATE_COL,
    TARGET_COL,
    build_tabular_features,
    predict_prophet_on_dates,
    prophet_frame,
)
from src.preprocessing import PreprocessConfig, load_and_preprocess
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_DATA = _ROOT / "data" / "dados.csv"
DEFAULT_MODEL = _ROOT / "models" / "modelo.pkl"


def time_series_split(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split temporal (últimos `test_ratio` registros como teste)."""
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    n_test = max(1, int(np.ceil(n * test_ratio)))
    train = df.iloc[: n - n_test].copy()
    test = df.iloc[n - n_test :].copy()
    logger.info(
        "Split temporal: train=%s | test=%s (%.0f%% holdout)",
        len(train),
        len(test),
        100 * test_ratio,
    )
    return train, test


def _new_sklearn_estimator(name: str) -> Any:
    if name == "linear_regression":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Modelo sklearn desconhecido: {name}")


def train_sklearn_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_names: list[str],
) -> Dict[str, Any]:
    fitted: Dict[str, Any] = {}
    for name in ("linear_regression", "random_forest"):
        est = _new_sklearn_estimator(name)
        est.fit(X_train[feature_names], y_train)
        fitted[name] = est
    return fitted


def refit_sklearn_on_full(
    name: str,
    full_fe: pd.DataFrame,
    y_full: np.ndarray,
    feature_names: list[str],
) -> Any:
    est = _new_sklearn_estimator(name)
    est.fit(full_fe[feature_names], y_full)
    return est


def train_prophet(train_df: pd.DataFrame) -> Prophet:
    pf = prophet_frame(train_df)
    m = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    m.fit(pf)
    return m


def predict_sklearn(model: Any, X: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    return np.asarray(model.predict(X[feature_names]), dtype=float)


def build_artifact(
    best_name: str,
    final_model: Any,
    feature_names: list[str],
    train_meta: Dict[str, Any],
    metrics: Dict[str, Dict[str, float]],
    quantiles: Dict[str, float],
) -> Dict[str, Any]:
    """Empacota modelo final (retreinado em todo o histórico) + metadados."""
    return {
        "winner": best_name,
        "model": final_model,
        "feature_names": feature_names,
        "is_prophet": best_name == "prophet",
        "train_meta": train_meta,
        "metrics_all": metrics,
        "business_thresholds": quantiles,
    }


def compute_quantiles_from_train(y: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    return {
        "q25": float(np.quantile(y, 0.25)),
        "q50": float(np.quantile(y, 0.50)),
        "q75": float(np.quantile(y, 0.75)),
        "mean": float(np.mean(y)),
        "std": float(np.std(y)),
    }


def train_pipeline(
    data_path: Path,
    model_out: Path,
    test_ratio: float = 0.2,
) -> Dict[str, Any]:
    df = load_and_preprocess(data_path, PreprocessConfig())
    train_df, test_df = time_series_split(df, test_ratio=test_ratio)

    train_fe, feature_names = build_tabular_features(train_df, include_cyclical=True)
    test_fe, _ = build_tabular_features(test_df, include_cyclical=True)

    y_train = train_fe[TARGET_COL].to_numpy(dtype=float)
    y_test = test_fe[TARGET_COL].to_numpy(dtype=float)

    sklearn_models = train_sklearn_models(train_fe, y_train, feature_names)
    prophet_model = train_prophet(train_df)

    preds: Dict[str, np.ndarray] = {
        "linear_regression": predict_sklearn(sklearn_models["linear_regression"], test_fe, feature_names),
        "random_forest": predict_sklearn(sklearn_models["random_forest"], test_fe, feature_names),
        "prophet": predict_prophet_on_dates(prophet_model, test_fe[DATE_COL]),
    }

    metrics: Dict[str, Dict[str, float]] = {}
    for name, yhat in preds.items():
        metrics[name] = compute_regression_metrics(y_test, yhat)

    rows = [{"modelo": k, **v} for k, v in metrics.items()]
    df_cmp = pd.DataFrame(rows)
    print_model_comparison(df_cmp)

    metrics_by_model = {r["modelo"]: {"mae": r["mae"], "rmse": r["rmse"]} for r in rows}
    best = select_best(metrics_by_model, primary="mae", secondary="rmse")

    # Retreina o vencedor em TODO o histórico disponível (deploy: última data = fim da série observada)
    full_fe, feature_names_full = build_tabular_features(df, include_cyclical=True)
    if feature_names_full != feature_names:
        raise RuntimeError("Inconsistência nas colunas de feature entre treino e full.")

    y_full = full_fe[TARGET_COL].to_numpy(dtype=float)
    quantiles = compute_quantiles_from_train(y_full)

    if best == "prophet":
        final_model = train_prophet(df)
    else:
        final_model = refit_sklearn_on_full(best, full_fe, y_full, feature_names)

    train_meta = {
        "date_col": DATE_COL,
        "target_col": TARGET_COL,
        "data_start": pd.Timestamp(df[DATE_COL].min()),
        "data_end": pd.Timestamp(df[DATE_COL].max()),
        "train_start": pd.Timestamp(df[DATE_COL].min()),
        "train_end": pd.Timestamp(df[DATE_COL].max()),
        "eval_train_start": pd.Timestamp(train_df[DATE_COL].min()),
        "eval_train_end": pd.Timestamp(train_df[DATE_COL].max()),
        "test_start": pd.Timestamp(test_df[DATE_COL].min()),
        "test_end": pd.Timestamp(test_df[DATE_COL].max()),
        "n_observacoes": int(len(df)),
        "n_train_eval": int(len(train_df)),
        "n_test_eval": int(len(test_df)),
        "feature_names": feature_names,
        "include_cyclical": True,
    }

    artifact = build_artifact(
        best_name=best,
        final_model=final_model,
        feature_names=feature_names,
        train_meta=train_meta,
        metrics=metrics,
        quantiles=quantiles,
    )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)
    logger.info("Artefato salvo em: %s", model_out)

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina e persiste o melhor modelo de demanda.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    args = parser.parse_args()

    train_pipeline(args.data, args.out, test_ratio=args.test_ratio)


if __name__ == "__main__":
    main()
