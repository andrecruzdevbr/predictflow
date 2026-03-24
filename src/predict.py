"""
Inferência pontual com validação de entrada, tratamento de erros e insight de negócio.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.feature_engineering import future_feature_row, predict_prophet_on_dates
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = _ROOT / "models" / "modelo.pkl"


class PredictionError(ValueError):
    """Erro de validação ou falha previsível na inferência."""


@dataclass(frozen=True)
class PredictionResult:
    """Resultado estruturado da previsão."""

    data: pd.Timestamp
    previsao: float
    insight: str
    modelo: str


def parse_date_input(date_str: str) -> pd.Timestamp:
    """
    Valida e converte string YYYY-MM-DD para timestamp normalizado.
    """
    if not isinstance(date_str, str) or not date_str.strip():
        raise PredictionError("Data inválida: informe uma string não vazia no formato YYYY-MM-DD.")

    ts = pd.to_datetime(date_str, errors="coerce")
    if pd.isna(ts):
        raise PredictionError(f"Data inválida: não foi possível interpretar '{date_str}'.")

    ts = ts.normalize()
    # Heurística simples: rejeitar datas muito antigas (provável erro de digitação)
    if ts.year < 2000:
        raise PredictionError("Data fora do intervalo aceitável (mínimo: 2000-01-01).")

    return ts


def _load_artifact(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {path}. Execute o treinamento (src/train.py) antes."
        )
    return joblib.load(path)


def business_insight(
    previsao: float,
    thresholds: Dict[str, float],
) -> str:
    """
    Regras de negócio baseadas em quantis históricos da série de treino (não hardcoded).

    - Previsão baixa (<= Q25): sugerir promoção
    - Previsão alta (>= Q75): sugerir reforço de equipe
    - Caso contrário: operação estável
    """
    q25 = float(thresholds.get("q25", np.nan))
    q75 = float(thresholds.get("q75", np.nan))
    if np.isnan(q25) or np.isnan(q75):
        return "Sem referência histórica suficiente para recomendação automática."

    if previsao <= q25:
        return (
            "Demanda prevista abaixo do primeiro quartil (Q1) do histórico de treino. "
            "Sugestão: campanha promocional (ex.: desconto em horários ociosos, pacotes, parcerias) "
            "para aumentar fluxo e ocupação."
        )
    if previsao >= q75:
        return (
            "Demanda prevista acima do terceiro quartil (Q3) do histórico de treino. "
            "Sugestão: reforço de equipe e preparo operacional (escala, insumos, fila) "
            "para evitar perda de receita por capacidade."
        )
    return (
        "Demanda prevista em faixa operacional típica. "
        "Manter rotina e monitorar desvios para ajustes finos."
    )


def predict_clients_for_date(
    date_str: str,
    model_path: Path = DEFAULT_MODEL,
) -> PredictionResult:
    """
    Previsão de clientes para uma data, com validação e insight de negócio.
    """
    ts = parse_date_input(date_str)
    artifact = _load_artifact(model_path)

    winner = str(artifact["winner"])
    thresholds = dict(artifact.get("business_thresholds", {}))
    train_meta = dict(artifact.get("train_meta", {}))
    train_end = pd.Timestamp(train_meta.get("train_end"))
    train_start = pd.Timestamp(train_meta.get("train_start"))

    is_prophet = bool(artifact.get("is_prophet"))
    model = artifact["model"]
    feature_names = list(artifact.get("feature_names", []))

    if is_prophet:
        if not isinstance(model, Prophet):
            raise PredictionError("Artefato inconsistente: modelo Prophet esperado.")
        yhat = float(predict_prophet_on_dates(model, pd.Series([ts]))[0])
    else:
        include_cyclical = bool(train_meta.get("include_cyclical", True))
        row = future_feature_row(
            prediction_date=ts,
            train_start=train_start,
            train_end=train_end,
            include_cyclical=include_cyclical,
        )
        x = np.array([float(row[k]) for k in feature_names], dtype=float).reshape(1, -1)
        yhat = float(model.predict(x)[0])

    yhat = max(0.0, yhat)  # demanda não negativa
    insight = business_insight(yhat, thresholds)

    return PredictionResult(
        data=ts,
        previsao=yhat,
        insight=insight,
        modelo=winner,
    )


def predict_dict(date_str: str, model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Versão serializável para API."""
    path = model_path or DEFAULT_MODEL
    res = predict_clients_for_date(date_str, model_path=path)
    return {
        "data": res.data.strftime("%Y-%m-%d"),
        "previsao": round(res.previsao, 2),
        "modelo_selecionado": res.modelo,
        "insight_negocio": res.insight,
    }


def forecast_future_days(
    horizon_days: int = 30,
    model_path: Path = DEFAULT_MODEL,
) -> pd.DataFrame:
    """
    Gera previsões diárias para um horizonte futuro a partir da última data do treino.

    Útil para visualização (histórico observado + trajetória esperada).
    """
    if horizon_days < 1 or horizon_days > 365:
        raise PredictionError("Horizonte inválido: use entre 1 e 365 dias.")

    artifact = _load_artifact(model_path)
    train_meta = dict(artifact.get("train_meta", {}))
    train_end = pd.Timestamp(train_meta.get("train_end"))
    train_start = pd.Timestamp(train_meta.get("train_start"))

    is_prophet = bool(artifact.get("is_prophet"))
    model = artifact["model"]
    feature_names = list(artifact.get("feature_names", []))
    include_cyclical = bool(train_meta.get("include_cyclical", True))

    start = train_end + pd.Timedelta(days=1)
    future_dates = pd.date_range(start, periods=horizon_days, freq="D")

    if is_prophet:
        if not isinstance(model, Prophet):
            raise PredictionError("Artefato inconsistente: modelo Prophet esperado.")
        future = pd.DataFrame({"ds": future_dates})
        fcst = model.predict(future)
        out = pd.DataFrame(
            {
                "data": future_dates,
                "previsao": np.maximum(0.0, fcst["yhat"].to_numpy(dtype=float)),
            }
        )
        return out

    rows = []
    for d in future_dates:
        row = future_feature_row(
            prediction_date=pd.Timestamp(d),
            train_start=train_start,
            train_end=train_end,
            include_cyclical=include_cyclical,
        )
        x = np.array([float(row[k]) for k in feature_names], dtype=float).reshape(1, -1)
        yhat = float(model.predict(x)[0])
        rows.append(max(0.0, yhat))
    return pd.DataFrame({"data": future_dates, "previsao": rows})
