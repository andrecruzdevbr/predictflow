"""
API REST (FastAPI) para previsão pontual de demanda.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.predict import DEFAULT_MODEL, PredictionError, predict_clients_for_date

app = FastAPI(
    title="Sistema Inteligente de Previsão de Demanda",
    version="1.0.0",
    description="Previsão de clientes/vendas a partir de data (YYYY-MM-DD).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/prever")
def prever(
    data: str = Query(
        ...,
        description="Data alvo no formato ISO 8601 (YYYY-MM-DD).",
    ),
) -> dict:
    """
    Retorna a previsão de demanda para a data informada.

    Contrato mínimo: `{"previsao": float}`. Campos adicionais ajudam operação e transparência.
    """
    try:
        res = predict_clients_for_date(data, model_path=DEFAULT_MODEL)
        return {
            "previsao": round(float(res.previsao), 2),
            "insight_negocio": res.insight,
            "modelo_selecionado": res.modelo,
        }
    except PredictionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Modelo indisponível. Execute o treinamento e verifique models/modelo.pkl.",
        ) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=500,
            detail="Falha inesperada ao computar a previsão.",
        ) from exc
