"""
Carregamento, validação e pré-processamento de séries temporais de demanda.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = ("data", "clientes", "dia_da_semana", "mes", "is_fim_de_semana")


@dataclass(frozen=True)
class PreprocessConfig:
    """Parâmetros de pré-processamento (evita magic numbers espalhados)."""

    date_column: str = "data"
    target_column: str = "clientes"
    missing_strategy: str = "interpolate"  # interpolate | median | drop
    clip_negative_clients: bool = True


class DataValidationError(ValueError):
    """Erro de integridade ou schema dos dados de entrada."""


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Lê o CSV garantindo encoding UTF-8."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    logger.info("Dados carregados: %s linhas, %s colunas", len(df), len(df.columns))
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Valida presença de colunas obrigatórias e tipos coerentes."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Colunas ausentes: {missing}")

    if df["data"].isna().all():
        raise DataValidationError("Coluna 'data' está completamente vazia.")

    if (df["clientes"] < 0).any():
        logger.warning("Existem valores negativos em 'clientes' antes do tratamento.")


def _handle_missing_values(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """Tratamento de dados faltantes na série alvo e covariáveis."""
    out = df.copy()
    n_before = out.isna().sum().sum()
    if n_before == 0:
        return out

    if cfg.missing_strategy == "drop":
        out = out.dropna(subset=[cfg.target_column, cfg.date_column])
    elif cfg.missing_strategy == "median":
        med = out[cfg.target_column].median()
        out[cfg.target_column] = out[cfg.target_column].fillna(med)
        out = out.ffill().bfill()
    else:
        # interpolação temporal (ordena antes)
        out = out.sort_values(cfg.date_column)
        out[cfg.target_column] = pd.to_numeric(out[cfg.target_column], errors="coerce")
        # Interpolação ao longo da série ordenada (robusta para séries diárias irregulares)
        out[cfg.target_column] = out[cfg.target_column].interpolate(
            method="linear",
            limit_direction="both",
        )
        out = out.ffill().bfill()

    n_after = out.isna().sum().sum()
    logger.info(
        "Valores ausentes: %s -> %s (estratégia=%s)",
        int(n_before),
        int(n_after),
        cfg.missing_strategy,
    )
    return out


def parse_dates(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """Converte coluna de data para datetime normalizado (meia-noite UTC-naive)."""
    out = df.copy()
    out[cfg.date_column] = pd.to_datetime(out[cfg.date_column], errors="coerce")
    if out[cfg.date_column].isna().any():
        bad = int(out[cfg.date_column].isna().sum())
        raise DataValidationError(f"{bad} datas inválidas após conversão.")
    out[cfg.date_column] = out[cfg.date_column].dt.normalize()
    return out


def normalize_numeric_features(
    df: pd.DataFrame, columns: Tuple[str, ...], method: str = "minmax"
) -> Tuple[pd.DataFrame, dict]:
    """
    Normalização opcional para covariáveis numéricas (não aplica na alvo bruta).

    Retorna DataFrame transformado e dict de parâmetros para inferência.
    """
    out = df.copy()
    params: dict = {}
    for col in columns:
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        if method == "zscore":
            mu, sigma = float(s.mean()), float(s.std(ddof=0) or 1.0)
            out[col] = (s - mu) / sigma
            params[col] = {"method": "zscore", "mean": mu, "std": sigma}
        elif method == "minmax":
            mn, mx = float(s.min()), float(s.max())
            denom = (mx - mn) if mx != mn else 1.0
            out[col] = (s - mn) / denom
            params[col] = {"method": "minmax", "min": mn, "max": mx}
    return out, params


def enforce_integrity(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """Regras de negócio: não negativos, ordenação temporal, duplicatas."""
    out = df.copy()
    out[cfg.target_column] = pd.to_numeric(out[cfg.target_column], errors="coerce")

    if cfg.clip_negative_clients:
        neg = (out[cfg.target_column] < 0).sum()
        if neg:
            logger.warning("Corrigindo %s registros com clientes < 0.", int(neg))
        out.loc[out[cfg.target_column] < 0, cfg.target_column] = 0.0

    dup_dates = out[cfg.date_column].duplicated().sum()
    if dup_dates:
        logger.warning("Removendo %s datas duplicadas (mantém última ocorrência).", int(dup_dates))
        out = out.sort_values(cfg.date_column).drop_duplicates(subset=[cfg.date_column], keep="last")

    out = out.sort_values(cfg.date_column).reset_index(drop=True)
    return out


def preprocess(
    df: pd.DataFrame,
    cfg: Optional[PreprocessConfig] = None,
) -> pd.DataFrame:
    """
    Pipeline principal: validação, datas, missing, integridade.
    """
    cfg = cfg or PreprocessConfig()
    validate_schema(df)
    out = parse_dates(df, cfg)
    out = _handle_missing_values(out, cfg)
    out = enforce_integrity(out, cfg)

    # Recalcula dia/mês/fim de semana a partir da data (fonte da verdade)
    out["dia_da_semana"] = out[cfg.date_column].dt.dayofweek
    out["mes"] = out[cfg.date_column].dt.month
    out["is_fim_de_semana"] = (out["dia_da_semana"] >= 5).astype(int)

    logger.info(
        "Pré-processamento concluído: %s observações de %s a %s",
        len(out),
        out[cfg.date_column].min().date(),
        out[cfg.date_column].max().date(),
    )
    return out


def load_and_preprocess(csv_path: Path, cfg: Optional[PreprocessConfig] = None) -> pd.DataFrame:
    """Atalho: carrega CSV e aplica preprocess."""
    raw = load_raw_data(csv_path)
    return preprocess(raw, cfg)
