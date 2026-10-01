"""Transformaciones de variables compartidas entre entrenamiento e inferencia."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .schemas import OCRDocument


REFERENCE_DATE = pd.Timestamp("2023-01-01")
FEATURE_COLUMNS = [
    "ruc_proveedor",
    "categoria",
    "tipo_comprobante",
    "moneda",
    "dia_semana",
    "mes_seno",
    "mes_coseno",
    "dias_desde_inicio",
    "log_monto_pen",
    "z_monto_proveedor",
    "ratio_mediana_proveedor",
    "proveedor_desconocido",
    "ratio_igv",
    "descuadre_ratio",
    "retencion_ratio",
]
CATEGORICAL_FEATURES = ["ruc_proveedor", "categoria", "tipo_comprobante", "moneda"]
NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES]


def dataframe_to_features(
    frame: pd.DataFrame,
    provider_statistics: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Convierte el esquema CSV al conjunto estático consumido por el modelo."""

    dates = pd.to_datetime(frame["fecha_emision"], errors="coerce").fillna(REFERENCE_DATE)
    total = pd.to_numeric(frame["monto_total"], errors="coerce").fillna(0).clip(lower=0)
    subtotal = pd.to_numeric(frame["subtotal"], errors="coerce").fillna(0).clip(lower=0)
    igv = pd.to_numeric(frame["monto_igv"], errors="coerce").fillna(0).clip(lower=0)
    retention = pd.to_numeric(frame["retencion_renta"], errors="coerce").fillna(0).clip(lower=0)
    total_pen = pd.to_numeric(frame["monto_total_pen"], errors="coerce").fillna(0).clip(lower=0)
    denominator = total.replace(0, np.nan)

    result = pd.DataFrame(index=frame.index)
    result["ruc_proveedor"] = frame["ruc_proveedor"].astype(str)
    result["categoria"] = frame["categoria"].fillna("otros").astype(str)
    result["tipo_comprobante"] = frame["tipo_comprobante"].fillna("desconocido").astype(str)
    result["moneda"] = frame["moneda"].fillna("PEN").astype(str)
    result["dia_semana"] = dates.dt.dayofweek
    result["mes_seno"] = np.sin(2 * np.pi * dates.dt.month / 12)
    result["mes_coseno"] = np.cos(2 * np.pi * dates.dt.month / 12)
    result["dias_desde_inicio"] = (dates - REFERENCE_DATE).dt.days
    result["log_monto_pen"] = np.log1p(total_pen)
    if provider_statistics is None:
        # Uso exploratorio; entrenamiento e inferencia suministran estadísticas legítimas.
        grouped = frame.assign(_amount=total_pen).groupby("ruc_proveedor")["_amount"]
        means = grouped.transform("mean")
        deviations = grouped.transform("std").fillna(0)
        medians = grouped.transform("median")
        unknown = pd.Series(0.0, index=frame.index)
    else:
        rucs = frame["ruc_proveedor"].astype(str)
        means = rucs.map(lambda value: provider_statistics.get(value, {}).get("mean", np.nan)).astype(float)
        deviations = rucs.map(lambda value: provider_statistics.get(value, {}).get("std", np.nan)).astype(float)
        medians = rucs.map(lambda value: provider_statistics.get(value, {}).get("median", np.nan)).astype(float)
        unknown = means.isna().astype(float)
    global_mean = float(total_pen.mean()) if len(total_pen) else 0.0
    means = means.fillna(global_mean)
    deviations = deviations.replace(0, np.nan).fillna(max(float(total_pen.std()), 1.0))
    medians = medians.replace(0, np.nan).fillna(max(float(total_pen.median()), 1.0))
    result["z_monto_proveedor"] = ((total_pen - means) / deviations).clip(-25, 25)
    result["ratio_mediana_proveedor"] = (total_pen / medians).clip(0, 50)
    result["proveedor_desconocido"] = unknown
    result["ratio_igv"] = (igv / subtotal.replace(0, np.nan)).fillna(0)
    result["descuadre_ratio"] = ((total - subtotal - igv).abs() / denominator).fillna(0)
    result["retencion_ratio"] = (retention / denominator).fillna(0)
    return result[FEATURE_COLUMNS]


def document_to_features(
    document: OCRDocument,
    usd_pen_rate: float,
    provider_statistics: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    exchange_rate = document.exchange_rate or usd_pen_rate
    total_pen = document.total * (exchange_rate if document.currency.value == "USD" else 1)
    issued = document.issue_date or date.today()
    raw = pd.DataFrame(
        [
            {
                "ruc_proveedor": document.ruc_supplier or "SIN_RUC",
                "categoria": document.category.value,
                "tipo_comprobante": document.document_type.value,
                "moneda": document.currency.value,
                "fecha_emision": issued.isoformat(),
                "subtotal": document.subtotal,
                "monto_igv": document.igv_amount,
                "retencion_renta": document.retention_amount,
                "monto_total": document.total,
                "monto_total_pen": total_pen,
            }
        ]
    )
    return dataframe_to_features(raw, provider_statistics)
