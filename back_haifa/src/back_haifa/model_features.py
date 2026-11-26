"""Transformaciones de variables compartidas entre entrenamiento e inferencia."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .schemas import OCRDocument


REFERENCE_DATE = pd.Timestamp("2023-01-01")
# Fecha de corte del histórico sintético: "hoy" para el entrenamiento. En inferencia
# se usa la fecha real del análisis.
DATASET_CUTOFF = pd.Timestamp("2026-10-01")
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

# Señales de dominio que replican las comprobaciones de un auditor. Las consume el
# clasificador supervisado; el Isolation Forest conserva su conjunto original.
CONTROL_FEATURES = ["desvio_tasa_igv", "duplicado_previo", "dias_futuro"]
ALL_COLUMNS = FEATURE_COLUMNS + CONTROL_FEATURES

# Conjunto del clasificador XGBoost: sin RUC (alta cardinalidad; su información ya
# está en z_monto_proveedor) ni índice temporal absoluto (evita aprender el calendario).
XGB_CATEGORICAL = ["categoria", "tipo_comprobante", "moneda"]
XGB_NUMERIC = [
    column
    for column in NUMERIC_FEATURES + CONTROL_FEATURES
    if column != "dias_desde_inicio"
]
XGB_COLUMNS = XGB_CATEGORICAL + XGB_NUMERIC
# Variables que ya contienen el resultado de un control contable. Se excluyen en el
# experimento de ablación para medir qué aprende el modelo por sí solo.
CONTROL_LIKE = ["descuadre_ratio", "proveedor_desconocido", *CONTROL_FEATURES]


def document_key(ruc: pd.Series, number: pd.Series) -> pd.Series:
    """Clave RUC|serie-número usada para detectar comprobantes repetidos."""

    return ruc.astype(str) + "|" + number.astype(str).str.upper().str.replace(" ", "", regex=False)


def dataframe_to_features(
    frame: pd.DataFrame,
    provider_statistics: dict[str, dict[str, float]] | None = None,
    seen_keys: set[str] | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convierte el esquema CSV al conjunto estático consumido por los modelos.

    ``seen_keys`` son los comprobantes ya conocidos (inferencia); si es ``None`` se
    marcan las repeticiones posteriores dentro del propio dataset (entrenamiento).
    ``as_of`` es la fecha de análisis contra la que se mide una fecha futura.
    """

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

    declared_rate = pd.to_numeric(frame["tasa_igv"], errors="coerce").fillna(0)
    observed_rate = (igv / subtotal.replace(0, np.nan) * 100).fillna(0)
    result["desvio_tasa_igv"] = (observed_rate - declared_rate).abs().clip(upper=100)
    keys = document_key(frame["ruc_proveedor"], frame["numero_comprobante"])
    repeated = keys.duplicated(keep="first") if seen_keys is None else keys.isin(seen_keys)
    result["duplicado_previo"] = repeated.astype(float)
    cutoff = DATASET_CUTOFF if as_of is None else as_of
    result["dias_futuro"] = (dates - cutoff).dt.days.clip(lower=0).astype(float)
    return result[ALL_COLUMNS]


def document_to_features(
    document: OCRDocument,
    usd_pen_rate: float,
    provider_statistics: dict[str, dict[str, float]] | None = None,
    seen_keys: set[str] | None = None,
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
                "tasa_igv": document.tax_rate,
                "numero_comprobante": document.document_number,
            }
        ]
    )
    return dataframe_to_features(
        raw,
        provider_statistics,
        seen_keys=seen_keys if seen_keys is not None else set(),
        as_of=pd.Timestamp(date.today()),
    )


def to_xgb_frame(
    features: pd.DataFrame,
    categories: dict[str, list[str]],
) -> pd.DataFrame:
    """Selecciona las columnas de XGBoost y fija sus categorías (las nuevas pasan a NaN)."""

    frame = features[XGB_COLUMNS].copy()
    for column in XGB_CATEGORICAL:
        frame[column] = pd.Categorical(frame[column], categories=categories[column])
    return frame


def tree_shap(model, xgb_frame: pd.DataFrame) -> pd.DataFrame:
    """Contribuciones TreeSHAP exactas (en log-odds) por variable y observación.

    Usa el cálculo nativo de XGBoost, sin dependencias adicionales. La suma de las
    columnas más ``sesgo`` es el logit de la probabilidad predicha.
    """

    import xgboost

    booster = model.get_booster()
    matrix = xgboost.DMatrix(xgb_frame, enable_categorical=True)
    contributions = booster.predict(
        matrix, pred_contribs=True, iteration_range=(0, int(model.best_iteration) + 1)
    )
    return pd.DataFrame(
        contributions, index=xgb_frame.index, columns=[*xgb_frame.columns, "sesgo"]
    )
