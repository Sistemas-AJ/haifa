"""Motor híbrido: XGBoost + SHAP, Isolation Forest, Z-score y reglas contables."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from datetime import date
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .model_features import document_to_features, to_xgb_frame, tree_shap
from .schemas import (
    Finding,
    OCRDocument,
    RiskContribution,
    RiskLevel,
    ShapDriver,
    StatisticalEvaluation,
)

# Probabilidad desde la cual el clasificador supervisado se considera de alto riesgo.
SUPERVISED_RED_PROBABILITY = 0.90
SHAP_DRIVERS_SHOWN = 3
FEATURE_LABELS = {
    "descuadre_ratio": "Descuadre entre total, subtotal e IGV",
    "desvio_tasa_igv": "Desvío entre IGV calculado y tasa declarada",
    "duplicado_previo": "Comprobante ya registrado",
    "dias_futuro": "Días de fecha futura",
    "proveedor_desconocido": "Proveedor fuera del histórico",
    "z_monto_proveedor": "Z-score del monto frente al proveedor",
    "ratio_mediana_proveedor": "Veces sobre la mediana del proveedor",
    "log_monto_pen": "Magnitud del monto",
    "ratio_igv": "Proporción de IGV sobre el subtotal",
    "retencion_ratio": "Proporción de retención",
    "categoria": "Categoría del gasto",
    "tipo_comprobante": "Tipo de comprobante",
    "moneda": "Moneda",
    "dia_semana": "Día de la semana",
    "mes_seno": "Estacionalidad mensual",
    "mes_coseno": "Estacionalidad mensual",
}


def valid_peruvian_ruc(ruc: str) -> bool:
    if len(ruc) != 11 or not ruc.isdigit():
        return False
    weights = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
    remainder = 11 - sum(int(digit) * weight for digit, weight in zip(ruc[:10], weights)) % 11
    verifier = 0 if remainder == 10 else 1 if remainder == 11 else remainder
    return verifier == int(ruc[-1])


@lru_cache(maxsize=1)
def load_assets() -> tuple[dict[str, Any], dict[str, Any]]:
    settings = get_settings()
    if not settings.model_path.exists() or not settings.history_path.exists():
        raise RuntimeError(
            "El modelo no está preparado. Ejecute el generador del dataset y ml_model/train.py."
        )
    bundle = joblib.load(settings.model_path)
    history = json.loads(settings.history_path.read_text(encoding="utf-8"))
    return bundle, history


def _finding(
    code: str,
    severity: RiskLevel,
    title: str,
    detail: str,
    evidence: str,
) -> Finding:
    return Finding(code=code, severity=severity, title=title, detail=detail, evidence=evidence)


def _supervised_signal(
    bundle: dict[str, Any], features: pd.DataFrame
) -> tuple[float, list[ShapDriver]]:
    """Probabilidad de XGBoost y las variables que más la elevan (TreeSHAP exacto)."""

    model = bundle["xgb_model"]
    frame = to_xgb_frame(features, bundle["xgb_categories"])
    probability = float(model.predict_proba(frame)[0, 1])
    contributions = tree_shap(model, frame).iloc[0].drop("sesgo")
    top = contributions[contributions > 0].sort_values(ascending=False).head(SHAP_DRIVERS_SHOWN)
    drivers = []
    for name, contribution in top.items():
        value = frame.iloc[0][name]
        if isinstance(value, (int, float, np.floating, np.integer)):
            shown: float | str | None = None if pd.isna(value) else round(float(value), 4)
        else:
            shown = None if pd.isna(value) else str(value)
        drivers.append(ShapDriver(
            feature=name,
            label=FEATURE_LABELS.get(name, name),
            value=shown,
            contribution=round(float(contribution), 3),
        ))
    return probability, drivers


def _risk_level(score: int, findings: list[Finding]) -> RiskLevel:
    if score >= 60 or any(item.severity == RiskLevel.ROJO for item in findings):
        return RiskLevel.ROJO
    if score >= 30 or findings:
        return RiskLevel.AMARILLO
    return RiskLevel.VERDE


def evaluate_statistics(
    document: OCRDocument,
    settings: Settings | None = None,
) -> StatisticalEvaluation:
    settings = settings or get_settings()
    bundle, history = load_assets()
    provider_stats = history["providers"].get(document.ruc_supplier)
    provider_known = provider_stats is not None
    features = document_to_features(
        document,
        settings.default_usd_pen_rate,
        history["providers"],
        seen_keys=bundle["document_keys"],
    )
    isolation_score = float(-bundle["pipeline"].decision_function(features)[0])
    reference = bundle["score_reference"]
    anomaly_percentile = 100 * bisect_right(reference, isolation_score) / max(len(reference), 1)
    fraud_probability, shap_drivers = _supervised_signal(bundle, features)
    fraud_threshold = float(bundle["xgb_threshold"])
    if fraud_probability < fraud_threshold:
        shap_drivers = []  # sin alerta no hay nada que explicar
    exchange_rate = document.exchange_rate or settings.default_usd_pen_rate
    amount_pen = document.total * (exchange_rate if document.currency.value == "USD" else 1)
    z_score = None
    robust_z_score = None
    log_z_score = None
    amount_percentile_supplier = None
    amount_vs_median = None
    difference_vs_median = None
    if provider_stats and float(provider_stats["std"]) > 0:
        z_score = (amount_pen - float(provider_stats["mean"])) / float(provider_stats["std"])
        median = float(provider_stats["median"])
        mad = float(provider_stats.get("mad") or 0)
        log_std = float(provider_stats.get("log_std") or 0)
        amount_vs_median = amount_pen / median if median > 0 else None
        difference_vs_median = amount_pen - median
        if mad > 0:
            robust_z_score = 0.6745 * (amount_pen - median) / mad
        if log_std > 0:
            log_z_score = (math.log1p(amount_pen) - float(provider_stats["log_mean"])) / log_std
        provider_amounts = bundle.get("provider_amounts", {}).get(document.ruc_supplier, [])
        if len(provider_amounts):
            amount_percentile_supplier = (
                100 * bisect_right(provider_amounts, amount_pen) / len(provider_amounts)
            )

    findings: list[Finding] = []
    risk_components: list[RiskContribution] = []
    points = 0

    def add_risk(code: str, label: str, value: int, explanation: str) -> None:
        nonlocal points
        points += value
        risk_components.append(RiskContribution(
            code=code,
            label=label,
            points=value,
            explanation=explanation,
        ))

    if fraud_probability >= fraud_threshold:
        drivers_text = "; ".join(
            f"{driver.label} ({driver.contribution:+.2f})" for driver in shap_drivers
        ) or "sin variable dominante"
        high = fraud_probability >= max(fraud_threshold, SUPERVISED_RED_PROBABILITY)
        add_risk(
            "ML_SUPERVISED",
            "Clasificador supervisado (XGBoost)",
            40 if high else 28,
            f"Probabilidad {fraud_probability:.0%}. Variables determinantes: {drivers_text}.",
        )
        findings.append(_finding(
            "ML_SUPERVISED",
            RiskLevel.ROJO if high else RiskLevel.AMARILLO,
            "Patrón compatible con operaciones irregulares",
            "El clasificador, entrenado con casos etiquetados, asigna una probabilidad alta de "
            "irregularidad. Es un indicio para revisión humana, no una prueba de fraude.",
            f"Probabilidad: {fraud_probability:.1%} (umbral {fraud_threshold:.1%}). "
            f"Variables determinantes: {drivers_text}.",
        ))

    if anomaly_percentile >= 99.5:
        add_risk("ML_EXTREME", "Patrón multivariado extremo", 34, f"Isolation Forest P{anomaly_percentile:.1f}.")
        findings.append(_finding(
            "ML_EXTREME", RiskLevel.ROJO, "Patrón estadístico extremo",
            "El patrón combinado está fuera de la distribución histórica habitual.",
            f"Percentil de anomalía: {anomaly_percentile:.1f}.",
        ))
    elif anomaly_percentile >= 98:
        add_risk("ML_HIGH", "Patrón multivariado inusual", 22, f"Isolation Forest P{anomaly_percentile:.1f}.")
        findings.append(_finding(
            "ML_HIGH", RiskLevel.AMARILLO, "Patrón estadístico inusual",
            "El modelo detecta una combinación poco frecuente de proveedor, monto, fecha o tributo.",
            f"Percentil de anomalía: {anomaly_percentile:.1f}.",
        ))
    elif anomaly_percentile >= 95:
        add_risk("ML_BORDERLINE", "Patrón multivariado elevado", 9, f"Isolation Forest P{anomaly_percentile:.1f}.")

    if z_score is not None and abs(z_score) >= 4:
        add_risk("AMOUNT_Z_EXTREME", "Monto extremo para el proveedor", 30, f"Z-score clásico {z_score:.2f}.")
        findings.append(_finding(
            "AMOUNT_Z_EXTREME", RiskLevel.ROJO, "Monto extremo para el proveedor",
            "El importe se aparta fuertemente del comportamiento histórico del proveedor.",
            f"Z-score: {z_score:.2f}; media histórica: S/ {provider_stats['mean']:,.2f}.",
        ))
    elif z_score is not None and abs(z_score) >= 3:
        add_risk("AMOUNT_Z_HIGH", "Monto atípico para el proveedor", 20, f"Z-score clásico {z_score:.2f}.")
        findings.append(_finding(
            "AMOUNT_Z_HIGH", RiskLevel.AMARILLO, "Monto atípico para el proveedor",
            "El importe requiere sustento adicional frente al histórico.",
            f"Z-score: {z_score:.2f}; media histórica: S/ {provider_stats['mean']:,.2f}.",
        ))
    elif z_score is not None and abs(z_score) >= 2:
        add_risk("AMOUNT_Z_MODERATE", "Monto fuera del rango central", 8, f"Z-score clásico {z_score:.2f}.")

    if not valid_peruvian_ruc(document.ruc_supplier):
        add_risk("RUC_INVALID", "Validación local del RUC", 25, "No supera el control local de módulo 11.")
        findings.append(_finding(
            "RUC_INVALID", RiskLevel.ROJO, "RUC estructuralmente inválido",
            "El número no cumple longitud, formato o dígito verificador peruano.",
            document.ruc_supplier or "RUC ausente.",
        ))
    elif not provider_known:
        add_risk("PROVIDER_UNKNOWN", "Proveedor sin histórico", 14, "No existe base individual de comparación.")
        findings.append(_finding(
            "PROVIDER_UNKNOWN", RiskLevel.AMARILLO, "Proveedor fuera del histórico",
            "Se evaluó con la distribución global y debe verificarse el alta del proveedor.",
            f"RUC {document.ruc_supplier} sin transacciones históricas.",
        ))

    if not document.document_number:
        add_risk("DOC_NUMBER_MISSING", "Número de comprobante ausente", 12, "No se pudo verificar duplicidad.")
        findings.append(_finding(
            "DOC_NUMBER_MISSING", RiskLevel.AMARILLO, "Número de comprobante ausente",
            "No es posible ejecutar el control de duplicidad.", "Campo vacío.",
        ))
    else:
        key = f"{document.ruc_supplier}|{document.document_number.upper().replace(' ', '')}"
        if key in bundle["document_keys"]:
            add_risk("DUPLICATE", "Posible duplicidad", 42, "RUC y serie/número ya aparecen en el histórico.")
            findings.append(_finding(
                "DUPLICATE", RiskLevel.ROJO, "Posible comprobante duplicado",
                "La combinación RUC y serie/número ya aparece en el histórico.",
                f"Clave encontrada: {key}.",
            ))

    if document.issue_date is None:
        add_risk("DATE_MISSING", "Fecha ausente", 10, "No se aplicaron controles temporales.")
        findings.append(_finding(
            "DATE_MISSING", RiskLevel.AMARILLO, "Fecha de emisión ausente",
            "No se pudieron aplicar controles temporales.", "Campo vacío.",
        ))
    elif document.issue_date > date.today():
        add_risk("FUTURE_DATE", "Fecha futura", 35, "La fecha es posterior al día del análisis.")
        findings.append(_finding(
            "FUTURE_DATE", RiskLevel.ROJO, "Fecha de emisión futura",
            "El comprobante declara una fecha posterior al día del análisis.",
            f"Fecha declarada: {document.issue_date.isoformat()}.",
        ))
    elif (date.today() - document.issue_date).days > 365 * 5:
        add_risk("OLD_DATE", "Antigüedad elevada", 8, "La fecha supera cinco años de antigüedad.")
        findings.append(_finding(
            "OLD_DATE", RiskLevel.AMARILLO, "Comprobante antiguo",
            "La antigüedad excede cinco años y amerita revisar su periodo contable.",
            f"Fecha declarada: {document.issue_date.isoformat()}.",
        ))

    tolerance = max(0.05, document.total * 0.002)
    arithmetic_delta = abs(document.total - (document.subtotal + document.igv_amount))
    if document.document_type.value != "recibo_honorarios" and arithmetic_delta > tolerance:
        add_risk("ARITHMETIC_ERROR", "Descuadre aritmético", 30, f"Diferencia {document.currency.value} {arithmetic_delta:,.2f}.")
        findings.append(_finding(
            "ARITHMETIC_ERROR", RiskLevel.ROJO, "Total aritméticamente inconsistente",
            "El total no coincide con subtotal más IGV dentro de la tolerancia.",
            f"Diferencia: {document.currency.value} {arithmetic_delta:,.2f}.",
        ))

    observed_rate = (document.igv_amount / document.subtotal * 100) if document.subtotal else 0
    if document.document_type.value == "recibo_honorarios":
        if document.igv_amount > tolerance or document.tax_rate > 0.01:
            add_risk("RH_WITH_IGV", "IGV impropio en recibo", 25, "El documento fue clasificado como recibo por honorarios.")
            findings.append(_finding(
                "RH_WITH_IGV", RiskLevel.ROJO, "IGV impropio en recibo por honorarios",
                "El recibo por honorarios no debe tratar el impuesto como IGV.",
                f"IGV consignado: {document.currency.value} {document.igv_amount:,.2f}.",
            ))
        if document.retention_amount > 0 and document.total > 0:
            retention_rate = document.retention_amount / document.total * 100
            if not math.isclose(retention_rate, 8, abs_tol=0.35):
                add_risk("RH_RETENTION", "Retención inusual", 16, f"Retención calculada {retention_rate:.2f} %.")
                findings.append(_finding(
                    "RH_RETENTION", RiskLevel.AMARILLO, "Retención de cuarta categoría inusual",
                    "La retención consignada no se aproxima al 8 %.",
                    f"Tasa calculada: {retention_rate:.2f} %.",
                ))
    else:
        declared_rate = document.tax_rate
        allowed = any(math.isclose(declared_rate, rate, abs_tol=0.25) for rate in (0, 10, 10.5, 18))
        if not allowed:
            add_risk("TAX_RATE_UNKNOWN", "Tasa no reconocida", 18, f"Tasa declarada {declared_rate:.2f} %.")
            findings.append(_finding(
                "TAX_RATE_UNKNOWN", RiskLevel.AMARILLO, "Tasa tributaria no reconocida",
                "La tasa no coincide con 0 %, 10 %, 10,5 % o 18 %.",
                f"Tasa declarada: {declared_rate:.2f} %.",
            ))
        if document.subtotal and not math.isclose(observed_rate, declared_rate, abs_tol=0.35):
            add_risk("TAX_MISMATCH", "IGV inconsistente", 24, f"Calculado {observed_rate:.2f} % frente a {declared_rate:.2f} %.")
            findings.append(_finding(
                "TAX_MISMATCH", RiskLevel.ROJO, "IGV inconsistente",
                "El importe de IGV no corresponde a la tasa declarada sobre el subtotal.",
                f"Tasa calculada: {observed_rate:.2f} %; declarada: {declared_rate:.2f} %.",
            ))
        special_10_valid = (
            document.category.value == "alimentacion_hotel"
            and document.issue_date is not None
            and 2022 <= document.issue_date.year <= 2025
        )
        special_105_valid = (
            document.category.value == "alimentacion_hotel"
            and document.issue_date is not None
            and document.issue_date.year == 2026
        )
        special_rate_invalid = (
            (math.isclose(declared_rate, 10, abs_tol=0.25) and not special_10_valid)
            or (math.isclose(declared_rate, 10.5, abs_tol=0.25) and not special_105_valid)
        )
        if special_rate_invalid:
            add_risk("SPECIAL_TAX_SCOPE", "Tasa especial fuera de alcance", 22, "La categoría o el periodo no coincide.")
            findings.append(_finding(
                "SPECIAL_TAX_SCOPE", RiskLevel.ROJO, "Tasa especial fuera de alcance",
                "El 10 % (2022-2025) y 10,5 % (2026) solo se aceptan aquí para la categoría elegible; la condición MYPE debe verificarse externamente.",
                f"Categoría: {document.category.value}; fecha: {document.issue_date}.",
            ))

    if document.currency.value == "USD" and document.exchange_rate is None:
        add_risk("FX_DEFAULT", "Tipo de cambio predeterminado", 7, f"Se usó S/ {settings.default_usd_pen_rate:.3f} por USD.")
        findings.append(_finding(
            "FX_DEFAULT", RiskLevel.AMARILLO, "Tipo de cambio no consignado",
            "Se usó el tipo de cambio local predeterminado; confirme el aplicable a la operación.",
            f"Tipo usado: S/ {settings.default_usd_pen_rate:.3f} por USD.",
        ))

    raw_points = points
    points = min(raw_points, 100)
    level = _risk_level(points, findings)
    if level == RiskLevel.ROJO:
        if points < 60:
            risk_components.append(RiskContribution(
                code="CRITICAL_FLOOR",
                label="Umbral por hallazgo crítico",
                points=60 - points,
                explanation="Un hallazgo Rojo establece un puntaje mínimo de 60.",
            ))
        points = max(points, 60)
    elif level == RiskLevel.AMARILLO:
        if points < 30:
            risk_components.append(RiskContribution(
                code="REVIEW_FLOOR",
                label="Umbral por revisión requerida",
                points=30 - points,
                explanation="Una advertencia establece un puntaje mínimo de 30.",
            ))
        points = max(points, 30)

    count = int(provider_stats["count"]) if provider_stats else 0
    comparison_quality = (
        "Alta" if count >= 100 else "Media" if count >= 30 else "Baja" if count else "Sin base individual"
    )

    return StatisticalEvaluation(
        risk_score=points,
        raw_risk_score=raw_points,
        risk_level=level,
        anomaly_percentile=round(anomaly_percentile, 2),
        isolation_score=round(isolation_score, 6),
        fraud_probability=round(fraud_probability, 5),
        fraud_threshold=round(fraud_threshold, 5),
        shap_drivers=shap_drivers,
        z_score_supplier=round(z_score, 3) if z_score is not None else None,
        provider_known=provider_known,
        historical_transactions=int(provider_stats["count"]) if provider_stats else 0,
        expected_mean=float(provider_stats["mean"]) if provider_stats else None,
        expected_std=float(provider_stats["std"]) if provider_stats else None,
        expected_median=float(provider_stats["median"]) if provider_stats else None,
        expected_q1=float(provider_stats["q1"]) if provider_stats else None,
        expected_q3=float(provider_stats["q3"]) if provider_stats else None,
        expected_p95=float(provider_stats.get("p95")) if provider_stats and provider_stats.get("p95") is not None else None,
        expected_p99=float(provider_stats.get("p99")) if provider_stats and provider_stats.get("p99") is not None else None,
        coefficient_variation=float(provider_stats.get("coefficient_variation")) if provider_stats and provider_stats.get("coefficient_variation") is not None else None,
        median_absolute_deviation=float(provider_stats.get("mad")) if provider_stats and provider_stats.get("mad") is not None else None,
        robust_z_score=round(robust_z_score, 3) if robust_z_score is not None else None,
        log_z_score=round(log_z_score, 3) if log_z_score is not None else None,
        amount_percentile_supplier=round(amount_percentile_supplier, 2) if amount_percentile_supplier is not None else None,
        amount_vs_median=round(amount_vs_median, 3) if amount_vs_median is not None else None,
        difference_vs_median=round(difference_vs_median, 2) if difference_vs_median is not None else None,
        last_historical_transaction=provider_stats.get("last_transaction") if provider_stats else None,
        comparison_quality=comparison_quality,
        data_origin="synthetic",
        amount_pen=round(amount_pen, 2),
        findings=findings,
        risk_components=risk_components,
        model_version=str(bundle["model_version"]),
    )
