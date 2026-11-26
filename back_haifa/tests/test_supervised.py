"""Clasificador XGBoost, explicaciones SHAP y protocolo de entrenamiento."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from back_haifa.model_features import (
    CONTROL_FEATURES,
    dataframe_to_features,
    document_to_features,
    to_xgb_frame,
    tree_shap,
)
from back_haifa.schemas import OCRDocument, RiskLevel
from back_haifa.stats_engine import evaluate_statistics, load_assets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_model"))
from core import historical_statistics, pick_threshold, split_indices  # noqa: E402


def test_normal_document_has_low_probability_and_no_drivers(normal_document: OCRDocument) -> None:
    result = evaluate_statistics(normal_document)
    assert result.fraud_probability is not None and result.fraud_probability < 0.05
    assert result.shap_drivers == []
    assert "ML_SUPERVISED" not in {item.code for item in result.risk_components}


def test_arithmetic_error_is_explained_by_shap(normal_document: OCRDocument) -> None:
    document = normal_document.model_copy(update={"total": normal_document.total + 250})
    result = evaluate_statistics(document)
    assert result.fraud_probability >= result.fraud_threshold
    assert result.shap_drivers[0].feature == "descuadre_ratio"
    assert result.shap_drivers[0].contribution > 0
    assert "ML_SUPERVISED" in {item.code for item in result.risk_components}


def test_repeated_document_is_flagged_by_classifier(normal_document: OCRDocument) -> None:
    bundle, history = load_assets()
    ruc, number = next(
        key.split("|") for key in sorted(bundle["document_keys"])
        if key.split("|")[0] in history["providers"]
    )
    document = normal_document.model_copy(update={"ruc_supplier": ruc, "document_number": number})
    result = evaluate_statistics(document)
    assert result.risk_level == RiskLevel.ROJO
    assert "DUPLICATE" in {item.code for item in result.findings}
    assert result.fraud_probability >= result.fraud_threshold
    assert result.shap_drivers[0].feature == "duplicado_previo"


def test_shap_contributions_are_additive(normal_document: OCRDocument) -> None:
    bundle, history = load_assets()
    features = document_to_features(
        normal_document.model_copy(update={"total": normal_document.total + 250}),
        3.75, history["providers"], seen_keys=bundle["document_keys"],
    )
    frame = to_xgb_frame(features, bundle["xgb_categories"])
    model = bundle["xgb_model"]
    probability = float(model.predict_proba(frame)[0, 1])
    logit = math.log(probability / (1 - probability))
    assert math.isclose(tree_shap(model, frame).iloc[0].sum(), logit, abs_tol=1e-3)


def test_control_features_capture_each_signal() -> None:
    frame = pd.DataFrame({
        "ruc_proveedor": ["20100070970"] * 3,
        "numero_comprobante": ["F001-1", "F001-1", "F001-2"],
        "fecha_emision": ["2026-01-10", "2026-01-11", "2026-12-31"],
        "categoria": ["otros"] * 3, "tipo_comprobante": ["factura"] * 3, "moneda": ["PEN"] * 3,
        "subtotal": [100.0, 100.0, 100.0], "monto_igv": [18.0, 18.0, 7.0],
        "monto_total": [118.0, 118.0, 107.0], "monto_total_pen": [118.0, 118.0, 107.0],
        "retencion_renta": [0.0] * 3, "tasa_igv": [18.0] * 3,
    })
    features = dataframe_to_features(frame)
    assert features["duplicado_previo"].tolist() == [0, 1, 0]
    assert features["dias_futuro"].tolist()[:2] == [0, 0] and features["dias_futuro"].iloc[2] > 0
    assert features["desvio_tasa_igv"].tolist() == [0, 0, 11]
    assert list(features.columns[-3:]) == CONTROL_FEATURES


def test_split_is_disjoint_stratified_and_threshold_is_exact() -> None:
    labels = np.array([0] * 960 + [1] * 40)
    train, validation, test = split_indices(labels, seed=1)
    assert not (set(train) & set(validation) | set(train) & set(test) | set(validation) & set(test))
    assert len(train) + len(validation) + len(test) == len(labels)
    assert all(labels[part].sum() == expected for part, expected in
               ((train, 24), (validation, 8), (test, 8)))
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert 0.2 < pick_threshold(np.array([0, 0, 1, 1]), scores) <= 0.8


def test_historical_statistics_use_only_legitimate_rows() -> None:
    frame = pd.DataFrame({
        "ruc_proveedor": ["1", "1", "1"], "proveedor": ["A"] * 3, "categoria": ["otros"] * 3,
        "moneda": ["PEN"] * 3, "fecha_emision": ["2026-01-01"] * 3,
        "monto_total_pen": [100.0, 100.0, 1_000_000.0], "es_fraude": [0, 0, 1],
    })
    stats = historical_statistics(frame)
    assert stats["providers"]["1"]["count"] == 2
    assert stats["providers"]["1"]["max"] == 100.0
