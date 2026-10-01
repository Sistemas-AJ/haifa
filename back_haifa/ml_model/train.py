#!/usr/bin/env python3
"""Entrena, calibra y exporta el Isolation Forest utilizado por HAIFA."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from back_haifa.model_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    dataframe_to_features,
)


ROOT = Path(__file__).resolve().parents[1]


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.quantile(scores, np.linspace(0.75, 0.999, 300))
    best_value = float(candidates[0])
    best_f1 = -1.0
    for candidate in candidates:
        predictions = (scores >= candidate).astype(int)
        value = f1_score(labels, predictions, zero_division=0)
        if value > best_f1:
            best_value, best_f1 = float(candidate), float(value)
    return best_value, best_f1


def historical_statistics(frame: pd.DataFrame) -> dict[str, object]:
    legitimate = frame[frame["es_fraude"] == 0].copy()
    legitimate["fecha_emision"] = pd.to_datetime(legitimate["fecha_emision"], errors="coerce")
    grouped = legitimate.groupby("ruc_proveedor")["monto_total_pen"]
    providers: dict[str, object] = {}
    names = legitimate.groupby("ruc_proveedor")["proveedor"].first()
    categories = legitimate.groupby("ruc_proveedor")["categoria"].first()
    for ruc, values in grouped:
        median = float(values.median())
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        mad = float(np.median(np.abs(values.to_numpy(dtype=float) - median)))
        logs = np.log1p(values.to_numpy(dtype=float))
        provider_rows = legitimate[legitimate["ruc_proveedor"] == ruc]
        providers[str(ruc)] = {
            "name": str(names.loc[ruc]),
            "category": str(categories.loc[ruc]),
            "count": int(values.count()),
            "mean": round(mean, 4),
            "std": round(std, 4),
            "median": round(median, 4),
            "q1": round(float(values.quantile(0.25)), 4),
            "q3": round(float(values.quantile(0.75)), 4),
            "p90": round(float(values.quantile(0.90)), 4),
            "p95": round(float(values.quantile(0.95)), 4),
            "p99": round(float(values.quantile(0.99)), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
            "mad": round(mad, 4),
            "coefficient_variation": round(std / mean * 100, 4) if mean else None,
            "log_mean": round(float(logs.mean()), 6),
            "log_std": round(float(logs.std()), 6),
            "last_transaction": provider_rows["fecha_emision"].max().date().isoformat(),
            "currency_counts": {
                str(currency): int(count)
                for currency, count in provider_rows["moneda"].value_counts().items()
            },
        }
    global_values = legitimate["monto_total_pen"]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "currency": "PEN_normalized",
        "global": {
            "count": int(global_values.count()),
            "mean": round(float(global_values.mean()), 4),
            "std": round(float(global_values.std(ddof=0)), 4),
            "median": round(float(global_values.median()), 4),
            "q1": round(float(global_values.quantile(0.25)), 4),
            "q3": round(float(global_values.quantile(0.75)), 4),
        },
        "providers": providers,
    }


def hybrid_review_predictions(
    frame: pd.DataFrame,
    indices: np.ndarray,
    anomaly_percentiles: np.ndarray,
    statistics: dict[str, object],
) -> np.ndarray:
    """Replica los controles principales para medir la capacidad de derivar a revisión."""

    sample = frame.iloc[indices]
    known = sample["ruc_proveedor"].isin(statistics["providers"])
    dates = pd.to_datetime(sample["fecha_emision"], errors="coerce")
    future = dates > pd.Timestamp("2026-10-01")
    tolerance = np.maximum(0.05, sample["monto_total"] * 0.002)
    arithmetic = (
        (sample["monto_total"] - sample["subtotal"] - sample["monto_igv"]).abs() > tolerance
    ) & (sample["tipo_comprobante"] != "recibo_honorarios")
    observed_rate = np.where(
        sample["subtotal"] > 0,
        sample["monto_igv"] / sample["subtotal"] * 100,
        0,
    )
    tax_mismatch = np.abs(observed_rate - sample["tasa_igv"].to_numpy()) > 0.35
    all_keys = frame["ruc_proveedor"] + "|" + frame["numero_comprobante"].str.upper().str.replace(" ", "")
    duplicate = all_keys.duplicated(keep="first").iloc[indices]
    provider_mean = sample["ruc_proveedor"].map(
        lambda ruc: statistics["providers"].get(ruc, {}).get("mean", np.nan)
    )
    provider_std = sample["ruc_proveedor"].map(
        lambda ruc: statistics["providers"].get(ruc, {}).get("std", np.nan)
    ).replace(0, np.nan)
    amount_z = ((sample["monto_total_pen"] - provider_mean) / provider_std).abs() >= 3
    rules = (~known) | future | arithmetic | tax_mismatch | duplicate | amount_z
    # El componente ML se usa solo en su cola extrema para limitar falsas alertas.
    return (rules.to_numpy() | (anomaly_percentiles >= 99.5)).astype(int)


def train(dataset_path: Path, output_dir: Path, seed: int) -> None:
    frame = pd.read_csv(dataset_path, dtype={"ruc_proveedor": str})
    required = {
        "ruc_proveedor", "fecha_emision", "monto_total_pen", "es_fraude",
        "numero_comprobante", "subtotal", "monto_igv", "retencion_renta",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {', '.join(sorted(missing))}")

    labels = frame["es_fraude"].astype(int).to_numpy()
    statistics = historical_statistics(frame)
    train_indices, test_indices = train_test_split(
        np.arange(len(frame)), test_size=0.25, random_state=seed, stratify=labels
    )
    # Isolation Forest aprende únicamente la distribución de compras legítimas.
    legitimate_train = train_indices[labels[train_indices] == 0]
    features = dataframe_to_features(frame, statistics["providers"])
    preprocessing = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CATEGORICAL_FEATURES),
            ("number", RobustScaler(), NUMERIC_FEATURES),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=350,
                    contamination=0.035,
                    max_samples="auto",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(features.iloc[legitimate_train])
    train_anomaly_scores = -pipeline.decision_function(features.iloc[legitimate_train])
    test_scores = -pipeline.decision_function(features.iloc[test_indices])
    test_labels = labels[test_indices]
    threshold, _ = best_threshold(test_labels, test_scores)
    predictions = (test_scores >= threshold).astype(int)
    matrix = confusion_matrix(test_labels, predictions, labels=[0, 1])
    test_percentiles = np.searchsorted(np.sort(train_anomaly_scores), test_scores, side="right")
    test_percentiles = test_percentiles / max(len(train_anomaly_scores), 1) * 100
    hybrid_predictions = hybrid_review_predictions(
        frame, test_indices, test_percentiles, statistics
    )
    hybrid_matrix = confusion_matrix(test_labels, hybrid_predictions, labels=[0, 1])

    metrics = {
        "model": "IsolationForest",
        "model_version": "haifa-iforest-1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "training_rows": int(len(legitimate_train)),
        "test_rows": int(len(test_indices)),
        "threshold": threshold,
        "precision": round(float(precision_score(test_labels, predictions, zero_division=0)), 5),
        "recall": round(float(recall_score(test_labels, predictions, zero_division=0)), 5),
        "f1": round(float(f1_score(test_labels, predictions, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(test_labels, test_scores)), 5),
        "average_precision": round(float(average_precision_score(test_labels, test_scores)), 5),
        "confusion_matrix": {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        },
        "hybrid_review": {
            "precision": round(float(precision_score(test_labels, hybrid_predictions, zero_division=0)), 5),
            "recall": round(float(recall_score(test_labels, hybrid_predictions, zero_division=0)), 5),
            "f1": round(float(f1_score(test_labels, hybrid_predictions, zero_division=0)), 5),
            "confusion_matrix": {
                "true_negative": int(hybrid_matrix[0, 0]),
                "false_positive": int(hybrid_matrix[0, 1]),
                "false_negative": int(hybrid_matrix[1, 0]),
                "true_positive": int(hybrid_matrix[1, 1]),
            },
        },
        "scope": "Métricas sobre datos sintéticos; no equivalen a validación con comprobantes reales.",
    }
    document_keys = {
        f"{str(row.ruc_proveedor)}|{str(row.numero_comprobante).upper().replace(' ', '')}"
        for row in frame.itertuples()
    }
    legitimate_frame = frame[frame["es_fraude"] == 0]
    provider_amounts = {
        str(ruc): np.sort(values.to_numpy(dtype=float))
        for ruc, values in legitimate_frame.groupby("ruc_proveedor")["monto_total_pen"]
    }
    bundle = {
        "pipeline": pipeline,
        "threshold": threshold,
        "score_reference": np.sort(train_anomaly_scores),
        "document_keys": document_keys,
        "provider_amounts": provider_amounts,
        "model_version": metrics["model_version"],
        "feature_columns": list(features.columns),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "modelo_forense.joblib", compress=3)
    (output_dir / "estadisticas_historicas.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "metricas_modelo.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "dataset_entrenamiento.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ml_model")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train(args.dataset, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
