#!/usr/bin/env python3
"""Entrena, compara y exporta los modelos de HAIFA.

Ajusta con el mismo protocolo (ver ``core.py``) un Isolation Forest no supervisado y un
clasificador XGBoost supervisado, los compara con las reglas contables y con dos
híbridos, y exporta el paquete de inferencia, las estadísticas históricas y las métricas
medidas sobre la partición de prueba.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    DETERMINISTIC_RULES,
    binary_metrics,
    bootstrap_interval,
    brier,
    fit_isolation_forest,
    fit_xgboost,
    isolation_scores,
    load_frame,
    make_fold,
    pick_threshold,
    recall_by_type,
    rule_flags,
    split_indices,
    xgb_probabilities,
)

from back_haifa.model_features import (  # noqa: E402
    CONTROL_LIKE,
    XGB_COLUMNS,
    document_key,
    to_xgb_frame,
    tree_shap,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "haifa-hybrid-2.0"
ISOLATION_RED_PERCENTILE = 99.5  # mismo corte que usa el motor de riesgo en producción


def describe(name, labels, predictions, scores, types, seed, extra=None):
    """Métricas de prueba de un modelo, con intervalo bootstrap y sensibilidad por tipo."""

    entry = {"nombre": name, **binary_metrics(labels, predictions, scores)}
    entry.update(bootstrap_interval(labels, predictions, scores, seed))
    entry["recall_por_tipo"] = recall_by_type(types, predictions)
    entry.update(extra or {})
    return entry


def train(dataset_path: Path, output_dir: Path, seed: int) -> None:
    frame = load_frame(dataset_path)
    labels = frame["es_fraude"].astype(int).to_numpy()
    train_idx, val_idx, test_idx = split_indices(labels, seed)
    fold = make_fold(frame, train_idx, val_idx, test_idx)
    y_val, y_test = labels[val_idx], labels[test_idx]
    types_test = frame["tipos_fraude"].iloc[test_idx]

    # 1. Isolation Forest (no supervisado). Umbral elegido en validación.
    iforest = fit_isolation_forest(fold, seed)
    reference = np.sort(isolation_scores(iforest, fold.features.iloc[fold.legitimate_train]))
    if_val = isolation_scores(iforest, fold.features.iloc[val_idx])
    if_test = isolation_scores(iforest, fold.features.iloc[test_idx])
    if_threshold = pick_threshold(y_val, if_val)
    if_percentile = np.searchsorted(reference, if_test, side="right") / len(reference) * 100

    # 2. XGBoost (supervisado) con todas las variables y con variables "brutas".
    xgb = fit_xgboost(fold, seed)
    xgb_threshold = pick_threshold(y_val, xgb_probabilities(xgb, fold, val_idx))
    xgb_test = xgb_probabilities(xgb, fold, test_idx)

    raw_columns = [column for column in XGB_COLUMNS if column not in CONTROL_LIKE]
    xgb_raw = fit_xgboost(fold, seed, columns=raw_columns)
    raw_threshold = pick_threshold(y_val, xgb_probabilities(xgb_raw, fold, val_idx, raw_columns))
    raw_test = xgb_probabilities(xgb_raw, fold, test_idx, raw_columns)

    # 3. Reglas contables y combinaciones.
    flags = rule_flags(frame, fold.statistics).iloc[test_idx]
    rules = flags.any(axis=1).to_numpy()
    controls = flags[DETERMINISTIC_RULES].any(axis=1).to_numpy()
    if_pred = if_test >= if_threshold
    xgb_pred = xgb_test >= xgb_threshold
    raw_pred = raw_test >= raw_threshold
    isolation_extreme = if_percentile >= ISOLATION_RED_PERCENTILE

    models = {
        "reglas": describe(
            "Reglas contables (incluye Z-score)", y_test, rules.astype(int), None, types_test, seed
        ),
        "controles_deterministas": describe(
            "Controles deterministas (sin Z-score)", y_test, controls.astype(int), None,
            types_test, seed,
        ),
        "isolation_forest": describe(
            "Isolation Forest", y_test, if_pred.astype(int), if_test, types_test, seed,
            {"umbral": round(if_threshold, 6)},
        ),
        "xgboost": describe(
            "XGBoost (todas las variables)", y_test, xgb_pred.astype(int), xgb_test, types_test,
            seed,
            {
                "umbral": round(xgb_threshold, 6),
                "arboles": int(xgb.best_iteration) + 1,
                "brier": brier(y_test, xgb_test),
            },
        ),
        "xgboost_variables_brutas": describe(
            "XGBoost (sin variables de control contable)", y_test, raw_pred.astype(int), raw_test,
            types_test, seed,
            {"umbral": round(raw_threshold, 6), "variables_excluidas": CONTROL_LIKE},
        ),
        "hibrido_reglas_isolation": describe(
            "Reglas + Isolation Forest (P99.5)", y_test, (rules | isolation_extreme).astype(int),
            None, types_test, seed,
        ),
        "hibrido_controles_xgboost": describe(
            "Controles deterministas + XGBoost (propuesto)", y_test,
            (controls | xgb_pred).astype(int), None, types_test, seed,
        ),
    }

    # 4. Importancia global SHAP sobre la prueba (media del valor absoluto).
    shap = tree_shap(xgb, to_xgb_frame(fold.features.iloc[test_idx], fold.categories))
    importance = shap.drop(columns="sesgo").abs().mean().sort_values(ascending=False)

    fraud_counts = frame["tipos_fraude"].value_counts().drop("", errors="ignore")
    metrics = {
        "model": "HAIFA híbrido: reglas + Isolation Forest + XGBoost",
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "protocolo": {
            "particion": "60 % entrenamiento / 20 % validación / 20 % prueba, estratificada",
            "umbral": "maximiza F1 en validación; la prueba se evalúa una sola vez",
            "estadisticas_historicas": "solo compras legítimas de entrenamiento",
            "filas": {
                "entrenamiento": int(len(train_idx)),
                "validacion": int(len(val_idx)),
                "prueba": int(len(test_idx)),
            },
            "fraudes_en_prueba": int(y_test.sum()),
            "tasa_fraude": round(float(labels.mean()), 4),
            "fraudes_por_tipo": {key: int(value) for key, value in fraud_counts.items()},
        },
        "models": models,
        "shap_global": [
            {"variable": name, "media_abs_shap": round(float(value), 5)}
            for name, value in importance.items()
        ],
        "scope": "Métricas sobre datos sintéticos; no equivalen a validación con comprobantes reales.",
    }

    bundle = {
        "pipeline": iforest,
        "threshold": if_threshold,
        "score_reference": reference,
        "xgb_model": xgb,
        "xgb_threshold": xgb_threshold,
        "xgb_categories": fold.categories,
        "document_keys": set(
            document_key(frame["ruc_proveedor"], frame["numero_comprobante"])
        ),
        "provider_amounts": {
            str(ruc): np.sort(values.to_numpy(dtype=float))
            for ruc, values in frame.iloc[fold.legitimate_train]
            .groupby("ruc_proveedor")["monto_total_pen"]
        },
        "model_version": MODEL_VERSION,
        "feature_columns": list(fold.features.columns),
    }
    statistics = {"generated_at": datetime.now(timezone.utc).isoformat(), **fold.statistics}

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "modelo_forense.joblib", compress=3)
    (output_dir / "estadisticas_historicas.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "metricas_modelo.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_summary(metrics)


def print_summary(metrics: dict) -> None:
    table = pd.DataFrame(
        {
            key: {
                "precision": value["precision"],
                "recall": value["recall"],
                "f1": value["f1"],
                "falsas_alertas": value["false_alert_rate"],
                "pr_auc": value.get("average_precision"),
            }
            for key, value in metrics["models"].items()
        }
    ).T
    print(table.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "dataset_entrenamiento.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ml_model")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train(args.dataset, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
