#!/usr/bin/env python3
"""Experimentos de robustez que complementan a ``train.py``.

1. Validación cruzada estratificada de 5 pliegues: estabilidad de cada modelo.
2. Dejar un tipo de fraude fuera: el clasificador se entrena sin ver un tipo y se
   mide cuánto de ese tipo detecta en prueba. Responde si el aprendizaje supervisado
   generaliza a patrones nuevos o solo reconoce los que ya vio.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (  # noqa: E402
    DETERMINISTIC_RULES,
    FRAUD_TYPES,
    binary_metrics,
    fit_isolation_forest,
    fit_xgboost,
    isolation_scores,
    load_frame,
    make_fold,
    pick_threshold,
    rule_flags,
    split_indices,
    xgb_probabilities,
)

from back_haifa.model_features import CONTROL_LIKE, XGB_COLUMNS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_COLUMNS = [column for column in XGB_COLUMNS if column not in CONTROL_LIKE]


def summarize(values: list[float]) -> dict[str, float]:
    return {"media": round(float(np.mean(values)), 4), "desv_est": round(float(np.std(values)), 4)}


def cross_validation(frame, seed: int, folds: int = 5) -> dict[str, object]:
    labels = frame["es_fraude"].astype(int).to_numpy()
    scores: dict[str, dict[str, list[float]]] = {
        name: {"roc_auc": [], "average_precision": [], "f1": []}
        for name in ("isolation_forest", "xgboost", "xgboost_variables_brutas")
    }
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for number, (rest, test) in enumerate(splitter.split(frame, labels), start=1):
        train, validation = train_test_split(
            rest, test_size=0.15, random_state=seed, stratify=labels[rest]
        )
        fold = make_fold(frame, train, validation, test)
        y_val, y_test = labels[validation], labels[test]

        iforest = fit_isolation_forest(fold, seed)
        candidates = {
            "isolation_forest": (
                isolation_scores(iforest, fold.features.iloc[validation]),
                isolation_scores(iforest, fold.features.iloc[test]),
            )
        }
        for name, columns in (("xgboost", None), ("xgboost_variables_brutas", RAW_COLUMNS)):
            model = fit_xgboost(fold, seed, columns=columns)
            candidates[name] = (
                xgb_probabilities(model, fold, validation, columns),
                xgb_probabilities(model, fold, test, columns),
            )
        for name, (validation_scores, test_scores) in candidates.items():
            threshold = pick_threshold(y_val, validation_scores)
            predictions = (test_scores >= threshold).astype(int)
            scores[name]["roc_auc"].append(roc_auc_score(y_test, test_scores))
            scores[name]["average_precision"].append(average_precision_score(y_test, test_scores))
            scores[name]["f1"].append(binary_metrics(y_test, predictions)["f1"])
        print(f"  pliegue {number}/{folds} listo")
    return {
        "pliegues": folds,
        "modelos": {
            name: {metric: summarize(values) for metric, values in metrics.items()}
            for name, metrics in scores.items()
        },
    }


def leave_one_type_out(frame, seed: int) -> dict[str, object]:
    labels = frame["es_fraude"].astype(int).to_numpy()
    train, validation, test = split_indices(labels, seed)
    fold = make_fold(frame, train, validation, test)
    types = frame["tipos_fraude"]
    y_test = labels[test]
    legitimate = y_test == 0
    iforest = fit_isolation_forest(fold, seed)
    deterministic = rule_flags(frame, fold.statistics).iloc[test][DETERMINISTIC_RULES]
    deterministic = deterministic.any(axis=1).to_numpy()

    result = {}
    for held_out in FRAUD_TYPES:
        # El umbral también se calibra sin el tipo retirado: no debe "saber" que existe.
        visible = ~types.iloc[validation].eq(held_out).to_numpy()
        target = types.iloc[test].eq(held_out).to_numpy()

        model = fit_xgboost(fold, seed, drop_types=(held_out,))
        threshold = pick_threshold(
            labels[validation][visible], xgb_probabilities(model, fold, validation)[visible]
        )
        flagged = xgb_probabilities(model, fold, test) >= threshold

        if_threshold = pick_threshold(
            labels[validation][visible],
            isolation_scores(iforest, fold.features.iloc[validation])[visible],
        )
        if_flagged = isolation_scores(iforest, fold.features.iloc[test]) >= if_threshold

        result[held_out] = {
            "casos_en_prueba": int(target.sum()),
            "recall_xgboost_sin_haberlo_visto": round(float(flagged[target].mean()), 4),
            "recall_isolation_forest": round(float(if_flagged[target].mean()), 4),
            "recall_controles_deterministas": round(float(deterministic[target].mean()), 4),
            "falsas_alertas_xgboost": round(float(flagged[legitimate].mean()), 5),
        }
        print(f"  {held_out}: listo")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "dataset_entrenamiento.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml_model" / "evaluacion_modelos.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    frame = load_frame(args.dataset)
    print("Validación cruzada")
    cv = cross_validation(frame, args.seed)
    print("Un tipo de fraude fuera")
    loto = leave_one_type_out(frame, args.seed)
    report = {
        "seed": args.seed,
        "validacion_cruzada": cv,
        "tipo_de_fraude_fuera": loto,
        "scope": "Datos sintéticos; no equivalen a validación con comprobantes reales.",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
