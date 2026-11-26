"""Núcleo compartido del flujo de ML de HAIFA.

Reúne lo que usan ``train.py`` (entrenamiento y exportación) y ``evaluate.py``
(experimentos de robustez): partición, ajuste de modelos, elección de umbral y
métricas. Protocolo común:

* partición estratificada 60 / 20 / 20 en entrenamiento, validación y prueba;
* las estadísticas históricas por proveedor salen solo de las compras legítimas de
  entrenamiento, de modo que validación y prueba no influyen en ningún estadístico;
* el umbral de decisión se elige en validación; la prueba se mira una sola vez.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBClassifier

from back_haifa.model_features import (
    CATEGORICAL_FEATURES,
    DATASET_CUTOFF,
    NUMERIC_FEATURES,
    XGB_CATEGORICAL,
    dataframe_to_features,
    document_key,
    to_xgb_frame,
)

# Controles de cumplimiento: una violación es un hecho verificable, no una probabilidad.
# El control estadístico (monto_atipico, Z >= 3) se excluye porque es un juicio y, con
# montos de cola pesada, produce falsas alertas; ese juicio lo hace el modelo.
DETERMINISTIC_RULES = [
    "proveedor_desconocido",
    "fecha_futura",
    "total_mal_calculado",
    "igv_inconsistente",
    "duplicado",
]

FRAUD_TYPES = [
    "monto_atipico",
    "igv_inconsistente",
    "total_mal_calculado",
    "fecha_futura",
    "proveedor_desconocido",
    "duplicado",
]


# --------------------------------------------------------------------------- datos


def load_frame(path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"ruc_proveedor": str})
    frame["tipos_fraude"] = frame["tipos_fraude"].fillna("")
    return frame


def split_indices(
    labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partición estratificada 60 / 20 / 20."""

    everything = np.arange(len(labels))
    train, rest = train_test_split(
        everything, test_size=0.4, random_state=seed, stratify=labels
    )
    validation, test = train_test_split(
        rest, test_size=0.5, random_state=seed, stratify=labels[rest]
    )
    return train, validation, test


def historical_statistics(frame: pd.DataFrame) -> dict[str, object]:
    """Estadísticos por proveedor calculados solo con compras legítimas."""

    legitimate = frame[frame["es_fraude"] == 0].copy()
    legitimate["fecha_emision"] = pd.to_datetime(legitimate["fecha_emision"], errors="coerce")
    names = legitimate.groupby("ruc_proveedor")["proveedor"].first()
    categories = legitimate.groupby("ruc_proveedor")["categoria"].first()
    providers: dict[str, object] = {}
    for ruc, group in legitimate.groupby("ruc_proveedor"):
        values = group["monto_total_pen"]
        amounts = values.to_numpy(dtype=float)
        median = float(values.median())
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        logs = np.log1p(amounts)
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
            "mad": round(float(np.median(np.abs(amounts - median))), 4),
            "coefficient_variation": round(std / mean * 100, 4) if mean else None,
            "log_mean": round(float(logs.mean()), 6),
            "log_std": round(float(logs.std()), 6),
            "last_transaction": group["fecha_emision"].max().date().isoformat(),
            "currency_counts": {
                str(currency): int(count)
                for currency, count in group["moneda"].value_counts().items()
            },
        }
    overall = legitimate["monto_total_pen"]
    return {
        "currency": "PEN_normalized",
        "global": {
            "count": int(overall.count()),
            "mean": round(float(overall.mean()), 4),
            "std": round(float(overall.std(ddof=0)), 4),
            "median": round(float(overall.median()), 4),
            "q1": round(float(overall.quantile(0.25)), 4),
            "q3": round(float(overall.quantile(0.75)), 4),
        },
        "providers": providers,
    }


@dataclass
class Fold:
    """Una partición con sus estadísticos y variables, lista para ajustar modelos."""

    frame: pd.DataFrame
    labels: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    statistics: dict[str, object]
    features: pd.DataFrame
    categories: dict[str, list[str]]

    @property
    def legitimate_train(self) -> np.ndarray:
        return self.train[self.labels[self.train] == 0]


def make_fold(
    frame: pd.DataFrame,
    train: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
) -> Fold:
    labels = frame["es_fraude"].astype(int).to_numpy()
    statistics = historical_statistics(frame.iloc[train])
    features = dataframe_to_features(frame, statistics["providers"])
    categories = {
        column: sorted(features.iloc[train][column].astype(str).unique())
        for column in XGB_CATEGORICAL
    }
    return Fold(frame, labels, train, validation, test, statistics, features, categories)


# ------------------------------------------------------------------------- modelos


def fit_isolation_forest(fold: Fold, seed: int) -> Pipeline:
    """Detector no supervisado: aprende solo la distribución de compras legítimas."""

    pipeline = Pipeline(
        [
            (
                "preprocessing",
                ColumnTransformer(
                    [
                        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                        ("number", RobustScaler(), NUMERIC_FEATURES),
                    ]
                ),
            ),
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
    return pipeline.fit(fold.features.iloc[fold.legitimate_train])


def isolation_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Puntaje de anomalía: mayor significa más extraño."""

    return -pipeline.decision_function(features)


def fit_xgboost(
    fold: Fold,
    seed: int,
    columns: list[str] | None = None,
    drop_types: tuple[str, ...] = (),
) -> XGBClassifier:
    """Clasificador supervisado con parada temprana sobre la partición de validación.

    No se usa ``scale_pos_weight``: el desbalance (~4 %) se maneja eligiendo el umbral
    en validación, y así las probabilidades quedan interpretables. ``drop_types``
    retira del ajuste ciertos tipos de fraude (experimento de generalización).
    """

    def select(indices: np.ndarray) -> np.ndarray:
        if not drop_types:
            return indices
        kept = ~fold.frame["tipos_fraude"].iloc[indices].isin(drop_types).to_numpy()
        return indices[kept]

    train, validation = select(fold.train), select(fold.validation)
    x_train = _xgb_input(fold, train, columns)
    x_validation = _xgb_input(fold, validation, columns)
    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        x_train,
        fold.labels[train],
        eval_set=[(x_validation, fold.labels[validation])],
        verbose=False,
    )
    return model


def _xgb_input(fold: Fold, indices: np.ndarray, columns: list[str] | None) -> pd.DataFrame:
    frame = to_xgb_frame(fold.features.iloc[indices], fold.categories)
    return frame if columns is None else frame[columns]


def xgb_probabilities(
    model: XGBClassifier, fold: Fold, indices: np.ndarray, columns: list[str] | None = None
) -> np.ndarray:
    return model.predict_proba(_xgb_input(fold, indices, columns))[:, 1]


# ------------------------------------------------------------------------- reglas


def rule_flags(frame: pd.DataFrame, statistics: dict[str, object]) -> pd.DataFrame:
    """Controles contables vectorizados, equivalentes a los de ``stats_engine``."""

    providers = statistics["providers"]
    dates = pd.to_datetime(frame["fecha_emision"], errors="coerce")
    tolerance = np.maximum(0.05, frame["monto_total"] * 0.002)
    is_receipt = frame["tipo_comprobante"] == "recibo_honorarios"
    observed_rate = np.where(
        frame["subtotal"] > 0, frame["monto_igv"] / frame["subtotal"] * 100, 0
    )
    mean = frame["ruc_proveedor"].map(lambda r: providers.get(r, {}).get("mean", np.nan))
    std = frame["ruc_proveedor"].map(lambda r: providers.get(r, {}).get("std", np.nan))
    z_score = ((frame["monto_total_pen"] - mean) / std.replace(0, np.nan)).abs()
    keys = document_key(frame["ruc_proveedor"], frame["numero_comprobante"])
    return pd.DataFrame(
        {
            "proveedor_desconocido": ~frame["ruc_proveedor"].isin(providers),
            "fecha_futura": dates > DATASET_CUTOFF,
            "total_mal_calculado": (
                (frame["monto_total"] - frame["subtotal"] - frame["monto_igv"]).abs() > tolerance
            )
            & ~is_receipt,
            "igv_inconsistente": np.abs(observed_rate - frame["tasa_igv"].to_numpy()) > 0.35,
            "duplicado": keys.duplicated(keep="first"),
            "monto_atipico": z_score >= 3,
        },
        index=frame.index,
    )


# ------------------------------------------------------------------------ métricas


def pick_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Umbral que maximiza F1, calculado sobre la curva precisión-sensibilidad exacta."""

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(
    labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray | None = None
) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result: dict[str, object] = {
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 5),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 5),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 5),
        "false_alert_rate": round(float(fp / max(fp + tn, 1)), 5),
        "alerts_per_1000": round(float((tp + fp) / len(labels) * 1000), 2),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }
    if scores is not None:
        result["roc_auc"] = round(float(roc_auc_score(labels, scores)), 5)
        result["average_precision"] = round(float(average_precision_score(labels, scores)), 5)
    return result


def bootstrap_interval(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray | None,
    seed: int,
    resamples: int = 500,
) -> dict[str, list[float]]:
    """Intervalo de confianza 95 % (percentil) de F1 y, si hay puntaje, de PR-AUC."""

    rng = np.random.default_rng(seed)
    f1_values, ap_values = [], []
    for _ in range(resamples):
        sample = rng.integers(0, len(labels), len(labels))
        f1_values.append(f1_score(labels[sample], predictions[sample], zero_division=0))
        if scores is not None:
            ap_values.append(average_precision_score(labels[sample], scores[sample]))
    interval = {"f1_ic95": [round(float(v), 4) for v in np.percentile(f1_values, [2.5, 97.5])]}
    if scores is not None:
        interval["average_precision_ic95"] = [
            round(float(v), 4) for v in np.percentile(ap_values, [2.5, 97.5])
        ]
    return interval


def recall_by_type(types: pd.Series, predictions: np.ndarray) -> dict[str, float | None]:
    """Sensibilidad por tipo de fraude: qué parte de cada modalidad se detecta."""

    result: dict[str, float | None] = {}
    for fraud_type in FRAUD_TYPES:
        mask = (types == fraud_type).to_numpy()
        result[fraud_type] = (
            round(float(predictions[mask].mean()), 4) if mask.any() else None
        )
    return result


def brier(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return round(float(brier_score_loss(labels, probabilities)), 5)
