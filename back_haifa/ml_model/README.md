# Modelo analítico

Tres capas con responsabilidades distintas (justificación y resultados en [`docs/MODELO_ML.md`](../../docs/MODELO_ML.md)):

| Capa | Rol |
|---|---|
| Controles deterministas | Hechos verificables: duplicado, fecha futura, descuadre, IGV, proveedor ajeno al histórico. |
| `XGBClassifier` + TreeSHAP | Juicio aprendido de casos etiquetados; explica cada alerta. |
| `IsolationForest` | Detector de novedad sin etiquetas, entrenado solo con compras legítimas. |

## Archivos

- `core.py`: protocolo compartido (partición 60/20/20, estadísticas solo de entrenamiento, ajuste de modelos, umbral en validación, métricas).
- `train.py`: entrena, compara siete configuraciones y exporta los artefactos.
- `evaluate.py`: validación cruzada de 5 pliegues y experimento «un tipo de fraude fuera».

## Artefactos

- `modelo_forense.joblib`: Isolation Forest, XGBoost, umbrales, claves de comprobantes y referencias de puntaje.
- `estadisticas_historicas.json`: media, dispersión y cuartiles por proveedor (solo compras legítimas de entrenamiento).
- `metricas_modelo.json`: métricas de prueba con IC 95 %, sensibilidad por tipo de fraude e importancia SHAP.
- `evaluacion_modelos.json`: validación cruzada y generalización a tipos de fraude no vistos.

No se usa la hora porque muchos comprobantes no la muestran. Los montos USD se normalizan a PEN con el tipo de cambio consignado. El umbral se elige en validación y la partición de prueba se evalúa una sola vez.

```bash
uv run python ml_model/train.py      # ~30 s
uv run python ml_model/evaluate.py   # ~40 s
```
