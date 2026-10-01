# Modelo analítico

`train.py` entrena un `IsolationForest` únicamente con transacciones legítimas, calibra su umbral sobre una partición de prueba y exporta:

- `modelo_forense.joblib`: pipeline, referencia de puntajes y claves históricas para duplicados.
- `estadisticas_historicas.json`: media, dispersión y cuartiles por proveedor.
- `metricas_modelo.json`: precision, recall, F1, ROC-AUC, average precision y matriz de confusión.

No se usa la hora porque muchos comprobantes no la muestran. Los montos USD se normalizan a PEN con el tipo de cambio consignado.

```bash
uv run python ml_model/train.py
```
