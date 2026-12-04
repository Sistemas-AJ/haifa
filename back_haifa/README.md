# Backend HAIFA

Backend FastAPI y motor analítico de la PoC HAIFA. Es un servicio exclusivamente API: la interfaz de `../frontend` se publica por separado mediante Nginx.

Para comprender el flujo de evaluación, las fuentes de contraste y las limitaciones del histórico sintético, consulte [`../docs/COMO_FUNCIONA.md`](../docs/COMO_FUNCIONA.md).

## Módulos

| Módulo | Responsabilidad |
|---|---|
| `config.py` | Lee `.env`, resuelve rutas, proveedor LLM y parámetros locales. |
| `schemas.py` | Define los contratos validados de OCR, evaluación, hallazgos y respuesta. |
| `model_features.py` | Aplica exactamente las mismas transformaciones en entrenamiento e inferencia y calcula los valores SHAP. |
| `stats_engine.py` | Carga los modelos, calcula la probabilidad de XGBoost con sus variables determinantes, percentiles y desviaciones robustas, y ejecuta reglas explicables. |
| `agent.py` | Envía la imagen al modelo multimodal, aplica fallback y coordina function calling. |
| `main.py` | Expone únicamente la API FastAPI, limita archivos y valida imágenes. |
| `dataset/generador_faker.py` | Crea el histórico y las anomalías sintéticas con semilla fija. |
| `ml_model/core.py` | Protocolo compartido: partición, modelos, umbral y métricas. |
| `ml_model/train.py` | Entrena Isolation Forest y XGBoost, los compara con las reglas y exporta los artefactos. |
| `ml_model/evaluate.py` | Validación cruzada y experimento de tipo de fraude fuera. |

## Configuración

Copia `.env.example` como `.env`. Variables principales:

| Variable | Uso | Predeterminado |
|---|---|---|
| `API_DEEPSEEK` | Clave del proveedor principal | vacío |
| `API_CHAT` | Clave OpenAI para fallback | vacío |
| `LLM_PROVIDER` | `auto`, `deepseek` u `openai` | `auto` |
| `DEEPSEEK_MODEL` | Modelo multimodal de DeepSeek | `deepseek-flash` |
| `OPENAI_MODEL` | Modelo multimodal de respaldo | `gpt-4.1-mini` |
| `DEFAULT_USD_PEN_RATE` | Tipo de cambio si el comprobante USD no lo muestra | `3.75` |
| `MAX_IMAGE_MB` | Límite por archivo | `10` |

En modo `auto`, DeepSeek se intenta primero y OpenAI después. Sin claves, `/api/v1/analyze` sigue funcionando, pero `/api/v1/ocr` responde que falta configurar el proveedor.

## Datos y entrenamiento

```bash
uv run python dataset/generador_faker.py --rows 50000 --seed 2026 --fraud-rate 0.04
uv run python ml_model/train.py --seed 2026     # ~30 s
uv run python ml_model/evaluate.py --seed 2026  # opcional: CV y generalización, ~40 s
```

El dataset usa nombres y RUC sintéticos. Simula compras de materiales, herramientas, electricidad, plomería, seguridad, transporte, alimentación/hotel y servicios profesionales. No usa la hora como variable.

El entrenamiento exporta:

- `modelo_forense.joblib`: Isolation Forest, XGBoost, umbrales, distribución de puntajes, montos por proveedor y claves documentales.
- `estadisticas_historicas.json`: media, desviación, mediana, MAD, cuartiles, P95/P99, variación y vigencia por proveedor.
- `metricas_modelo.json`: precisión, sensibilidad, F1 con IC 95 %, falsas alertas, sensibilidad por tipo de fraude e importancia SHAP de cada modelo y de los híbridos.
- `evaluacion_modelos.json`: validación cruzada y experimento de tipo de fraude fuera.

La métrica relevante para la PoC es la del híbrido *controles deterministas + XGBoost*; el análisis completo está en [`docs/MODELO_ML.md`](../docs/MODELO_ML.md). Las métricas se obtienen sobre datos sintéticos y no deben presentarse como validación de desempeño en producción.

## Riesgo explicable

El puntaje de 0 a 100 combina:

- probabilidad del clasificador XGBoost sobre su umbral, con las variables determinantes (SHAP);
- cola del percentil de anomalía del Isolation Forest;
- desviación del monto frente al proveedor;
- proveedor nuevo o RUC estructuralmente inválido;
- serie/número ya presente;
- fecha futura o excesivamente antigua;
- diferencia entre subtotal + IGV y total;
- tasa declarada distinta de la tasa calculada;
- alcance temporal/categórico de 10 % y 10,5 %;
- IGV o retención anómala en recibos por honorarios;
- falta de tipo de cambio para USD.

La respuesta expone cada contribución al puntaje para que el usuario pueda reconstruirlo. Además reporta mediana, P25–P75, P95/P99, percentil empírico del monto, múltiplo sobre la mediana, Z robusto, Z clásico, Z logarítmico, coeficiente de variación, calidad de comparación y procedencia de los datos.

Los umbrales simples son: Verde por debajo de 30 sin hallazgos, Amarillo desde 30 o con advertencias y Rojo desde 60 o ante un hallazgo crítico. La suma se limita a 100. Un resultado alto no afirma fraude; deriva el caso a revisión.

## API

### `GET /api/v1/health`

Informa si el modelo está listo, qué proveedor LLM está configurado y confirma que la persistencia está deshabilitada.

### `GET /api/v1/model/metrics`

Devuelve las métricas guardadas del último entrenamiento.

### `POST /api/v1/ocr`

Recibe `multipart/form-data` con el campo `file`. Admite JPG, PNG o WebP hasta el límite configurado. Devuelve un `OCRDocument` editable.

### `POST /api/v1/ocr/batch`

Recibe de 1 a 10 imágenes en campos `files` repetidos de un formulario `multipart/form-data`. El campo opcional `mode` acepta `parallel` (predeterminado, hasta tres lecturas simultáneas por lote) o `sequential` (una lectura por vez).

Devuelve una lista en el orden de envío. Cada elemento incluye `filename` y el mismo objeto OCR del endpoint individual en `result`, o un mensaje en `error` si ese archivo falla.

### `POST /api/v1/analyze`

Recibe el `OCRDocument` confirmado como JSON. Devuelve nivel/puntaje, hallazgos, métricas explicables y reporte narrativo.

## Privacidad y límites

- FastAPI valida las imágenes y cierra los archivos temporales de la carga. HAIFA no conserva las imágenes.
- La imagen sí se transmite al proveedor LLM elegido para realizar OCR; aplican sus políticas de tratamiento.
- Los resultados no se guardan en base de datos.
- No se consulta SUNAT, bancos, listas restrictivas ni tipos de cambio externos.
- El texto del LLM no puede modificar el puntaje local ni ejecutar funciones arbitrarias.
- La narración se valida contra la tasa confirmada; si introduce porcentajes no respaldados, se descarta y se usa el informe determinista.

## Pruebas

```bash
uv run pytest
```

Las pruebas cubren checksum RUC, proveedor desconocido, fecha futura, descuadre aritmético, IGV impropio en recibos, métricas robustas, trazabilidad del puntaje, health, análisis sin LLM y rechazo de archivos inválidos.

## Ejecución y desarrollo

```bash
uv run back-haifa
```

El proceso escucha únicamente en `127.0.0.1:8000`. En desarrollo, Vite recibe `/api/...` desde el frontend y lo reenvía por loopback. En la VPS hace lo mismo Nginx y no se debe publicar el puerto 8000. Consulte [`../frontend/vite.config.js`](../frontend/vite.config.js) y [`../frontend/nginx.conf`](../frontend/nginx.conf).

Para recarga automática durante desarrollo:

```bash
uv run uvicorn back_haifa.main:app --reload --host 127.0.0.1 --port 8000
```

Si los artefactos faltan, vuelve a ejecutar primero el generador y después el entrenamiento. Si el OCR falla, comprueba la clave, el modelo configurado y que la imagen sea legible.
