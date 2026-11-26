# HAIFA — Herramienta Analítica de Inferencia Forense Artificial

Prueba de concepto local para revisar comprobantes peruanos mediante un flujo híbrido: OCR multimodal, confirmación humana, XGBoost con explicaciones SHAP, Isolation Forest, Z-score, reglas contables y síntesis narrativa asistida por un LLM.

## Qué incluye

- Facturas, boletas y recibos por honorarios en JPG, PNG o WebP.
- Montos en PEN y USD, con tipo de cambio editable.
- Flujo de dos pasos: extracción OCR y confirmación antes del análisis.
- Histórico sintético reproducible de 50 000 compras de una ferretería.
- Anomalías etiquetadas: montos atípicos, IGV inconsistente, descuadres, fechas futuras, proveedor desconocido y duplicidad.
- `XGBoost` supervisado con explicación SHAP por alerta, `IsolationForest` no supervisado y Z-score por proveedor.
- Evaluación sin fuga de datos (partición 60/20/20), validación cruzada y experimentos de generalización: ver [`docs/MODELO_ML.md`](docs/MODELO_ML.md).
- Semáforo Verde/Amarillo/Rojo con evidencias concretas.
- DeepSeek como proveedor preferido y OpenAI como fallback.
- Análisis determinista disponible aunque el LLM narrativo falle.
- Procesamiento unitario y sin persistencia local de imágenes ni resultados.

## Inicio rápido

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/).

```bash
cd back_haifa
uv sync --all-groups
cp .env.example .env
```

Agrega por lo menos una clave al `.env`:

```dotenv
API_DEEPSEEK=tu_clave_deepseek
API_CHAT=tu_clave_openai_opcional
```

Los datos y el modelo ya están generados. Para reconstruirlos de forma reproducible:

```bash
uv run python dataset/generador_faker.py
uv run python ml_model/train.py
```

Para desarrollo local, inicia el backend interno:

```bash
cd back_haifa
uv run back-haifa
```

En otra terminal inicia el frontend:

```bash
cd frontend
npm install
npm run dev
```

Abre <http://127.0.0.1:5173>. Vite sirve el HTML y reenvía `/api/...` por loopback hacia FastAPI en `127.0.0.1:8000`. El navegador nunca llama directamente al puerto `8000`.

Para la VPS, genera el frontend con `npm run build`. Nginx publica `frontend/dist/` y realiza exactamente el mismo reenvío interno mediante [`frontend/nginx.conf`](frontend/nginx.conf).

```text
Navegador ──HTTPS──> Nginx (frontend y /api)
                           │
                           └── loopback ──> FastAPI 127.0.0.1:8000
```

El JavaScript solo utiliza rutas relativas `/api/...`. En local las resuelve el proxy de Vite; en la VPS, el proxy de Nginx. La política CSP de producción limita sus conexiones al mismo origen, por lo que el navegador nunca conoce la dirección interna del backend ni se conecta directamente a los proveedores LLM.

## Flujo

1. El navegador envía temporalmente la imagen a `POST /api/v1/ocr`.
2. DeepSeek Vision realiza el OCR; si falla y existe `API_CHAT`, se intenta OpenAI.
3. La persona corrige y confirma los campos visibles.
4. `POST /api/v1/analyze` ejecuta el modelo y las reglas locales.
5. El LLM solicita `evaluar_estadistica` mediante function calling y redacta el dictamen. Si no está disponible, HAIFA entrega un reporte local equivalente.

## Alcance tributario

El motor contempla 18 % como tasa general. Para operaciones elegibles de MYPE de restaurantes, hoteles y alojamientos considera 10 % entre 2022–2025 y 10,5 % durante 2026. La categoría y el año se validan, pero la condición MYPE no se consulta en SUNAT porque la PoC no realiza consultas externas.

Esta herramienta genera indicadores para revisión humana. No determina fraude, validez tributaria ni derecho a crédito fiscal.

## Documentación

La descripción de módulos, contratos, entrenamiento, seguridad, pruebas y solución de problemas se encuentra en [`back_haifa/README.md`](back_haifa/README.md).

La explicación funcional de qué compara HAIFA, cómo obtiene el riesgo y cuáles son sus límites se encuentra en [`docs/COMO_FUNCIONA.md`](docs/COMO_FUNCIONA.md).

## Estructura

```text
haifa/
├── back_haifa/
│   ├── dataset/                 # Generador, CSV y ground truth
│   ├── ml_model/                # Entrenamiento y artefactos exportados
│   ├── src/back_haifa/          # API, agente, esquemas y motor estadístico
│   └── tests/                   # Pruebas unitarias y de integración
└── frontend/                    # Interfaz Vanilla HTML/CSS/JS
    ├── vite.config.js           # Proxy local /api → FastAPI
    └── nginx.conf               # Proxy de VPS /api → FastAPI
```
