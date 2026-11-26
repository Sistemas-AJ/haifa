# Modelo de Machine Learning de HAIFA

Este documento explica **qué modelos usa HAIFA, por qué, cómo se evaluaron y qué se puede (y no se puede) concluir**. Es la referencia técnica para el Capítulo V del informe. Todas las cifras salen de `back_haifa/ml_model/metricas_modelo.json` y `evaluacion_modelos.json`, generados por `train.py` y `evaluate.py` con semilla 2026.

> **Alcance.** Todo se midió sobre un dataset **sintético** (50 000 compras, 4 % con anomalías inyectadas). Los resultados describen el escenario experimental; no equivalen a validación con comprobantes reales (ver [§8](#8-límites-y-amenazas-a-la-validez)).

## 1. Decisión de diseño

El informe propone un esquema híbrido: un detector no supervisado (Isolation Forest) más un clasificador de árboles (XGBoost) cuando hay etiquetas, con explicaciones SHAP. El código tenía solo el primero. Medido en el mismo protocolo, el Isolation Forest **no sirve como detector único**:

| | Isolation Forest | XGBoost |
|---|---|---|
| F1 en prueba | 0,181 | 0,990 |
| PR-AUC | 0,099 | 0,999 |
| Falsas alertas | 20,4 % de las compras legítimas | 0,01 % |

Pero tampoco se descarta, porque cumple un rol que XGBoost no puede cumplir (ver [§6.3](#63-un-tipo-de-fraude-fuera-generalización)). La solución es **tres capas con responsabilidades distintas**:

```text
Comprobante confirmado
        │
        ├─► Controles deterministas ── hechos verificables: duplicado, fecha futura,
        │   (reglas contables)         descuadre, IGV, proveedor ajeno al histórico
        │
        ├─► XGBoost + SHAP ─────────── juicio aprendido de casos etiquetados;
        │   (supervisado)              reemplaza al Z-score como criterio de monto
        │
        └─► Isolation Forest ───────── novedad: patrones raros sin etiqueta previa
            (no supervisado)
                    │
                    ▼
        Puntaje de riesgo → semáforo → informe del LLM
```

## 2. Protocolo experimental

Antes de esta versión, el umbral del Isolation Forest se elegía **sobre el mismo conjunto de prueba** donde se informaban las métricas (`best_threshold(test_labels, test_scores)`), lo que infla los resultados. El protocolo actual (`ml_model/core.py`) lo corrige:

1. **Partición estratificada 60 / 20 / 20** (30 000 / 10 000 / 10 000 filas; 400 fraudes en validación y 400 en prueba).
2. **Estadísticas históricas por proveedor solo con compras legítimas de entrenamiento.** Validación y prueba no influyen en ningún estadístico.
3. **El umbral se elige en validación** maximizando F1 sobre la curva precisión–sensibilidad exacta. **La prueba se evalúa una sola vez.**
4. XGBoost usa **parada temprana** sobre validación y no usa `scale_pos_weight`: el desbalance se maneja con el umbral, de modo que las probabilidades siguen siendo interpretables (Brier = 0,0007).
5. El Isolation Forest se entrena **solo con compras legítimas**, como antes.
6. Intervalos de confianza al 95 % por *bootstrap* (500 remuestreos) sobre la prueba.

## 3. Variables

| Grupo | Variables | Lo usa |
|---|---|---|
| Contexto | categoría, tipo de comprobante, moneda, día de la semana, mes (seno/coseno) | ambos |
| Monto | log del monto en PEN, Z-score por proveedor, múltiplo sobre la mediana del proveedor | ambos |
| Impuestos | proporción IGV/subtotal, proporción de retención, descuadre total–subtotal–IGV | ambos |
| Histórico | proveedor desconocido | ambos |
| RUC y tiempo absoluto | RUC (one-hot), días desde el inicio | solo Isolation Forest |
| **Controles de dominio** | **desvío de la tasa de IGV, duplicado previo, días en el futuro** | solo XGBoost |

XGBoost excluye el RUC (alta cardinalidad; su información ya está en el Z-score por proveedor) y el índice temporal absoluto (evita que aprenda el calendario del dataset). Las tres variables de control replican comprobaciones que haría un auditor; son **relacionales** (comparan el comprobante con su propia aritmética, con la tasa declarada, con el historial o con la fecha de análisis) y no se pueden deducir de las columnas brutas.

## 4. Resultados en la partición de prueba

| Modelo | Precisión | Sensibilidad | F1 (IC 95 %) | Falsas alertas | Alertas / 1000 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Reglas contables (incluye Z-score) | 0,721 | 0,990 | 0,835 [0,810–0,862] | 1,59 % | 54,9 | — | — |
| Controles deterministas (sin Z-score) | 1,000 | 0,790 | 0,883 [0,855–0,909] | 0,00 % | 31,6 | — | — |
| Isolation Forest | 0,107 | 0,585 | 0,181 [0,163–0,202] | 20,39 % | 219,1 | 0,099 | 0,675 |
| XGBoost (todas las variables) | 0,997 | 0,983 | 0,990 [0,983–0,996] | 0,01 % | 39,4 | 0,999 | 1,000 |
| XGBoost (sin variables de control) | 0,895 | 0,578 | 0,702 [0,662–0,742] | 0,28 % | 25,8 | 0,666 | 0,847 |
| Reglas + Isolation Forest (sistema anterior) | 0,667 | 0,998 | 0,800 [0,775–0,827] | 2,07 % | 59,8 | — | — |
| **Controles deterministas + XGBoost (propuesto)** | **0,997** | **0,988** | **0,992 [0,986–0,998]** | **0,01 %** | **39,6** | — | — |

**Sensibilidad por tipo de fraude (prueba):**

| Modelo | Monto atípico | IGV inconsistente | Total mal calculado | Fecha futura | Proveedor desconocido | Duplicado |
|---|---|---|---|---|---|---|
| Reglas (con Z-score) | 98,8 % | 100 % | 94,9 % | 100 % | 100 % | 100 % |
| Controles deterministas | 0,0 % | 100 % | 94,9 % | 100 % | 100 % | 100 % |
| Isolation Forest | 97,5 % | 98,4 % | 89,8 % | 22,4 % | 4,3 % | 36,1 % |
| XGBoost | 93,8 % | 96,7 % | 100 % | 100 % | 100 % | 100 % |
| XGBoost sin variables de control | 100 % | 98,4 % | 8,5 % | 1,7 % | 89,9 % | 30,6 % |
| **Controles + XGBoost** | 93,8 % | 100 % | 100 % | 100 % | 100 % | 100 % |

### Lectura

- **Las falsas alertas del sistema anterior venían de una sola regla.** Los cinco controles deterministas tienen **0 falsas alertas** en 9 600 compras legítimas; las 153 falsas alertas de las reglas son todas del Z-score ≥ 3, porque los montos legítimos tienen cola pesada. XGBoost aprende cuándo un monto alto es normal para ese proveedor y baja las falsas alertas de 1,59 % a 0,01 % (de 153 a 1), a cambio de perder algo de sensibilidad en monto atípico (98,8 % → 93,8 %).
- **Por eso el híbrido propuesto no es un simple "O" de todas las reglas.** Los controles deterministas siempre alertan (son hechos verificables); el juicio sobre el monto lo hace XGBoost en lugar del Z-score.
- **El Isolation Forest solo es inutilizable como detector único** (precisión 0,107; 20 % de falsas alertas), consistente con el AUC bajo.

## 5. Explicabilidad (SHAP)

Cada alerta del clasificador lista las variables que más elevan su probabilidad, con valores **TreeSHAP exactos** que XGBoost calcula de forma nativa (`pred_contribs`), sin dependencias extra. Las contribuciones están en log-odds y **suman exactamente el logit de la probabilidad** (verificado en `tests/test_supervised.py`).

Importancia global (media del |SHAP| en prueba): descuadre aritmético (1,16), proveedor desconocido (0,77), días en el futuro (0,74), duplicado previo (0,70), múltiplo sobre la mediana (0,52), Z-score del monto (0,49), magnitud del monto (0,32), desvío de la tasa de IGV (0,23). Las variables de contexto (día, mes, moneda, categoría) casi no pesan, lo esperable en este dataset.

Ejemplo real del motor: un total con S/ 250 de descuadre produce probabilidad 99,3 % y la variable determinante es *Descuadre entre total, subtotal e IGV* (+9,58).

## 6. Experimentos de robustez (`evaluate.py`)

### 6.1 Validación cruzada de 5 pliegues

| Modelo | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Isolation Forest | 0,665 ± 0,020 | 0,094 ± 0,012 | 0,188 ± 0,007 |
| XGBoost | 0,999 ± 0,001 | 0,998 ± 0,002 | 0,989 ± 0,004 |
| XGBoost sin variables de control | 0,835 ± 0,011 | 0,620 ± 0,027 | 0,665 ± 0,028 |

La desviación baja en XGBoost indica que el resultado no depende de una partición afortunada.

### 6.2 Ablación: qué aprende el modelo por sí solo

Sin las variables de control, XGBoost cae de F1 0,990 a 0,702. Los colapsos son exactamente los fraudes **relacionales**: total mal calculado (8,5 %), fecha futura (1,7 %) y duplicado (30,6 %). Estas modalidades **no son visibles en las columnas brutas**; requieren ingeniería de variables con conocimiento contable. El aporte del modelo está en combinar esas señales y calibrar cuánto pesa cada una, no en descubrirlas.

### 6.3 Un tipo de fraude fuera (generalización)

Se entrena XGBoost sin ver un tipo de fraude (ni en entrenamiento ni en la calibración del umbral) y se mide cuánto de ese tipo detecta en prueba:

| Tipo retirado | Casos | XGBoost (sin haberlo visto) | Isolation Forest | Controles deterministas |
|---|---|---|---|---|
| Monto atípico | 81 | 0,0 % | 97,5 % | 0,0 % |
| IGV inconsistente | 61 | 90,2 % | 98,4 % | 100 % |
| Total mal calculado | 59 | 0,0 % | 40,7 % | 94,9 % |
| Fecha futura | 58 | 0,0 % | 19,0 % | 100 % |
| Proveedor desconocido | 69 | 0,0 % | 4,3 % | 100 % |
| Duplicado | 72 | 4,2 % | 36,1 % | 100 % |

**XGBoost no generaliza a patrones que no vio** (0 % en cinco de seis tipos). Es la razón de mantener las otras dos capas: los controles deterministas cubren las violaciones conocidas aunque el modelo nunca las haya visto, y el Isolation Forest aporta cierta cobertura de novedad para las anomalías de monto e IGV (97,5 % y 98,4 %), aunque a costa de muchas falsas alertas, por lo que en el motor solo suma riesgo cuando cae en la cola extrema (≥ P98).

## 7. Cómo se integra en el motor de riesgo

`stats_engine.py` suma un componente `ML_SUPERVISED` cuando la probabilidad supera el umbral calibrado en validación (0,746): **28 puntos** (Amarillo) o **40** (Rojo) si la probabilidad es ≥ 90 %. La evidencia incluye la probabilidad y las tres variables determinantes. El Z-score se conserva en el motor como señal explicable que se muestra al usuario; las métricas de la §4 corresponden al criterio *controles deterministas + XGBoost*. El LLM solo redacta: el puntaje y el semáforo son locales.

## 8. Límites y amenazas a la validez

1. **Datos sintéticos.** Un F1 de 0,99 mide qué tan bien se separan anomalías *inyectadas por reglas simples* de compras generadas con Faker; no estima el desempeño en comprobantes reales. Los fraudes del generador son "limpios" (p. ej. monto × 7–18). Un fraude real es más sutil.
2. **Cierta circularidad.** Las variables de control y los fraudes inyectados comparten la misma lógica contable, de modo que el modelo parte con ventaja. La ablación (§6.2) y el experimento de tipo fuera (§6.3) existen precisamente para dimensionarla.
3. **No generaliza a modalidades nuevas** (§6.3). Un modelo supervisado detecta lo que se le enseñó.
4. **Un único generador y una única semilla** en la partición principal; la validación cruzada mitiga esto para la comparación entre modelos, pero no sustituye una evaluación con otro dataset.
5. **El umbral maximiza F1**, que da el mismo peso a falsos positivos y negativos. En una auditoría real convendría fijarlo según el costo relativo de revisar una alerta frente a omitir una irregularidad.
6. **Una alerta es un indicio, no una prueba de fraude.** La decisión final es del auditor.

## 9. Reproducción

```bash
cd back_haifa
uv run python dataset/generador_faker.py      # dataset sintético (opcional; ya incluido)
uv run python ml_model/train.py               # entrena, evalúa y exporta (~30 s)
uv run python ml_model/evaluate.py            # CV y tipo de fraude fuera (~40 s)
uv run pytest                                 # 20 pruebas
```

Artefactos: `modelo_forense.joblib` (paquete de inferencia), `estadisticas_historicas.json`, `metricas_modelo.json`, `evaluacion_modelos.json`.

## 10. Qué actualizar en el informe

- **§2.2.7 y objetivos:** el esquema híbrido descrito (no supervisado + clasificador de árboles + SHAP) ya existe y está medido; se puede citar el resultado de la §4.
- **Capítulo V:** usar las tablas de §4 y §6 y el protocolo de §2. Conviene incluir la advertencia de la §8 en las conclusiones.
- **Coherencia con el código:** el informe menciona procesamiento local/*edge*, pero el OCR envía la imagen a un servicio externo (DeepSeek u OpenAI); el modelo de ML sí corre localmente. Conviene precisarlo.
- **Presupuesto:** las Tablas 2–4 suman S/ 1 900,00, pero el texto antes de la Tabla 4 dice S/ 2 000,00.
