# Cómo funciona HAIFA por debajo

Este documento explica qué hace realmente HAIFA cuando recibe un comprobante, contra qué información lo compara y cuáles son los límites actuales de la prueba de concepto.

## Resumen del flujo

```text
Imagen del comprobante
          │
          ▼
OCR multimodal con DeepSeek u OpenAI
          │
          ▼
Confirmación y corrección humana
          │
          ├──────────────────────────────┐
          ▼                              ▼
XGBoost + SHAP, Isolation Forest   Reglas contables
y Z-score por proveedor           y documentales
          │                              │
          └──────────────┬───────────────┘
                         ▼
                  Puntaje de riesgo
                         │
                         ▼
                 Verde/Amarillo/Rojo
                         │
                         ▼
              Informe narrativo del LLM
```

El LLM no decide por sí solo el nivel de riesgo. El puntaje y el semáforo se calculan localmente; el LLM recibe el resultado matemático y lo convierte en un informe comprensible.

## 1. Extracción mediante OCR

El endpoint `POST /api/v1/ocr` recibe temporalmente una imagen JPG, PNG o WebP. El proveedor multimodal extrae:

- tipo de comprobante;
- RUC y nombre del proveedor;
- serie y número;
- fecha de emisión;
- moneda y tipo de cambio visible;
- subtotal, IGV, tasa, retención, total y monto pagable;
- categoría y concepto;
- nivel de confianza y advertencias de lectura.

La imagen no se escribe en disco ni se incorpora directamente al modelo estadístico. Antes de continuar, la interfaz muestra todos los campos para que una persona pueda corregir errores de OCR.

## 2. Contra qué se contrasta el comprobante

HAIFA no compara el documento contra todas las facturas existentes, precios de mercado, SUNAT ni información bancaria. En la PoC se utilizan tres fuentes de evaluación.

### 2.1 Histórico transaccional sintético

El archivo `back_haifa/dataset/dataset_entrenamiento.csv` contiene 50 000 compras sintéticas de una ferretería peruana. Simula facturas, boletas y recibos por honorarios en PEN y USD.

Para cada proveedor se calcularon:

- número de operaciones;
- media y desviación estándar del monto normalizado a soles;
- mediana, primer y tercer cuartil (P25–P75);
- percentiles P90, P95 y P99;
- desviación absoluta mediana (MAD);
- media y desviación del logaritmo del monto;
- coeficiente de variación y última fecha observada;
- categoría comercial habitual.

Las estadísticas se exportan en `back_haifa/ml_model/estadisticas_historicas.json`.

Cuando el RUC está en ese histórico, HAIFA calcula tres desviaciones complementarias:

```text
Z clásico = (monto actual - media histórica) / desviación estándar
Z robusto = 0,6745 × (monto actual - mediana) / MAD
Z logarítmico = (log(1 + monto actual) - media log) / desviación log
```

También se calcula la posición empírica exacta del monto entre las operaciones del proveedor y cuántas veces representa su mediana. El Z robusto reduce la influencia de importes históricos extremos y el Z logarítmico hace más interpretable una distribución monetaria sesgada. Ninguna de estas métricas demuestra fraude; señalan una desviación que necesita sustento.

### 2.2 XGBoost con explicación SHAP

`XGBClassifier` es un conjunto de árboles de decisión entrenado con las 50 000 compras etiquetadas (fraude / no fraude). A diferencia del Isolation Forest, aprende **qué combinación de señales distingue una operación irregular** y devuelve una probabilidad.

Sus variables son el contexto (categoría, tipo de comprobante, moneda, día y mes), el monto (logaritmo, Z-score y múltiplo sobre la mediana del proveedor), los impuestos (proporción de IGV, retención y descuadre aritmético) y tres señales de control: desvío entre el IGV calculado y la tasa declarada, comprobante ya registrado y días en el futuro.

Cuando la probabilidad supera el umbral calibrado en validación, el motor suma riesgo (28 puntos; 40 si la probabilidad es de 90 % o más) y muestra **las tres variables que más la elevaron**. Esas contribuciones son valores TreeSHAP exactos, calculados por XGBoost, y suman matemáticamente el logit de la probabilidad.

Sobre datos sintéticos, XGBoost alcanza F1 0,99 con 0,01 % de falsas alertas, frente a 0,18 y 20 % del Isolation Forest. Esa cifra mide la separación de fraudes inyectados, no el desempeño en comprobantes reales. No generaliza a tipos de fraude que no vio, por lo que no sustituye a las otras capas. Detalle completo en [`MODELO_ML.md`](MODELO_ML.md).

### 2.3 Isolation Forest

El modelo `IsolationForest` aprende cómo son las operaciones sintéticas consideradas legítimas. No aprende una lista cerrada de fraudes: intenta aislar combinaciones poco frecuentes.

Sus variables son:

- RUC del proveedor;
- categoría comercial;
- tipo de comprobante;
- moneda;
- día de la semana;
- mes y distancia temporal desde el inicio del histórico;
- logaritmo del monto total convertido a PEN;
- Z-score del monto por proveedor;
- relación entre el monto y la mediana del proveedor;
- indicador de proveedor desconocido;
- proporción del IGV respecto del subtotal;
- diferencia proporcional entre subtotal, IGV y total;
- proporción de retención.

El resultado del modelo se transforma en un percentil de anomalía. Por ejemplo, estar en el percentil 99,5 significa que la operación está en la cola más inusual frente a la referencia aprendida.

### 2.4 Reglas contables y documentales

El motor también ejecuta controles independientes del Machine Learning:

- longitud y dígito verificador del RUC;
- proveedor conocido o desconocido;
- duplicidad de RUC más serie/número;
- fecha futura o excesivamente antigua;
- igualdad entre subtotal más IGV y total;
- correspondencia entre el IGV calculado y la tasa declarada;
- uso de tasas de 0 %, 10 %, 10,5 % o 18 %;
- alcance temporal y categórico de las tasas especiales;
- ausencia de IGV en recibos por honorarios;
- consistencia de una retención de cuarta categoría;
- presencia de tipo de cambio en operaciones USD.

Estas reglas permiten detectar errores claros aunque el patrón estadístico parezca normal.

## 3. Cómo se obtiene el semáforo

Cada señal agrega puntos al riesgo. Los hallazgos críticos pueden elevar directamente el resultado a Rojo.

```text
Verde     Puntaje menor de 30 y sin hallazgos relevantes
Amarillo  Puntaje desde 30 o presencia de advertencias
Rojo      Puntaje desde 60 o presencia de un hallazgo crítico
```

El resultado contiene el puntaje, hallazgos, evidencia, métricas estadísticas y recomendación. La interfaz separa:

- la referencia del proveedor: mediana, P25–P75, P95, P99 y cantidad de operaciones;
- la desviación observada: percentil empírico, múltiplo sobre la mediana, Z robusto, Z clásico y Z logarítmico;
- el clasificador supervisado: probabilidad de XGBoost y variables determinantes;
- la anomalía multivariada: percentil y score de Isolation Forest;
- la trazabilidad del riesgo: cada regla aplicada, su explicación y los puntos que suma.

La suma se limita a 100 para presentarla. Si existe un hallazgo crítico, el resultado tiene un piso de 60; si existe una advertencia, tiene un piso de 30. La procedencia de la referencia se muestra como **histórico sintético** para evitar confundirla con datos de SUNAT o de una empresa real.

## 4. Ejemplo: factura de electrónica

Supóngase una factura con estos valores:

```text
Concepto: cables, tableros y accesorios eléctricos
Subtotal: S/ 1 000
IGV:      S/   180
Total:    S/ 1 180
```

El flujo esperado es:

1. El OCR la clasifica normalmente como `electricidad`.
2. El usuario confirma o corrige esa categoría.
3. Se verifica que S/ 1 000 más S/ 180 sea igual a S/ 1 180.
4. Se verifica que S/ 180 represente el 18 % del subtotal.
5. Se revisan RUC, fecha, moneda y número del comprobante.
6. Si el RUC aparece en el histórico, el monto se compara contra ese proveedor.
7. XGBoost estima la probabilidad de irregularidad e Isolation Forest evalúa la combinación completa frente a las compras históricas de referencia.
8. El motor genera el nivel de riesgo.
9. El LLM redacta el informe sin modificar el puntaje.

La palabra “electrónica” por sí sola no permite a HAIFA decidir si el precio de cada producto es razonable. La categoría describe el contexto estadístico, pero no sustituye un catálogo de artículos.

## 5. Qué ocurre con una factura real

Los proveedores del dataset actual son sintéticos. Por eso, el RUC de una factura real probablemente aparecerá como proveedor desconocido.

En ese caso:

- se genera una advertencia de proveedor fuera del histórico;
- no se calcula un Z-score individual confiable;
- XGBoost e Isolation Forest utilizan los patrones generales de monto, categoría, moneda, fecha e impuestos (la variable de proveedor desconocido queda activa);
- el sistema puede producir como mínimo un resultado Amarillo;
- un patrón extremadamente inusual puede producir Rojo.

Esto es correcto para una demostración de arquitectura, pero limita el uso del sistema para tomar decisiones sobre operaciones reales.

La comprobación de duplicidad también utiliza números presentes en el histórico sintético. Solo será útil operativamente cuando se cargue el registro real de comprobantes de la empresa.

## 6. Qué no valida la versión actual

HAIFA todavía no determina:

- si un producto tiene un precio comercial razonable;
- si la cantidad comprada corresponde al importe;
- si una compra electrónica guarda relación con el giro del negocio;
- si un proveedor existe, está activo o está habido en SUNAT;
- si la factura coincide con una cotización u orden de compra;
- si los bienes fueron recibidos físicamente;
- si se dividió una compra entre varios comprobantes para evitar controles;
- si una cuenta bancaria pertenece realmente al proveedor;
- si la condición MYPE permite aplicar una tasa especial;
- si el tipo de cambio utilizado es el oficial para la fecha.

El campo `concept` se utiliza como contexto narrativo, pero aún no existe extracción estructurada de cada línea, cantidad, unidad y precio unitario.

## 7. Diferencia entre componentes

| Componente | Responsabilidad | No hace |
|---|---|---|
| OCR multimodal | Lee los campos visibles | No determina el riesgo definitivo |
| Usuario | Confirma o corrige la lectura | No modifica el modelo entrenado |
| XGBoost + SHAP | Estima la probabilidad de irregularidad y explica sus causas | No generaliza a fraudes que no vio; no demuestra fraude |
| Isolation Forest | Detecta patrones estadísticamente inusuales sin etiquetas | Genera muchas falsas alertas por sí solo; no demuestra fraude |
| Métricas por proveedor | Comparan monto, dispersión, percentil y rango habitual | No funcionan individualmente para un proveedor nuevo |
| Reglas | Revisa cálculos, tasas, fechas y duplicidad | No consulta fuentes externas |
| LLM auditor | Explica el resultado matemático | No puede cambiar el puntaje local |

## 8. Cómo volverlo útil para una empresa real

El siguiente paso no consiste principalmente en cambiar el algoritmo, sino en reemplazar la referencia sintética por información representativa de la empresa:

```text
Registro histórico real y anonimizado
                │
                ▼
Limpieza y normalización de proveedores
                │
                ▼
Nuevo entrenamiento y estadísticas reales
                │
                ▼
Validación contra casos revisados por auditores
```

Para una versión operativa se recomienda incorporar:

1. Histórico real de compras y proveedores.
2. Maestro de RUC, categorías y cuentas autorizadas.
3. Extracción de líneas de detalle, cantidades y precios unitarios.
4. Catálogo interno o histórico de precios por producto.
5. Cruce con cotizaciones, órdenes de compra y recepción de bienes.
6. Validación opcional contra SUNAT.
7. Detección de fraccionamiento y relaciones entre varios comprobantes.
8. Evaluación con casos reales etiquetados y seguimiento de falsos positivos.

## 9. Interpretación correcta

La versión actual debe describirse como un demostrador de auditoría transaccional y contable. Es útil para mostrar cómo se combinan OCR, validación humana, Machine Learning, reglas explicables y un LLM.

No debe presentarse como un sistema que conoce precios de mercado, certifica comprobantes o determina fraude. Su valor real dependerá de la calidad y representatividad del histórico que se utilice para entrenarlo.
