# Dataset sintético

`generador_faker.py` crea 50 000 compras reproducibles de una ferretería peruana entre 2023 y septiembre de 2026. Incluye proveedores recurrentes, categorías comerciales, PEN/USD, facturas, boletas, recibos por honorarios, IGV general y la tasa temporal aplicable a proveedores elegibles de alojamiento/restaurantes.

Las anomalías se guardan separadamente en `fraudes_inyectados.json` como *ground truth*. Los nombres y RUC son sintéticos; no representan contribuyentes reales.

```bash
uv run python dataset/generador_faker.py
```
