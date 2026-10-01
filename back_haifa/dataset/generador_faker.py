#!/usr/bin/env python3
"""Genera un historico reproducible y plausible para una ferreteria peruana."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker


ROOT = Path(__file__).resolve().parent
DEFAULT_ROWS = 50_000
DEFAULT_SEED = 2026

CATEGORIES = {
    "materiales_construccion": (0.25, 2_900.0),
    "herramientas": (0.15, 1_150.0),
    "ferreteria_fijaciones": (0.14, 680.0),
    "electricidad": (0.11, 970.0),
    "plomeria": (0.10, 860.0),
    "seguridad_industrial": (0.08, 720.0),
    "transporte": (0.06, 540.0),
    "alimentacion_hotel": (0.05, 260.0),
    "servicios_profesionales": (0.04, 1_800.0),
    "otros": (0.02, 500.0),
}


@dataclass(frozen=True)
class Supplier:
    ruc: str
    name: str
    category: str
    typical_amount: float
    special_tax_eligible: bool = False


def valid_ruc(rng: random.Random) -> str:
    """Construye un RUC de persona juridica con digito verificador valido."""

    prefix = "20" + "".join(str(rng.randrange(10)) for _ in range(8))
    weights = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
    remainder = 11 - sum(int(digit) * weight for digit, weight in zip(prefix, weights)) % 11
    verifier = 0 if remainder == 10 else 1 if remainder == 11 else remainder
    return prefix + str(verifier)


def build_suppliers(fake: Faker, rng: random.Random, count: int = 84) -> list[Supplier]:
    categories = list(CATEGORIES)
    weights = [CATEGORIES[item][0] for item in categories]
    suffixes = ["S.A.C.", "E.I.R.L.", "S.R.L.", "S.A."]
    suppliers: list[Supplier] = []
    used_rucs: set[str] = set()

    for index in range(count):
        category = rng.choices(categories, weights=weights, k=1)[0]
        ruc = valid_ruc(rng)
        while ruc in used_rucs:
            ruc = valid_ruc(rng)
        used_rucs.add(ruc)
        base = CATEGORIES[category][1]
        typical = base * rng.uniform(0.55, 2.4)
        if category == "servicios_profesionales":
            name = f"{fake.name()} - Servicios Profesionales"
        else:
            commercial = fake.company().split(",")[0].strip()
            name = f"{commercial} {rng.choice(suffixes)}"
        suppliers.append(
            Supplier(
                ruc=ruc,
                name=name,
                category=category,
                typical_amount=round(typical, 2),
                special_tax_eligible=(category == "alimentacion_hotel" and index % 2 == 0),
            )
        )
    return suppliers


def weighted_supplier(rng: random.Random, suppliers: list[Supplier]) -> Supplier:
    # Una ferreteria concentra compras en pocos proveedores recurrentes.
    weights = [1 / math.pow(index + 3, 0.66) for index in range(len(suppliers))]
    return rng.choices(suppliers, weights=weights, k=1)[0]


def generate_normal_row(
    index: int,
    supplier: Supplier,
    rng: random.Random,
    np_rng: np.random.Generator,
    start: date,
    end: date,
) -> dict[str, object]:
    span = (end - start).days
    issued = start + timedelta(days=rng.randrange(span + 1))
    # Menor actividad dominical, sin convertirla en imposible.
    while issued.weekday() == 6 and rng.random() < 0.82:
        issued = start + timedelta(days=rng.randrange(span + 1))

    is_professional = supplier.category == "servicios_profesionales"
    document_type = (
        "recibo_honorarios"
        if is_professional and rng.random() < 0.86
        else rng.choices(["factura", "boleta"], weights=[0.92, 0.08], k=1)[0]
    )
    currency = "USD" if supplier.category in {"herramientas", "electricidad"} and rng.random() < 0.19 else "PEN"
    exchange_rate = round(3.48 + ((issued - start).days / max(span, 1)) * 0.25 + rng.gauss(0, 0.035), 3)

    total_pen_base = float(np_rng.lognormal(mean=math.log(supplier.typical_amount), sigma=0.48))
    total_pen_base = min(max(total_pen_base, 25), 95_000)
    taxable_subtotal_pen = total_pen_base

    if document_type == "recibo_honorarios":
        tax_rate = 0.0
        igv_pen = 0.0
        retention_pen = taxable_subtotal_pen * 0.08 if taxable_subtotal_pen > 1_500 else 0.0
        total_pen = taxable_subtotal_pen
    else:
        if supplier.special_tax_eligible and 2022 <= issued.year <= 2025:
            tax_rate = 10.0
        elif supplier.special_tax_eligible and issued.year == 2026:
            tax_rate = 10.5
        else:
            tax_rate = 18.0
        # Algunas adquisiciones legales son inafectas/exoneradas.
        if supplier.category == "otros" and rng.random() < 0.08:
            tax_rate = 0.0
        igv_pen = taxable_subtotal_pen * tax_rate / 100
        retention_pen = 0.0
        total_pen = taxable_subtotal_pen + igv_pen

    divisor = exchange_rate if currency == "USD" else 1.0
    subtotal = round(taxable_subtotal_pen / divisor, 2)
    igv = round(igv_pen / divisor, 2)
    retention = round(retention_pen / divisor, 2)
    total = round(total_pen / divisor, 2)
    amount_payable = round(total - retention, 2)
    series_prefix = "E001" if document_type == "recibo_honorarios" else ("F001" if document_type == "factura" else "B001")

    return {
        "transaction_id": f"TX-{index + 1:07d}",
        "ruc_proveedor": supplier.ruc,
        "proveedor": supplier.name,
        "categoria": supplier.category,
        "tipo_comprobante": document_type,
        "numero_comprobante": f"{series_prefix}-{index + 10_001:08d}",
        "fecha_emision": issued.isoformat(),
        "moneda": currency,
        "tipo_cambio": exchange_rate if currency == "USD" else 1.0,
        "subtotal": subtotal,
        "tasa_igv": tax_rate,
        "monto_igv": igv,
        "retencion_renta": retention,
        "monto_total": total,
        "monto_pagable": amount_payable,
        "monto_total_pen": round(total * divisor, 2),
        "ratio_igv": round(igv / subtotal, 5) if subtotal else 0.0,
        "es_fraude": 0,
        "tipos_fraude": "",
    }


def inject_frauds(
    rows: list[dict[str, object]],
    suppliers: list[Supplier],
    rng: random.Random,
    rate: float,
) -> list[dict[str, object]]:
    """Inyecta anomalias etiquetadas; una fila puede contener mas de una."""

    count = round(len(rows) * rate)
    selected = rng.sample(range(len(rows)), count)
    fraud_log: list[dict[str, object]] = []
    fraud_types = [
        "monto_atipico",
        "igv_inconsistente",
        "total_mal_calculado",
        "fecha_futura",
        "proveedor_desconocido",
        "duplicado",
    ]

    for position, row_index in enumerate(selected):
        row = rows[row_index]
        fraud = fraud_types[position % len(fraud_types)]
        if fraud == "monto_atipico":
            multiplier = rng.uniform(7, 18)
            for field in ("subtotal", "monto_igv", "monto_total", "monto_pagable", "monto_total_pen"):
                row[field] = round(float(row[field]) * multiplier, 2)
        elif fraud == "igv_inconsistente":
            row["monto_igv"] = round(float(row["subtotal"]) * rng.choice([0.07, 0.15, 0.24]), 2)
            row["ratio_igv"] = round(float(row["monto_igv"]) / max(float(row["subtotal"]), 0.01), 5)
        elif fraud == "total_mal_calculado":
            row["monto_total"] = round(float(row["monto_total"]) + rng.uniform(80, 900), 2)
            divisor = float(row["tipo_cambio"]) if row["moneda"] == "USD" else 1.0
            row["monto_total_pen"] = round(float(row["monto_total"]) * divisor, 2)
        elif fraud == "fecha_futura":
            row["fecha_emision"] = (date(2026, 10, 1) + timedelta(days=rng.randint(5, 240))).isoformat()
        elif fraud == "proveedor_desconocido":
            known = {supplier.ruc for supplier in suppliers}
            unknown = valid_ruc(rng)
            while unknown in known:
                unknown = valid_ruc(rng)
            row["ruc_proveedor"] = unknown
            row["proveedor"] = "PROVEEDOR NO REGISTRADO"
        elif fraud == "duplicado":
            # La copia siempre aparece después del original para preservar la secuencia contable.
            source = rows[rng.randrange(row_index)] if row_index > 0 else rows[1]
            row["ruc_proveedor"] = source["ruc_proveedor"]
            row["proveedor"] = source["proveedor"]
            row["numero_comprobante"] = source["numero_comprobante"]

        row["es_fraude"] = 1
        row["tipos_fraude"] = fraud
        fraud_log.append(
            {
                "transaction_id": row["transaction_id"],
                "tipo": fraud,
                "fila": row_index,
            }
        )
    return fraud_log


def generate(rows_count: int, seed: int, fraud_rate: float, output_dir: Path) -> None:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    # Faker no distribuye un proveedor es_PE; es_ES conserva nombres comerciales en español.
    fake = Faker("es_ES")
    Faker.seed(seed)
    suppliers = build_suppliers(fake, rng)
    start = date(2023, 1, 1)
    end = date(2026, 9, 30)

    rows = [
        generate_normal_row(index, weighted_supplier(rng, suppliers), rng, np_rng, start, end)
        for index in range(rows_count)
    ]
    fraud_log = inject_frauds(rows, suppliers, rng, fraud_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "dataset_entrenamiento.csv", index=False)
    (output_dir / "fraudes_inyectados.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "rows": rows_count,
                "fraud_rate": fraud_rate,
                "frauds": fraud_log,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "proveedores_sinteticos.json").write_text(
        json.dumps([asdict(item) for item in suppliers], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Dataset creado: {rows_count:,} filas; {len(fraud_log):,} anomalias.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fraud-rate", type=float, default=0.04)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    if not 0 < args.fraud_rate < 0.25:
        parser.error("--fraud-rate debe estar entre 0 y 0.25")
    generate(args.rows, args.seed, args.fraud_rate, args.output_dir)


if __name__ == "__main__":
    main()
