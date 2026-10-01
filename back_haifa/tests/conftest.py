"""Fixtures construidas desde las estadísticas exportadas del modelo."""

import json

import pytest

from back_haifa.config import get_settings
from back_haifa.schemas import OCRDocument


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def normal_document() -> OCRDocument:
    history = json.loads(get_settings().history_path.read_text(encoding="utf-8"))
    ruc, stats = next(
        (ruc, value)
        for ruc, value in history["providers"].items()
        if value["category"] not in {"alimentacion_hotel", "servicios_profesionales"}
    )
    total = round(float(stats["median"]), 2)
    subtotal = round(total / 1.18, 2)
    igv = round(total - subtotal, 2)
    return OCRDocument(
        document_type="factura",
        ruc_supplier=ruc,
        supplier_name=stats["name"],
        document_number="F099-99999999",
        issue_date="2026-09-20",
        currency="PEN",
        subtotal=subtotal,
        igv_amount=igv,
        tax_rate=18,
        total=total,
        amount_payable=total,
        category=stats["category"],
        concept="Compra ordinaria de insumos",
        confidence=0.98,
    )
