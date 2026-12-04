"""Pruebas de integración de los endpoints locales y su contrato JSON."""

import asyncio

import httpx
import pytest

from back_haifa import main
from back_haifa.main import app
from back_haifa.schemas import OCRDocument, OCRResponse


def api_client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


@pytest.mark.anyio
async def test_health_ready() -> None:
    async with api_client() as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["model_ready"] is True
    assert response.json()["persistence"] == "disabled"


@pytest.mark.anyio
async def test_metrics_are_served_but_frontend_is_not() -> None:
    async with api_client() as client:
        metrics = await client.get("/api/v1/model/metrics")
        home = await client.get("/")
    assert metrics.status_code == 200
    assert "hibrido_controles_xgboost" in metrics.json()["models"]
    assert home.status_code == 404


@pytest.mark.anyio
async def test_analysis_works_without_llm_key(normal_document: OCRDocument) -> None:
    async with api_client() as client:
        response = await client.post("/api/v1/analyze", json=normal_document.model_dump(mode="json"))
    assert response.status_code == 200
    payload = response.json()
    assert payload["risk_level"] in {"Verde", "Amarillo", "Rojo"}
    assert 0 <= payload["risk_score"] <= 100
    assert payload["llm_used"] is False
    assert payload["statistics"]["model_version"] == "haifa-hybrid-2.0"
    assert payload["statistics"]["data_origin"] == "synthetic"
    assert payload["statistics"]["expected_median"] is not None
    assert payload["statistics"]["amount_percentile_supplier"] is not None
    assert "risk_components" in payload["statistics"]


@pytest.mark.anyio
async def test_ocr_rejects_non_image() -> None:
    async with api_client() as client:
        response = await client.post(
            "/api/v1/ocr",
            files={"file": ("fake.png", b"not an image", "image/png")},
        )
    assert response.status_code == 400


@pytest.mark.anyio
@pytest.mark.parametrize("mode, expected_concurrency", [("parallel", 3), ("sequential", 1)])
async def test_ocr_batch_preserves_order_and_partial_results(monkeypatch, mode, expected_concurrency):
    active = peak = 0
    document = OCRDocument()
    original = main.read_document

    async def extract(file):
        nonlocal active, peak
        if file.filename == "invalid.png":
            return await original(file)
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.01 if file.filename == "first.png" else 0.001)
            return OCRResponse(document=document, provider="test", model="test")
        finally:
            active -= 1

    monkeypatch.setattr(main, "read_document", extract)
    names = ["first.png", "invalid.png", "third.png", "fourth.png", "fifth.png"]
    async with api_client() as client:
        response = await client.post(
            "/api/v1/ocr/batch",
            data={"mode": mode},
            files=[("files", (name, b"image", "image/png")) for name in names],
        )
    assert response.status_code == 200
    results = response.json()
    assert [item["filename"] for item in results] == names
    assert [item["result"] is not None for item in results] == [True, False, True, True, True]
    assert results[1]["error"] == "El contenido no es una imagen válida."
    assert peak == expected_concurrency
