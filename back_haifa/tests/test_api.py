"""Pruebas de integración de los endpoints locales y su contrato JSON."""

import httpx
import pytest

from back_haifa.main import app
from back_haifa.schemas import OCRDocument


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
async def test_metrics_and_frontend_are_served() -> None:
    async with api_client() as client:
        metrics = await client.get("/api/v1/model/metrics")
        home = await client.get("/")
    assert metrics.status_code == 200
    assert "hybrid_review" in metrics.json()
    assert home.status_code == 200
    assert "HAIFA" in home.text


@pytest.mark.anyio
async def test_analysis_works_without_llm_key(normal_document: OCRDocument) -> None:
    async with api_client() as client:
        response = await client.post("/api/v1/analyze", json=normal_document.model_dump(mode="json"))
    assert response.status_code == 200
    payload = response.json()
    assert payload["risk_level"] in {"Verde", "Amarillo", "Rojo"}
    assert 0 <= payload["risk_score"] <= 100
    assert payload["llm_used"] is False
    assert payload["statistics"]["model_version"] == "haifa-iforest-1.0"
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
