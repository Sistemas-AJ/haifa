"""API FastAPI interna y validación de comprobantes; no publica el frontend."""

from __future__ import annotations

import asyncio
import io
import json
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from .agent import analyze_document, extract_document
from .config import get_settings
from .schemas import AnalysisResponse, HealthResponse, OCRBatchItem, OCRDocument, OCRResponse
from .stats_engine import load_assets


settings = get_settings()
SUPPORTED_MIME = {"image/jpeg", "image/png", "image/webp"}
MAX_BATCH_FILES = 10
MAX_BATCH_CONCURRENCY = 3


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Precarga para fallar temprano si los artefactos ML no son compatibles.
    try:
        load_assets()
    except RuntimeError:
        pass
    yield


app = FastAPI(
    title="HAIFA API",
    version="0.1.0",
    description="Auditoría forense híbrida para comprobantes peruanos.",
    lifespan=lifespan,
)


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    model_ready = settings.model_path.exists() and settings.history_path.exists()
    return HealthResponse(
        status="ok" if model_ready else "setup_required",
        model_ready=model_ready,
        llm_provider=settings.selected_provider(),
    )


@app.get("/api/v1/model/metrics", tags=["system"])
async def model_metrics() -> dict:
    if not settings.metrics_path.exists():
        raise HTTPException(status_code=404, detail="Las métricas aún no fueron generadas.")
    return json.loads(settings.metrics_path.read_text(encoding="utf-8"))


@app.post("/api/v1/ocr", response_model=OCRResponse, tags=["analysis"])
async def ocr(file: UploadFile = File(..., description="JPG, PNG o WebP del comprobante")) -> OCRResponse:
    return await read_document(file)


async def read_document(file: UploadFile) -> OCRResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in SUPPORTED_MIME:
        raise HTTPException(status_code=415, detail="Use una imagen JPG, PNG o WebP.")
    limit = settings.max_image_mb * 1024 * 1024
    content = await file.read(limit + 1)
    await file.close()
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"La imagen supera {settings.max_image_mb} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="El contenido no es una imagen válida.") from None
    return await run_in_threadpool(extract_document, content, content_type, settings)


@app.post("/api/v1/ocr/batch", response_model=list[OCRBatchItem], tags=["analysis"])
async def ocr_batch(
    files: Annotated[list[UploadFile], File(min_length=1, max_length=MAX_BATCH_FILES)],
    mode: Annotated[Literal["parallel", "sequential"], Form()] = "parallel",
) -> list[OCRBatchItem]:
    """Devuelve un resultado o un error por archivo, en el orden recibido."""

    slots = asyncio.Semaphore(MAX_BATCH_CONCURRENCY)

    async def process(file: UploadFile) -> OCRBatchItem:
        filename = file.filename or "Imagen"
        try:
            async with slots:
                result = await read_document(file)
        except HTTPException as exc:
            return OCRBatchItem(filename=filename, error=exc.detail)
        except RuntimeError as exc:
            return OCRBatchItem(filename=filename, error=str(exc))
        return OCRBatchItem(filename=filename, result=result)

    if mode == "sequential":
        return [await process(file) for file in files]
    return await asyncio.gather(*(process(file) for file in files))


@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["analysis"])
async def analyze(document: OCRDocument) -> AnalysisResponse:
    """Analiza exclusivamente los datos que la persona confirmó en pantalla."""

    return analyze_document(document, settings)


def run() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("back_haifa.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run()
