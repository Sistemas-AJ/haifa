"""Aplicación FastAPI, validación de archivos y publicación del frontend local."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from .agent import analyze_document, extract_document
from .config import PROJECT_ROOT, get_settings
from .schemas import AnalysisResponse, HealthResponse, OCRDocument, OCRResponse
from .stats_engine import load_assets


settings = get_settings()
SUPPORTED_MIME = {"image/jpeg", "image/png", "image/webp"}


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
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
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
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="El contenido no es una imagen válida.") from None
    # La PoC procesa un documento por vez; la llamada se mantiene en el proceso local.
    return extract_document(content, content_type, settings)


@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["analysis"])
async def analyze(document: OCRDocument) -> AnalysisResponse:
    """Analiza exclusivamente los datos que la persona confirmó en pantalla."""

    return analyze_document(document, settings)


frontend_dir = PROJECT_ROOT / "frontend"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def frontend_index() -> HTMLResponse:
    return HTMLResponse((frontend_dir / "index.html").read_text(encoding="utf-8"))


@app.get("/estilos.css", include_in_schema=False)
async def frontend_styles() -> Response:
    return Response(
        (frontend_dir / "estilos.css").read_text(encoding="utf-8"),
        media_type="text/css",
    )


@app.get("/app/app.js", include_in_schema=False)
async def frontend_script() -> Response:
    return Response(
        (frontend_dir / "app" / "app.js").read_text(encoding="utf-8"),
        media_type="application/javascript",
    )


def run() -> None:
    uvicorn.run("back_haifa.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()
