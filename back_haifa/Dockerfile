# syntax=docker/dockerfile:1
FROM python:3.12.9-slim-bookworm

# Copiamos version concreta y fija de uv
COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /uvx /bin/

# Variables de entorno para Python y uv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=8000

WORKDIR /app

# 1. Copiamos definiciones de dependencias primero para aprovechar el caché de Docker
COPY pyproject.toml uv.lock ./

# Instalamos dependencias sin instalar el proyecto todavía
RUN uv sync --frozen --no-install-project --no-dev

# 2. Copiamos código fuente y modelos/datos requeridos para inferencia
COPY src/ ./src/
COPY ml_model/ ./ml_model/
COPY dataset/ ./dataset/
COPY README.md ./

# 3. Instalamos el paquete en el entorno virtual
RUN uv sync --frozen --no-dev

# Colocamos el venv en el PATH
ENV PATH="/app/.venv/bin:$PATH"

# Verificación de salud interna dinámica según el PORT
HEALTHCHECK --interval=20s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/health')" || exit 1

# Ejecutamos uvicorn en 0.0.0.0 dinámicamente con el puerto configurado
CMD ["sh", "-c", "exec uvicorn back_haifa.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
