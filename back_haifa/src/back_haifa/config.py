"""Configuracion central obtenida del entorno o del archivo .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Variables de ejecucion; las claves nunca tienen valores por defecto."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_chat: str | None = Field(default=None, alias="API_CHAT")
    api_deepseek: str | None = Field(default=None, alias="API_DEEPSEEK")
    deepseek_model: str = Field(default="deepseek-flash", alias="DEEPSEEK_MODEL")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")
    llm_provider: Literal["auto", "deepseek", "openai"] = Field(
        default="auto", alias="LLM_PROVIDER"
    )
    max_image_mb: int = Field(default=10, alias="MAX_IMAGE_MB", ge=1, le=25)
    default_usd_pen_rate: float = Field(
        default=3.75, alias="DEFAULT_USD_PEN_RATE", gt=0
    )
    allowed_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        alias="ALLOWED_ORIGINS",
    )

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]

    @property
    def model_path(self) -> Path:
        return BACKEND_ROOT / "ml_model" / "modelo_forense.joblib"

    @property
    def history_path(self) -> Path:
        return BACKEND_ROOT / "ml_model" / "estadisticas_historicas.json"

    @property
    def metrics_path(self) -> Path:
        return BACKEND_ROOT / "ml_model" / "metricas_modelo.json"

    @property
    def dataset_path(self) -> Path:
        return BACKEND_ROOT / "dataset" / "dataset_entrenamiento.csv"

    def selected_provider(self) -> Literal["deepseek", "openai"] | None:
        if self.llm_provider == "deepseek":
            return "deepseek" if self.api_deepseek else None
        if self.llm_provider == "openai":
            return "openai" if self.api_chat else None
        if self.api_deepseek:
            return "deepseek"
        if self.api_chat:
            return "openai"
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
