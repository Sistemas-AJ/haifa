"""Configuracion central obtenida del entorno o del archivo .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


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
    openai_temperature: float | None = Field(default=None, alias="OPENAI_TEMPERATURE")
    llm_provider: Literal["auto", "deepseek", "openai"] = Field(
        default="auto", alias="LLM_PROVIDER"
    )
    max_image_mb: int = Field(default=10, alias="MAX_IMAGE_MB", ge=1, le=25)
    default_usd_pen_rate: float = Field(
        default=3.75, alias="DEFAULT_USD_PEN_RATE", gt=0
    )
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

    def temperature_for(self, provider: str, default: float = 0.0) -> float | None:
        """Determina la temperatura segun el proveedor y modelo configurados.

        Modelos como gpt-6-luna o modelos de razonamiento (o1, o3) solo admiten
        su valor por defecto (1) y devuelven 400 BadRequestError si se envia 0 o 0.1.
        Para ellos se devuelve None a fin de omitir el parametro en la llamada API.
        """
        if provider == "openai":
            if self.openai_temperature is not None:
                return self.openai_temperature
            model = self.openai_model.lower()
            if any(term in model for term in ("gpt-6", "luna", "o1", "o3", "reasoning")):
                return None
        return default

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
