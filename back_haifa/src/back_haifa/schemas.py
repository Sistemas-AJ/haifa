"""Contratos Pydantic compartidos por la API, el OCR y el motor estadistico."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentType(StrEnum):
    FACTURA = "factura"
    BOLETA = "boleta"
    RECIBO_HONORARIOS = "recibo_honorarios"
    DESCONOCIDO = "desconocido"


class Currency(StrEnum):
    PEN = "PEN"
    USD = "USD"


class Category(StrEnum):
    MATERIALES = "materiales_construccion"
    HERRAMIENTAS = "herramientas"
    FERRETERIA = "ferreteria_fijaciones"
    ELECTRICIDAD = "electricidad"
    PLOMERIA = "plomeria"
    SEGURIDAD = "seguridad_industrial"
    TRANSPORTE = "transporte"
    ALIMENTACION_HOTEL = "alimentacion_hotel"
    SERVICIOS_PROFESIONALES = "servicios_profesionales"
    OTROS = "otros"


class OCRDocument(BaseModel):
    """Campos visibles extraidos de un comprobante; todos son editables en UI."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_type: DocumentType = DocumentType.DESCONOCIDO
    ruc_supplier: str = Field(default="", max_length=11)
    supplier_name: str = Field(default="", max_length=160)
    document_number: str = Field(default="", max_length=40)
    issue_date: date | None = None
    currency: Currency = Currency.PEN
    exchange_rate: float | None = Field(default=None, gt=0, le=10)
    subtotal: float = Field(default=0, ge=0, le=100_000_000)
    igv_amount: float = Field(default=0, ge=0, le=100_000_000)
    tax_rate: float = Field(default=0, ge=0, le=100)
    retention_amount: float = Field(default=0, ge=0, le=100_000_000)
    total: float = Field(default=0, ge=0, le=100_000_000)
    amount_payable: float | None = Field(default=None, ge=0, le=100_000_000)
    category: Category = Category.OTROS
    concept: str = Field(default="", max_length=800)
    confidence: float = Field(default=0, ge=0, le=1)
    ocr_warnings: list[str] = Field(default_factory=list, max_length=12)

    @field_validator("ruc_supplier", mode="before")
    @classmethod
    def normalize_ruc(cls, value: object) -> str:
        return "".join(character for character in str(value or "") if character.isdigit())

    @field_validator("document_number", mode="before")
    @classmethod
    def normalize_document_number(cls, value: object) -> str:
        return str(value or "").upper().replace(" ", "")

    @field_validator("exchange_rate", mode="before")
    @classmethod
    def normalize_exchange_rate(cls, value: object) -> object:
        """El OCR suele representar un tipo de cambio no aplicable como cero."""

        if value is None or value == "":
            return None
        try:
            numeric = float(str(value).replace(",", "."))
        except (TypeError, ValueError):
            return value
        return None if numeric <= 0 else numeric

    @field_validator("issue_date", mode="before")
    @classmethod
    def normalize_empty_date(cls, value: object) -> object:
        return None if value in (None, "", "N/A", "null") else value

    @model_validator(mode="after")
    def default_amount_payable(self) -> "OCRDocument":
        if self.amount_payable is None:
            self.amount_payable = max(self.total - self.retention_amount, 0)
        return self


class OCRResponse(BaseModel):
    document: OCRDocument
    provider: str
    model: str
    notice: str = "Verifique y corrija los campos antes de confirmar el analisis."


class OCRBatchItem(BaseModel):
    filename: str
    result: OCRResponse | None = None
    error: str | None = None


class RiskLevel(StrEnum):
    VERDE = "Verde"
    AMARILLO = "Amarillo"
    ROJO = "Rojo"


class Finding(BaseModel):
    code: str
    severity: RiskLevel
    title: str
    detail: str
    evidence: str


class RiskContribution(BaseModel):
    code: str
    label: str
    points: int = Field(ge=0, le=100)
    explanation: str


class ShapDriver(BaseModel):
    """Variable que empujó la probabilidad de fraude hacia arriba (TreeSHAP, log-odds)."""

    feature: str
    label: str
    value: float | str | None = None
    contribution: float


class StatisticalEvaluation(BaseModel):
    risk_score: int = Field(ge=0, le=100)
    raw_risk_score: int = Field(default=0, ge=0)
    risk_level: RiskLevel
    anomaly_percentile: float = Field(ge=0, le=100)
    isolation_score: float
    fraud_probability: float | None = Field(default=None, ge=0, le=1)
    fraud_threshold: float | None = Field(default=None, ge=0, le=1)
    shap_drivers: list[ShapDriver] = Field(default_factory=list)
    z_score_supplier: float | None = None
    provider_known: bool
    historical_transactions: int = 0
    expected_mean: float | None = None
    expected_std: float | None = None
    expected_median: float | None = None
    expected_q1: float | None = None
    expected_q3: float | None = None
    expected_p95: float | None = None
    expected_p99: float | None = None
    coefficient_variation: float | None = None
    median_absolute_deviation: float | None = None
    robust_z_score: float | None = None
    log_z_score: float | None = None
    amount_percentile_supplier: float | None = None
    amount_vs_median: float | None = None
    difference_vs_median: float | None = None
    last_historical_transaction: date | None = None
    comparison_quality: str = "Sin base individual"
    data_origin: str = "synthetic"
    amount_pen: float = 0
    findings: list[Finding]
    risk_components: list[RiskContribution] = Field(default_factory=list)
    model_version: str


class AnalysisResponse(BaseModel):
    analysis_id: str
    analyzed_at: str
    risk_level: RiskLevel
    risk_score: int
    executive_summary: str
    recommendation: str
    report_markdown: str
    findings: list[Finding]
    statistics: StatisticalEvaluation
    llm_used: bool
    provider: str | None = None
    disclaimer: str = (
        "Resultado de apoyo para revision humana; no constituye una determinacion tributaria."
    )


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    llm_provider: str | None
    persistence: str = "disabled"
