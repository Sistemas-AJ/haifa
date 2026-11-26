"""Cliente multimodal y orquestación de tool calling con fallback determinista."""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from openai import OpenAI

from .config import Settings, get_settings
from .schemas import AnalysisResponse, OCRDocument, OCRResponse, RiskLevel, StatisticalEvaluation
from .stats_engine import evaluate_statistics


OCR_SYSTEM_PROMPT = """Eres un extractor especializado en comprobantes peruanos.
Lee únicamente lo visible. Devuelve un objeto JSON, sin Markdown, compatible con estos campos:
document_type (factura|boleta|recibo_honorarios|desconocido), ruc_supplier, supplier_name,
document_number, issue_date (YYYY-MM-DD o null), currency (PEN|USD), exchange_rate,
subtotal, igv_amount, tax_rate, retention_amount, total, amount_payable, category,
concept, confidence (0..1), ocr_warnings (lista).
Categorías permitidas: materiales_construccion, herramientas, ferreteria_fijaciones,
electricidad, plomeria, seguridad_industrial, transporte, alimentacion_hotel,
servicios_profesionales, otros.
Para PEN usa exchange_rate=null; nunca uses cero. Para USD usa el tipo visible o null.
No inventes campos ilegibles: usa cero, cadena vacía o null y descríbelo en ocr_warnings.
En recibos por honorarios, registra la retención de renta en retention_amount, no como IGV."""

AUDIT_SYSTEM_PROMPT = """Eres un auditor forense peruano prudente. Debes solicitar la herramienta
evaluar_estadistica antes de emitir un dictamen. No declares que existe fraude: habla de indicadores
y necesidad de revisión. Usa exclusivamente los datos confirmados y los hallazgos devueltos por la
herramienta. No confundas un monto total con una tasa porcentual: tax_rate es la única tasa de IGV
confirmada. No agregues observaciones tributarias que no aparezcan en los hallazgos. Responde luego
en JSON con executive_summary, recommendation y report_markdown. El reporte debe ser conciso,
profesional, en español, y separar conclusión, evidencia y próximos pasos.
Si existe el hallazgo ML_SUPERVISED, puedes citar su probabilidad y las variables determinantes tal
como aparecen en la evidencia; no inventes otras variables ni cifras, y recuerda que la probabilidad
es un indicio de revisión y no una prueba de fraude."""


@dataclass
class ProviderClient:
    name: str
    model: str
    client: OpenAI


def _provider_clients(settings: Settings) -> list[ProviderClient]:
    clients: list[ProviderClient] = []
    if settings.llm_provider in ("auto", "deepseek") and settings.api_deepseek:
        clients.append(ProviderClient(
            "deepseek",
            settings.deepseek_model,
            OpenAI(api_key=settings.api_deepseek, base_url="https://api.deepseek.com"),
        ))
    if settings.llm_provider in ("auto", "openai") and settings.api_chat:
        clients.append(ProviderClient("openai", settings.openai_model, OpenAI(api_key=settings.api_chat)))
    return clients


def _json_text(value: str | None) -> dict[str, Any]:
    text = (value or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return json.loads(text)


def _is_temperature_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "temperature" in msg and (
        "unsupported" in msg or "not support" in msg or "default" in msg
    )


def _safe_chat_completion(
    provider: ProviderClient,
    messages: list[Any],
    settings: Settings,
    default_temperature: float = 0.0,
    **extra_kwargs: Any,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        **extra_kwargs,
    }
    temp = settings.temperature_for(provider.name, default=default_temperature)
    if temp is not None:
        kwargs["temperature"] = temp

    try:
        return provider.client.chat.completions.create(**kwargs)
    except Exception as exc:
        if _is_temperature_error(exc) and "temperature" in kwargs:
            kwargs.pop("temperature", None)
            return provider.client.chat.completions.create(**kwargs)
        raise


def extract_document(image: bytes, mime_type: str, settings: Settings | None = None) -> OCRResponse:
    settings = settings or get_settings()
    clients = _provider_clients(settings)
    if not clients:
        raise RuntimeError("Configure API_DEEPSEEK o API_CHAT en back_haifa/.env para usar OCR.")
    data_url = f"data:{mime_type};base64,{base64.b64encode(image).decode('ascii')}"
    errors: list[str] = []
    for provider in clients:
        try:
            response = _safe_chat_completion(
                provider=provider,
                messages=[
                    {"role": "system", "content": OCR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extrae este comprobante. Devuelve solo JSON."},
                            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                        ],
                    },
                ],
                settings=settings,
                default_temperature=0.0,
                response_format={"type": "json_object"},
            )
            document = OCRDocument.model_validate(_json_text(response.choices[0].message.content))
            return OCRResponse(document=document, provider=provider.name, model=provider.model)
        except Exception as exc:  # El siguiente proveedor es el fallback operativo.
            errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No se pudo completar el OCR. " + " | ".join(errors))


def _tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "evaluar_estadistica",
            "description": "Evalúa el comprobante confirmado con XGBoost (explicado con SHAP), Isolation Forest, Z-score y reglas contables.",
            "parameters": {
                "type": "object",
                "properties": {"confirmed": {"type": "boolean", "description": "Datos confirmados por la persona usuaria."}},
                "required": ["confirmed"],
                "additionalProperties": False,
            },
        },
    }


def _deterministic_report(document: OCRDocument, evaluation: StatisticalEvaluation) -> dict[str, str]:
    if evaluation.risk_level == RiskLevel.VERDE:
        summary = "No se identificaron señales materiales de anomalía en los controles ejecutados."
        recommendation = "Continuar con la revisión documental ordinaria y conservar el sustento de la operación."
    elif evaluation.risk_level == RiskLevel.AMARILLO:
        summary = "El comprobante presenta indicadores que requieren validación antes de su registro o pago."
        recommendation = "Solicitar sustento de los hallazgos y aprobar solo después de su aclaración."
    else:
        summary = "Se detectaron inconsistencias relevantes o patrones de alto riesgo que impiden una aprobación automática."
        recommendation = "Suspender el registro o pago y derivar el comprobante a revisión forense humana."
    evidence = "\n".join(
        f"- **{item.title}:** {item.evidence}" for item in evaluation.findings
    ) or "- No se registraron hallazgos de riesgo."
    markdown = (
        f"## Conclusión\n\n**Riesgo {evaluation.risk_level.value} ({evaluation.risk_score}/100).** "
        f"{summary}\n\n## Evidencia\n\n{evidence}\n\n## Acción recomendada\n\n{recommendation}"
    )
    return {"executive_summary": summary, "recommendation": recommendation, "report_markdown": markdown}


def _report_matches_confirmed_facts(report: dict[str, str], document: OCRDocument) -> bool:
    """Evita que la narración convierta importes monetarios en tasas inventadas."""

    combined = "\n".join(report.values())
    percentage_pattern = re.compile(
        r"(?:tasa|igv|impuesto)[^\n.]{0,45}?(\d+(?:[.,]\d+)?)\s*%",
        flags=re.IGNORECASE,
    )
    mentioned_rates = [float(value.replace(",", ".")) for value in percentage_pattern.findall(combined)]
    allowed_rates = [float(document.tax_rate)]
    if document.document_type.value == "recibo_honorarios" and document.retention_amount > 0 and document.total > 0:
        allowed_rates.append(document.retention_amount / document.total * 100)
    return all(
        any(math.isclose(rate, allowed, abs_tol=0.35) for allowed in allowed_rates)
        for rate in mentioned_rates
    )


def analyze_document(document: OCRDocument, settings: Settings | None = None) -> AnalysisResponse:
    settings = settings or get_settings()
    evaluation = evaluate_statistics(document, settings)
    report = _deterministic_report(document, evaluation)
    used_provider: str | None = None

    for provider in _provider_clients(settings):
        try:
            messages: list[Any] = [
                {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Datos confirmados por el usuario:\n" + document.model_dump_json(),
                },
            ]
            first = _safe_chat_completion(
                provider=provider,
                messages=messages,
                settings=settings,
                default_temperature=0.0,
                tools=[_tool_schema()],
                tool_choice={"type": "function", "function": {"name": "evaluar_estadistica"}},
            )
            assistant = first.choices[0].message
            if not assistant.tool_calls:
                raise ValueError("El modelo no solicitó la evaluación estadística.")
            messages.append(assistant.model_dump(exclude_none=True))
            for call in assistant.tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": evaluation.model_dump_json(),
                })
            final = _safe_chat_completion(
                provider=provider,
                messages=messages,
                settings=settings,
                default_temperature=0.1,
                response_format={"type": "json_object"},
            )
            candidate = _json_text(final.choices[0].message.content)
            for key in report:
                if not isinstance(candidate.get(key), str) or not candidate[key].strip():
                    raise ValueError(f"Campo narrativo inválido: {key}")
            candidate_report = {key: candidate[key].strip() for key in report}
            if not _report_matches_confirmed_facts(candidate_report, document):
                raise ValueError("La narración contiene una tasa no respaldada por los datos confirmados.")
            report = candidate_report
            used_provider = provider.name
            break
        except Exception:
            # El dictamen local permanece disponible; el siguiente cliente actúa como fallback.
            continue

    return AnalysisResponse(
        analysis_id=str(uuid4()),
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        risk_level=evaluation.risk_level,
        risk_score=evaluation.risk_score,
        findings=evaluation.findings,
        statistics=evaluation,
        llm_used=used_provider is not None,
        provider=used_provider,
        **report,
    )
