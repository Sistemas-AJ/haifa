"""Controles unitarios de las señales explicables de riesgo."""

from datetime import date, timedelta

from back_haifa.schemas import Category, DocumentType, OCRDocument, RiskLevel
from back_haifa.stats_engine import evaluate_statistics, valid_peruvian_ruc
from back_haifa.agent import _report_matches_confirmed_facts


def test_ruc_checksum() -> None:
    assert valid_peruvian_ruc("20100070970")
    assert not valid_peruvian_ruc("20100070971")
    assert not valid_peruvian_ruc("123")


def test_ocr_zero_exchange_rate_is_normalized() -> None:
    document = OCRDocument.model_validate({
        "currency": "PEN",
        "exchange_rate": 0,
        "ruc_supplier": 20100070970,
        "document_number": 12345,
        "issue_date": "",
    })
    assert document.exchange_rate is None
    assert document.ruc_supplier == "20100070970"
    assert document.document_number == "12345"
    assert document.issue_date is None


def test_report_cannot_confuse_total_with_tax_rate() -> None:
    document = OCRDocument.model_validate({
        "document_type": "factura",
        "currency": "PEN",
        "subtotal": 8.9,
        "igv_amount": 1.6,
        "tax_rate": 18,
        "total": 10.5,
    })
    incorrect = {
        "executive_summary": "La tasa total del 10.5% requiere validación.",
        "recommendation": "Revisar la tasa.",
        "report_markdown": "Se aplicó un IGV de 10,5 %.",
    }
    correct = {
        "executive_summary": "El total es S/ 10.50 y la tasa de IGV es 18 %.",
        "recommendation": "Revisar el RUC.",
        "report_markdown": "El subtotal y el IGV son aritméticamente consistentes.",
    }
    assert not _report_matches_confirmed_facts(incorrect, document)
    assert _report_matches_confirmed_facts(correct, document)


def test_arithmetic_error_is_red(normal_document: OCRDocument) -> None:
    document = normal_document.model_copy(update={"total": normal_document.total + 250})
    result = evaluate_statistics(document)
    assert result.risk_level == RiskLevel.ROJO
    assert "ARITHMETIC_ERROR" in {finding.code for finding in result.findings}


def test_future_date_is_red(normal_document: OCRDocument) -> None:
    document = normal_document.model_copy(update={"issue_date": date.today() + timedelta(days=10)})
    result = evaluate_statistics(document)
    assert result.risk_level == RiskLevel.ROJO
    assert "FUTURE_DATE" in {finding.code for finding in result.findings}


def test_unknown_provider_requires_review(normal_document: OCRDocument) -> None:
    # RUC estructuralmente válido de ejemplo que no pertenece al histórico sintético.
    document = normal_document.model_copy(update={"ruc_supplier": "20100070970"})
    result = evaluate_statistics(document)
    assert result.provider_known is False
    assert result.risk_level in {RiskLevel.AMARILLO, RiskLevel.ROJO}
    assert "PROVIDER_UNKNOWN" in {finding.code for finding in result.findings}


def test_receipt_rejects_igv(normal_document: OCRDocument) -> None:
    document = normal_document.model_copy(update={
        "document_type": DocumentType.RECIBO_HONORARIOS,
        "category": Category.SERVICIOS_PROFESIONALES,
        "igv_amount": 180,
        "tax_rate": 18,
        "subtotal": 1000,
        "total": 1180,
    })
    result = evaluate_statistics(document)
    assert result.risk_level == RiskLevel.ROJO
    assert "RH_WITH_IGV" in {finding.code for finding in result.findings}


def test_known_provider_exposes_professional_comparison(normal_document: OCRDocument) -> None:
    result = evaluate_statistics(normal_document)

    assert result.provider_known is True
    assert result.historical_transactions > 0
    assert result.expected_median is not None
    assert result.expected_q1 is not None
    assert result.expected_q3 is not None
    assert result.expected_p95 is not None
    assert result.amount_percentile_supplier is not None
    assert result.robust_z_score is not None
    assert result.log_z_score is not None
    assert result.comparison_quality in {"Baja", "Media", "Alta"}
    assert result.data_origin == "synthetic"


def test_extreme_amount_has_traceable_risk_contributions(normal_document: OCRDocument) -> None:
    total = 500_000.0
    subtotal = round(total / 1.18, 2)
    document = normal_document.model_copy(update={
        "subtotal": subtotal,
        "igv_amount": round(total - subtotal, 2),
        "total": total,
        "amount_payable": total,
    })

    result = evaluate_statistics(document)
    codes = {component.code for component in result.risk_components}

    assert result.amount_vs_median is not None and result.amount_vs_median > 1
    assert result.amount_percentile_supplier is not None and result.amount_percentile_supplier >= 99
    assert "AMOUNT_Z_EXTREME" in codes
    assert result.risk_score >= 60
