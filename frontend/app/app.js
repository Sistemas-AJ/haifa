import { delegate } from "tippy.js";
import "tippy.js/dist/tippy.css";

const $ = (selector) => document.querySelector(selector);

const TOOLTIP_DEFINITIONS = {
  mediana: {
    tag: "Referencia central",
    title: "Mediana histórica",
    desc: "Punto medio de las compras históricas del proveedor: el 50% de las operaciones previas costaron menos y el otro 50% costaron más.",
    tip: "A diferencia del promedio, no se distorsiona si hubo compras pasadas inusualmente altas o bajas.",
  },
  rango: {
    tag: "Banda habitual (P25 – P75)",
    title: "Rango central intercuartílico",
    desc: "Zona central donde se concentra el 50% de las facturas habituales del proveedor (entre el cuartil 1 y el cuartil 3).",
    tip: "Si el comprobante actual cae dentro de esta banda, representa un importe ordinario y recurrente para este emisor.",
  },
  p95: {
    tag: "Umbral de alerta",
    title: "Percentil 95 (P95)",
    desc: "Límite superior que solo superó el 5% de las compras más cuantiosas del proveedor en todo su historial.",
    tip: "Superar este valor indica un desembolso inusualmente alto que amerita justificación o cotizaciones previas.",
  },
  history: {
    tag: "Base histórica",
    title: "Operaciones utilizadas",
    desc: "Cantidad total de comprobantes previos del proveedor registrados en la base sintética de referencia.",
    tip: "A mayor número de transacciones previas, más confiable y sólida es la referencia estadística.",
  },
  quality: {
    tag: "Confiabilidad",
    title: "Calidad de comparación",
    desc: "Nivel de representatividad estadística (Alta, Media, Baja o Sin base) según el volumen de operaciones históricas del proveedor.",
    tip: "Proveedores con pocas operaciones o nuevos activan alertas de contexto limitado.",
  },
  amount_percentile: {
    tag: "Posición empírica",
    title: "Percentil del monto",
    desc: "Ubicación exacta del comprobante respecto a todo el historial del proveedor. Por ejemplo, P98 supera al 98% de compras anteriores.",
    tip: "Valores cercanos o superiores a P95 señalan importes situados en el extremo superior de gasto.",
  },
  multiple: {
    tag: "Magnitud",
    title: "Veces sobre la mediana",
    desc: "Razón directa entre el monto de este comprobante y la mediana histórica (monto actual ÷ mediana).",
    tip: "Un 2.0× indica que el comprobante duplica el importe típico (100% de sobrecosto).",
  },
  robust_z: {
    tag: "Desviación robusta",
    title: "Z-score robusto",
    desc: "Mide cuántas desviaciones se aleja el monto usando la mediana y la MAD (Desviación Absoluta Mediana): 0.6745 × (monto - mediana) ÷ MAD.",
    tip: "Valores mayores a +2.5 σ evidencian un desvío estadístico significativo sin sesgos por extremos pasados.",
  },
  xgboost: {
    tag: "Machine Learning supervisado",
    title: "Probabilidad XGBoost",
    desc: "Probabilidad de que el comprobante se parezca a operaciones irregulares etiquetadas, estimada por un conjunto de árboles de decisión (XGBoost) que evalúa montos, impuestos, fechas y duplicidad a la vez.",
    tip: "Si supera el umbral del modelo se suma riesgo y se listan las variables que más pesaron (valores SHAP). Es un indicio para revisar, no una prueba de fraude.",
  },
  isolation: {
    tag: "Machine Learning",
    title: "Isolation Forest",
    desc: "Percentil de anomalía multivariada del modelo de Machine Learning evaluando simultáneamente importe, fecha, impuestos, categoría y RUC.",
    tip: "Estar en P99+ significa que la combinación general de atributos es extremadamente inusual en el histórico.",
  },
  mean: {
    tag: "Métrica técnica",
    title: "Media histórica",
    desc: "Promedio aritmético simple de todos los importes previos del proveedor convertidos a soles.",
    tip: "Suele ser mayor que la mediana cuando existen pocas facturas excepcionalmente grandes.",
  },
  std: {
    tag: "Métrica técnica",
    title: "Desviación estándar",
    desc: "Dispersión clásica de los montos históricos del proveedor alrededor de su media.",
    tip: "Una desviación alta indica que los montos de este proveedor varían mucho de una compra a otra.",
  },
  zscore: {
    tag: "Métrica técnica",
    title: "Z-score clásico",
    desc: "Desviación estándar clásica: (monto actual - media histórica) ÷ desviación estándar.",
    tip: "Valores superiores a +3.0 σ son atípicos en distribuciones normales, aunque sensibles a valores extremos.",
  },
  logz: {
    tag: "Métrica técnica",
    title: "Z-score logarítmico",
    desc: "Z-score calculado sobre la escala logarítmica de los montos para corregir el sesgo natural de las variables monetarias.",
    tip: "Proporciona una escala más simétrica y representativa para distribuciones asimétricas de compras.",
  },
  cv: {
    tag: "Métrica técnica",
    title: "Coeficiente de variación",
    desc: "Porcentaje que representa la desviación estándar respecto a la media (desviación ÷ media × 100).",
    tip: "Un CV mayor al 100% refleja una variabilidad comercial muy amplia en el proveedor.",
  },
  p99: {
    tag: "Métrica técnica",
    title: "Percentil 99 (P99)",
    desc: "Extremo superior del proveedor: solo 1 de cada 100 operaciones históricas alcanzó o superó este importe.",
    tip: "Superar el P99 clasifica la operación como un caso altamente extraordinario.",
  },
  last: {
    tag: "Contexto temporal",
    title: "Última operación",
    desc: "Fecha del comprobante más reciente registrado en el histórico para este proveedor.",
    tip: "Permite corroborar la vigencia y continuidad transaccional con el emisor.",
  },
  isolation_score: {
    tag: "Métrica técnica",
    title: "Score Isolation Forest",
    desc: "Puntaje de decisión directo generado por los árboles de aislamiento del modelo de scikit-learn.",
    tip: "Valores más negativos indican combinaciones más aisladas y difíciles de categorizar como normales.",
  },
  model: {
    tag: "Trazabilidad",
    title: "Versión del modelo",
    desc: "Identificador del artefacto del modelo entrenado y calibrado actualmente en producción.",
    tip: "Garantiza reproducibilidad y correspondencia con el archivo de métricas exportado.",
  },
};

function initTooltips() {
  delegate(document.body, {
    target: "[data-tooltip]",
    allowHTML: true,
    interactive: true,
    appendTo: () => document.body,
    placement: "left",
    theme: "haifa",
    maxWidth: 320,
    animation: "fade",
    delay: [60, 100],
    popperOptions: {
      strategy: "fixed",
      modifiers: [
        {
          name: "preventOverflow",
          options: {
            padding: 14,
            boundary: "viewport",
          },
        },
        {
          name: "flip",
          options: {
            fallbackPlacements: ["top", "bottom", "right"],
          },
        },
        {
          name: "offset",
          options: {
            offset: [0, 12],
          },
        },
      ],
    },
    content(reference) {
      const key = reference.dataset.tooltip;
      const def = TOOLTIP_DEFINITIONS[key];
      if (!def) return "";

      return `
        <div class="haifa-tooltip-card">
          <span class="haifa-tooltip-tag">${def.tag}</span>
          <h4 class="haifa-tooltip-title">${def.title}</h4>
          <p class="haifa-tooltip-desc">${def.desc}</p>
          <div class="haifa-tooltip-tip">
            <strong>💡 Clave:</strong> <span>${def.tip}</span>
          </div>
        </div>
      `;
    },
  });
}

const state = {
  documents: [],
  extracted: false,
  busy: false,
  currentStep: 1,
};

const STEP_SECTIONS = {
  1: "upload",
  2: "confirm",
  3: "result",
};

const sections = {
  upload: $("#upload-section"),
  confirm: $("#confirm-section"),
  result: $("#result-section"),
};
const dropzone = $("#dropzone");
const fileInput = $("#file-input");
const confirmations = $("#confirm-list");

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.remove("is-hidden");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.add("is-hidden"), 6500);
}

function setLoading(active, title = "Procesando comprobante", copy = "Esto puede tomar unos segundos.") {
  state.busy = active;
  $("main").inert = active;
  $("#loading-title").textContent = title;
  $("#loading-copy").textContent = copy;
  $("#loading").classList.toggle("is-hidden", !active);
}

function startAnalysisAnimation() {
  const phases = [
    "Evaluando señales de riesgo con XGBoost…",
    "Calculando el Z-score frente al historial…",
    "Revisando importes y consistencia tributaria…",
    "Preparando el dictamen…",
  ];
  const panel = $("#analysis-animation");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const interval = 600;
  let current = 0;
  const segments = panel.querySelectorAll(".analysis-track span");
  const render = () => {
    $("#analysis-phase").textContent = phases[current];
    segments.forEach((segment, index) => {
      segment.classList.toggle("is-past", index < current);
      segment.classList.toggle("is-current", index === current);
    });
  };
  render();
  panel.classList.remove("is-hidden");
  const timer = window.setInterval(() => {
    current += 1;
    render();
    if (current === phases.length - 1) window.clearInterval(timer);
  }, interval);
  const ready = reducedMotion
    ? Promise.resolve()
    : new Promise((resolve) => window.setTimeout(resolve, interval * phases.length));
  return {
    ready,
    stop() {
      window.clearInterval(timer);
      panel.classList.add("is-hidden");
    },
  };
}

function canGoToStep(step) {
  if (step === 1) return true;
  if (step === 2) return state.extracted;
  if (step === 3) return state.documents.some((item) => item.analysis);
  return false;
}

function updateStepsUI() {
  document.querySelectorAll(".step").forEach((element) => {
    const stepNumber = Number(element.dataset.step);
    const isActive = stepNumber === state.currentStep;
    const isCompleted = (stepNumber === 1 && state.extracted) ||
                        (stepNumber === 2 && canGoToStep(3)) ||
                        (stepNumber < state.currentStep);
    const isClickable = canGoToStep(stepNumber);

    element.classList.toggle("is-active", isActive);
    element.classList.toggle("is-complete", !isActive && isCompleted);
    element.classList.toggle("is-clickable", isClickable);
    element.classList.toggle("is-disabled", !isClickable);

    element.setAttribute("aria-disabled", String(!isClickable));
    element.setAttribute("tabindex", isClickable ? "0" : "-1");
    if (isActive) {
      element.setAttribute("aria-current", "step");
    } else {
      element.removeAttribute("aria-current");
    }
  });

  const extractBtn = $("#extract-button");
  const continueBtn = $("#continue-button");
  const reextractBtn = $("#reextract-button");

  if (state.extracted) {
    extractBtn?.classList.add("is-hidden");
    continueBtn?.classList.remove("is-hidden");
    reextractBtn?.classList.remove("is-hidden");
  } else {
    extractBtn?.classList.remove("is-hidden");
    continueBtn?.classList.add("is-hidden");
    reextractBtn?.classList.add("is-hidden");
    if (extractBtn) extractBtn.disabled = !state.documents.length;
  }

  const toResultBtn = $("#to-result-button");
  if (toResultBtn) {
    toResultBtn.classList.toggle("is-hidden", !canGoToStep(3));
  }
}

function goTo(name, step) {
  state.currentStep = step;
  Object.entries(sections).forEach(([key, element]) => element.classList.toggle("is-hidden", key !== name));
  updateStepsUI();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let payload = {};
  try { payload = await response.json(); } catch { /* respuesta sin JSON */ }
  if (!response.ok) {
    const detail = Array.isArray(payload.detail)
      ? payload.detail.map((item) => item.msg).join("; ")
      : payload.detail;
    throw new Error(detail || `No se pudo completar la solicitud (${response.status}).`);
  }
  return payload;
}

function setFiles(selection) {
  const files = Array.from(selection);
  if (!files.length || state.busy) return;
  if (files.length > 10) return showToast("Selecciona hasta 10 imágenes.");
  const allowed = ["image/jpeg", "image/png", "image/webp"];
  const invalid = files.find((file) => !allowed.includes(file.type) || !file.size || file.size > 10 * 1024 * 1024);
  if (invalid) return showToast(`${invalid.name}: selecciona una imagen JPG, PNG o WebP de hasta 10 MB.`);

  reset();
  state.documents = files.map((file) => ({ file, previewUrl: URL.createObjectURL(file) }));
  $("#file-list").replaceChildren(...files.map((file) => {
    const row = document.createElement("li");
    row.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
    return row;
  }));
  $("#file-list").classList.remove("is-hidden");
  updateStepsUI();
}

function renderConfirmations() {
  confirmations.replaceChildren();
  const multiple = state.documents.length > 1;
  for (const item of state.documents) {
    const details = document.createElement("details");
    details.name = "confirm-documents";
    const summary = document.createElement("summary");
    const extracted = item.ocr;
    summary.textContent = extracted?.document_number
      ? `${extracted.document_number} · ${item.file.name}`
      : item.file.name;

    if (!extracted) {
      const error = document.createElement("p");
      error.textContent = `No se pudo leer: ${item.ocrError}`;
      summary.textContent += " · Error de lectura";
      details.open = !multiple;
      details.append(summary, error);
      confirmations.append(details);
      continue;
    }

    const content = $("#confirm-template").content.cloneNode(true);
    const form = content.querySelector("form");
    item.form = form;
    item.details = multiple ? details : null;
    content.querySelector(".confirm-preview").src = item.previewUrl;
    for (const [key, value] of Object.entries(extracted)) {
      const field = form.elements.namedItem(key);
      if (field && !Array.isArray(value)) field.value = value ?? "";
    }
    const warnings = extracted.ocr_warnings || [];
    content.querySelector(".ocr-advice").textContent = warnings.length
      ? `Revisa especialmente: ${warnings.join(" · ")}`
      : "Compara los datos extraídos con la imagen.";
    form.addEventListener("submit", analyze);
    form.addEventListener("input", () => {
      item.analysis = null;
      updateStepsUI();
    });

    if (multiple) {
      details.append(summary, content);
      confirmations.append(details);
    } else {
      confirmations.append(content);
    }
  }
}

function formDocument(item) {
  const data = Object.fromEntries(new FormData(item.form));
  const numeric = ["exchange_rate", "subtotal", "igv_amount", "tax_rate", "retention_amount", "total", "amount_payable"];
  numeric.forEach((key) => { data[key] = data[key] === "" ? null : Number(data[key]); });
  data.confidence = item.ocr.confidence ?? 1;
  data.ocr_warnings = item.ocr.ocr_warnings ?? [];
  return data;
}

function formatMoney(value) {
  return value == null
    ? "Sin base"
    : Number(value).toLocaleString("es-PE", { style: "currency", currency: "PEN" });
}

function formatZScore(value) {
  if (value == null) return "Sin base";
  if (value > 10) return "> +10 σ";
  if (value < -10) return "< -10 σ";
  return `${Number(value).toFixed(2)} σ`;
}

function formatPercentile(value) {
  if (value == null) return "Sin base";
  if (value >= 99.5) return "> P99";
  return `P${Number(value).toLocaleString("es-PE", { maximumFractionDigits: 1 })}`;
}

function renderResults(result) {
  const verdict = $("#verdict-card");
  verdict.className = `verdict panel risk-${result.risk_level}`;
  verdict.style.setProperty("--score-angle", `${result.risk_score * 3.6}deg`);
  $("#risk-score").textContent = result.risk_score;
  $("#risk-level").textContent = `Riesgo ${result.risk_level}`;
  $("#executive-summary").textContent = result.executive_summary;
  $("#recommendation").textContent = result.recommendation;
  $("#disclaimer").textContent = result.disclaimer;

  const statistics = result.statistics;
  $("#metric-data-origin").textContent = statistics.data_origin === "synthetic"
    ? "HISTÓRICO SINTÉTICO"
    : "HISTÓRICO OPERATIVO";
  $("#metric-amount").textContent = formatMoney(statistics.amount_pen);
  $("#metric-median").textContent = formatMoney(statistics.expected_median);
  $("#metric-range").textContent = statistics.expected_q1 == null || statistics.expected_q3 == null
    ? "Sin base"
    : `${formatMoney(statistics.expected_q1)} – ${formatMoney(statistics.expected_q3)}`;
  $("#metric-p95").textContent = formatMoney(statistics.expected_p95);
  $("#metric-history").textContent = statistics.historical_transactions.toLocaleString("es-PE");
  $("#metric-quality").textContent = statistics.comparison_quality;
  $("#metric-amount-percentile").textContent = formatPercentile(statistics.amount_percentile_supplier);
  $("#metric-multiple").textContent = statistics.amount_vs_median == null
    ? "Sin base"
    : `${Number(statistics.amount_vs_median).toLocaleString("es-PE", { maximumFractionDigits: 1 })}×`;
  $("#metric-robust-z").textContent = formatZScore(statistics.robust_z_score);
  $("#metric-percentile").textContent = formatPercentile(statistics.anomaly_percentile);
  $("#metric-xgboost").textContent = statistics.fraud_probability == null
    ? "—"
    : `${(statistics.fraud_probability * 100).toLocaleString("es-PE", { maximumFractionDigits: 1 })} %`;
  $("#metric-mean").textContent = formatMoney(statistics.expected_mean);
  $("#metric-std").textContent = formatMoney(statistics.expected_std);
  $("#metric-zscore").textContent = formatZScore(statistics.z_score_supplier);
  $("#metric-logz").textContent = formatZScore(statistics.log_z_score);
  $("#metric-cv").textContent = statistics.coefficient_variation == null
    ? "Sin base"
    : `${Number(statistics.coefficient_variation).toLocaleString("es-PE", { maximumFractionDigits: 1 })} %`;
  $("#metric-p99").textContent = formatMoney(statistics.expected_p99);
  $("#metric-last").textContent = statistics.last_historical_transaction || "Sin base";
  $("#metric-isolation-score").textContent = Number(statistics.isolation_score).toFixed(4);
  $("#metric-model").textContent = statistics.model_version;
  $("#provider-context").textContent = statistics.provider_known
    ? `Proveedor conocido. La referencia usa ${statistics.historical_transactions.toLocaleString("es-PE")} operaciones sintéticas previas normalizadas a soles; no es información consultada a SUNAT.`
    : "Proveedor sin base individual. El puntaje utiliza el patrón global sintético y los controles documentales; no valida al proveedor ante SUNAT.";

  const riskList = $("#risk-components");
  riskList.replaceChildren();
  if (!statistics.risk_components.length) {
    const clean = document.createElement("div");
    clean.className = "clean-state";
    clean.textContent = "No se sumaron factores de riesgo. El resultado permanece en el nivel base.";
    riskList.append(clean);
  } else {
    statistics.risk_components.forEach((component) => {
      const item = document.createElement("article");
      item.className = "risk-component";
      const points = document.createElement("strong");
      points.className = "risk-points";
      points.textContent = `+${component.points}`;
      const body = document.createElement("div");
      const label = document.createElement("h3");
      const explanation = document.createElement("p");
      label.textContent = component.label;
      explanation.textContent = component.explanation;
      body.append(label, explanation);
      item.append(points, body);
      riskList.append(item);
    });
  }
  const capped = statistics.raw_risk_score > 100 ? " (limitado a 100)" : "";
  $("#risk-score-detail").textContent = `Suma de reglas: ${statistics.raw_risk_score} · resultado aplicado: ${result.risk_score}/100${capped}`;

  const list = $("#findings-list");
  list.replaceChildren();
  if (!result.findings.length) {
    const clean = document.createElement("div");
    clean.className = "clean-state";
    clean.textContent = "Los controles ejecutados no identificaron inconsistencias relevantes.";
    list.append(clean);
  } else {
    result.findings.forEach((finding) => {
      const item = document.createElement("article");
      item.className = `finding ${finding.severity === "Rojo" ? "is-red" : ""}`;
      const badge = document.createElement("span");
      badge.className = "finding-badge";
      badge.textContent = finding.severity === "Rojo" ? "!" : "i";
      const body = document.createElement("div");
      const title = document.createElement("h3");
      const detail = document.createElement("p");
      const evidence = document.createElement("small");
      title.textContent = finding.title;
      detail.textContent = finding.detail;
      evidence.textContent = finding.evidence;
      body.append(title, detail, evidence);
      item.append(badge, body);
      list.append(item);
    });
  }
}

async function extract() {
  if (!state.documents.length || state.busy) return;
  const multiple = state.documents.length > 1;
  setLoading(true, multiple ? "Leyendo los comprobantes" : "Leyendo el comprobante",
    "Identificando emisor, fecha e importes.");
  try {
    const body = new FormData();
    for (const item of state.documents) body.append(multiple ? "files" : "file", item.file);
    const payload = await api(multiple ? "/api/v1/ocr/batch" : "/api/v1/ocr", { method: "POST", body });
    const results = multiple ? payload : [{ result: payload }];
    state.documents.forEach((item, index) => {
      item.ocr = results[index].result?.document;
      item.ocrError = results[index].error;
      item.analysis = null;
      item.analysisError = null;
    });
    state.extracted = true;
    renderConfirmations();
    $("#analyze-button").disabled = !state.documents.some((item) => item.ocr);
    goTo("confirm", 2);
  } catch (error) {
    showToast(error.message);
  } finally {
    setLoading(false);
  }
}

function selectResult() {
  const item = state.documents[Number($("#result-select").value)];
  $("#individual-result").classList.toggle("is-hidden", !item.analysis);
  $("#result-error").textContent = item.analysis ? "" : item.analysisError || item.ocrError || "Evaluación pendiente.";
  if (item.analysis) renderResults(item.analysis);
}

function showResults() {
  const evaluated = state.documents.filter((item) => item.analysis);
  $("#batch-summary").classList.toggle("is-hidden", state.documents.length === 1);
  $("#batch-coverage").textContent = `${evaluated.length} de ${state.documents.length} comprobantes evaluados`;
  $("#batch-counts").replaceChildren(...["Verde", "Amarillo", "Rojo"].map((level) => {
    const count = evaluated.filter((item) => item.analysis.risk_level === level).length;
    const percentage = (count / evaluated.length).toLocaleString("es-PE", { style: "percent", maximumFractionDigits: 1 });
    const row = document.createElement("li");
    row.className = `risk-${level}`;
    row.textContent = `${level}: ${count} (${percentage})`;
    return row;
  }));
  $("#result-select").replaceChildren(...state.documents.map((item, index) => new Option(
    `${item.ocr?.document_number || item.file.name} · ${item.analysis?.risk_level || "Sin dictamen"}`, index,
  )));
  $("#result-select").value = state.documents.indexOf(evaluated[0]);
  selectResult();
  goTo("result", 3);
}

async function analyze(event) {
  event.preventDefault();
  if (state.busy) return;
  const readable = state.documents.filter((item) => item.form);
  const pending = readable.filter((item) => !item.analysis);
  if (!pending.length) {
    if (canGoToStep(3)) showResults();
    return;
  }
  for (const item of pending) {
    if (item.form.checkValidity()) continue;
    if (item.details) item.details.open = true;
    item.form.reportValidity();
    return;
  }

  setLoading(true, "Evaluando el riesgo", "Contrastando historial, aritmética y señales documentales.");
  const animation = startAnalysisAnimation();
  try {
    for (const [index, item] of pending.entries()) {
      if (pending.length > 1) $("#loading-title").textContent = `Evaluando ${index + 1} de ${pending.length}`;
      try {
        item.analysis = await api("/api/v1/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(formDocument(item)),
        });
        item.analysisError = null;
      } catch (error) {
        item.analysisError = error.message;
      }
      item.form.querySelector(".analysis-error")?.remove();
      if (item.analysisError) {
        const message = document.createElement("p");
        message.className = "analysis-error";
        message.textContent = item.analysisError;
        item.form.append(message);
      }
    }
    if (canGoToStep(3)) {
      await animation.ready;
      showResults();
    } else {
      showToast(pending[0].analysisError);
    }
  } finally {
    animation.stop();
    setLoading(false);
  }
}

function reset() {
  for (const item of state.documents) URL.revokeObjectURL(item.previewUrl);
  state.documents = [];
  state.extracted = false;
  fileInput.value = "";
  confirmations.replaceChildren();
  $("#file-list").replaceChildren();
  $("#file-list").classList.add("is-hidden");
  goTo("upload", 1);
}

document.querySelectorAll(".step").forEach((element) => {
  const stepTarget = Number(element.dataset.step);
  const handleStepNav = () => {
    if (canGoToStep(stepTarget)) {
      if (stepTarget === 3) showResults();
      else goTo(STEP_SECTIONS[stepTarget], stepTarget);
    } else {
      if (stepTarget === 2) {
        showToast("Primero carga un comprobante y extrae sus datos.");
      } else if (stepTarget === 3) {
        showToast("Primero confirma los datos y evalúa el comprobante.");
      }
    }
  };
  element.addEventListener("click", handleStepNav);
  element.addEventListener("keydown", (event) => {
    if (["Enter", " "].includes(event.key)) {
      event.preventDefault();
      handleStepNav();
    }
  });
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => { if (["Enter", " "].includes(event.key)) fileInput.click(); });
$("#select-file").addEventListener("click", (event) => { event.stopPropagation(); fileInput.click(); });
fileInput.addEventListener("change", () => setFiles(fileInput.files));
["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => { event.preventDefault(); dropzone.classList.add("is-dragging"); }));
["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, (event) => { event.preventDefault(); dropzone.classList.remove("is-dragging"); }));
dropzone.addEventListener("drop", (event) => setFiles(event.dataTransfer.files));
$("#extract-button").addEventListener("click", extract);
$("#reextract-button")?.addEventListener("click", extract);
$("#continue-button")?.addEventListener("click", () => goTo("confirm", 2));
$("#back-button").addEventListener("click", () => goTo("upload", 1));
$("#to-result-button").addEventListener("click", showResults);
$("#result-select").addEventListener("change", selectResult);
$("#back-to-confirm")?.addEventListener("click", () => goTo("confirm", 2));
$("#new-analysis").addEventListener("click", reset);
$("#analyze-button").addEventListener("click", analyze);

updateStepsUI();
initTooltips();

api("/api/v1/health").then((health) => {
  const status = $("#system-status");
  status.classList.add(health.model_ready ? "is-ready" : "is-warning");
  status.querySelector("span:last-child").textContent = health.model_ready
    ? `${health.llm_provider ? ` ${health.llm_provider}` : " · falta clave OCR"}`
    : "Preparación pendiente";
}).catch(() => {
  $("#system-status").classList.add("is-warning");
  $("#system-status span:last-child").textContent = "Servicio no disponible";
});
