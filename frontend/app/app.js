/* Flujo de UI: selección -> OCR editable -> evaluación -> dictamen. */
const $ = (selector) => document.querySelector(selector);

const state = {
  file: null,
  previewUrl: null,
  ocr: null,
  analysisResult: null,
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
const confirmForm = $("#confirm-form");

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.remove("is-hidden");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.add("is-hidden"), 6500);
}

function setLoading(active, title = "Procesando comprobante", copy = "Esto puede tomar unos segundos.") {
  $("#loading-title").textContent = title;
  $("#loading-copy").textContent = copy;
  $("#loading").classList.toggle("is-hidden", !active);
}

function canGoToStep(step) {
  if (step === 1) return true;
  if (step === 2) return Boolean(state.ocr);
  if (step === 3) return Boolean(state.analysisResult);
  return false;
}

function updateStepsUI() {
  document.querySelectorAll(".step").forEach((element) => {
    const stepNumber = Number(element.dataset.step);
    const isActive = stepNumber === state.currentStep;
    const isCompleted = (stepNumber === 1 && state.ocr !== null) ||
                        (stepNumber === 2 && state.analysisResult !== null) ||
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

  if (state.file && state.ocr) {
    extractBtn?.classList.add("is-hidden");
    continueBtn?.classList.remove("is-hidden");
    reextractBtn?.classList.remove("is-hidden");
  } else {
    extractBtn?.classList.remove("is-hidden");
    continueBtn?.classList.add("is-hidden");
    reextractBtn?.classList.add("is-hidden");
    if (extractBtn) extractBtn.disabled = !state.file;
  }

  const toResultBtn = $("#to-result-button");
  if (toResultBtn) {
    toResultBtn.classList.toggle("is-hidden", !state.analysisResult);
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

function setFile(file) {
  if (!file) return;
  const allowed = ["image/jpeg", "image/png", "image/webp"];
  if (!allowed.includes(file.type)) return showToast("Selecciona una imagen JPG, PNG o WebP.");
  if (file.size > 10 * 1024 * 1024) return showToast("La imagen supera el límite de 10 MB.");

  const isNewFile = !state.file ||
    state.file.name !== file.name ||
    state.file.size !== file.size ||
    state.file.lastModified !== file.lastModified;

  if (isNewFile) {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = file;
    state.previewUrl = URL.createObjectURL(file);
    state.ocr = null;
    state.analysisResult = null;
    confirmForm.reset();
  }

  $("#image-preview").src = state.previewUrl;
  $("#confirm-preview").src = state.previewUrl;
  $("#file-name").textContent = file.name;
  $("#file-size").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
  $("#file-card").classList.remove("is-hidden");
  dropzone.classList.add("is-hidden");
  updateStepsUI();
}

function fillForm(document) {
  Object.entries(document).forEach(([key, value]) => {
    const field = confirmForm.elements.namedItem(key);
    if (!field || Array.isArray(value)) return;
    field.value = value ?? "";
  });
  const warnings = document.ocr_warnings || [];
  $("#ocr-advice").textContent = warnings.length
    ? `Revisa especialmente: ${warnings.join(" · ")}`
    : "La extracción no reportó campos dudosos. Aun así, compara los importes con la imagen.";
}

function formDocument() {
  const data = Object.fromEntries(new FormData(confirmForm));
  const numeric = ["exchange_rate", "subtotal", "igv_amount", "tax_rate", "retention_amount", "total", "amount_payable"];
  numeric.forEach((key) => { data[key] = data[key] === "" ? null : Number(data[key]); });
  data.confidence = state.ocr?.confidence ?? 1;
  data.ocr_warnings = state.ocr?.ocr_warnings ?? [];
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
  if (!state.file) return;
  setLoading(true, "Leyendo el comprobante", "Identificando emisor, fecha e importes.");
  try {
    const body = new FormData();
    body.append("file", state.file);
    const result = await api("/api/v1/ocr", { method: "POST", body });
    state.ocr = result.document;
    state.analysisResult = null;
    fillForm(result.document);
    goTo("confirm", 2);
  } catch (error) {
    showToast(error.message);
  } finally {
    setLoading(false);
  }
}

async function analyze(event) {
  event.preventDefault();
  if (!confirmForm.reportValidity()) return;
  setLoading(true, "Evaluando el riesgo", "Contrastando historial, aritmética y señales documentales.");
  try {
    const result = await api("/api/v1/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formDocument()),
    });
    state.analysisResult = result;
    renderResults(result);
    goTo("result", 3);
  } catch (error) {
    showToast(error.message);
  } finally {
    setLoading(false);
  }
}

function reset() {
  state.file = null;
  state.ocr = null;
  state.analysisResult = null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  fileInput.value = "";
  confirmForm.reset();
  $("#file-card").classList.add("is-hidden");
  dropzone.classList.remove("is-hidden");
  goTo("upload", 1);
}

document.querySelectorAll(".step").forEach((element) => {
  const stepTarget = Number(element.dataset.step);
  const handleStepNav = () => {
    if (canGoToStep(stepTarget)) {
      goTo(STEP_SECTIONS[stepTarget], stepTarget);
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
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => { event.preventDefault(); dropzone.classList.add("is-dragging"); }));
["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, (event) => { event.preventDefault(); dropzone.classList.remove("is-dragging"); }));
dropzone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));
$("#change-file").addEventListener("click", () => fileInput.click());
$("#extract-button").addEventListener("click", extract);
$("#reextract-button")?.addEventListener("click", extract);
$("#continue-button")?.addEventListener("click", () => goTo("confirm", 2));
$("#back-button").addEventListener("click", () => goTo("upload", 1));
$("#to-result-button")?.addEventListener("click", () => goTo("result", 3));
$("#back-to-confirm")?.addEventListener("click", () => goTo("confirm", 2));
$("#new-analysis").addEventListener("click", reset);
confirmForm.addEventListener("submit", analyze);

updateStepsUI();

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
