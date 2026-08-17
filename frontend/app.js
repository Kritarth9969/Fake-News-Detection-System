/* VerifyAI Frontend JavaScript */
const API = "http://127.0.0.1:5000/api";

// ── State ──────────────────────────────────────────────────────────────────
const state = {
  history: JSON.parse(localStorage.getItem("verifyai_history") || "[]"),
  totalAnalyzed: parseInt(localStorage.getItem("verifyai_total") || "0"),
  totalTime: parseFloat(localStorage.getItem("verifyai_time") || "0"),
  sessionReal: 0,
  sessionFake: 0,
  modelMetrics: null,
  radarChart: null,
  sessionChart: null,
  confidenceChart: null,
};

// ── DOM Refs ───────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const newsInput   = $("newsInput");
const analyzeBtn  = $("analyzeBtn");
const btnLoader   = $("btnLoader");
const resultCard  = $("resultCard");
const resultPlaceholder = $("resultPlaceholder");
const resultContent     = $("resultContent");
const charCount   = $("charCount");
const toast       = $("toast");

// ── Toast ──────────────────────────────────────────────────────────────────
function showToast(msg, duration = 3000) {
  toast.textContent = msg;
  toast.classList.add("show");
  setTimeout(() => toast.classList.remove("show"), duration);
}

// ── Char Counter ───────────────────────────────────────────────────────────
newsInput.addEventListener("input", () => {
  charCount.textContent = newsInput.value.length.toLocaleString();
});

// ── Examples ───────────────────────────────────────────────────────────────
const realExamples = [
  "Scientists at Johns Hopkins University published a peer-reviewed study in the New England Journal of Medicine confirming that regular aerobic exercise reduces cardiovascular disease risk by 28% in adults over 50. The research involved 12,400 participants tracked over 7 years using standardized measurement protocols approved by the ethics committee.",
  "The Federal Reserve announced a 0.25% interest rate adjustment following its monthly policy committee meeting. Chairman Jerome Powell confirmed the decision was based on consumer price index data showing inflation stabilizing at 2.1% over the past quarter. Analysts from Goldman Sachs and JPMorgan described the move as consistent with forecasts.",
  "NASA's Perseverance rover has successfully collected its 23rd rock sample from the Jezero Crater on Mars. Scientists from the Jet Propulsion Laboratory confirmed the samples contain ancient sedimentary structures consistent with a former lake environment, advancing the search for potential signs of past microbial life.",
];
const fakeExamples = [
  "SHOCKING: Government scientists EXPOSED the truth about 5G towers — they're designed to control human thoughts! The mainstream media won't tell you THIS! Share before it gets deleted by the deep state!! 97% of people who saw this were HORRIFIED. Wake up sheeple!!!",
  "MIRACLE CURE: Doctors HATE this ancient herbal remedy that cures cancer in just 7 days! Big Pharma doesn't want you to be healthy — they're SUPPRESSING this information for profit. Forward to everyone you care about before it gets BANNED from the internet!",
  "EXPOSED: The moon landing was FAKED to distract from what's really happening. An anonymous whistleblower inside NASA has leaked 100% PROOF that has been suppressed and censored for 50 years! MUST SHARE before they take it down — the truth must come out!",
];

$("btnExampleReal").addEventListener("click", () => {
  newsInput.value = realExamples[Math.floor(Math.random() * realExamples.length)];
  charCount.textContent = newsInput.value.length.toLocaleString();
  showToast("📰 Real news example loaded");
});
$("btnExampleFake").addEventListener("click", () => {
  newsInput.value = fakeExamples[Math.floor(Math.random() * fakeExamples.length)];
  charCount.textContent = newsInput.value.length.toLocaleString();
  showToast("🚨 Fake news example loaded");
});
$("btnClear").addEventListener("click", () => {
  newsInput.value = "";
  charCount.textContent = "0";
  resultContent.style.display = "none";
  resultPlaceholder.style.display = "flex";
});

// ── Analyze ────────────────────────────────────────────────────────────────
analyzeBtn.addEventListener("click", async () => {
  const text = newsInput.value.trim();
  if (!text) { showToast("⚠️ Please enter some text first"); return; }
  if (text.length < 20) { showToast("⚠️ Text is too short (min 20 characters)"); return; }

  analyzeBtn.disabled = true;
  $("btn-text") && ($("btn-text").style.display = "none");
  btnLoader.classList.add("visible");

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed");
    displayResult(data, text);
    saveHistory(data, text);
    updateSessionStats(data);
  } catch (err) {
    showToast("❌ " + (err.message.includes("fetch") ? "Cannot connect to API. Start Flask server first." : err.message));
  } finally {
    analyzeBtn.disabled = false;
    btnLoader.classList.remove("visible");
  }
});

// ── Display Result ─────────────────────────────────────────────────────────
function displayResult(data, text) {
  resultPlaceholder.style.display = "none";
  resultContent.style.display = "block";

  const isReal = data.prediction === "REAL";
  const banner = $("verdictBanner");
  banner.className = "verdict-banner " + (isReal ? "real" : "fake");

  $("verdictIcon").textContent = isReal ? "✅" : "🚨";
  const vl = $("verdictLabel");
  vl.textContent = data.prediction;
  vl.className = "verdict-label " + (isReal ? "real" : "fake");
  $("verdictSublabel").textContent = data.risk_level;

  // Confidence ring
  $("confidenceValue").textContent = Math.round(data.confidence);
  drawConfidenceRing(data.confidence, isReal);

  // Probability bars
  animateBar("fakeBar", data.fake_probability);
  animateBar("realBar", data.real_probability);
  $("fakeProb").textContent = data.fake_probability.toFixed(1) + "%";
  $("realProb").textContent = data.real_probability.toFixed(1) + "%";

  // NLP Signals
  const nlp = data.nlp_analysis;
  animateBar("sensationalBar", nlp.sensational_score, 80);
  animateBar("credibilityBar", nlp.credibility_score, 80);
  animateBar("readabilityBar", Math.min(100, nlp.readability_score), 80);
  animateBar("diversityBar", nlp.lexical_diversity, 80);
  $("sensationalVal").textContent = nlp.sensational_score + "/100";
  $("credibilityVal").textContent = nlp.credibility_score + "/100";
  $("readabilityVal").textContent = Math.round(nlp.readability_score);
  $("diversityVal").textContent = nlp.lexical_diversity + "%";

  // Keywords
  const skEl = $("sensationalKeywords");
  const ckEl = $("credibilityKeywords");
  skEl.innerHTML = "";
  ckEl.innerHTML = "";
  (nlp.sensational_keywords || []).forEach(k => {
    const tag = document.createElement("span");
    tag.className = "kw-tag kw-sensational";
    tag.textContent = k;
    skEl.appendChild(tag);
  });
  (nlp.credibility_keywords || []).forEach(k => {
    const tag = document.createElement("span");
    tag.className = "kw-tag kw-credibility";
    tag.textContent = k;
    ckEl.appendChild(tag);
  });

  // Text stats
  $("tsWords").textContent = nlp.word_count;
  $("tsSentences").textContent = nlp.sentence_count;
  $("tsExclaim").textContent = nlp.exclamation_marks;
  $("tsCaps").textContent = nlp.caps_words;
  $("tsTime").textContent = data.processing_time_ms + "ms";

  resultContent.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function animateBar(id, value, maxWidth = 100) {
  const el = $(id);
  if (!el) return;
  el.style.width = "0%";
  setTimeout(() => {
    el.style.width = Math.min(maxWidth, Math.max(2, value)) + "%";
  }, 50);
}

function drawConfidenceRing(confidence, isReal) {
  const canvas = $("confidenceRing");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2, cy = h / 2, r = 34;
  const start = -Math.PI / 2;
  const end = start + (confidence / 100) * 2 * Math.PI;

  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, 2 * Math.PI);
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 7;
  ctx.stroke();

  const grad = ctx.createLinearGradient(0, 0, w, h);
  if (isReal) { grad.addColorStop(0, "#10b981"); grad.addColorStop(1, "#22d3ee"); }
  else { grad.addColorStop(0, "#ef4444"); grad.addColorStop(1, "#f97316"); }

  ctx.beginPath();
  ctx.arc(cx, cy, r, start, end);
  ctx.strokeStyle = grad;
  ctx.lineWidth = 7;
  ctx.lineCap = "round";
  ctx.stroke();
}

// ── History ────────────────────────────────────────────────────────────────
function saveHistory(data, text) {
  const item = {
    id: Date.now(),
    prediction: data.prediction,
    confidence: data.confidence,
    text: text.slice(0, 120) + (text.length > 120 ? "…" : ""),
    time: new Date().toLocaleTimeString(),
    processingMs: data.processing_time_ms,
  };
  state.history.unshift(item);
  if (state.history.length > 50) state.history.pop();
  state.totalAnalyzed++;
  state.totalTime += data.processing_time_ms;
  localStorage.setItem("verifyai_history", JSON.stringify(state.history));
  localStorage.setItem("verifyai_total", state.totalAnalyzed);
  localStorage.setItem("verifyai_time", state.totalTime);
  renderHistory();
  $("statTotal").textContent = state.totalAnalyzed;
  $("statAvgTime").textContent = (state.totalTime / state.totalAnalyzed).toFixed(0) + "ms";
}

function renderHistory() {
  const list = $("historyList");
  $("historyCount").textContent = state.history.length + " item" + (state.history.length !== 1 ? "s" : "");
  if (state.history.length === 0) {
    list.innerHTML = `<div class="history-empty"><div class="empty-icon">📋</div><p>No analysis history yet.</p><p class="empty-hint">Start by analyzing an article above!</p></div>`;
    return;
  }
  list.innerHTML = state.history.map(item => `
    <div class="history-item" onclick="loadHistoryItem('${item.id}')">
      <span class="hi-badge ${item.prediction.toLowerCase()}">${item.prediction}</span>
      <span class="hi-text">${escHtml(item.text)}</span>
      <span class="hi-conf">${item.confidence.toFixed(1)}%</span>
      <span class="hi-time">${item.time}</span>
    </div>
  `).join("");
}

function loadHistoryItem(id) {
  const item = state.history.find(h => h.id === parseInt(id));
  if (!item) return;
  newsInput.value = item.text.replace(/…$/, "");
  charCount.textContent = newsInput.value.length.toLocaleString();
  document.getElementById("detector").scrollIntoView({ behavior: "smooth" });
  showToast("📋 Loaded from history");
}

$("clearHistory").addEventListener("click", () => {
  state.history = [];
  state.totalAnalyzed = 0;
  state.totalTime = 0;
  state.sessionReal = 0;
  state.sessionFake = 0;
  localStorage.removeItem("verifyai_history");
  localStorage.removeItem("verifyai_total");
  localStorage.removeItem("verifyai_time");
  renderHistory();
  $("statTotal").textContent = "0";
  $("statAvgTime").textContent = "—";
  updateSessionChart();
  showToast("🗑️ History cleared");
});

function escHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ── Session Stats ──────────────────────────────────────────────────────────
function updateSessionStats(data) {
  if (data.prediction === "REAL") state.sessionReal++;
  else state.sessionFake++;
  updateSessionChart();
}

function updateSessionChart() {
  const ctx = $("sessionChart");
  if (!ctx) return;
  if (state.sessionChart) state.sessionChart.destroy();
  state.sessionChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Real", "Fake"],
      datasets: [{
        data: [state.sessionReal || 0, state.sessionFake || 0],
        backgroundColor: ["rgba(16,185,129,0.7)", "rgba(239,68,68,0.7)"],
        borderColor: ["#10b981", "#ef4444"],
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { color: "#94a3b8", font: { size: 11 } } },
        tooltip: { callbacks: { label: c => ` ${c.label}: ${c.raw}` } },
      },
      cutout: "65%",
    },
  });
}

// ── Model Metrics ──────────────────────────────────────────────────────────
async function loadMetrics() {
  try {
    const res = await fetch(`${API}/metrics`);
    if (!res.ok) throw new Error("No metrics");
    const data = await res.json();
    state.modelMetrics = data;

    const fmt = v => (v * 100).toFixed(1) + "%";
    $("statAccuracy").textContent = fmt(data.accuracy);
    $("statF1").textContent = fmt(data.f1_score);
    $("mAccuracy").textContent = fmt(data.accuracy);
    $("mPrecision").textContent = fmt(data.precision);
    $("mRecall").textContent = fmt(data.recall);
    $("mF1").textContent = fmt(data.f1_score);

    setTimeout(() => {
      $("mAccuracyBar").style.width = (data.accuracy * 100) + "%";
      $("mPrecisionBar").style.width = (data.precision * 100) + "%";
      $("mRecallBar").style.width = (data.recall * 100) + "%";
      $("mF1Bar").style.width = (data.f1_score * 100) + "%";
    }, 300);

    renderConfusionMatrix(data.confusion_matrix);
    renderRadarChart(data);
  } catch {
    $("confusionMatrix").innerHTML = `<div class="cm-loading">⚠️ Run <code>python train_model.py</code> and start Flask to load metrics.</div>`;
  }
}

function renderConfusionMatrix(cm) {
  if (!cm || cm.length < 2) return;
  const [[tn, fp], [fn, tp]] = cm;
  $("confusionMatrix").innerHTML = `
    <div style="font-size:0.72rem;color:var(--text3);text-align:center;margin-bottom:0.5rem;">Predicted →</div>
    <div class="cm-grid">
      <div></div>
      <div class="cm-header-label">Fake</div>
      <div class="cm-header-label">Real</div>
      <div class="cm-row-label">Fake</div>
      <div class="cm-cell tn"><span class="cm-val">${tn}</span><span class="cm-label">True Neg</span></div>
      <div class="cm-cell fp"><span class="cm-val">${fp}</span><span class="cm-label">False Pos</span></div>
      <div class="cm-row-label">Real</div>
      <div class="cm-cell fn"><span class="cm-val">${fn}</span><span class="cm-label">False Neg</span></div>
      <div class="cm-cell tp"><span class="cm-val">${tp}</span><span class="cm-label">True Pos</span></div>
    </div>
  `;
}

function renderRadarChart(data) {
  const ctx = $("radarChart");
  if (!ctx) return;
  if (state.radarChart) state.radarChart.destroy();
  const vals = [data.accuracy, data.precision, data.recall, data.f1_score, data.cv_mean].map(v => parseFloat((v * 100).toFixed(1)));
  state.radarChart = new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["Accuracy", "Precision", "Recall", "F1 Score", "CV Score"],
      datasets: [{
        label: "Model Performance",
        data: vals,
        backgroundColor: "rgba(99,102,241,0.2)",
        borderColor: "#6366f1",
        pointBackgroundColor: "#22d3ee",
        pointRadius: 4,
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 50, max: 100,
          ticks: { display: false },
          grid: { color: "rgba(255,255,255,0.06)" },
          pointLabels: { color: "#94a3b8", font: { size: 10 } },
          angleLines: { color: "rgba(255,255,255,0.06)" },
        },
      },
      plugins: { legend: { display: false } },
    },
  });
}

// ── API Health Check ───────────────────────────────────────────────────────
async function checkHealth() {
  const dot = $("statusDot");
  const txt = $("statusText");
  try {
    const res = await fetch(`${API}/health`, { signal: AbortSignal.timeout(3000) });
    const data = await res.json();
    if (data.status === "ok") {
      dot.className = "status-dot online";
      txt.textContent = data.model_loaded ? "API Online" : "API Online (no model)";
      if (data.model_loaded) loadMetrics();
    } else throw new Error();
  } catch {
    dot.className = "status-dot offline";
    txt.textContent = "API Offline";
  }
}

// ── Nav Active State ───────────────────────────────────────────────────────
const navLinks = document.querySelectorAll(".nav-link");
const sections = ["detector", "analytics", "history", "about"];

const observer = new IntersectionObserver(entries => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      navLinks.forEach(l => l.classList.remove("active"));
      const link = document.querySelector(`[href="#${e.target.id}"]`);
      if (link) link.classList.add("active");
    }
  });
}, { threshold: 0.3 });

sections.forEach(id => { const el = document.getElementById(id); if (el) observer.observe(el); });

// ── Init ───────────────────────────────────────────────────────────────────
(function init() {
  renderHistory();
  $("statTotal").textContent = state.totalAnalyzed;
  if (state.totalAnalyzed > 0) {
    $("statAvgTime").textContent = (state.totalTime / state.totalAnalyzed).toFixed(0) + "ms";
  }
  updateSessionChart();
  checkHealth();
  setInterval(checkHealth, 30000);
})();
