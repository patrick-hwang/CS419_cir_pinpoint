/* PinPoint CIR Studio v2 — Clean Light/Dark Mode & Multi-Model Comparison */

let overviewData = null;
let activeTab = "overview";
let activeModelId = null;
let compareModelId = null;
let chartMode = "ks"; // "ks" | "baselines" | "categories"
let breakdownMode = "split"; // "split" | "category" | "domain" | "speech" | "length" | "skin_tone"
let leaderboardFilter = "all"; // "all" | "ours" | "baselines"
let mainChart = null;
const COLORS = { a: "#2563eb", aRecall: "#0891b2", b: "#9333ea", bAlt: "#db2777" };

let currentPreset = "all";
let currentPage = 1;
let totalPages = 1;
let selectedQueryId = null;
let currentDetail = null;
let currentTopK = 10; // Calm default: Top-10 first, expandable to 25/50
let currentLabelFilter = "all";
let currentInspectorSubTab = "retrieved"; // "retrieved" | "side_by_side" | "positives" | "negatives"
let pendingUploadFile = null;

const fmt = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(4));
const pct = (v) => (v === null || v === undefined ? "—" : (Number(v) * 100).toFixed(1) + "%");
const isDark = () => document.documentElement.classList.contains("dark");

/* ==================== SVG ICONS (No Emojis) ==================== */
const ICONS = {
  check: `<svg class="w-3 h-3 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  alert: `<svg class="w-3 h-3 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`,
  up: `<svg class="w-3 h-3 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m18 15-6-6-6 6"/></svg>`,
  down: `<svg class="w-3 h-3 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>`,
  trash: `<svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></svg>`,
};

/* ==================== THEME ==================== */
function toggleTheme() {
  const root = document.documentElement;
  const nowDark = !root.classList.contains("dark");
  root.classList.toggle("dark", nowDark);
  localStorage.setItem("pp_theme", nowDark ? "dark" : "light");
  if (overviewData) renderMainChart();
}

/* ==================== SUB-TABS ==================== */
const SUBTAB_DEFAULTS = { overview: "summary", models: "list" };
const subTabState = (() => {
  try {
    return JSON.parse(localStorage.getItem("pp_subtabs") || "{}");
  } catch {
    return {};
  }
})();

function setSubTab(group, key) {
  subTabState[group] = key;
  localStorage.setItem("pp_subtabs", JSON.stringify(subTabState));
  document.querySelectorAll(`[data-subtab-btn^="${group}:"]`).forEach((btn) => {
    const on = btn.dataset.subtabBtn === `${group}:${key}`;
    btn.setAttribute("aria-selected", on ? "true" : "false");
    btn.tabIndex = on ? 0 : -1;
  });
  document.querySelectorAll(`[data-subtab-panel^="${group}:"]`).forEach((panel) => {
    panel.hidden = panel.dataset.subtabPanel !== `${group}:${key}`;
  });
  if (group === "overview" && key === "chart") renderMainChart();
  if (group === "models" && key === "list") renderModelsList();
}

function initSubTabs() {
  Object.keys(SUBTAB_DEFAULTS).forEach((group) => {
    const saved = subTabState[group];
    const valid = saved && document.querySelector(`[data-subtab-btn="${group}:${saved}"]`);
    setSubTab(group, valid ? saved : SUBTAB_DEFAULTS[group]);
  });
  // Arrow-key navigation inside each tablist
  document.querySelectorAll('[role="tablist"][data-subtab-group]').forEach((list) => {
    list.addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      const tabs = [...list.querySelectorAll('[role="tab"]')];
      const idx = tabs.indexOf(document.activeElement);
      if (idx < 0) return;
      e.preventDefault();
      let next = idx;
      if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
      if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
      if (e.key === "Home") next = 0;
      if (e.key === "End") next = tabs.length - 1;
      const [group, key] = tabs[next].dataset.subtabBtn.split(":");
      setSubTab(group, key);
      tabs[next].focus();
    });
  });
}

const SEG_ON = "cursor-pointer px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors duration-150 bg-white dark:bg-slate-700 text-blue-600 dark:text-white shadow-sm";
const SEG_OFF = "cursor-pointer px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors duration-150 text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white";
const CHIP_ON = "cursor-pointer px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors duration-150 bg-blue-600 dark:bg-indigo-600 text-white border-blue-600 dark:border-indigo-500";
const CHIP_OFF = "cursor-pointer px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors duration-150 bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-200 dark:border-slate-700 hover:bg-slate-200 dark:hover:bg-slate-700";

/* ==================== TABS ==================== */
function switchTab(tab) {
  activeTab = tab;
  ["overview", "explorer", "models"].forEach((t) => {
    document.getElementById(`tab-${t}`).classList.toggle("hidden", t !== tab);

    const deskBtn = document.getElementById(`tab-btn-${t}`);
    if (deskBtn) {
      deskBtn.className =
        t === tab
          ? "cursor-pointer px-3.5 py-1.5 text-xs font-semibold rounded-lg transition-colors duration-200 bg-white dark:bg-slate-700 text-blue-600 dark:text-white shadow-sm"
          : "cursor-pointer px-3.5 py-1.5 text-xs font-semibold rounded-lg transition-colors duration-200 text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white";
      deskBtn.setAttribute("aria-current", t === tab ? "page" : "false");
    }

    const mobBtn = document.getElementById(`mob-tab-${t}`);
    if (mobBtn) {
      mobBtn.className =
        t === tab
          ? "cursor-pointer flex-1 py-1.5 text-xs font-semibold rounded-lg text-center bg-blue-600 text-white"
          : "cursor-pointer flex-1 py-1.5 text-xs font-semibold rounded-lg text-center text-slate-600 dark:text-slate-400";
      mobBtn.setAttribute("aria-current", t === tab ? "page" : "false");
    }
  });

  if (tab === "explorer") {
    renderPresetChips();
    loadQueries();
  } else if (tab === "models") {
    renderModelsList();
  }
}

/* ==================== LIGHTBOX ==================== */
let lightboxTrigger = null;
function openLightbox(url, caption, trigger) {
  lightboxTrigger = trigger || document.activeElement;
  const dlg = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = url;
  document.getElementById("lightbox-img").alt = caption;
  document.getElementById("lightbox-caption").textContent = caption;
  if (!dlg.open) dlg.showModal();
}
function closeLightbox() {
  const dlg = document.getElementById("lightbox");
  if (dlg.open) dlg.close();
}
document.getElementById("lightbox").addEventListener("close", () => {
  if (lightboxTrigger && document.contains(lightboxTrigger)) lightboxTrigger.focus();
  lightboxTrigger = null;
});

/* ==================== INITIALIZATION & MODEL SWITCHING ==================== */
function compareParam() {
  return compareModelId === "" ? "none" : (compareModelId || "");
}

async function init() {
  initSubTabs();
  try {
    switchTab("overview");
    await refreshOverview();
    populateCategoryFilter();
    renderPresetChips();
  } catch (err) {
    console.error("Failed to initialize PinPoint UI:", err);
    const sub = document.getElementById("header-subtitle");
    if (sub) sub.textContent = "Không tải được dữ liệu — kiểm tra server";
  }
}

async function refreshOverview() {
  const params = new URLSearchParams();
  if (activeModelId) params.set("model_id", activeModelId);
  const cmp = compareParam();
  if (cmp) params.set("compare_id", cmp);
  const resp = await fetch(`/api/overview?${params.toString()}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  overviewData = await resp.json();
  activeModelId = overviewData.active_model.model_id;
  compareModelId = overviewData.compare_model ? overviewData.compare_model.model_id : "";

  populateModelSelectors();
  renderOverview();
  renderModelsList();
}

function populateModelSelectors() {
  const models = overviewData.models;
  const activeSel = document.getElementById("active-model-select");
  activeSel.innerHTML = models
    .map((m) => `<option value="${m.model_id}" ${m.model_id === activeModelId ? "selected" : ""}>${escapeHtml(m.display_name)}</option>`)
    .join("");
  const activeObj = models.find((m) => m.model_id === activeModelId);
  const activeLbl = document.getElementById("active-model-label");
  if (activeLbl && activeObj) {
    activeLbl.textContent = activeObj.display_name;
    activeLbl.title = activeObj.display_name;
  }
}

async function onChangeActiveModel(modelId) {
  activeModelId = modelId;
  if (compareModelId === activeModelId) compareModelId = "";
  await refreshOverview();
  if (activeTab === "explorer") await loadQueries();
  if (selectedQueryId) await selectQuery(selectedQueryId);
}

async function onChangeCompareModel(compId) {
  compareModelId = compId;
  await refreshOverview();
  renderPresetChips();
  if (activeTab === "explorer") await loadQueries();
  if (selectedQueryId) await selectQuery(selectedQueryId);
}

/* ==================== OVERVIEW RENDERING ==================== */
function deltaBadgeHtml(curr, base, higherIsBetter = true) {
  if (base === null || base === undefined) return "";
  const diff = curr - base;
  if (Math.abs(diff) < 1e-5) return `<span class="text-[11px] font-mono text-slate-500 dark:text-slate-400">0.0000</span>`;
  const good = higherIsBetter ? diff > 0 : diff < 0;
  const cls = good
    ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800"
    : "bg-rose-50 text-rose-700 dark:bg-rose-950/70 dark:text-rose-300 border-rose-200 dark:border-rose-800";
  const sign = diff > 0 ? "+" : "";
  return `<span class="inline-flex items-center px-1.5 py-0.5 rounded-md text-[11px] font-mono font-semibold border ${cls}">${sign}${diff.toFixed(4)}</span>`;
}

const COMPARE_HINTS = {
  summary: "Mỗi thẻ hiện giá trị của B và chênh lệch Δ.",
  chart: "Biểu đồ thêm đường/cột của B (màu tím).",
  breakdown: "Bảng thêm cột Δ mAP@10 cho từng nhóm.",
  explorer: "Danh sách hiện Δ mAP@10 của từng truy vấn; mở khóa lọc nhanh Tăng/Giảm và tab So sánh.",
  inspector: "Xem kết quả A và B cạnh nhau cho truy vấn này.",
};

function compareBarHtml(slot) {
  if (!overviewData) return "";
  const a = overviewData.active_model.display_name;
  const b = overviewData.compare_model;
  const id = `compare-select-${slot}`;
  const opts =
    `<option value="" ${!b ? "selected" : ""}>Không so sánh</option>` +
    overviewData.models
      .filter((m) => m.model_id !== activeModelId)
      .map((m) => `<option value="${m.model_id}" ${b && m.model_id === b.model_id ? "selected" : ""}>${escapeHtml(m.display_name)}</option>`)
      .join("");
  return `
  <div class="rounded-xl border ${b ? "border-purple-200 dark:border-purple-900/60 bg-purple-50/40 dark:bg-purple-950/20" : "border-dashed border-slate-300 dark:border-slate-700"} px-4 py-3 space-y-1.5">
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2 text-sm">
      <span class="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">So sánh</span>
      <span class="inline-flex items-center gap-1.5 min-w-0"><span class="w-2.5 h-2.5 rounded-full bg-blue-600 shrink-0" aria-hidden="true"></span><span class="font-semibold text-slate-900 dark:text-white truncate max-w-[260px]" title="${escapeHtml(a)}">A · ${escapeHtml(a)}</span></span>
      <span class="text-slate-500 dark:text-slate-400">với</span>
      <span class="inline-flex items-center gap-1.5 min-w-0 w-full sm:w-auto"><span class="w-2.5 h-2.5 rounded-full ${b ? "bg-purple-600" : "bg-slate-300 dark:bg-slate-600"} shrink-0" aria-hidden="true"></span>
        <label for="${id}" class="sr-only">Mô hình B để so sánh</label>
        <span class="relative overflow-hidden inline-flex items-center gap-1.5 flex-1 min-w-0 sm:flex-none sm:w-[260px] h-9 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 focus-within:ring-2 focus-within:ring-blue-500">
          <span class="truncate flex-1 min-w-0 text-xs font-medium text-slate-800 dark:text-slate-100 pointer-events-none" title="${b ? escapeHtml(b.display_name) : "Không so sánh"}">${b ? escapeHtml(b.display_name) : "Không so sánh"}</span>
          <svg class="w-3.5 h-3.5 text-slate-500 dark:text-slate-400 shrink-0 pointer-events-none" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
          <select id="${id}" onchange="onChangeCompareModel(this.value)" class="absolute inset-0 w-full h-full opacity-0 cursor-pointer">${opts}</select>
        </span>
      </span>
    </div>
    <p class="text-xs text-slate-500 dark:text-slate-400">${b
      ? `Δ = A − B · <span class="font-semibold text-emerald-600 dark:text-emerald-400">xanh</span>: A tốt hơn · <span class="font-semibold text-rose-600 dark:text-rose-400">đỏ</span>: A kém hơn. ${COMPARE_HINTS[slot] || ""}`
      : `Chọn mô hình B để so với mô hình đang xem. ${COMPARE_HINTS[slot] || ""}`} Đổi A ở ô “Mô hình” trên đầu trang.</p>
  </div>`;
}

function renderCompareSlots() {
  document.querySelectorAll("[data-compare-slot]").forEach((el) => {
    el.innerHTML = compareBarHtml(el.dataset.compareSlot);
  });
}

function renderOverview() {
  const summary = overviewData.summary;
  const allSplit = summary.splits.find((s) => s.split === "ALL");
  const compAll = overviewData.compare_summary
    ? overviewData.compare_summary.splits.find((s) => s.split === "ALL")
    : null;
  const activeName = overviewData.active_model.display_name;

  document.getElementById("header-subtitle").textContent =
    `${activeName} · ${summary.total_queries.toLocaleString()} truy vấn`;
  document.getElementById("overview-scope").textContent =
    `${activeName} · ${summary.total_queries.toLocaleString()} truy vấn`;

  // Rank of the active model among local models (primary context for the hero card)
  const ranked = [...overviewData.models].sort((a, b) => (b["mAP@10"] || 0) - (a["mAP@10"] || 0));
  const rankIdx = ranked.findIndex((m) => m.model_id === activeModelId);
  const rankLine = rankIdx >= 0 ? `Hạng ${rankIdx + 1} / ${ranked.length} mô hình trong hệ thống` : "";

  const heroDelta = compAll ? deltaBadgeHtml(allSplit["mAP@10"], compAll["mAP@10"], true) : "";
  const secondary = [
    {
      label: "Recall@10",
      value: pct(allSplit["Recall@10"]),
      compValue: compAll ? pct(compAll["Recall@10"]) : null,
      desc: "Đáp án đúng nằm trong Top-10",
      delta: compAll ? deltaBadgeHtml(allSplit["Recall@10"], compAll["Recall@10"], true) : "",
    },
    {
      label: "Recall@50",
      value: pct(allSplit["Recall@50"]),
      compValue: compAll ? pct(compAll["Recall@50"]) : null,
      desc: "Trần cho bước rerank",
      delta: compAll ? deltaBadgeHtml(allSplit["Recall@50"], compAll["Recall@50"], true) : "",
    },
    {
      label: "Dính bẫy @10",
      value: pct(allSplit["NegRecall@10"]),
      compValue: compAll ? pct(compAll["NegRecall@10"]) : null,
      desc: "Càng thấp càng tốt",
      delta: compAll ? deltaBadgeHtml(allSplit["NegRecall@10"], compAll["NegRecall@10"], false) : "",
    },
  ];

  document.getElementById("kpi-grid").innerHTML = `
    <div class="sm:col-span-2 bg-white dark:bg-slate-900 border-2 border-blue-500/60 dark:border-indigo-400/60 rounded-2xl p-5 flex flex-col justify-between gap-3">
      <div class="flex items-start justify-between gap-2">
        <span class="text-sm font-semibold text-slate-700 dark:text-slate-300">mAP@10 · chỉ số chính</span>
        ${heroDelta}
      </div>
      <div>
        <div class="text-4xl sm:text-5xl font-bold font-mono num text-blue-600 dark:text-indigo-400">${fmt(allSplit["mAP@10"])}</div>
        ${compAll ? `<p class="text-sm text-slate-600 dark:text-slate-400 mt-1"><span class="inline-block w-2 h-2 rounded-full bg-purple-600 mr-1.5" aria-hidden="true"></span>B: <span class="font-mono num">${fmt(compAll["mAP@10"])}</span></p>` : ""}
      </div>
      <div class="space-y-0.5">
        ${rankLine ? `<p class="text-sm font-medium text-slate-800 dark:text-slate-200">${rankLine}</p>` : ""}
        <p class="text-xs text-slate-500 dark:text-slate-400">Mốc GitHub BGE-VL-Large: 0.1104</p>
      </div>
    </div>
    ${secondary
      .map(
        (k) => `
      <div class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-col justify-between gap-2">
        <div class="flex items-start justify-between gap-2">
          <span class="text-xs font-semibold text-slate-600 dark:text-slate-400">${k.label}</span>
          ${k.delta}
        </div>
        <div>
          <div class="text-2xl font-bold font-mono num text-slate-900 dark:text-white">${k.value}</div>
          ${k.compValue !== null ? `<p class="text-xs text-slate-500 dark:text-slate-400 mt-0.5"><span class="inline-block w-1.5 h-1.5 rounded-full bg-purple-600 mr-1" aria-hidden="true"></span>B: <span class="font-mono num">${k.compValue}</span></p>` : ""}
        </div>
        <p class="text-xs text-slate-500 dark:text-slate-400">${k.desc}</p>
      </div>`
      )
      .join("")}`;

  // Secondary: full K table for ALL / Single / Multi
  const splitNameVi = { ALL: "Toàn bộ", SINGLE: "1 ảnh gốc", MULTI: "2 ảnh gốc" };
  document.getElementById("splits-table-body").innerHTML = summary.splits
    .map(
      (s) => `
      <tr>
        <td class="py-2.5 pr-3 font-semibold text-slate-900 dark:text-white">${splitNameVi[s.split] || s.split}</td>
        <td class="py-2.5 px-2 text-right text-slate-600 dark:text-slate-400">${s.total_queries.toLocaleString()}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["mAP@1"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["mAP@5"])}</td>
        <td class="py-2.5 px-2 text-right font-mono font-bold text-blue-600 dark:text-indigo-400">${fmt(s["mAP@10"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["mAP@25"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["mAP@50"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["Recall@1"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["Recall@5"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["Recall@10"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["Recall@25"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["Recall@50"])}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmt(s["NegRecall@10"])}</td>
      </tr>`
    )
    .join("");

  renderStage2ImpactBanner(summary);
  renderLeaderboardFilter();
  renderLeaderboardTable();
  setBreakdownMode(breakdownMode);
  setChartMode(chartMode);
  renderCompareSlots();
}

const BREAKDOWN_MODES = [
  ["split", "1 ảnh / 2 ảnh", "So sánh truy vấn có 1 ảnh gốc và 2 ảnh gốc."],
  ["category", "Loại câu lệnh", "Nhấn tên một loại để mở các truy vấn đó trong tab Khám phá."],
  ["domain", "Ngành hàng", "23 ngành hàng theo l1_interest."],
  ["speech", "Câu hỏi / Mệnh lệnh", "Dạng câu của instruction."],
  ["length", "Độ dài câu", "Theo độ dài instruction."],
  ["skin_tone", "Sắc độ da", "Theo thang Monk Skin Tone."],
];

function getBreakdownRowsFrom(summary, subgroups, mode) {
  if (!summary) return [];
  if (mode === "split") {
    const nameVi = { ALL: "Toàn bộ", SINGLE: "1 ảnh gốc", MULTI: "2 ảnh gốc" };
    return (summary.splits || []).map((s) => ({
      name: nameVi[s.split] || s.split,
      count: s.total_queries,
      map10: s["mAP@10"],
      r10: s["Recall@10"],
      neg10: s["NegRecall@10"],
      emphasize: s.split === "ALL",
    }));
  }
  if (mode === "category") {
    return (summary.by_category || []).map((c) => ({
      name: c.split,
      count: c.total_queries,
      map10: c["mAP@10"],
      r10: c["Recall@10"],
      neg10: c["NegRecall@10"],
      onclick: `jumpToCategory('${String(c.split).replace(/'/g, "\\'")}')`,
    }));
  }
  const rows = (subgroups && subgroups[mode]) || [];
  return rows.map((r) => ({
    name: r.name,
    count: r.count,
    map10: r["mAP@10"],
    r10: r["Recall@10"],
    neg10: r["NegRecall@10"],
  }));
}

function getBreakdownRows(mode) {
  return getBreakdownRowsFrom(overviewData.summary, overviewData.subgroups, mode);
}

function setBreakdownMode(mode) {
  breakdownMode = mode;
  const modeInfo = BREAKDOWN_MODES.find((m) => m[0] === mode) || BREAKDOWN_MODES[0];
  document.getElementById("breakdown-modes").innerHTML = BREAKDOWN_MODES.map(
    ([val, lbl]) =>
      `<button onclick="setBreakdownMode('${val}')" aria-pressed="${val === mode}" class="${val === mode ? CHIP_ON : CHIP_OFF}">${lbl}</button>`
  ).join("");
  document.getElementById("breakdown-title").textContent = `Phân nhóm theo ${modeInfo[1].toLowerCase()}`;
  document.getElementById("breakdown-hint").textContent = modeInfo[2];
  document.getElementById("splits-details").hidden = mode !== "split";

  const tbody = document.getElementById("breakdown-table-body");
  const deltaTh = document.getElementById("breakdown-delta-th");
  if (!overviewData) return;
  const rows = getBreakdownRows(mode);
  const compMap = overviewData.compare_summary
    ? Object.fromEntries(getBreakdownRowsFrom(overviewData.compare_summary, overviewData.compare_subgroups, mode).map((r) => [r.name, r]))
    : null;
  const showDelta = Boolean(compMap && rows.some((r) => compMap[r.name] && compMap[r.name].map10 !== undefined));
  if (deltaTh) deltaTh.classList.toggle("hidden", !showDelta);

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="${showDelta ? 7 : 6}" class="py-8 text-center text-slate-500 dark:text-slate-400">Chưa có dữ liệu cho cách phân nhóm này.</td></tr>`;
    return;
  }
  const maxVal = Math.max(...rows.map((r) => r.map10 || 0), 0.01);
  tbody.innerHTML = rows
    .map((r) => {
      const w = Math.round(((r.map10 || 0) / maxVal) * 100);
      const clickable = Boolean(r.onclick);
      const compRow = compMap ? compMap[r.name] : null;
      const deltaTd = showDelta
        ? `<td class="py-2.5 px-2 text-right font-mono">${compRow ? deltaBadgeHtml(r.map10, compRow.map10, true) : "—"}</td>`
        : "";
      return `
      <tr class="${r.emphasize ? "font-semibold" : ""}">
        <td class="py-2.5 pr-3 text-slate-800 dark:text-slate-200">${
          clickable
            ? `<button type="button" onclick="${r.onclick}" class="cursor-pointer text-left font-medium text-blue-700 dark:text-indigo-300 hover:underline">${escapeHtml(r.name)}</button>`
            : escapeHtml(r.name)
        }</td>
        <td class="py-2.5 px-2 text-right text-slate-600 dark:text-slate-400">${Number(r.count).toLocaleString()}</td>
        <td class="py-2.5 px-2 text-right font-mono font-semibold text-blue-600 dark:text-indigo-400">${fmt(r.map10)}</td>
        ${deltaTd}
        <td class="py-2.5 px-2 text-right font-mono text-slate-700 dark:text-slate-300">${fmt(r.r10)}</td>
        <td class="py-2.5 px-2 text-right font-mono text-slate-700 dark:text-slate-300">${fmt(r.neg10)}</td>
        <td class="py-2.5 pl-4">
          <div class="w-full bg-slate-200 dark:bg-slate-800 h-2 rounded-full overflow-hidden">
            <div class="bg-blue-600 dark:bg-indigo-500 h-2 rounded-full" style="width:${w}%"></div>
          </div>
        </td>
      </tr>`;
    })
    .join("");
}

function renderStage2ImpactBanner(summary) {
  const banner = document.getElementById("stage2-impact-banner");
  if (!banner) return;
  const imp = summary.stage2_impact;
  const diag = summary.diagnostics;
  if (!imp && !diag) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  const paramAudit = diag && diag.param_audit ? diag.param_audit : null;
  const paramsStr = paramAudit ? `${Number(paramAudit.combined_billions).toFixed(2)}B / 4.00B` : "≤ 4.00B";
  const vramStr = diag && diag.peak_vram_mb ? `${(diag.peak_vram_mb / 1024).toFixed(2)} GB` : "—";
  const latStr = diag && diag.avg_latency_ms_per_query ? `${Number(diag.avg_latency_ms_per_query).toFixed(0)} ms/query` : "—";

  banner.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex items-center gap-2">
        <span class="px-2 py-0.5 rounded-md text-[11px] font-bold bg-emerald-700 text-white">Hợp lệ ≤ 4B (${paramsStr})</span>
        <h3 class="text-sm font-bold text-slate-900 dark:text-white">Chẩn đoán tác động Stage 1 → Stage 2 Reranking</h3>
      </div>
      <div class="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-600 dark:text-slate-300 num">
        <span>Peak VRAM: <strong>${vramStr}</strong></span>
        <span>Latency: <strong>${latStr}</strong></span>
        ${diag && diag.backend ? `<span>Backend: <strong>${escapeHtml(diag.backend)}</strong></span>` : ""}
      </div>
    </div>
    ${
      imp
        ? `<div class="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs num">
            <div class="p-3 rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200/80 dark:border-slate-800">
              <div class="text-slate-500 dark:text-slate-400">Cứu vào Top-10 (từ 1,356 cơ hội)</div>
              <div class="text-lg font-bold font-mono text-blue-600 dark:text-indigo-400 mt-0.5">${imp.rescued_into_top10.toLocaleString()} / ${imp.stage1_opportunity_queries.toLocaleString()} <span class="text-xs">(${(imp.rescued_into_top10_rate * 100).toFixed(1)}%)</span></div>
            </div>
            <div class="p-3 rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200/80 dark:border-slate-800">
              <div class="text-slate-500 dark:text-slate-400">Đẩy thẳng lên Top-1</div>
              <div class="text-lg font-bold font-mono text-emerald-600 dark:text-emerald-400 mt-0.5">${imp.rescued_into_top1.toLocaleString()} câu <span class="text-xs">(${(imp.rescued_into_top1_rate * 100).toFixed(1)}%)</span></div>
            </div>
            <div class="p-3 rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200/80 dark:border-slate-800">
              <div class="text-slate-500 dark:text-slate-400">Đẩy lùi Hard Negatives khỏi Top-10</div>
              <div class="text-lg font-bold font-mono text-rose-600 dark:text-rose-400 mt-0.5">${imp.hard_neg_evicted_from_top10 >= 0 ? "-" : "+"}${Math.abs(imp.hard_neg_evicted_from_top10).toLocaleString()} bẫy <span class="text-xs">(${(imp.hard_neg_reduction_rate * 100).toFixed(1)}%)</span></div>
            </div>
            <div class="p-3 rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200/80 dark:border-slate-800">
              <div class="text-slate-500 dark:text-slate-400">Số câu Tăng vs Giảm mAP@10</div>
              <div class="text-lg font-bold font-mono mt-0.5"><span class="text-emerald-600 dark:text-emerald-400">+${imp.improved_queries_ap10.toLocaleString()}</span> <span class="text-slate-400">/</span> <span class="text-rose-600 dark:text-rose-400">-${imp.regressed_queries_ap10.toLocaleString()}</span></div>
            </div>
          </div>`
        : ""
    }
  `;
}

function renderLeaderboardFilter() {
  const el = document.getElementById("lb-filter");
  if (!el) return;
  el.innerHTML = [
    ["all", "Tất cả"],
    ["ours", "Trong hệ thống"],
    ["baselines", "Baseline"],
  ]
    .map(
      ([val, lbl]) =>
        `<button onclick="setLeaderboardFilter('${val}')" aria-pressed="${val === leaderboardFilter}" class="${val === leaderboardFilter ? SEG_ON : SEG_OFF}">${lbl}</button>`
    )
    .join("");
}

function setLeaderboardFilter(val) {
  leaderboardFilter = val;
  renderLeaderboardFilter();
  renderLeaderboardTable();
}

function toggleLeaderboardColumns() {
  const table = document.getElementById("leaderboard-table");
  const btn = document.getElementById("lb-toggle-cols");
  const expanded = table.dataset.expanded !== "true";
  table.dataset.expanded = expanded ? "true" : "false";
  btn.setAttribute("aria-pressed", expanded ? "true" : "false");
  btn.textContent = expanded ? "Ẩn bớt cột" : "Hiện thêm cột";
}

function renderLeaderboardTable() {
  const tbody = document.getElementById("leaderboard-table-body");
  if (!tbody || !overviewData) return;

  const rows = [];
  overviewData.models.forEach((m) => {
    const pLbl = m.params_billions ? `${Number(m.params_billions).toFixed(2)}B` : "≤ 4B";
    rows.push({
      id: m.model_id,
      label: m.display_name,
      params: pLbl,
      tier: "ours",
      map1: m["mAP@1"],
      map5: m["mAP@5"],
      map10: m["mAP@10"],
      map50: m["mAP@50"],
      r10: m["Recall@10"],
      r50: m["Recall@50"],
      negr10: m["NegRecall@10"],
      delta: m["delta_mAP@10_noNeg"],
      ling: m["ling_sens_range"],
    });
  });

  (overviewData.github_baselines || []).forEach((g) => {
    rows.push({
      id: null,
      label: g.display_label || g.model,
      params: g.params_label || "—",
      tier: g.budget_tier || "unknown",
      map1: g["mAP@1"],
      map5: g["mAP@5"],
      map10: g["mAP@10"],
      map50: g["mAP@50"],
      r10: g["recall@10"],
      r50: g["recall@50"],
      negr10: g["NegRecall@10"],
      delta: g["delta_mAP@10_noNeg"],
      ling: g["ling_sens_range"],
    });
  });

  rows.sort((a, b) => (b.map10 || 0) - (a.map10 || 0));
  const filtered = rows.filter((r) =>
    leaderboardFilter === "all" ? true : leaderboardFilter === "ours" ? r.tier === "ours" : r.tier !== "ours"
  );

  const tierBadge = (t, p) => {
    if (t === "ours") return `<span class="px-1.5 py-0.5 rounded text-[11px] font-medium bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300">Hệ thống · ${p}</span>`;
    if (t === "sub4b") return `<span class="px-1.5 py-0.5 rounded text-[11px] font-medium bg-emerald-50 text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300">≤ 4B · ${p}</span>`;
    if (t === "over4b") return `<span class="px-1.5 py-0.5 rounded text-[11px] font-medium bg-amber-50 text-amber-700 dark:bg-amber-950/70 dark:text-amber-300">&gt; 4B · ${p}</span>`;
    return `<span class="px-1.5 py-0.5 rounded text-[11px] font-medium bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300">API · ${p}</span>`;
  };

  tbody.innerHTML = filtered
    .map((r) => {
      const isActive = r.id && r.id === activeModelId;
      const rank = rows.indexOf(r) + 1;
      return `
      <tr class="${isActive ? "bg-blue-50 dark:bg-indigo-950/40 font-semibold" : "hover:bg-slate-50 dark:hover:bg-slate-800/40"}">
        <td class="py-2 pr-2 text-right font-mono text-slate-500 dark:text-slate-400">${rank}</td>
        <td class="py-2 pr-3 text-slate-900 dark:text-white">
          ${escapeHtml(r.label)}
          ${isActive ? `<span class="ml-1.5 px-1.5 py-0.5 rounded text-[11px] font-semibold bg-blue-600 text-white">Đang xem</span>` : ""}
        </td>
        <td class="py-2 px-2 whitespace-nowrap">${tierBadge(r.tier, r.params)}</td>
        <td class="py-2 px-2 text-right font-mono font-bold text-blue-600 dark:text-indigo-400">${fmt(r.map10)}</td>
        <td class="py-2 px-2 text-right font-mono">${fmt(r.r10)}</td>
        <td class="py-2 px-2 text-right font-mono">${fmt(r.r50)}</td>
        <td class="py-2 px-2 text-right font-mono">${fmt(r.negr10)}</td>
        <td class="lb-extra py-2 px-2 text-right font-mono">${fmt(r.map1)}</td>
        <td class="lb-extra py-2 px-2 text-right font-mono">${fmt(r.map5)}</td>
        <td class="lb-extra py-2 px-2 text-right font-mono">${fmt(r.map50)}</td>
        <td class="lb-extra py-2 px-2 text-right font-mono">${fmt(r.delta)}</td>
        <td class="lb-extra py-2 px-2 text-right font-mono">${fmt(r.ling)}</td>
      </tr>`;
    })
    .join("");
}

function setChartMode(mode) {
  chartMode = mode;
  ["ks", "baselines", "categories"].forEach((m) => {
    const btn = document.getElementById(`chart-mode-${m}`);
    if (!btn) return;
    btn.className = m === mode ? SEG_ON : SEG_OFF;
    btn.setAttribute("aria-pressed", m === mode ? "true" : "false");
  });
  const chartSlot = document.querySelector('[data-compare-slot="chart"]');
  if (chartSlot) chartSlot.hidden = mode === "baselines";
  // Only draw when the chart panel is visible; Chart.js cannot size a hidden canvas.
  const panel = document.getElementById("ov-panel-chart");
  if (panel && !panel.hidden) renderMainChart();
}

function renderMainChart() {
  if (!overviewData) return;
  if (mainChart) {
    mainChart.destroy();
    mainChart = null;
  }

  const dark = isDark();
  const tickColor = dark ? "#94a3b8" : "#475569";
  const gridColor = dark ? "#1e293b" : "#e2e8f0";
  const legendColor = dark ? "#e2e8f0" : "#1e293b";

  const summary = overviewData.summary;
  const allSplit = summary.splits.find((s) => s.split === "ALL");
  const singleSplit = summary.splits.find((s) => s.split === "SINGLE");
  const multiSplit = summary.splits.find((s) => s.split === "MULTI");
  const compAll = overviewData.compare_summary
    ? overviewData.compare_summary.splits.find((s) => s.split === "ALL")
    : null;

  const ctx = document.getElementById("main-overview-chart");

  if (chartMode === "ks") {
    document.getElementById("chart-title").textContent = "Đường cong mAP@K và Recall@K theo độ sâu K = {1, 5, 10, 25, 50}";
    document.getElementById("chart-subtitle").textContent = "So sánh độ phủ giữa truy vấn 1 ảnh (Single), 2 ảnh (Multi) và mô hình B";
    const ks = summary.eval_ks;
    const datasets = [
      { label: `A · Recall@K (${overviewData.active_model.display_name})`, data: ks.map((k) => allSplit[`Recall@${k}`]), borderColor: COLORS.aRecall, backgroundColor: `${COLORS.aRecall}20`, borderWidth: 2.5, tension: 0.25 },
      { label: `A · mAP@K (${overviewData.active_model.display_name})`, data: ks.map((k) => allSplit[`mAP@${k}`]), borderColor: COLORS.a, backgroundColor: `${COLORS.a}20`, borderWidth: 2.5, tension: 0.25 },
      { label: "Recall@K (Single-Image)", data: ks.map((k) => singleSplit[`Recall@${k}`]), borderColor: "#059669", borderDash: [5, 4], borderWidth: 2, tension: 0.25 },
      { label: "Recall@K (Multi-Image)", data: ks.map((k) => multiSplit[`Recall@${k}`]), borderColor: "#d97706", borderDash: [3, 3], borderWidth: 2, tension: 0.25 },
    ];
    if (compAll) {
      datasets.push(
        { label: `B · Recall@K (${overviewData.compare_model.display_name})`, data: ks.map((k) => compAll[`Recall@${k}`]), borderColor: COLORS.b, borderWidth: 2.5, tension: 0.25 },
        { label: `B · mAP@K (${overviewData.compare_model.display_name})`, data: ks.map((k) => compAll[`mAP@${k}`]), borderColor: COLORS.bAlt, borderWidth: 2, tension: 0.25 }
      );
    }
    mainChart = new Chart(ctx, {
      type: "line",
      data: { labels: ks.map((k) => `Top-${k}`), datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: legendColor, font: { family: "Plus Jakarta Sans", size: 11 } } } },
        scales: {
          x: { ticks: { color: tickColor }, grid: { color: gridColor } },
          y: { beginAtZero: true, ticks: { color: tickColor }, grid: { color: gridColor } },
        },
      },
    });
  } else if (chartMode === "baselines") {
    document.getElementById("chart-title").textContent = "So sánh các mô hình trong hệ thống với GitHub Baselines (metrics.csv)";
    document.getElementById("chart-subtitle").textContent = "Chỉ số mAP@10 và Recall@10 trên toàn bộ 7,635 truy vấn";

    const items = [];
    overviewData.models.forEach((m) => {
      items.push({ label: m.display_name, map10: m["mAP@10"], rec10: m["Recall@10"], isLocal: true });
    });
    const ghPick = [
      ["metaclip2_retrieval_results_combined", "GitHub: MetaCLIP2"],
      ["bge_vl_clip_large_retrieval_results_licensed", "GitHub: BGE-VL-Large"],
      ["bge_vl_mllm_s1_retrieval_results_licensed", "GitHub: BGE-VL-MLLM-S1"],
      ["bge_vl_mllm_s1_retrieval_results_licensed_reranked", "GitHub: MLLM-S1 + Rerank"],
      ["gpt5_text_premerge_reranked_standardized", "GitHub: GPT-5 + Rerank"],
    ];
    const ghMap = Object.fromEntries(overviewData.github_baselines.map((r) => [r.model, r]));
    ghPick.forEach(([key, lbl]) => {
      if (ghMap[key]) items.push({ label: lbl, map10: ghMap[key]["mAP@10"], rec10: ghMap[key]["recall@10"], isLocal: false });
    });

    mainChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: items.map((x) => x.label),
        datasets: [
          { label: "mAP@10", data: items.map((x) => x.map10), backgroundColor: COLORS.a, borderRadius: 6 },
          { label: "Recall@10", data: items.map((x) => x.rec10), backgroundColor: "#0891b2", borderRadius: 6 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: legendColor, font: { family: "Plus Jakarta Sans", size: 11 } } } },
        scales: {
          x: { ticks: { color: tickColor, font: { size: 11 } }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: tickColor }, grid: { color: gridColor } },
        },
      },
    });
  } else {
    document.getElementById("chart-title").textContent = "Hiệu năng theo từng nhóm ý định truy vấn (Query Category)";
    document.getElementById("chart-subtitle").textContent = "So sánh mAP@10 và Recall@10 giữa các loại câu lệnh chỉnh sửa";
    const cats = summary.by_category;
    const datasets = [
      { label: `A · mAP@10 (${overviewData.active_model.display_name})`, data: cats.map((c) => c["mAP@10"]), backgroundColor: COLORS.a, borderRadius: 6 },
      { label: `A · Recall@10 (${overviewData.active_model.display_name})`, data: cats.map((c) => c["Recall@10"]), backgroundColor: "#10b981", borderRadius: 6 },
    ];
    if (overviewData.compare_summary) {
      const compCatMap = Object.fromEntries(overviewData.compare_summary.by_category.map((c) => [c.split, c]));
      datasets.push({
        label: `B · mAP@10 (${overviewData.compare_model.display_name})`,
        data: cats.map((c) => (compCatMap[c.split] ? compCatMap[c.split]["mAP@10"] : 0)),
        backgroundColor: COLORS.b,
        borderRadius: 6,
      });
    }
    mainChart = new Chart(ctx, {
      type: "bar",
      data: { labels: cats.map((c) => c.split), datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: legendColor, font: { family: "Plus Jakarta Sans", size: 11 } } } },
        scales: {
          x: { ticks: { color: tickColor }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: tickColor }, grid: { color: gridColor } },
        },
      },
    });
  }
}

/* ==================== EXPLORER & FILTERS ==================== */
function populateCategoryFilter() {
  const sel = document.getElementById("filter-category");
  sel.innerHTML = `<option value="">Tất cả danh mục</option>`;
  overviewData.categories.forEach((cat) => {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = cat;
    sel.appendChild(opt);
  });
}

function renderPresetChips() {
  const presets = [
    ["all", "Tất cả"],
    ["stage2_rescue", "Đáp án ở hạng 11–50"],
    ["hard_neg_traps", "Dính bẫy nhiễu"],
    ["missed_50", "Trượt khỏi Top-50"],
    ["best_map10", "Làm tốt nhất"],
  ];
  if (compareModelId) {
    presets.push(["improved", "A tốt hơn B"], ["regressed", "A kém hơn B"]);
  }
  document.getElementById("preset-chips").innerHTML = presets
    .map(([val, lbl]) => {
      const active = currentPreset === val;
      return `<button onclick="setPreset('${val}')" aria-pressed="${active}" class="${active ? CHIP_ON : CHIP_OFF}">${lbl}</button>`;
    })
    .join("");
}

function setPreset(p) {
  currentPreset = p;
  renderPresetChips();
  resetAndLoadQueries();
}

function jumpToCategory(cat) {
  document.getElementById("filter-category").value = cat;
  switchTab("explorer");
  resetAndLoadQueries();
}

function resetAndLoadQueries() {
  currentPage = 1;
  loadQueries();
}

function changePage(delta) {
  const next = currentPage + delta;
  if (next >= 1 && next <= totalPages) {
    currentPage = next;
    loadQueries();
  }
}

async function loadQueries() {
  const params = new URLSearchParams({
    model_id: activeModelId || "",
    compare_id: compareModelId || "",
    split: document.getElementById("filter-split").value,
    category: document.getElementById("filter-category").value,
    preset: currentPreset,
    search: document.getElementById("filter-search").value,
    sort_by: document.getElementById("filter-sort").value,
    page: String(currentPage),
    page_size: "20",
  });
  let data;
  try {
    const resp = await fetch(`/api/queries?${params.toString()}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    data = await resp.json();
  } catch (err) {
    console.error("Failed to load queries:", err);
    document.getElementById("query-list").innerHTML = `<div class="p-8 text-center text-sm text-slate-600 dark:text-slate-300">Không tải được danh sách truy vấn. Kiểm tra server rồi <button type="button" class="underline font-medium text-blue-700 dark:text-indigo-300 cursor-pointer" onclick="loadQueries()">thử lại</button>.</div>`;
    return;
  }
  totalPages = data.total_pages;

  document.getElementById("query-count-badge").textContent = `${data.total.toLocaleString()} câu truy vấn`;
  document.getElementById("page-indicator").textContent = `${data.page} / ${data.total_pages}`;
  document.getElementById("btn-prev-page").disabled = data.page <= 1;
  document.getElementById("btn-next-page").disabled = data.page >= data.total_pages;

  const listEl = document.getElementById("query-list");
  if (!data.items.length) {
    listEl.innerHTML = `<div class="p-8 text-center text-xs text-slate-500 dark:text-slate-400">Không tìm thấy truy vấn nào khớp bộ lọc hiện tại.</div>`;
    return;
  }

  listEl.innerHTML = data.items
    .map((item) => {
      const isSelected = item.query_id === selectedQueryId;
      const rowCls = isSelected
        ? "bg-blue-50/90 dark:bg-indigo-950/50 border-l-4 border-l-blue-600 dark:border-l-indigo-400"
        : "hover:bg-slate-50 dark:hover:bg-slate-800/50";

      // Human-friendly status pill instead of 4 raw numbers
      let statusBadge = "";
      if (item.hits_top10 > 0) {
        statusBadge = `<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold bg-emerald-50 text-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-300">${ICONS.check} Đúng ${item.hits_top10} ở Top-10</span>`;
      } else if (item.hits_top50 > 0) {
        statusBadge = `<span class="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium bg-amber-50 text-amber-700 dark:bg-amber-950/70 dark:text-amber-300">Nằm ở hạng 11–50 (${item.hits_top50})</span>`;
      } else {
        statusBadge = `<span class="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-400">Chưa trúng Top-50</span>`;
      }

      const deltaHtml =
        item.delta_ap10 !== null && item.delta_ap10 !== undefined && Math.abs(item.delta_ap10) >= 0.005
          ? `<span class="font-mono text-[11px] font-semibold ${item.delta_ap10 > 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"}">${item.delta_ap10 > 0 ? "+" : ""}${item.delta_ap10.toFixed(2)}</span>`
          : "";

      return `
      <button type="button" onclick="selectQuery('${item.query_id}', true)" aria-current="${isSelected}" class="w-full text-left cursor-pointer p-3.5 flex gap-3 items-start transition-colors duration-150 ${rowCls}">
        <span class="flex -space-x-2 shrink-0">
          <img src="${item.thumb_url}" alt="Ảnh truy vấn ${item.query_id}" loading="lazy" class="w-12 h-12 rounded-lg object-cover bg-slate-200 dark:bg-slate-800 border border-slate-300 dark:border-slate-700" />
          ${item.thumb2_url ? `<img src="${item.thumb2_url}" alt="Ảnh truy vấn phụ ${item.query_id}" loading="lazy" class="w-12 h-12 rounded-lg object-cover bg-slate-200 dark:bg-slate-800 border-2 border-blue-500" />` : ""}
        </span>
        <span class="block min-w-0 flex-1">
          <span class="flex items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            <span class="font-mono num">#${item.query_id} · ${escapeHtml(item.query_category)}</span>
            <span class="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-[11px] font-semibold text-slate-600 dark:text-slate-300">${item.is_single ? "1 ảnh" : "2 ảnh"}</span>
          </span>
          <span class="block text-xs font-medium text-slate-900 dark:text-slate-100 line-clamp-2 mt-1 leading-relaxed">${escapeHtml(item.instruction)}</span>
          <span class="flex items-center justify-between gap-2 mt-2">
            ${statusBadge}
            ${deltaHtml}
          </span>
        </span>
      </button>`;
    })
    .join("");

  if (!selectedQueryId && data.items.length > 0) {
    selectQuery(data.items[0].query_id);
  }
}

/* ==================== VISUAL INSPECTOR ==================== */
async function selectQuery(qid, fromUser = false) {
  selectedQueryId = qid;
  const params = new URLSearchParams({ model_id: activeModelId || "", compare_id: compareModelId || "" });
  try {
    const resp = await fetch(`/api/queries/${qid}?${params.toString()}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    currentDetail = await resp.json();
  } catch (err) {
    console.error("Failed to load query detail:", err);
    document.getElementById("inspector-panel").innerHTML = `<div class="py-20 text-center text-sm text-slate-600 dark:text-slate-300">Không tải được chi tiết truy vấn #${escapeHtml(qid)}. Kiểm tra server rồi <button type="button" class="underline font-medium text-blue-700 dark:text-indigo-300 cursor-pointer" onclick="selectQuery('${escapeHtml(qid)}')">thử lại</button>.</div>`;
    return;
  }
  renderInspector();
  if (fromUser && window.matchMedia("(max-width: 1023px)").matches) {
    document.getElementById("inspector-panel").scrollIntoView({ block: "start", behavior: "auto" });
  }
}

function setTopK(k) {
  currentTopK = k;
  renderInspector();
}

function setLabelFilter(lbl) {
  currentLabelFilter = lbl;
  renderInspector();
}

function setInspectorSubTab(t) {
  currentInspectorSubTab = t;
  renderInspector();
}

function renderCandidateCard(item, showRankDelta = false) {
  let borderCls = "border-slate-200 dark:border-slate-700 hover:border-slate-400 dark:hover:border-slate-500";
  let badgeHtml = `<span class="px-1.5 py-0.5 rounded-md text-[11px] font-semibold bg-slate-800/75 text-slate-200">Chưa gán nhãn</span>`;

  if (item.label === "positive") {
    borderCls = "border-emerald-500 ring-2 ring-emerald-500/25";
    badgeHtml = `<span class="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[11px] font-bold bg-emerald-700 text-white">${ICONS.check} Đúng</span>`;
  } else if (item.label === "negative") {
    borderCls = "border-rose-500 ring-2 ring-rose-500/25";
    badgeHtml = `<span class="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[11px] font-bold bg-rose-600 text-white">${ICONS.alert} Bẫy nhiễu</span>`;
  }

  let deltaPill = "";
  if (showRankDelta && item.rank_delta !== null && item.rank_delta !== undefined && item.rank_delta !== 0) {
    const up = item.rank_delta > 0;
    deltaPill = `<span class="inline-flex items-center gap-0.5 font-mono text-[11px] font-bold ${up ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"}">${up ? ICONS.up : ICONS.down}${Math.abs(item.rank_delta)}</span>`;
  } else if (showRankDelta && item.other_rank === null && compareModelId) {
    deltaPill = `<span class="font-mono text-[11px] font-semibold text-blue-600 dark:text-indigo-400">Mới vào Top-50</span>`;
  }

  const scoreStr = item.score !== null && item.score !== undefined ? Number(item.score).toFixed(4) : "";
  const hasDualScores = item.stage1_score !== null && item.stage1_score !== undefined && item.stage2_prob !== null && item.stage2_prob !== undefined;
  const dualStrip = hasDualScores
    ? `<span class="px-2.5 pb-1.5 flex items-center justify-between text-[11px] font-mono text-slate-500 dark:text-slate-400 num">
         <span>S1:${Number(item.stage1_score).toFixed(2)}</span>
         <span class="text-blue-600 dark:text-indigo-400 font-semibold">S2:${(Number(item.stage2_prob) * 100).toFixed(0)}%</span>
       </span>`
    : "";
  return `
  <button type="button" onclick="openLightbox('${item.url}', 'Hạng #${item.rank} · ${item.label.toUpperCase()} ${scoreStr ? "· score=" + scoreStr : ""} · ${item.signature}', this)"
       class="block w-full text-left cursor-pointer group rounded-xl overflow-hidden border-2 ${borderCls} bg-slate-50 dark:bg-slate-950 transition-colors duration-200">
    <span class="block relative aspect-square bg-slate-200 dark:bg-slate-800 overflow-hidden">
      <img src="${item.url}" alt="Ứng viên hạng ${item.rank}" loading="lazy" class="w-full h-full object-cover" />
      <span class="absolute top-1.5 left-1.5 font-mono text-[11px] font-bold px-1.5 py-0.5 rounded-md bg-slate-900/85 text-white num">#${item.rank}</span>
      <span class="block absolute top-1.5 right-1.5">${badgeHtml}</span>
    </span>
    <span class="px-2.5 py-1.5 flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-400">
      <span class="font-mono num">${scoreStr || item.signature.slice(0, 8)}</span>
      ${deltaPill}
    </span>
    ${dualStrip}
  </button>`;
}

function renderInspector() {
  if (!currentDetail) return;
  const d = currentDetail;
  const m = d.metrics;
  const hasCompare = Boolean(d.compare);

  const foundPosCount = d.positives.filter((p) => p.found_rank !== null).length;
  const trappedNegCount = d.negatives.filter((n) => n.trapped_rank !== null).length;

  const queryImgsHtml = d.query_images
    .map(
      (img, idx) => `
      <button type="button" onclick="openLightbox('${img.url}', 'Ảnh gốc ${idx + 1}: ${img.signature}', this)"
           class="block cursor-pointer relative rounded-xl overflow-hidden border-2 border-blue-500/70 dark:border-indigo-500/70 bg-slate-100 dark:bg-slate-800 w-28 h-28 shrink-0 shadow-sm hover:border-blue-600 transition-colors duration-200">
        <img src="${img.url}" alt="Ảnh truy vấn gốc ${idx + 1}" class="w-full h-full object-cover" />
        <span class="absolute bottom-1.5 left-1.5 text-[11px] font-semibold px-1.5 py-0.5 rounded bg-slate-900/80 text-white">Ảnh gốc ${d.query_images.length > 1 ? idx + 1 : ""}</span>
      </button>`
    )
    .join("");

  // Collapsible Paraphrases
  const paraphrasesHtml =
    d.paraphrases.length > 1
      ? `
      <details class="group border-b border-slate-200 dark:border-slate-800 py-2.5">
        <summary class="cursor-pointer list-none flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white">
          <span>Xem &amp; chuyển nhanh giữa ${d.paraphrases.length} cách diễn đạt (Paraphrases) của cùng ảnh gốc</span>
          <svg class="w-4 h-4 transition-transform duration-200 group-open:rotate-180" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m6 9 6 6 6-6"/></svg>
        </summary>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 mt-2.5">
          ${d.paraphrases
            .map(
              (p) => `
              <button onclick="selectQuery('${p.query_id}')"
                class="cursor-pointer text-left p-2.5 rounded-xl border text-xs transition-colors duration-150 ${
                  p.is_current
                    ? "bg-blue-50 dark:bg-indigo-950/60 border-blue-500 text-slate-900 dark:text-white font-semibold"
                    : "bg-slate-50 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-slate-400"
                }">
                <div class="flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400 mb-0.5 num">
                  <span>#${p.query_id}</span>
                  <span>mAP@10: ${p["ap@10"].toFixed(3)}</span>
                </div>
                <div class="line-clamp-1">${escapeHtml(p.instruction)}</div>
              </button>`
            )
            .join("")}
        </div>
      </details>`
      : "";

  // Main Sub-tab Content
  let contentHtml = "";
  const topKControls = `
    <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
      <div class="inline-flex bg-slate-100 dark:bg-slate-800 p-1 rounded-xl border border-slate-200 dark:border-slate-700 text-xs">
        ${[10, 25, 50]
          .map(
            (k) => `<button onclick="setTopK(${k})" class="cursor-pointer px-3 py-1 rounded-lg font-semibold transition-colors duration-150 ${
              currentTopK === k ? "bg-white dark:bg-slate-700 text-blue-600 dark:text-white shadow-sm" : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
            }">Top ${k}</button>`
          )
          .join("")}
      </div>
      <div class="flex flex-wrap items-center gap-1.5 text-xs">
        ${[
          ["all", "Mọi nhãn"],
          ["positive", "Chỉ ảnh Đúng"],
          ["negative", "Chỉ Bẫy nhiễu"],
          ["unjudged", "Chưa gán nhãn"],
        ]
          .map(
            ([val, lbl]) => `<button onclick="setLabelFilter('${val}')" class="cursor-pointer px-2.5 py-1 rounded-lg border font-medium transition-colors duration-150 ${
              currentLabelFilter === val
                ? "bg-slate-800 text-white border-slate-800 dark:bg-slate-200 dark:text-slate-900 dark:border-slate-200"
                : "bg-white dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-slate-400"
            }">${lbl}</button>`
          )
          .join("")}
      </div>
    </div>`;

  if (currentInspectorSubTab === "retrieved") {
    let list = d.retrieved.slice(0, currentTopK);
    if (currentLabelFilter !== "all") list = list.filter((x) => x.label === currentLabelFilter);
    contentHtml = `
      ${topKControls}
      <div class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
        ${
          list.length
            ? list.map((item) => renderCandidateCard(item, hasCompare)).join("")
            : `<div class="col-span-full py-12 text-center text-xs text-slate-500 dark:text-slate-400">Không có ảnh nào khớp bộ lọc trong Top-${currentTopK}.</div>`
        }
      </div>`;
  } else if (currentInspectorSubTab === "side_by_side") {
    if (!hasCompare) {
      contentHtml = `
        <div data-compare-slot="inspector" class="mb-4"></div>
        <div class="py-12 text-center text-sm text-slate-500 dark:text-slate-400">Chọn mô hình B ở trên để xem hai mô hình cạnh nhau.</div>`;
    } else {
      let leftList = d.retrieved.slice(0, currentTopK);
      let rightList = d.compare.retrieved.slice(0, currentTopK);
      if (currentLabelFilter !== "all") {
        leftList = leftList.filter((x) => x.label === currentLabelFilter);
        rightList = rightList.filter((x) => x.label === currentLabelFilter);
      }
      contentHtml = `
        <div data-compare-slot="inspector" class="mb-4"></div>
        ${topKControls}
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div class="p-3.5 rounded-2xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800">
            <div class="flex items-center justify-between gap-2 mb-3">
              <span class="inline-flex items-center gap-1.5 min-w-0 text-xs font-bold text-blue-600 dark:text-indigo-400"><span class="w-2 h-2 rounded-full bg-blue-600 shrink-0" aria-hidden="true"></span><span class="truncate">A · ${escapeHtml(d.model.display_name)}</span></span>
              <span class="font-mono text-xs font-semibold num shrink-0">mAP@10: ${fmt(d.metrics["mAP@10"])}</span>
            </div>
            <div class="grid grid-cols-2 gap-2.5">${leftList.map((it) => renderCandidateCard(it, true)).join("")}</div>
          </div>
          <div class="p-3.5 rounded-2xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800">
            <div class="flex items-center justify-between gap-2 mb-3">
              <span class="inline-flex items-center gap-1.5 min-w-0 text-xs font-bold text-purple-600 dark:text-purple-400"><span class="w-2 h-2 rounded-full bg-purple-600 shrink-0" aria-hidden="true"></span><span class="truncate">B · ${escapeHtml(d.compare.display_name)}</span></span>
              <span class="font-mono text-xs font-semibold num shrink-0">mAP@10: ${fmt(d.compare.metrics["mAP@10"])}</span>
            </div>
            <div class="grid grid-cols-2 gap-2.5">${rightList.map((it) => renderCandidateCard(it, false)).join("")}</div>
          </div>
        </div>`;
    }
  } else if (currentInspectorSubTab === "positives") {
    contentHtml = `
      <p class="text-xs text-slate-600 dark:text-slate-400 mb-3">
        Có tất cả <strong class="text-slate-900 dark:text-white">${d.positives.length}</strong> đáp án đúng trong Ground Truth:
        <span class="font-semibold text-emerald-600 dark:text-emerald-400">${foundPosCount} ảnh đã tìm thấy trong Top-50</span>,
        <span class="font-semibold text-amber-600 dark:text-amber-400">${d.positives.length - foundPosCount} ảnh bị bỏ sót</span>.
      </p>
      <div class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
        ${d.positives
          .map((p) => {
            const found = p.found_rank !== null;
            const borderCls = found ? "border-emerald-500" : "border-amber-400 border-dashed";
            const badgeCls = found ? "bg-emerald-700 text-white" : "bg-amber-700 text-white";
            const badgeTxt = found ? `Tìm thấy #${p.found_rank}` : "Bỏ sót (>50)";
            return `
            <button type="button" onclick="openLightbox('${p.url}', 'Đáp án Ground Truth · ${badgeTxt} · ${p.signature}', this)"
                 class="block w-full text-left cursor-pointer rounded-xl overflow-hidden border-2 ${borderCls} bg-slate-50 dark:bg-slate-950">
              <span class="block relative aspect-square bg-slate-200 dark:bg-slate-800">
                <img src="${p.url}" alt="Đáp án đúng ${p.signature}" loading="lazy" class="w-full h-full object-cover" />
                <span class="absolute top-1.5 right-1.5 text-[11px] font-bold px-2 py-0.5 rounded-md ${badgeCls}">${badgeTxt}</span>
              </span>
              <span class="block px-2.5 py-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400 truncate">${p.signature}</span>
            </button>`;
          })
          .join("")}
      </div>`;
  } else {
    contentHtml = `
      <p class="text-xs text-slate-600 dark:text-slate-400 mb-3">
        Có <strong class="text-slate-900 dark:text-white">${d.negatives.length}</strong> ảnh gây nhiễu tường minh (Hard Negatives) —
        mô hình bị lừa <strong class="text-rose-600 dark:text-rose-400">${trappedNegCount} ảnh trong Top-50</strong>.
      </p>
      <div class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
        ${d.negatives
          .map((n) => {
            const trapped = n.trapped_rank !== null;
            const borderCls = trapped ? "border-rose-500" : "border-slate-200 dark:border-slate-700 opacity-80";
            const badgeCls = trapped ? "bg-rose-600 text-white" : "bg-slate-700 text-slate-200";
            const badgeTxt = trapped ? `Dính bẫy #${n.trapped_rank}` : "Đã tránh được";
            return `
            <button type="button" onclick="openLightbox('${n.url}', 'Hard Negative · ${badgeTxt} · ${n.signature}', this)"
                 class="block w-full text-left cursor-pointer rounded-xl overflow-hidden border-2 ${borderCls} bg-slate-50 dark:bg-slate-950">
              <span class="block relative aspect-square bg-slate-200 dark:bg-slate-800">
                <img src="${n.url}" alt="Ảnh nhiễu ${n.signature}" loading="lazy" class="w-full h-full object-cover" />
                <span class="absolute top-1.5 right-1.5 text-[11px] font-bold px-2 py-0.5 rounded-md ${badgeCls}">${badgeTxt}</span>
              </span>
              <span class="block px-2.5 py-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400 truncate">${n.signature}</span>
            </button>`;
          })
          .join("")}
      </div>`;
  }

  const subTabBtn = (key, label, count) => {
    const on = currentInspectorSubTab === key;
    return `<button role="tab" aria-selected="${on}" onclick="setInspectorSubTab('${key}')"
      class="cursor-pointer whitespace-nowrap px-3.5 py-2 text-sm font-semibold border-b-2 -mb-px transition-colors duration-150 ${
        on
          ? "border-blue-600 text-blue-600 dark:border-indigo-400 dark:text-indigo-300"
          : "border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
      }">${label}${count ? ` <span class="font-mono text-xs num">${count}</span>` : ""}</button>`;
  };

  document.getElementById("inspector-panel").innerHTML = `
    <!-- Primary: the query itself -->
    <div class="flex flex-col sm:flex-row gap-4">
      <div class="flex gap-2.5 shrink-0">${queryImgsHtml}</div>
      <div class="flex-1 min-w-0 space-y-3">
        <h3 class="text-lg sm:text-xl font-bold text-slate-900 dark:text-white leading-snug text-pretty">“${escapeHtml(d.instruction)}”</h3>
        <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
          <span class="font-mono num">#${d.query_id}</span>
          <span>${d.is_single ? "1 ảnh gốc" : "2 ảnh gốc"}</span>
          <span>${escapeHtml(d.query_category)}</span>
        </div>
        <!-- Key result: one big number + short supporting facts -->
        <div class="flex flex-wrap items-end gap-x-6 gap-y-2 num">
          <div>
            <div class="text-xs text-slate-500 dark:text-slate-400">mAP@10</div>
            <div class="text-2xl font-bold font-mono text-blue-600 dark:text-indigo-400">${fmt(m["mAP@10"])}</div>
          </div>
          <div class="text-sm text-slate-700 dark:text-slate-300">
            Tìm thấy <strong class="font-mono">${foundPosCount}/${d.positives.length}</strong> đáp án
          </div>
          <div class="text-xs text-slate-500 dark:text-slate-400">
            R@10 <span class="font-mono">${pct(m["Recall@10"])}</span> · R@50 <span class="font-mono">${pct(m["Recall@50"])}</span>
          </div>
        </div>
      </div>
    </div>

    ${paraphrasesHtml ? `<div class="mt-4">${paraphrasesHtml}</div>` : ""}

    <!-- Sub-tabs -->
    <div class="mt-4 mb-4 border-b border-slate-200 dark:border-slate-800">
      <div role="tablist" aria-label="Nội dung truy vấn" class="flex flex-wrap pt-1">
        ${subTabBtn("retrieved", "Kết quả")}
        ${subTabBtn("side_by_side", "So sánh")}
        ${subTabBtn("positives", "Đáp án đúng", `${foundPosCount}/${d.positives.length}`)}
        ${subTabBtn("negatives", "Bẫy nhiễu", `${trappedNegCount}/${d.negatives.length}`)}
      </div>
    </div>

    <div role="tabpanel">${contentHtml}</div>
  `;
  renderCompareSlots();
}

/* ==================== MODELS MANAGER & UPLOAD ==================== */
function handleFileDrop(ev) {
  ev.preventDefault();
  document.getElementById("upload-dropzone").classList.remove("border-blue-500", "bg-blue-50/50");
  if (ev.dataTransfer.files && ev.dataTransfer.files.length > 0) {
    handleFileSelect(ev.dataTransfer.files);
  }
}

function handleFileSelect(files) {
  if (!files || !files.length) return;
  pendingUploadFile = files[0];
  document.getElementById("selected-file-label").textContent =
    `Đã chọn: ${pendingUploadFile.name} (${(pendingUploadFile.size / (1024 * 1024)).toFixed(2)} MB)`;
  const nameInput = document.getElementById("upload-model-name");
  if (!nameInput.value.trim()) {
    nameInput.value = pendingUploadFile.name.replace(/\.json$/i, "");
  }
}

function showUploadStatus(msg, isError = false) {
  const el = document.getElementById("upload-status");
  el.classList.remove("hidden");
  el.className = isError
    ? "text-xs rounded-xl px-3.5 py-2.5 bg-rose-50 text-rose-700 border border-rose-200 dark:bg-rose-950/60 dark:text-rose-300 dark:border-rose-800"
    : "text-xs rounded-xl px-3.5 py-2.5 bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-300 dark:border-emerald-800";
  el.textContent = msg;
}

async function submitModelUpload() {
  if (!pendingUploadFile) {
    showUploadStatus("Vui lòng chọn một file .json trước khi tải lên.", true);
    return;
  }
  const btn = document.getElementById("btn-submit-upload");
  const displayName = document.getElementById("upload-model-name").value.trim();
  btn.disabled = true;
  btn.textContent = "Đang chấm điểm 7,635 truy vấn…";

  try {
    const params = new URLSearchParams({
      display_name: displayName,
      filename: pendingUploadFile.name,
    });
    const resp = await fetch(`/api/models/upload?${params.toString()}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: pendingUploadFile,
    });
    const payload = await resp.json();
    if (!resp.ok) {
      throw new Error(payload.detail || "Không chấm điểm được file này. Kiểm tra file đúng định dạng ở tab Định dạng file rồi tải lên lại.");
    }
    showUploadStatus(
      `Đã tích hợp "${payload.model.display_name}" thành công! mAP@10 = ${fmt(payload.model["mAP@10"])}, Recall@10 = ${pct(payload.model["Recall@10"])}.`
    );
    pendingUploadFile = null;
    document.getElementById("selected-file-label").textContent = "Nhấp để chọn hoặc kéo-thả file .json vào đây";
    document.getElementById("upload-model-name").value = "";
    // Automatically set old model as compare and switch to new model!
    compareModelId = activeModelId;
    activeModelId = payload.model.model_id;
    await refreshOverview();
  } catch (err) {
    const msg = err instanceof TypeError
      ? "Không kết nối được server. Kiểm tra server đang chạy rồi thử lại."
      : err.message;
    showUploadStatus(msg, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Chấm điểm và thêm";
  }
}

async function reloadModelsFromDisk() {
  await fetch("/api/models/reload", { method: "POST" });
  await refreshOverview();
  const el = document.getElementById("models-reload-status");
  if (el) {
    el.textContent = `Đã quét lại thư mục: ${overviewData.models.length} mô hình.`;
    el.classList.remove("hidden");
  }
}

async function deleteModel(modelId) {
  const m = overviewData?.models?.find((x) => x.model_id === modelId);
  const name = m ? m.display_name : modelId;
  if (!confirm(`Xóa mô hình "${name}"? Mô hình sẽ biến mất khỏi danh sách và mọi bảng so sánh.`)) return;
  const resp = await fetch(`/api/models/${modelId}`, { method: "DELETE" });
  if (resp.ok) {
    if (activeModelId === modelId) activeModelId = null;
    if (compareModelId === modelId) compareModelId = "";
    await refreshOverview();
  }
}

function renderModelsList() {
  if (!overviewData) return;
  const container = document.getElementById("models-list-container");
  const countEl = document.getElementById("models-count");
  if (countEl) countEl.textContent = `(${overviewData.models.length})`;

  const q = (document.getElementById("models-search")?.value || "").trim().toLowerCase();
  const ranked = [...overviewData.models].sort((a, b) => (b["mAP@10"] || 0) - (a["mAP@10"] || 0));
  const list = ranked.filter((m) => !q || m.display_name.toLowerCase().includes(q) || m.model_id.toLowerCase().includes(q));

  if (!list.length) {
    container.innerHTML = `<div class="py-10 text-center text-xs text-slate-500 dark:text-slate-400">Không có mô hình nào khớp “${escapeHtml(q)}”.</div>`;
    return;
  }

  container.innerHTML = list
    .map((m) => {
      const isCurrent = m.model_id === activeModelId;
      const rank = ranked.indexOf(m) + 1;
      return `
      <div class="py-3 flex flex-wrap items-center justify-between gap-x-3 gap-y-2 ${isCurrent ? "bg-blue-50/70 dark:bg-indigo-950/30 -mx-3 px-3 rounded-xl" : ""}">
        <div class="flex items-center gap-3 min-w-0">
          <span class="w-7 text-right font-mono text-xs text-slate-500 dark:text-slate-400 num shrink-0">${rank}</span>
          <div class="min-w-0">
            <div class="flex items-center gap-2 min-w-0">
              <span class="text-sm font-semibold text-slate-900 dark:text-white truncate" title="${escapeHtml(m.display_name)}">${escapeHtml(m.display_name)}</span>
              ${m.builtin ? `<span class="shrink-0 px-1.5 py-0.5 rounded text-[11px] font-medium bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">Mặc định</span>` : ""}
            </div>
            <div class="flex items-center gap-3 mt-0.5 text-xs text-slate-500 dark:text-slate-400 num">
              <span>mAP@10 <strong class="font-mono text-blue-600 dark:text-indigo-400">${fmt(m["mAP@10"])}</strong></span>
              <span class="hidden sm:inline">R@10 <span class="font-mono">${pct(m["Recall@10"])}</span></span>
              <span class="hidden sm:inline">R@50 <span class="font-mono">${pct(m["Recall@50"])}</span></span>
            </div>
          </div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          ${
            !isCurrent
              ? `<button onclick="onChangeActiveModel('${m.model_id}'); switchTab('overview');"
                   class="cursor-pointer px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors duration-150">Xem</button>`
              : `<span class="text-xs font-semibold text-blue-600 dark:text-indigo-400 px-2">Đang xem</span>`
          }
          ${
            !m.builtin
              ? `<button onclick="deleteModel('${m.model_id}')" aria-label="Xóa mô hình ${escapeHtml(m.display_name)}" title="Xóa mô hình"
                   class="cursor-pointer p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/50 transition-colors">${ICONS.trash}</button>`
              : ""
          }
        </div>
      </div>`;
    })
    .join("");
}

function copyPythonSnippet() {
  const code = document.getElementById("python-snippet").textContent;
  navigator.clipboard.writeText(code);
  const btn = document.getElementById("btn-copy-snippet");
  btn.textContent = "Đã sao chép!";
  setTimeout(() => {
    btn.textContent = "Sao chép code";
  }, 1800);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

init();
