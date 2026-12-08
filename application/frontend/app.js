const YI = 1e8;

const state = {
  companies: [],
  rankings: [],
  rankingMeta: null,
};

const fmtYi = (val) => (Number(val) / YI).toFixed(2);
const fmtPct = (val) => `${(Number(val) * 100).toFixed(1)}%`;

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activateTab(btn.dataset.tab);
    });
  });
}

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

function renderModelStatus(model) {
  const pill = document.getElementById("modelStatusPill");
  const banner = document.getElementById("modelBanner");
  const bannerText = document.getElementById("modelBannerText");
  if (model.ready_for_ae_inference) {
    pill.textContent = `AE Ready (${model.weights_found.join(", ")})`;
    pill.className = "status-pill ready";
    banner.className = "banner ready";
  } else {
    pill.textContent = "PCA Preview (Awaiting AE Weights)";
    pill.className = "status-pill pending";
    banner.className = "banner";
  }
  bannerText.textContent = model.message;
}

function renderDualLineSvg(container, rows, seriesA, seriesB, labelKey) {
  if (!rows.length) {
    container.innerHTML = "<p class='muted'>No time-series data.</p>";
    return;
  }
  const w = 960;
  const h = 270;
  const pad = { top: 24, right: 24, bottom: 44, left: 66 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const valsA = rows.map((r) => Number(r[seriesA.key]) / YI);
  const valsB = rows.map((r) => Number(r[seriesB.key]) / YI);
  const allVals = valsA.concat(valsB).concat([0]);
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = maxV - minV || 1;

  const xPos = (i) => pad.left + (i / Math.max(1, rows.length - 1)) * innerW;
  const yPos = (v) => pad.top + ((maxV - v) / span) * innerH;

  const pathFor = (vals) =>
    vals.map((v, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");

  const zeroY = yPos(0);
  const ticks = [maxV, (maxV + minV) / 2, minV];
  const xTickStep = Math.max(1, Math.floor(rows.length / 8));

  const svg = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:280px">
      <rect x="0" y="0" width="${w}" height="${h}" fill="#ffffff" />
      ${ticks
        .map(
          (t) => `
          <line x1="${pad.left}" y1="${yPos(t).toFixed(1)}" x2="${w - pad.right}" y2="${yPos(t).toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>
          <text x="${pad.left - 8}" y="${(yPos(t) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${t.toFixed(0)}</text>
        `
        )
        .join("")}
      <line x1="${pad.left}" y1="${zeroY.toFixed(1)}" x2="${w - pad.right}" y2="${zeroY.toFixed(1)}" stroke="#94a3b8" stroke-width="1"/>
      <path d="${pathFor(valsA)}" fill="none" stroke="${seriesA.color}" stroke-width="2.4" />
      <path d="${pathFor(valsB)}" fill="none" stroke="${seriesB.color}" stroke-width="2.4" />
      ${rows
        .map((r, i) =>
          i % xTickStep === 0 || i === rows.length - 1
            ? `<text x="${xPos(i).toFixed(1)}" y="${h - 14}" text-anchor="middle" font-size="10.5" fill="#475569">${r[labelKey]}</text>`
            : ""
        )
        .join("")}
      <circle cx="${pad.left + 12}" cy="12" r="5" fill="${seriesA.color}" />
      <text x="${pad.left + 22}" y="16" font-size="12" fill="#1e293b">${seriesA.label}</text>
      <circle cx="${pad.left + 230}" cy="12" r="5" fill="${seriesB.color}" />
      <text x="${pad.left + 240}" y="16" font-size="12" fill="#1e293b">${seriesB.label}</text>
    </svg>
  `;
  container.innerHTML = svg;
}

async function loadOverview() {
  const data = await fetchJson("/api/overview");
  renderModelStatus(data.model);

  const k = data.kpis;
  const kpiCards = [
    { label: "Companies", value: k.company_count, sub: `${k.min_quarter} – ${k.max_quarter}` },
    { label: "Panel Records", value: k.total_records, sub: `${k.quarter_count} quarters · 0 missing core values` },
    { label: "Negative OCF Quarters", value: k.negative_ocf_quarters, sub: "Out of 640 company-quarters" },
    { label: "Pending Audit Notes", value: k.pending_audit_notes, sub: `${k.total_audit_notes} total notes logged` },
  ];
  document.getElementById("kpiGrid").innerHTML = kpiCards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>
    `
    )
    .join("");

  renderDualLineSvg(
    document.getElementById("overviewChart"),
    data.quarterly_series,
    { key: "total_revenue", label: "Aggregate Revenue (亿元)", color: "#1f4e79" },
    { key: "total_ocf", label: "Aggregate Operating Cash Flow (亿元)", color: "#d95f02" },
    "report_quarter"
  );
}

function renderRankingsTable() {
  const q = document.getElementById("rankingSearch").value.trim().toLowerCase();
  const pendingOnly = document.getElementById("rankingPendingOnly").checked;
  const tbody = document.getElementById("rankingsTbody");

  const filtered = state.rankings.filter((item) => {
    if (pendingOnly && !item.is_pending_check) return false;
    if (!q) return true;
    return (
      item.stock_code.toLowerCase().includes(q) ||
      item.company_name.toLowerCase().includes(q) ||
      item.report_quarter.toLowerCase().includes(q)
    );
  });

  tbody.innerHTML = filtered
    .map(
      (item) => `
      <tr class="clickable ${item.is_pending_check ? "highlight-note" : ""}" data-code="${item.stock_code}">
        <td><strong>#${item.rank}</strong></td>
        <td>${item.stock_code}</td>
        <td>${item.company_name}</td>
        <td>${item.report_quarter}</td>
        <td>${Number(item.mse).toFixed(4)}</td>
        <td>${fmtYi(item.revenue)}</td>
        <td>${fmtYi(item.ocf)}</td>
        <td>${fmtPct(item.debt_ratio)}</td>
        <td>${
          item.is_pending_check
            ? '<span class="badge badge-warn">Pending Check</span>'
            : '<span class="badge badge-ok">Standard</span>'
        }</td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("tr[data-code]").forEach((row) => {
    row.addEventListener("click", async () => {
      const code = row.dataset.code;
      document.getElementById("companySelect").value = code;
      await loadCompanyDetail(code);
      activateTab("explorer");
    });
  });
}

async function loadRankings() {
  const data = await fetchJson("/api/rankings");
  state.rankings = data.items || [];
  state.rankingMeta = data;
  document.getElementById("rankingSubtitle").textContent =
    `Engine: ${data.engine} (${data.status}) · ${data.count} 2025 company-quarters. Click any row to inspect.`;
  renderRankingsTable();
}

async function loadCompanies() {
  const data = await fetchJson("/api/companies");
  state.companies = data.items || [];
  const optionsHtml = state.companies
    .map((c) => `<option value="${c.stock_code}">${c.stock_code} ${c.company_name}</option>`)
    .join("");
  document.getElementById("companySelect").innerHTML = optionsHtml;
  document.getElementById("simCompany").innerHTML = optionsHtml;

  if (state.companies.length > 0) {
    const defaultCode = state.companies.find((c) => c.stock_code === "600744")?.stock_code || state.companies[0].stock_code;
    document.getElementById("companySelect").value = defaultCode;
    document.getElementById("simCompany").value = defaultCode;
    await loadCompanyDetail(defaultCode);
  }
}

async function loadCompanyDetail(stockCode) {
  const data = await fetchJson(`/api/companies/${stockCode}`);
  renderDualLineSvg(
    document.getElementById("companyChart"),
    data.records,
    { key: "revenue", label: `${data.company_name} Revenue (亿元)`, color: "#1f4e79" },
    { key: "ocf", label: `${data.company_name} OCF (亿元)`, color: "#d95f02" },
    "report_quarter"
  );

  document.getElementById("companyTbody").innerHTML = data.records
    .map(
      (r) => `
      <tr class="${r.is_pending_check ? "highlight-note" : ""}">
        <td>${r.report_quarter}</td>
        <td>${fmtYi(r.revenue)}</td>
        <td>${fmtYi(r.ocf)}</td>
        <td>${fmtYi(r.total_assets)}</td>
        <td>${fmtYi(r.total_liabilities)}</td>
        <td>${fmtPct(r.debt_ratio)}</td>
        <td>${r.audit_note || "<span class='muted'>—</span>"}</td>
      </tr>
    `
    )
    .join("");
}

async function loadAuditNotes() {
  const pendingOnly = document.getElementById("auditPendingOnly").checked ? 1 : 0;
  const data = await fetchJson(`/api/audit-notes?pending_only=${pendingOnly}`);
  document.getElementById("auditTbody").innerHTML = (data.items || [])
    .map(
      (item) => `
      <tr class="${item.is_pending_check ? "highlight-note" : ""}">
        <td>${item.stock_code}</td>
        <td>${item.company_name}</td>
        <td>${item.report_quarter}</td>
        <td>${fmtYi(item.revenue)}</td>
        <td>${fmtYi(item.ocf)}</td>
        <td>${
          item.is_pending_check
            ? '<span class="badge badge-warn">不确定</span>'
            : '<span class="badge badge-note">已记录/对账</span>'
        }</td>
        <td style="white-space:normal; min-width:340px;">${item.audit_note}</td>
      </tr>
    `
    )
    .join("");
}

function renderFeatureBars(featureErrors) {
  const entries = Object.entries(featureErrors || {});
  const maxVal = Math.max(...entries.map(([, v]) => Number(v)), 0.0001);
  return entries
    .map(([name, val]) => {
      const pct = Math.min(100, (Number(val) / maxVal) * 100);
      return `
        <div class="err-bar-row">
          <span>${name}</span>
          <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span>${Number(val).toFixed(4)}</span>
        </div>
      `;
    })
    .join("");
}

async function runSimulation(evt) {
  evt.preventDefault();
  const stock_code = document.getElementById("simCompany").value;
  const quarter = document.getElementById("simQuarter").value;
  const ocf_delta_pct = Number(document.getElementById("simOcfDelta").value);
  const rev_delta_pct = Number(document.getElementById("simRevDelta").value);

  const res = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ stock_code, quarter, ocf_delta_pct, rev_delta_pct }),
  });

  const shiftText =
    res.rank_shift > 0
      ? `↑ Moved up ${res.rank_shift} places toward Top Anomaly`
      : res.rank_shift < 0
      ? `↓ Moved down ${Math.abs(res.rank_shift)} places`
      : "No rank change";

  document.getElementById("simResultBox").innerHTML = `
    <div>
      <strong>${res.stock_code} ${res.company_name} (${res.report_quarter})</strong>
      <span class="badge badge-note" style="margin-left:8px;">Engine: ${res.engine}</span>
      <p class="muted" style="margin-top:4px;">Rank shift: <strong>${shiftText}</strong> | MSE delta: <strong>${res.mse_delta >= 0 ? "+" : ""}${res.mse_delta.toFixed(6)}</strong></p>
    </div>
    <div class="sim-compare">
      <div class="sim-box">
        <h3>Before Perturbation</h3>
        <p>Rank: <strong>#${res.before.rank} / ${res.before.total_candidates}</strong></p>
        <p>MSE: <strong>${res.before.mse.toFixed(6)}</strong></p>
        <p>Revenue: ${fmtYi(res.before.revenue)} 亿元 | OCF: ${fmtYi(res.before.ocf)} 亿元</p>
        ${renderFeatureBars(res.before.feature_errors)}
      </div>
      <div class="sim-box">
        <h3>After Perturbation (OCF ${res.ocf_delta_pct}%, Rev ${res.rev_delta_pct}%)</h3>
        <p>Rank: <strong>#${res.after.rank} / ${res.after.total_candidates}</strong></p>
        <p>MSE: <strong>${res.after.mse.toFixed(6)}</strong></p>
        <p>Revenue: ${fmtYi(res.after.revenue)} 亿元 | OCF: ${fmtYi(res.after.ocf)} 亿元</p>
        ${renderFeatureBars(res.after.feature_errors)}
      </div>
    </div>
  `;
}

async function init() {
  setupTabs();
  document.getElementById("rankingSearch").addEventListener("input", renderRankingsTable);
  document.getElementById("rankingPendingOnly").addEventListener("change", renderRankingsTable);
  document.getElementById("companySelect").addEventListener("change", (e) => loadCompanyDetail(e.target.value));
  document.getElementById("auditPendingOnly").addEventListener("change", loadAuditNotes);
  document.getElementById("simOcfDelta").addEventListener("input", (e) => {
    document.getElementById("ocfDeltaLabel").textContent = `${e.target.value}%`;
  });
  document.getElementById("simRevDelta").addEventListener("input", (e) => {
    document.getElementById("revDeltaLabel").textContent = `${e.target.value}%`;
  });
  document.getElementById("simForm").addEventListener("submit", runSimulation);

  await Promise.all([loadOverview(), loadRankings(), loadCompanies(), loadAuditNotes()]);
}

init().catch((err) => {
  document.getElementById("modelBannerText").textContent = `Initialization failed: ${err.message}`;
});
