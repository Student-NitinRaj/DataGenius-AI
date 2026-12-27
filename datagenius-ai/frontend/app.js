const state = {
  projectId: "default-project",
  datasetId: null,
  currentVersion: null,
  gridOffset: 0,
  gridLimit: 25,
  gridSortCol: null,
  gridSortDir: "asc",
  activeReportA: "",
  activeReportB: "",
  sqlHistory: [],
  pythonHistory: [],
  eventSource: null,
};

const el = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

el("themeToggle").addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.dataset.theme === "dark" ? "light" : "dark";
  html.dataset.theme = next;
  el("themeToggle").textContent = next === "dark" ? "Light Mode" : "Dark Mode";
  if (state.datasetId) loadDashboard();
});

async function init() {
  const health = await api("/api/v1/health");
  el("healthPill").textContent = `${health.engines[0]} + ${health.engines[1]} • Max ${health.limits.max_upload_mb}MB`;
  await loadProjects();
  await refreshApprovals();
}

async function loadProjects() {
  const projects = await api("/api/v1/projects");
  const select = el("projectSelect");
  select.innerHTML = projects.map((p) => `<option value="${p.id}">${escapeHtml(p.name)}</option>`).join("");
  if (projects.length) {
    state.projectId = projects[0].id;
    select.value = state.projectId;
  }
  await loadDatasets();
}

el("projectSelect").addEventListener("change", async (e) => {
  state.projectId = e.target.value;
  state.datasetId = null;
  await loadDatasets();
});

el("newProjectBtn").addEventListener("click", async () => {
  const name = prompt("New project name:", "Q4 Growth & Margin Audit");
  if (!name) return;
  const p = await api("/api/v1/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, domain: "Business Analytics" }),
  });
  await loadProjects();
  el("projectSelect").value = p.id;
  state.projectId = p.id;
  await loadDatasets();
});

async function loadDatasets() {
  const datasets = await api(`/api/v1/datasets/${state.projectId}`);
  const box = el("datasetList");
  if (!datasets.length) {
    box.innerHTML = `<div class="muted">No datasets yet. Upload a file or load demo data.</div>`;
    el("versionList").innerHTML = "";
    return;
  }
  if (!state.datasetId || !datasets.some((d) => d.id === state.datasetId)) {
    state.datasetId = datasets[0].id;
  }
  box.innerHTML = datasets
    .map(
      (d) => `
      <div class="list-item ${d.id === state.datasetId ? "active" : ""}" data-ds="${d.id}">
        <strong>${escapeHtml(d.name)}</strong>
        <small>v${d.current_version.version_num} • ${d.current_version.row_count.toLocaleString()} rows • Q: ${d.current_version.quality_score}/100</small>
      </div>`
    )
    .join("");
  box.querySelectorAll(".list-item").forEach((item) =>
    item.addEventListener("click", async () => {
      state.datasetId = item.dataset.ds;
      state.gridOffset = 0;
      await selectActiveDataset();
    })
  );
  await selectActiveDataset();
}

async function selectActiveDataset() {
  if (!state.datasetId) return;
  const ds = await api(`/api/v1/datasets/detail/${state.datasetId}`);
  state.currentVersion = ds.current_version;
  el("bottomStatus").textContent = `${ds.name} (${ds.source_type}) • v${ds.current_version.version_num} • ${ds.current_version.row_count.toLocaleString()} rows × ${ds.current_version.col_count} cols • Quality ${ds.current_version.quality_score}/100`;

  el("versionList").innerHTML = ds.versions
    .map(
      (v) => `
      <div class="list-item ${v.id === ds.current_version_id ? "active" : ""}">
        <strong>v${v.version_num} (${v.row_count.toLocaleString()} rows)</strong>
        <small>${escapeHtml(v.transform_summary)}</small>
        ${v.id !== ds.current_version_id ? `<button class="btn btn-xs rollback-btn" data-ver="${v.id}">Rollback</button>` : ""}
      </div>`
    )
    .join("");

  document.querySelectorAll(".rollback-btn").forEach((btn) =>
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/v1/datasets/${state.datasetId}/rollback/${btn.dataset.ver}`, { method: "POST" });
      await loadDatasets();
    })
  );

  await Promise.all([loadGrid(), loadQuality(), loadDashboard()]);
}

el("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("project_id", state.projectId);
  fd.append("file", file);
  const res = await api("/api/v1/datasets/upload", { method: "POST", body: fd });
  state.datasetId = res.dataset.id;
  await loadDatasets();
  appendChat("assistant", `Ingested <b>${escapeHtml(res.dataset.name)}</b> via ${escapeHtml(res.ingest_meta.engine_selected)} (${res.dataset.current_version.row_count.toLocaleString()} rows). Quality Score: <b>${res.quality.quality_score}/100</b>.`);
});

el("loadDemoBtn").addEventListener("click", async () => {
  const res = await api(`/api/v1/datasets/load-demo?project_id=${encodeURIComponent(state.projectId)}`, { method: "POST" });
  state.datasetId = res.dataset.id;
  await loadDatasets();
  appendChat("assistant", `Loaded synthetic/demo dataset <b>${escapeHtml(res.dataset.name)}</b> (${res.dataset.current_version.row_count} rows). Ready for autonomous analysis.`);
});

async function loadGrid() {
  if (!state.datasetId) return;
  const params = new URLSearchParams({
    offset: state.gridOffset,
    limit: state.gridLimit,
    search: el("gridSearch").value.trim(),
  });
  if (state.gridSortCol) {
    params.set("sort_col", state.gridSortCol);
    params.set("sort_dir", state.gridSortDir);
  }
  const data = await api(`/api/v1/datasets/${state.datasetId}/rows?${params}`);
  const thead = el("dataGridTable").querySelector("thead");
  const tbody = el("dataGridTable").querySelector("tbody");
  thead.innerHTML = `<tr>${data.columns.map((c) => `<th data-col="${escapeHtml(c)}">${escapeHtml(c)}</th>`).join("")}</tr>`;
  tbody.innerHTML = data.rows
    .map((r) => `<tr>${data.columns.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`)
    .join("");
  thead.querySelectorAll("th").forEach((th) =>
    th.addEventListener("click", () => {
      const c = th.dataset.col;
      state.gridSortDir = state.gridSortCol === c && state.gridSortDir === "asc" ? "desc" : "asc";
      state.gridSortCol = c;
      loadGrid();
    })
  );
  const page = Math.floor(state.gridOffset / state.gridLimit) + 1;
  el("pageInfo").textContent = `Page ${page} • Showing ${data.rows.length} of ${data.total_rows.toLocaleString()}`;
  el("gridMeta").textContent = `${data.total_rows.toLocaleString()} matching rows`;
}

el("gridSearchBtn").addEventListener("click", () => { state.gridOffset = 0; loadGrid(); });
el("prevPageBtn").addEventListener("click", () => { state.gridOffset = Math.max(0, state.gridOffset - state.gridLimit); loadGrid(); });
el("nextPageBtn").addEventListener("click", () => { state.gridOffset += state.gridLimit; loadGrid(); });

async function loadQuality() {
  if (!state.datasetId) return;
  const q = await api(`/api/v1/datasets/${state.datasetId}/quality`);
  el("qualityHeader").textContent = `Data Quality Diagnostics — Score: ${q.quality_score}/100 (${q.issue_count} issue(s))`;
  const box = el("qualityIssues");
  if (!q.issues.length) {
    box.innerHTML = `<div class="issue-card" style="border-left-color:var(--ok)"><strong>All quality checks passed!</strong><p>No nulls, exact duplicates, or major outliers detected.</p></div>`;
    return;
  }
  box.innerHTML = q.issues
    .map(
      (iss) => `
      <div class="issue-card">
        <strong>${escapeHtml(iss.problem)} (${iss.affected_pct}% • ${iss.affected_records} rows)</strong>
        <p>Columns: <code>${escapeHtml(iss.columns.join(", "))}</code> — ${escapeHtml(iss.impact)}</p>
        ${iss.recommended_solutions
          .map(
            (s) => `
            <div class="sol-row">
              <div>
                <b>${escapeHtml(s.label)}</b><br/>
                <span class="muted">Pros: ${escapeHtml(s.pros)} | Cons: ${escapeHtml(s.cons)} | Loss: ${escapeHtml(s.expected_info_loss)}</span>
              </div>
              ${s.action_type !== "inspect_only" ? `<button class="btn btn-xs clean-action-btn" data-action="${s.action_type}" data-cols='${JSON.stringify(iss.columns)}'>Apply</button>` : ""}
            </div>`
          )
          .join("")}
      </div>`
    )
    .join("");

  box.querySelectorAll(".clean-action-btn").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const res = await api(`/api/v1/datasets/${state.datasetId}/clean`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action_type: btn.dataset.action, columns: JSON.parse(btn.dataset.cols) }),
      });
      if (res.status === "approval_required") {
        await refreshApprovals();
        appendChat("assistant", `Action <b>${escapeHtml(btn.dataset.action)}</b> requires your approval in the right-side <b>AI Control Center</b>.`);
      } else {
        await loadDatasets();
      }
    })
  );
}
el("refreshQualityBtn").addEventListener("click", loadQuality);

el("runSqlBtn").addEventListener("click", async () => {
  if (!state.datasetId) return;
  const sql = el("sqlEditor").value;
  state.sqlHistory.push(sql);
  try {
    const res = await api("/api/v1/execute/sql", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: state.datasetId, sql }),
    });
    el("sqlOutput").innerHTML = renderMiniTable(res.columns, res.rows, `${res.total_rows} rows in ${res.duration_ms}ms`);
  } catch (err) {
    el("sqlOutput").innerHTML = `<span style="color:var(--err)">${escapeHtml(err.message)}</span>`;
  }
});

el("runPyBtn").addEventListener("click", async () => {
  if (!state.datasetId) return;
  const code = el("pyEditor").value;
  state.pythonHistory.push(code);
  try {
    const res = await api("/api/v1/execute/python", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: state.datasetId, code }),
    });
    let html = `<div class="muted">Exit ${res.returncode} • ${res.duration_ms}ms</div>`;
    if (res.stdout) html += `<pre>${escapeHtml(res.stdout)}</pre>`;
    if (res.stderr) html += `<pre style="color:var(--err)">${escapeHtml(res.stderr)}</pre>`;
    if (res.result?.type === "dataframe") html += renderMiniTable(res.result.columns, res.result.rows, `Result DataFrame`);
    el("pyOutput").innerHTML = html;
  } catch (err) {
    el("pyOutput").innerHTML = `<span style="color:var(--err)">${escapeHtml(err.message)}</span>`;
  }
});

function renderMiniTable(cols, rows, caption) {
  if (!cols?.length) return `<div class="muted">${escapeHtml(caption)}</div>`;
  return `<div class="muted">${escapeHtml(caption)}</div><table><thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>${rows
    .slice(0, 30)
    .map((r) => `<tr>${cols.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

async function loadDashboard() {
  if (!state.datasetId) return;
  const cat = el("filterCategory").value || "ALL";
  const reg = el("filterRegion").value || "ALL";
  const dash = await api(`/api/v1/datasets/${state.datasetId}/dashboard?category=${encodeURIComponent(cat)}&region=${encodeURIComponent(reg)}`);

  if (el("filterCategory").options.length <= 1 && dash.filter_options.categories.length) {
    el("filterCategory").innerHTML = `<option value="ALL">All ${escapeHtml(dash.filter_options.category_col)}</option>` +
      dash.filter_options.categories.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
  }
  if (el("filterRegion").options.length <= 1 && dash.filter_options.regions.length) {
    el("filterRegion").innerHTML = `<option value="ALL">All ${escapeHtml(dash.filter_options.region_col)}</option>` +
      dash.filter_options.regions.map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`).join("");
  }

  el("kpiGrid").innerHTML = dash.kpis
    .map((k) => `<div class="kpi-card"><div class="lbl">${escapeHtml(k.label)}</div><div class="val">${escapeHtml(k.value)}</div></div>`)
    .join("");

  const chartsBox = el("chartsGrid");
  chartsBox.innerHTML = dash.charts
    .map((c, idx) => `<div class="chart-card"><h4>${escapeHtml(c.title)}</h4><p>${escapeHtml(c.takeaway)}</p><div id="chart_${idx}" class="chart-box"></div></div>`)
    .join("");

  const isDark = document.documentElement.dataset.theme === "dark";
  dash.charts.forEach((c, idx) => {
    if (window.Plotly) {
      Plotly.newPlot(`chart_${idx}`, c.data, {
        ...c.layout,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: isDark ? "#e2e8f0" : "#0f172a", size: 11 },
        margin: { l: 42, r: 16, t: 16, b: 36 },
      }, { responsive: true, displayModeBar: false });
    }
  });
}

el("filterCategory").addEventListener("change", loadDashboard);
el("filterRegion").addEventListener("change", loadDashboard);
el("refreshBiBtn").addEventListener("click", loadDashboard);

function appendChat(role, htmlBody) {
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  div.innerHTML = `<strong>${role === "user" ? "You" : "DataGenius AI"}</strong><div>${htmlBody}</div>`;
  el("chatMessages").appendChild(div);
  el("chatMessages").scrollTop = el("chatMessages").scrollHeight;
}

document.querySelectorAll(".chip").forEach((c) =>
  c.addEventListener("click", () => {
    el("chatInput").value = c.dataset.prompt;
    el("chatForm").requestSubmit();
  })
);

el("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.datasetId) {
    appendChat("assistant", "Please upload a dataset or click <b>Load Demo Business Data</b> first.");
    return;
  }
  const promptText = el("chatInput").value.trim();
  if (!promptText) return;
  el("chatInput").value = "";
  appendChat("user", escapeHtml(promptText));

  const run = await api("/api/v1/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_id: state.projectId, dataset_id: state.datasetId, prompt: promptText }),
  });
  connectRunStream(run.id);
});

function connectRunStream(runId) {
  if (state.eventSource) state.eventSource.close();
  el("controlEvents").innerHTML = "";
  el("runStatusBadge").textContent = "Running";
  el("runStatusBadge").className = "pill pill-warn";

  const es = new EventSource(`/api/v1/runs/${runId}/stream`);
  state.eventSource = es;

  es.onmessage = async (msg) => {
    const evt = JSON.parse(msg.data);
    const card = document.createElement("div");
    card.className = "event-card";
    const snippet = evt.payload?.sql || evt.payload?.python || "";
    card.innerHTML = `<strong>${escapeHtml(evt.agent_name)}</strong> (${evt.duration_ms}ms)<br/>${escapeHtml(evt.title)}${snippet ? `<pre>${escapeHtml(snippet)}</pre>` : ""}`;
    el("controlEvents").appendChild(card);
    el("controlEvents").scrollTop = el("controlEvents").scrollHeight;
    el("activeAgentLabel").textContent = evt.agent_name;

    const runState = await api(`/api/v1/runs/${runId}`);
    el("progressPctLabel").textContent = `${runState.progress_pct}%`;
    el("progressFill").style.width = `${runState.progress_pct}%`;
    if (evt.event_type === "approval_required") await refreshApprovals();
  };

  es.addEventListener("run_status", async (msg) => {
    const st = JSON.parse(msg.data);
    es.close();
    el("runStatusBadge").textContent = st.status;
    el("progressPctLabel").textContent = `${st.progress_pct}%`;
    el("progressFill").style.width = `${st.progress_pct}%`;
    const run = await api(`/api/v1/runs/${runId}`);
    if (st.status === "completed") {
      el("runStatusBadge").className = "pill pill-ok";
      appendChat("assistant", escapeHtml(run.result.summary).replace(/\n/g, "<br/>"));
      state.activeReportA = run.result.report_a_html || "";
      state.activeReportB = run.result.report_b_html || "";
      el("reportFrame").srcdoc = state.activeReportA;
      await loadDashboard();
    } else if (st.status === "waiting_approval") {
      el("runStatusBadge").className = "pill pill-warn";
      await refreshApprovals();
      appendChat("assistant", "Workflow paused at <b>Human Approval Gate</b>. Review the request in the right-side AI Control Center.");
    } else if (st.status === "failed") {
      el("runStatusBadge").className = "pill pill-err";
      appendChat("assistant", `Run failed: ${escapeHtml(run.error_message || "Unknown error")}`);
    }
  });
}

async function refreshApprovals() {
  const approvals = await api(`/api/v1/approvals?project_id=${encodeURIComponent(state.projectId)}&status=pending`);
  const box = el("approvalsList");
  if (!approvals.length) {
    box.innerHTML = `<div class="muted">No pending approvals.</div>`;
    return;
  }
  box.innerHTML = approvals
    .map(
      (a) => `
      <div class="event-card" style="border-color:var(--warn)">
        <strong>Approval Needed</strong>
        <div>${escapeHtml(a.summary)}</div>
        <div style="margin-top:6px;display:flex;gap:6px">
          <button class="btn btn-primary btn-xs decide-btn" data-id="${a.id}" data-dec="approved">Approve</button>
          <button class="btn btn-secondary btn-xs decide-btn" data-id="${a.id}" data-dec="rejected">Reject</button>
        </div>
      </div>`
    )
    .join("");
  box.querySelectorAll(".decide-btn").forEach((b) =>
    b.addEventListener("click", async () => {
      const updatedRun = await api(`/api/v1/approvals/${b.dataset.id}/decide`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision: b.dataset.dec }),
      });
      await refreshApprovals();
      await loadDatasets();
      if (updatedRun.result?.summary) {
        appendChat("assistant", escapeHtml(updatedRun.result.summary).replace(/\n/g, "<br/>"));
        state.activeReportA = updatedRun.result.report_a_html || "";
        state.activeReportB = updatedRun.result.report_b_html || "";
        el("reportFrame").srcdoc = state.activeReportA;
      }
    })
  );
}

el("showReportABtn").addEventListener("click", () => { el("reportFrame").srcdoc = state.activeReportA || "<p style='color:#fff;padding:24px'>Run the AI Workspace analysis first to generate Report A.</p>"; });
el("showReportBBtn").addEventListener("click", () => { el("reportFrame").srcdoc = state.activeReportB || "<p style='color:#fff;padding:24px'>Run the AI Workspace analysis first to generate Report B.</p>"; });

document.querySelectorAll(".export-btn").forEach((btn) =>
  btn.addEventListener("click", async () => {
    if (!state.datasetId) return;
    const art = await api(`/api/v1/exports/${state.datasetId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind: btn.dataset.kind, sql_history: state.sqlHistory, python_history: state.pythonHistory }),
    });
    const link = document.createElement("a");
    link.href = `/api/v1/exports/download/${art.id}`;
    link.textContent = `${art.filename} (${Math.max(1, Math.round(art.file_size_bytes / 1024))} KB)`;
    link.target = "_blank";
    el("exportLinks").prepend(link);
  })
);

init();
