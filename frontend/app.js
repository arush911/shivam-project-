const PAGE_META = {
  overview: ["Overview", "System telemetry, model state, and recent operations"],
  documents: ["Documents", "Document upload, OCR status, and collection registry"],
  kb: ["Knowledge Base", "Structured triple table and interactive Knowledge Graph"],
  ask: ["Ask Questions", "Deterministic symbolic QA with evidence and provenance"],
  reasoning: ["Reasoning Explorer", "Forward-chaining derivations and backward/BFS proof traces"],
  visual: ["Visual Analysis", "ResNet-18 document layout region classification (CUDA/CPU)"],
  evaluation: ["Evaluation", "Experiments A (Baseline), B (ResNet-18), and C (Integrated)"],
  system: ["System Information", "Compute environment, dataset provenance, rules, and compliance"],
  explorer3d: ["3D Knowledge Graph Explorer", "Unified cross-document graph exploration & click-to-source navigation"],
};

const THEME_STORAGE_KEY = "symbolic_dqa_theme";
const WORKSPACE_STORAGE_KEY = "symbolic_dqa_workspace_id";

function getWorkspaceId() {
  try {
    let wsId = localStorage.getItem(WORKSPACE_STORAGE_KEY);
    if (!wsId || !/^[a-zA-Z0-9_-]{4,64}$/.test(wsId)) {
      const rand =
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID().replace(/-/g, "").slice(0, 16)
          : (Math.random().toString(36).slice(2) + Date.now().toString(36)).slice(0, 16);
      wsId = `ws_${rand}`;
      localStorage.setItem(WORKSPACE_STORAGE_KEY, wsId);
    }
    return wsId;
  } catch (_) {
    return "default";
  }
}

function syncWorkspaceExportLink() {
  const link = document.getElementById("kbExportLink");
  if (link) {
    link.setAttribute("href", `/api/kb/export?workspace_id=${encodeURIComponent(getWorkspaceId())}`);
  }
}
const SUN_ICON_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="4.93" y1="4.93" x2="7.05" y2="7.05"/><line x1="16.95" y1="16.95" x2="19.07" y2="19.07"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/><line x1="4.93" y1="19.07" x2="7.05" y2="16.95"/><line x1="16.95" y1="7.05" x2="19.07" y2="4.93"/></svg>';
const MOON_ICON_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

function getSavedTheme() {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    return val === "dark" ? "dark" : "light";
  } catch (_) {
    return "light";
  }
}

function getActiveTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

function applyTheme(theme, persist = false) {
  const normalized = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", normalized);
  if (persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, normalized);
    } catch (_) {
      // Ignore storage quota / privacy mode errors
    }
  }
  const btn = document.getElementById("themeToggleBtn");
  const iconEl = document.getElementById("themeToggleIcon");
  const labelEl = document.getElementById("themeToggleLabel");
  if (btn) {
    const isDark = normalized === "dark";
    const nextAction = isDark ? "Switch to Light Mode" : "Switch to Dark Mode";
    btn.setAttribute("aria-pressed", isDark ? "true" : "false");
    btn.setAttribute("aria-label", `Theme: ${isDark ? "Dark" : "Light"} Mode. ${nextAction}`);
    btn.setAttribute("title", nextAction);
    if (iconEl) iconEl.innerHTML = isDark ? MOON_ICON_SVG : SUN_ICON_SVG;
    if (labelEl) labelEl.textContent = isDark ? "Dark" : "Light";
  }
  if (typeof explorer3dState !== "undefined" && explorer3dState.instance) {
    explorer3dState.instance._updateSceneBackground();
  }
}

function toggleTheme() {
  const next = getActiveTheme() === "dark" ? "light" : "dark";
  applyTheme(next, true);
}

function initTheme() {
  applyTheme(getSavedTheme(), false);
  const btn = document.getElementById("themeToggleBtn");
  if (btn && !btn.dataset.themeBound) {
    btn.dataset.themeBound = "1";
    btn.addEventListener("click", toggleTheme);
  }
}

const appState = {
  kb: null,
  graph: null,
  documents: [],
  systemLoaded: false,
  evalLoaded: false,
  isUploading: false,
  isQuerying: false,
  isEvaluating: false,
};

async function safeFetchJson(url, options = {}) {
  const { timeoutMs = 45000, ...fetchOpts } = options;
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  let timerId = null;
  if (controller && timeoutMs > 0) {
    timerId = setTimeout(() => controller.abort(), timeoutMs);
  }
  try {
    const mergedHeaders = {
      ...(fetchOpts.headers || {}),
      "X-Workspace-Id": getWorkspaceId(),
    };
    const res = await fetch(url, {
      cache: "no-store",
      ...fetchOpts,
      headers: mergedHeaders,
      signal: controller ? controller.signal : fetchOpts.signal,
    });
    const rawText = await res.text();
    let data = null;
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch (_) {
        data = null;
      }
    }
    const errMsg =
      (data && (data.error || data.detail)) ||
      (!res.ok ? (rawText && rawText.length < 300 ? rawText.trim() : `HTTP ${res.status} ${res.statusText}`) : null);
    return { ok: res.ok, status: res.status, data, error: errMsg || "Unknown error" };
  } catch (err) {
    const isAbort = err && err.name === "AbortError";
    return {
      ok: false,
      status: 0,
      data: null,
      error: isAbort
        ? `Request timed out after ${Math.round(timeoutMs / 1000)}s.`
        : err?.message || "Network request failed.",
    };
  } finally {
    if (timerId !== null) clearTimeout(timerId);
  }
}

function syncCrossPageNotices(source) {
  if (source === "documents") {
    const ovNotice = document.getElementById("ovActionNotice");
    if (ovNotice) {
      ovNotice.classList.add("hidden");
      ovNotice.textContent = "";
    }
  } else if (source === "overview") {
    const docNotice = document.getElementById("docUploadNotice");
    if (docNotice) {
      docNotice.classList.add("hidden");
      docNotice.textContent = "";
    }
  }
}

function renderAskError(title, detail) {
  document.getElementById("askResultPanel").classList.remove("hidden");
  document.getElementById("askAnswerText").textContent = detail;
  document.getElementById("askOriginMeta").textContent = `State: request_error | Reason: ${title}`;
  const tag = document.getElementById("askStatusTag");
  tag.outerHTML = `<span id="askStatusTag" class="tag tag-err">${esc(title)}</span>`;
  document.getElementById("askEvidenceList").innerHTML = `<div class="notice notice-err">${esc(detail)}</div>`;
  document.getElementById("askSourceList").innerHTML = `<li class="muted">No source citations available.</li>`;
  document.getElementById("askTraceCount").textContent = "0";
  document.getElementById("askTraceList").innerHTML = `<li class="muted">${esc(detail)}</li>`;
}

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusTagHtml(status) {
  const s = String(status || "");
  if (s === "Directly supported" || s === "ingested" || s === "ok" || s === "trained_transfer_learning") {
    return `<span class="tag tag-ok">${esc(s)}</span>`;
  }
  if (s === "Inferred" || s === "Multi-hop derived") {
    return `<span class="tag tag-inf">${esc(s)}</span>`;
  }
  if (s === "Relevant passage (Tentative)" || s === "Conflicting evidence" || s === "Ambiguous query") {
    return `<span class="tag tag-warn">${esc(s)}</span>`;
  }
  if (s.includes("Abstained") || s === "failed" || s === "error") {
    return `<span class="tag tag-err">${esc(s)}</span>`;
  }
  return `<span class="tag tag-neutral">${esc(s)}</span>`;
}

// Navigation
document.getElementById("mainNav").addEventListener("click", (e) => {
  const btn = e.target.closest(".nav-item");
  if (!btn) return;
  navigateTo(btn.dataset.page);
});

function navigateTo(page) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${page}`));
  const [title, desc] = PAGE_META[page] || [page, ""];
  document.getElementById("topbarPageTitle").textContent = title;
  document.getElementById("topbarPageDesc").textContent = desc;

  if (page === "kb") {
    loadKB().catch(() => {});
    loadGraph().catch(() => {});
  } else if (page === "documents") {
    loadDocuments().catch(() => {});
  } else if (page === "ask") {
    loadSuggestions().catch(() => {});
  } else if (page === "reasoning") {
    loadReasoningExplorer().catch(() => {});
  } else if (page === "visual") {
    loadVisualStatus().catch(() => {});
  } else if (page === "evaluation" && !appState.evalLoaded) {
    loadExperimentBOnly().catch(() => {});
  } else if (page === "system" && !appState.systemLoaded) {
    loadSystemInfo().catch(() => {});
  } else if (page === "explorer3d") {
    loadExplorer3D().catch(() => {});
    setTimeout(() => {
      if (explorer3dState.instance) explorer3dState.instance.resize();
    }, 60);
  }
}

async function refreshCore() {
  await Promise.all([loadOverview(), loadDocuments()]);
  await loadKB();
  const x3dPage = document.getElementById("page-explorer3d");
  if (x3dPage && x3dPage.classList.contains("active")) {
    await loadExplorer3D().catch(() => {});
  }
}

// 1. OVERVIEW
async function loadOverview() {
  const { ok, data: d, error } = await safeFetchJson("/api/overview");
  if (!ok || !d) {
    const notice = document.getElementById("ovActionNotice");
    if (notice && !notice.classList.contains("notice-err")) {
      notice.className = "notice notice-err mb-sm";
      notice.textContent = `Unable to refresh overview telemetry: ${error}`;
      notice.classList.remove("hidden");
    }
    return;
  }

  document.getElementById("ovDocs").textContent = d.ingested_documents;
  document.getElementById("ovDocsSub").textContent = `${d.total_document_records} total record(s)`;
  document.getElementById("ovFacts").textContent = d.kb_facts;
  document.getElementById("ovFactsSub").textContent = `${d.extracted_facts} extracted / ${d.inferred_facts} inferred`;
  document.getElementById("ovVisual").textContent = d.visual_classifications_performed;
  document.getElementById("ovQuestions").textContent = d.questions_processed;

  document.getElementById("ovReasonStatus").textContent = d.reasoning_engine_status;
  document.getElementById("ovResnetStatus").innerHTML = `${esc(d.resnet_architecture)} ${statusTagHtml(d.resnet_model_status)}`;
  document.getElementById("ovDevice").textContent = `${d.active_device} — ${d.device_name} (CUDA=${d.cuda_available})`;
  document.getElementById("ovEntitiesConflicts").textContent = `${d.entity_count} entities / ${d.conflict_count} conflict(s)`;

  document.getElementById("sbDevice").textContent = d.active_device;
  document.getElementById("sbResnet").textContent = d.resnet_model_status === "trained_transfer_learning" ? "Trained" : "Untrained";
  document.getElementById("sbTriples").textContent = d.kb_facts;
  document.getElementById("topDeviceChip").textContent = `Device: ${d.active_device.toUpperCase()}`;
  document.getElementById("topModelChip").textContent = `ResNet-18: ${d.resnet_model_status === "trained_transfer_learning" ? "Trained" : "Untrained Head"}`;

  const ops = d.recent_operations || [];
  document.getElementById("ovOpsBody").innerHTML = ops.length
    ? ops.map((o) => `<tr><td class="mono">${esc(o.timestamp)}</td><td>${statusTagHtml(o.status)} ${esc(o.operation)}</td><td>${esc(o.detail)}</td></tr>`).join("")
    : `<tr><td colspan="3" class="muted">No operations recorded yet.</td></tr>`;
}

async function loadSample(variant) {
  const btns = [
    document.getElementById("ovLoadSample"),
    document.getElementById("ovLoadScanned"),
    document.getElementById("ovLoadConflict"),
  ];
  const notice = document.getElementById("ovActionNotice");
  btns.forEach((b) => {
    b.disabled = true;
    b.setAttribute("aria-busy", "true");
  });
  notice.className = "notice notice-warn mb-sm";
  notice.textContent =
    variant === "scanned"
      ? "Running ResNet-18 visual layout analysis, RapidOCR text extraction, and symbolic KB construction..."
      : "Ingesting sample document and executing symbolic forward chaining...";
  notice.classList.remove("hidden");
  try {
    const { ok, data, error } = await safeFetchJson("/api/load-sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variant, append: false }),
      timeoutMs: 180000,
    });
    if (ok && data && data.success) {
      notice.className = data.extracted_count > 0 ? "notice notice-ok mb-sm" : "notice notice-warn mb-sm";
      notice.textContent = `Loaded '${data.ingestion.filename}': ${data.extracted_count} extracted facts, ${data.inferred_count} inferred facts (${data.processing_ms} ms).`;
      syncCrossPageNotices("overview");
    } else {
      notice.className = "notice notice-err mb-sm";
      notice.textContent = `Failed to load sample: ${error}`;
    }
    await refreshCore();
  } catch (err) {
    notice.className = "notice notice-err mb-sm";
    notice.textContent = `Failed to load sample: ${err?.message || "Unexpected error"}`;
  } finally {
    btns.forEach((b) => {
      b.disabled = false;
      b.removeAttribute("aria-busy");
    });
  }
}

document.getElementById("ovLoadSample").addEventListener("click", () => loadSample("university"));
document.getElementById("ovLoadScanned").addEventListener("click", () => loadSample("scanned"));
document.getElementById("ovLoadConflict").addEventListener("click", () => loadSample("conflict"));

// 2. DOCUMENTS
async function loadDocuments() {
  const { ok, data, error } = await safeFetchJson("/api/documents");
  if (!ok || !data) {
    const notice = document.getElementById("docUploadNotice");
    if (notice) {
      notice.className = "notice notice-err";
      notice.textContent = `Failed to load document registry: ${error}`;
      notice.classList.remove("hidden");
    }
    return;
  }
  appState.documents = data.documents || [];
  document.getElementById("docCountLabel").textContent = `${data.count} document(s)`;

  const kbDocSel = document.getElementById("kbFilterDoc");
  const askDocSel = document.getElementById("askDocScope");
  const prevKbDoc = kbDocSel.value || "all";
  const prevAskDoc = askDocSel.value || "all";

  // Populate document selectors in KB & Ask Questions
  const ingestedDocs = appState.documents.filter((d) => d.status === "ingested");
  const validIds = new Set(ingestedDocs.map((d) => d.doc_id));
  const docOptions = `<option value="all">All Ingested Documents</option>` +
    ingestedDocs
      .map((d) => `<option value="${esc(d.doc_id)}">${esc(d.filename)} (${d.extracted_facts} facts)</option>`)
      .join("");
  kbDocSel.innerHTML = docOptions;
  askDocSel.innerHTML = docOptions;
  kbDocSel.value = validIds.has(prevKbDoc) ? prevKbDoc : "all";
  askDocSel.value = validIds.has(prevAskDoc) ? prevAskDoc : "all";
  loadSuggestions().catch(() => {});

  const body = document.getElementById("docRegistryBody");
  if (!appState.documents.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">No documents ingested yet.</td></tr>`;
    return;
  }

  body.innerHTML = appState.documents
    .map((d) => {
      const visCount = d.visual_summary ? d.visual_summary.total_regions || 0 : 0;
      const ocrLabel = d.ocr_used ? `Yes (${((d.ocr_avg_confidence || 0) * 100).toFixed(0)}%)` : "No";
      return `<tr>
        <td class="mono">${esc(d.doc_id)}</td>
        <td><code>${esc(d.file_type)}</code></td>
        <td>${statusTagHtml(d.status)}${d.error ? `<div class="muted">${esc(d.error)}</div>` : ""}</td>
        <td>${d.page_count || 0}</td>
        <td>${d.extracted_facts || 0}</td>
        <td>${visCount}</td>
        <td>${esc(ocrLabel)}</td>
        <td class="mono">${d.processing_ms ?? "—"}</td>
        <td>
          <div class="actions">
            <button class="btn btn-sm btn-secondary doc-inspect-btn" data-id="${esc(d.doc_id)}">Inspect</button>
            <button class="btn btn-sm btn-danger doc-delete-btn" data-id="${esc(d.doc_id)}">Delete</button>
          </div>
        </td>
      </tr>`;
    })
    .join("");
}

document.getElementById("docRegistryBody").addEventListener("click", async (e) => {
  const insp = e.target.closest(".doc-inspect-btn");
  if (insp) {
    const id = insp.dataset.id;
    insp.disabled = true;
    try {
      const { ok, data: doc, error } = await safeFetchJson(`/api/documents/${encodeURIComponent(id)}`);
      if (!ok || !doc) {
        const notice = document.getElementById("docUploadNotice");
        if (notice) {
          notice.className = "notice notice-err";
          notice.textContent = `Could not inspect '${id}': ${error}`;
          notice.classList.remove("hidden");
        }
        return;
      }
      document.getElementById("docInspectorPanel").classList.remove("hidden");
      document.getElementById("docInspectorTitle").textContent = doc.filename;
      const warns = (doc.warnings || []).length ? ` | Warnings: ${doc.warnings.join("; ")}` : "";
      document.getElementById("docInspectorMeta").textContent =
        `Format: ${doc.file_type} | Sentences: ${doc.sentence_count} | Extracted Facts: ${doc.extracted_facts}${warns}`;
      const segs = doc.segments || [];
      document.getElementById("docInspectorText").textContent = segs.length
        ? segs.map((s) => `[${s.location_label}${s.visual_region_class ? ` | Visual: ${s.visual_region_class}` : ""}] ${s.text}`).join("\n")
        : (doc.error || doc.raw_text || "No text segments.");
    } finally {
      insp.disabled = false;
    }
    return;
  }

  const del = e.target.closest(".doc-delete-btn");
  if (del) {
    const id = del.dataset.id;
    del.disabled = true;
    const notice = document.getElementById("docUploadNotice");
    try {
      const { ok, error } = await safeFetchJson(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!ok) {
        if (notice) {
          notice.className = "notice notice-err";
          notice.textContent = `Failed to delete '${id}': ${error}`;
          notice.classList.remove("hidden");
        }
        return;
      }
      document.getElementById("docInspectorPanel").classList.add("hidden");
      syncCrossPageNotices("documents");
      if (notice) {
        notice.className = "notice notice-ok";
        notice.textContent = `Deleted '${id}' and rebuilt the Knowledge Base.`;
        notice.classList.remove("hidden");
      }
      await refreshCore();
    } catch (err) {
      if (notice) {
        notice.className = "notice notice-err";
        notice.textContent = `Failed to delete '${id}': ${err?.message || "Unexpected error"}`;
        notice.classList.remove("hidden");
      }
    } finally {
      del.disabled = false;
    }
  }
});

document.getElementById("docInspectorClose").addEventListener("click", () => {
  document.getElementById("docInspectorPanel").classList.add("hidden");
});

document.getElementById("docUploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (appState.isUploading) return;

  const formEl = e.currentTarget;
  const submitBtn = formEl.querySelector('button[type="submit"]');
  const origBtnText = submitBtn ? submitBtn.textContent : "Ingest Document";
  const fileInput = document.getElementById("docFileInput");
  const notice = document.getElementById("docUploadNotice");

  if (!fileInput.files.length) {
    notice.className = "notice notice-err";
    notice.textContent = "Please choose a TXT, DOCX, PDF, or image file before ingesting.";
    notice.classList.remove("hidden");
    return;
  }

  appState.isUploading = true;
  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.setAttribute("aria-busy", "true");
    submitBtn.textContent = "Ingesting...";
  }
  notice.className = "notice notice-warn";
  notice.textContent = "Ingesting document, classifying layout regions (if applicable), and running forward chaining...";
  notice.classList.remove("hidden");

  try {
    const form = new FormData();
    form.append("file", fileInput.files[0]);
    form.append("append", document.getElementById("docAppendCheck").checked ? "true" : "false");
    form.append("enable_visual", document.getElementById("docVisualCheck").checked ? "true" : "false");
    form.append("enable_ocr", document.getElementById("docOcrCheck").checked ? "true" : "false");

    const { ok, data, error } = await safeFetchJson("/api/upload", {
      method: "POST",
      body: form,
      timeoutMs: 180000,
    });
    if (ok && data && data.success) {
      const visReg = data.ingestion?.visual_summary?.total_regions ?? 0;
      const extCount = data.extracted_count ?? 0;
      const infCount = data.inferred_count ?? 0;
      if (extCount === 0) {
        notice.className = "notice notice-warn";
        notice.textContent = `Ingested '${data.ingestion.filename}': 0 extracted facts, ${infCount} inferred facts, ${visReg} visual regions (${data.processing_ms} ms). Document text is indexed, but no symbolic SPO triples matched extraction patterns.`;
      } else {
        notice.className = "notice notice-ok";
        notice.textContent = `Ingested '${data.ingestion.filename}': ${extCount} extracted facts, ${infCount} inferred facts, ${visReg} visual regions (${data.processing_ms} ms).`;
      }
      syncCrossPageNotices("documents");
    } else {
      notice.className = "notice notice-err";
      notice.textContent = `Ingestion failed: ${error}`;
    }
    await refreshCore();
  } catch (err) {
    notice.className = "notice notice-err";
    notice.textContent = `Ingestion error: ${err?.message || "Unexpected browser error"}`;
  } finally {
    appState.isUploading = false;
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.removeAttribute("aria-busy");
      submitBtn.textContent = origBtnText;
    }
  }
});

// 3. KNOWLEDGE BASE
document.getElementById("kbViewSwitch").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  const view = btn.dataset.view;
  document.querySelectorAll("#kbViewSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  document.getElementById("kbTableView").classList.toggle("hidden", view !== "table");
  document.getElementById("kbGraphView").classList.toggle("hidden", view !== "graph");
  if (view === "graph") loadGraph();
});

async function loadKB() {
  const params = new URLSearchParams();
  const q = document.getElementById("kbFilterText").value.trim();
  const ft = document.getElementById("kbFilterType").value;
  const pred = document.getElementById("kbFilterPred").value;
  const docId = document.getElementById("kbFilterDoc").value;
  if (q) params.set("entity", q);
  if (ft !== "all") params.set("fact_type", ft);
  if (pred) params.set("predicate", pred);
  if (docId && docId !== "all") params.set("doc_id", docId);

  const { ok, data, error } = await safeFetchJson(`/api/kb?${params.toString()}`);
  if (!ok || !data) {
    document.getElementById("kbTriplesBody").innerHTML =
      `<tr><td colspan="7" class="muted">Failed to load Knowledge Base: ${esc(error)}</td></tr>`;
    return;
  }
  appState.kb = data;

  const predSelect = document.getElementById("kbFilterPred");
  const curPred = predSelect.value;
  const counts = data.stats.predicate_counts || {};
  predSelect.innerHTML = `<option value="">All Predicates</option>` +
    Object.keys(counts).map((p) => `<option value="${esc(p)}" ${p === curPred ? "selected" : ""}>${esc(p)} (${counts[p]})</option>`).join("");

  const conflictBox = document.getElementById("kbConflictNotice");
  if (data.conflicts && data.conflicts.length) {
    conflictBox.classList.remove("hidden");
    conflictBox.innerHTML = `<strong>Factual Conflict(s) Detected:</strong> ` + data.conflicts.map((c) => esc(c.description)).join(" | ");
  } else {
    conflictBox.classList.add("hidden");
  }

  const body = document.getElementById("kbTriplesBody");
  const facts = data.facts || [];
  if (!facts.length) {
    body.innerHTML = `<tr><td colspan="7" class="muted">No Knowledge Base triples match the current filter.</td></tr>`;
    return;
  }
  body.innerHTML = facts
    .map((f) => {
      const typeTag = f.fact_type === "inferred"
        ? `<span class="tag tag-inf">inferred</span>`
        : `<span class="tag tag-ok">extracted</span>`;
      const premises = f.premise_ids && f.premise_ids.length ? ` \u2190 [${f.premise_ids.join(", ")}]` : "";
      return `<tr>
        <td class="mono">${esc(f.fact_id)}</td>
        <td>${typeTag}</td>
        <td><strong>${esc(f.subject)}</strong></td>
        <td class="mono">${esc(f.predicate)}</td>
        <td><strong>${esc(f.object)}</strong></td>
        <td class="mono">${esc(f.rule_id)}${esc(premises)}</td>
        <td><div>${esc(f.doc_id)} &middot; ${esc(f.location)} <button class="btn btn-sm btn-secondary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(f.doc_id))},factId:${esc(JSON.stringify(f.fact_id))},segmentId:${esc(JSON.stringify(f.segment_id || ""))},pageNumber:${f.page_number != null ? Number(f.page_number) : "null"}})">Open Source</button></div><div class="muted">${esc(f.source_sentence)}</div></td>
      </tr>`;
    })
    .join("");
}

document.getElementById("kbApplyFilter").addEventListener("click", loadKB);

async function loadGraph() {
  const { ok, data: graph, error } = await safeFetchJson("/api/kb/graph");
  if (!ok || !graph) {
    document.getElementById("kbSvg").innerHTML =
      `<text x="500" y="250" text-anchor="middle" style="fill:var(--err-fg);" font-size="14">Failed to load Knowledge Graph: ${esc(error)}</text>`;
    return;
  }
  appState.graph = graph;
  renderGraph(graph);
}

function renderGraph(graph) {
  const svg = document.getElementById("kbSvg");
  const width = 1000;
  const height = 500;
  const nodes = graph.nodes || [];
  const edges = graph.edges || [];

  if (!nodes.length) {
    svg.innerHTML = `<text x="500" y="250" text-anchor="middle" style="fill:var(--ink-muted);" font-size="14">Knowledge Base is empty. Ingest a document to visualize entities.</text>`;
    return;
  }

  const MAX_GRAPH_NODES = 42;
  const allSorted = [...nodes].sort((a, b) => b.degree - a.degree);
  const sorted = allSorted.length > MAX_GRAPH_NODES ? allSorted.slice(0, MAX_GRAPH_NODES) : allSorted;
  const detailEl = document.getElementById("kbNodeDetail");
  if (detailEl) {
    detailEl.textContent =
      allSorted.length > MAX_GRAPH_NODES
        ? `Showing top ${sorted.length} highest-connectivity entities out of ${nodes.length} total nodes (use Table View for all triples). Click any node above to inspect its connected triples.`
        : "Click any entity node above to inspect its connected triples.";
  }
  const pos = {};
  const cx = width / 2;
  const cy = height / 2;

  sorted.forEach((n, idx) => {
    if (idx === 0 && sorted.length > 4) {
      pos[n.id] = { x: cx, y: cy };
    } else if (idx <= 7) {
      const ring = Math.min(7, sorted.length - 1);
      const ang = ((idx - 1) / Math.max(1, ring)) * Math.PI * 2 - Math.PI / 2;
      pos[n.id] = { x: cx + Math.cos(ang) * 195, y: cy + Math.sin(ang) * 130 };
    } else {
      const outer = Math.max(1, sorted.length - 8);
      const ang = ((idx - 8) / outer) * Math.PI * 2;
      pos[n.id] = { x: cx + Math.cos(ang) * 380, y: cy + Math.sin(ang) * 195 };
    }
  });

  for (let iter = 0; iter < 85; iter++) {
    for (let i = 0; i < sorted.length; i++) {
      for (let j = i + 1; j < sorted.length; j++) {
        const a = pos[sorted[i].id];
        const b = pos[sorted[j].id];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        if (dist < 145) {
          const push = (145 - dist) * 0.14;
          const ux = dx / dist;
          const uy = dy / dist;
          a.x = Math.max(125, Math.min(width - 125, a.x - ux * push));
          a.y = Math.max(48, Math.min(height - 52, a.y - uy * push));
          b.x = Math.max(125, Math.min(width - 125, b.x + ux * push));
          b.y = Math.max(48, Math.min(height - 52, b.y + uy * push));
        }
      }
    }
  }

  let html = `
    <defs>
      <marker id="arr-ext" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" style="fill:var(--graph-arrow-default);" />
      </marker>
      <marker id="arr-inf" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" style="fill:var(--graph-arrow-inferred);" />
      </marker>
    </defs>
  `;

  edges.forEach((e, idx) => {
    const p1 = pos[e.source];
    const p2 = pos[e.target];
    if (!p1 || !p2) return;
    const isInf = e.fact_type === "inferred";
    const strokeVar = isInf ? "var(--graph-edge-inferred)" : "var(--graph-edge-default)";
    const labelVar = isInf ? "var(--graph-label-inf)" : "var(--graph-edge-label)";
    const dash = isInf ? 'stroke-dasharray="5,4"' : "";
    const marker = isInf ? "url(#arr-inf)" : "url(#arr-ext)";
    const t = 0.45 + ((idx % 3) - 1) * 0.07;
    const mx = p1.x + (p2.x - p1.x) * t;
    const my = p1.y + (p2.y - p1.y) * t;
    html += `<line x1="${p1.x.toFixed(1)}" y1="${p1.y.toFixed(1)}" x2="${p2.x.toFixed(1)}" y2="${p2.y.toFixed(1)}" style="stroke:${strokeVar};" stroke-width="1.35" ${dash} marker-end="${marker}" opacity="0.82" />`;
    html += `<text x="${mx.toFixed(1)}" y="${(my - 3).toFixed(1)}" text-anchor="middle" font-size="9" style="fill:${labelVar};paint-order:stroke;stroke:var(--graph-halo);stroke-width:3px;stroke-linejoin:round;">${esc(e.predicate)}</text>`;
  });

  sorted.forEach((n) => {
    const p = pos[n.id];
    const r = Math.min(18, 9 + n.degree * 1.25);
    const fillVar = n.degree >= 4 ? "var(--graph-node-hub)" : "var(--graph-node-default)";
    const label = n.label.length > 26 ? n.label.slice(0, 24) + "..." : n.label;
    html += `<g class="g-node" data-nid="${esc(n.id)}" style="cursor:pointer;">
      <title>${esc(n.label)}</title>
      <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r.toFixed(1)}" style="fill:${fillVar};stroke:var(--graph-node-stroke);" stroke-width="1.8" />
      <text x="${p.x.toFixed(1)}" y="${(p.y + r + 13).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" style="fill:var(--graph-label-fg);paint-order:stroke;stroke:var(--graph-halo);stroke-width:4px;stroke-linejoin:round;">${esc(label)}</text>
    </g>`;
  });

  svg.innerHTML = html;
  svg.querySelectorAll(".g-node").forEach((el) => {
    el.addEventListener("click", () => {
      const nid = el.dataset.nid;
      const node = nodes.find((x) => x.id === nid);
      const rels = edges.filter((e) => e.source === nid || e.target === nid);
      document.getElementById("kbNodeDetail").innerHTML =
        `<strong>${esc(node.label)}</strong> (degree ${node.degree}): ` +
        rels.map((e) => `${esc(e.source_label)} <code>${esc(e.predicate)}</code> ${esc(e.target_label)} [${esc(e.fact_type)}]`).join(" &bull; ");
    });
  });
}

document.getElementById("kbResetGraph").addEventListener("click", loadGraph);

// 4. ASK QUESTIONS
async function submitQuery(q) {
  const cleaned = String(q || "").trim();
  if (!cleaned) {
    renderAskError("Question required", "Please enter a non-empty natural-language question before executing a query.");
    return;
  }
  if (appState.isQuerying) return;

  const submitBtn = document.querySelector('#askForm button[type="submit"]');
  const evBtn = document.getElementById("askEvidenceBtn");
  const origSubmitText = submitBtn ? submitBtn.textContent : "Execute Query";
  appState.isQuerying = true;
  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.setAttribute("aria-busy", "true");
    submitBtn.textContent = "Querying...";
  }
  if (evBtn) evBtn.disabled = true;

  document.getElementById("askInput").value = cleaned;
  const docId = document.getElementById("askDocScope").value;

  try {
    const { ok, data: ans, error } = await safeFetchJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleaned, doc_id: docId === "all" ? null : docId }),
    });
    if (!ok || !ans || typeof ans.direct_answer !== "string") {
      renderAskError("Query Failed", error);
      return;
    }
    renderAnswerCard(ans);
    await loadOverview();
  } catch (err) {
    renderAskError("Query Failed", err?.message || "Unexpected error while executing query.");
  } finally {
    appState.isQuerying = false;
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.removeAttribute("aria-busy");
      submitBtn.textContent = origSubmitText;
    }
    if (evBtn) evBtn.disabled = false;
  }
}

function renderAnswerCard(ans) {
  document.getElementById("askResultPanel").classList.remove("hidden");
  document.getElementById("askAnswerText").textContent = ans.direct_answer;
  const confLabel = ans.confidence != null ? `${(Number(ans.confidence) * 100).toFixed(0)}% (heuristic)` : "—";
  const reasonPart = ans.abstention_reason ? ` | Reason: ${ans.abstention_reason}` : "";
  const sourcePart = ans.answer_source ? ` | Source: ${ans.answer_source}` : "";
  const typePart = ans.answer_type ? ` | Type: ${ans.answer_type}` : "";
  const uncPart = ans.uncertainty_status && ans.uncertainty_status !== "none" ? ` | Certainty: ${ans.uncertainty_status}` : "";
  document.getElementById("askOriginMeta").textContent =
    `Fact Origin: ${ans.fact_origin}${sourcePart}${typePart} | State: ${ans.answer_state || "—"}${uncPart} | Confidence: ${confLabel}${reasonPart}`;

  const tag = document.getElementById("askStatusTag");
  tag.outerHTML = `<span id="askStatusTag" class="${statusTagClass(ans.status)}">${esc(ans.status)}</span>`;

  const conflictHtml = (ans.conflicts || []).length
    ? ans.conflicts
        .map((c) => `<div class="notice notice-warn mb-sm"><strong>Conflict / Discrepancy Detected:</strong> ${esc(c.description)}</div>`)
        .join("")
    : "";

  const discrepancyHtml = ans.discrepancy_report && ans.discrepancy_report.detected
    ? `<div class="notice notice-warn mb-sm"><strong>Cross-Path Discrepancy:</strong> KG ('${esc(ans.discrepancy_report.path_a_answer)}') vs Evidence ('${esc(ans.discrepancy_report.path_b_answer)}') &mdash; ${esc(ans.discrepancy_report.reason)}</div>`
    : "";

  const evList = document.getElementById("askEvidenceList");
  const factsHtml = (ans.supporting_facts || []).length
    ? ans.supporting_facts
        .map((f) => {
          const fConf = f.confidence != null ? `Conf ${(Number(f.confidence) * 100).toFixed(0)}%` : "Conf —";
          const ocrPart = f.ocr_confidence != null ? ` &middot; OCR ${(Number(f.ocr_confidence) * 100).toFixed(0)}%` : "";
          const secPart = f.section_context ? ` &middot; Sec: ${esc(f.section_context)}` : "";
          return `<div class="ev-card">
            <span class="tag ${f.fact_type === "inferred" ? "tag-inf" : "tag-ok"}">${esc(f.fact_type)}</span>
            <code class="mono">[${esc(f.fact_id)}]</code>
            <strong>(${esc(f.subject)}, ${esc(f.predicate)}, ${esc(f.object)})</strong>
            <div class="muted">Rule: ${esc(f.rule_id)} &middot; ${fConf}${ocrPart}${secPart} &middot; ${esc(f.doc_id)} &middot; ${esc(f.location)} <button class="btn btn-sm btn-secondary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(f.doc_id))},factId:${esc(JSON.stringify(f.fact_id))},segmentId:${esc(JSON.stringify(f.segment_id || ""))},pageNumber:${f.page_number != null ? Number(f.page_number) : "null"}})">Open Exact Source</button></div>
          </div>`;
        })
        .join("")
    : "";

  const passagesHtml = (ans.supporting_passages || []).length
    ? ans.supporting_passages
        .map((p) => {
          const pScore = p.retrieval_score != null ? `Score ${Number(p.retrieval_score).toFixed(2)}` : "";
          const pPage = p.page_number != null ? ` &middot; Page ${esc(String(p.page_number))}` : "";
          const pSec = p.section_title ? ` &middot; Sec: ${esc(p.section_title)}` : "";
          const pOcr = p.ocr_confidence != null ? ` &middot; OCR ${(Number(p.ocr_confidence) * 100).toFixed(0)}%` : "";
          return `<div class="ev-card">
            <span class="tag tag-inf">${esc(p.unit_type || "evidence")}</span>
            <code class="mono">[${esc(p.unit_id)}]</code>
            <strong>${esc(p.text)}</strong>
            <div class="muted">${pScore}${pPage}${pSec}${pOcr} &middot; ${esc(p.doc_id)} &middot; ${esc(p.location || "")} <button class="btn btn-sm btn-secondary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(p.doc_id))},unitId:${esc(JSON.stringify(p.unit_id || ""))},pageNumber:${p.page_number != null ? Number(p.page_number) : "null"},charStart:${p.char_start != null ? Number(p.char_start) : "null"},charEnd:${p.char_end != null ? Number(p.char_end) : "null"}})">Open Exact Source</button></div>
          </div>`;
        })
        .join("")
    : "";

  evList.innerHTML =
    conflictHtml +
    discrepancyHtml +
    (factsHtml || passagesHtml ? factsHtml + passagesHtml : `<div class="muted">No supporting triples or evidence passages found for this query.</div>`);

  const srcList = document.getElementById("askSourceList");
  srcList.innerHTML = (ans.source_sentences || []).length
    ? ans.source_sentences
        .map((s, idx) => `<li>"${esc(s)}" <span class="muted">(${esc((ans.document_locations || [])[idx] || "Document")})</span></li>`)
        .join("")
    : `<li class="muted">No direct source sentence cited.</li>`;

  const steps = ans.reasoning_steps || [];
  document.getElementById("askTraceCount").textContent = steps.length;
  const traceUnitEl = document.getElementById("askTraceUnit");
  if (traceUnitEl) traceUnitEl.textContent = steps.length === 1 ? "step" : "steps";
  document.getElementById("askTraceList").innerHTML = steps
    .map((st) => `<li><strong>[${esc(st.mechanism)}]</strong> ${esc(st.description)}</li>`)
    .join("");
}

function statusTagClass(status) {
  if (status === "Directly supported") return "tag tag-ok";
  if (status === "Inferred" || status === "Multi-hop derived") return "tag tag-inf";
  if (status === "Relevant passage (Tentative)" || status === "Conflicting evidence" || status === "Ambiguous query") return "tag tag-warn";
  return "tag tag-err";
}

document.getElementById("askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = document.getElementById("askInput").value.trim();
  submitQuery(q);
});

document.getElementById("askEvidenceBtn").addEventListener("click", () => {
  submitQuery("What evidence supports this answer?");
});

async function loadSuggestions() {
  const docSel = document.getElementById("askDocScope");
  const docId = docSel ? docSel.value : "all";
  const url = docId && docId !== "all" ? `/api/ask/suggestions?doc_id=${encodeURIComponent(docId)}` : "/api/ask/suggestions";
  const { ok, data } = await safeFetchJson(url);
  if (!ok || !data) return;
  const headingEl = document.getElementById("askPresetsHeading");
  const boxEl = document.getElementById("askPresets");
  if (headingEl) headingEl.textContent = data.heading || "Question Suggestions";
  if (!boxEl) return;
  const items = data.suggestions || [];
  boxEl.dataset.mode = data.mode || "generic";
  boxEl.innerHTML = items
    .map(
      (s) =>
        `<button type="button" class="preset-btn" data-mode="${esc(data.mode || "generic")}" data-q="${esc(s.question)}">${esc(s.label)}</button>`
    )
    .join("");
}

document.getElementById("askDocScope").addEventListener("change", () => {
  loadSuggestions().catch(() => {});
});

document.getElementById("askPresets").addEventListener("click", (e) => {
  const btn = e.target.closest(".preset-btn");
  if (!btn) return;
  if (btn.dataset.mode === "generic") {
    const inp = document.getElementById("askInput");
    inp.value = btn.dataset.q;
    inp.focus();
    return;
  }
  submitQuery(btn.dataset.q);
});

// 5. REASONING EXPLORER
async function loadReasoningExplorer() {
  const { ok, data: d, error } = await safeFetchJson("/api/reasoning/explorer");
  if (!ok || !d) {
    document.getElementById("reDerivationsBody").innerHTML =
      `<tr><td colspan="5" class="muted">Failed to load reasoning explorer: ${esc(error)}</td></tr>`;
    return;
  }
  document.getElementById("reInitCount").textContent = d.initial_fact_count;
  document.getElementById("reInfCount").textContent = d.inferred_fact_count;
  document.getElementById("reRuleCount").textContent = (d.rules || []).length;

  document.getElementById("reRulesList").innerHTML = (d.rules || [])
    .map(
      (r) => `<div class="ev-card">
        <strong>${esc(r.rule_id)} &mdash; ${esc(r.name)}</strong>
        <div class="mono muted">${esc(r.conditions.join(" ∧ "))} &rArr; ${esc(r.conclusion)}</div>
        <div class="muted">${esc(r.explanation)}</div>
      </div>`
    )
    .join("");

  const derivs = d.derivations || [];
  document.getElementById("reDerivationsBody").innerHTML = derivs.length
    ? derivs
        .map((dv) => {
          const premHtml = (dv.premises || [])
            .map((p) => `<div class="mono">[${esc(p.fact_id)}] (${esc(p.subject)}, ${esc(p.predicate)}, ${esc(p.object)})</div>`)
            .join("");
          return `<tr>
            <td class="mono">${esc(dv.fact_id)}</td>
            <td>${premHtml}</td>
            <td class="mono">${esc(dv.rule_id)}</td>
            <td><strong>${esc(dv.conclusion)}</strong><div class="muted">${esc(dv.rule_explanation)}</div></td>
            <td class="muted">${esc(dv.location)}</td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="5" class="muted">No forward-chained derivations materialized for the active Knowledge Base.</td></tr>`;
}

document.getElementById("reRefreshBtn").addEventListener("click", loadReasoningExplorer);

document.getElementById("reTraceForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = document.getElementById("reTraceInput").value.trim();
  const out = document.getElementById("reTraceOutput");
  if (!q) {
    out.innerHTML = `<div class="notice notice-warn">Please enter a question to trace its symbolic proof.</div>`;
    return;
  }
  const btn = e.currentTarget.querySelector('button[type="submit"]');
  if (btn) btn.disabled = true;
  try {
    const { ok, data: ans, error } = await safeFetchJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    if (!ok || !ans || typeof ans.direct_answer !== "string") {
      out.innerHTML = `<div class="notice notice-err">Trace error: ${esc(error)}</div>`;
      return;
    }
    const stepsHtml = (ans.reasoning_steps || [])
      .map((s) => `<li><strong>[${esc(s.mechanism)}]</strong> ${esc(s.description)}</li>`)
      .join("");
    out.innerHTML = `
      <div class="ev-card">
        <div><strong>Conclusion:</strong> ${esc(ans.direct_answer)} ${statusTagHtml(ans.status)}</div>
        <ol class="trace-steps">${stepsHtml}</ol>
      </div>
    `;
  } catch (err) {
    out.innerHTML = `<div class="notice notice-err">Trace error: ${esc(err?.message || "Unexpected error")}</div>`;
  } finally {
    if (btn) btn.disabled = false;
  }
});

// 6. VISUAL ANALYSIS
async function loadVisualStatus() {
  const { ok, data: s } = await safeFetchJson("/api/visual/status");
  if (!ok || !s) return;
  document.getElementById("visArch").textContent = s.architecture;
  document.getElementById("visStatus").innerHTML = statusTagHtml(s.model_status);
  document.getElementById("visDevice").textContent = `${s.device_info.device} (${s.device_info.device_name})`;
  document.getElementById("visThresh").textContent = s.confidence_threshold;
}

function renderVisualPages(pages) {
  const emptyEl = document.getElementById("visEmptyState");
  if (!pages || !pages.length) {
    document.getElementById("visResultsContainer").classList.add("hidden");
    if (emptyEl) emptyEl.classList.remove("hidden");
    return;
  }
  if (emptyEl) emptyEl.classList.add("hidden");
  const p = pages[0];
  document.getElementById("visResultsContainer").classList.remove("hidden");
  document.getElementById("visPageMeta").textContent =
    `${p.doc_id} | Page ${p.page_number} | Device: ${p.device_used} | Total Inference: ${p.total_inference_ms} ms`;

  const imgEl = document.getElementById("visAnnotatedImg");
  if (p.annotated_page_data_url) {
    imgEl.src = p.annotated_page_data_url;
  }

  const regions = p.regions || [];
  document.getElementById("visRegionCount").textContent = regions.length;
  document.getElementById("visRegionCards").innerHTML = regions
    .map((r, idx) => {
      const probs = Object.entries(r.class_probabilities || {})
        .sort((a, b) => b[1] - a[1])
        .map(
          ([cls, val]) => `<div class="prob-bar-wrap">
            <span style="width:125px;">${esc(cls)}</span>
            <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${(val * 100).toFixed(1)}%"></div></div>
            <span class="mono" style="width:42px;text-align:right;">${(val * 100).toFixed(1)}%</span>
          </div>`
        )
        .join("");

      const thumbHtml = r.preview_data_url
        ? `<img class="region-thumb" src="${r.preview_data_url}" alt="Region ${idx + 1}" />`
        : "";
      const clsTag = r.low_confidence_fallback
        ? `<span class="tag tag-warn">${esc(r.predicted_class)} (Fallback)</span>`
        : `<span class="tag tag-inf">${esc(r.predicted_class)}</span>`;

      return `<div class="region-card">
        ${thumbHtml}
        <div style="flex:1;min-width:0;">
          <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <strong>Region ${idx + 1} ${clsTag}</strong>
            <span class="mono muted">${(r.confidence * 100).toFixed(1)}% &middot; ${r.inference_time_ms} ms &middot; ${esc(r.device_used)}</span>
          </div>
          <div class="muted mono">BBox: [${(r.bbox || []).join(", ")}] &middot; Top Raw: ${esc(r.raw_top_class)}</div>
          ${probs}
        </div>
      </div>`;
    })
    .join("");
}

document.getElementById("visClassifyForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = document.getElementById("visFileInput").files[0];
  const notice = document.getElementById("visNotice");
  if (!f) {
    notice.className = "notice notice-err";
    notice.textContent = "Please choose a PNG, JPG, or PDF file before running visual classification.";
    notice.classList.remove("hidden");
    return;
  }
  const submitBtn = e.currentTarget.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = true;
  notice.className = "notice notice-warn";
  notice.textContent = "Running OpenCV region segmentation and ResNet-18 visual inference...";
  notice.classList.remove("hidden");

  try {
    const form = new FormData();
    form.append("file", f);
    form.append("segment_regions", document.getElementById("visSegmentCheck").checked ? "true" : "false");

    const { ok, data, error } = await safeFetchJson("/api/visual/classify", {
      method: "POST",
      body: form,
      timeoutMs: 180000,
    });
    if (ok && data) {
      notice.className = "notice notice-ok";
      notice.textContent = `Classified '${data.filename}' on ${data.device_used} (${data.device_name}).`;
      renderVisualPages(data.pages);
      await loadOverview();
    } else {
      notice.className = "notice notice-err";
      notice.textContent = `Visual classification error: ${error}`;
    }
  } catch (err) {
    notice.className = "notice notice-err";
    notice.textContent = `Visual classification error: ${err?.message || "Unexpected error"}`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
});

document.getElementById("visFromIngestedBtn").addEventListener("click", async () => {
  const btn = document.getElementById("visFromIngestedBtn");
  const notice = document.getElementById("visNotice");
  btn.disabled = true;
  try {
    const { ok, data, error } = await safeFetchJson("/api/visual/results");
    if (!ok || !data) {
      notice.className = "notice notice-err";
      notice.textContent = `Failed to load stored visual analysis: ${error}`;
      notice.classList.remove("hidden");
      return;
    }
    const docs = data.documents_with_visual_analysis || [];
    if (!docs.length) {
      notice.className = "notice notice-warn";
      notice.textContent = "No ingested PDF or image documents currently have visual analysis stored. Upload an image/PDF or load the Scanned Sample from Overview.";
      notice.classList.remove("hidden");
      return;
    }
    notice.className = "notice notice-ok";
    notice.textContent = `Loaded stored visual analysis for '${docs[0].filename}'.`;
    notice.classList.remove("hidden");
    renderVisualPages(docs[0].pages);
  } finally {
    btn.disabled = false;
  }
});

// 7. EVALUATION
function renderExperimentB(expB) {
  if (!expB || !expB.available) {
    document.getElementById("evExpBBody").innerHTML = `<div class="muted">${esc(expB?.message || "Unavailable")}</div>`;
    return;
  }
  const tm = expB.test_metrics;
  const cfg = expB.config;
  document.getElementById("evExpBBody").innerHTML = `
    <div><strong>Test Accuracy:</strong> ${(tm.accuracy * 100).toFixed(1)}% (${tm.total_samples} held-out crops)</div>
    <div><strong>Macro P / R / F1:</strong> ${tm.macro_precision.toFixed(3)} / ${tm.macro_recall.toFixed(3)} / ${tm.macro_f1.toFixed(3)}</div>
    <div><strong>Single-Image Latency:</strong> <span class="mono">${expB.single_image_inference_ms} ms</span> (${esc(cfg.device_trained.device)})</div>
    <div class="muted">Dataset: ${esc(cfg.dataset)}</div>
  `;

  document.getElementById("evClassBody").innerHTML = Object.entries(tm.per_class || {})
    .map(
      ([cls, st]) => `<tr>
        <td><strong>${esc(cls)}</strong></td>
        <td class="mono">${st.precision.toFixed(3)}</td>
        <td class="mono">${st.recall.toFixed(3)}</td>
        <td class="mono">${st.f1.toFixed(3)}</td>
        <td class="mono">${st.support}</td>
      </tr>`
    )
    .join("");

  const labels = tm.class_labels || [];
  const cm = tm.confusion_matrix || [];
  if (labels.length && cm.length) {
    const hdr = `<tr><th>True \\ Pred</th>${labels.map((l) => `<th>${esc(l.split("/")[0].trim())}</th>`).join("")}</tr>`;
    const rows = cm
      .map(
        (row, idx) => `<tr><th>${esc(labels[idx].split("/")[0].trim())}</th>${row.map((v, c) => `<td class="mono${idx === c ? " matrix-diag" : ""}">${v}</td>`).join("")}</tr>`
      )
      .join("");
    document.getElementById("evConfusionBox").innerHTML = `<table class="clean-table"><thead>${hdr}</thead><tbody>${rows}</tbody></table>`;
  }
}

async function loadExperimentBOnly() {
  const { ok, data: expB, error } = await safeFetchJson("/api/visual/evaluation");
  if (!ok) {
    renderExperimentB({ available: false, message: error });
    return;
  }
  renderExperimentB(expB);
}

document.getElementById("evRunBtn").addEventListener("click", async () => {
  if (appState.isEvaluating) return;
  const btn = document.getElementById("evRunBtn");
  appState.isEvaluating = true;
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  btn.textContent = "Running Experiments...";
  try {
    const { ok, data, error } = await safeFetchJson("/api/evaluate", {
      method: "POST",
      timeoutMs: 180000,
    });
    if (!ok || !data) {
      document.getElementById("evExpABody").innerHTML = `<div class="notice notice-err">Evaluation failed: ${esc(error)}</div>`;
      return;
    }
    appState.evalLoaded = true;

    const exps = data.experiments || {};
    const expA = exps.experiment_a_baseline;
    if (expA) {
      const m = expA.metrics;
      document.getElementById("evExpABody").innerHTML = `
        <div><strong>QA Accuracy:</strong> ${(m.overall_accuracy * 100).toFixed(1)}% (${m.correct_answers}/${m.total_questions})</div>
        <div><strong>Extraction F1:</strong> ${m.extraction_f1.toFixed(3)} (P=${m.extraction_precision.toFixed(2)}, R=${m.extraction_recall.toFixed(2)})</div>
        <div><strong>Multi-Hop / Abstention:</strong> ${(m.multihop_accuracy * 100).toFixed(1)}% / ${(m.abstention_accuracy * 100).toFixed(1)}%</div>
        <div class="muted">Processing time: ${expA.processing_ms} ms</div>
      `;
    }

    renderExperimentB(exps.experiment_b_resnet18);

    const expC = exps.experiment_c_integrated;
    if (expC) {
      const sc = expC.scanned_document_benchmark || {};
      const scm = sc.integrated_metrics || {};
      document.getElementById("evExpCBody").innerHTML = `
        <div><strong>Text Doc QA:</strong> ${((expC.text_document_metrics?.overall_accuracy || 0) * 100).toFixed(1)}% (${expC.text_processing_ms} ms)</div>
        <div><strong>Scanned Image (Baseline No OCR):</strong> ${sc.baseline_without_ocr_success ? "OK" : "0 facts (Failed)"}</div>
        <div><strong>Scanned Image (ResNet-18 + OCR):</strong> ${((scm.overall_accuracy || 0) * 100).toFixed(1)}% QA (${sc.integrated_processing_ms || 0} ms)</div>
        <div class="muted">${esc(expC.interpretation)}</div>
      `;
    }

    document.getElementById("evQaBody").innerHTML = (data.results || [])
      .map(
        (r) => `<tr>
          <td class="mono">${esc(r.id)}</td>
          <td>${esc(r.category)}</td>
          <td>${esc(r.question)}</td>
          <td>${esc(r.expected_answer)}</td>
          <td>${esc(r.actual_answer)}</td>
          <td>${esc(r.actual_status)}</td>
          <td><span class="tag ${r.correct ? "tag-ok" : "tag-err"}">${r.correct ? "PASS" : "FAIL"}</span></td>
        </tr>`
      )
      .join("");
  } catch (err) {
    document.getElementById("evExpABody").innerHTML = `<div class="notice notice-err">Evaluation error: ${esc(err?.message || "Unexpected error")}</div>`;
  } finally {
    appState.isEvaluating = false;
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    btn.textContent = "Run Full Experiments (A, B, C)";
  }
});

// 8. SYSTEM INFORMATION
async function loadSystemInfo() {
  const { ok, data: d, error } = await safeFetchJson("/api/system-info");
  if (!ok || !d) {
    document.getElementById("sysEnvBody").innerHTML =
      `<tr><td colspan="2"><div class="notice notice-err">Failed to load system info: ${esc(error)}</div></td></tr>`;
    return;
  }
  appState.systemLoaded = true;

  const dev = d.device_info;
  const rs = d.resnet_status;
  document.getElementById("sysEnvBody").innerHTML = `
    <tr><th>PyTorch Version</th><td class="mono">${esc(dev.torch_version)}</td></tr>
    <tr><th>Active Device</th><td class="mono">${esc(dev.device)} (${esc(dev.device_name)})</td></tr>
    <tr><th>CUDA Available</th><td>${dev.cuda_available ? "Yes" : "No (CPU fallback active)"}</td></tr>
    <tr><th>ResNet-18 Status</th><td>${statusTagHtml(rs.model_status)}</td></tr>
    <tr><th>Pretrained Backbone</th><td>${esc(rs.pretrained_source)}</td></tr>
    <tr><th>OCR Engine</th><td>${esc(d.ocr_engine)} (Available: ${d.ocr_available})</td></tr>
    <tr><th>NLP / RAG / LLM Used</th><td><span class="tag tag-ok">False (Strictly Prohibited)</span></td></tr>
  `;

  const dm = d.dataset_manifest;
  document.getElementById("sysDataBody").innerHTML = dm
    ? `
      <tr><th>Source Dataset</th><td>${esc(dm.source_dataset)}</td></tr>
      <tr><th>License</th><td class="mono">${esc(dm.license)}</td></tr>
      <tr><th>Split Sizes</th><td>Train: ${dm.splits.train.total_crops} &middot; Val: ${dm.splits.val.total_crops} &middot; Test: ${dm.splits.test.total_crops}</td></tr>
      <tr><th>Leakage Check</th><td>${dm.leakage_check.leak_free ? '<span class="tag tag-ok">Leak-Free (0 doc overlap)</span>' : "Overlap detected"}</td></tr>
    `
    : `<tr><td colspan="2" class="muted">Dataset manifest not present on disk.</td></tr>`;

  const tr = d.transparency;
  const tplList = tr.question_templates || [];
  const ruleList = tr.extraction_rules || [];
  const tplTitle = document.getElementById("sysTemplatesTitle");
  const ruleTitle = document.getElementById("sysRulesTitle");
  if (tplTitle) tplTitle.textContent = `Supported Question Templates (${tplList.length} Deterministic Patterns)`;
  if (ruleTitle) ruleTitle.textContent = `Rule-Based Extraction Grammar (${ruleList.length} Rules)`;

  document.getElementById("sysTemplatesBody").innerHTML = tplList
    .map((t) => `<tr><td class="mono">${esc(t.type)}</td><td>${esc(t.pattern)}</td><td class="mono">${esc(t.goal)}</td></tr>`)
    .join("");

  document.getElementById("sysRulesBody").innerHTML = ruleList
    .map((r) => `<tr><td class="mono">${esc(r.rule_id)}</td><td class="mono">${esc(r.predicate)}</td><td>${esc(r.description)}</td><td>${esc(r.example)}</td></tr>`)
    .join("");

  document.getElementById("sysLimitsList").innerHTML = (tr.extraction_limitations || [])
    .map((l) => `<li>${esc(l)}</li>`)
    .join("");
}

// 9. 3D KNOWLEDGE GRAPH EXPLORER & CLICK-TO-SOURCE DOCUMENT VIEWER
const explorer3dState = {
  instance: null,
  graph: null,
  crossDoc: null,
  integrity: null,
  listMode: false,
  activeTab: "selection",
  sourceState: null,
};

function setX3dNotice(msg, kind = "ok") {
  const el = document.getElementById("x3dStatusNotice");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.className = `notice notice-${kind} mb-sm`;
  el.textContent = msg;
}

function switchX3dTab(tabName) {
  explorer3dState.activeTab = tabName;
  document.querySelectorAll("[data-x3d-tab]").forEach((b) => b.classList.toggle("active", b.dataset.x3dTab === tabName));
  document.getElementById("x3dInspectorSelection").classList.toggle("hidden", tabName !== "selection");
  document.getElementById("x3dInspectorCrossDoc").classList.toggle("hidden", tabName !== "crossdoc");
  document.getElementById("x3dInspectorIntegrity").classList.toggle("hidden", tabName !== "integrity");
  document.getElementById("x3dInspectorMatches").classList.toggle("hidden", tabName !== "matches");
}

document.querySelectorAll("[data-x3d-tab]").forEach((btn) => {
  btn.addEventListener("click", () => switchX3dTab(btn.dataset.x3dTab));
});

function ensureExplorer3DInstance() {
  if (explorer3dState.instance) return explorer3dState.instance;
  const container = document.getElementById("x3dViewport");
  if (!container || typeof KGExplorer3D === "undefined") return null;
  const inst = new KGExplorer3D(container, {
    onSelectNode: (node) => inspectEntity3D(node.entity_id || node.id),
    onSelectEdge: (edge) => inspectEdge3D(edge),
    onSelectDoc: (docId) => openSourceDocument({ docId }),
    onHover: (picked, cx, cy) => {
      const tip = document.getElementById("x3dTooltip");
      const wrap = document.getElementById("x3dViewportWrap");
      if (!tip || !wrap) return;
      if (!picked.node && !picked.edge) {
        tip.classList.add("hidden");
        return;
      }
      const r = wrap.getBoundingClientRect();
      tip.style.left = `${Math.min(Math.max(8, cx - r.left + 12), Math.max(20, r.width - 260))}px`;
      tip.style.top = `${Math.min(Math.max(8, cy - r.top + 12), Math.max(20, r.height - 80))}px`;
      if (picked.node) {
        tip.innerHTML = picked.node.isDocNode
          ? `<strong>Document:</strong> ${esc(picked.node.label)}<br><span class="muted">Click to open document viewer</span>`
          : `<strong>${esc(picked.node.label)}</strong> <span class="mono">(${esc(picked.node.entity_type)})</span><br><span class="muted">${picked.node.doc_count || 1} doc(s) &middot; deg ${picked.node.degree || 0} &middot; Click for sources</span>`;
      } else if (picked.edge) {
        tip.innerHTML = `<strong>(${esc(picked.edge.source_label)}, ${esc(picked.edge.predicate)}, ${esc(picked.edge.target_label)})</strong><br><span class="muted">${esc(picked.edge.doc_id || "Multiple docs")} &middot; Click to open source</span>`;
      }
      tip.classList.remove("hidden");
    },
  });
  explorer3dState.instance = inst;
  if (!inst.hasWebGL) {
    explorer3dState.listMode = true;
    setX3dNotice("WebGL 3D context unavailable in this browser; displaying interactive 2D/Card Cross-Document Explorer.", "warn");
  }
  return inst;
}

function updateX3dViewMode() {
  const wrap = document.getElementById("x3dViewportWrap");
  const fb = document.getElementById("x3dListFallback");
  const btn = document.getElementById("x3dViewModeBtn");
  const isList = explorer3dState.listMode || !(explorer3dState.instance && explorer3dState.instance.hasWebGL);
  if (wrap) wrap.classList.toggle("hidden", isList);
  if (fb) fb.classList.toggle("hidden", !isList);
  if (btn) btn.textContent = isList ? "3D WebGL Mode" : "2D / Card Mode";
  if (!isList && explorer3dState.instance) {
    setTimeout(() => explorer3dState.instance.resize(), 40);
  }
}

function renderX3dFallbackCards(graph) {
  const fb = document.getElementById("x3dListFallback");
  if (!fb) return;
  const nodes = graph.nodes || [];
  const edges = graph.edges || [];
  if (!nodes.length) {
    fb.innerHTML = `<div class="muted">No entities match the current filter.</div>`;
    return;
  }
  fb.innerHTML = nodes
    .map((n) => {
      const nEdges = edges.filter((e) => e.source === n.id || e.target === n.id).slice(0, 6);
      const badge = n.is_cross_doc ? `<span class="tag tag-ok">${n.doc_count} docs</span>` : `<span class="tag tag-neutral">${esc(n.entity_type)}</span>`;
      const relHtml = nEdges
        .map((e) => `<div><code>${esc(e.source_label)}</code> --[${esc(e.predicate)}]--> <code>${esc(e.target_label)}</code> <button class="btn btn-sm btn-secondary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(e.doc_id))},factId:${esc(JSON.stringify(e.id))},segmentId:${esc(JSON.stringify(e.segment_id || ""))},pageNumber:${e.page_number != null ? Number(e.page_number) : "null"}})">Source</button></div>`)
        .join("");
      return `<div class="x3d-card">
        <div class="x3d-card-head">
          <div><strong>${esc(n.label)}</strong> <span class="mono muted">${esc(n.entity_id || "")}</span> ${badge}</div>
          <button class="btn btn-sm btn-primary" type="button" onclick="inspectEntity3D(${esc(JSON.stringify(n.entity_id || n.id))})">Inspect Sources</button>
        </div>
        ${relHtml || `<div class="muted">No visible filtered edges.</div>`}
      </div>`;
    })
    .join("");
}

async function loadExplorer3D() {
  const docId = document.getElementById("x3dDocFilter")?.value || "all";
  const entityType = document.getElementById("x3dTypeFilter")?.value || "all";
  const rel = document.getElementById("x3dRelFilter")?.value || "all";
  const search = document.getElementById("x3dSearchInput")?.value.trim() || "";
  const maxNodes = document.getElementById("x3dNodeLimit")?.value || "120";
  const showDocs = !!document.getElementById("x3dShowDocsCheck")?.checked;
  const showLabels = !!document.getElementById("x3dShowLabelsCheck")?.checked;

  const params = new URLSearchParams();
  if (docId !== "all") params.set("doc_id", docId);
  if (entityType !== "all") params.set("entity_type", entityType);
  if (rel !== "all") params.set("predicate", rel);
  if (search) params.set("search", search);
  params.set("max_nodes", maxNodes);

  const [gRes, cRes, iRes] = await Promise.all([
    safeFetchJson(`/api/kg/unified?${params.toString()}`),
    safeFetchJson("/api/kg/cross-document"),
    safeFetchJson("/api/kg/integrity"),
  ]);

  if (!gRes.ok || !gRes.data) {
    setX3dNotice(`Failed to load unified graph: ${gRes.error}`, "err");
    return;
  }
  const graph = gRes.data;
  explorer3dState.graph = graph;
  explorer3dState.crossDoc = cRes.ok ? cRes.data : null;
  explorer3dState.integrity = iRes.ok ? iRes.data : null;

  // Populate metrics
  const st = graph.stats || {};
  document.getElementById("x3dTotalNodes").textContent = st.total_nodes ?? 0;
  document.getElementById("x3dVisibleFoot").textContent = `${st.visible_nodes ?? 0} visible${st.truncated ? " (capped)" : ""}`;
  document.getElementById("x3dCrossDocCount").textContent = st.cross_doc_entities ?? 0;
  document.getElementById("x3dCompCount").textContent = st.component_count ?? 0;
  document.getElementById("x3dEdgeFoot").textContent = `${st.visible_edges ?? 0} / ${st.total_edges ?? 0} edges`;
  const integOk = explorer3dState.integrity ? explorer3dState.integrity.integrity_passed : true;
  document.getElementById("x3dIntegrityBadge").innerHTML = integOk
    ? `<span class="tag tag-ok">Verified Clean</span>`
    : `<span class="tag tag-warn">Issues (${explorer3dState.integrity.structural_error_count})</span>`;
  document.getElementById("x3dUncertainFoot").textContent = `${st.pending_matches ?? 0} uncertain matches`;

  // Sync filters & datalist
  const docSel = document.getElementById("x3dDocFilter");
  const curDoc = docSel.value;
  docSel.innerHTML = `<option value="all">All Documents (${(graph.documents || []).length})</option>` +
    (graph.documents || []).map((d) => `<option value="${esc(d.doc_id)}" ${d.doc_id === curDoc ? "selected" : ""}>${esc(d.filename)} (${d.entity_count} entities)</option>`).join("");

  const predSet = [...new Set((graph.edges || []).map((e) => e.predicate))].sort();
  const relSel = document.getElementById("x3dRelFilter");
  const curRel = relSel.value;
  if (predSet.length || curRel === "all") {
    relSel.innerHTML = `<option value="all">All Relationships</option>` +
      predSet.map((p) => `<option value="${esc(p)}" ${p === curRel ? "selected" : ""}>${esc(p)}</option>`).join("");
  }

  const dl = document.getElementById("x3dEntityDatalist");
  if (dl) {
    dl.innerHTML = (graph.nodes || []).map((n) => `<option value="${esc(n.label)}"></option>`).join("");
  }

  const inst = ensureExplorer3DInstance();
  if (inst && inst.hasWebGL) {
    inst.setData(graph, { showDocNodes: showDocs, showLabels });
    if (graph.matched_node_ids && graph.matched_node_ids.length) {
      inst.setHighlights(graph.matched_node_ids, []);
      inst.focusNode(graph.matched_node_ids[0]);
      inspectEntity3D(graph.matched_node_ids[0]);
    }
  }
  renderX3dFallbackCards(graph);
  updateX3dViewMode();
  renderX3dCrossDocTab(explorer3dState.crossDoc);
  renderX3dIntegrityTab(explorer3dState.integrity);
  renderX3dMatchesTab(graph.possible_matches || []);
}

async function inspectEntity3D(entityRef) {
  switchX3dTab("selection");
  const box = document.getElementById("x3dInspectorSelection");
  box.innerHTML = `<div class="muted">Loading entity provenance...</div>`;
  const { ok, data, error } = await safeFetchJson(`/api/kg/entity/${encodeURIComponent(entityRef)}`);
  if (!ok || !data) {
    box.innerHTML = `<div class="notice notice-err">Could not inspect entity: ${esc(error)}</div>`;
    return;
  }
  const ent = data.entity;
  const docsHtml = (data.documents || [])
    .map((d) => `<div class="x3d-card-head">
      <div><strong>${esc(d.filename)}</strong> <span class="muted">(${d.fact_count} fact links &middot; ${d.evidence_count} evidence)</span></div>
      <button class="btn btn-sm btn-primary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(d.doc_id))}})">Open Document</button>
    </div>`)
    .join("");

  const rels = [...(data.relationships?.outgoing || []), ...(data.relationships?.incoming || [])];
  const relHtml = rels.length
    ? rels.map((r) => `<div class="ev-card">
        <div><strong>${esc(r.subject)}</strong> <code class="mono">${esc(r.predicate)}</code> <strong>${esc(r.object)}</strong> ${r.original_predicate && r.original_predicate !== r.predicate ? `<span class="muted">(orig: "${esc(r.original_predicate)}")</span>` : ""}</div>
        <div class="muted">Fact ${esc(r.fact_id)} &middot; ${esc(r.doc_id)} &middot; <button class="btn btn-sm btn-secondary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(r.doc_id))},factId:${esc(JSON.stringify(r.fact_id))}})">Open Source</button></div>
      </div>`).join("")
    : `<div class="muted">No relationships recorded.</div>`;

  const evHtml = (data.supporting_evidence || []).slice(0, 20)
    .map((ev) => `<div class="ev-card">
        <div class="x3d-card-head">
          <span class="tag tag-neutral">${esc(ev.filename)} &middot; ${esc(ev.location || "")}</span>
          <button class="btn btn-sm btn-primary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(ev.doc_id))},factId:${esc(JSON.stringify(ev.fact_id || ""))},segmentId:${esc(JSON.stringify(ev.segment_id || ""))},unitId:${esc(JSON.stringify(ev.evidence_unit_id || ""))},pageNumber:${ev.page_number != null ? Number(ev.page_number) : "null"},charStart:${ev.char_start != null ? Number(ev.char_start) : "null"},charEnd:${ev.char_end != null ? Number(ev.char_end) : "null"}})">Open Exact Source</button>
        </div>
        <div>"${esc(ev.source_sentence)}"</div>
      </div>`).join("");

  box.innerHTML = `
    <div class="x3d-card">
      <div class="x3d-card-head">
        <strong>${esc(ent.label)}</strong>
        <span class="tag ${ent.is_cross_doc ? "tag-ok" : "tag-neutral"}">${esc(ent.entity_id || "")} &middot; ${esc(ent.entity_type)}</span>
      </div>
      <div class="muted">Status: ${esc(ent.resolution_status)} &middot; Aliases: ${ent.aliases.length ? esc(ent.aliases.join(", ")) : "None"}</div>
    </div>
    <div class="x3d-card"><strong>Mentioning Documents (${(data.documents || []).length})</strong>${docsHtml || '<div class="muted">None</div>'}</div>
    <div class="x3d-card"><strong>Connected Relationships (${rels.length})</strong>${relHtml}</div>
    <div class="x3d-card"><strong>Supporting Source Passages (${(data.supporting_evidence || []).length})</strong>${evHtml || '<div class="muted">None</div>'}</div>
  `;
}

function inspectEdge3D(edge) {
  switchX3dTab("selection");
  const box = document.getElementById("x3dInspectorSelection");
  if (edge._kind === "possible_match" && edge._match) {
    const m = edge._match;
    box.innerHTML = `<div class="x3d-card">
      <strong>Uncertain Candidate Entity Match (Not Merged)</strong>
      <div><code>${esc(m.entity_a_label)}</code> &harr; <code>${esc(m.entity_b_label)}</code></div>
      <div class="muted">Similarity: ${(m.similarity * 100).toFixed(1)}% &middot; Reason: ${esc(m.reason)}</div>
      <div class="actions mt-md">
        <button class="btn btn-sm btn-primary" type="button" onclick="resolveEntityMatch(${esc(JSON.stringify(m.match_id))}, 'confirm')">Confirm Merge</button>
        <button class="btn btn-sm btn-secondary" type="button" onclick="resolveEntityMatch(${esc(JSON.stringify(m.match_id))}, 'reject')">Keep Separate</button>
      </div>
    </div>`;
    return;
  }

  const sources = edge.supporting_sources && edge.supporting_sources.length
    ? edge.supporting_sources
    : [{ doc_id: edge.doc_id, filename: edge.doc_id, page_number: edge.page_number, char_start: edge.char_start, char_end: edge.char_end, segment_id: edge.segment_id, evidence_unit_id: edge.evidence_unit_id, location: edge.location, source_sentence: edge.source_sentence }];

  const srcHtml = sources
    .map((s) => `<div class="ev-card">
      <div class="x3d-card-head">
        <span class="tag tag-ok">${esc(s.filename || s.doc_id)} &middot; ${esc(s.location || "")}</span>
        <button class="btn btn-sm btn-primary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(s.doc_id))},factId:${esc(JSON.stringify(edge.id))},segmentId:${esc(JSON.stringify(s.segment_id || ""))},unitId:${esc(JSON.stringify(s.evidence_unit_id || ""))},pageNumber:${s.page_number != null ? Number(s.page_number) : "null"},charStart:${s.char_start != null ? Number(s.char_start) : "null"},charEnd:${s.char_end != null ? Number(s.char_end) : "null"}})">Open Source Location</button>
      </div>
      <div>"${esc(s.source_sentence || edge.source_sentence)}"</div>
    </div>`)
    .join("");

  box.innerHTML = `
    <div class="x3d-card">
      <div class="x3d-card-head">
        <strong>Relationship [${esc(edge.id)}]</strong>
        <span class="tag ${edge.has_conflict ? "tag-err" : (edge.fact_type === "inferred" ? "tag-inf" : "tag-ok")}">${esc(edge.fact_type)} &middot; ${esc(edge.polarity || "positive")}</span>
      </div>
      <div><strong>${esc(edge.source_label)}</strong> &mdash;[<code class="mono">${esc(edge.predicate)}</code>]&rarr; <strong>${esc(edge.target_label)}</strong></div>
      <div class="muted">Original wording: "${esc(edge.original_predicate || edge.predicate)}" &middot; Rule: ${esc(edge.rule_id)} &middot; Conf: ${((edge.confidence || 0) * 100).toFixed(0)}%</div>
    </div>
    <div class="x3d-card"><strong>Supporting Evidence &amp; Source Documents (${sources.length})</strong>${srcHtml}</div>
  `;
}

function renderX3dCrossDocTab(cd) {
  const el = document.getElementById("x3dInspectorCrossDoc");
  if (!el) return;
  if (!cd) {
    el.innerHTML = `<div class="muted">Cross-document metrics unavailable.</div>`;
    return;
  }
  const commonHtml = (cd.common_entities || []).slice(0, 20)
    .map((e) => `<div class="x3d-card-head"><span><strong>${esc(e.label)}</strong> (${e.doc_count} docs)</span><button class="btn btn-sm btn-secondary" type="button" onclick="focusEntity3D(${esc(JSON.stringify(e.id))})">Focus</button></div>`)
    .join("");
  const chainHtml = (cd.cross_doc_chains || []).slice(0, 12)
    .map((c) => `<div class="ev-card"><div><strong>Bridge:</strong> ${esc(c.bridge_entity)}</div><div class="muted">${esc(c.edge_a.triple)} [${esc(c.edge_a.doc_ids.join(", "))}]</div><div class="muted">${esc(c.edge_b.triple)} [${esc(c.edge_b.doc_ids.join(", "))}]</div></div>`)
    .join("");
  el.innerHTML = `
    <div class="x3d-card"><strong>Shared Bridge Entities (${(cd.common_entities || []).length})</strong>${commonHtml || '<div class="muted">Upload 2+ documents sharing entities to discover cross-document bridges.</div>'}</div>
    <div class="x3d-card"><strong>Cross-Document Inference Chains (${(cd.cross_doc_chains || []).length})</strong>${chainHtml || '<div class="muted">None detected yet.</div>'}</div>
    <div class="x3d-card"><strong>Disconnected Documents (${(cd.disconnected_documents || []).length})</strong><div class="muted">${cd.disconnected_documents.length ? esc(cd.disconnected_documents.join(", ")) : "None (or single document)."}</div></div>
  `;
}

function renderX3dIntegrityTab(integ) {
  const el = document.getElementById("x3dInspectorIntegrity");
  if (!el) return;
  if (!integ) {
    el.innerHTML = `<div class="muted">Integrity report unavailable.</div>`;
    return;
  }
  const rows = Object.entries(integ.checks || {})
    .map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${v.count ?? 0}</td></tr>`)
    .join("");
  el.innerHTML = `
    <div class="x3d-card">
      <div class="x3d-card-head"><strong>Graph Integrity Audit</strong><span class="tag ${integ.integrity_passed ? "tag-ok" : "tag-warn"}">${integ.integrity_passed ? "PASS (0 structural errors)" : `${integ.structural_error_count} error(s)`}</span></div>
      <div class="muted">Entities: ${integ.total_entities} &middot; Relationships: ${integ.total_relationships}</div>
    </div>
    <div class="table-scroll sm"><table class="clean-table"><thead><tr><th>Validation Check</th><th>Count</th></tr></thead><tbody>${rows}</tbody></table></div>
  `;
}

function renderX3dMatchesTab(matches) {
  const el = document.getElementById("x3dInspectorMatches");
  if (!el) return;
  if (!matches || !matches.length) {
    el.innerHTML = `<div class="muted">No uncertain candidate entity matches detected.</div>`;
    return;
  }
  el.innerHTML = matches
    .map((m) => `<div class="x3d-card">
      <div class="x3d-card-head">
        <strong>${esc(m.entity_a_label)} &harr; ${esc(m.entity_b_label)}</strong>
        <span class="tag ${m.status === "confirmed" ? "tag-ok" : (m.status === "rejected" ? "tag-err" : "tag-warn")}">${esc(m.status)}</span>
      </div>
      <div class="muted">Similarity: ${((m.similarity || 0) * 100).toFixed(1)}% &middot; ${esc(m.reason)}</div>
      ${m.status === "pending" ? `<div class="actions mt-md"><button class="btn btn-sm btn-primary" type="button" onclick="resolveEntityMatch(${esc(JSON.stringify(m.match_id))}, 'confirm')">Confirm Merge</button><button class="btn btn-sm btn-secondary" type="button" onclick="resolveEntityMatch(${esc(JSON.stringify(m.match_id))}, 'reject')">Keep Separate</button></div>` : ""}
    </div>`)
    .join("");
}

window.focusEntity3D = function (entityKey) {
  if (explorer3dState.instance && explorer3dState.instance.hasWebGL) {
    explorer3dState.instance.focusNode(entityKey);
  }
  inspectEntity3D(entityKey);
};

window.resolveEntityMatch = async function (matchId, action) {
  const endpoint = action === "confirm" ? "/api/kg/entity-match/confirm" : "/api/kg/entity-match/reject";
  const { ok, error } = await safeFetchJson(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ match_id: matchId }),
  });
  if (!ok) {
    setX3dNotice(`Match action failed: ${error}`, "err");
    return;
  }
  setX3dNotice(action === "confirm" ? "Confirmed entity merge and updated Knowledge Graph provenance." : "Marked entities as distinct.", "ok");
  await refreshCore();
  await loadExplorer3D();
};

async function runX3dPathHighlight() {
  const src = document.getElementById("x3dPathSrc").value.trim();
  const tgt = document.getElementById("x3dPathTgt").value.trim();
  const depth = document.getElementById("x3dPathDepth").value || "4";
  if (!src) {
    setX3dNotice("Enter a Source entity to explore BFS paths.", "warn");
    return;
  }
  const params = new URLSearchParams({ source: src, max_depth: depth });
  if (tgt) params.set("target", tgt);
  const { ok, data, error } = await safeFetchJson(`/api/kg/path?${params.toString()}`);
  if (!ok || !data) {
    setX3dNotice(`BFS path query failed: ${error}`, "err");
    return;
  }
  setX3dNotice(data.message, data.success ? "ok" : "warn");
  if (explorer3dState.instance && explorer3dState.instance.hasWebGL) {
    explorer3dState.instance.setHighlights(data.highlighted_node_ids || [], data.highlighted_edge_ids || []);
    if (data.highlighted_node_ids && data.highlighted_node_ids.length) {
      explorer3dState.instance.focusNode(data.highlighted_node_ids[0]);
    }
  }
  switchX3dTab("selection");
  const box = document.getElementById("x3dInspectorSelection");
  const primary = (data.paths && data.paths[0]) || data.traversed_edges || [];
  const hopsHtml = primary
    .map((h, i) => `<div class="ev-card">
      <div><strong>Hop ${i + 1}:</strong> ${esc(h.from_label || h.subject)} <code class="mono">${esc(h.predicate)}</code> ${esc(h.to_label || h.object)}</div>
      <div class="muted">${esc(h.doc_id)} &middot; ${esc(h.location || "")} <button class="btn btn-sm btn-primary" type="button" onclick="openSourceDocument({docId:${esc(JSON.stringify(h.doc_id))},factId:${esc(JSON.stringify(h.fact_id))},segmentId:${esc(JSON.stringify(h.segment_id || ""))},pageNumber:${h.page_number != null ? Number(h.page_number) : "null"},charStart:${h.char_start != null ? Number(h.char_start) : "null"},charEnd:${h.char_end != null ? Number(h.char_end) : "null"}})">Open Hop Source</button></div>
      <div class="muted">"${esc(h.source_sentence || "")}"</div>
    </div>`)
    .join("");
  box.innerHTML = `<div class="x3d-card"><strong>BFS Path Result</strong><div class="muted">${esc(data.message)}</div></div>` + (hopsHtml || `<div class="muted">No traversed hops found.</div>`);
}

// Event listeners for 3D Explorer
document.getElementById("x3dSearchBtn")?.addEventListener("click", loadExplorer3D);
document.getElementById("x3dRefreshBtn")?.addEventListener("click", loadExplorer3D);
document.getElementById("x3dDocFilter")?.addEventListener("change", loadExplorer3D);
document.getElementById("x3dTypeFilter")?.addEventListener("change", loadExplorer3D);
document.getElementById("x3dRelFilter")?.addEventListener("change", loadExplorer3D);
document.getElementById("x3dNodeLimit")?.addEventListener("change", loadExplorer3D);
document.getElementById("x3dShowDocsCheck")?.addEventListener("change", loadExplorer3D);
document.getElementById("x3dShowLabelsCheck")?.addEventListener("change", (e) => {
  if (explorer3dState.instance) explorer3dState.instance.toggleLabels(e.target.checked);
});
document.getElementById("x3dResetCamBtn")?.addEventListener("click", () => {
  if (explorer3dState.instance) explorer3dState.instance.resetCamera();
});
document.getElementById("x3dZoomInBtn")?.addEventListener("click", () => {
  if (explorer3dState.instance) explorer3dState.instance.zoomBy(0.82);
});
document.getElementById("x3dZoomOutBtn")?.addEventListener("click", () => {
  if (explorer3dState.instance) explorer3dState.instance.zoomBy(1.22);
});
document.getElementById("x3dPhysicsBtn")?.addEventListener("click", (e) => {
  if (!explorer3dState.instance) return;
  const paused = explorer3dState.instance.togglePhysics();
  e.target.textContent = paused ? "Resume Physics" : "Pause Physics";
});
document.getElementById("x3dViewModeBtn")?.addEventListener("click", () => {
  explorer3dState.listMode = !explorer3dState.listMode;
  updateX3dViewMode();
});
document.getElementById("x3dPathBtn")?.addEventListener("click", runX3dPathHighlight);
document.getElementById("x3dPathClearBtn")?.addEventListener("click", () => {
  document.getElementById("x3dPathSrc").value = "";
  document.getElementById("x3dPathTgt").value = "";
  if (explorer3dState.instance) explorer3dState.instance.setHighlights([], []);
  setX3dNotice("");
});

// Click-to-Source Document Viewer Modal Controller
function renderSourcePageVisual(data, pageNum) {
  const stage = document.getElementById("svVisualStage");
  const ctrl = document.getElementById("svVisualControls");
  const img = document.getElementById("svPageImage");
  const layer = document.getElementById("svHighlightLayer");
  const ind = document.getElementById("svPageIndicator");
  if (!data.page_image_available) {
    stage.classList.add("hidden");
    ctrl.classList.add("hidden");
    return;
  }
  ctrl.classList.remove("hidden");
  stage.classList.remove("hidden");
  ind.textContent = `Page ${pageNum} of ${data.page_count || 1}`;
  layer.innerHTML = "";
  const wsParam = encodeURIComponent(getWorkspaceId());
  img.onload = () => {
    layer.innerHTML = "";
    const tgt = data.target || {};
    if (Number(pageNum) !== Number(tgt.page_number || 1)) return;
    if (Array.isArray(tgt.pdf_highlight_rects) && tgt.pdf_highlight_rects.length) {
      tgt.pdf_highlight_rects.forEach((r) => {
        const box = document.createElement("div");
        box.className = "bbox-highlight";
        box.style.left = `${(r[0] * 100).toFixed(2)}%`;
        box.style.top = `${(r[1] * 100).toFixed(2)}%`;
        box.style.width = `${Math.max(2, (r[2] - r[0]) * 100).toFixed(2)}%`;
        box.style.height = `${Math.max(1.5, (r[3] - r[1]) * 100).toFixed(2)}%`;
        layer.appendChild(box);
      });
    } else if (Array.isArray(tgt.bbox) && tgt.bbox.length === 4 && img.naturalWidth > 0 && img.naturalHeight > 0) {
      const [x1, y1, x2, y2] = tgt.bbox;
      const box = document.createElement("div");
      box.className = "bbox-highlight";
      box.style.left = `${((x1 / img.naturalWidth) * 100).toFixed(2)}%`;
      box.style.top = `${((y1 / img.naturalHeight) * 100).toFixed(2)}%`;
      box.style.width = `${Math.max(2, ((x2 - x1) / img.naturalWidth) * 100).toFixed(2)}%`;
      box.style.height = `${Math.max(1.5, ((y2 - y1) / img.naturalHeight) * 100).toFixed(2)}%`;
      layer.appendChild(box);
    }
  };
  img.src = `/api/documents/${encodeURIComponent(data.doc_id)}/page/${pageNum}?workspace_id=${wsParam}`;
}

window.openSourceDocument = async function (opts = {}) {
  const docId = opts.docId;
  if (!docId) return;
  const modal = document.getElementById("sourceViewerModal");
  modal.classList.remove("hidden");
  document.getElementById("svTitle").textContent = `Source Document: ${docId}`;
  document.getElementById("svMetaLine").textContent = "Resolving source location...";
  document.getElementById("svTextContent").textContent = "Loading...";

  const params = new URLSearchParams();
  if (opts.factId) params.set("fact_id", opts.factId);
  if (opts.segmentId) params.set("segment_id", opts.segmentId);
  if (opts.unitId) params.set("unit_id", opts.unitId);
  if (opts.pageNumber != null) params.set("page_number", String(opts.pageNumber));
  if (opts.charStart != null) params.set("char_start", String(opts.charStart));
  if (opts.charEnd != null) params.set("char_end", String(opts.charEnd));

  const { ok, data, error } = await safeFetchJson(`/api/documents/${encodeURIComponent(docId)}/source?${params.toString()}`);
  if (!ok || !data) {
    document.getElementById("svMetaLine").textContent = `Failed to load source: ${error}`;
    document.getElementById("svTextContent").textContent = "";
    return;
  }

  const tgt = data.target || {};
  explorer3dState.sourceState = { data, page: Number(tgt.page_number || 1) };
  document.getElementById("svTitle").textContent = data.filename || data.doc_id;
  document.getElementById("svMetaLine").textContent =
    `Doc ID: ${data.doc_id} · Page ${tgt.page_number || 1}/${data.page_count} · ${tgt.location || ""}` +
    (tgt.char_start != null ? ` · Offsets [${tgt.char_start}..${tgt.char_end}]` : "");
  document.getElementById("svPrecisionBadge").textContent = `Precision: ${tgt.precision_level || "best_available"}`;
  document.getElementById("svTargetCallout").innerHTML = tgt.snippet
    ? `<strong>Target Passage (${esc(tgt.location || "Source")}):</strong> "${esc(tgt.snippet)}"`
    : `<strong>Document Opened:</strong> ${esc(data.filename)}`;

  renderSourcePageVisual(data, Number(tgt.page_number || 1));

  // Render full document text with exact offset or snippet highlight + auto-scroll
  const raw = data.raw_text || "";
  const textEl = document.getElementById("svTextContent");
  let start = tgt.char_start;
  let end = tgt.char_end;
  if ((start == null || end == null || end <= start || end > raw.length) && tgt.snippet) {
    const idx = raw.indexOf(tgt.snippet);
    if (idx >= 0) {
      start = idx;
      end = idx + tgt.snippet.length;
    }
  }
  if (start != null && end != null && start >= 0 && end > start && end <= raw.length) {
    textEl.innerHTML =
      esc(raw.slice(0, start)) +
      `<mark class="source-highlight" id="svActiveHighlight">${esc(raw.slice(start, end))}</mark>` +
      esc(raw.slice(end));
    const mark = document.getElementById("svActiveHighlight");
    if (mark) setTimeout(() => mark.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
  } else {
    textEl.textContent = raw || "(No raw extracted text recorded for this document.)";
  }

  // Document-Centric Context Sidebar
  const entHtml = (data.document_entities || []).slice(0, 30)
    .map((e) => `<span class="tag ${e.shared_with_docs.length ? "tag-ok" : "tag-neutral"}" style="cursor:pointer" onclick="document.getElementById('sourceViewerModal').classList.add('hidden');navigateTo('explorer3d');setTimeout(()=>focusEntity3D(${esc(JSON.stringify(e.canonical_key))}),150);">${esc(e.label)}${e.shared_with_docs.length ? ` (${e.shared_with_docs.length + 1} docs)` : ""}</span>`)
    .join(" ");
  const factsHtml = (data.document_facts || []).slice(0, 15)
    .map((f) => `<div class="ev-card"><div><strong>${esc(f.subject)}</strong> <code class="mono">${esc(f.predicate)}</code> <strong>${esc(f.object)}</strong></div><div class="muted">${esc(f.location)}</div></div>`)
    .join("");
  document.getElementById("svDocSummary").innerHTML = `
    <div class="x3d-card"><strong>Shared Across Other Documents (${(data.shared_entities || []).length})</strong><div class="muted">${data.shared_entities.length ? esc(data.shared_entities.map((e) => `${e.label} -> ${e.shared_with_docs.join(", ")}`).join(" | ")) : "No cross-document shared entities yet."}</div></div>
    <div class="x3d-card"><strong>Entities in Document (${(data.document_entities || []).length})</strong><div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:5px;">${entHtml || '<span class="muted">None</span>'}</div></div>
    <div class="x3d-card"><strong>Extracted Triples (${(data.document_facts || []).length})</strong>${factsHtml || '<div class="muted">None</div>'}</div>
  `;
};

document.getElementById("svCloseBtn")?.addEventListener("click", () => {
  document.getElementById("sourceViewerModal").classList.add("hidden");
});
document.getElementById("svPrevPageBtn")?.addEventListener("click", () => {
  const st = explorer3dState.sourceState;
  if (!st || st.page <= 1) return;
  st.page -= 1;
  renderSourcePageVisual(st.data, st.page);
});
document.getElementById("svNextPageBtn")?.addEventListener("click", () => {
  const st = explorer3dState.sourceState;
  if (!st || st.page >= (st.data.page_count || 1)) return;
  st.page += 1;
  renderSourcePageVisual(st.data, st.page);
});

// Initial bootstrap
initTheme();
syncWorkspaceExportLink();
refreshCore().catch(() => {});
loadVisualStatus().catch(() => {});
