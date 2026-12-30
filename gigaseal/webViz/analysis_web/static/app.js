// gigaseal analysis web — frontend controller.
// Plain ES module; no build step.

import { initAtlas, renderMap, showJob } from "./atlas.js";
import { initDatabase, offerJob } from "./database.js";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));

async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin", ...opts });
  const text = await r.text();
  let body = {};
  if (text) {
    try {
      body = JSON.parse(text);
    } catch (err) {
      // Server returned non-JSON (HTML error page, proxy timeout, …).
      if (r.ok) throw new Error(`invalid JSON from ${path}: ${err.message}`);
      throw new Error(`${r.status} ${r.statusText}`);
    }
  }
  if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
  return body;
}

const state = {
  config: {},
  files: [],
  quota: null,
  modules: {},
  presets: [],
  preset: null,        // the selected one
  currentFile: null,
  currentProtocol: null, // set when the file holds several protocols
  currentTrace: null,
  selectedSweeps: new Set(),
  job: null,
  jobPoll: null,
  sheet: null,         // active sheet name
  sheetData: null,     // {columns, rows, row_count, truncated}
  table: null,
  spikes: null,        // {file, bySweep: {idx: {t:[], v:[]}}}
};

// ---------------------------------------------------------------- init
// The open tab is in the address (/#database, /#atlas), so links to it and the back button work
function showView() {
  const open = { "#database": "database-view", "#atlas": "atlas-view" }[location.hash] ?? "analysis-view";
  document.querySelectorAll("[data-view]").forEach((tab) => {
    const on = tab.dataset.view === open;
    $(`#${tab.dataset.view}`).hidden = !on;
    if (on) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  // Plots drawn or resized while their tab was closed have the wrong size
  if (open === "atlas-view") renderMap();
  window.dispatchEvent(new Event("resize"));
}

async function init() {
  window.addEventListener("hashchange", showView);
  showView();
  state.config = await api("/api/config");
  await refreshFiles();
  await loadAnalyses();
  initAtlas({ api, esc });
  await initDatabase({ api, esc, download });
}

// ---------------------------------------------------------------- files
async function refreshFiles() {
  const body = await api("/api/files");
  state.files = body.files;
  renderFileList(body);
}

function renderFileList(body) {
  const list = $("#file-list");
  list.innerHTML = "";
  for (const f of body.files) {
    const protocols = f.protocols || [];
    const li = document.createElement("li");
    li.dataset.name = f.name;
    const sub = protocols.length === 1
      ? `<span class="proto-label" title="protocol">${esc(protocols[0])}</span>` : "";
    li.innerHTML = `<div class="file-row">
        <span class="fname" title="${esc(f.name)}">${esc(f.name)}</span>
        <span>
          <span class="size">${f.size_mb} MB</span>
          <button class="del" title="remove">×</button>
        </span>
      </div>${sourceBadge(f.source)}${sub}`;
    li.querySelector(".file-row").addEventListener("click", (ev) => {
      if (ev.target.classList.contains("del")) return;
      selectFile(f.name, protocols.length > 1 ? protocols[0] : null);
    });
    // NWB files can hold several protocols: one selectable recording each.
    if (protocols.length > 1) {
      const ul = document.createElement("ul");
      ul.className = "protocol-list";
      for (const p of protocols) {
        const pli = document.createElement("li");
        pli.dataset.name = f.name;
        pli.dataset.protocol = p;
        pli.textContent = p;
        pli.title = `${f.name} [${p}]`;
        pli.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectFile(f.name, p);
        });
        ul.appendChild(pli);
      }
      li.appendChild(ul);
    }
    li.querySelector(".del").addEventListener("click", async (ev) => {
      ev.stopPropagation();
      try {
        await api(`/api/files/${encodeURIComponent(f.name)}`, { method: "DELETE" });
        if (state.currentFile === f.name) {
          state.currentFile = null;
          state.currentProtocol = null;
          state.currentTrace = null;
          $("#sweep-picker").innerHTML = "";
          $("#trace-title").textContent = "";
          renderPlot();
        }
        await refreshFiles();
      } catch (e) { alert(e.message); }
    });
    list.appendChild(li);
  }
  if (!body.files.length) {
    const extra = [state.config.has_demo && "load the demo data",
      state.config.allow_dandi && "import from DANDI"].filter(Boolean);
    list.innerHTML = `<li class="empty muted">No files yet — upload ABF / NWB${
      extra.length ? (extra.length > 1 ? ", " : " or ") + extra.join(" or ") : ""}.</li>`;
  }
  state.quota = body.quota;
  highlightRecording();
  renderProtocolFilter();
  renderQuota(body.quota);
  updateRunButtons();
  updateDandiButtons();
}

// Link back to where an imported file came from (DANDI dandiset or asset).
function sourceBadge(src) {
  if (!src || src.origin !== "dandi") return "";
  const label = src.dandiset_id ? `DANDI ${src.dandiset_id}` : "DANDI";
  const tip = [src.path, src.citation, (src.license || []).join(", ")].filter(Boolean).join("\n");
  return `<a class="src-badge" href="${esc(src.url)}" target="_blank" rel="noopener"
    title="${esc(tip)}">${esc(label)}</a>`;
}

function highlightRecording() {
  document.querySelectorAll("#file-list > li").forEach((li) => {
    const isFile = li.dataset.name === state.currentFile;
    const multi = Boolean(li.querySelector(".protocol-list"));
    li.classList.toggle("active", isFile && !multi);
    li.classList.toggle("open", isFile && multi);
  });
  document.querySelectorAll("#file-list .protocol-list li").forEach((li) =>
    li.classList.toggle("active",
      li.dataset.name === state.currentFile && li.dataset.protocol === state.currentProtocol));
}

// Every protocol across the loaded files → filter for "run all files".
function renderProtocolFilter() {
  const all = [];
  for (const f of state.files) {
    for (const p of f.protocols || []) if (!all.includes(p)) all.push(p);
  }
  const row = $("#protocol-row");
  const sel = $("#protocol-filter");
  const prev = sel.value;
  sel.innerHTML = `<option value="">all protocols (${all.length})</option>` +
    all.map((p) => `<option value="${esc(p)}">${esc(p)} only</option>`).join("");
  sel.value = all.includes(prev) ? prev : "";
  row.hidden = all.length < 2;
}
function renderQuota(q) {
  const el = $("#quota");
  if (!q || q.files_max == null) {
    el.textContent = `${q?.files_used ?? 0} files loaded`;
    return;
  }
  const mbUsed = (q.bytes_used / 1024 / 1024).toFixed(1);
  el.textContent =
    `${q.files_used} / ${q.files_max} files · ${mbUsed} MB used · ` +
    `${q.max_file_size_mb} MB per file`;
}

$("#file-input")?.addEventListener("change", async (ev) => {
  const files = ev.target.files;
  if (!files || !files.length) return;
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  try {
    await api("/api/files", { method: "POST", body: form });
    await refreshFiles();
    if (!state.currentFile && state.files.length) selectFirstRecording();
  } catch (e) {
    alert(e.message);
  } finally {
    ev.target.value = "";
  }
});

$("#demo-btn")?.addEventListener("click", async () => {
  try {
    await api("/api/files/demo", { method: "POST" });
    await refreshFiles();
    if (!state.currentFile && state.files.length) selectFirstRecording();
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- DANDI
// Paste a DANDI link: a file link imports straight away, a dandiset or folder
// link opens a paged list of its .nwb files to pick from.
const dandi = { set: null, path: "", q: "", page: 1, busy: false, seq: 0 };

function dandiStatus(text, cls = "muted") {
  const el = $("#dandi-status");
  if (!el) return;
  el.textContent = text;
  el.className = `dandi-status ${cls}`;
}

function quotaFull() {
  const q = state.quota;
  return Boolean(q && q.files_max != null && q.files_used >= q.files_max);
}

function updateDandiButtons() {
  const full = quotaFull();
  document.querySelectorAll("#dandi-assets button[data-asset]").forEach((btn) => {
    if (btn.dataset.tooLarge === "true") return;
    btn.disabled = dandi.busy || full;
    btn.title = full ? "session file limit reached — remove a file first" : "";
  });
  const go = $("#dandi-btn");
  if (go) go.disabled = dandi.busy;
}

function setDandiBusy(busy) {
  dandi.busy = busy;
  updateDandiButtons();
}

$("#dandi-form")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const url = $("#dandi-input").value.trim();
  if (!url || dandi.busy) return;
  setDandiBusy(true);
  dandiStatus("looking it up on DANDI…");
  let found = null;
  try {
    found = await api(`/api/dandi/resolve?url=${encodeURIComponent(url)}`);
  } catch (e) {
    dandiStatus(e.message, "error");
  } finally {
    setDandiBusy(false);
  }
  if (!found) return;
  if (found.kind === "asset") {
    if (await dandiImport(found.asset, found.dandiset)) $("#dandi-input").value = "";
    return;
  }
  dandi.set = found.dandiset;
  dandi.path = found.path || "";
  dandi.q = "";
  dandi.page = 1;
  $("#dandi-filter").value = "";
  dandiStatus("");
  await dandiBrowse();
});

async function dandiImport(asset, set) {
  if (asset.too_large) {
    dandiStatus(`${asset.name} is ${asset.size_mb} MB — over this server's ` +
      `${state.config.max_file_size_mb} MB per-file limit`, "error");
    return false;
  }
  if (quotaFull()) {
    dandiStatus("session file limit reached — remove a file first", "error");
    return false;
  }
  if (dandi.busy) return false;
  setDandiBusy(true);
  const size = asset.size_mb != null ? ` (${asset.size_mb} MB)` : "";
  dandiStatus(`fetching ${asset.name}${size} from DANDI…`);
  const body = { asset_id: asset.asset_id };
  if (set) Object.assign(body, { dandiset_id: set.dandiset_id, version: set.version });
  try {
    const r = await api("/api/dandi/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const added = r.added[0];
    dandiStatus(`added ${added.name}`, "ok");
    setDandiBusy(false);
    await refreshFiles();
    const f = fileEntry(added.name);
    if (f) selectFile(f.name, (f.protocols || []).length > 1 ? f.protocols[0] : null);
    return true;
  } catch (e) {
    dandiStatus(e.message, "error");
    return false;
  } finally {
    setDandiBusy(false);
  }
}

async function dandiBrowse() {
  const s = dandi.set;
  const seq = ++dandi.seq;
  const current = () => seq === dandi.seq && dandi.set === s;
  $("#dandi-browser").hidden = false;
  const title = $("#dandi-title");
  title.textContent = `${s.dandiset_id} · ${s.name || "dandiset"}`;
  title.href = s.url;
  title.title = s.citation || "";
  $("#dandi-meta").textContent = [
    `version ${s.version}`, (s.license || []).join(", "),
    dandi.path ? `in ${dandi.path}` : "",
  ].filter(Boolean).join(" · ");
  $("#dandi-all-files").hidden = !dandi.path;
  const list = $("#dandi-assets");
  list.innerHTML = `<li class="muted">loading…</li>`;
  $("#dandi-prev").disabled = true;
  $("#dandi-next").disabled = true;
  const qs = new URLSearchParams({ version: s.version, page: String(dandi.page) });
  if (dandi.path) qs.set("path", dandi.path);
  if (dandi.q) qs.set("q", dandi.q);
  let r;
  try {
    r = await api(`/api/dandi/dandisets/${encodeURIComponent(s.dandiset_id)}/assets?${qs}`);
  } catch (e) {
    if (current()) list.innerHTML = `<li class="error">${esc(e.message)}</li>`;
    return;
  }
  if (!current()) return;  // closed, re-paged or another dandiset opened meanwhile
  list.innerHTML = "";
  if (!r.results.length) {
    list.innerHTML = `<li class="muted">no .nwb files${dandi.q ? " match the filter" : ""}</li>`;
  }
  for (const a of r.results) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dname" title="${esc(a.path)}">${esc(a.name)}</span>
      <span class="size">${a.size_mb ?? "?"} MB</span>
      <button type="button" class="mini" data-asset="${esc(a.asset_id)}">add</button>`;
    const btn = li.querySelector("button");
    if (a.too_large) {
      btn.dataset.tooLarge = "true";
      btn.disabled = true;
      btn.textContent = "too big";
      btn.title = `over this server's ${r.max_file_size_mb} MB per-file limit`;
      li.classList.add("too-large");
    }
    btn.addEventListener("click", () => dandiImport(a, s));
    list.appendChild(li);
  }
  $("#dandi-page").textContent = `page ${r.page} / ${r.pages} · ${r.count} files`;
  $("#dandi-prev").disabled = r.page <= 1;
  $("#dandi-next").disabled = r.page >= r.pages;
  updateDandiButtons();
}

$("#dandi-close")?.addEventListener("click", () => {
  $("#dandi-browser").hidden = true;
  dandi.set = null;
  dandi.seq += 1;
});
$("#dandi-prev")?.addEventListener("click", () => { dandi.page -= 1; dandiBrowse(); });
$("#dandi-next")?.addEventListener("click", () => { dandi.page += 1; dandiBrowse(); });
$("#dandi-all-files")?.addEventListener("click", () => {
  dandi.path = "";
  dandi.page = 1;
  dandiBrowse();
});
$("#dandi-filter")?.addEventListener("keydown", (ev) => {
  if (ev.key !== "Enter") return;
  ev.preventDefault();
  dandi.q = ev.target.value.trim();
  dandi.page = 1;
  dandiBrowse();
});

// ---------------------------------------------------------------- trace
function fileEntry(name) {
  return state.files.find((f) => f.name === name);
}

function selectFirstRecording() {
  const f = state.files[0];
  const protocols = f.protocols || [];
  selectFile(f.name, protocols.length > 1 ? protocols[0] : null);
}

// A recording is a (file, protocol) pair; protocol is null for files that
// hold a single protocol.
async function selectFile(name, protocol = null) {
  state.currentFile = name;
  state.currentProtocol = protocol;
  state.currentTrace = null;
  state.spikes = null;
  highlightRecording();
  const label = protocol ? `${name} [${protocol}]` : name;
  $("#trace-title").textContent = `· ${label}`;
  // Purge first: overwriting the div's HTML leaves Plotly's internal state
  // behind, and Plotly.react would then skip redrawing the new traces.
  if (typeof Plotly !== "undefined") Plotly.purge($("#plot"));
  $("#plot").innerHTML = `<p class="muted plot-msg">loading ${esc(label)}…</p>`;
  const same = () => state.currentFile === name && state.currentProtocol === protocol;
  try {
    const q = protocol ? `?protocol=${encodeURIComponent(protocol)}` : "";
    const payload = await api(`/api/trace/${encodeURIComponent(name)}${q}`);
    if (!same()) return;  // user clicked another recording meanwhile
    state.currentTrace = payload;
    if (!protocol && payload.protocol) {
      $("#trace-title").textContent = `· ${name} [${payload.protocol}]`;
    }
    state.selectedSweeps = new Set(
      payload.sweeps.slice(0, Math.min(10, payload.sweep_count)).map((s) => s.index)
    );
    $("#plot").innerHTML = "";
    renderSweepPicker();
    renderPlot();
    loadSpikeOverlay();
  } catch (e) {
    if (!same()) return;
    if (typeof Plotly !== "undefined") Plotly.purge($("#plot"));
    $("#plot").innerHTML = `<p class="error plot-msg">Could not plot ${esc(label)}: ${esc(e.message)}</p>`;
    $("#sweep-picker").innerHTML = "";
  }
  updateRunButtons();
}
function renderSweepPicker() {
  const el = $("#sweep-picker");
  el.innerHTML = "";
  if (!state.currentTrace) return;
  const all = document.createElement("button");
  all.type = "button";
  all.className = "mini";
  all.textContent = "all / none";
  all.addEventListener("click", () => {
    const sweeps = state.currentTrace.sweeps.map((s) => s.index);
    state.selectedSweeps = state.selectedSweeps.size === sweeps.length
      ? new Set() : new Set(sweeps);
    renderSweepPicker();
    renderPlot();
  });
  el.appendChild(all);
  for (const sw of state.currentTrace.sweeps) {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedSweeps.has(sw.index);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedSweeps.add(sw.index);
      else state.selectedSweeps.delete(sw.index);
      renderPlot();
    });
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(` ${sw.index}`));
    el.appendChild(lab);
  }
}

function renderPlot() {
  if (typeof Plotly === "undefined") {
    setTimeout(renderPlot, 200);
    return;
  }
  const div = $("#plot");
  if (!state.currentTrace) {
    Plotly.purge(div);
    return;
  }
  const showCmd = $("#show-command").checked;
  const showSpikes = $("#show-spikes").checked;
  const traces = [];
  for (const sw of state.currentTrace.sweeps) {
    if (!state.selectedSweeps.has(sw.index)) continue;
    const t = sw.time || state.currentTrace.time;
    traces.push({
      x: t, y: sw.voltage, mode: "lines", name: `sweep ${sw.index}`,
      line: { width: 1 }, connectgaps: false,
    });
    if (showCmd) {
      traces.push({
        x: t, y: sw.command, mode: "lines", name: `cmd ${sw.index}`,
        yaxis: "y2", line: { width: 1, dash: "dot" },
      });
    }
    const sp = showSpikes && state.spikes?.file === state.currentFile &&
      state.spikes?.protocol === state.currentTrace.protocol
      ? state.spikes.bySweep[sw.index] : null;
    if (sp && sp.t.length) {
      traces.push({
        x: sp.t, y: sp.v, mode: "markers", name: `spikes ${sw.index}`,
        marker: { color: "#34d399", size: 6, symbol: "triangle-down" },
      });
    }
  }
  const layout = {
    margin: { l: 50, r: showCmd ? 50 : 20, t: 10, b: 40 },
    paper_bgcolor: "#181b22", plot_bgcolor: "#181b22",
    font: { color: "#e5e7eb", size: 11 },
    xaxis: { title: { text: "time (s)" }, gridcolor: "#2a2f3a" },
    yaxis: { title: { text: "mV" }, gridcolor: "#2a2f3a" },
    showlegend: false,
  };
  if (showCmd) {
    layout.yaxis2 = { overlaying: "y", side: "right", showgrid: false, title: { text: "cmd" } };
  }
  Plotly.react(div, traces, layout, { responsive: true, displaylogo: false });
}

const asList = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]);

// Spike markers come from the finished job: any sheet with per-sweep
// peak_t / peak_v columns (the "spike" module's Raw sheet).
async function loadSpikeOverlay() {
  const job = state.job;
  const file = state.currentFile;
  const trace = state.currentTrace;
  if (!job || job.status !== "done" || !file || !trace) return;
  const sheet = (job.sheets || []).find((s) =>
    s.columns.includes("peak_t") && s.columns.includes("peak_v") &&
    s.columns.includes("sweep_number"));
  if (!sheet) return renderPlot(); // no spikes in this run: take the previous run's markers off
  // Sweep numbers restart within each protocol, so match it too.
  const protocol = trace.protocol;
  try {
    const data = await api(
      `/api/jobs/${job.job_id}/sheets/${encodeURIComponent(sheet.name)}` +
      `?filename=${encodeURIComponent(file)}`);
    const bySweep = {};
    for (const r of data.rows) {
      if (r.protocol != null && protocol && r.protocol !== protocol) continue;
      const t = asList(r.peak_t), v = asList(r.peak_v);
      const pts = { t: [], v: [] };
      for (let i = 0; i < Math.min(t.length, v.length); i++) {
        if (t[i] != null && v[i] != null) { pts.t.push(t[i]); pts.v.push(v[i]); }
      }
      bySweep[r.sweep_number] = pts;
    }
    if (state.currentTrace !== trace) return;
    state.spikes = { file, protocol, bySweep };
    renderPlot();
  } catch (e) {
    console.warn("spike overlay unavailable:", e.message);
  }
}

$("#show-command")?.addEventListener("change", renderPlot);
$("#show-spikes")?.addEventListener("change", renderPlot);

// ---------------------------------------------------------------- analyses
async function loadAnalyses() {
  [state.modules, state.presets] = await Promise.all([
    api("/api/modules"), api("/api/presets"),
  ]);

  state.presets = state.presets.filter((p) => !p.api_only);

  const list = $("#preset-list");
  list.innerHTML = state.presets.map((p) => `<label class="preset" title="${esc(p.description)}">
    <input type="radio" name="preset" value="${esc(p.id)}" />
    <span><strong>${esc(p.label)}</strong>${p.recommended ? ' <span class="badge">recommended</span>' : ""}<span class="muted">${esc(p.summary || "")}</span></span></label>`).join("");
  list.addEventListener("change", (e) => selectPreset(e.target.value));
  if (state.presets.length) {
    list.querySelector("input").checked = true;
    selectPreset(state.presets[0].id);
  }
}

function selectPreset(id) {
  state.preset = state.presets.find((p) => p.id === id);
  renderParamForm();
  updateRunButtons();
}

// Modules the selected preset runs.
const activeModules = () => (state.preset?.modules || []).filter((m) => state.modules[m]);

// Edited values survive switching presets: {module: {param: value}}.
state.paramValues = {};

function paramValue(mod, p) {
  const v = state.paramValues[mod]?.[p.name];
  return v === undefined ? p.value : v;
}

const pageParams = (mod) => (state.modules[mod].parameters || []).filter((p) => !p.hidden);
const changedParams = (mod) =>
  pageParams(mod).filter((p) => paramValue(mod, p) !== p.value).length;

// Shown while the settings are closed, so that an edit is not forgotten
function renderSettingsState() {
  const n = activeModules().reduce((sum, mod) => sum + changedParams(mod), 0);
  $("#settings-state").textContent = n ? `${n} changed` : "defaults";
  $("#settings").classList.toggle("changed", n > 0);
  $("#reset-params").hidden = !n;
}

function renderParamForm() {
  const form = $("#param-form");
  form.innerHTML = "";
  const mods = activeModules();
  const grouped = mods.filter((m) => pageParams(m).length).length > 1;
  for (const mod of mods) {
    const params = pageParams(mod);
    if (!params.length) continue;
    let container = form;
    if (grouped) {
      const det = document.createElement("details");
      det.className = "param-group";
      const sum = document.createElement("summary");
      sum.textContent = state.modules[mod].display_name || mod;
      const changed = changedParams(mod);
      if (changed) {
        const badge = document.createElement("span");
        badge.className = "dim";
        badge.textContent = ` · ${changed} changed`;
        sum.appendChild(badge);
      }
      det.appendChild(sum);
      form.appendChild(det);
      container = det;
    }
    if (state.modules[mod].note) {
      const note = document.createElement("p");
      note.className = "muted param-note";
      note.textContent = state.modules[mod].note;
      container.appendChild(note);
    }
    for (const p of params) container.appendChild(paramField(mod, p));
  }
  renderSettingsState();
}

// One setting: label with unit, a "?" that opens the explanation, and the field
function paramField(mod, p) {
  const id = `param-${mod}-${p.name}`;
  const v = paramValue(mod, p);
  const div = document.createElement("div");
  div.className = `param${p.type === "bool" ? " check" : ""}`;
  div.innerHTML = `<div class="param-head">
      <label for="${id}">${esc(p.label)}${p.unit ? ` <span class="unit">(${esc(p.unit)})</span>` : ""}</label>
      ${p.help ? `<button type="button" class="help-btn" title="${esc(p.help)}" aria-label="explain ${esc(p.label)}"
        aria-expanded="false" aria-controls="${id}-help">?</button>` : ""}
    </div>
    ${p.help ? `<p id="${id}-help" class="param-help" hidden>${esc(p.help)}</p>` : ""}`;

  const input = document.createElement(p.choices ? "select" : "input");
  input.id = id;
  input.name = p.name;
  input.dataset.module = mod;
  input.dataset.type = p.type;
  if (p.choices) {
    input.innerHTML = p.choices.map((c) => `<option value="${esc(c.value)}">${esc(c.label)}</option>`).join("");
    input.value = v;
  } else if (p.type === "bool") {
    input.type = "checkbox";
    input.checked = Boolean(v);
  } else {
    input.type = p.type === "int" || p.type === "float" ? "number" : "text";
    if (input.type === "number") input.step = p.type === "float" ? "any" : "1";
    if (v != null) input.value = v;
  }
  input.classList.toggle("changed", v !== p.value);
  input.addEventListener("change", () => {
    const nv = readInput(input);
    (state.paramValues[mod] ??= {})[p.name] = nv == null ? p.value : nv;
    input.classList.toggle("changed", state.paramValues[mod][p.name] !== p.value);
    renderSettingsState();
  });
  if (p.type === "bool") div.querySelector(".param-head").prepend(input);
  else div.querySelector(".param-head").after(input);

  const help = div.querySelector(".help-btn");
  help?.addEventListener("click", () => {
    const text = div.querySelector(".param-help");
    text.hidden = !text.hidden;
    help.setAttribute("aria-expanded", String(!text.hidden));
  });
  return div;
}

function readInput(input) {
  const t = input.dataset.type;
  let v;
  if (t === "bool") v = input.checked;
  else if (t === "int") v = input.value === "" ? null : parseInt(input.value, 10);
  else if (t === "float") v = input.value === "" ? null : parseFloat(input.value);
  else v = input.value;
  return v == null || Number.isNaN(v) ? null : v;
}

// {module: {param: value}} for the modules of the current mode.
function collectParams() {
  const out = {};
  for (const input of $("#param-form").querySelectorAll("input, select")) {
    const v = readInput(input);
    if (v == null) continue;
    (out[input.dataset.module] ??= {})[input.name] = v;
  }
  return out;
}

// They open below the choices, which can be outside the visible part of the panel
$("#settings").addEventListener("toggle", (e) => {
  if (e.target.open) e.target.scrollIntoView({ block: "start" });
});

$("#reset-params")?.addEventListener("click", () => {
  for (const mod of activeModules()) delete state.paramValues[mod];
  renderParamForm();
});

// ---------------------------------------------------------------- jobs
function updateRunButtons() {
  const busy = Boolean(state.jobPoll);
  $("#run-batch-btn").disabled = busy || !state.files.length || !state.preset;
  $("#run-current-btn").disabled = busy || !state.currentFile || !state.preset;
}

$("#run-current-btn")?.addEventListener("click", () => {
  // Only narrow by protocol when the file holds several of them.
  if (state.currentFile) submitJob([state.currentFile], state.currentProtocol);
});
$("#run-batch-btn")?.addEventListener("click", () => {
  submitJob(state.files.map((f) => f.name), $("#protocol-filter").value || null);
});

async function submitJob(files, protocol = null) {
  const params = collectParams();
  const payload = { preset: state.preset.id, params, files };
  if (protocol) payload.protocol = protocol;
  setJobStatus("queued…", "");
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.job = job;
    pollJob(job.job_id);
  } catch (e) {
    setJobStatus(e.message, "error");
  }
}

function pollJob(jobId) {
  if (state.jobPoll) clearInterval(state.jobPoll);
  const tick = async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      state.job = job;
      const pct = Math.round((job.progress || 0) * 100);
      const step = job.current_module ? ` · ${job.current_module}` : "";
      setJobStatus(
        `${job.status}${step} — ${job.completed}/${job.total} (${pct}%)`,
        job.status === "error" ? "error" : (job.status === "done" ? "ok" : ""),
        job.progress
      );
      if (job.status === "done" || job.status === "error") {
        stopPolling();
        if (job.status === "done") {
          renderResults(job);
          state.spikes = null;
          loadSpikeOverlay();
        } else if (job.error) {
          setJobStatus(job.error.split("\n")[0], "error");
        }
        renderWarnings(job);
      }
    } catch (e) {
      stopPolling();
      setJobStatus(e.message, "error");
    }
  };
  state.jobPoll = setInterval(tick, 700);
  updateRunButtons();
}

function stopPolling() {
  clearInterval(state.jobPoll);
  state.jobPoll = null;
  updateRunButtons();
}

function setJobStatus(text, cls, progress) {
  const el = $("#job-status");
  el.className = "job-status " + (cls || "");
  el.innerHTML = `<div>${esc(text)}</div>` +
    (progress != null
      ? `<div class="progress"><div style="width:${Math.round(progress * 100)}%"></div></div>`
      : "");
}

function renderWarnings(job) {
  const box = $("#job-warnings");
  const warnings = job.warnings || [];
  box.hidden = !warnings.length;
  // Open the list when it first appears (or grows) if it is short, so notes such
  // as the spike-detection filter used per file are seen without a click.
  const changed = box.dataset.count !== String(warnings.length);
  box.dataset.count = String(warnings.length);
  if (!warnings.length) return;
  if (changed) box.open = warnings.length <= 5;
  box.querySelector("summary").textContent =
    `${warnings.length} analysis note${warnings.length > 1 ? "s" : ""}`;
  box.querySelector("ul").innerHTML =
    warnings.map((w) => `<li>${esc(w)}</li>`).join("");
}

// ---------------------------------------------------------------- results
function renderResults(job) {
  const tabs = $("#sheet-tabs");
  tabs.innerHTML = "";
  for (const s of job.sheets || []) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "tab";
    b.role = "tab";
    b.dataset.sheet = s.name;
    b.innerHTML = `${esc(s.name)} <span class="count">${s.row_count}</span>`;
    b.addEventListener("click", () => showSheet(s.name));
    tabs.appendChild(b);
  }
  for (const id of ["#export-xlsx", "#export-zip", "#export-csv", "#features-btn"]) {
    $(id).disabled = !(job.sheets || []).length;
  }
  const atlas = $("#export-atlas");
  if (atlas) {
    atlas.hidden = !job.atlas_csv;
    atlas.disabled = !job.atlas_csv;
  }
  showJob(job);
  offerJob(job);
  if ((job.sheets || []).length) showSheet(job.sheets[0].name);
}

async function showSheet(name) {
  const job = state.job;
  state.sheet = name;
  document.querySelectorAll("#sheet-tabs .tab").forEach((b) =>
    b.classList.toggle("active", b.dataset.sheet === name));
  try {
    const data = await api(`/api/jobs/${job.job_id}/sheets/${encodeURIComponent(name)}`);
    if (state.sheet !== name || state.job !== job) return;
    state.sheetData = data;
    $("#row-count").textContent = data.truncated
      ? `showing ${data.rows.length} of ${data.row_count} rows (export for all)`
      : `${data.row_count} rows · ${data.columns.length} columns`;
    renderTable();
    renderFeaturePicker();
  } catch (e) {
    $("#row-count").textContent = e.message;
  }
}

const fmtNum = (v) => {
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(3) : String(+v.toPrecision(5));
};

function cellFormatter(cell) {
  const v = cell.getValue();
  if (v == null) return "";
  if (Array.isArray(v)) {
    const shown = v.slice(0, 6).map((x) => (x == null ? "–" : fmtNum(x))).join(", ");
    return `<span class="list" title="${esc(v.map((x) => (x == null ? "" : x)).join(", "))}">[${esc(shown)}${v.length > 6 ? ", …" : ""}] <span class="dim">n=${v.length}</span></span>`;
  }
  if (typeof v === "object") return esc(JSON.stringify(v));
  return esc(fmtNum(v));
}

function renderTable() {
  if (typeof Tabulator === "undefined") {
    setTimeout(renderTable, 200);
    return;
  }
  const data = state.sheetData;
  if (!data) return;
  const hidden = hiddenColumns();
  const cols = data.columns.map((c) => ({
    title: c, field: c, headerSort: true, resizable: true,
    formatter: cellFormatter, frozen: c === "filename",
    visible: c === "filename" || !hidden.has(c),
    headerTooltip: true, maxWidth: 320,
  }));
  if (state.table) { state.table.destroy(); state.table = null; }
  // Tabulator treats "." in field names as nested paths; disable that.
  state.table = new Tabulator("#results-table", {
    data: data.rows,
    columns: cols,
    nestedFieldSeparator: false,
    layout: "fitDataTable",
    height: "100%",
    placeholder: "no rows",
  });
}

// ---------------------------------------------------------------- feature picker
const storageKey = () => `gigaseal.hidden.${state.job?.module}.${state.sheet}`;

function hiddenColumns() {
  try {
    return new Set(JSON.parse(localStorage.getItem(storageKey()) || "[]"));
  } catch { return new Set(); }
}

function setHiddenColumns(set) {
  localStorage.setItem(storageKey(), JSON.stringify([...set]));
  if (state.table) {
    for (const c of state.sheetData.columns) {
      if (c === "filename") continue;
      if (set.has(c)) state.table.hideColumn(c); else state.table.showColumn(c);
    }
  }
  updatePickerCount();
}

// Group columns into readable families: the module (preset Cell Summary
// columns are "<module>.<feature>"), otherwise the leading word
// ("mean", "rheobase", "Sweep", "spike", …).
function groupOf(col) {
  const dot = col.indexOf(".");
  if (dot > 0 && /^[a-z_]+$/.test(col.slice(0, dot))) return col.slice(0, dot);
  const m = col.match(/^([A-Za-z]+)/);
  return m ? m[1].toLowerCase() : "other";
}

function renderFeaturePicker() {
  const data = state.sheetData;
  const box = $("#feature-groups");
  box.innerHTML = "";
  if (!data) return;
  const hidden = hiddenColumns();
  const groups = new Map();
  for (const c of data.columns) {
    if (c === "filename") continue;
    const g = groupOf(c);
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(c);
  }
  const filter = $("#feature-search").value.trim().toLowerCase();
  for (const [g, cols] of groups) {
    const shown = cols.filter((c) => !filter || c.toLowerCase().includes(filter));
    if (!shown.length) continue;
    const det = document.createElement("details");
    det.open = Boolean(filter) || groups.size <= 6;
    const sum = document.createElement("summary");
    const gcb = document.createElement("input");
    gcb.type = "checkbox";
    const nOn = cols.filter((c) => !hidden.has(c)).length;
    gcb.checked = nOn === cols.length;
    gcb.indeterminate = nOn > 0 && nOn < cols.length;
    gcb.addEventListener("click", (ev) => ev.stopPropagation());
    gcb.addEventListener("change", () => {
      const h = hiddenColumns();
      for (const c of shown) { if (gcb.checked) h.delete(c); else h.add(c); }
      setHiddenColumns(h);
      renderFeaturePicker();
    });
    sum.appendChild(gcb);
    sum.appendChild(document.createTextNode(` ${g} `));
    const cnt = document.createElement("span");
    cnt.className = "dim";
    cnt.textContent = `(${cols.length})`;
    sum.appendChild(cnt);
    det.appendChild(sum);
    for (const c of shown) {
      const lab = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = !hidden.has(c);
      cb.addEventListener("change", () => {
        const h = hiddenColumns();
        if (cb.checked) h.delete(c); else h.add(c);
        setHiddenColumns(h);
      });
      lab.appendChild(cb);
      lab.appendChild(document.createTextNode(" " + c));
      det.appendChild(lab);
    }
    box.appendChild(det);
  }
  updatePickerCount();
}

function updatePickerCount() {
  const data = state.sheetData;
  if (!data) return;
  const total = data.columns.length - 1;
  const hidden = [...hiddenColumns()].filter((c) => data.columns.includes(c)).length;
  $("#features-btn").textContent = hidden
    ? `features (${total - hidden}/${total})…` : "features…";
}

function setAllFeatures(on) {
  const data = state.sheetData;
  if (!data) return;
  const filter = $("#feature-search").value.trim().toLowerCase();
  const h = hiddenColumns();
  for (const c of data.columns) {
    if (c === "filename" || (filter && !c.toLowerCase().includes(filter))) continue;
    if (on) h.delete(c); else h.add(c);
  }
  setHiddenColumns(h);
  renderFeaturePicker();
}

$("#features-btn")?.addEventListener("click", () => {
  const p = $("#feature-picker");
  p.hidden = !p.hidden;
});
$("#features-close")?.addEventListener("click", () => { $("#feature-picker").hidden = true; });
$("#features-all")?.addEventListener("click", () => setAllFeatures(true));
$("#features-none")?.addEventListener("click", () => setAllFeatures(false));
$("#feature-search")?.addEventListener("input", renderFeaturePicker);

// ---------------------------------------------------------------- export
// Exports honour the per-sheet feature selection stored in localStorage.
function selectedColumnsBySheet() {
  const out = {};
  const job = state.job;
  for (const s of job.sheets || []) {
    const key = `gigaseal.hidden.${job.module}.${s.name}`;
    let hidden;
    try { hidden = new Set(JSON.parse(localStorage.getItem(key) || "[]")); }
    catch { hidden = new Set(); }
    if (!s.columns.some((c) => hidden.has(c))) continue;
    out[s.name] = s.columns.filter((c) => !hidden.has(c));
  }
  return out;
}

async function exportResults(format) {
  const job = state.job;
  if (!job) return;
  const body = { format, columns: selectedColumnsBySheet() };
  if (format === "csv") body.sheet = state.sheet;
  await download(`/api/jobs/${job.job_id}/export`, `gigaseal_results.${format}`, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

async function exportAtlas() {
  const job = state.job;
  if (!job) return;
  await download(`/api/jobs/${job.job_id}/export/atlas.csv`, "gigaseal_atlas.csv",
                 { credentials: "same-origin" });
}

// fetch url and save the response as a file (name from Content-Disposition, else fallbackName)
async function download(url, fallbackName, init) {
  try {
    const r = await fetch(url, init);
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).error || msg; } catch { /* non-JSON */ }
      throw new Error(msg);
    }
    const blob = await r.blob();
    const cd = r.headers.get("Content-Disposition") || "";
    const m = cd.match(/filename\*?=(?:UTF-8'')?"?([^";]+)"?/i);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = m ? decodeURIComponent(m[1]) : fallbackName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  } catch (e) {
    alert(`export failed: ${e.message}`);
  }
}

$("#export-xlsx")?.addEventListener("click", () => exportResults("xlsx"));
$("#export-zip")?.addEventListener("click", () => exportResults("zip"));
$("#export-csv")?.addEventListener("click", () => exportResults("csv"));
$("#export-atlas")?.addEventListener("click", () => exportAtlas());

init().catch((e) => {
  console.error(e);
  setJobStatus("startup failed: " + e.message, "error");
});
