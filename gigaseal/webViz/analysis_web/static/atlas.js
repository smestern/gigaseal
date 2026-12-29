// The DANDI atlas map panel: the user's cells on the atlas, their nearest atlas cells, and the
// cell databases. app.js calls initAtlas() once and showJob() when a run has cells to map.

const $ = (sel) => document.querySelector(sel);

// Highlight colours: only three hues stay distinguishable on a scatter for colour-blind readers
const HIGHLIGHT = ["#338ced", "#e76624", "#00a888"];
const ATLAS_GREY = "#5b6272";
const USER = "#ffffff";
const GROUPS = {
  coarse_cluster: "cluster", fine_cluster: "sub-cluster", species: "species",
  brain_region: "brain region", dandiset: "dandiset",
};
const MAX_CHIPS = 12;
const SESSION_DB = "my cells"; // the one database a public session starts with

let api, esc, download;
const atlas = {
  ref: null,          // /api/atlas/reference
  job: null,          // the last run with cells to map
  source: null,       // {kind: "job", id} | {kind: "db", name}
  cells: [],
  selected: null,     // row in cells
  neighbours: [],
  group: "coarse_cluster",
  highlight: new Map(), // label -> colour index
  databases: [],
  shared: false,
};

export async function initAtlas(tools) {
  ({ api, esc, download } = tools);
  $("#atlas-source").addEventListener("change", (e) => {
    const v = e.target.value;
    openSource(v === "job" ? { kind: "job", id: atlas.job.job_id } : v ? { kind: "db", name: v.slice(3) } : null);
  });
  const by = $("#atlas-group");
  by.innerHTML = Object.entries(GROUPS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
  by.addEventListener("change", () => {
    atlas.group = by.value;
    atlas.highlight.clear();
    renderChips();
    renderMap();
  });
  $("#db-new").addEventListener("click", newDatabase);
  $("#db-add").addEventListener("click", () => addToDatabase());
  $("#db-download").addEventListener("click", () =>
    download(`${dbUrl(atlas.source.name)}/export.xlsx`, `${atlas.source.name}.xlsx`, { credentials: "same-origin" }));
  $("#db-upload").addEventListener("change", uploadDatabase);
  $("#atlas-jump").addEventListener("click", () =>
    $("#atlas-panel").scrollIntoView({ behavior: "smooth", block: "start" }));
  await refreshDatabases();
  renderSources();
  renderCells();
  // The atlas is ~400 kB: fetch it when the panel is first looked at, not on every page load
  new IntersectionObserver((entries, seen) => {
    if (entries.some((e) => e.isIntersecting)) {
      seen.disconnect();
      loadReference();
    }
  }).observe($("#atlas-plot"));
}

export async function showJob(job) {
  $("#atlas-jump").hidden = !job.atlas_map;
  if (!job.atlas_map) return;
  atlas.job = job;
  await openSource({ kind: "job", id: job.job_id });
}

const dbUrl = (name) => `/api/databases/${encodeURIComponent(name)}`;
const sourceUrl = (s) => (s.kind === "job" ? `/api/jobs/${s.id}` : dbUrl(s.name)) + "/atlas-map";

function say(text, cls = "muted") {
  const el = $("#atlas-status");
  el.className = `atlas-status ${cls}`;
  el.textContent = text;
}

// ---------------------------------------------------------------- data
async function loadReference() {
  try {
    atlas.ref = await api("/api/atlas/reference");
    renderChips();
    renderMap();
  } catch (e) {
    say(`could not load the atlas: ${e.message}`, "error");
  }
}

async function openSource(source) {
  atlas.source = source;
  atlas.selected = null;
  atlas.neighbours = [];
  atlas.cells = [];
  try {
    if (source) {
      const body = await api(sourceUrl(source));
      if (atlas.source !== source) return;
      atlas.cells = body.cells;
    }
    say(summary());
  } catch (e) {
    say(e.message, "error");
  }
  renderSources();
  renderCells();
  renderMap();
  const first = atlas.cells.find((c) => c.map_status !== "not placed");
  if (first) selectCell(first.row);
}

function summary() {
  if (!atlas.source) return "";
  const n = atlas.cells.length;
  const off = atlas.cells.filter((c) => c.map_status === "not placed").length;
  const check = atlas.cells.filter((c) => c.map_status === "check").length;
  if (!n) return "no cells yet: run “DANDI atlas features (long square)” and add the results";
  let text = `${n - off} of ${n} recording${n > 1 ? "s" : ""} placed`;
  if (check) text += `, ${check} to check`;
  if (off === n) {
    text += ". The map needs a family of long current steps (about 1 s) that reaches spiking. " +
      "To try it, import a cell from dandiset 000020.";
  }
  return text;
}

async function selectCell(row) {
  const source = atlas.source;
  atlas.selected = row;
  atlas.neighbours = [];
  renderCells();
  renderMap();
  if (atlas.cells[row].map_status === "not placed") return;
  try {
    const body = await api(`${sourceUrl(source)}/neighbours?row=${row}&k=5`);
    if (atlas.source !== source || atlas.selected !== row) return;
    atlas.neighbours = body.neighbours;
    renderCells();
    renderMap();
  } catch (e) {
    say(e.message, "error");
  }
}

// ---------------------------------------------------------------- databases
async function refreshDatabases() {
  const body = await api("/api/databases");
  atlas.databases = body.databases;
  atlas.shared = body.shared;
}

function renderSources() {
  const s = atlas.source;
  const options = [];
  if (atlas.job) options.push(["job", "this run"]);
  for (const d of atlas.databases) options.push([`db:${d.name}`, `database: ${d.name}`]);
  if (!options.length) options.push(["", "nothing yet"]);
  else if (!s) options.unshift(["", "choose…"]);
  $("#atlas-source").innerHTML = options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  $("#atlas-source").value = !s ? "" : s.kind === "job" ? "job" : `db:${s.name}`;

  const target = $("#db-target");
  const kept = target.value;
  const names = atlas.databases.map((d) => d.name);
  if (!atlas.shared && !names.length) names.push(SESSION_DB);
  target.innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("")
    || '<option value="">no database yet</option>';
  target.disabled = !names.length;
  if (names.includes(kept)) target.value = kept;
  const canAdd = s?.kind === "job" && atlas.cells.length > 0;
  $("#db-add-group").hidden = !canAdd;
  $("#db-add").disabled = !names.length;
  $("#db-download").hidden = s?.kind !== "db";
}

async function createDatabase(name) {
  const body = await api("/api/databases", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
  });
  await refreshDatabases();
  return body.name;
}

async function newDatabase() {
  const name = prompt("Name of the new database");
  if (!name) return;
  try {
    const made = await createDatabase(name);
    renderSources();
    $("#db-target").value = made;
    if (!atlas.source) await openSource({ kind: "db", name: made });
    say(`created database “${made}”`, "ok");
  } catch (e) {
    say(e.message, "error");
  }
}

async function uploadDatabase(e) {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const name = file.name.replace(/\.xlsx$/i, "").replace(/[^A-Za-z0-9 _-]+/g, "_").replace(/^[ _-]+/, "").slice(0, 60);
  const form = new FormData();
  form.append("file", file);
  try {
    say(`opening ${file.name}…`);
    const body = await api(`${dbUrl(name || "database")}/upload`, { method: "POST", body: form });
    await refreshDatabases();
    await openSource({ kind: "db", name: body.name });
  } catch (err) {
    say(err.message, "error");
  }
}

// Not through api(): the 409 answer lists the recordings that are stored already
async function addToDatabase(onExisting) {
  const name = $("#db-target").value;
  const job = atlas.job;
  $("#db-conflict").hidden = true;
  $("#db-add").disabled = true;
  try {
    if (!atlas.databases.some((d) => d.name === name)) await createDatabase(name);
    const r = await fetch(`${dbUrl(name)}/cells`, {
      method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: job.job_id, on_existing: onExisting }),
    });
    const body = await r.json().catch(() => ({}));
    if (r.status === 409 && body.existing) return askConflict(name, body.existing);
    if (!r.ok) throw new Error(body.error || r.statusText);
    const parts = [`added ${body.added}`];
    if (body.replaced) parts.push(`replaced ${body.replaced}`);
    if (body.skipped) parts.push(`kept ${body.skipped} as stored`);
    renderSources();
    say(`${parts.join(", ")}: “${name}” now has ${body.cells} cell${body.cells === 1 ? "" : "s"}`, "ok");
  } catch (e) {
    say(e.message, "error");
  } finally {
    $("#db-add").disabled = false;
  }
}

function askConflict(name, existing) {
  const box = $("#db-conflict");
  say("");
  const shown = existing.slice(0, 4).join(", ") + (existing.length > 4 ? ` and ${existing.length - 4} more` : "");
  box.innerHTML = `<span>“${esc(name)}” already has a recording named ${esc(shown)}.</span>
    <button type="button" data-do="replace">replace stored</button>
    <button type="button" data-do="skip">keep stored, add the rest</button>
    <button type="button" data-do="">cancel</button>`;
  box.hidden = false;
  box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    box.hidden = true;
    if (b.dataset.do) addToDatabase(b.dataset.do);
  }));
}

async function removeCell(cell) {
  const { name } = atlas.source;
  if (!confirm(`Remove ${cell} and its features from “${name}”?`)) return;
  try {
    await api(`${dbUrl(name)}/cells/${encodeURIComponent(cell)}`, { method: "DELETE" });
    await openSource({ kind: "db", name });
  } catch (e) {
    say(e.message, "error");
  }
}

// ---------------------------------------------------------------- cell list and neighbours
const pct = (v) => (typeof v === "number" ? `${Math.round(v * 100)}%` : "–");
const baseName = (f) => String(f).split(/[\\/]/).pop();

function renderCells() {
  const box = $("#atlas-cells");
  box.innerHTML = "";
  for (const c of atlas.cells) {
    const open = c.row === atlas.selected;
    const item = document.createElement("div");
    item.className = `atlas-cell${open ? " open" : ""}`;
    const placed = c.map_status !== "not placed";
    const head = document.createElement("button");
    head.type = "button";
    head.className = "atlas-cell-head";
    head.setAttribute("aria-expanded", String(open));
    head.innerHTML = `<span class="name">${esc(baseName(c.cell))}</span>
      <span class="tagline">${placed ? `cluster ${esc(c.fine_cluster)}` : "not placed"}${c.map_status === "check" ? " · check" : ""}</span>`;
    head.addEventListener("click", () => selectCell(c.row));
    item.appendChild(head);
    if (open) item.appendChild(cellDetail(c, placed));
    box.appendChild(item);
  }
}

function cellDetail(c, placed) {
  const div = document.createElement("div");
  div.className = "atlas-detail";
  let html = "";
  if (placed) {
    html += `<p>Cluster ${esc(c.coarse_cluster)} (${pct(c.coarse_agreement)} of the 15 nearest atlas cells),
      sub-cluster ${esc(c.fine_cluster)} (${pct(c.fine_agreement)}). ${c.n_map_features} of 10 map features.</p>`;
  }
  if (c.map_notes) html += `<p class="${c.map_status === "mapped" ? "muted" : "note"}">${esc(c.map_notes)}</p>`;
  if (atlas.neighbours.length) {
    html += "<h4>nearest atlas cells</h4>" + atlas.neighbours.map(neighbourCard).join("");
  }
  div.innerHTML = html;
  // not every atlas cell has images
  div.querySelectorAll("img").forEach((img) => img.addEventListener("error", () => img.closest("a").remove()));
  if (atlas.source.kind === "db") {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "link-btn";
    b.textContent = "remove from database";
    b.addEventListener("click", () => removeCell(c.cell));
    div.appendChild(b);
  }
  return div;
}

function neighbourCard(n, i) {
  const facts = [n.species, n.brain_region !== "Unknown" ? n.brain_region : null, n.brain_subregion,
                 `cluster ${n.fine_cluster}`, n.visp_met_type, n.visp_t_type, n.ctke_type].filter(Boolean);
  const images = Object.entries(n.traces).map(([label, url]) =>
    `<a href="${esc(url)}" target="_blank" rel="noopener"><img src="${esc(url)}" alt="${esc(label)}" loading="lazy" referrerpolicy="no-referrer" /></a>`);
  return `<div class="neighbour">
    <div><strong>${i + 1}</strong>
      <a href="https://dandiarchive.org/dandiset/${esc(n.dandiset)}" target="_blank" rel="noopener">DANDI ${esc(n.dandiset)}</a>
      <span class="muted" title="${esc(n.id)}">${esc(baseName(n.id))}</span></div>
    <div class="muted">${esc(facts.join(" · "))} · distance ${n.distance.toFixed(2)}</div>
    <div class="neighbour-traces">${images.join("")}</div>
  </div>`;
}

// ---------------------------------------------------------------- map
function groupSizes() {
  const g = atlas.ref.groups[atlas.group];
  const n = new Array(g.labels.length).fill(0);
  for (const c of g.codes) n[c] += 1;
  return g.labels.map((label, code) => ({ label, code, n: n[code] })).sort((a, b) => b.n - a.n);
}

function renderChips() {
  const box = $("#atlas-chips");
  box.innerHTML = "";
  if (!atlas.ref) return;
  const sizes = groupSizes();
  for (const g of sizes.slice(0, MAX_CHIPS)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    const slot = atlas.highlight.get(g.label);
    b.setAttribute("aria-pressed", String(slot !== undefined));
    b.disabled = slot === undefined && atlas.highlight.size >= HIGHLIGHT.length;
    b.innerHTML = `<i style="background:${slot === undefined ? ATLAS_GREY : HIGHLIGHT[slot]}"></i>${esc(g.label)}
      <span class="muted">${g.n.toLocaleString()}</span>`;
    b.addEventListener("click", () => {
      if (slot === undefined) {
        const used = new Set(atlas.highlight.values());
        atlas.highlight.set(g.label, HIGHLIGHT.findIndex((_, i) => !used.has(i)));
      } else {
        atlas.highlight.delete(g.label);
      }
      renderChips();
      renderMap();
    });
    box.appendChild(b);
  }
  if (sizes.length > MAX_CHIPS) {
    box.insertAdjacentHTML("beforeend", `<span class="muted">and ${sizes.length - MAX_CHIPS} smaller</span>`);
  }
}

function hoverText(i) {
  const { groups } = atlas.ref;
  const at = (k) => esc(groups[k].labels[groups[k].codes[i]]);
  return `atlas cell · cluster ${at("fine_cluster")}<br>${at("species")} · ${at("brain_region")}<br>DANDI ${at("dandiset")}`;
}

function atlasTraces() {
  const { x, y, groups } = atlas.ref;
  const g = groups[atlas.group];
  const layers = [{ name: "atlas", color: ATLAS_GREY, rows: [] }];
  const layerOf = g.labels.map((label) => {
    const slot = atlas.highlight.get(label);
    return slot === undefined ? layers[0] : (layers[slot + 1] ??= { name: label, color: HIGHLIGHT[slot], rows: [] });
  });
  g.codes.forEach((c, i) => layerOf[c].rows.push(i));
  return layers.filter(Boolean).map((l) => ({
    type: "scattergl", mode: "markers", name: esc(l.name), showlegend: false,
    x: l.rows.map((i) => x[i]), y: l.rows.map((i) => y[i]),
    text: l.rows.map(hoverText), hoverinfo: "text",
    marker: { size: 4, color: l.color, opacity: l === layers[0] ? 0.45 : 0.75 },
  }));
}

// Name each cluster at its median position, so no colour is needed to tell them apart
function clusterLabels() {
  const { x, y, groups } = atlas.ref;
  const g = groups.coarse_cluster;
  const median = (v) => v.sort((a, b) => a - b)[v.length >> 1];
  return g.labels.map((label, c) => {
    const rows = g.codes.flatMap((code, i) => (code === c ? [i] : []));
    return {
      x: median(rows.map((i) => x[i])), y: median(rows.map((i) => y[i])), text: `cluster ${esc(label)}`,
      showarrow: false, font: { size: 12, color: "#e5e7eb" }, bgcolor: "rgba(24,27,34,0.7)", captureevents: false,
    };
  });
}

// scattergl like the atlas: Plotly draws every scattergl trace above every scatter
// trace, so as plain scatter these would lie underneath the atlas points
function userTraces() {
  const placed = atlas.cells.filter((c) => c.map_status !== "not placed");
  const out = [];
  if (atlas.neighbours.length) {
    out.push({
      type: "scattergl", mode: "markers", name: "its nearest atlas cells", hoverinfo: "text",
      x: atlas.neighbours.map((n) => n.map_x), y: atlas.neighbours.map((n) => n.map_y),
      text: atlas.neighbours.map((n, i) => `neighbour ${i + 1}: ${esc(baseName(n.id))}`),
      marker: { size: 12, symbol: "circle-open", color: USER, line: { width: 2, color: USER } },
    });
  }
  if (placed.length) {
    out.push({
      type: "scattergl", mode: "markers", name: "your cells", hoverinfo: "text",
      x: placed.map((c) => c.map_x), y: placed.map((c) => c.map_y), customdata: placed.map((c) => c.row),
      text: placed.map((c) => `${esc(baseName(c.cell))}<br>cluster ${esc(c.fine_cluster)}`),
      marker: {
        symbol: "triangle-up", color: USER, line: { width: 2, color: "#181b22" },
        size: placed.map((c) => (c.row === atlas.selected ? 22 : 16)),
      },
    });
  }
  return out;
}

function renderMap() {
  if (!atlas.ref) return;
  if (typeof Plotly === "undefined") {
    setTimeout(renderMap, 200);
    return;
  }
  const div = $("#atlas-plot");
  const axis = { showgrid: false, zeroline: false, showticklabels: false };
  Plotly.react(div, [...atlasTraces(), ...userTraces()], {
    margin: { l: 24, r: 8, t: 8, b: 24 },
    paper_bgcolor: "#181b22", plot_bgcolor: "#181b22", font: { color: "#e5e7eb", size: 11 },
    xaxis: { ...axis, title: { text: "UMAP 1", standoff: 4 } },
    yaxis: { ...axis, title: { text: "UMAP 2", standoff: 4 }, scaleanchor: "x" },
    legend: { x: 0, y: 1, bgcolor: "rgba(24,27,34,0.7)" }, showlegend: true,
    annotations: clusterLabels(), hovermode: "closest", dragmode: "pan", uirevision: "atlas",
  }, { responsive: true, displaylogo: false, scrollZoom: true });
  if (!div.dataset.wired) {
    div.dataset.wired = "1";
    div.on("plotly_click", (ev) => {
      const hit = ev.points.find((p) => p.customdata !== undefined);
      if (hit) selectCell(hit.customdata);
    });
  }
}
