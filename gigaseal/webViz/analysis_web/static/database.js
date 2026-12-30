// The "database" tab: the cell databases, what is in them, and adding a run to one.
// app.js calls initDatabase() once and offerJob() when a run has cells to store.

import { baseName, openSource, setDatabases } from "./atlas.js";

const $ = (sel) => document.querySelector(sel);
const SESSION_DB = "my cells"; // the one database a public session starts with

let api, esc, download;
const db = { list: [], shared: false, job: null, open: null, cells: [] };

const dbUrl = (name) => `/api/databases/${encodeURIComponent(name)}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function say(text, cls = "muted") {
  const el = $("#db-status");
  el.className = `view-status ${cls}`;
  el.textContent = text;
}

export async function initDatabase(tools) {
  ({ api, esc, download } = tools);
  $("#db-new").addEventListener("click", newDatabase);
  $("#db-upload").addEventListener("change", uploadDatabase);
  $("#db-add").addEventListener("click", () => addRun());
  $("#db-download").addEventListener("click", () =>
    download(`${dbUrl(db.open)}/export.xlsx`, `${db.open}.xlsx`, { credentials: "same-origin" }));
  $("#db-atlas").addEventListener("click", () => {
    openSource({ kind: "db", name: db.open });
    location.hash = "#atlas";
  });
  $("#db-jump").addEventListener("click", () => { location.hash = "#database"; });
  await refresh();
  await openDatabase(db.list[0]?.name ?? null);
}

export function offerJob(job) {
  $("#db-jump").hidden = !job.atlas_map;
  if (!job.atlas_map) return;
  db.job = job;
  $("#db-conflict").hidden = true;
  renderList();
}

// `changed`: the database whose cells are different now, so that the atlas can reload it
async function refresh(changed) {
  const body = await api("/api/databases");
  db.list = body.databases;
  db.shared = body.shared;
  setDatabases(db.list, changed);
  renderList();
}

function renderList() {
  const box = $("#db-list");
  box.innerHTML = db.list.length ? "" : '<li class="muted">none yet</li>';
  for (const d of db.list) {
    const li = document.createElement("li");
    li.innerHTML = `<button type="button"${d.name === db.open ? ' aria-current="true"' : ""}>
      <span class="name">${esc(d.name)}</span>
      <span class="muted">${esc(new Date(d.modified * 1000).toLocaleDateString())}</span></button>`;
    li.firstElementChild.addEventListener("click", () => { say(""); openDatabase(d.name); });
    box.appendChild(li);
  }
  const names = db.list.map((d) => d.name);
  if (!db.shared && !names.length) names.push(SESSION_DB);
  const target = $("#db-target");
  const kept = target.value;
  target.innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("")
    || '<option value="">no database yet</option>';
  if (names.includes(kept)) target.value = kept;
  target.disabled = !names.length;
  $("#db-add").disabled = !names.length;
  $("#db-add-group").hidden = !db.job;
}

async function openDatabase(name) {
  db.open = name;
  db.cells = [];
  if (name) {
    try {
      const body = await api(`${dbUrl(name)}/atlas-map`);
      if (db.open !== name) return;
      db.cells = body.cells;
    } catch (e) {
      say(e.message, "error");
    }
  }
  renderList();
  renderTable();
}

function renderTable() {
  $("#db-title").textContent = db.open ?? "no database open";
  $("#db-count").textContent = db.open ? plural(db.cells.length, "recording") : "";
  $("#db-download").hidden = !db.open;
  $("#db-atlas").hidden = !db.cells.length;
  $("#db-table").hidden = !db.cells.length;
  const empty = $("#db-empty");
  empty.hidden = db.cells.length > 0;
  empty.innerHTML = `${db.open ? "This database is empty." : "Create or upload a database to start."}
    To fill it, run “DANDI atlas features (long square)” in <a href="#analysis">analysis</a>, then add the run here.`;
  const body = $("#db-table tbody");
  body.innerHTML = "";
  for (const c of db.cells) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<th scope="row">${esc(baseName(c.cell))}</th><td>${esc(baseName(c.file))}</td>
      <td>${c.map_status === "not placed" ? "–" : esc(c.fine_cluster)}</td>
      <td>${esc(c.map_status)}</td><td class="muted">${esc(c.map_notes ?? "")}</td>
      <td><button type="button" class="link-btn">remove</button></td>`;
    const remove = tr.querySelector("button");
    remove.setAttribute("aria-label", `remove ${c.cell}`);
    remove.addEventListener("click", () => removeCell(c.cell));
    body.appendChild(tr);
  }
}

async function createDatabase(name) {
  const body = await api("/api/databases", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
  });
  await refresh();
  return body.name;
}

async function newDatabase() {
  const name = prompt("Name of the new database");
  if (!name) return;
  try {
    const made = await createDatabase(name);
    await openDatabase(made);
    $("#db-target").value = made;
    say(`created “${made}”`, "ok");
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
    await refresh();
    await openDatabase(body.name);
    say(`uploaded “${body.name}”`, "ok");
  } catch (err) {
    say(err.message, "error");
  }
}

// Not through api(): the 409 answer lists the recordings that are stored already
async function addRun(onExisting) {
  const name = $("#db-target").value;
  $("#db-conflict").hidden = true;
  $("#db-add").disabled = true;
  try {
    if (!db.list.some((d) => d.name === name)) await createDatabase(name);
    const r = await fetch(`${dbUrl(name)}/cells`, {
      method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: db.job.job_id, on_existing: onExisting }),
    });
    const body = await r.json().catch(() => ({}));
    if (r.status === 409 && body.existing) return askConflict(name, body.existing);
    if (!r.ok) throw new Error(body.error || r.statusText);
    const parts = [`added ${body.added}`];
    if (body.replaced) parts.push(`replaced ${body.replaced}`);
    if (body.skipped) parts.push(`kept ${body.skipped} as stored`);
    await refresh(name);
    await openDatabase(name);
    say(`${parts.join(", ")}: “${name}” now has ${plural(body.cells, "cell")}`, "ok");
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
    if (b.dataset.do) addRun(b.dataset.do);
  }));
}

async function removeCell(cell) {
  const name = db.open;
  if (!confirm(`Remove ${cell} and its features from “${name}”?`)) return;
  try {
    await api(`${dbUrl(name)}/cells/${encodeURIComponent(cell)}`, { method: "DELETE" });
    await refresh(name);
    await openDatabase(name);
    say(`removed ${cell}`, "ok");
  } catch (e) {
    say(e.message, "error");
  }
}
