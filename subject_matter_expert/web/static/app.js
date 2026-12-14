const $ = (id) => document.getElementById(id);
const state = { files: [], subjects: [], current: null };

/* ---------- transport ---------- */

const tokenKey = "sme_token";
const getToken = () => localStorage.getItem(tokenKey) || "";

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401) {
    $("token-btn").hidden = false;
    setConn("token required", "pill-warn");
    promptToken();
    throw new Error("Unauthorized");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `${response.status} ${response.statusText}`);
  }
  return response.json();
}

function promptToken() {
  const value = window.prompt("Bearer token for this server:", getToken());
  if (value !== null) {
    localStorage.setItem(tokenKey, value.trim());
    refresh();
  }
}

function setConn(text, cls) {
  const el = $("conn");
  el.textContent = text;
  el.className = `pill ${cls}`;
}

function toast(message, bad = false) {
  const el = $("toast");
  el.textContent = message;
  el.className = `toast${bad ? " bad" : ""}`;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => (el.hidden = true), 4000);
}

const escape = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );

const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;

/* ---------- dashboard ---------- */

async function refresh() {
  try {
    const data = await api("/api/subjects");
    state.subjects = data.subjects;
    setConn(`${data.subjects.length} index${data.subjects.length === 1 ? "" : "es"}`, "pill-good");
    $("token-btn").hidden = !getToken();
    $("formats").textContent = data.supported_formats.map((s) => s.slice(1)).join(", ");
    renderSubjects();
  } catch (err) {
    if (err.message !== "Unauthorized") setConn("offline", "pill-bad");
  }
}

function renderSubjects() {
  const host = $("subjects");
  if (!state.subjects.length) {
    host.innerHTML = `<div class="empty">No indexes yet. Add documents above to create one.</div>`;
    return;
  }
  host.innerHTML = state.subjects
    .map((s) => {
      const mode = s.semantic_search
        ? `<span class="pill pill-good">hybrid</span>`
        : `<span class="pill pill-warn">keyword only</span>`;
      return `
      <div class="subject">
        <div>
          <h4>${escape(s.title || s.name)}</h4>
          <div class="meta">
            <span>${escape(s.name)}</span>
            <span>·</span>
            <span>${plural(s.chunks || 0, "passage")}</span>
            <span>·</span>
            <span>${plural((s.documents || []).length, "document")}</span>
            <span>·</span>
            <code>${escape(s.mcp_path)}</code>
          </div>
        </div>
        <div class="subject-actions">
          ${mode}
          <button class="ghost small" data-open="${escape(s.name)}">Open</button>
          <button class="ghost small danger" data-delete="${escape(s.name)}">Delete</button>
        </div>
      </div>`;
    })
    .join("");

  host.querySelectorAll("[data-open]").forEach((b) =>
    b.addEventListener("click", () => navigate(b.dataset.open))
  );
  host.querySelectorAll("[data-delete]").forEach((b) =>
    b.addEventListener("click", () => deleteSubject(b.dataset.delete))
  );
}

async function deleteSubject(name) {
  if (!confirm(`Delete the index "${name}"? Uploaded documents are kept.`)) return;
  try {
    await api(`/api/subjects/${encodeURIComponent(name)}`, { method: "DELETE" });
    toast(`Deleted ${name}`);
    refresh();
  } catch (err) {
    toast(err.message, true);
  }
}

/* ---------- upload ---------- */

function renderFiles() {
  $("filelist").innerHTML = state.files
    .map(
      (f, i) =>
        `<li>${escape(f.name)} <button type="button" data-rm="${i}" title="Remove">✕</button></li>`
    )
    .join("");
  $("filelist")
    .querySelectorAll("[data-rm]")
    .forEach((b) =>
      b.addEventListener("click", () => {
        state.files.splice(Number(b.dataset.rm), 1);
        renderFiles();
      })
    );
  if (state.files.length && !$("subject").value) {
    const guess = state.files[0].name
      .replace(/\.[^.]+$/, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .split("_")
      .slice(0, 2)
      .join("_");
    $("subject").value = guess;
  }
}

function addFiles(list) {
  for (const file of list) state.files.push(file);
  renderFiles();
}

function wireDropzone() {
  const zone = $("dropzone");
  const input = $("file-input");
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });

  ["dragenter", "dragover"].forEach((type) =>
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.add("over"); })
  );
  ["dragleave", "drop"].forEach((type) =>
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.remove("over"); })
  );
  zone.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
  // Dropping anywhere else should not navigate away from the page.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());
}

async function submitIngest(event) {
  event.preventDefault();
  const subject = $("subject").value.trim();
  if (!subject) return toast("Give the subject a name", true);
  if (!state.files.length && !confirm(`No new files. Re-index existing documents for "${subject}"?`))
    return;

  const body = new FormData();
  body.append("subject", subject);
  body.append("title", $("title").value.trim());
  body.append("description", $("description").value.trim());
  body.append("embeddings", $("embeddings").checked ? "1" : "0");
  for (const file of state.files) body.append("files", file);

  $("ingest-btn").disabled = true;
  $("job").hidden = false;
  $("job-spinner").style.display = "";
  $("job-title").textContent = "Indexing…";
  $("job-log").textContent = state.files.length
    ? `Uploading ${state.files.length} file(s)…`
    : "Re-indexing…";
  const started = Date.now();
  const ticker = setInterval(() => {
    $("job-elapsed").textContent = `${Math.round((Date.now() - started) / 1000)}s`;
  }, 500);

  try {
    const data = await api("/api/ingest", { method: "POST", body });
    const job = data.job;
    $("job-log").textContent = job.log.join("\n");
    if (job.status === "done") {
      $("job-title").textContent = "Index ready";
      toast(`"${subject}" indexed: ${plural(job.result.chunks, "passage")}`);
      state.files = [];
      renderFiles();
      await refresh();
      navigate(subject);
    } else {
      $("job-title").textContent = "Failed";
      toast(job.error || "Ingest failed", true);
    }
  } catch (err) {
    $("job-title").textContent = "Failed";
    $("job-log").textContent = err.message;
    toast(err.message, true);
  } finally {
    clearInterval(ticker);
    $("job-spinner").style.display = "none";
    $("ingest-btn").disabled = false;
  }
}

/* ---------- subject detail ---------- */

function showView(name) {
  $("view-dashboard").hidden = name !== "dashboard";
  $("view-subject").hidden = name !== "subject";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* The hash is the source of truth: #/<subject> and #/<subject>/<query> are
   shareable links to an index and to a search inside it. */
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  if (!raw) return null;
  const [name, ...rest] = raw.split("/");
  if (!name) return null;
  return { name: decodeURIComponent(name), query: decodeURIComponent(rest.join("/")) };
}

let lastRoute = null;

async function route() {
  if (location.hash === lastRoute) return;
  lastRoute = location.hash;
  const target = parseHash();
  if (!target) {
    state.current = null;
    showView("dashboard");
    return;
  }
  if (!state.current || state.current.name !== target.name) {
    const ok = await openSubject(target.name);
    if (!ok) return;
  }
  $("q").value = target.query || "";
  if (target.query) await doSearch(target.query);
  else $("results").innerHTML = "";
}

function navigate(name, query) {
  location.hash = name ? `#/${encodeURIComponent(name)}${query ? "/" + encodeURIComponent(query) : ""}` : "#/";
}

async function openSubject(name) {
  try {
    const data = await api(`/api/subjects/${encodeURIComponent(name)}`);
    state.current = data;
    $("d-title").textContent = data.title || data.name;
    $("d-sub").textContent = data.description || "";
    $("d-endpoint").textContent = `${location.origin}${data.mcp_path}`;

    const model = data.embedding_model ? data.embedding_model.split("/").pop() : "none";
    $("d-stats").innerHTML = [
      ["Passages", (data.chunks || 0).toLocaleString()],
      ["Sections", (data.sections || 0).toLocaleString()],
      ["Words", (data.indexed_words || 0).toLocaleString()],
      ["Documents", (data.documents || []).length],
      ["Retrieval", data.semantic_search ? "hybrid" : "keyword"],
      ["Model", model],
    ]
      .map(([k, n]) => `<div class="stat"><div class="n">${escape(n)}</div><div class="k">${k}</div></div>`)
      .join("");

    const docStats = data.document_stats || [];
    $("d-documents").innerHTML = docStats.length
      ? docStats
          .map((d) => {
            const counts = [
              plural(d.chunks || 0, "passage"),
              plural(d.sections || 0, "section"),
              plural(d.words || 0, "word"),
            ].join(", ");
            return `<div class="doc-row">
                <span class="doc-name">${escape(d.document || "")}</span>
                <span class="muted small">${escape(counts)}</span>
              </div>`;
          })
          .join("")
      : `<div class="empty">No documents indexed.</div>`;

    const chapters = data.chapters || [];
    const sections = data.toc || [];
    $("d-contents").innerHTML = chapters.length
      ? chapters
          .map((c) => {
            const kids = sections
              .filter((s) => s.chapter === c.chapter)
              .slice(0, 12)
              .map((s) => `<div class="section-line">${escape(s.section)}</div>`)
              .join("");
            const num = c.chapter_number ? `${c.chapter_number}. ` : "";
            return `<div class="chapter">
                <div><span class="cnum">${escape(c.document || "")}</span></div>
                <strong>${escape(num + (c.chapter || ""))}</strong>${kids}
              </div>`;
          })
          .join("")
      : `<div class="empty">${plural(data.sections || 0, "section")} indexed, no chapter structure detected.</div>`;

    $("results").innerHTML = "";
    $("q").value = "";
    showView("subject");
    return true;
  } catch (err) {
    toast(err.message, true);
    return false;
  }
}

function submitSearch(event) {
  event.preventDefault();
  const query = $("q").value.trim();
  if (!query || !state.current) return;
  const target = `#/${encodeURIComponent(state.current.name)}/${encodeURIComponent(query)}`;
  // Re-submitting the same query leaves the hash untouched, so search directly.
  if (location.hash === target) doSearch(query);
  else navigate(state.current.name, query);
}

async function doSearch(query) {
  if (!state.current) return;
  const code = $("prefer-code").checked ? "1" : "0";
  $("results").innerHTML = `<div class="empty">Searching…</div>`;
  try {
    const data = await api(
      `/api/subjects/${encodeURIComponent(state.current.name)}/search?q=${encodeURIComponent(query)}&n=8&code=${code}`
    );
    $("results").innerHTML = data.passages.length
      ? data.passages
          .map(
            (p) => `<div class="result">
              <div class="cite"><span>${escape(p.citation)}</span><span class="muted">${p.is_code_heavy ? "code" : ""}</span></div>
              <pre>${escape(p.text)}</pre>
            </div>`
          )
          .join("")
      : `<div class="empty">Nothing matched. Try different words.</div>`;
  } catch (err) {
    $("results").innerHTML = `<div class="empty">${escape(err.message)}</div>`;
  }
}

/* ---------- wiring ---------- */

wireDropzone();
$("ingest-form").addEventListener("submit", submitIngest);
$("search-form").addEventListener("submit", submitSearch);
$("refresh").addEventListener("click", refresh);
$("back").addEventListener("click", () => navigate(null));
$("token-btn").addEventListener("click", promptToken);
$("copy-endpoint").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("d-endpoint").textContent);
  toast("Endpoint copied");
});
window.addEventListener("hashchange", route);
refresh().then(route);
