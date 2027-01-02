/* DAEHAN OS v4.2 — Accessible Couture Ottchil File/Folder Explorer Modal */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const TOKEN_KEY = "daehan_bearer_token";
  const isIme = (e) => Boolean(e && (e.isComposing || e.keyCode === 229 || e.which === 229));
  const esc = (raw) => String(raw ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const lang = () => (window.DaehanA11y && window.DaehanA11y.getLang ? window.DaehanA11y.getLang() : "ko");
  const tr = (ko, en) => (lang() === "en" ? en : ko);
  const announce = (ko, en) => { if (window.DaehanA11y && window.DaehanA11y.announce) window.DaehanA11y.announce(ko, en); };
  const apiBase = () => (window.DAEHAN_UI && window.DAEHAN_UI.apiBase ? window.DAEHAN_UI.apiBase() : (location.protocol === "file:" ? "http://127.0.0.1:8080" : ""));

  const state = {
    open: false, opts: {}, currentPath: "", parentPath: null, quickRoots: [],
    entries: [], truncated: false, selectedIdx: -1, loading: false,
    mkdirOpen: false, mkdirBusy: false, lastFocus: null, modalEl: null,
  };

  function authHeaders() {
    if (typeof window.__daehanAuthHeaders === "function") {
      try { return window.__daehanAuthHeaders() || {}; } catch (_) {}
    }
    try {
      const tok = (window.sessionStorage.getItem(TOKEN_KEY) || "").trim();
      return tok ? { Authorization: `Bearer ${tok}` } : {};
    } catch (_) { return {}; }
  }

  async function fsFetch(url, options) {
    const opts = { ...(options || {}) };
    const ctrl = new AbortController(), timer = window.setTimeout(() => ctrl.abort(), 5000);
    const headers = { "Content-Type": "application/json", ...authHeaders(), ...(opts.headers || {}) };
    try {
      const resp = await fetch(apiBase() + url, { ...opts, headers, signal: ctrl.signal });
      const text = await resp.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch (_) { data = null; }
      return { ok: resp.ok, status: resp.status, data };
    } catch (err) {
      return { ok: false, status: 0, data: null, networkError: String(err && err.message ? err.message : err) };
    } finally { window.clearTimeout(timer); }
  }

  function fmtSize(bytes) {
    if (bytes === null || bytes === undefined) return "--";
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0) return "--";
    return n >= 1073741824 ? `${(n / 1073741824).toFixed(2)} GiB` : (n >= 1048576 ? `${(n / 1048576).toFixed(1)} MiB` : (n >= 1024 ? `${(n / 1024).toFixed(1)} KiB` : `${Math.round(n)} B`));
  }

  function modelBadgeHtml(entry) {
    if (!entry || !entry.is_model_hint) return "";
    const low = String(entry.name || "").toLowerCase();
    if (low.endsWith(".gguf")) return '<span class="fs-pill fs-pill-model numeric">.gguf</span>';
    if (low.endsWith(".safetensors")) return '<span class="fs-pill fs-pill-model numeric">.safetensors</span>';
    if (low === "model.daehan-hot" || low.includes("dhhot") || entry.kind === "dir") return '<span class="fs-pill fs-pill-gold numeric">DHHOT002</span>';
    return '<span class="fs-pill fs-pill-model numeric">MODEL</span>';
  }

  function mapFsError(res, action) {
    const code = res && res.data && res.data.error ? String(res.data.error.code || "") : "";
    const msg = res && res.data && res.data.error ? String(res.data.error.message || "") : "";
    if (!res || res.status === 0) return tr("로컬 OS 제어 서버에 연결할 수 없습니다 (OFFLINE). daehanctl 실행 상태를 확인해 주시기 바랍니다.", "Cannot reach local OS daemon (OFFLINE). Check daehanctl status.");
    if (res.status === 401) return tr("Saebyeok RBAC 인증 토큰이 필요합니다 (401).", "Saebyeok RBAC bearer token required (401).");
    if (res.status === 403) {
      if (code === "symlink_traversal_forbidden") return tr("심볼릭 링크 경로는 보안 정책에 따라 열 수 없습니다 (403).", "Symlink traversal is blocked by security policy (403).");
      if (code === "path_outside_authorized_root") return tr("인가된 디렉터리 루트 외부에는 접근하거나 폴더를 생성할 수 없습니다 (403).", "Access or mkdir outside authorized roots is forbidden (403).");
      return tr(`접근 권한이 거부되었습니다 (403)${msg ? `: ${msg}` : "."}`, `Access denied (403)${msg ? `: ${msg}` : "."}`);
    }
    if (res.status === 404) return tr("지정한 경로를 찾을 수 없습니다 (404). 경로를 확인해 주시기 바랍니다.", "Path not found (404). Verify the directory path.");
    return tr(`${action} 요청 실패 (${res.status})${msg ? `: ${msg}` : ""}`, `${action} failed (${res.status})${msg ? `: ${msg}` : ""}`);
  }

  function friendlyRootLabel(raw) {
    const s = String(raw || "").trim(), low = s.toLowerCase();
    if (low === "home") return tr("홈", "Home");
    if (low === "models" || low === "models_dir") return tr("모델 디렉터리", "Models Dir");
    if (low === "scan" || low === "scan_root") return tr("스캔 루트", "Scan Root");
    return s || "/";
  }

  function ensureModal() {
    if (state.modalEl) return state.modalEl;
    const el = document.createElement("div");
    el.id = "daehan-fs-modal"; el.className = "fs-backdrop"; el.hidden = true;
    el.innerHTML = `<div class="fs-dialog optic-surface" role="dialog" aria-modal="true" aria-labelledby="fs-modal-title">
      <div class="fs-head"><h2 id="fs-modal-title">파일 · 폴더 탐색기</h2><button id="fs-close-btn" type="button" class="btn btn-ghost btn-xs" aria-label="닫기" data-ui-exempt>닫기</button></div>
      <div id="fs-quick-roots" class="fs-chips" aria-label="빠른 이동 경로"></div>
      <div class="fs-nav-bar">
        <button id="fs-up-btn" type="button" class="btn btn-quiet" data-ui-exempt>상위 폴더</button>
        <label for="fs-path-input" class="sr-only">현재 경로</label>
        <input id="fs-path-input" type="text" class="input-field numeric" autocomplete="off" data-ui-exempt>
        <button id="fs-go-btn" type="button" class="btn btn-quiet" data-ui-exempt>이동</button>
        <button id="fs-mkdir-toggle" type="button" class="btn btn-quiet" data-ui-exempt hidden>새 폴더 만들기</button>
      </div>
      <nav id="fs-breadcrumbs" class="fs-crumbs numeric" aria-label="경로 이동 표시"></nav>
      <div id="fs-mkdir-form" class="fs-mkdir-bar" hidden>
        <label for="fs-mkdir-name" class="sr-only">새 폴더 이름</label>
        <input id="fs-mkdir-name" type="text" class="input-field" placeholder="새 폴더 이름 입력" autocomplete="off" data-ui-exempt>
        <button id="fs-mkdir-submit" type="button" class="btn btn-primary" data-ui-exempt>생성</button>
        <button id="fs-mkdir-cancel" type="button" class="btn btn-ghost" data-ui-exempt>취소</button>
      </div>
      <div id="fs-error-banner" class="fs-error" role="alert" hidden></div>
      <div class="fs-table-wrap" tabindex="0" aria-label="디렉터리 목록">
        <table class="fs-table"><thead><tr><th id="fs-th-name" scope="col">이름</th><th id="fs-th-kind" scope="col">유형</th><th id="fs-th-size" scope="col">크기</th></tr></thead><tbody id="fs-tbody"></tbody></table>
      </div>
      <div id="fs-truncated-note" class="inline-note" hidden></div>
      <div class="fs-footer">
        <div class="fs-selected-wrap"><span id="fs-selected-lbl" class="inline-note">선택 경로:</span><span id="fs-selected-path" class="fs-selected-path numeric">--</span></div>
        <div class="fs-footer-actions"><button id="fs-cancel-btn" type="button" class="btn btn-ghost" data-ui-exempt>취소</button><button id="fs-select-btn" type="button" class="btn btn-primary" data-ui-exempt>이 경로 선택</button></div>
      </div>
    </div>`;
    document.body.appendChild(el);
    state.modalEl = el;
    bindModalEvents(el);
    return el;
  }

  function showError(msg) {
    const el = $("fs-error-banner");
    if (!el) return;
    el.textContent = msg || ""; el.hidden = !msg;
  }

  function syncStaticLabels() {
    if (!state.modalEl) return;
    const o = state.opts || {};
    $("fs-modal-title").textContent = o.title || tr("파일 · 폴더 탐색기", "File & Folder Explorer");
    $("fs-close-btn").textContent = tr("닫기", "Close"); $("fs-close-btn").setAttribute("aria-label", tr("탐색기 닫기", "Close explorer"));
    $("fs-up-btn").textContent = tr("상위 폴더", "Up"); $("fs-go-btn").textContent = tr("이동", "Go");
    $("fs-mkdir-toggle").textContent = tr("새 폴더 만들기", "New Folder"); $("fs-mkdir-name").placeholder = tr("새 폴더 이름 입력", "Enter new folder name");
    $("fs-mkdir-submit").textContent = state.mkdirBusy ? tr("생성 중...", "Creating...") : tr("생성", "Create");
    $("fs-mkdir-cancel").textContent = tr("취소", "Cancel"); $("fs-cancel-btn").textContent = tr("취소", "Cancel");
    $("fs-th-name").textContent = tr("이름", "Name"); $("fs-th-kind").textContent = tr("유형", "Type"); $("fs-th-size").textContent = tr("크기", "Size");
    $("fs-selected-lbl").textContent = tr("선택 경로:", "Selected:"); $("fs-select-btn").textContent = tr("이 경로 선택", "Select Path");
  }

  function computePickTarget() {
    const pk = state.opts.pickKind || (state.opts.filter === "dir" ? "dir" : "any");
    const sel = state.selectedIdx >= 0 ? state.entries[state.selectedIdx] : null;
    if (pk === "file") return sel && sel.kind === "file" ? sel.path : "";
    if (pk === "dir") return sel && sel.kind === "dir" ? sel.path : state.currentPath;
    return sel ? sel.path : state.currentPath;
  }

  function renderSelectionFooter() {
    const target = computePickTarget();
    $("fs-selected-path").textContent = target || "--";
    $("fs-selected-path").title = target || "";
    $("fs-select-btn").disabled = !target;
  }

  function renderBreadcrumbs() {
    const host = $("fs-breadcrumbs"), cur = state.currentPath || "";
    if (!host) return;
    if (!cur) { host.innerHTML = ""; return; }
    const sep = cur.includes("\\") && !cur.includes("/") ? "\\" : "/";
    const isWinDrive = /^[A-Za-z]:/.test(cur), parts = cur.split(/[\\/]+/).filter(Boolean), crumbs = [];
    if (!isWinDrive) crumbs.push({ label: "/", path: "/" });
    let acc = "";
    parts.forEach((p, idx) => {
      acc = (isWinDrive && idx === 0) ? p + sep : (acc ? (acc.endsWith(sep) ? acc + p : acc + sep + p) : sep + p);
      crumbs.push({ label: p, path: acc });
    });
    host.innerHTML = crumbs.map((c, i) => `${i > 0 ? '<span class="fs-crumb-sep" aria-hidden="true">/</span>' : ""}<button type="button" class="fs-crumb-btn" data-fs-nav="${esc(c.path)}" data-ui-exempt>${esc(c.label)}</button>`).join("");
  }

  function renderQuickRoots() {
    const host = $("fs-quick-roots");
    if (!host) return;
    host.innerHTML = state.quickRoots.map((r) => `<button type="button" class="btn btn-quiet btn-xs fs-chip" data-fs-nav="${esc(r.path)}" title="${esc(r.path)}" data-ui-exempt>${esc(friendlyRootLabel(r.label))}</button>`).join("");
  }

  function renderEntries() {
    const tbody = $("fs-tbody"), trunc = $("fs-truncated-note");
    if (!tbody) return;
    if (state.loading) {
      tbody.innerHTML = `<tr><td colspan="3" class="fs-empty">${esc(tr("디렉터리 불러오는 중...", "Loading directory..."))}</td></tr>`;
      return;
    }
    tbody.innerHTML = !state.entries.length
      ? `<tr><td colspan="3" class="fs-empty">${esc(tr("표시할 항목이 없습니다.", "No items in this directory."))}</td></tr>`
      : state.entries.map((e, idx) => {
          const isDir = e.kind === "dir", selCls = idx === state.selectedIdx ? " is-selected" : "";
          const sym = e.is_symlink ? '<span class="fs-pill fs-pill-warn numeric">LINK</span>' : "";
          return `<tr class="fs-row${selCls}" data-fs-idx="${idx}" tabindex="${idx === Math.max(0, state.selectedIdx) ? "0" : "-1"}" aria-selected="${idx === state.selectedIdx}">
            <td class="fs-cell-name"><span class="fs-kind-icon numeric" aria-hidden="true">${isDir ? "[DIR]" : "[FILE]"}</span><span class="numeric">${esc(e.name)}</span>${modelBadgeHtml(e)}${sym}</td>
            <td class="fs-cell-kind">${esc(isDir ? tr("폴더", "Folder") : tr("파일", "File"))}</td>
            <td class="fs-cell-size numeric">${isDir ? "--" : esc(fmtSize(e.size_bytes))}</td>
          </tr>`;
        }).join("");
    if (trunc) {
      trunc.hidden = !state.truncated;
      if (state.truncated) trunc.textContent = tr("항목이 많아 상위 500개만 표시합니다.", "Showing first 500 entries (truncated).");
    }
    $("fs-up-btn").disabled = !state.parentPath;
    renderSelectionFooter();
  }

  async function browse(targetPath) {
    state.loading = true; showError(""); renderEntries();
    const qs = `?path=${encodeURIComponent(targetPath || "")}&filter=${encodeURIComponent(state.opts.filter || "all")}`;
    const res = await fsFetch(`/v1/os/fs/browse${qs}`, { method: "GET" });
    state.loading = false;
    if (!res.ok || !res.data) {
      state.entries = []; state.selectedIdx = -1;
      showError(mapFsError(res, tr("경로 탐색", "Browse"))); renderEntries(); return;
    }
    const d = res.data;
    state.currentPath = String(d.current_path || targetPath || "");
    state.parentPath = d.parent_path ? String(d.parent_path) : null;
    state.quickRoots = Array.isArray(d.quick_roots) ? d.quick_roots : [];
    const raw = Array.isArray(d.entries) ? d.entries.slice() : [];
    raw.sort((a, b) => ((a.kind === "dir" ? 0 : 1) - (b.kind === "dir" ? 0 : 1)) || String(a.name || "").localeCompare(String(b.name || ""), undefined, { sensitivity: "base" }));
    state.entries = raw; state.truncated = Boolean(d.truncated); state.selectedIdx = -1;
    $("fs-path-input").value = state.currentPath;
    renderQuickRoots(); renderBreadcrumbs(); renderEntries();
    announce(`경로 열림: ${state.currentPath} (${raw.length}개 항목)`, `Opened ${state.currentPath} (${raw.length} items)`);
  }

  async function createDir() {
    if (state.mkdirBusy) return;
    const nameEl = $("fs-mkdir-name"), name = (nameEl && nameEl.value ? nameEl.value : "").trim();
    if (!name || name === "." || name === ".." || /[\\/]/.test(name)) {
      showError(tr("유효한 폴더 이름을 입력해 주시기 바랍니다 ('/', '\\', '..' 불가).", "Enter a valid folder name (no '/', '\\', or '..')."));
      if (nameEl) nameEl.focus();
      return;
    }
    state.mkdirBusy = true; syncStaticLabels();
    const res = await fsFetch("/v1/os/fs/mkdir", { method: "POST", body: JSON.stringify({ parent: state.currentPath, name }) });
    state.mkdirBusy = false; syncStaticLabels();
    if (!res.ok || !res.data) { showError(mapFsError(res, tr("새 폴더 생성", "Create folder"))); return; }
    state.mkdirOpen = false; $("fs-mkdir-form").hidden = true;
    if (nameEl) nameEl.value = "";
    announce(`새 폴더 생성 완료: ${name}`, `Created folder: ${name}`);
    await browse(String(res.data.created_path || "") || state.currentPath);
  }

  function confirmSelection(explicitPath) {
    const picked = explicitPath || computePickTarget();
    if (!picked) return;
    const cb = state.opts.onSelect;
    close();
    announce(`경로 선택 완료: ${picked}`, `Selected path: ${picked}`);
    if (typeof cb === "function") cb(picked);
  }

  function activateEntry(idx) {
    const entry = state.entries[idx];
    if (!entry) return;
    if (entry.is_symlink) { showError(tr("심볼릭 링크 항목은 보안 정책상 탐색·선택할 수 없습니다.", "Symlink entries cannot be traversed or selected.")); return; }
    if (entry.kind === "dir") browse(entry.path);
    else if ((state.opts.pickKind || "any") !== "dir") confirmSelection(entry.path);
  }

  function syncRowSelection(focusRow) {
    if (!state.modalEl) return;
    state.modalEl.querySelectorAll("tr[data-fs-idx]").forEach((trEl) => {
      const idx = Number(trEl.getAttribute("data-fs-idx")), sel = idx === state.selectedIdx;
      trEl.classList.toggle("is-selected", sel); trEl.setAttribute("aria-selected", String(sel));
      trEl.setAttribute("tabindex", idx === Math.max(0, state.selectedIdx) ? "0" : "-1");
      if (sel && focusRow) { trEl.focus(); trEl.scrollIntoView({ block: "nearest" }); }
    });
    renderSelectionFooter();
  }

  function moveRow(delta) {
    if (!state.entries.length) return;
    state.selectedIdx = state.selectedIdx < 0 ? (delta > 0 ? 0 : state.entries.length - 1) : Math.max(0, Math.min(state.entries.length - 1, state.selectedIdx + delta));
    syncRowSelection(true);
  }

  function focusables(root) {
    return Array.from(root.querySelectorAll('button:not(:disabled), input:not(:disabled), [tabindex="0"]')).filter((el) => !el.hidden && el.offsetParent !== null);
  }

  function bindModalEvents(el) {
    el.addEventListener("click", (e) => {
      if (e.target === el) return close();
      const navBtn = e.target.closest("[data-fs-nav]");
      if (navBtn) return browse(navBtn.getAttribute("data-fs-nav"));
      const row = e.target.closest("tr[data-fs-idx]");
      if (row) { state.selectedIdx = Number(row.getAttribute("data-fs-idx")); syncRowSelection(true); }
    });
    el.addEventListener("dblclick", (e) => { const row = e.target.closest("tr[data-fs-idx]"); if (row) activateEntry(Number(row.getAttribute("data-fs-idx"))); });
    $("fs-close-btn").addEventListener("click", close); $("fs-cancel-btn").addEventListener("click", close);
    $("fs-select-btn").addEventListener("click", () => confirmSelection());
    $("fs-up-btn").addEventListener("click", () => { if (state.parentPath) browse(state.parentPath); });
    $("fs-go-btn").addEventListener("click", () => browse(($("fs-path-input").value || "").trim()));
    $("fs-path-input").addEventListener("keydown", (e) => { if (!isIme(e) && e.key === "Enter") { e.preventDefault(); browse(($("fs-path-input").value || "").trim()); } });
    $("fs-mkdir-toggle").addEventListener("click", () => { state.mkdirOpen = !state.mkdirOpen; $("fs-mkdir-form").hidden = !state.mkdirOpen; if (state.mkdirOpen) $("fs-mkdir-name").focus(); });
    $("fs-mkdir-cancel").addEventListener("click", () => { state.mkdirOpen = false; $("fs-mkdir-form").hidden = true; });
    $("fs-mkdir-submit").addEventListener("click", createDir);
    $("fs-mkdir-name").addEventListener("keydown", (e) => { if (!isIme(e) && e.key === "Enter") { e.preventDefault(); createDir(); } });

    el.addEventListener("keydown", (e) => {
      if (!state.open || isIme(e)) return;
      const inInput = /^(INPUT|TEXTAREA|SELECT)$/.test((document.activeElement && document.activeElement.tagName) || "");
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); if (state.mkdirOpen) { state.mkdirOpen = false; $("fs-mkdir-form").hidden = true; $("fs-mkdir-toggle").focus(); } else close(); return; }
      if (e.key === "Tab") {
        const list = focusables(el);
        if (list.length) {
          if (e.shiftKey && document.activeElement === list[0]) { e.preventDefault(); list[list.length - 1].focus(); }
          else if (!e.shiftKey && document.activeElement === list[list.length - 1]) { e.preventDefault(); list[0].focus(); }
        }
        return;
      }
      if (inInput) return;
      if (e.key === "Backspace" && state.parentPath) { e.preventDefault(); browse(state.parentPath); }
      else if (e.key === "ArrowDown") { e.preventDefault(); moveRow(1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); moveRow(-1); }
      else if (e.key === "Enter" && state.selectedIdx >= 0) { e.preventDefault(); activateEntry(state.selectedIdx); }
    });
  }

  function open(options) {
    const el = ensureModal();
    state.opts = { title: "", initialPath: "", filter: "all", pickKind: "any", ...(options || {}) };
    state.open = true; state.mkdirOpen = false; state.lastFocus = document.activeElement;
    const canMkdir = state.opts.allowMkdir === undefined ? (state.opts.filter === "dir" || state.opts.pickKind === "dir") : Boolean(state.opts.allowMkdir);
    $("fs-mkdir-toggle").hidden = !canMkdir; $("fs-mkdir-form").hidden = true;
    syncStaticLabels(); el.hidden = false; $("fs-path-input").focus();
    announce(state.opts.title || "파일 탐색기 열림", state.opts.title || "File explorer opened");
    browse(state.opts.initialPath || "");
  }

  function close() {
    if (!state.open || !state.modalEl) return;
    state.open = false; state.modalEl.hidden = true;
    const prev = state.lastFocus; state.lastFocus = null;
    if (prev && typeof prev.focus === "function") { try { prev.focus(); } catch (_) {} }
  }

  window.DaehanFsPicker = {
    open, close, isOpen: () => state.open,
    syncI18n: () => { if (state.open) { syncStaticLabels(); renderQuickRoots(); renderEntries(); } },
  };
})();
