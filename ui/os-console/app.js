/* DAEHAN OS v4.2 Control Console — Real Backend Wiring & Hardware Honesty */
(function () {
  "use strict";

  const DEFAULT_SETTINGS = {
    reserve_pct: 12, idle_timeout_secs: 180, lease_pinned: false, power_deepsleep_sec: 600,
    guard_mode: "audit", max_parallel_workspaces: 8, seat0_human_preempt: true,
    fovea_diff_threshold: 12, fovea_max_tiles: 48, auto_sleep_enabled: true,
    sleep_tbw_cap_gb: 16, kv_quant_mode: "rht_int8", theme_orientation: "landscape", language: "ko",
    font_scale_pct: 100, high_contrast: false, reduce_motion: false,
    screen_reader_hints: true, keyboard_hints: true, ubuntu_a11y_sync: true,
  };

  const SETTING_BOUNDS = {
    reserve_pct: { min: 12, max: 80, label: "여유 자원 유보율" },
    idle_timeout_secs: { min: 5, max: 86400, label: "유휴 전환 대기 시간" },
    power_deepsleep_sec: { min: 30, max: 86400, label: "심층 절전 진입 시간" },
    fovea_diff_threshold: { min: 1, max: 64, label: "Fovea 변화 감지 임계치" },
    fovea_max_tiles: { min: 4, max: 256, label: "Fovea 최대 활성 타일 수" },
    sleep_tbw_cap_gb: { min: 1, max: 16, label: "일일 NVMe TBW 쓰기 상한" },
    max_parallel_workspaces: { min: 1, max: 8, label: "최대 병렬 작업장 수" },
    font_scale_pct: { min: 100, max: 150, label: "글꼴 확대 비율" },
  };

  const state = {
    connected: false, profile: "desktop", activeView: "deck", activeRailTab: "bus",
    activeSettingsTab: "power", wsBackend: "piped_interactive", selectedWsIds: new Set(),
    arbiter: null, guard: null, workspaces: [], maxWorkspaces: 8, ports: [], apps: [],
    kvHub: null, fovea: null, tier3: null,
    serverSettings: { ...DEFAULT_SETTINGS }, draftSettings: { ...DEFAULT_SETTINGS },
    invalidFields: new Set(), dialReservePct: 12, dialIdleSecs: 180, dialDirty: false,
    pollTimer: null, simState: null,
  };

  const $ = (id) => document.getElementById(id);
  const TOKEN_KEY = "daehan_bearer_token";
  const isFileProtocol = () => location.protocol === "file:";
  const apiBase = () => (isFileProtocol() ? "http://127.0.0.1:8080" : "");
  const isImeComposing = (e) => Boolean(e && (e.isComposing || e.keyCode === 229 || e.which === 229));
  const esc = (raw) => String(raw ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const fmtInt = (n) => (Number.isFinite(Number(n)) ? Math.round(Number(n)).toLocaleString("ko-KR") : "--");
  const fmtFixed = (n, d) => (Number.isFinite(Number(n)) ? Number(n).toFixed(d) : "--");
  const readBearerToken = () => { try { return (window.sessionStorage.getItem(TOKEN_KEY) || "").trim(); } catch (_) { return ""; } };
  const saveBearerToken = (tok) => { try { const v = (tok || "").trim(); if (v) window.sessionStorage.setItem(TOKEN_KEY, v); else window.sessionStorage.removeItem(TOKEN_KEY); } catch (_) {} };
  const announce = (ko, en) => { if (window.DaehanA11y && window.DaehanA11y.announce) window.DaehanA11y.announce(ko, en); };
  window.__daehanAuthHeaders = () => { const t = readBearerToken(); return t ? { Authorization: `Bearer ${t}` } : {}; };

  async function apiFetch(path, options) {
    const opts = { ...(options || {}) };
    const timeoutMs = Number(opts.timeoutMs) > 0 ? Number(opts.timeoutMs) : 2200;
    delete opts.timeoutMs;
    const ctrl = new AbortController(), timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    const headers = { "Content-Type": "application/json" };
    const tok = readBearerToken();
    if (tok) headers.Authorization = `Bearer ${tok}`;
    try {
      const resp = await fetch(apiBase() + path, { ...opts, headers: { ...headers, ...(opts.headers || {}) }, signal: ctrl.signal });
      const text = await resp.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch (_) { data = null; }
      return { ok: resp.ok, status: resp.status, data, raw: text };
    } catch (err) {
      return { ok: false, status: 0, data: null, networkError: String(err && err.message ? err.message : err) };
    } finally { window.clearTimeout(timer); }
  }

  function syncBannerHostVisibility() {
    const host = $("state-banner-host");
    if (!host) return;
    host.hidden = !["banner-loading", "banner-disconnected", "banner-estop", "banner-error"].some((id) => $(id) && !$(id).hidden);
  }

  /* Persistent 3-Part Non-Blaming Error Banner (Never Auto-Dismissed) */
  function showErrorBanner(title, why, fix, showTokenBtn) {
    const host = $("state-banner-host"), box = $("banner-error");
    if (!host || !box) return;
    $("err-title").textContent = title; $("err-why").textContent = why; $("err-fix").textContent = fix;
    if ($("btn-err-token")) $("btn-err-token").hidden = !showTokenBtn;
    host.hidden = false; box.hidden = false;
  }

  function hideErrorBanner() {
    if ($("banner-error")) $("banner-error").hidden = true;
    if ($("btn-err-token")) $("btn-err-token").hidden = true;
    syncBannerHostVisibility();
  }

  function mapBackendError(resp, fallbackTitle) {
    const errObj = resp && resp.data && resp.data.error ? resp.data.error : {};
    if (resp && resp.status === 0) return { title: fallbackTitle, why: "로컬 루프백 제어 서버(daehanctl / daehand)에 연결할 수 없습니다.", fix: "로컬 데몬 실행 상태를 확인한 뒤 '다시 연결' 버튼을 눌러 주시기 바랍니다." };
    if (resp && resp.status === 401) return { title: "Saebyeok RBAC 인증 토큰이 필요합니다 (401)", why: errObj.message || "Saebyeok 프로파일은 /v1/os/* 제어 요청에 유효한 Bearer 토큰(sbt_ 또는 dht_)을 요구합니다.", fix: "'토큰 입력' 버튼으로 세션 Bearer 토큰을 등록한 뒤 다시 연결해 주시기 바랍니다.", authRequired: true };
    if (errObj.code === "saebyeok_guard_off_forbidden") return { title: "보안 가드 해제가 안전 정책으로 차단되었습니다", why: "Saebyeok 로보틱스 프로파일에서는 물리 안전 보장을 위해 GuardMode Off를 허용하지 않습니다.", fix: "보안 가드 모드를 Audit 또는 Enforce 상태로 유지해 주시기 바랍니다." };
    if (resp && resp.status === 403) return { title: "접근 정책으로 요청이 거부되었습니다", why: errObj.message || "루프백 전용 정책 또는 프로파일 보호 규칙에 의해 차단되었습니다.", fix: "로컬 호스트(127.0.0.1) 접속 여부와 활성 프로파일 설정을 확인해 주시기 바랍니다." };
    return { title: fallbackTitle, why: errObj.message || `서버가 상태 코드 ${resp ? resp.status : "알 수 없음"}을 반환했습니다.`, fix: "입력 범위와 필수 항목을 확인한 뒤 다시 시도해 주시기 바랍니다." };
  }

  /* Coupled Idle Plan Preview (Mirrors crates/daehan-core/src/idle_budget.rs) */
  function computeCoupledPreview(reservePct, arbiter) {
    const rp = Math.max(12, Math.min(80, Number(reservePct) || 12));
    const vramTotal = 12282.0, maxVq = 100, maxPle = 2048.0;
    const curFree = arbiter && Number.isFinite(arbiter.live_vram_free_mib) ? arbiter.live_vram_free_mib : 1515.0;
    const curVq = arbiter && Number.isFinite(arbiter.active_vq_chunks) ? arbiter.active_vq_chunks : 64;
    const targetVramFree = Math.max(0, vramTotal * (rp / 100.0));
    const targetVq = Math.min(maxVq, Math.floor(Math.max(0, curFree + curVq * 64.0 - targetVramFree) / 64.0));

    let ramReclaim = false, pleMib = maxPle, tier3Active = false, lookahead = 0, cpuPct = 90;
    if (rp < 50.0) {
      const s = Math.max(0, Math.min(1, (rp - 12.0) / 37.0));
      cpuPct = Math.round(Math.max(55, Math.min(90, 90.0 - 35.0 * s)));
    } else {
      const t = Math.max(0, Math.min(1, (rp - 50.0) / 30.0));
      ramReclaim = true;
      pleMib = Math.max(0, maxPle * (1.0 - 0.75 * t));
      tier3Active = true;
      lookahead = rp >= 65.0 ? 4 : 3;
      cpuPct = Math.round(Math.max(20, Math.min(55, 55.0 - 30.0 * t)));
    }
    const gpuFrac = Math.max(0, Math.min(1, targetVq / maxVq));
    const ramFactor = ramReclaim ? 0.85 - 0.25 * Math.max(0, Math.min(1, (rp - 50.0) / 30.0)) : 1.0;
    const speedRatio = Math.max(0.15, Math.min(1.0, (0.35 + 0.65 * gpuFrac) * ramFactor));
    return { targetVramFree, targetVq, maxVq, ramReclaim, pleMib, tier3Active, lookahead, cpuPct, speedRatio };
  }

  const refreshListeners = [], viewListeners = [];

  function setActiveView(viewName, syncHash) {
    const valid = ["deck", "models", "settings"];
    state.activeView = valid.includes(viewName) ? viewName : "deck";
    valid.forEach((k) => {
      const on = k === state.activeView;
      const viewEl = $(`view-${k}`), tabEl = $(`nav-${k}`);
      if (viewEl) viewEl.hidden = !on;
      if (tabEl) {
        tabEl.classList.toggle("is-active", on);
        tabEl.setAttribute("aria-selected", String(on));
        tabEl.setAttribute("tabindex", on ? "0" : "-1");
      }
    });
    if (syncHash !== false && !isFileProtocol()) {
      const targetHash = state.activeView === "deck" ? "" : `#${state.activeView}`;
      if (location.hash !== targetHash) {
        try { history.replaceState(null, "", location.pathname + location.search + targetHash); } catch (_) {}
      }
    }
    viewListeners.forEach((fn) => { try { fn(state.activeView); } catch (_) {} });
  }

  function setRailTab(tabName) {
    state.activeRailTab = tabName === "hub" ? "hub" : "bus";
    const isBus = state.activeRailTab === "bus";
    $("rail-panel-bus").hidden = !isBus;
    $("rail-panel-hub").hidden = isBus;
    $("rail-tab-bus").classList.toggle("is-active", isBus);
    $("rail-tab-bus").setAttribute("aria-selected", String(isBus));
    $("rail-tab-hub").classList.toggle("is-active", !isBus);
    $("rail-tab-hub").setAttribute("aria-selected", String(!isBus));
  }

  function setSettingsTab(tabKey) {
    const valid = ["power", "guard", "vision", "system"];
    state.activeSettingsTab = valid.includes(tabKey) ? tabKey : "power";
    valid.forEach((k) => {
      const active = k === state.activeSettingsTab;
      const btn = $(`stab-${k}`), pnl = $(`spanel-${k}`);
      if (btn) { btn.classList.toggle("is-active", active); btn.setAttribute("aria-selected", String(active)); }
      if (pnl) pnl.hidden = !active;
    });
  }

  function renderConnectionBadge() {
    const badge = $("conn-badge"), txt = $("conn-badge-text");
    if (!badge || !txt) return;
    badge.classList.remove("status-ok", "status-stale", "status-warn", "status-err");
    badge.classList.add(state.connected ? "status-ok" : "status-stale");
    badge.setAttribute("data-ui-status", state.connected ? "ok" : "stale");
    txt.textContent = state.connected ? "LIVE · 연결됨" : "OFFLINE · 미연결";
  }

  function renderTelemetry() {
    const a = state.arbiter, t3 = state.tier3;
    if (!state.connected || !a) {
      $("tel-vram").textContent = "-- · 미연결"; $("tel-vram-sub").textContent = "활성 VQ 청크 대기"; $("tel-vq-fill").style.transform = "scaleX(0)";
      $("tel-ram").textContent = "-- · 미연결"; $("tel-ram-sub").textContent = "슬랩 회수 상태 대기";
      $("tel-tier3").textContent = "미연결"; $("tel-tier3-sub").textContent = "원시 파티션 · 프리페치 대기";
      $("tel-cpu").textContent = "-- · 미연결"; $("tel-cpu-sub").textContent = "임대 고정 · 중재 대기";
      return;
    }
    const vramFree = Number.isFinite(a.live_vram_free_mib) ? a.live_vram_free_mib : a.target_vram_free_mib;
    const activeVq = Number.isFinite(a.active_vq_chunks) ? a.active_vq_chunks : 0;
    const targetVq = Number.isFinite(a.target_vq_chunks) ? a.target_vq_chunks : activeVq;
    $("tel-vram").textContent = `${fmtInt(vramFree)} MiB 여유`;
    $("tel-vram-sub").textContent = `VQ 청크 ${activeVq} (목표 ${targetVq}) · 유보율 ${fmtFixed(a.reserve_pct, 0)}%`;
    $("tel-vq-fill").style.transform = `scaleX(${Math.max(0, Math.min(1, activeVq / 110)).toFixed(4)})`;
    $("tel-ram").textContent = `PLE ${fmtInt(a.target_ple_budget_mib)} MiB`;
    $("tel-ram-sub").textContent = a.target_ram_slab_reclaim ? "호스트 RAM 슬랩 회수 활성" : "호스트 RAM 상주 유지";
    const attached = Boolean((t3 && t3.attached) || a.ssd_tier3_attached);
    if (!attached) {
      $("tel-tier3").textContent = "미연결";
      $("tel-tier3-sub").textContent = (t3 && t3.raw_partlabel_present) ? "파티션 감지됨 · 현재 데몬 미부착" : "원시 파티션 미부착 (VRAM+RAM 상주)";
    } else {
      const look = (t3 && Number.isFinite(t3.lookahead_layers)) ? t3.lookahead_layers : (a.ssd_lookahead_layers || 0);
      $("tel-tier3").textContent = `부착 · l+${look}`;
      $("tel-tier3-sub").textContent = `프리페치 히트 ${fmtInt(t3 ? t3.cache_hits : 0)}회 · 요청 ${fmtInt(t3 ? t3.requests_submitted : 0)}건`;
    }
    $("tel-cpu").textContent = `${fmtInt(a.cpu_ai_core_pct)}% AI 코어`;
    $("tel-cpu-sub").textContent = `${a.lease_pinned ? "임대 고정됨" : "탄력 임대"} · ${a.seat0_human_active ? "seat0 입력 활성" : "seat0 유휴"}`;
    $("seat0-lock-text").textContent = (a.seat0_human_active && state.simState !== "estop") ? "seat0 물리 입력 감지" : "seat0 물리 보호 잠금";
  }

  function renderDial() {
    const pct = Math.max(12, Math.min(80, Math.round(Number(state.dialReservePct) || 12)));
    const rangeEl = $("dial-reserve-range"), idleEl = $("dial-idle-input");
    if (rangeEl) {
      rangeEl.value = String(pct);
      rangeEl.style.setProperty("--fill-ratio", ((pct - 12) / 68).toFixed(4));
    }
    if (idleEl && document.activeElement !== idleEl) idleEl.value = String(state.dialIdleSecs);
    $("dial-reserve-readout").textContent = `${pct}%`;

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      const sel = Number(btn.getAttribute("data-preset")) === pct;
      btn.classList.toggle("is-selected", sel);
      btn.setAttribute("aria-pressed", String(sel));
    });

    const noteEl = $("dial-sync-note");
    if (noteEl) noteEl.textContent = state.dialDirty ? "미적용 변경 있음" : (state.connected ? "실시간 동기화됨" : "로컬 미리보기");

    const plan = computeCoupledPreview(pct, state.arbiter);
    if (!state.connected) {
      $("prev-vram").textContent = "-- (연결 시 계산)";
      $("prev-vq").textContent = "-- (연결 시 계산)";
      $("prev-speed").textContent = `유보율 ${pct}% · CPU 상한 ${plan.cpuPct}%`;
      $("prev-tier3").textContent = plan.tier3Active ? `전환 예고 (l+${plan.lookahead})` : "대기 (50% 미만)";
      return;
    }
    $("prev-vram").textContent = `${fmtInt(plan.targetVramFree)} MiB 목표`;
    $("prev-vq").textContent = `${plan.targetVq} 청크 · PLE ${fmtInt(plan.pleMib)} MiB`;
    $("prev-speed").textContent = `속도 ${Math.round(plan.speedRatio * 100)}% · CPU ${plan.cpuPct}%`;
    $("prev-tier3").textContent = plan.tier3Active ? `활성 예고 (l+${plan.lookahead})` : "대기 (50% 미만)";
  }

  function renderWorkspaces() {
    const grid = $("ws-grid"), empty = $("ws-empty-state"), list = state.workspaces || [];
    $("ws-count-label").textContent = `${list.length} / ${state.maxWorkspaces} 활성`;
    if (list.length === 0) {
      empty.hidden = false;
      grid.hidden = true;
      grid.innerHTML = "";
      return;
    }
    empty.hidden = true;
    grid.hidden = false;
    grid.innerHTML = list.map((ws) => {
      const wsId = Math.max(0, Number(ws.id) || 0), wsPid = Math.max(0, Number(ws.pid) || 0), wsIn = Math.max(0, Number(ws.inputs_dispatched) || 0);
      const checked = state.selectedWsIds.has(wsId) ? "checked" : "";
      const preview = ws.last_output_preview ? esc(ws.last_output_preview) : "(최근 출력 없음)";
      return `<article class="ws-card">
        <div class="ws-card-head">
          <label class="ws-select-label"><input type="checkbox" data-ws-select="${wsId}" ${checked} data-ui-exempt><span class="numeric">WS${wsId}</span><span>${esc(ws.label)}</span></label>
          <button type="button" class="btn btn-danger-quiet btn-xs" data-ws-close="${wsId}" data-ui-exempt>종료</button>
        </div>
        <div class="ws-meta numeric"><span>${ws.alive ? "실행 중" : "종료됨"}</span><span>${esc(ws.backend)}</span><span>${esc(ws.wayland_display || "n/a")}</span><span>PID ${wsPid}</span><span>${ws.seat0_isolated ? "seat0 격리" : "공유"}</span><span>입력 ${wsIn}회</span></div>
        <pre class="ws-preview numeric">${preview}</pre>
      </article>`;
    }).join("");
  }

  function renderPortsAndApps() {
    if (!state.connected) {
      $("port-count-badge").textContent = "--";
      $("ports-list").innerHTML = '<div class="ledger-empty">미연결 · 포트 스캔 대기</div>';
      $("apps-count-badge").textContent = "--";
      $("apps-list").innerHTML = '<div class="ledger-empty">미연결 · 앱 표면 대기</div>';
      return;
    }
    $("port-count-badge").textContent = `${state.ports.length}개`;
    $("ports-list").innerHTML = state.ports.length === 0
      ? '<div class="ledger-empty">감지된 수신 포트가 없습니다.</div>'
      : state.ports.slice(0, 14).map((p) => {
          const portNum = Math.max(0, Number(p.local_port) || 0);
          const pidTxt = p.pid != null && Number.isFinite(Number(p.pid)) ? String(Math.max(0, Number(p.pid))) : "-";
          const right = p.managed_by_daehan
            ? `<button type="button" class="btn btn-danger-quiet btn-xs" data-port-stop="${portNum}" data-ui-exempt>중지</button>`
            : `<span class="ledger-sub numeric">${esc(p.state)}</span>`;
          return `<div class="ledger-row"><div class="ledger-primary"><span class="ledger-title numeric">${esc(p.proto)} ${esc(p.local_addr)}:${portNum}</span><span class="ledger-sub numeric">PID ${esc(pidTxt)}${p.managed_by_daehan ? " · 관리 프록시" : ""}</span></div>${right}</div>`;
        }).join("");

    $("apps-count-badge").textContent = `${state.apps.length}개`;
    $("apps-list").innerHTML = state.apps.length === 0
      ? '<div class="ledger-empty">감지된 OS 앱 표면이 없습니다.</div>'
      : state.apps.slice(0, 10).map((s) => {
          const aff = Array.isArray(s.affordances) && s.affordances.length ? s.affordances.join(", ") : "표면 감지";
          return `<div class="ledger-row"><div class="ledger-primary"><span class="ledger-title">${esc(s.title || s.id)}</span><span class="ledger-sub numeric">${esc(s.kind)} · ${esc(s.wayland_display || "bus")} · ${esc(aff)}</span></div></div>`;
        }).join("");
  }

  function renderHubRail() {
    if (!state.connected) {
      ["rail-guard-mode", "rail-guard-profile", "rail-guard-audit", "rail-kv-clients", "rail-kv-blocks", "rail-kv-hits", "rail-kv-branches", "rail-fovea-savings", "rail-fovea-cfg", "rail-fovea-counts"].forEach((id) => { $(id).textContent = "--"; });
      $("rail-fovea-dmabuf").textContent = "미연결";
      return;
    }
    const g = state.guard || {}, kv = state.kvHub || {}, fv = state.fovea || {};
    $("rail-guard-mode").textContent = String(g.mode || "--").toUpperCase();
    $("rail-guard-profile").textContent = g.profile || state.profile;
    $("rail-guard-audit").textContent = `${fmtInt(g.audit_count || 0)}건`;
    $("rail-kv-clients").textContent = `${fmtInt(kv.registered_clients || 0)} 클라이언트`;
    $("rail-kv-blocks").textContent = `${fmtInt(kv.unique_blocks || 0)} / ${fmtInt(kv.shared_blocks || 0)}`;
    $("rail-kv-hits").textContent = `${fmtInt(kv.shared_hits || 0)} / 중복 ${fmtInt(kv.duplicate_blocks || 0)}`;
    $("rail-kv-branches").textContent = `${fmtInt(kv.active_branches || 0)} / ${fmtInt(kv.committed_branches || 0)}`;
    $("rail-fovea-savings").textContent = `절감 ${fmtFixed(fv.last_savings_pct || 0, 1)}%`;
    $("rail-fovea-cfg").textContent = `${fv.diff_threshold ?? "--"} / ${fv.max_tiles ?? "--"} 타일`;
    $("rail-fovea-dmabuf").textContent = fv.dmabuf_cuda_supported ? "지원됨" : "폴백 모드";
    $("rail-fovea-counts").textContent = `${fmtInt(fv.zero_copy_succeeded || 0)} / ${fmtInt(fv.fallback_count || 0)}`;
  }

  function countDirtySettings() {
    return Object.keys(DEFAULT_SETTINGS).reduce((n, k) => (k !== "seat0_human_preempt" && state.draftSettings[k] !== state.serverSettings[k] ? n + 1 : n), 0);
  }

  function validateNumericField(key, rawValue) {
    const rule = SETTING_BOUNDS[key];
    if (!rule) return true;
    const errEl = $(`err-${key}`), inputEl = document.querySelector(`[data-setting="${key}"]`);
    const num = Number(rawValue);
    const valid = rawValue !== "" && Number.isFinite(num) && num >= rule.min && num <= rule.max;
    if (valid) {
      state.invalidFields.delete(key);
      if (errEl) { errEl.hidden = true; errEl.textContent = ""; }
      if (inputEl) inputEl.classList.remove("is-invalid");
    } else {
      state.invalidFields.add(key);
      if (errEl) { errEl.textContent = `${rule.label}은(는) ${rule.min}–${rule.max} 범위여야 합니다.`; errEl.hidden = false; }
      if (inputEl) inputEl.classList.add("is-invalid");
    }
    renderDirtyBar();
    return valid;
  }

  function renderDirtyBar() {
    const bar = $("settings-save-bar"), n = countDirtySettings();
    if (!bar) return;
    bar.hidden = n === 0;
    $("dirty-count-text").textContent = `저장되지 않은 변경사항 ${n}건`;
    $("btn-settings-save").disabled = state.invalidFields.size > 0;
  }

  function renderSettingsForm() {
    const d = state.draftSettings, isSaebyeok = state.profile === "saebyeok";
    document.querySelectorAll("[data-setting]").forEach((el) => {
      const k = el.getAttribute("data-setting");
      if (k in d && document.activeElement !== el) el.value = String(d[k]);
    });
    document.querySelectorAll("[data-setting-bool]").forEach((btn) => {
      const on = Boolean(d[btn.getAttribute("data-setting-bool")]);
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-checked", String(on));
      const lbl = btn.querySelector(".switch-label");
      if (lbl) lbl.textContent = on ? "활성" : "해제";
    });
    if ($("set-guard-off")) $("set-guard-off").disabled = isSaebyeok;
    if ($("saebyeok-lock-notice")) $("saebyeok-lock-notice").hidden = !isSaebyeok;
    document.querySelectorAll("[data-setting-enum]").forEach((btn) => {
      const sel = String(d[btn.getAttribute("data-setting-enum")]) === String(btn.getAttribute("data-value"));
      btn.classList.toggle("is-selected", sel);
      btn.setAttribute("aria-pressed", String(sel));
    });
    const pBadge = $("settings-profile-badge"), pText = $("settings-profile-text");
    if (pBadge && pText) {
      pBadge.classList.remove("status-ok", "status-warn", "status-stale");
      pBadge.classList.add(!state.connected ? "status-stale" : (isSaebyeok ? "status-warn" : "status-ok"));
      pText.textContent = !state.connected ? "오프라인 (기본 스키마)" : (isSaebyeok ? "Saebyeok 로보틱스 프로파일" : "Desktop 프로파일");
    }
    if (window.DaehanA11y && window.DaehanA11y.applySettings) window.DaehanA11y.applySettings(d);
    renderDirtyBar();
  }

  function renderAll() {
    renderConnectionBadge(); renderTelemetry(); renderDial();
    renderWorkspaces(); renderPortsAndApps(); renderHubRail(); renderSettingsForm();
  }

  async function refreshAll(manual) {
    if (isFileProtocol() && !manual) { renderAll(); return; }
    const [setRes, arbRes, guardRes, wsRes, portRes, appRes, kvRes, fovRes, t3Res] = await Promise.all([
      apiFetch("/v1/os/settings"), apiFetch("/v1/os/arbiter"), apiFetch("/v1/os/guard"),
      apiFetch("/v1/os/workspaces"), apiFetch("/v1/os/ports"), apiFetch("/v1/os/apps"),
      apiFetch("/v1/os/kv-hub"), apiFetch("/v1/os/vision/fovea"), apiFetch("/v1/os/tier3"),
    ]);
    state.connected = [setRes, arbRes, guardRes, wsRes].some((r) => r.ok && r.data);
    if (!state.connected) {
      state.arbiter = state.guard = state.kvHub = state.fovea = state.tier3 = null;
      state.workspaces = []; state.ports = []; state.apps = [];
      const authErr = [setRes, arbRes, guardRes].find((r) => r.status === 401);
      if (authErr || manual) {
        const m = mapBackendError(authErr || arbRes, "로컬 OS 제어 서버에 연결할 수 없습니다");
        showErrorBanner(m.title, m.why, m.fix, Boolean(m.authRequired));
      }
      renderAll();
      refreshListeners.forEach((fn) => { try { fn(false, Boolean(manual)); } catch (_) {} });
      return;
    }

    hideErrorBanner();
    if ($("banner-disconnected") && !state.simState) $("banner-disconnected").hidden = true;
    syncBannerHostVisibility();

    if (arbRes.ok && arbRes.data) {
      state.arbiter = arbRes.data;
      if (!state.dialDirty) {
        if (Number.isFinite(arbRes.data.reserve_pct)) state.dialReservePct = Math.round(arbRes.data.reserve_pct);
        if (Number.isFinite(arbRes.data.idle_timeout_secs)) state.dialIdleSecs = Math.round(arbRes.data.idle_timeout_secs);
      }
    }
    if (guardRes.ok && guardRes.data) {
      state.guard = guardRes.data;
      if (guardRes.data.profile) state.profile = String(guardRes.data.profile).toLowerCase();
    }
    if (wsRes.ok && wsRes.data) {
      state.workspaces = Array.isArray(wsRes.data.workspaces) ? wsRes.data.workspaces : [];
      if (Number.isFinite(wsRes.data.max_workspaces)) state.maxWorkspaces = wsRes.data.max_workspaces;
      const aliveIds = new Set(state.workspaces.map((w) => w.id));
      state.selectedWsIds.forEach((id) => { if (!aliveIds.has(id)) state.selectedWsIds.delete(id); });
      if (state.selectedWsIds.size === 0) state.workspaces.forEach((w) => { if (w.alive) state.selectedWsIds.add(w.id); });
    }
    if (portRes.ok && portRes.data) state.ports = Array.isArray(portRes.data.ports) ? portRes.data.ports : [];
    if (appRes.ok && appRes.data) state.apps = Array.isArray(appRes.data.surfaces) ? appRes.data.surfaces : [];
    if (kvRes.ok && kvRes.data) state.kvHub = kvRes.data;
    if (fovRes.ok && fovRes.data) state.fovea = fovRes.data;
    if (t3Res.ok && t3Res.data) state.tier3 = t3Res.data;
    if (setRes.ok && setRes.data) {
      const sObj = setRes.data.settings || setRes.data;
      if (setRes.data.profile) state.profile = String(setRes.data.profile).toLowerCase();
      const wasClean = countDirtySettings() === 0;
      const merged = { ...DEFAULT_SETTINGS };
      Object.keys(DEFAULT_SETTINGS).forEach((k) => { if (sObj[k] !== undefined) merged[k] = sObj[k]; });
      merged.seat0_human_preempt = true;
      state.serverSettings = merged;
      if (wasClean) state.draftSettings = { ...merged };
    }
    renderAll();
    refreshListeners.forEach((fn) => { try { fn(state.connected, Boolean(manual)); } catch (_) {} });
  }

  function reportApiError(res, fallbackTitle) {
    const m = mapBackendError(res, fallbackTitle);
    showErrorBanner(m.title, m.why, m.fix, Boolean(m.authRequired));
  }

  async function applyIdleDial() {
    const reservePct = Number($("dial-reserve-range").value), idleSecs = Number($("dial-idle-input").value);
    if (!Number.isFinite(reservePct) || reservePct < 12 || reservePct > 80) return showErrorBanner("유보율 값이 유효하지 않습니다", "여유 자원 유보율은 12%에서 80% 사이여야 합니다.", "슬라이더를 범위 안으로 조정한 뒤 다시 적용해 주시기 바랍니다.");
    if (!Number.isFinite(idleSecs) || idleSecs < 5 || idleSecs > 86400) return showErrorBanner("유휴 전환 시간이 유효하지 않습니다", "유휴 전환 대기 시간은 5초에서 86,400초 사이의 정수여야 합니다.", "올바른 초 단위 값을 입력한 뒤 다시 적용해 주시기 바랍니다.");
    const payload = JSON.stringify({ reserve_pct: reservePct, idle_timeout_secs: Math.round(idleSecs) });
    const arbRes = await apiFetch("/v1/os/arbiter", { method: "POST", body: payload });
    if (!arbRes.ok) return reportApiError(arbRes, "자원 다이얼 적용에 실패했습니다");
    await apiFetch("/v1/os/settings", { method: "POST", body: payload });
    state.dialReservePct = reservePct; state.dialIdleSecs = Math.round(idleSecs); state.dialDirty = false;
    announce(`여유 자원 유보율 ${reservePct}% 적용 완료`, `Applied VRAM reserve ${reservePct}%`);
    hideErrorBanner(); await refreshAll(true);
  }

  async function spawnWorkspace() {
    const id = Number($("ws-id-input").value), label = ($("ws-label-input").value || "").trim() || `worker-${id}`, program = ($("ws-prog-input").value || "").trim();
    if (!Number.isInteger(id) || id < 1 || id > 8) return showErrorBanner("작업장 슬롯 번호 오류", "작업장 슬롯 ID는 1에서 8 사이의 정수여야 합니다.", "유효한 슬롯 번호를 지정해 주시기 바랍니다.");
    if (!program) return showErrorBanner("실행 프로그램이 비어 있습니다", "격리 작업장에서 시작할 실행 파일 경로가 필요합니다.", "예시처럼 /bin/cat 또는 실행 가능한 경로를 입력해 주시기 바랍니다.");
    const res = await apiFetch("/v1/os/workspaces", { method: "POST", body: JSON.stringify({ id, label, program, backend: state.wsBackend, args: [] }) });
    if (!res.ok) return reportApiError(res, "병렬 작업장 생성에 실패했습니다");
    state.selectedWsIds.add(id); togglePanel("ws-create-panel", "btn-ws-create-toggle", false); hideErrorBanner(); await refreshAll(true);
  }

  async function closeWorkspace(wsId) {
    const res = await apiFetch(`/v1/os/workspaces?id=${encodeURIComponent(wsId)}`, { method: "DELETE" });
    if (!res.ok) return reportApiError(res, `작업장 WS${wsId} 종료에 실패했습니다`);
    state.selectedWsIds.delete(wsId); await refreshAll(true);
  }

  async function sendParallelInput() {
    const input = $("ws-parallel-input"), text = (input.value || "").trim();
    if (!text) return;
    const targets = state.selectedWsIds.size > 0 ? Array.from(state.selectedWsIds) : state.workspaces.filter((w) => w.alive).map((w) => w.id);
    if (targets.length === 0) return showErrorBanner("전송할 활성 작업장이 없습니다", "실행 중이거나 선택된 병렬 작업장이 없습니다.", "먼저 '작업장 생성'으로 세션을 시작한 뒤 명령을 전송해 주시기 바랍니다.");
    const res = await apiFetch("/v1/os/input/parallel", { method: "POST", body: JSON.stringify({ seat0_human_active: false, ops: targets.map((workspace_id) => ({ workspace_id, op: "send_line", text })) }) });
    if (!res.ok) return reportApiError(res, "다중 작업장 동시 입력 전송에 실패했습니다");
    input.value = "";
    const results = (res.data && Array.isArray(res.data.results)) ? res.data.results : [], logEl = $("ws-dispatch-log");
    logEl.textContent = results.map((r) => `WS${Number(r.workspace_id) || 0}: ${r.ok ? "OK" : "ERR"} (${Number(r.elapsed_us) || 0}us) ${r.output || r.error || ""}`.trim()).join("\n");
    logEl.hidden = results.length === 0; await refreshAll(true);
  }

  async function allocFreePort() {
    const res = await apiFetch("/v1/os/ports", { method: "POST", body: JSON.stringify({ action: "alloc", label: "console-alloc" }) });
    if (!res.ok) return reportApiError(res, "빈 포트 자동 할당에 실패했습니다");
    const fb = $("port-alloc-result");
    if (fb && res.data) { fb.textContent = `할당 완료: 127.0.0.1:${Number(res.data.allocated_port) || 0}${res.data.conflict_avoided ? " (충돌 회피)" : ""}`; fb.hidden = false; }
    await refreshAll(true);
  }

  async function startPortProxy() {
    const targetPort = Number($("proxy-target-input").value), listenRaw = ($("proxy-listen-input").value || "").trim();
    if (!Number.isInteger(targetPort) || targetPort < 1 || targetPort > 65535) return showErrorBanner("프록시 대상 포트 오류", "대상 포트는 1에서 65535 사이의 정수여야 합니다.", "유효한 대상 포트 번호를 입력해 주시기 바랍니다.");
    const body = { action: "proxy", target_port: targetPort, label: "console-proxy" };
    if (listenRaw && Number.isInteger(Number(listenRaw)) && Number(listenRaw) >= 1 && Number(listenRaw) <= 65535) body.listen_port = Number(listenRaw);
    const res = await apiFetch("/v1/os/ports", { method: "POST", body: JSON.stringify(body) });
    if (!res.ok) return reportApiError(res, "TCP 프록시 생성에 실패했습니다");
    togglePanel("port-proxy-panel", "btn-port-proxy-toggle", false); await refreshAll(true);
  }

  async function stopPortProxy(port) {
    const res = await apiFetch(`/v1/os/ports?port=${encodeURIComponent(port)}`, { method: "DELETE" });
    if (!res.ok) return reportApiError(res, `포트 ${port} 프록시 중지에 실패했습니다`);
    await refreshAll(true);
  }

  async function saveSettings() {
    let allOk = true;
    Object.keys(SETTING_BOUNDS).forEach((k) => { if (!validateNumericField(k, state.draftSettings[k])) allOk = false; });
    if (!allOk) return;
    const patch = {};
    Object.keys(DEFAULT_SETTINGS).forEach((k) => { if (k !== "seat0_human_preempt" && state.draftSettings[k] !== state.serverSettings[k]) patch[k] = state.draftSettings[k]; });
    if (Object.keys(patch).length === 0) return;
    const res = await apiFetch("/v1/os/settings", { method: "POST", body: JSON.stringify(patch) });
    if (!res.ok) return reportApiError(res, "통합 OS 설정 저장에 실패했습니다");
    state.serverSettings = { ...state.draftSettings, seat0_human_preempt: true }; state.dialDirty = false;
    announce("통합 OS 설정이 저장되었습니다", "Unified OS settings saved");
    hideErrorBanner(); await refreshAll(true);
  }

  async function resetSettings() {
    const res = await apiFetch("/v1/os/settings/reset", { method: "POST", body: "{}" });
    if (!res.ok) return reportApiError(res, "기본값 복원에 실패했습니다");
    clearValidationErrors(); state.dialDirty = false; hideErrorBanner();
    announce("설정이 기본값으로 복원되었습니다", "Settings restored to defaults");
    await refreshAll(true);
  }

  function clearValidationErrors() {
    state.invalidFields.clear();
    document.querySelectorAll(".field-error").forEach((el) => { el.hidden = true; });
    document.querySelectorAll(".input-field.is-invalid").forEach((el) => el.classList.remove("is-invalid"));
  }

  function revertSettings() {
    state.draftSettings = { ...state.serverSettings };
    clearValidationErrors();
    renderSettingsForm();
  }

  function togglePanel(panelId, btnId, open) {
    const pnl = $(panelId), btn = $(btnId);
    if (!pnl || !btn) return;
    const next = open === undefined ? pnl.hidden : Boolean(open);
    pnl.hidden = !next;
    btn.setAttribute("aria-expanded", String(next));
  }

  function applyQueryStateIfPresent() {
    const st = (new URLSearchParams(location.search).get("state") || "").trim().toLowerCase();
    if (!st) return;
    state.simState = st;
    if (st === "loading") $("banner-loading").hidden = false;
    else if (st === "disconnected") $("banner-disconnected").hidden = false;
    else if (st === "estop") $("banner-estop").hidden = false;
    else if (st === "error") showErrorBanner("로컬 OS 제어 서버와 통신할 수 없습니다", "루프백 제어 포트(127.0.0.1:8080)가 응답하지 않아 요청을 완료하지 못했습니다.", "daehand 및 daehanctl 프로세스 실행 여부를 확인한 뒤 '다시 연결'을 선택하시기 바랍니다.");
    else if (st === "empty") { state.workspaces = []; renderWorkspaces(); }
    syncBannerHostVisibility();
  }

  function bindTablistKeyboard() {
    document.querySelectorAll('[role="tablist"]').forEach((list) => {
      list.addEventListener("keydown", (e) => {
        if (isImeComposing(e)) return;
        const tabs = Array.from(list.querySelectorAll('[role="tab"]:not(:disabled)'));
        const idx = tabs.indexOf(document.activeElement);
        if (idx === -1 || tabs.length < 2) return;
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next >= 0) { e.preventDefault(); tabs[next].focus(); tabs[next].click(); }
      });
    });
  }

  function bindEvents() {
    $("nav-deck").addEventListener("click", () => setActiveView("deck"));
    $("nav-models").addEventListener("click", () => setActiveView("models"));
    $("nav-settings").addEventListener("click", () => setActiveView("settings"));
    $("btn-refresh").addEventListener("click", () => refreshAll(true));
    $("rail-tab-bus").addEventListener("click", () => setRailTab("bus"));
    $("rail-tab-hub").addEventListener("click", () => setRailTab("hub"));
    document.querySelectorAll("[data-stab]").forEach((b) => b.addEventListener("click", () => setSettingsTab(b.getAttribute("data-stab"))));
    bindTablistKeyboard();

    document.querySelectorAll("[data-preset]").forEach((btn) => btn.addEventListener("click", () => { state.dialReservePct = Number(btn.getAttribute("data-preset")); state.dialDirty = true; renderDial(); }));
    $("dial-reserve-range").addEventListener("input", (e) => { state.dialReservePct = Number(e.target.value); state.dialDirty = true; renderDial(); });
    $("dial-idle-input").addEventListener("input", (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) state.dialIdleSecs = v; state.dialDirty = true; renderDial(); });
    $("dial-idle-input").addEventListener("keydown", (e) => { if (!isImeComposing(e) && e.key === "Enter") { e.preventDefault(); applyIdleDial(); } });
    $("btn-dial-apply").addEventListener("click", applyIdleDial);

    $("btn-ws-create-toggle").addEventListener("click", () => togglePanel("ws-create-panel", "btn-ws-create-toggle"));
    $("btn-ws-create-close").addEventListener("click", () => togglePanel("ws-create-panel", "btn-ws-create-toggle", false));
    $("btn-ws-spawn").addEventListener("click", spawnWorkspace);
    document.querySelectorAll("[data-ws-backend]").forEach((btn) => btn.addEventListener("click", () => {
      state.wsBackend = btn.getAttribute("data-ws-backend") || "piped_interactive";
      document.querySelectorAll("[data-ws-backend]").forEach((b) => { b.classList.toggle("is-selected", b === btn); b.setAttribute("aria-pressed", String(b === btn)); });
    }));
    $("ws-parallel-input").addEventListener("keydown", (e) => { if (!isImeComposing(e) && e.key === "Enter") { e.preventDefault(); sendParallelInput(); } });
    $("btn-ws-send").addEventListener("click", sendParallelInput);
    $("ws-grid").addEventListener("change", (e) => {
      const cb = e.target.closest("[data-ws-select]");
      if (cb) { const id = Number(cb.getAttribute("data-ws-select")); if (cb.checked) state.selectedWsIds.add(id); else state.selectedWsIds.delete(id); }
    });
    $("ws-grid").addEventListener("click", (e) => { const btn = e.target.closest("[data-ws-close]"); if (btn) closeWorkspace(Number(btn.getAttribute("data-ws-close"))); });

    $("btn-port-alloc").addEventListener("click", allocFreePort);
    $("btn-port-proxy-toggle").addEventListener("click", () => togglePanel("port-proxy-panel", "btn-port-proxy-toggle"));
    $("btn-port-proxy-close").addEventListener("click", () => togglePanel("port-proxy-panel", "btn-port-proxy-toggle", false));
    $("btn-proxy-start").addEventListener("click", startPortProxy);
    $("ports-list").addEventListener("click", (e) => { const btn = e.target.closest("[data-port-stop]"); if (btn) stopPortProxy(Number(btn.getAttribute("data-port-stop"))); });

    document.querySelectorAll("[data-setting]").forEach((el) => {
      const key = el.getAttribute("data-setting");
      el.addEventListener("input", () => {
        const num = Number(el.value);
        if (el.value !== "" && Number.isFinite(num)) {
          state.draftSettings[key] = num;
          if (state.invalidFields.has(key)) validateNumericField(key, el.value);
          if (key === "font_scale_pct" && window.DaehanA11y) window.DaehanA11y.applySettings(state.draftSettings);
        }
        renderDirtyBar();
      });
      el.addEventListener("blur", () => validateNumericField(key, el.value));
      el.addEventListener("keydown", (e) => { if (!isImeComposing(e) && e.key === "Enter") { e.preventDefault(); if (validateNumericField(key, el.value)) saveSettings(); } });
    });
    document.querySelectorAll("[data-setting-bool]").forEach((btn) => btn.addEventListener("click", () => { const k = btn.getAttribute("data-setting-bool"); state.draftSettings[k] = !state.draftSettings[k]; renderSettingsForm(); }));
    document.querySelectorAll("[data-setting-enum]").forEach((btn) => btn.addEventListener("click", () => { if (!btn.disabled) { state.draftSettings[btn.getAttribute("data-setting-enum")] = btn.getAttribute("data-value"); renderSettingsForm(); } }));
    $("btn-settings-save").addEventListener("click", saveSettings);
    $("btn-settings-revert").addEventListener("click", revertSettings);
    $("btn-settings-reset").addEventListener("click", resetSettings);

    document.body.addEventListener("click", (e) => {
      const act = e.target.closest("[data-action]");
      if (!act) return;
      const kind = act.getAttribute("data-action");
      if (kind === "retry-connect") refreshAll(true);
      else if (kind === "dismiss-error") hideErrorBanner();
      else if (kind === "open-ws-create") togglePanel("ws-create-panel", "btn-ws-create-toggle", true);
      else if (kind === "set-bearer-token") {
        const entered = window.prompt("Saebyeok RBAC Bearer 토큰(sbt_ 또는 dht_)을 입력해 주시기 바랍니다.", readBearerToken());
        if (entered !== null) { saveBearerToken(entered); refreshAll(true); }
      }
    });
    window.addEventListener("keydown", (e) => {
      if (!isImeComposing(e) && e.key === "Escape") {
        togglePanel("ws-create-panel", "btn-ws-create-toggle", false);
        togglePanel("port-proxy-panel", "btn-port-proxy-toggle", false);
      }
    });
  }

  function handleLocationHash() {
    const raw = (location.hash || "").replace(/^#/, "");
    if (!raw) return false;
    let tokFound = false, viewTarget = "";
    raw.split("&").forEach((part) => {
      if (part.startsWith("token=")) { saveBearerToken(decodeURIComponent(part.slice(6))); tokFound = true; }
      else if (part === "models" || part === "settings" || part === "deck") viewTarget = part;
      else if (/^workspace-([1-8])$/.test(part)) { viewTarget = "deck"; }
    });
    if (tokFound) {
      const cleanHash = viewTarget && viewTarget !== "deck" ? `#${viewTarget}` : "";
      try { history.replaceState(null, "", location.pathname + location.search + cleanHash); } catch (_) {}
    }
    if (viewTarget) setActiveView(viewTarget, false);
    const wsMatch = raw.match(/(?:^|&)workspace-([1-8])(?:&|$)/);
    if (wsMatch) {
      const wsId = wsMatch[1];
      announce(`워크스페이스 WS${wsId}로 이동`, `Focused workspace WS${wsId}`);
      window.setTimeout(() => {
        const card = document.querySelector(`[data-workspace-id="${wsId}"], #ws-row-${wsId}, #workspace-${wsId}`);
        if (card && typeof card.scrollIntoView === "function") {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          if (typeof card.focus === "function") card.focus();
        }
      }, 120);
    }
    return tokFound;
  }

  function setSetting(key, val, persist) {
    if (!(key in DEFAULT_SETTINGS) || key === "seat0_human_preempt") return;
    state.draftSettings[key] = val;
    renderSettingsForm();
    if (persist && state.connected) saveSettings();
  }

  function setDialPreset(pct) {
    const v = Math.max(12, Math.min(80, Math.round(Number(pct) || 12)));
    setActiveView("deck");
    state.dialReservePct = v; state.dialDirty = true; renderDial();
    announce(`유보율 프리셋 ${v}% 선택됨`, `Selected ${v}% reserve preset`);
    if (state.connected) applyIdleDial();
  }

  window.DAEHAN_UI = {
    apiFetch, apiBase, esc, fmtInt, fmtFixed, isImeComposing, showErrorBanner, hideErrorBanner, reportApiError,
    isConnected: () => state.connected, isFileProtocol, refreshAll, setActiveView,
    getSettings: () => ({ ...state.draftSettings }), setSetting, setDialPreset,
    onRefresh: (fn) => refreshListeners.push(fn),
    onViewChange: (fn) => viewListeners.push(fn),
  };

  function init() {
    handleLocationHash();
    window.addEventListener("hashchange", () => { if (handleLocationHash()) refreshAll(true); });
    bindEvents(); applyQueryStateIfPresent(); renderAll();
    if (!isFileProtocol() && !state.simState) {
      refreshAll(false);
      state.pollTimer = window.setInterval(() => { if (!document.hidden && !state.simState) refreshAll(false); }, 4000);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
