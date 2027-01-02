/* DAEHAN OS v4.2 — Compositor WS1..WS8 PiP Takeover/Handback, Guided OOBE & Quant Comparison Calculator */
(function () {
  "use strict";

  const UI = window.DAEHAN_UI;
  if (!UI) return;

  const $ = (id) => document.getElementById(id);
  const DEFAULT_SLOTS = Array.from({ length: 8 }, (_, idx) => ({
    workspace_id: idx + 1, attached: false, status: "detached", seat_owner: "AiParallel",
    lease_epoch: 1, last_frame_ms: 0, blackout_active: false, pip_width: 640, pip_height: 360,
    pip_fps: 0, takeover_latency_ms: 0, efference_baseline_epoch: 0,
  }));

  const cState = {
    comp: null, fovea: null, oobe: null, quant: null,
    slots: DEFAULT_SLOTS.map((s) => ({ ...s })),
    busyWs: new Set(), quantBusy: false, paramsB: 35, targetVramGib: 12,
  };

  function announceLive(koMsg, enMsg) {
    if (UI && typeof UI.announce === "function") return UI.announce(koMsg, enMsg);
    if (window.DaehanA11y && typeof window.DaehanA11y.announce === "function") return window.DaehanA11y.announce(koMsg, enMsg);
    const reg = $("a11y-live-region");
    if (reg && koMsg) { reg.textContent = ""; window.requestAnimationFrame(() => { reg.textContent = koMsg; }); }
  }

  function isHumanOwner(owner) {
    const norm = String(owner || "").toLowerCase();
    return norm === "humantakeover" || norm === "human_takeover";
  }

  function fmtFrameTime(ms) {
    const n = Number(ms);
    if (!Number.isFinite(n) || n <= 0) return "프레임 대기";
    const d = new Date(n), pad = (x) => String(x).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function mountMarkup() {
    const pipHost = $("comp-pip-mount");
    if (pipHost) {
      pipHost.innerHTML = `<section id="sec-comp-pip" class="deck-section optic-surface" aria-labelledby="comp-pip-title">
        <div class="ext-block">
          <div class="section-head">
            <div>
              <h2 id="comp-pip-title">컴포지터 PiP · 1클릭 제어권 전환 (WS1–WS8)</h2>
              <p class="section-sub">daehan-comp 작업장 PiP 상태, 10ms 미만 사용자 제어권 인수/반환 및 Multi-WS Fovea 예산을 관제합니다.</p>
            </div>
            <div class="section-actions">
              <span id="comp-attach-pill" class="status-pill status-stale" data-ui-status="stale"><span class="status-dot" aria-hidden="true"></span><span id="comp-attach-text">컴포지터 미연결</span></span>
              <button id="comp-pip-refresh" type="button" class="btn btn-quiet btn-xs" data-ui-exempt>새로고침</button>
            </div>
          </div>
          <div class="ext-bench-strip">
            <div class="tier-cell"><div class="tier-label">컴포지터 부착 · 스캔아웃</div><div id="comp-sum-status" class="tier-value numeric">컴포지터 미연결</div><div id="comp-sum-scanout" class="tier-meta">daehan-comp 소켓 대기</div></div>
            <div class="tier-cell"><div class="tier-label">좌석 소유권 · 임대 에포크</div><div id="comp-sum-owner" class="tier-value numeric">-- · 미연결</div><div id="comp-sum-epoch" class="tier-meta">전환 지연 · 원심복사 대기</div></div>
            <div class="tier-cell"><div class="tier-label">Fovea GPU 점유 · Quiesce</div><div id="comp-sum-fovea" class="tier-value numeric">-- · 미연결</div><div id="comp-sum-resync" class="tier-meta">기준선 재동기화 1500 ms · 0 FPS</div></div>
          </div>
          <div id="comp-pip-grid" class="ledger-list" role="list" aria-label="WS1에서 WS8 컴포지터 PiP 제어 목록"></div>
        </div>

        <div id="sec-oobe-guide" class="ext-block ext-block-divided" aria-labelledby="oobe-guide-title">
          <div class="section-head">
            <div>
              <h2 id="oobe-guide-title">초기 설정 가이드 (OOBE 4단계 점검)</h2>
              <p class="section-sub">호스트 프로파일 감지, 로컬 모델 준비, seat0·GuardHarness 안전 검증 및 접근성·Ubuntu 기본값 상태를 점검합니다.</p>
            </div>
            <div class="section-actions">
              <span id="oobe-progress-pill" class="status-pill status-stale"><span class="status-dot" aria-hidden="true"></span><span id="oobe-progress-text">OFFLINE · 미연결</span></span>
              <button id="oobe-refresh-btn" type="button" class="btn btn-quiet btn-xs" data-ui-exempt>다시 점검</button>
            </div>
          </div>
          <div id="oobe-host-note" class="inline-note numeric">로컬 OS 버스 연결 시 4단계 준비 상태를 자동으로 검증합니다.</div>
          <div id="oobe-steps-list" class="ledger-list"><div class="ledger-empty">OFFLINE · 미연결 · OOBE 점검 대기</div></div>
        </div>
      </section>`;
    }

    let quantHost = $("comp-quant-mount");
    const modelsStack = document.querySelector("#view-models .models-stack");
    if (modelsStack) {
      if (!quantHost) { quantHost = document.createElement("div"); quantHost.id = "comp-quant-mount"; }
      quantHost.hidden = false;
      modelsStack.appendChild(quantHost);
    }
    if (quantHost) {
      quantHost.innerHTML = `<section id="sec-quant-calc" class="deck-section optic-surface" aria-labelledby="quant-calc-title">
        <div class="section-head">
          <div>
            <h2 id="quant-calc-title">양자화 비교 계산기 (IQ4_XS · Q4_K · I8 · mixed_q4k)</h2>
            <p class="section-sub">모델 파라미터 규모와 목표 VRAM에 따라 상주 가능 여부, VRAM·RAM·디스크 용량 및 예상 tok/s를 결정론적으로 비교합니다.</p>
          </div>
          <span id="quant-rec-pill" class="status-pill status-stale"><span class="status-dot" aria-hidden="true"></span><span id="quant-rec-text">계산 대기</span></span>
        </div>
        <div class="preset-row" role="group" aria-label="파라미터 규모 및 VRAM 프리셋">
          <button type="button" class="btn btn-quiet btn-xs" data-q-params="7" data-ui-exempt>7B</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-params="35" data-ui-exempt>35B</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-params="70" data-ui-exempt>70B</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-params="235" data-ui-exempt>235B</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-vram="8" data-ui-exempt>8 GiB VRAM</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-vram="12" data-ui-exempt>12 GiB VRAM</button>
          <button type="button" class="btn btn-quiet btn-xs" data-q-vram="24" data-ui-exempt>24 GiB VRAM</button>
        </div>
        <div class="dial-action-row">
          <div class="field-inline"><label for="quant-params-input">파라미터 규모 (B)</label><input id="quant-params-input" type="number" min="0.5" max="1000" step="0.5" value="35" class="input-field numeric" data-ui-exempt></div>
          <div class="field-inline"><label for="quant-vram-input">목표 VRAM (GiB)</label><input id="quant-vram-input" type="number" min="1" max="512" step="1" value="12" class="input-field numeric" data-ui-exempt></div>
          <button id="quant-calc-btn" type="button" class="btn btn-primary" data-ui-exempt>비교 계산</button>
        </div>
        <div id="quant-summary-note" class="inline-feedback numeric" hidden></div>
        <div class="fs-table-wrap"><table class="fs-table numeric" aria-label="양자화 포맷별 VRAM RAM 디스크 속도 비교">
          <thead><tr><th scope="col">양자화</th><th scope="col">VRAM (GiB)</th><th scope="col">RAM (GiB)</th><th scope="col">디스크 (GiB)</th><th scope="col">예상 속도</th><th scope="col">상주 여부</th><th scope="col">권장</th></tr></thead>
          <tbody id="quant-table-body"><tr><td colspan="7" class="fs-empty">비교 계산을 실행하면 IQ4_XS · Q4_K · I8 · mixed_q4k 행렬이 표시됩니다.</td></tr></tbody>
        </table></div>
      </section>`;
    }
  }

  function renderCompPip() {
    const online = UI.isConnected(), comp = cState.comp, fv = cState.fovea;
    const pill = $("comp-attach-pill"), pillTxt = $("comp-attach-text"), grid = $("comp-pip-grid");
    if (!pill || !grid) return;

    const attached = Boolean(online && comp && comp.attached);
    pill.classList.remove("status-ok", "status-warn", "status-stale");
    if (!online) {
      pill.classList.add("status-stale"); pill.setAttribute("data-ui-status", "stale");
      pillTxt.textContent = "컴포지터 미연결"; $("comp-sum-status").textContent = "컴포지터 미연결";
      $("comp-sum-scanout").textContent = "OFFLINE · 루프백 버스 대기";
      $("comp-sum-owner").textContent = "-- · 미연결"; $("comp-sum-epoch").textContent = "임대 에포크 · 지연 대기";
      $("comp-sum-fovea").textContent = "-- · 미연결"; $("comp-sum-resync").textContent = "기준선 재동기화 1500 ms · 0 FPS";
    } else {
      const fps = Number(comp && comp.pip_fps) || 0;
      pill.classList.add(attached ? "status-ok" : "status-stale");
      pill.setAttribute("data-ui-status", attached ? "ok" : "stale");
      pillTxt.textContent = attached ? `컴포지터 연결됨 · ${fps} FPS` : "컴포지터 미연결";
      $("comp-sum-status").textContent = attached ? `연결됨 · ${fps} FPS` : "컴포지터 미연결";
      $("comp-sum-scanout").textContent = comp && comp.direct_scanout ? "Direct Scanout 활성" : (attached ? "합성 PiP 경로 활성" : "소켓 미감지 (제어권 상태만 관리)");
      const ownerKo = comp && isHumanOwner(comp.seat_owner) ? "사용자 제어" : "AI 병렬";
      const ep = comp ? Number(comp.lease_epoch) || 1 : 1;
      const lat = comp && Number.isFinite(Number(comp.takeover_latency_ms)) ? Number(comp.takeover_latency_ms).toFixed(2) : "0.00";
      $("comp-sum-owner").textContent = `${ownerKo} · E${ep}`;
      $("comp-sum-epoch").textContent = `최근 전환 ${lat} ms · 리셋 ${Number(comp && comp.efference_resets) || 0}회`;
      const gpuPct = fv && Number.isFinite(Number(fv.gpu_share_pct)) ? Number(fv.gpu_share_pct).toFixed(2) : "0.00";
      const quiesced = Boolean(fv && fv.quiesced);
      const resync = fv && Number.isFinite(Number(fv.resync_interval_ms)) ? Number(fv.resync_interval_ms) : 1500;
      $("comp-sum-fovea").textContent = quiesced ? "0.00% · Quiesced" : `${gpuPct}% / 5.0%`;
      $("comp-sum-resync").textContent = `${fv && fv.game_mode_active ? "게임 모드 정지 · " : ""}재동기화 ${resync} ms · Super+Alt+1..8`;
    }

    grid.innerHTML = cState.slots.map((slot) => {
      const id = Math.max(1, Math.min(8, Number(slot.workspace_id || slot.id) || 1));
      const human = isHumanOwner(slot.seat_owner), busy = cState.busyWs.has(id);
      const ownerBadge = human ? '<span class="active-tag">사용자 제어</span>' : '<span class="tag-chip">AI 병렬</span>';
      const blackoutBadge = slot.blackout_active ? '<span class="pin-tag">암호 ROI 차단</span>' : "";
      const attachTag = attached ? `<span class="tag-chip numeric">${Number(slot.pip_fps) || 60} FPS</span>` : '<span class="tag-chip">미연결</span>';
      const actBtn = human
        ? `<button type="button" class="btn btn-quiet btn-xs" data-comp-handback="${id}" ${busy ? "disabled" : ""} data-ui-exempt>${busy ? "반환 중..." : "AI로 반환"}</button>`
        : `<button type="button" class="btn btn-primary btn-xs" data-comp-takeover="${id}" ${busy ? "disabled" : ""} data-ui-exempt>${busy ? "인수 중..." : "제어권 인수"}</button>`;
      const latTxt = Number(slot.takeover_latency_ms) > 0 ? `${Number(slot.takeover_latency_ms).toFixed(2)} ms` : "--";
      return `<article id="workspace-${id}" class="ledger-row" role="listitem" tabindex="-1" data-workspace-id="${id}" aria-label="워크스페이스 WS${id} PiP 제어 행">
        <div class="ledger-primary">
          <div class="model-row-head"><span class="model-row-id numeric">WS${id}</span>${ownerBadge}${blackoutBadge}${attachTag}</div>
          <span class="ledger-sub numeric">epoch ${Number(slot.lease_epoch) || 1} · ${Number(slot.pip_width) || 640}×${Number(slot.pip_height) || 360} · 인수 ${UI.esc(latTxt)} · ${UI.esc(fmtFrameTime(slot.last_frame_ms))}</span>
        </div>
        <div class="model-row-actions"><button type="button" class="btn btn-quiet btn-xs" data-comp-pip-probe="${id}" ${busy ? "disabled" : ""} data-ui-exempt>PiP</button>${actBtn}</div>
      </article>`;
    }).join("");
  }

  function renderOobe() {
    const pill = $("oobe-progress-pill"), txt = $("oobe-progress-text"), hostNote = $("oobe-host-note"), listEl = $("oobe-steps-list");
    if (!pill || !listEl) return;
    pill.classList.remove("status-ok", "status-warn", "status-stale");
    if (!UI.isConnected() || !cState.oobe) {
      pill.classList.add("status-stale"); txt.textContent = "OFFLINE · 미연결";
      if (hostNote) hostNote.textContent = "로컬 OS 버스 연결 시 4단계 준비 상태를 자동으로 검증합니다.";
      listEl.innerHTML = '<div class="ledger-empty">OFFLINE · 미연결 · OOBE 점검 대기</div>';
      return;
    }
    const o = cState.oobe, done = Number(o.completed_steps) || 0, total = Number(o.total_steps) || 4;
    pill.classList.add(o.ready ? "status-ok" : "status-warn");
    txt.textContent = o.ready ? `${done} / ${total} 준비 완료` : `${done} / ${total} 완료`;
    if (hostNote && o.host_summary) {
      const h = o.host_summary;
      hostNote.textContent = `감지 호스트: ${h.os || "--"} · ${h.cpu_isa || "--"} · ${Number(h.logical_threads) || 0}T · ${h.profile_persisted ? "host_profile.json 저장됨" : "실시간 프로파일"}`;
    }
    const viewLabels = { deck: "관제 데크", models: "모델 허브", settings: "통합 설정" };
    listEl.innerHTML = (Array.isArray(o.steps) ? o.steps : []).map((st) => {
      const tag = st.completed ? '<span class="active-tag">완료</span>' : (st.status === "hint" ? '<span class="pin-tag">안내</span>' : '<span class="tag-chip">필요</span>');
      const targetView = String(st.action_view || "settings");
      return `<div class="ledger-row"><div class="ledger-primary"><div class="model-row-head"><span class="tag-chip numeric">${Number(st.step) || 0}단계</span>${tag}<span class="ledger-title">${UI.esc(st.title_ko || st.id || "")}</span></div><span class="ledger-sub">${UI.esc(st.detail_ko || "")}</span></div><button type="button" class="btn btn-quiet btn-xs" data-oobe-nav="${UI.esc(targetView)}" data-ui-exempt>${UI.esc(viewLabels[targetView] || "이동")}</button></div>`;
    }).join("");
  }

  function renderQuant() {
    const pill = $("quant-rec-pill"), txt = $("quant-rec-text"), note = $("quant-summary-note"), tbody = $("quant-table-body"), btn = $("quant-calc-btn");
    if (!tbody || !pill) return;
    if (btn) { btn.disabled = cState.quantBusy; btn.textContent = cState.quantBusy ? "계산 중..." : "비교 계산"; }
    pill.classList.remove("status-ok", "status-stale");
    if (!cState.quant) {
      pill.classList.add("status-stale"); txt.textContent = UI.isConnected() ? "계산 대기" : "OFFLINE · 미연결";
      if (note) note.hidden = true;
      tbody.innerHTML = `<tr><td colspan="7" class="fs-empty">${UI.isConnected() ? "파라미터 규모와 목표 VRAM을 입력한 뒤 '비교 계산'을 눌러 주십시오." : "OFFLINE · 미연결 — 로컬 제어 서버 연결 후 양자화 비교 계산을 실행할 수 있습니다."}</td></tr>`;
      return;
    }
    const q = cState.quant;
    pill.classList.add("status-ok"); txt.textContent = `권장: ${q.recommended_quant || "--"}`;
    if (note) {
      note.textContent = `${Number(q.params_b).toFixed(1)}B 모델 · 목표 VRAM ${Number(q.target_vram_gib).toFixed(1)} GiB (실가용 ${Number(q.usable_vram_gib).toFixed(2)} GiB, 12% 유보 반영)`;
      note.hidden = false;
    }
    tbody.innerHTML = (Array.isArray(q.comparisons) ? q.comparisons : []).map((row) => {
      const recBadge = row.recommended ? '<span class="active-tag">추천</span>' : '<span class="inline-note">-</span>';
      const fitBadge = row.fits_resident ? '<span class="active-tag">VRAM 상주</span>' : '<span class="tag-chip">GPU+RAM 분산</span>';
      return `<tr class="fs-row${row.recommended ? " is-selected" : ""}"><td><strong>${UI.esc(row.quant || "")}</strong><div class="ledger-sub">${UI.esc(row.quality_note_ko || "")}</div></td><td>${Number(row.vram_gib).toFixed(2)} GiB</td><td>${Number(row.ram_gib).toFixed(2)} GiB</td><td>${Number(row.disk_gib).toFixed(2)} GiB</td><td>${Number(row.est_tok_s).toFixed(1)} tok/s</td><td>${fitBadge}</td><td>${recBadge}</td></tr>`;
    }).join("");
  }

  function applyCompData(data) {
    cState.comp = data;
    if (data && Array.isArray(data.workspaces) && data.workspaces.length === 8) cState.slots = data.workspaces.map((w) => ({ ...w }));
  }

  async function refreshCompAndOobe() {
    if (!UI.isConnected()) {
      cState.comp = cState.fovea = cState.oobe = null;
      cState.slots = DEFAULT_SLOTS.map((s) => ({ ...s }));
      renderCompPip(); renderOobe(); renderQuant(); return;
    }
    const [compRes, fovRes, oobeRes] = await Promise.all([
      UI.apiFetch("/v1/os/compositor"), UI.apiFetch("/v1/os/vision/fovea"), UI.apiFetch("/v1/os/oobe/status"),
    ]);
    if (compRes.ok && compRes.data) applyCompData(compRes.data);
    if (fovRes.ok && fovRes.data) cState.fovea = fovRes.data;
    if (oobeRes.ok && oobeRes.data) cState.oobe = oobeRes.data;
    renderCompPip(); renderOobe(); renderQuant();
  }

  async function probeWorkspacePip(wsId) {
    if (!UI.isConnected() && UI.isFileProtocol()) {
      return UI.showErrorBanner("오프라인 상태에서는 PiP 상태를 조회할 수 없습니다", "로컬 제어 서버에 연결되지 않았습니다.", "데몬을 실행한 뒤 새로고침하여 연결해 주시기 바랍니다.");
    }
    cState.busyWs.add(wsId); renderCompPip();
    const res = await UI.apiFetch(`/v1/os/workspaces/${wsId}/pip`);
    cState.busyWs.delete(wsId);
    if (!res.ok || !res.data) { renderCompPip(); return UI.reportApiError(res, `WS${wsId} PiP 조회에 실패했습니다`); }
    cState.slots[wsId - 1] = { ...cState.slots[wsId - 1], ...res.data };
    announceLive(`WS${wsId} PiP 상태 갱신 완료`, `Refreshed WS${wsId} PiP status`);
    renderCompPip();
  }

  async function triggerSeatTransition(wsId, action) {
    if (cState.busyWs.has(wsId)) return;
    if (!UI.isConnected() && UI.isFileProtocol()) {
      return UI.showErrorBanner("오프라인 상태에서는 제어권을 전환할 수 없습니다", "로컬 OS 제어 서버에 연결되지 않았습니다.", "daehanctl 데몬 연결 후 다시 시도해 주시기 바랍니다.");
    }
    cState.busyWs.add(wsId); renderCompPip();
    const res = await UI.apiFetch(`/v1/os/workspaces/${wsId}/${action}`, { method: "POST", body: "{}" });
    cState.busyWs.delete(wsId);
    if (!res.ok || !res.data) { renderCompPip(); return UI.reportApiError(res, `WS${wsId} 제어권 전환에 실패했습니다`); }
    UI.hideErrorBanner();
    if (action === "takeover") {
      announceLive(`WS${wsId} 사용자 제어권 인수 완료 (epoch ${res.data.lease_epoch}, ${Number(res.data.takeover_latency_ms || 0).toFixed(2)} ms)`, `Took over WS${wsId}`);
    } else {
      announceLive(`WS${wsId} AI 제어권 반환 및 원심복사 기준선 초기화 완료`, `Handed back WS${wsId} to AI`);
    }
    await refreshCompAndOobe();
  }

  async function runQuantEstimate() {
    if (cState.quantBusy) return;
    const pIn = $("quant-params-input"), vIn = $("quant-vram-input");
    const paramsB = Number(pIn ? pIn.value : cState.paramsB), vramGib = Number(vIn ? vIn.value : cState.targetVramGib);
    if (!Number.isFinite(paramsB) || paramsB < 0.5 || paramsB > 1000) {
      return UI.showErrorBanner("파라미터 규모 범위 오류", "params_b는 0.5에서 1000 사이의 숫자여야 합니다.", "올바른 모델 규모(B)를 입력한 뒤 다시 계산해 주시기 바랍니다.");
    }
    if (!Number.isFinite(vramGib) || vramGib < 1 || vramGib > 512) {
      return UI.showErrorBanner("목표 VRAM 범위 오류", "target_vram_gib은 1에서 512 GiB 사이여야 합니다.", "올바른 VRAM 용량(GiB)을 입력한 뒤 다시 계산해 주시기 바랍니다.");
    }
    if (!UI.isConnected() && UI.isFileProtocol()) {
      return UI.showErrorBanner("오프라인 상태에서는 양자화 비교를 실행할 수 없습니다", "로컬 제어 서버에 연결되지 않았습니다.", "daehanctl 데몬 연결 후 다시 계산해 주시기 바랍니다.");
    }
    cState.paramsB = paramsB; cState.targetVramGib = vramGib; cState.quantBusy = true; renderQuant();
    const res = await UI.apiFetch("/v1/os/models/estimate-quant", { method: "POST", body: JSON.stringify({ params_b: paramsB, target_vram_gib: vramGib }) });
    cState.quantBusy = false;
    if (!res.ok || !res.data) { renderQuant(); return UI.reportApiError(res, "양자화 비교 계산에 실패했습니다"); }
    cState.quant = res.data; UI.hideErrorBanner(); renderQuant();
    announceLive(`양자화 비교 완료: 권장 포맷 ${res.data.recommended_quant}`, `Quant estimate complete: ${res.data.recommended_quant}`);
  }

  function bindEvents() {
    if ($("comp-pip-refresh")) $("comp-pip-refresh").addEventListener("click", refreshCompAndOobe);
    if ($("oobe-refresh-btn")) $("oobe-refresh-btn").addEventListener("click", refreshCompAndOobe);
    if ($("comp-pip-grid")) $("comp-pip-grid").addEventListener("click", (e) => {
      const to = e.target.closest("[data-comp-takeover]");
      if (to) return triggerSeatTransition(Number(to.getAttribute("data-comp-takeover")), "takeover");
      const hb = e.target.closest("[data-comp-handback]");
      if (hb) return triggerSeatTransition(Number(hb.getAttribute("data-comp-handback")), "handback");
      const pr = e.target.closest("[data-comp-pip-probe]");
      if (pr) return probeWorkspacePip(Number(pr.getAttribute("data-comp-pip-probe")));
    });
    if ($("oobe-steps-list")) $("oobe-steps-list").addEventListener("click", (e) => {
      const nav = e.target.closest("[data-oobe-nav]");
      if (!nav) return;
      const view = nav.getAttribute("data-oobe-nav") || "deck";
      UI.setActiveView(view); announceLive(`OOBE 안내 화면으로 이동: ${view}`, `Navigated to ${view}`);
    });
    if ($("sec-quant-calc")) $("sec-quant-calc").addEventListener("click", (e) => {
      const pBtn = e.target.closest("[data-q-params]");
      if (pBtn && $("quant-params-input")) { $("quant-params-input").value = pBtn.getAttribute("data-q-params"); return runQuantEstimate(); }
      const vBtn = e.target.closest("[data-q-vram]");
      if (vBtn && $("quant-vram-input")) { $("quant-vram-input").value = vBtn.getAttribute("data-q-vram"); return runQuantEstimate(); }
    });
    if ($("quant-calc-btn")) $("quant-calc-btn").addEventListener("click", runQuantEstimate);
    ["quant-params-input", "quant-vram-input"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("keydown", (e) => { if (!UI.isImeComposing(e) && e.key === "Enter") { e.preventDefault(); runQuantEstimate(); } });
    });
  }

  function init() {
    mountMarkup(); bindEvents(); renderCompPip(); renderOobe(); renderQuant();
    UI.onRefresh(() => { refreshCompAndOobe(); });
    UI.onViewChange((view) => { if (view === "models" && UI.isConnected() && !cState.quant) runQuantEstimate(); });
  }

  window.DaehanCompPip = { refresh: refreshCompAndOobe, estimateQuant: runQuantEstimate };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
