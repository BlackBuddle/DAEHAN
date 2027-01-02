/* DAEHAN OS v4.2 Model Hub — Registry, Header Inspector, GGUF/Safetensors Import & Live Job Queue */
(function () {
  "use strict";

  const UI = window.DAEHAN_UI;
  if (!UI) return;

  const $ = (id) => document.getElementById(id);
  const mState = {
    loaded: [],
    registryPath: "",
    pinnedId: "",
    activeModelId: "",
    activeModelPath: "",
    entries: [],
    jobs: [],
    busy: false,
    inspectResult: null,
    unloadConfirm: false,
    purgeTargetId: "",
    purgeBusy: false,
    mode: "mmap",
    weightQuant: "iq4_xs",
    trunkQuant: "iq4_xs",
    pleQuant: "nf4",
    autoRegister: true,
    jobPollTimer: null,
  };

  function mountMarkup() {
    const host = $("view-models");
    if (!host) return;
    host.innerHTML = `
      <div class="models-stack">
        <div class="settings-header">
          <div>
            <h1>모델 허브</h1>
            <p class="section-sub">실행 중인 모델 핫스왑·언로드, 로컬 모델 스캔·고정 및 GGUF·Safetensors 무변환·네이티브 임포트를 제어합니다.</p>
          </div>
          <span id="mh-conn-pill" class="status-pill status-stale">
            <span class="status-dot" aria-hidden="true"></span>
            <span id="mh-conn-text">OFFLINE · 미연결</span>
          </span>
        </div>

        <div class="models-top-grid">
          <section class="deck-section optic-surface" data-ui-effect="tonal_elevation specular_rim">
            <div class="section-head">
              <div>
                <h2>현재 로드 모델</h2>
                <p class="section-sub">루프백 추론 엔진에 상주 중인 활성 모델입니다.</p>
              </div>
              <div class="section-actions">
                <button id="mh-unload-btn" type="button" class="btn btn-danger-quiet" data-ui-cap="model_unload_btn" data-ui-hazard="destructive">언로드</button>
              </div>
            </div>
            <div id="mh-unload-confirm" class="inline-confirm" hidden>
              <span class="inline-confirm-text">활성 모델을 VRAM에서 언로드하시겠습니까?</span>
              <button id="mh-unload-yes" type="button" class="btn btn-danger-quiet btn-xs" data-ui-exempt>확정 언로드</button>
              <button id="mh-unload-no" type="button" class="btn btn-ghost btn-xs" data-ui-exempt>취소</button>
            </div>
            <div class="model-active-meta">
              <div class="model-active-cell">
                <span class="tier-label">모델 ID</span>
                <span id="mh-active-id" class="tier-value numeric" title="--">--</span>
              </div>
              <div class="model-active-cell">
                <span class="tier-label">백엔드</span>
                <span id="mh-active-backend" class="tier-value numeric" title="--">--</span>
              </div>
              <div class="model-active-cell">
                <span class="tier-label">양자화</span>
                <span id="mh-active-quant" class="tier-value numeric">--</span>
              </div>
            </div>
            <div id="mh-active-feedback" class="inline-feedback numeric" hidden></div>
          </section>

          <section class="deck-section optic-surface" data-ui-effect="tonal_elevation specular_rim">
            <div class="section-head">
              <div>
                <h2>로컬 모델 스캔 · 레지스트리</h2>
                <p class="section-sub">목록 제외는 메타데이터만 제거하며, 디스크 완전 삭제는 모델 ID 확인 후 실제 파일을 삭제해 용량을 회수합니다.</p>
              </div>
              <span id="mh-reg-count" class="inline-note numeric">--</span>
            </div>
            <div class="model-scan-row" data-ui-field>
              <label for="mh-scan-dir" class="sr-only">스캔할 로컬 모델 디렉터리 경로</label>
              <input id="mh-scan-dir" type="text" placeholder="스캔할 디렉터리 경로 (예: /models 또는 /var/lib/daehan/models)" class="input-field numeric" data-ui-cap="model_scan_input">
              <button id="mh-scan-browse" type="button" class="btn btn-quiet" data-i18n="browse" data-ui-exempt>찾아보기</button>
              <button id="mh-scan-btn" type="button" class="btn btn-quiet" data-ui-cap="model_scan_btn">스캔</button>
            </div>
            <div id="mh-scan-note" class="inline-feedback numeric" hidden></div>
            <div id="mh-registry-list" class="model-list">
              <div class="ledger-empty">미연결 · 로컬 모델 레지스트리 대기</div>
            </div>
          </section>
        </div>

        <div class="models-bottom-grid">
          <section class="deck-section optic-surface" data-ui-effect="tonal_elevation specular_rim">
            <div class="section-head">
              <div>
                <h2>GGUF · Safetensors 임포트 · 변환 워크벤치</h2>
                <p class="section-sub">가중치를 로드하지 않고 헤더를 먼저 검사한 뒤 무변환 mmap 또는 네이티브 포맷으로 등록합니다.</p>
              </div>
              <button id="mh-vmoe-toggle" type="button" class="btn btn-quiet btn-xs" aria-expanded="false" aria-controls="mh-vmoe-panel" data-ui-cap="model_vmoe_toggle">고급 옵션</button>
            </div>

            <div class="workbench-grid">
              <div class="field-stack workbench-full" data-ui-field>
                <label for="mh-import-src">원본 모델 경로 (.gguf 또는 HuggingFace 디렉터리)</label>
                <div class="model-scan-row">
                  <input id="mh-import-src" type="text" placeholder="/models/qwen4-35b-a3b-iq4_xs.gguf" class="input-field numeric" data-ui-cap="model_import_src">
                  <button id="mh-import-src-browse" type="button" class="btn btn-quiet" data-i18n="browse" data-ui-exempt>찾아보기</button>
                  <button id="mh-inspect-btn" type="button" class="btn btn-quiet" data-ui-cap="model_inspect_btn">헤더 빠른 검사</button>
                </div>
              </div>

              <div id="mh-inspect-card" class="inspect-card workbench-full" hidden></div>

              <div class="field-stack workbench-full" data-ui-field>
                <label for="mh-import-out">출력 디렉터리 경로</label>
                <div class="model-scan-row">
                  <input id="mh-import-out" type="text" placeholder="/var/lib/daehan/models/qwen4-iq4" class="input-field numeric" data-ui-cap="model_import_out">
                  <button id="mh-import-out-browse" type="button" class="btn btn-quiet" data-i18n="browse" data-ui-exempt>찾아보기</button>
                </div>
              </div>

              <div class="field-stack">
                <span class="field-label-text">임포트 모드</span>
                <div class="segment-group" role="group" aria-label="임포트 모드">
                  <button type="button" class="btn btn-segment is-selected" data-mh-mode="mmap" aria-pressed="true" data-ui-cap="model_mode_mmap">GGUF 무변환</button>
                  <button type="button" class="btn btn-segment" data-mh-mode="native" aria-pressed="false" data-ui-cap="model_mode_native">DAEHAN 변환</button>
                  <button type="button" class="btn btn-segment" data-mh-mode="vision" aria-pressed="false" data-ui-cap="model_mode_vision">Vision</button>
                </div>
              </div>

              <div class="field-stack" data-ui-field>
                <label for="mh-hot-ratio">Hot 가중치 비율 (0.05–1.0)</label>
                <input id="mh-hot-ratio" type="number" min="0.05" max="1.0" step="0.05" value="0.25" class="input-field numeric" data-ui-cap="model_hot_ratio">
              </div>

              <div class="field-stack">
                <span class="field-label-text">가중치 양자화 (weight_quant)</span>
                <div class="segment-group" role="group" aria-label="가중치 양자화">
                  <button type="button" class="btn btn-segment is-selected" data-mh-wq="iq4_xs" aria-pressed="true" data-ui-cap="model_wq_iq4">IQ4_XS</button>
                  <button type="button" class="btn btn-segment" data-mh-wq="q4_k" aria-pressed="false" data-ui-cap="model_wq_q4k">Q4_K</button>
                  <button type="button" class="btn btn-segment" data-mh-wq="i8" aria-pressed="false" data-ui-cap="model_wq_i8">I8</button>
                </div>
              </div>

              <div class="field-stack">
                <span class="field-label-text">트렁크 양자화 (trunk_quant)</span>
                <div class="segment-group" role="group" aria-label="트렁크 양자화">
                  <button type="button" class="btn btn-segment is-selected" data-mh-tq="iq4_xs" aria-pressed="true" data-ui-cap="model_tq_iq4">IQ4_XS</button>
                  <button type="button" class="btn btn-segment" data-mh-tq="q4_k" aria-pressed="false" data-ui-cap="model_tq_q4k">Q4_K</button>
                  <button type="button" class="btn btn-segment" data-mh-tq="i8" aria-pressed="false" data-ui-cap="model_tq_i8">I8</button>
                  <button type="button" class="btn btn-segment" data-mh-tq="mixed_q4k" aria-pressed="false" data-ui-cap="model_tq_mixed">Mixed</button>
                </div>
              </div>

              <div id="mh-vmoe-panel" class="vmoe-box workbench-full" hidden>
                <div class="field-stack">
                  <span class="field-label-text">PLE 양자화 (ple_quant)</span>
                  <div class="segment-group" role="group" aria-label="PLE 양자화">
                    <button type="button" class="btn btn-segment is-selected" data-mh-ple="nf4" aria-pressed="true" data-ui-exempt>NF4</button>
                    <button type="button" class="btn btn-segment" data-mh-ple="i8" aria-pressed="false" data-ui-exempt>I8</button>
                  </div>
                </div>
                <div class="field-stack" data-ui-field>
                  <label for="mh-vmoe-exp">Virtual-MoE 전문가 수 (0=비활성)</label>
                  <input id="mh-vmoe-exp" type="number" min="0" max="64" step="1" value="0" class="input-field numeric" data-ui-exempt>
                </div>
                <div class="field-stack" data-ui-field>
                  <label for="mh-vmoe-topk">Virtual-MoE Top-K (1–8)</label>
                  <input id="mh-vmoe-topk" type="number" min="1" max="8" step="1" value="2" class="input-field numeric" data-ui-exempt>
                </div>
                <div class="field-stack">
                  <span class="field-label-text">완료 후 자동 등록</span>
                  <button id="mh-auto-reg" type="button" role="switch" aria-checked="true" class="switch-btn is-on" data-ui-exempt>
                    <span class="switch-track"><span class="switch-knob"></span></span>
                    <span class="switch-label">활성</span>
                  </button>
                </div>
              </div>
            </div>

            <div class="drawer-footer">
              <button id="mh-import-submit" type="button" class="btn btn-primary" data-ui-cap="model_import_submit">임포트·변환 시작</button>
            </div>
          </section>

          <section class="deck-section optic-surface" data-ui-effect="tonal_elevation specular_rim">
            <div class="section-head">
              <div>
                <h2>실시간 변환 작업 큐</h2>
                <p class="section-sub">동시 변환은 1건으로 제한되며 실행 중 2초마다 갱신합니다.</p>
              </div>
              <button id="mh-jobs-refresh" type="button" class="btn btn-quiet btn-xs" data-ui-cap="model_jobs_refresh">새로고침</button>
            </div>
            <div id="mh-jobs-list" class="model-list">
              <div class="ledger-empty">미연결 · 작업 큐 대기</div>
            </div>
          </section>
        </div>
      </div>
    `;
  }

  function formatDuration(ms) {
    const n = Math.max(0, Number(ms) || 0);
    return n >= 1000 ? `${(n / 1000).toFixed(1)}초` : `${Math.round(n)}ms`;
  }

  function formatBytes(bytes, allowZero) {
    if (bytes === null || bytes === undefined || bytes === "") return "--";
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0 || (!allowZero && n === 0)) return "--";
    if (n >= 1073741824) return `${(n / 1073741824).toFixed(2)} GiB`;
    if (n >= 1048576) return `${(n / 1048576).toFixed(1)} MiB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
    return `${Math.round(n)} B`;
  }

  function isEntryActive(entry) {
    const id = String(entry.model_id || entry.id || "");
    const path = String(entry.path || "");
    const loadedId = mState.loaded[0] ? String(mState.loaded[0].id || "") : "";
    if (id && ((mState.activeModelId && id === mState.activeModelId) || (loadedId && id === loadedId))) return true;
    if (path && mState.activeModelPath && path === mState.activeModelPath) return true;
    return false;
  }

  function showRegistryNote(text) {
    const note = $("mh-scan-note");
    if (!note) return;
    note.textContent = text;
    note.hidden = !text;
  }

  function renderConnPill() {
    const pill = $("mh-conn-pill"), txt = $("mh-conn-text");
    if (!pill || !txt) return;
    const online = UI.isConnected();
    pill.classList.remove("status-ok", "status-stale");
    pill.classList.add(online ? "status-ok" : "status-stale");
    txt.textContent = online ? "LIVE · 연결됨" : "OFFLINE · 미연결";
  }

  function renderActiveModel() {
    const online = UI.isConnected(), m = mState.loaded[0] || null;
    const idEl = $("mh-active-id"), beEl = $("mh-active-backend"), qEl = $("mh-active-quant");
    $("mh-unload-confirm").hidden = !mState.unloadConfirm;
    if (!online) {
      idEl.textContent = "--"; idEl.title = "--";
      beEl.textContent = "--"; beEl.title = "--";
      qEl.textContent = "--";
      return;
    }
    if (!m) {
      idEl.textContent = "언로드됨"; idEl.title = "언로드됨";
      beEl.textContent = "--"; beEl.title = "--";
      qEl.textContent = "--";
      return;
    }
    const idText = String(m.id || "--"), beText = String(m.backend || "--");
    idEl.textContent = idText; idEl.title = idText;
    beEl.textContent = beText; beEl.title = beText;
    qEl.textContent = String(m.quantization || "--");
  }

  function renderRegistry() {
    const listEl = $("mh-registry-list"), cntEl = $("mh-reg-count");
    if (!UI.isConnected()) {
      cntEl.textContent = "--";
      listEl.innerHTML = '<div class="ledger-empty">미연결 · 로컬 모델 레지스트리 대기</div>';
      return;
    }
    cntEl.textContent = `${mState.entries.length}개 등록`;
    if (mState.entries.length === 0) {
      listEl.innerHTML = '<div class="ledger-empty">등록된 모델이 없습니다. 상단 경로를 입력하여 로컬 모델을 스캔하시기 바랍니다.</div>';
      return;
    }
    listEl.innerHTML = mState.entries.map((entry) => {
      const id = String(entry.model_id || entry.id || "");
      const fmt = String(entry.source_format || entry.format || "--");
      const quant = String(entry.quantization || (entry.arch_spec && entry.arch_spec.quantization) || entry.family || "--");
      const path = String(entry.path || "");
      const sizeBytes = Number(entry.model_size_bytes);
      const sizeText = formatBytes(entry.model_size_bytes, false);
      const isPinned = Boolean(mState.pinnedId && id === mState.pinnedId);
      const isActive = isEntryActive(entry);
      const pinBadge = isPinned ? '<span class="pin-tag">기본 고정</span>' : "";
      const activeBadge = isActive ? '<span class="active-tag">현재 로드됨</span>' : "";
      const vram = Number(entry.min_vram_mib) > 0 ? ` · VRAM ${UI.fmtInt(entry.min_vram_mib)} MiB` : "";
      const purgeBtn = isActive
        ? '<button type="button" class="btn btn-danger-quiet btn-xs" disabled title="먼저 언로드하세요" aria-label="디스크 완전 삭제 불가: 먼저 언로드하세요" data-ui-exempt>디스크 완전 삭제</button><span class="model-lock-hint">먼저 언로드하세요</span>'
        : `<button type="button" class="btn btn-danger-quiet btn-xs" data-mh-purge-open="${UI.esc(id)}" data-ui-exempt>디스크 완전 삭제</button>`;
      const showPurgePanel = Boolean(!isActive && mState.purgeTargetId && mState.purgeTargetId === id);
      const purgeBytesDetail = Number.isFinite(sizeBytes) && sizeBytes > 0 ? `${sizeText} (${UI.fmtInt(sizeBytes)} B)` : "--";
      const purgePanel = showPurgePanel ? `
        <div class="purge-confirm-panel" role="region" aria-label="디스크 완전 삭제 확인">
          <div class="purge-confirm-head">
            <span class="purge-confirm-title">디스크 완전 삭제 확인 — 영구 삭제 (복구 불가)</span>
            <span class="purge-size-chip numeric">예상 회수 용량: ${UI.esc(purgeBytesDetail)}</span>
          </div>
          <p class="purge-confirm-copy">인가된 모델 루트 내 실제 모델 파일을 영구 삭제합니다. 계속하려면 아래에 모델 ID <strong class="numeric">${UI.esc(id)}</strong>을(를) 정확히 입력하십시오.</p>
          <div class="purge-confirm-row">
            <input type="text" class="input-field numeric" data-mh-purge-input="${UI.esc(id)}" placeholder="${UI.esc(id)}" autocomplete="off" aria-label="완전 삭제 확인용 모델 ID 입력" data-ui-exempt>
            <button type="button" class="btn btn-danger-solid" data-mh-purge-exec="${UI.esc(id)}" disabled data-ui-exempt>${mState.purgeBusy ? "삭제 중..." : "영구 삭제 실행"}</button>
            <button type="button" class="btn btn-ghost" data-mh-purge-cancel data-ui-exempt>취소</button>
          </div>
        </div>` : "";
      return `<article class="model-row">
        <div class="model-row-info">
          <div class="model-row-head">
            <span class="model-row-id numeric">${UI.esc(id)}</span>
            <span class="tag-chip numeric">${UI.esc(fmt)}</span>
            <span class="tag-chip numeric">${UI.esc(quant)}</span>
            <span class="tag-chip numeric" title="디스크 모델 용량">${UI.esc(sizeText)}</span>
            ${activeBadge}${pinBadge}
          </div>
          <span class="model-row-path numeric" title="${UI.esc(path)}">${UI.esc(path)}${UI.esc(vram)}</span>
        </div>
        <div class="model-row-actions">
          <button type="button" class="btn btn-quiet btn-xs" data-mh-load="${UI.esc(path)}" data-ui-exempt>즉시 전환</button>
          <button type="button" class="btn btn-quiet btn-xs" data-mh-pin="${UI.esc(id)}" ${isPinned ? "disabled" : ""} data-ui-exempt>기본 고정</button>
          <button type="button" class="btn btn-quiet btn-xs" data-mh-rm="${UI.esc(id)}" title="레지스트리 목록에서만 제외 (디스크 파일 유지)" data-ui-exempt>목록 제외</button>
          <span class="model-row-danger-group">${purgeBtn}</span>
        </div>
        ${purgePanel}
      </article>`;
    }).join("");
  }

  function renderInspectCard() {
    const card = $("mh-inspect-card"), r = mState.inspectResult;
    if (!card) return;
    if (!r) { card.hidden = true; card.innerHTML = ""; return; }
    card.hidden = false;
    const validLabel = r.valid ? "유효 (호환)" : "검사 실패";
    const layers = Number.isFinite(Number(r.num_layers)) ? `${Number(r.num_layers)}L` : "--";
    const experts = Number.isFinite(Number(r.experts_per_layer)) ? `${Number(r.experts_per_layer)}E` : "--";
    card.innerHTML = `
      <div class="drawer-head">
        <span class="drawer-title">헤더 검사 결과 — ${UI.esc(validLabel)}</span>
        <span class="inline-note numeric">${UI.esc(r.format || "--")}</span>
      </div>
      <div class="inspect-grid numeric">
        <div class="inspect-kv"><span>아키텍처</span><strong>${UI.esc(r.arch_family || "--")}</strong></div>
        <div class="inspect-kv"><span>레이어 · 전문가</span><strong>${UI.esc(layers)} / ${UI.esc(experts)}</strong></div>
        <div class="inspect-kv"><span>양자화</span><strong>${UI.esc(r.quantization || "--")}</strong></div>
      </div>
      <div class="ledger-sub">${UI.esc(r.detail || r.path || "")}</div>
    `;
  }

  function renderJobs() {
    const listEl = $("mh-jobs-list");
    if (!UI.isConnected()) {
      listEl.innerHTML = '<div class="ledger-empty">미연결 · 작업 큐 대기</div>';
      return;
    }
    if (mState.jobs.length === 0) {
      listEl.innerHTML = '<div class="ledger-empty">진행 중이거나 완료된 임포트·변환 작업이 없습니다.</div>';
      return;
    }
    listEl.innerHTML = mState.jobs.map((job) => {
      const jid = Math.max(0, Number(job.job_id) || 0);
      const st = String(job.status || "running").toLowerCase();
      const stLabel = st === "completed" ? "완료" : (st === "failed" ? "실패" : "실행 중");
      const cls = st === "completed" ? "is-completed" : (st === "failed" ? "is-failed" : "is-running");
      const loadBtn = st === "completed" && job.output_dir
        ? `<button type="button" class="btn btn-quiet btn-xs" data-mh-load="${UI.esc(job.output_dir)}" data-ui-exempt>바로 로드</button>`
        : "";
      const errHtml = job.error ? `<div class="job-err">${UI.esc(job.error)}</div>` : "";
      const sumHtml = job.summary ? `<div class="ledger-sub">${UI.esc(job.summary)}</div>` : "";
      return `<article class="job-row">
        <div class="job-head">
          <div class="model-row-head">
            <span class="job-badge ${cls}">${UI.esc(stLabel)}</span>
            <span class="numeric">#${jid} · ${UI.esc(job.kind || "llm")}/${UI.esc(job.mode || "mmap")} · ${UI.esc(job.weight_quant || "--")}</span>
          </div>
          <div class="model-row-actions">
            <span class="inline-note numeric">${UI.esc(formatDuration(job.elapsed_ms))}</span>
            ${loadBtn}
          </div>
        </div>
        <div class="model-row-path numeric">${UI.esc(job.input_path || "")} → ${UI.esc(job.output_dir || "")}</div>
        ${sumHtml}${errHtml}
      </article>`;
    }).join("");
  }

  function renderAllModels() {
    renderConnPill();
    renderActiveModel();
    renderRegistry();
    renderInspectCard();
    renderJobs();
  }

  function syncJobPolling() {
    const hasRunning = mState.busy || mState.jobs.some((j) => String(j.status).toLowerCase() === "running");
    if (hasRunning && !mState.jobPollTimer && !UI.isFileProtocol()) {
      mState.jobPollTimer = window.setInterval(() => { if (!document.hidden) refreshJobsOnly(); }, 2000);
    } else if (!hasRunning && mState.jobPollTimer) {
      window.clearInterval(mState.jobPollTimer);
      mState.jobPollTimer = null;
    }
  }

  async function refreshJobsOnly() {
    const res = await UI.apiFetch("/v1/os/models/jobs");
    if (!res.ok || !res.data) return;
    const prevRunning = mState.busy || mState.jobs.some((j) => String(j.status).toLowerCase() === "running");
    mState.busy = Boolean(res.data.busy);
    mState.jobs = Array.isArray(res.data.jobs) ? res.data.jobs : [];
    renderJobs();
    syncJobPolling();
    const nowRunning = mState.busy || mState.jobs.some((j) => String(j.status).toLowerCase() === "running");
    if (prevRunning && !nowRunning) refreshModels();
  }

  async function refreshModels() {
    if (UI.isFileProtocol() && !UI.isConnected()) { renderAllModels(); return; }
    const [liveRes, regRes, jobsRes] = await Promise.all([
      UI.apiFetch("/v1/models"),
      UI.apiFetch("/v1/os/models"),
      UI.apiFetch("/v1/os/models/jobs"),
    ]);
    if (liveRes.ok && liveRes.data) mState.loaded = Array.isArray(liveRes.data.data) ? liveRes.data.data : [];
    if (regRes.ok && regRes.data) {
      mState.registryPath = String(regRes.data.registry_path || "");
      mState.pinnedId = String(regRes.data.pinned_model_id || "");
      mState.activeModelId = String(regRes.data.active_model_id || "");
      mState.activeModelPath = String(regRes.data.active_model_path || "");
      mState.entries = Array.isArray(regRes.data.entries) ? regRes.data.entries : [];
      if (mState.purgeTargetId && !mState.entries.some((e) => String(e.model_id || e.id || "") === mState.purgeTargetId && !isEntryActive(e))) {
        mState.purgeTargetId = "";
      }
    }
    if (jobsRes.ok && jobsRes.data) {
      mState.busy = Boolean(jobsRes.data.busy);
      mState.jobs = Array.isArray(jobsRes.data.jobs) ? jobsRes.data.jobs : [];
    }
    renderAllModels();
    syncJobPolling();
  }

  function showActiveFeedback(text) {
    const el = $("mh-active-feedback");
    if (!el) return;
    el.textContent = text;
    el.hidden = !text;
  }

  async function unloadActiveModel() {
    mState.unloadConfirm = false;
    renderActiveModel();
    const res = await UI.apiFetch("/v1/models/unload", { method: "POST", body: "{}", timeoutMs: 30000 });
    if (!res.ok) return UI.reportApiError(res, "활성 모델 언로드에 실패했습니다");
    showActiveFeedback(`언로드 완료 (epoch ${Number(res.data && res.data.generation_epoch) || 0})`);
    if (window.DaehanA11y) window.DaehanA11y.announce("활성 모델 언로드 완료", "Active model unloaded");
    UI.hideErrorBanner();
    await refreshModels();
  }

  async function loadModelDir(modelDir) {
    if (!modelDir) return;
    const res = await UI.apiFetch("/v1/models/load", { method: "POST", body: JSON.stringify({ model_dir: modelDir }), timeoutMs: 60000 });
    if (!res.ok) return UI.reportApiError(res, "모델 핫스왑 로드에 실패했습니다");
    const id = (res.data && (res.data.id || res.data.display_name)) || modelDir;
    showActiveFeedback(`로드 완료: ${id}`);
    if (window.DaehanA11y) window.DaehanA11y.announce(`모델 로드 완료: ${id}`, `Loaded model: ${id}`);
    UI.hideErrorBanner();
    await refreshModels();
  }

  async function scanDirectory() {
    const dir = ($("mh-scan-dir").value || "").trim();
    if (!dir) return UI.showErrorBanner("스캔 경로가 비어 있습니다", "로컬 모델 디렉터리 경로를 입력해야 스캔을 실행할 수 있습니다.", "모델이 위치한 절대 경로를 입력한 뒤 '스캔'을 눌러 주시기 바랍니다.");
    const res = await UI.apiFetch("/v1/os/models/scan", { method: "POST", body: JSON.stringify({ dir }) });
    if (!res.ok) return UI.reportApiError(res, "로컬 모델 디렉터리 스캔에 실패했습니다");
    const note = $("mh-scan-note");
    if (note && res.data) {
      note.textContent = `스캔 완료: ${Number(res.data.discovered_count) || 0}개 발견 (${res.data.scanned_dir || dir})`;
      note.hidden = false;
    }
    UI.hideErrorBanner();
    await refreshModels();
  }

  async function pinModel(id) {
    const res = await UI.apiFetch("/v1/os/models/pin", { method: "POST", body: JSON.stringify({ id }) });
    if (!res.ok) return UI.reportApiError(res, `모델 '${id}' 기본 고정에 실패했습니다`);
    UI.hideErrorBanner();
    await refreshModels();
  }

  async function removeModelEntry(id) {
    const res = await UI.apiFetch(`/v1/os/models?id=${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!res.ok) return UI.reportApiError(res, `모델 '${id}' 목록 제외에 실패했습니다`);
    if (mState.purgeTargetId === id) mState.purgeTargetId = "";
    showRegistryNote(`목록 제외 완료: ${id} (디스크 파일은 유지됨)`);
    UI.hideErrorBanner();
    await refreshModels();
  }

  function reportPurgeError(res, id) {
    const code = res && res.data && res.data.error ? String(res.data.error.code || "") : "";
    const map = {
      confirm_id_mismatch: ["확인용 모델 ID가 일치하지 않습니다", "입력한 확인 ID가 삭제 대상 모델 ID와 다릅니다.", "표시된 모델 ID를 대소문자까지 정확히 입력해 주시기 바랍니다."],
      model_currently_loaded: ["현재 로드된 모델은 삭제할 수 없습니다", `모델 '${id}'이(가) 추론 엔진에 상주 중입니다.`, "상단 '언로드' 버튼으로 먼저 언로드한 뒤 다시 시도해 주시기 바랍니다."],
      model_in_use_by_job: ["변환 작업 중인 모델은 삭제할 수 없습니다", "진행 중인 임포트·변환 작업이 해당 모델을 참조하고 있습니다.", "작업 큐가 완료된 뒤 다시 시도해 주시기 바랍니다."],
      saebyeok_model_pin_protected: ["Saebyeok 보안 핀 모델은 삭제할 수 없습니다", "Saebyeok 프로파일 또는 models.toml 고정 모델은 물리 삭제가 차단됩니다.", "보안 정책 해제 전까지 목록 제외만 사용해 주시기 바랍니다."],
      protected_sleep_artifact: ["수면 기억 파일 보호로 삭제가 중단되었습니다", "대상 디렉터리에 model.daehan-sleep 또는 models.toml 보호 파일이 존재합니다.", "보호 파일을 별도로 백업·제거하기 전까지 디스크 파일은 변경되지 않습니다."],
      symlink_traversal_forbidden: ["심볼릭 링크 경로는 삭제할 수 없습니다", "보안 정책상 심볼릭 링크가 포함된 모델 경로의 물리 삭제가 금지됩니다.", "실제 모델 디렉터리 경로를 확인해 주시기 바랍니다."],
      path_outside_authorized_root: ["인가된 모델 루트 외부 경로입니다", "등록된 모델 루트 외부 파일은 안전을 위해 삭제할 수 없습니다.", "로컬 모델 루트 내부에 위치한 모델만 삭제해 주시기 바랍니다."],
    };
    if (map[code]) return UI.showErrorBanner(map[code][0], map[code][1], map[code][2]);
    UI.reportApiError(res, `모델 '${id}' 디스크 완전 삭제에 실패했습니다`);
  }

  async function purgeModelFiles(id, confirmId) {
    const target = String(id || ""), typed = String(confirmId || "").trim();
    if (!target || typed !== target) {
      return UI.showErrorBanner("확인용 모델 ID가 일치하지 않습니다", "디스크 완전 삭제를 실행하려면 대상 모델 ID를 정확히 입력해야 합니다.", `'${target}'을(를) 입력한 뒤 다시 실행해 주시기 바랍니다.`);
    }
    if (mState.purgeBusy) return;
    mState.purgeBusy = true;
    renderRegistry();
    const url = `/v1/os/models?id=${encodeURIComponent(target)}&delete_files=true&confirm_id=${encodeURIComponent(typed)}`;
    const res = await UI.apiFetch(url, { method: "DELETE", timeoutMs: 30000 });
    mState.purgeBusy = false;
    if (!res.ok) {
      renderRegistry();
      return reportPurgeError(res, target);
    }
    mState.purgeTargetId = "";
    const freed = Number(res.data && res.data.freed_bytes);
    const freedLabel = Number.isFinite(freed) ? `${formatBytes(freed, true)} (${UI.fmtInt(freed)} B)` : "--";
    showRegistryNote(`디스크 완전 삭제 완료: ${target} · 회수 용량 ${freedLabel}`);
    UI.hideErrorBanner();
    await refreshModels();
    UI.refreshAll(true);
  }

  async function inspectModelPath() {
    const path = ($("mh-import-src").value || "").trim();
    if (!path) return UI.showErrorBanner("검사할 원본 경로가 비어 있습니다", "GGUF 파일 또는 Safetensors 디렉터리 경로가 필요합니다.", "원본 모델 경로를 입력한 뒤 '헤더 빠른 검사'를 눌러 주시기 바랍니다.");
    const res = await UI.apiFetch("/v1/os/models/inspect", { method: "POST", body: JSON.stringify({ path }) });
    if (!res.ok) return UI.reportApiError(res, "모델 헤더 빠른 검사에 실패했습니다");
    mState.inspectResult = res.data;
    renderInspectCard();
    UI.hideErrorBanner();
  }

  async function startImportJob() {
    const inputPath = ($("mh-import-src").value || "").trim();
    const outputDir = ($("mh-import-out").value || "").trim();
    const hotRatio = Number($("mh-hot-ratio").value);
    const vmoeExp = Math.max(0, Math.round(Number($("mh-vmoe-exp").value) || 0));
    const vmoeTopk = Math.max(1, Math.min(8, Math.round(Number($("mh-vmoe-topk").value) || 2)));
    if (!inputPath || !outputDir) return UI.showErrorBanner("임포트 경로가 비어 있습니다", "원본 모델 경로와 출력 디렉터리 경로를 모두 입력해야 합니다.", "두 경로를 입력한 뒤 다시 시작해 주시기 바랍니다.");
    if (!Number.isFinite(hotRatio) || hotRatio < 0.05 || hotRatio > 1.0) return UI.showErrorBanner("Hot 비율 범위 오류", "hot_ratio는 0.05에서 1.0 사이여야 합니다.", "허용 범위 안의 소수 값을 입력해 주시기 바랍니다.");

    const isVision = mState.mode === "vision";
    const payload = {
      input_path: inputPath,
      output_dir: outputDir,
      kind: isVision ? "vision" : "llm",
      mode: isVision ? "native" : mState.mode,
      weight_quant: mState.weightQuant,
      trunk_quant: mState.trunkQuant,
      hot_ratio: hotRatio,
      ple_quant: mState.pleQuant,
      virtual_moe_experts: vmoeExp,
      virtual_moe_topk: vmoeTopk,
      register: mState.autoRegister,
    };
    const res = await UI.apiFetch("/v1/os/models/import", { method: "POST", body: JSON.stringify(payload) });
    if (!res.ok) return UI.reportApiError(res, res.status === 409 ? "이미 진행 중인 변환 작업이 있습니다" : "모델 임포트·변환 시작에 실패했습니다");
    UI.hideErrorBanner();
    mState.busy = true;
    await refreshJobsOnly();
  }

  function openPathPicker(inputId, opts) {
    const picker = window.DaehanFsPicker;
    const inp = $(inputId);
    if (!picker || typeof picker.open !== "function" || !inp) return;
    picker.open({
      initialPath: (inp.value || "").trim(),
      ...opts,
      onSelect: (picked) => {
        inp.value = picked;
        inp.focus();
      },
    });
  }

  function bindModelEvents() {
    $("mh-unload-btn").addEventListener("click", () => { mState.unloadConfirm = !mState.unloadConfirm; renderActiveModel(); });
    $("mh-unload-no").addEventListener("click", () => { mState.unloadConfirm = false; renderActiveModel(); });
    $("mh-unload-yes").addEventListener("click", unloadActiveModel);

    $("mh-scan-browse").addEventListener("click", () => openPathPicker("mh-scan-dir", { title: "로컬 모델 스캔 디렉터리 선택", filter: "dir", allowMkdir: false, pickKind: "dir" }));
    $("mh-import-src-browse").addEventListener("click", () => openPathPicker("mh-import-src", { title: "원본 모델 파일 · 폴더 선택", filter: "model", allowMkdir: false, pickKind: "any" }));
    $("mh-import-out-browse").addEventListener("click", () => openPathPicker("mh-import-out", { title: "임포트 · 변환 출력 디렉터리 선택", filter: "dir", allowMkdir: true, pickKind: "dir" }));

    $("mh-scan-btn").addEventListener("click", scanDirectory);
    $("mh-scan-dir").addEventListener("keydown", (e) => { if (!UI.isImeComposing(e) && e.key === "Enter") { e.preventDefault(); scanDirectory(); } });

    $("mh-inspect-btn").addEventListener("click", inspectModelPath);
    $("mh-import-src").addEventListener("keydown", (e) => { if (!UI.isImeComposing(e) && e.key === "Enter") { e.preventDefault(); inspectModelPath(); } });
    $("mh-import-out").addEventListener("keydown", (e) => { if (!UI.isImeComposing(e) && e.key === "Enter") { e.preventDefault(); startImportJob(); } });
    $("mh-import-submit").addEventListener("click", startImportJob);
    $("mh-jobs-refresh").addEventListener("click", refreshJobsOnly);

    $("mh-vmoe-toggle").addEventListener("click", () => {
      const p = $("mh-vmoe-panel"), open = p.hidden;
      p.hidden = !open;
      $("mh-vmoe-toggle").setAttribute("aria-expanded", String(open));
    });

    const bindSeg = (attr, prop) => {
      document.querySelectorAll(`[${attr}]`).forEach((btn) => btn.addEventListener("click", () => {
        mState[prop] = btn.getAttribute(attr);
        document.querySelectorAll(`[${attr}]`).forEach((b) => { b.classList.toggle("is-selected", b === btn); b.setAttribute("aria-pressed", String(b === btn)); });
      }));
    };
    bindSeg("data-mh-mode", "mode");
    bindSeg("data-mh-wq", "weightQuant");
    bindSeg("data-mh-tq", "trunkQuant");
    bindSeg("data-mh-ple", "pleQuant");

    $("mh-auto-reg").addEventListener("click", () => {
      mState.autoRegister = !mState.autoRegister;
      const b = $("mh-auto-reg");
      b.classList.toggle("is-on", mState.autoRegister);
      b.setAttribute("aria-checked", String(mState.autoRegister));
      b.querySelector(".switch-label").textContent = mState.autoRegister ? "활성" : "해제";
    });

    $("view-models").addEventListener("click", (e) => {
      const loadBtn = e.target.closest("[data-mh-load]");
      if (loadBtn) return loadModelDir(loadBtn.getAttribute("data-mh-load"));
      const pinBtn = e.target.closest("[data-mh-pin]");
      if (pinBtn) return pinModel(pinBtn.getAttribute("data-mh-pin"));
      const rmBtn = e.target.closest("[data-mh-rm]");
      if (rmBtn) return removeModelEntry(rmBtn.getAttribute("data-mh-rm"));
      const purgeOpen = e.target.closest("[data-mh-purge-open]");
      if (purgeOpen) {
        const id = purgeOpen.getAttribute("data-mh-purge-open") || "";
        mState.purgeTargetId = mState.purgeTargetId === id ? "" : id;
        renderRegistry();
        const inp = $("view-models").querySelector("[data-mh-purge-input]");
        if (inp) inp.focus();
        return;
      }
      if (e.target.closest("[data-mh-purge-cancel]")) {
        mState.purgeTargetId = "";
        renderRegistry();
        return;
      }
      const purgeExec = e.target.closest("[data-mh-purge-exec]");
      if (purgeExec && !purgeExec.disabled) {
        const id = purgeExec.getAttribute("data-mh-purge-exec") || "";
        const inp = $("view-models").querySelector("[data-mh-purge-input]");
        return purgeModelFiles(id, inp ? inp.value : "");
      }
    });

    $("view-models").addEventListener("input", (e) => {
      const inp = e.target.closest("[data-mh-purge-input]");
      if (!inp) return;
      const expected = inp.getAttribute("data-mh-purge-input") || "";
      const btn = $("view-models").querySelector("[data-mh-purge-exec]");
      if (btn) btn.disabled = mState.purgeBusy || inp.value.trim() !== expected;
    });

    $("view-models").addEventListener("keydown", (e) => {
      const inp = e.target.closest("[data-mh-purge-input]");
      if (!inp || UI.isImeComposing(e)) return;
      if (e.key === "Escape") {
        mState.purgeTargetId = "";
        renderRegistry();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const expected = inp.getAttribute("data-mh-purge-input") || "";
        if (inp.value.trim() === expected) purgeModelFiles(expected, inp.value);
      }
    });
  }

  function initModels() {
    mountMarkup();
    bindModelEvents();
    renderAllModels();
    UI.onRefresh(() => { refreshModels(); });
    UI.onViewChange((view) => { if (view === "models") refreshModels(); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initModels);
  else initModels();
})();
