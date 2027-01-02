/* DAEHAN OS v4.2 Command Deck Extensions — Game Mode, Quick Chat tok/s Benchmark & OS Event Log */
(function () {
  "use strict";

  const UI = window.DAEHAN_UI;
  if (!UI) return;

  const $ = (id) => document.getElementById(id);
  const extState = {
    gmLoaded: false, gmEnabled: false, gmActiveReservePct: null, gmSavedReservePct: null, gmBusy: false,
    chatBusy: false, chatLast: null, events: [], evBusy: false,
  };

  function fmtPct(v) {
    const n = Number(v);
    return Number.isFinite(n) ? `${Math.round(n)}%` : "--";
  }

  function fmtTime(tsUnixS) {
    const sec = Number(tsUnixS);
    if (!Number.isFinite(sec) || sec <= 0) return "--:--:--";
    const d = new Date(sec * 1000);
    const pad = (x) => String(x).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function mountMarkup() {
    const gmHost = $("ext-gamemode-mount");
    if (gmHost) {
      gmHost.innerHTML = `
        <button id="ext-gm-btn" type="button" class="btn btn-quiet btn-xs" data-ui-cap="game_mode_toggle">게임 모드 80%</button>
        <span id="ext-gm-badge" class="gm-badge is-offline" data-ui-honesty="game_mode_state">OFFLINE · 미연결</span>
      `;
    }

    const deckHost = $("ext-deck-mount");
    if (deckHost) {
      deckHost.innerHTML = `
        <section id="sec-console-ext" class="deck-section optic-surface" data-ui-chunk="console_ext" data-ui-effect="tonal_elevation specular_rim">
          <div class="ext-block">
            <div class="section-head">
              <div>
                <h2>빠른 채팅 · 속도(tok/s) 벤치마크</h2>
                <p class="section-sub">로컬 추론 엔진에 즉시 질의하고 실측 벽시계 속도(tok/s)와 왕복 응답 시간을 확인합니다.</p>
              </div>
              <span id="ext-chat-status" class="inline-note numeric" data-ui-honesty="chat_bench_status">OFFLINE · 미연결</span>
            </div>

            <div class="parallel-bar">
              <div class="parallel-input-wrap" data-ui-field>
                <label for="ext-chat-input" class="sr-only">빠른 채팅 프롬프트 입력</label>
                <input id="ext-chat-input" type="text" class="input-field" placeholder="간단한 질문이나 벤치마크 프롬프트를 입력합니다 (Enter 전송)." data-ui-cap="quick_chat_input">
              </div>
              <button id="ext-chat-send" type="button" class="btn btn-quiet" data-ui-cap="quick_chat_send">벤치마크 전송</button>
            </div>

            <div class="ext-bench-strip">
              <div class="tier-cell" data-ui-metric="chat_tok_s">
                <div class="tier-label">실측 속도 (tok/s)</div>
                <div id="ext-chat-tps" class="tier-value numeric" data-ui-honesty="chat_bench_tok_s">-- · 미연결</div>
                <div id="ext-chat-tps-sub" class="tier-meta" data-ui-context>벽시계 tok/s 측정 대기</div>
              </div>
              <div class="tier-cell" data-ui-metric="chat_elapsed">
                <div class="tier-label">왕복 응답 시간</div>
                <div id="ext-chat-elapsed" class="tier-value numeric">-- ms</div>
                <div id="ext-chat-elapsed-sub" class="tier-meta" data-ui-context>TTFT · 지연 측정 대기</div>
              </div>
              <div class="tier-cell" data-ui-metric="chat_tokens">
                <div class="tier-label">생성 토큰</div>
                <div id="ext-chat-tokens" class="tier-value numeric">-- tok</div>
                <div id="ext-chat-tokens-sub" class="tier-meta" data-ui-context>프롬프트 · 완료 토큰 대기</div>
              </div>
            </div>

            <pre id="ext-chat-reply" class="ext-chat-reply">OFFLINE · 미연결 — 로컬 추론 데몬 연결 후 빠른 채팅 응답 미리보기와 실측 tok/s가 표시됩니다.</pre>
          </div>

          <div class="ext-block ext-block-divided">
            <div class="section-head">
              <div>
                <h2>OS 이벤트 로그</h2>
                <p class="section-sub">모델 작업, 게임 모드 전환, 설정 변경 및 안전 가드 이벤트를 시간순으로 기록합니다.</p>
              </div>
              <div class="section-actions">
                <span id="ext-ev-count" class="inline-note numeric">--</span>
                <button id="ext-ev-refresh" type="button" class="btn btn-quiet btn-xs" data-ui-cap="os_events_refresh">새로고침</button>
              </div>
            </div>
            <div id="ext-ev-list" class="ext-event-list">
              <div class="ledger-empty">OFFLINE · 미연결 · OS 이벤트 대기</div>
            </div>
          </div>
        </section>
      `;
    }
  }

  function renderGameMode() {
    const btn = $("ext-gm-btn"), badge = $("ext-gm-badge"), hint = $("ext-gm-hint");
    if (!btn || !badge || !hint) return;
    const online = UI.isConnected();
    btn.disabled = extState.gmBusy;
    badge.classList.remove("is-offline", "is-idle", "is-active");
    btn.classList.remove("btn-quiet", "btn-gold-active");

    if (!online) {
      btn.classList.add("btn-quiet");
      btn.textContent = "게임 모드 80%";
      badge.classList.add("is-offline");
      badge.textContent = "OFFLINE · 미연결";
      hint.textContent = "연결 시 이전 유보율 기억";
      return;
    }

    const activePct = fmtPct(extState.gmActiveReservePct);
    const prevPct = fmtPct(extState.gmSavedReservePct != null ? extState.gmSavedReservePct : 12);
    if (extState.gmEnabled) {
      btn.classList.add("btn-gold-active");
      btn.textContent = extState.gmBusy ? "전환 중..." : "게임 모드 해제";
      badge.classList.add("is-active");
      badge.textContent = "80% VRAM 확보 중";
      hint.textContent = `해제 시 이전 ${prevPct} 자동 복원`;
    } else {
      btn.classList.add("btn-quiet");
      btn.textContent = extState.gmBusy ? "전환 중..." : "게임 모드 80%";
      badge.classList.add("is-idle");
      badge.textContent = extState.gmLoaded ? `일반 · ${activePct}` : "상태 확인 중";
      hint.textContent = `복원 기준 ${prevPct}`;
    }
  }

  function renderQuickChat() {
    const online = UI.isConnected(), statusEl = $("ext-chat-status"), sendBtn = $("ext-chat-send");
    const tpsEl = $("ext-chat-tps"), tpsSub = $("ext-chat-tps-sub");
    const elapEl = $("ext-chat-elapsed"), elapSub = $("ext-chat-elapsed-sub");
    const tokEl = $("ext-chat-tokens"), tokSub = $("ext-chat-tokens-sub"), replyEl = $("ext-chat-reply");
    if (!statusEl || !sendBtn || !tpsEl || !replyEl) return;

    sendBtn.disabled = extState.chatBusy;
    sendBtn.textContent = extState.chatBusy ? "추론 중..." : "벤치마크 전송";

    if (!online) {
      statusEl.textContent = "OFFLINE · 미연결";
      if (!extState.chatLast) {
        tpsEl.textContent = "-- · 미연결"; tpsSub.textContent = "벽시계 tok/s 측정 대기";
        elapEl.textContent = "-- ms"; elapSub.textContent = "TTFT · 지연 측정 대기";
        tokEl.textContent = "-- tok"; tokSub.textContent = "프롬프트 · 완료 토큰 대기";
        replyEl.textContent = "OFFLINE · 미연결 — 로컬 추론 데몬 연결 후 빠른 채팅 응답 미리보기와 실측 tok/s가 표시됩니다.";
      }
      return;
    }
    if (extState.chatBusy) { statusEl.textContent = "추론 요청 중..."; return; }

    const r = extState.chatLast;
    if (!r) {
      statusEl.textContent = "LIVE · 대기 중";
      tpsEl.textContent = "-- tok/s"; tpsSub.textContent = "프롬프트 전송 시 실측";
      elapEl.textContent = "-- ms"; elapSub.textContent = "왕복 시간 대기";
      tokEl.textContent = "-- tok"; tokSub.textContent = "완료 토큰 대기";
      replyEl.textContent = "로컬 추론 데몬이 연결되었습니다. 프롬프트를 전송해 실측 tok/s를 확인하십시오.";
      return;
    }

    statusEl.textContent = `완료 · ${UI.fmtInt(r.elapsedMs)} ms`;
    tpsEl.textContent = Number.isFinite(r.wallTokS) ? `${r.wallTokS.toFixed(1)} tok/s` : "-- tok/s";
    tpsSub.textContent = Number.isFinite(r.decodeTokS) && r.decodeTokS > 0 ? `엔진 디코드 ${r.decodeTokS.toFixed(1)} tok/s` : "벽시계 기준 실측";
    elapEl.textContent = `${UI.fmtInt(r.elapsedMs)} ms`;
    elapSub.textContent = Number.isFinite(r.ttftMs) && r.ttftMs > 0 ? `TTFT ${Math.round(r.ttftMs)} ms` : "전체 왕복 지연";
    tokEl.textContent = Number.isFinite(r.completionTokens) ? `${UI.fmtInt(r.completionTokens)} tok` : "-- tok";
    tokSub.textContent = Number.isFinite(r.promptTokens) ? `입력 ${UI.fmtInt(r.promptTokens)} · 캐시 ${UI.fmtInt(r.cachedTokens || 0)}` : "토큰 집계 완료";
    replyEl.textContent = r.reply || "(빈 응답)";
  }

  function renderEvents() {
    const cntEl = $("ext-ev-count"), listEl = $("ext-ev-list"), refBtn = $("ext-ev-refresh");
    if (!cntEl || !listEl) return;
    if (refBtn) refBtn.disabled = extState.evBusy;
    if (!UI.isConnected()) {
      cntEl.textContent = "--";
      listEl.innerHTML = '<div class="ledger-empty">OFFLINE · 미연결 · OS 이벤트 대기</div>';
      return;
    }

    const items = extState.events.slice(-32).reverse();
    cntEl.textContent = `${extState.events.length}건`;
    if (items.length === 0) {
      listEl.innerHTML = '<div class="ledger-empty">기록된 OS 이벤트가 없습니다.</div>';
      return;
    }
    listEl.innerHTML = items.map((ev) => {
      const seq = Math.max(0, Number(ev.seq) || 0);
      const rawLv = String(ev.level || "info").toLowerCase();
      const lvCls = (rawLv === "error" || rawLv === "err") ? "is-error" : (rawLv === "warn" || rawLv === "warning" ? "is-warn" : "is-info");
      const lvLabel = lvCls === "is-error" ? "오류" : (lvCls === "is-warn" ? "주의" : "정보");
      const hint = String(ev.recovery_hint_ko || ev.fix_hint_ko || "").trim();
      const hintHtml = hint ? `<div class="ext-ev-hint">조치 안내: ${UI.esc(hint)}</div>` : "";
      return `<article class="ext-event-row">
        <div class="ext-event-head">
          <span class="ext-ev-level ${lvCls}">${UI.esc(lvLabel)}</span>
          <span class="tag-chip numeric">${UI.esc(ev.category || "os")}</span>
          <span class="inline-note numeric">#${seq} · ${UI.esc(fmtTime(ev.ts_unix_s))}</span>
        </div>
        <div class="ext-ev-msg">${UI.esc(ev.message_ko || ev.message || "")}</div>
        ${hintHtml}
      </article>`;
    }).join("");
  }

  function renderAllExt() { renderGameMode(); renderQuickChat(); renderEvents(); }

  function applyGameModeData(d) {
    if (!d) return;
    extState.gmLoaded = true;
    extState.gmEnabled = Boolean(d.enabled);
    extState.gmActiveReservePct = Number.isFinite(Number(d.active_reserve_pct)) ? Number(d.active_reserve_pct) : null;
    extState.gmSavedReservePct = Number.isFinite(Number(d.saved_pre_game_reserve_pct)) ? Number(d.saved_pre_game_reserve_pct) : null;
  }

  async function fetchGameMode() {
    if (!UI.isConnected()) { extState.gmLoaded = false; renderGameMode(); return; }
    const res = await UI.apiFetch("/v1/os/game-mode");
    if (res.ok && res.data) applyGameModeData(res.data);
    renderGameMode();
  }

  async function toggleGameMode() {
    if (extState.gmBusy) return;
    if (!UI.isConnected() && UI.isFileProtocol()) {
      return UI.showErrorBanner("오프라인 상태에서는 게임 모드를 전환할 수 없습니다", "로컬 루프백 제어 서버에 연결되지 않았습니다.", "daehanctl 데몬을 실행한 뒤 '새로고침'으로 연결해 주시기 바랍니다.");
    }
    extState.gmBusy = true; renderGameMode();
    const res = await UI.apiFetch("/v1/os/game-mode", { method: "POST", body: JSON.stringify({ enabled: !extState.gmEnabled }) });
    extState.gmBusy = false;
    if (!res.ok) { renderGameMode(); return UI.reportApiError(res, "게임 모드 전환에 실패했습니다"); }
    applyGameModeData(res.data);
    UI.hideErrorBanner(); renderGameMode();
    await UI.refreshAll(true);
  }

  async function fetchEvents() {
    if (!UI.isConnected()) { extState.events = []; renderEvents(); return; }
    extState.evBusy = true; renderEvents();
    const res = await UI.apiFetch("/v1/os/events");
    extState.evBusy = false;
    if (res.ok && res.data) extState.events = Array.isArray(res.data.events) ? res.data.events : [];
    renderEvents();
  }

  async function runQuickChat() {
    if (extState.chatBusy) return;
    const input = $("ext-chat-input"), prompt = (input && input.value ? input.value : "").trim();
    if (!prompt) {
      return UI.showErrorBanner("전송할 프롬프트가 비어 있습니다", "빠른 채팅 벤치마크를 실행하려면 질문 또는 테스트 문장을 입력해야 합니다.", "프롬프트 입력창에 문장을 입력한 뒤 Enter 또는 '벤치마크 전송'을 눌러 주시기 바랍니다.");
    }
    if (!UI.isConnected() && UI.isFileProtocol()) {
      extState.chatLast = null; renderQuickChat();
      return UI.showErrorBanner("오프라인 상태에서는 빠른 채팅을 실행할 수 없습니다", "로컬 추론 데몬(daehanctl / daehand)에 연결되지 않았습니다.", "로컬 데몬을 실행하고 상단 '새로고침'으로 연결한 뒤 다시 시도해 주시기 바랍니다.");
    }

    extState.chatBusy = true; renderQuickChat();
    const t0 = performance.now();
    const res = await UI.apiFetch("/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: prompt }], max_tokens: 128, temperature: 0.2, stream: false }),
      timeoutMs: 60000,
    });
    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
    extState.chatBusy = false;
    if (!res.ok || !res.data) {
      if (res.status === 0) extState.chatLast = null;
      renderQuickChat();
      return UI.reportApiError(res, "빠른 채팅 속도 벤치마크 요청에 실패했습니다");
    }

    const choice = Array.isArray(res.data.choices) && res.data.choices[0] ? res.data.choices[0] : {};
    const msg = choice.message || {}, usage = res.data.usage || {}, timings = res.data.timings || {};
    const reply = String(msg.content != null ? msg.content : (choice.text || "")).trim();
    const completionTokens = Number(usage.completion_tokens), promptTokens = Number(usage.prompt_tokens);
    const cachedTokens = Number(usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens);
    const ttftMs = Number(timings.ttft_ms), decodeTokS = Number(timings.decode_tok_s);
    const wallTokS = Number.isFinite(completionTokens) && completionTokens > 0
      ? completionTokens / (elapsedMs / 1000)
      : (Number.isFinite(decodeTokS) && decodeTokS > 0 ? decodeTokS : NaN);

    extState.chatLast = {
      elapsedMs, wallTokS,
      decodeTokS: Number.isFinite(decodeTokS) ? decodeTokS : NaN,
      ttftMs: Number.isFinite(ttftMs) ? ttftMs : NaN,
      completionTokens: Number.isFinite(completionTokens) ? completionTokens : NaN,
      promptTokens: Number.isFinite(promptTokens) ? promptTokens : NaN,
      cachedTokens: Number.isFinite(cachedTokens) ? cachedTokens : 0,
      reply: reply.slice(0, 1200),
    };
    UI.hideErrorBanner(); renderQuickChat();
  }

  async function refreshAllExt() {
    if (!UI.isConnected()) { extState.gmLoaded = false; extState.events = []; renderAllExt(); return; }
    await Promise.all([fetchGameMode(), fetchEvents()]);
    renderQuickChat();
  }

  function bindEvents() {
    const gmBtn = $("ext-gm-btn"), chatInput = $("ext-chat-input"), chatSend = $("ext-chat-send"), evRef = $("ext-ev-refresh");
    if (gmBtn) gmBtn.addEventListener("click", toggleGameMode);
    if (chatSend) chatSend.addEventListener("click", runQuickChat);
    if (chatInput) {
      chatInput.addEventListener("keydown", (e) => {
        if (!UI.isImeComposing(e) && e.key === "Enter") { e.preventDefault(); runQuickChat(); }
      });
    }
    if (evRef) evRef.addEventListener("click", fetchEvents);
  }

  function initExt() {
    mountMarkup(); bindEvents(); renderAllExt();
    UI.onRefresh(() => { refreshAllExt(); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initExt);
  else initExt();
})();
