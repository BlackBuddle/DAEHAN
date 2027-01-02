/* DAEHAN OS v4.2 — Live KO/EN i18n, WCAG AAA Accessibility & Command Palette */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const isIme = (e) => Boolean(e && (e.isComposing || e.keyCode === 229 || e.which === 229));

  const DICT = {
    skip_main: ["본문으로 건너뛰기", "Skip to main content"],
    nav_deck: ["관제 데크", "Command Deck"], nav_models: ["모델 허브", "Model Hub"], nav_settings: ["통합 설정", "Settings"],
    refresh: ["새로고침", "Refresh"], cmd_open: ["명령", "Commands"], browse: ["찾아보기", "Browse"],
    apply: ["적용", "Apply"], close: ["닫기", "Close"], cancel: ["취소", "Cancel"],
    deck_h1: ["관제 데크", "Command Deck"],
    deck_sub: ["VRAM, RAM, NVMe Tier-3, CPU 배분과 병렬 작업장을 단일 루프백 콘솔에서 제어합니다.", "Control VRAM, RAM, NVMe Tier-3, CPU allocation, and parallel workspaces on one loopback console."],
    dial_h2: ["통합 유휴·여유 자원 다이얼", "Coupled Idle & Reserve Dial"],
    dial_sub: ["사용자 여유 VRAM 유보율과 유휴 전환 시간을 연동 조정하여 추론 속도와 공존 여력을 균형 배분합니다.", "Balance inference throughput and desktop headroom via coupled VRAM reserve and idle timeout."],
    dial_p12: ["최대 속도 12%", "Max Speed 12%"], dial_p45: ["균형 공존 45%", "Balanced 45%"], dial_p60: ["저메모리 60%", "Low-VRAM 60%"],
    dial_range_lbl: ["여유 자원 유보율 (12%–80%)", "VRAM Reserve Ratio (12%–80%)"], dial_idle_lbl: ["유휴 전환 (초)", "Idle Timeout (s)"],
    dial_prev_title: ["적용 시 예상 연동 계획", "Projected Coupled Tier Plan"],
    ws_h2: ["병렬 작업장 라이브 관제 (WS1–WS8)", "Parallel Workspaces (WS1–WS8)"],
    ws_sub: ["물리 좌석(seat0)과 격리된 가상 작업장을 생성하고 다중 세션에 동시 입력을 전송합니다.", "Spawn seat0-isolated workspaces and dispatch synchronized input across active sessions."],
    ws_create: ["작업장 생성", "New Workspace"], ws_send: ["동시 전송", "Broadcast"],
    rail_bus: ["포트·앱 버스", "Ports & Apps"], rail_hub: ["가드·KV·시각", "Guard · KV · Vision"],
    ports_h2: ["로컬 포트 제어", "Local Port Control"], port_alloc: ["빈 포트 할당", "Allocate Port"], port_proxy: ["프록시 열기", "Open Proxy"],
    apps_h2: ["감지된 OS 앱 표면", "Detected OS App Surfaces"], guard_h2: ["보안 가드 (GuardHarness)", "Security Guard (GuardHarness)"],
    fovea_h2: ["시각 Fovea · DMA-BUF", "Vision Fovea · DMA-BUF"],
    chat_h2: ["빠른 채팅 · 속도(tok/s) 벤치마크", "Quick Chat · tok/s Benchmark"], chat_send: ["벤치마크 전송", "Run Benchmark"],
    events_h2: ["OS 이벤트 로그", "OS Event Log"],
    models_h1: ["모델 허브", "Model Hub"],
    models_sub: ["실행 중인 모델 핫스왑·언로드, 로컬 모델 스캔·고정 및 GGUF·Safetensors 무변환·네이티브 임포트를 제어합니다.", "Manage live model hot-swap, unload, local scanning, pinning, and zero-copy GGUF/Safetensors imports."],
    mh_loaded_h2: ["현재 로드 모델", "Currently Loaded Model"], mh_unload: ["언로드", "Unload"],
    mh_scan_h2: ["로컬 모델 스캔 · 레지스트리", "Local Model Scan & Registry"], mh_scan_btn: ["스캔", "Scan"],
    mh_wb_h2: ["GGUF · Safetensors 임포트 · 변환 워크벤치", "GGUF · Safetensors Import Workbench"], mh_vmoe: ["고급 옵션", "Advanced"],
    mh_src_lbl: ["원본 모델 경로 (.gguf 또는 HuggingFace 디렉터리)", "Source Model Path (.gguf or HuggingFace folder)"],
    mh_inspect: ["헤더 빠른 검사", "Inspect Header"], mh_out_lbl: ["출력 디렉터리 경로", "Output Directory Path"],
    mh_import_btn: ["임포트·변환 시작", "Start Import / Convert"], mh_jobs_h2: ["실시간 변환 작업 큐", "Live Conversion Job Queue"],
    set_h1: ["통합 OS 설정", "Unified OS Settings"],
    set_sub: ["자원 중재, 보안 가드, 시각·KV·야간 수면 및 시스템 설정을 원자적으로 저장하고 실행 중인 데몬에 즉시 반영합니다.", "Atomically save and fan out resource, security guard, vision, sleep, and accessibility settings."],
    stab_power: ["자원·전력", "Resources & Power"], stab_guard: ["보안 가드", "Security Guard"],
    stab_vision: ["시각·KV·야간 수면", "Vision · KV · Sleep"], stab_system: ["모델·테마·시스템", "Model · Theme · System"],
    set_reserve: ["여유 자원 유보율 (%)", "VRAM Reserve Ratio (%)"], set_idle: ["유휴 전환 대기 시간 (초)", "Idle Timeout (s)"],
    set_pin: ["VRAM 임대 고정 (lease_pinned)", "Pin VRAM Lease (lease_pinned)"], set_deep: ["심층 절전 진입 시간 (초)", "Deep Sleep Threshold (s)"],
    set_fdiff: ["Fovea 변화 감지 임계치 (1–64)", "Fovea Diff Threshold (1–64)"], set_ftiles: ["Fovea 최대 활성 타일 수 (4–256)", "Fovea Max Active Tiles (4–256)"],
    set_sleep: ["야간 자율 수면 통합", "Autonomous Night Sleep"], set_tbw: ["일일 NVMe TBW 쓰기 상한 (GB)", "Daily NVMe TBW Write Cap (GB)"],
    set_maxws: ["최대 병렬 작업장 수 (1–8)", "Max Parallel Workspaces (1–8)"],
    set_reset: ["기본값 복원", "Reset Defaults"], set_revert: ["되돌리기", "Revert"], set_save: ["변경사항 저장", "Save Changes"],
    a11y_h2: ["접근성 및 데스크톱 통합", "Accessibility & Desktop Integration"],
    a11y_sub: ["글꼴 확대, WCAG AAA 고대비, 동작 줄이기, 스크린 리더 안내 및 Ubuntu 접근성 연동을 실시간 적용합니다.", "Live font scaling, WCAG AAA high contrast, reduced motion, screen reader hints, and Ubuntu sync."],
    a11y_scale_lbl: ["글꼴 확대 비율 (100%–150%)", "Font Scale (100%–150%)"],
    a11y_scale_help: ["가로 스크롤 없이 전체 UI 텍스트와 조작 영역을 비례 확대합니다.", "Proportionally scales UI text and hit areas with zero horizontal overflow."],
    a11y_hc_lbl: ["WCAG AAA 고대비 모드", "WCAG AAA High Contrast"],
    a11y_hc_help: ["옻칠 배경 위 초고대비 잉크(#F7FAFC)와 선명한 경계·포커스 링을 적용합니다.", "Enables #F7FAFC primary ink, #3A4E63 borders, and crisp #4FD1BE focus rings."],
    a11y_rm_lbl: ["동작 줄이기 (Reduce Motion)", "Reduce Motion"],
    a11y_rm_help: ["모든 전환 효과와 애니메이션을 비활성화하여 시각 피로를 줄입니다.", "Disables UI transitions and animations for motion comfort."],
    a11y_sr_lbl: ["스크린 리더 실시간 안내", "Screen Reader Live Announcements"],
    a11y_sr_help: ["탭 전환, 다이얼·게임 모드 변경, 모델 작업 및 모달 선택을 aria-live로 알립니다.", "Announces tab switches, dial/game-mode updates, model actions, and modal selections."],
    a11y_kbd_lbl: ["키보드 단축키 힌트 표시", "Show Keyboard Shortcut Hints"],
    a11y_kbd_help: ["상단 내비게이션과 명령 팔레트에 [Alt+1..3], [Ctrl+K] 배지를 표시합니다.", "Displays subtle [Alt+1..3] and [Ctrl+K] shortcut badges."],
    a11y_ubu_lbl: ["Ubuntu 데스크톱 접근성 동기화", "Ubuntu Desktop Accessibility Sync"],
    a11y_ubu_help: ["저장 시 GNOME/Ubuntu 데스크톱 글꼴 배율·고대비·모션 정책과의 연동을 허용합니다.", "Allows syncing scale, high-contrast, and motion preferences with Ubuntu GNOME."],
    cmd_title: ["빠른 명령 팔레트", "Quick Command Palette"],
    cmd_ph: ["명령 검색 (탭 이동, 게임 모드, 다이얼 12/45/60/80%, 고대비, 언어)...", "Search commands (tabs, game mode, dial 12/45/60/80%, contrast, language)..."],
    cmd_empty: ["일치하는 명령이 없습니다.", "No matching commands."],
  };

  const SELECTOR_MAP = [
    ["#nav-deck", "nav_deck"], ["#nav-models", "nav_models"], ["#nav-settings", "nav_settings"],
    ["#btn-refresh", "refresh"], ["#btn-cmd-palette", "cmd_open"],
    ["#sec-telemetry h1", "deck_h1"], ["#sec-telemetry .section-sub", "deck_sub"],
    ["#sec-dial h2", "dial_h2"], ["#sec-dial .section-sub", "dial_sub"],
    ['[data-preset="12"]', "dial_p12"], ['[data-preset="45"]', "dial_p45"], ['[data-preset="60"]', "dial_p60"],
    ['label[for="dial-reserve-range"]', "dial_range_lbl"], ['label[for="dial-idle-input"]', "dial_idle_lbl"],
    ["#btn-dial-apply", "apply"], [".dial-preview .preview-title", "dial_prev_title"],
    ["#sec-workspaces h2", "ws_h2"], ["#sec-workspaces .section-sub", "ws_sub"],
    ["#btn-ws-create-toggle", "ws_create"], ["#btn-ws-send", "ws_send"],
    ["#rail-tab-bus", "rail_bus"], ["#rail-tab-hub", "rail_hub"],
    ["#rail-panel-bus .rail-block:first-child h2", "ports_h2"], ["#btn-port-alloc", "port_alloc"], ["#btn-port-proxy-toggle", "port_proxy"],
    ["#rail-panel-bus .rail-block:last-child h2", "apps_h2"], ["#rail-panel-hub .rail-block:first-child h2", "guard_h2"],
    ["#rail-panel-hub .rail-block:last-child h2", "fovea_h2"], ["#sec-console-ext .ext-block:first-child h2", "chat_h2"],
    ["#ext-chat-send", "chat_send"], ["#sec-console-ext .ext-block:last-child h2", "events_h2"],
    ["#view-models h1", "models_h1"], ["#view-models .settings-header .section-sub", "models_sub"],
    ["#view-models .models-top-grid .deck-section:first-child h2", "mh_loaded_h2"], ["#mh-unload-btn", "mh_unload"],
    ["#view-models .models-top-grid .deck-section:last-child h2", "mh_scan_h2"], ["#mh-scan-btn", "mh_scan_btn"],
    ["#view-models .models-bottom-grid .deck-section:first-child h2", "mh_wb_h2"], ["#mh-vmoe-toggle", "mh_vmoe"],
    ['label[for="mh-import-src"]', "mh_src_lbl"], ["#mh-inspect-btn", "mh_inspect"],
    ['label[for="mh-import-out"]', "mh_out_lbl"], ["#mh-import-submit", "mh_import_btn"],
    ["#view-models .models-bottom-grid .deck-section:last-child h2", "mh_jobs_h2"],
    ["#view-settings .settings-header h1", "set_h1"], ["#view-settings .settings-header .section-sub", "set_sub"],
    ["#stab-power", "stab_power"], ["#stab-guard", "stab_guard"], ["#stab-vision", "stab_vision"], ["#stab-system", "stab_system"],
    ['label[for="set-reserve-pct"]', "set_reserve"], ['label[for="set-idle-timeout"]', "set_idle"],
    ['label[for="set-lease-pinned"]', "set_pin"], ['label[for="set-deepsleep"]', "set_deep"],
    ['label[for="set-fovea-diff"]', "set_fdiff"], ['label[for="set-fovea-tiles"]', "set_ftiles"],
    ['label[for="set-auto-sleep"]', "set_sleep"], ['label[for="set-tbw-cap"]', "set_tbw"],
    ['label[for="set-max-ws"]', "set_maxws"],
    ["#btn-settings-reset", "set_reset"], ["#btn-settings-revert", "set_revert"], ["#btn-settings-save", "set_save"],
  ];

  const aState = {
    lang: "ko", fontScale: 100, highContrast: false, reduceMotion: false,
    srHints: true, kbdHints: true, paletteOpen: false, paletteIdx: 0,
    paletteEl: null, lastFocus: null,
  };

  function t(key) { const p = DICT[key]; return p ? (aState.lang === "en" ? p[1] : p[0]) : key; }

  function setLeadingText(el, text) {
    if (!el) return;
    for (let i = 0; i < el.childNodes.length; i++) {
      if (el.childNodes[i].nodeType === 3) {
        if (el.childNodes[i].nodeValue !== text) el.childNodes[i].nodeValue = text;
        return;
      }
    }
    el.insertBefore(document.createTextNode(text), el.firstChild);
  }

  function applyI18n(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-i18n]").forEach((el) => { const k = el.getAttribute("data-i18n"); if (DICT[k]) setLeadingText(el, t(k)); });
    if (scope === document) {
      SELECTOR_MAP.forEach(([sel, key]) => { const el = document.querySelector(sel); if (el) setLeadingText(el, t(key)); });
      document.querySelectorAll("[data-setting-bool] .switch-label").forEach((lbl) => {
        const btn = lbl.closest("[data-setting-bool]"), on = btn && btn.getAttribute("aria-checked") === "true";
        lbl.textContent = on ? (aState.lang === "en" ? "On" : "활성") : (aState.lang === "en" ? "Off" : "해제");
      });
      document.documentElement.lang = aState.lang;
      document.title = aState.lang === "en" ? "DAEHAN OS v4.2 — Control Console" : "DAEHAN OS v4.2 — 관제 콘솔";
      if (window.DaehanFsPicker && window.DaehanFsPicker.syncI18n) window.DaehanFsPicker.syncI18n();
    }
  }

  function ensureLiveRegion() {
    let reg = $("a11y-live-region");
    if (!reg) {
      reg = document.createElement("div");
      reg.id = "a11y-live-region"; reg.className = "sr-only";
      reg.setAttribute("role", "status"); reg.setAttribute("aria-live", "polite"); reg.setAttribute("aria-atomic", "true");
      document.body.appendChild(reg);
    }
    return reg;
  }

  function announce(koMsg, enMsg) {
    if (!aState.srHints) return;
    const reg = ensureLiveRegion(), msg = aState.lang === "en" ? (enMsg || koMsg) : koMsg;
    if (!msg) return;
    reg.textContent = "";
    window.requestAnimationFrame(() => { reg.textContent = msg; });
  }

  function applySettings(settings) {
    const s = settings || {}, prevLang = aState.lang;
    const pct = Math.max(100, Math.min(150, Math.round(Number(s.font_scale_pct) || 100)));
    aState.fontScale = pct; aState.highContrast = Boolean(s.high_contrast); aState.reduceMotion = Boolean(s.reduce_motion);
    aState.srHints = s.screen_reader_hints !== undefined ? Boolean(s.screen_reader_hints) : true;
    aState.kbdHints = s.keyboard_hints !== undefined ? Boolean(s.keyboard_hints) : true;
    aState.lang = String(s.language || "ko").toLowerCase() === "en" ? "en" : "ko";

    const root = document.documentElement;
    root.style.setProperty("--ui-scale", (pct / 100).toFixed(2));
    root.style.fontSize = `${pct}%`;
    root.setAttribute("data-font-scaled", pct > 100 ? "true" : "false");
    root.setAttribute("data-high-contrast", aState.highContrast ? "true" : "false");
    root.setAttribute("data-reduce-motion", aState.reduceMotion ? "true" : "false");
    root.setAttribute("data-kbd-hints", aState.kbdHints ? "true" : "false");

    const scaleOut = $("set-font-scale-val"), scaleSel = $("set-font-scale-select"), scaleRange = $("set-font-scale-range");
    if (scaleOut) scaleOut.textContent = `${pct}%`;
    if (scaleRange) {
      scaleRange.style.setProperty("--fill-ratio", ((pct - 100) / 50).toFixed(4));
      if (document.activeElement !== scaleRange) scaleRange.value = String(pct);
    }
    if (scaleSel && document.activeElement !== scaleSel) {
      const opt = Array.from(scaleSel.options).find((o) => Number(o.value) === pct);
      scaleSel.value = opt ? String(pct) : "100";
    }
    ensureLiveRegion();
    if (aState.lang !== prevLang || aState.lang === "en") applyI18n(document);
    if (aState.paletteOpen) renderPaletteList();
  }

  function injectKbdHints() {
    [["nav-deck", "Alt+1"], ["nav-models", "Alt+2"], ["nav-settings", "Alt+3"], ["btn-cmd-palette", "Ctrl+K"]].forEach(([id, key]) => {
      const btn = $(id);
      if (!btn || btn.querySelector(".kbd-hint")) return;
      btn.setAttribute("aria-keyshortcuts", key.replace("Ctrl", "Control"));
      const k = document.createElement("kbd");
      k.className = "kbd-hint"; k.setAttribute("aria-hidden", "true"); k.textContent = key;
      btn.appendChild(k);
    });
  }

  function getCommands() {
    const UI = window.DAEHAN_UI;
    return [
      { id: "v-deck", ko: "관제 데크로 이동", en: "Switch to Command Deck", kbd: "Alt+1", run: () => UI && UI.setActiveView("deck") },
      { id: "v-models", ko: "모델 허브로 이동", en: "Switch to Model Hub", kbd: "Alt+2", run: () => UI && UI.setActiveView("models") },
      { id: "v-settings", ko: "통합 설정으로 이동", en: "Switch to Settings", kbd: "Alt+3", run: () => UI && UI.setActiveView("settings") },
      { id: "gm", ko: "게임 모드 전환 (80% VRAM 확보)", en: "Toggle Game Mode (80% VRAM)", kbd: "GM", run: () => { if (UI) UI.setActiveView("deck"); const b = $("ext-gm-btn"); if (b) b.click(); } },
      { id: "d-12", ko: "유보율 다이얼 12% (최대 속도)", en: "Dial Preset 12% (Max Speed)", kbd: "12%", run: () => UI && UI.setDialPreset && UI.setDialPreset(12) },
      { id: "d-45", ko: "유보율 다이얼 45% (균형 공존)", en: "Dial Preset 45% (Balanced)", kbd: "45%", run: () => UI && UI.setDialPreset && UI.setDialPreset(45) },
      { id: "d-60", ko: "유보율 다이얼 60% (저메모리)", en: "Dial Preset 60% (Low VRAM)", kbd: "60%", run: () => UI && UI.setDialPreset && UI.setDialPreset(60) },
      { id: "d-80", ko: "유보율 다이얼 80% (최대 여유)", en: "Dial Preset 80% (Max Reserve)", kbd: "80%", run: () => UI && UI.setDialPreset && UI.setDialPreset(80) },
      { id: "finder", ko: "모델 파일 · 폴더 탐색기 열기", en: "Open Model File/Folder Finder", kbd: "FS", run: () => { if (UI) UI.setActiveView("models"); const b = $("mh-scan-browse"); if (b) b.click(); } },
      { id: "hc", ko: "WCAG AAA 고대비 모드 전환", en: "Toggle High Contrast (WCAG AAA)", kbd: "AAA", run: () => UI && UI.setSetting && UI.setSetting("high_contrast", !aState.highContrast, true) },
      { id: "lang", ko: "표시 언어 전환 (한국어 ↔ English)", en: "Toggle Language (KO ↔ EN)", kbd: "KO/EN", run: () => UI && UI.setSetting && UI.setSetting("language", aState.lang === "ko" ? "en" : "ko", true) },
    ];
  }

  function filteredCommands() {
    const q = ($("cmd-palette-input") ? $("cmd-palette-input").value : "").trim().toLowerCase();
    return getCommands().filter((c) => !q || c.ko.toLowerCase().includes(q) || c.en.toLowerCase().includes(q) || c.kbd.toLowerCase().includes(q));
  }

  function ensurePalette() {
    if (aState.paletteEl) return aState.paletteEl;
    const el = document.createElement("div");
    el.id = "daehan-cmd-palette"; el.className = "cmd-backdrop"; el.hidden = true;
    el.innerHTML = `<div class="cmd-dialog optic-surface" role="dialog" aria-modal="true" aria-labelledby="cmd-palette-title">
      <div class="cmd-head"><h2 id="cmd-palette-title" data-i18n="cmd_title">빠른 명령 팔레트</h2><button id="cmd-close-btn" type="button" class="btn btn-ghost btn-xs" data-i18n="close" data-ui-exempt>닫기</button></div>
      <label for="cmd-palette-input" class="sr-only">명령 검색</label>
      <input id="cmd-palette-input" type="text" class="input-field cmd-input" autocomplete="off" data-ui-exempt>
      <ul id="cmd-palette-list" class="cmd-list" role="listbox" aria-label="명령 목록"></ul>
    </div>`;
    document.body.appendChild(el);
    aState.paletteEl = el;
    el.addEventListener("click", (e) => {
      if (e.target === el) return closeCommandPalette();
      const btn = e.target.closest("[data-cmd-id]");
      if (btn) execCommandById(btn.getAttribute("data-cmd-id"));
    });
    $("cmd-close-btn").addEventListener("click", closeCommandPalette);
    $("cmd-palette-input").addEventListener("input", () => { aState.paletteIdx = 0; renderPaletteList(); });
    el.addEventListener("keydown", (e) => {
      if (!aState.paletteOpen || isIme(e)) return;
      const items = filteredCommands();
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeCommandPalette(); }
      else if (e.key === "Tab") {
        const list = Array.from(el.querySelectorAll("button:not(:disabled), input:not(:disabled)")).filter((x) => !x.hidden);
        if (list.length) {
          if (e.shiftKey && document.activeElement === list[0]) { e.preventDefault(); list[list.length - 1].focus(); }
          else if (!e.shiftKey && document.activeElement === list[list.length - 1]) { e.preventDefault(); list[0].focus(); }
        }
      } else if (e.key === "ArrowDown" && items.length) { e.preventDefault(); aState.paletteIdx = (aState.paletteIdx + 1) % items.length; renderPaletteList(); }
      else if (e.key === "ArrowUp" && items.length) { e.preventDefault(); aState.paletteIdx = (aState.paletteIdx - 1 + items.length) % items.length; renderPaletteList(); }
      else if (e.key === "Enter" && items[aState.paletteIdx]) { e.preventDefault(); execCommandById(items[aState.paletteIdx].id); }
    });
    return el;
  }

  function renderPaletteList() {
    const list = $("cmd-palette-list"), inp = $("cmd-palette-input"), title = $("cmd-palette-title");
    if (!list || !inp) return;
    if (title) title.textContent = t("cmd_title");
    inp.placeholder = t("cmd_ph");
    const items = filteredCommands();
    if (aState.paletteIdx >= items.length) aState.paletteIdx = 0;
    if (!items.length) { list.innerHTML = `<li class="cmd-empty">${t("cmd_empty")}</li>`; return; }
    const esc = window.DAEHAN_UI ? window.DAEHAN_UI.esc : (s) => String(s);
    list.innerHTML = items.map((c, idx) => `<li role="option" aria-selected="${idx === aState.paletteIdx}"><button type="button" class="cmd-item${idx === aState.paletteIdx ? " is-active" : ""}" data-cmd-id="${esc(c.id)}" data-ui-exempt><span>${esc(aState.lang === "en" ? c.en : c.ko)}</span><kbd class="kbd-hint">${esc(c.kbd)}</kbd></button></li>`).join("");
  }

  function execCommandById(id) {
    const cmd = getCommands().find((c) => c.id === id);
    closeCommandPalette();
    if (cmd) { cmd.run(); announce(`실행됨: ${cmd.ko}`, `Executed: ${cmd.en}`); }
  }

  function openCommandPalette() {
    const el = ensurePalette();
    aState.paletteOpen = true; aState.paletteIdx = 0; aState.lastFocus = document.activeElement;
    $("cmd-palette-input").value = ""; el.hidden = false; renderPaletteList(); $("cmd-palette-input").focus();
    announce("빠른 명령 팔레트 열림", "Command palette opened");
  }

  function closeCommandPalette() {
    if (!aState.paletteOpen || !aState.paletteEl) return;
    aState.paletteOpen = false; aState.paletteEl.hidden = true;
    const prev = aState.lastFocus; aState.lastFocus = null;
    if (prev && typeof prev.focus === "function") { try { prev.focus(); } catch (_) {} }
  }

  function bindGlobalShortcuts() {
    const skip = $("skip-to-main");
    if (skip) skip.addEventListener("click", (e) => {
      e.preventDefault();
      const target = document.querySelector("#view-deck:not([hidden]) main, #view-models:not([hidden]), #view-settings:not([hidden])");
      if (target) { target.setAttribute("tabindex", "-1"); target.focus(); }
    });
    const cmdBtn = $("btn-cmd-palette");
    if (cmdBtn) cmdBtn.addEventListener("click", () => (aState.paletteOpen ? closeCommandPalette() : openCommandPalette()));
    const scaleSel = $("set-font-scale-select");
    if (scaleSel) scaleSel.addEventListener("change", () => {
      const v = Number(scaleSel.value);
      if (window.DAEHAN_UI && window.DAEHAN_UI.setSetting && Number.isFinite(v)) window.DAEHAN_UI.setSetting("font_scale_pct", v, false);
    });
    document.body.addEventListener("click", (e) => {
      if (e.target.closest("#ext-gm-btn")) announce("게임 모드 전환 요청됨", "Game mode toggle requested");
    });

    window.addEventListener("keydown", (e) => {
      if (isIme(e)) return;
      if ((e.ctrlKey || e.metaKey) && !e.altKey && String(e.key).toLowerCase() === "k") {
        e.preventDefault();
        if (aState.paletteOpen) closeCommandPalette(); else openCommandPalette();
        return;
      }
      if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
        const UI = window.DAEHAN_UI;
        if (!UI) return;
        if (e.key === "1") { e.preventDefault(); UI.setActiveView("deck"); }
        else if (e.key === "2") { e.preventDefault(); UI.setActiveView("models"); }
        else if (e.key === "3") { e.preventDefault(); UI.setActiveView("settings"); }
      }
    });
  }

  function init() {
    injectKbdHints(); ensureLiveRegion(); bindGlobalShortcuts();
    const UI = window.DAEHAN_UI;
    if (UI) {
      if (typeof UI.getSettings === "function") applySettings(UI.getSettings());
      UI.onViewChange((view) => {
        const names = { deck: ["관제 데크", "Command Deck"], models: ["모델 허브", "Model Hub"], settings: ["통합 설정", "Settings"] };
        const p = names[view] || [view, view];
        announce(`화면 전환: ${p[0]}`, `Switched to ${p[1]}`);
        if (aState.lang === "en") applyI18n(document);
      });
    }
  }

  window.DaehanA11y = {
    applySettings, applyI18n, t, getLang: () => aState.lang, announce,
    openCommandPalette, closeCommandPalette,
    setLanguage: (l) => applySettings({ ...(window.DAEHAN_UI && window.DAEHAN_UI.getSettings ? window.DAEHAN_UI.getSettings() : {}), language: l }),
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
