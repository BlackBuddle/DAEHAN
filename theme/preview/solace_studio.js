/* DAEHAN Solace v3.6.0 Companion & 60 Hz Optical Reticle Studio (<= 350 LOC) */
(function () {
  "use strict";
  const canvas = document.getElementById("solace-reticle-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const C = { jade: "#3EC9B0", gold: "#C9B27C", pearl: "#E6F2EE", ink: "#0B0E11", warn: "#E0B866", err: "#E26D67", stale: "#7E919B", crimson: "#D64545", indigo: "#2B6CB0" };
  const SCENARIOS = {
    idle: {
      pill: "AIR-GAP OK · v3.6.0", pillClass: "sev-ok", sensitive: false,
      vram: { val: 66.4, txt: "66.4%", sev: "ok", max: 100, pts: [64.2, 65.1, 65.8, 66.0, 66.2, 66.4, 66.4] },
      psi: { val: 1.8, txt: "1.8%", sev: "ok", max: 100, pts: [2.4, 2.1, 1.9, 2.0, 1.7, 1.9, 1.8] },
      kv: { val: 94.2, txt: "94.2%", sev: "ok", max: 100, pts: [92.8, 93.1, 93.5, 93.9, 94.0, 94.2, 94.2] },
      tps: { val: 124.9, txt: "124.9 tok/s", sev: "ok", max: 150, pts: [96.0, 108.4, 114.2, 119.5, 122.1, 123.8, 124.9] },
      think: "<think> Set-of-Mark [1] 디스플레이 해상도 버튼과 27L ViT 좌표 [771, 302] 일치 확인. CoPilot 인간 클릭 승인 대기.",
      vlmNote: "BMP 0-Disk · sensory://screen 활성",
      feedback: "유휴 공존 상태 · VRAM 66.4% 여유 · 0600 HMAC 승인 대기 중",
    },
    spec: {
      pill: "SPEC 124.9 tok/s · ACTIVE", pillClass: "sev-ok", sensitive: false,
      vram: { val: 58.2, txt: "58.2%", sev: "ok", max: 100, pts: [66.4, 63.0, 60.8, 59.5, 58.9, 58.4, 58.2] },
      psi: { val: 6.4, txt: "6.4%", sev: "ok", max: 100, pts: [1.8, 3.2, 4.9, 5.8, 6.2, 6.5, 6.4] },
      kv: { val: 82.6, txt: "82.6%", sev: "ok", max: 100, pts: [94.2, 90.4, 88.1, 86.2, 84.5, 83.1, 82.6] },
      tps: { val: 124.9, txt: "124.9 tok/s", sev: "ok", max: 150, pts: [106.6, 112.4, 117.8, 120.9, 122.8, 124.2, 124.9] },
      think: "<think> PromptLookup 16K + EMA Speculative Gate 활성 · 27L ViT 시각 그라운딩 682 ms warm TTFT 완료.",
      vlmNote: "27L ViT 첨부 완료 (1280x720 BMP, 0 Disk)",
      feedback: "SPEC 추론 중 · 124.9 tok/s · VRAM reserve >= 12% 바닥 준수",
    },
    psi: {
      pill: "PSI 10ms YIELD · RECLAIM", pillClass: "sev-warn", sensitive: false,
      vram: { val: 16.4, txt: "16.4%", sev: "warn", max: 100, pts: [48.0, 39.2, 31.0, 24.5, 19.8, 17.2, 16.4] },
      psi: { val: 34.2, txt: "34.2%", sev: "warn", max: 100, pts: [6.4, 12.0, 19.5, 26.8, 31.4, 35.0, 34.2] },
      kv: { val: 48.0, txt: "48.0%", sev: "ok", max: 100, pts: [82.6, 74.0, 66.2, 59.8, 54.1, 50.2, 48.0] },
      tps: { val: 18.4, txt: "18.4 tok/s", sev: "warn", max: 150, pts: [110.0, 82.0, 56.4, 38.2, 26.0, 20.1, 18.4] },
      think: "<think> 10 ms PSI 압력 34.2% 감지 -> 500 ms VRAM 자동 회수 및 사람 입력 2.5초 양보 모드 전환.",
      vlmNote: "PSI 양보 중 · 정적 프레임 dHash 스킵",
      feedback: "PSI 10ms 양보 활성 · 게임/IDE 전경 우선권 보호 및 VRAM 회수",
    },
    sensitive: {
      pill: "PRIVACY GUARD · VLM BLOCKED", pillClass: "sev-warn", sensitive: true,
      vram: { val: 64.0, txt: "64.0%", sev: "ok", max: 100, pts: [63.5, 63.8, 64.0, 64.0, 64.0, 64.0, 64.0] },
      psi: { val: 1.2, txt: "1.2%", sev: "ok", max: 100, pts: [1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2] },
      kv: { val: 91.8, txt: "91.8%", sev: "ok", max: 100, pts: [91.5, 91.6, 91.7, 91.8, 91.8, 91.8, 91.8] },
      tps: { val: 0.0, txt: "-- tok/s", sev: "stale", max: 150, pts: [44.5, 22.0, 0.0, 0.0, 0.0, 0.0, 0.0] },
      think: "<think> [4] password text 요소 감지 -> Fail-Closed 시각 캡처 전면 차단 (0 B 픽셀 전송, 라벨 •••• 마스킹).",
      vlmNote: "suppressed_sensitive · 픽셀 캡처 0 B 차단",
      feedback: "비밀번호 화면 차단됨 · 27L ViT 캡처 및 평문 로깅이 물리적으로 차단되었습니다.",
    },
  };
  const SOM = [
    { id: 1, label: "[1] 디스플레이 해상도", x: 0.67, y: 0.25, w: 0.21, h: 0.11, sensitive: false, tainted: false },
    { id: 2, label: "[2] 문서 폴더 열기", x: 0.24, y: 0.28, w: 0.19, h: 0.10, sensitive: false, tainted: false },
    { id: 3, label: "[3] Firefox 주소창", x: 0.18, y: 0.60, w: 0.30, h: 0.10, sensitive: false, tainted: true },
    { id: 4, label: "[4] 비밀번호 입력창 (••••)", x: 0.61, y: 0.61, w: 0.24, h: 0.11, sensitive: true, tainted: false },
  ];
  const st = {
    scenario: "idle", mode: "CoPilot", vlmEnabled: true, activeSomId: 1, angle: 0,
    pointer: { x: 0.771, y: 0.302 }, trail: [], ripples: [],
    reducedMotion: !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches),
  };
  const $ = (id) => document.getElementById(id);
  const elPill = $("solace-live-pill"), elThink = $("solace-think-text"), elVlmBtn = $("solace-vlm-toggle");
  const elVlmNote = $("solace-vlm-note"), elFeedback = $("solace-feedback"), elHmacCard = $("solace-hmac-card");
  const elVlmCoord = $("reticle-vlm-coord"), elPxCoord = $("reticle-px-coord"), elTarget = $("reticle-target-label");

  function renderGauge(key, spec) {
    const valEl = $("sg-val-" + key), segEl = $("sg-segs-" + key), spEl = $("sg-spark-" + key);
    if (valEl) valEl.textContent = spec.txt;
    if (segEl) {
      const lit = spec.sev === "stale" ? 0 : Math.max(1, Math.min(12, Math.round((spec.val / spec.max) * 12)));
      segEl.innerHTML = "";
      for (let i = 0; i < 12; i += 1) {
        const d = document.createElement("div");
        d.className = "solace-seg-cell" + (i < lit ? (i === 11 && spec.sev === "ok" ? " lit-gold" : " lit-" + spec.sev) : "");
        segEl.appendChild(d);
      }
    }
    if (spEl && spec.pts.length >= 2) {
      const stroke = spec.sev === "warn" ? C.warn : spec.sev === "err" ? C.err : spec.sev === "stale" ? C.stale : C.jade;
      const pts = spec.pts.map((v, i) => [3 + (i / (spec.pts.length - 1)) * 134, 21 - Math.max(0, Math.min(1, v / spec.max)) * 18]);
      const poly = pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
      const last = pts[pts.length - 1];
      spEl.innerHTML = '<polyline fill="none" stroke="' + stroke + '" stroke-width="1.6" points="' + poly + '"/><circle cx="' + last[0].toFixed(1) + '" cy="' + last[1].toFixed(1) + '" r="2.4" fill="' + C.pearl + '"/>';
    }
  }

  function syncVlmUi() {
    const sc = SCENARIOS[st.scenario];
    if (!elVlmBtn || !elVlmNote) return;
    elVlmBtn.classList.remove("is-active", "is-blocked");
    if (sc.sensitive) {
      elVlmBtn.classList.add("is-blocked");
      elVlmBtn.setAttribute("aria-pressed", "false");
      elVlmNote.textContent = sc.vlmNote;
    } else if (st.vlmEnabled) {
      elVlmBtn.classList.add("is-active");
      elVlmBtn.setAttribute("aria-pressed", "true");
      elVlmNote.textContent = sc.vlmNote;
    } else {
      elVlmBtn.setAttribute("aria-pressed", "false");
      elVlmNote.textContent = "시각 그라운딩 비활성 · AT-SPI2 전용";
    }
  }

  function updateCoordReadout(nx, ny, label) {
    if (elVlmCoord) elVlmCoord.textContent = "VLM [" + Math.round(nx * 1000) + ", " + Math.round(ny * 1000) + "]";
    if (elPxCoord) elPxCoord.textContent = Math.round(nx * 1920) + ", " + Math.round(ny * 1080) + " px";
    if (label && elTarget) elTarget.textContent = label;
  }

  function spawnRipple(nx, ny) {
    st.ripples.push({ nx, ny, age: 0 });
    if (st.ripples.length > 6) st.ripples.shift();
  }

  function selectSom(id, withRipple) {
    const t = SOM.find((item) => item.id === id);
    if (!t) return;
    st.activeSomId = id;
    document.querySelectorAll("[data-som-id]").forEach((b) => b.classList.toggle("is-active", Number(b.dataset.somId) === id));
    const cx = t.x + t.w * 0.5, cy = t.y + t.h * 0.5;
    st.pointer = { x: cx, y: cy };
    updateCoordReadout(cx, cy, t.label);
    if (withRipple) spawnRipple(cx, cy);
    drawFrame(0);
  }

  function applyScenario(name) {
    const sc = SCENARIOS[name];
    if (!sc) return;
    st.scenario = name;
    document.querySelectorAll("[data-solace-scenario]").forEach((b) => {
      const active = b.dataset.solaceScenario === name;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    if (elPill) { elPill.textContent = sc.pill; elPill.className = "solace-pill tnum " + sc.pillClass; }
    ["vram", "psi", "kv", "tps"].forEach((k) => renderGauge(k, sc[k]));
    if (elThink) elThink.textContent = sc.think;
    if (elFeedback) elFeedback.textContent = sc.feedback;
    if (elHmacCard) { elHmacCard.classList.toggle("is-warn", sc.sensitive || name === "psi"); elHmacCard.classList.remove("is-err"); }
    if (sc.sensitive) selectSom(4, false);
    syncVlmUi();
    drawFrame(0);
  }

  function roundBox(x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
    else ctx.rect(x, y, w, h);
  }

  function drawFrame(dtSec) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = Math.round(rect.width * dpr), ch = Math.round(rect.height * dpr);
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    ctx.clearRect(0, 0, w, h);

    // 1. Set-of-Mark [1..4] boxes
    SOM.forEach((t) => {
      const bx = t.x * w, by = t.y * h, bw = t.w * w, bh = t.h * h;
      const stroke = t.sensitive ? C.warn : t.tainted ? C.gold : C.jade;
      ctx.fillStyle = t.sensitive ? "rgba(224,184,102,0.16)" : t.id === st.activeSomId ? "rgba(62,201,176,0.14)" : "rgba(16,21,27,0.58)";
      ctx.strokeStyle = stroke;
      ctx.lineWidth = t.id === st.activeSomId ? 2.2 : 1.2;
      roundBox(bx, by, bw, bh, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = stroke;
      roundBox(bx, Math.max(4, by - 20), 26, 17, 4); ctx.fill();
      ctx.fillStyle = C.ink; ctx.font = "700 11px JetBrains Mono, monospace";
      ctx.fillText("[" + t.id + "]", bx + 4, Math.max(16, by - 8));
      ctx.fillStyle = C.pearl; ctx.font = "600 11.5px Noto Sans CJK KR, sans-serif";
      ctx.fillText(t.label, bx + 8, by + bh * 0.58);
    });

    // 2. Smooth celadon pointer trail
    for (let i = 0; i < st.trail.length - 1; i += 1) {
      const f = (i + 1) / st.trail.length;
      ctx.strokeStyle = "rgba(62,201,176," + (0.36 * f).toFixed(3) + ")";
      ctx.lineWidth = 1.0 + 1.8 * f;
      ctx.beginPath();
      ctx.moveTo(st.trail[i].x * w, st.trail[i].y * h);
      ctx.lineTo(st.trail[i + 1].x * w, st.trail[i + 1].y * h);
      ctx.stroke();
    }

    // 3. Spring-damped dual click ripples
    st.ripples = st.ripples.filter((r) => {
      r.age += dtSec;
      const p = Math.min(1, r.age / 0.58), ease = 1 - Math.pow(1 - p, 3);
      ctx.strokeStyle = "rgba(62,201,176," + ((1 - p) * 0.9).toFixed(3) + ")";
      ctx.lineWidth = 2.4 * (1 - p * 0.5);
      ctx.beginPath(); ctx.arc(r.nx * w, r.ny * h, 8 + ease * 36, 0, Math.PI * 2); ctx.stroke();
      if (r.age > 0.08) {
        const p2 = Math.min(1, (r.age - 0.08) / 0.45);
        ctx.strokeStyle = "rgba(230,242,238," + ((1 - p2) * 0.72).toFixed(3) + ")";
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.arc(r.nx * w, r.ny * h, 4 + (1 - Math.pow(1 - p2, 3)) * 22, 0, Math.PI * 2); ctx.stroke();
      }
      return p < 1;
    });

    // 4. 60 Hz Optical Reticle (Celadon S-Arc + Pale Gold Gimbal + Crimson/Indigo Dual Dots)
    const cx = st.pointer.x * w, cy = st.pointer.y * h, rad = 18, a = st.angle;
    ctx.lineCap = "round"; ctx.strokeStyle = C.jade; ctx.lineWidth = 2.0;
    ctx.beginPath(); ctx.arc(cx, cy, rad, a + 0.18, a + 1.42); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, rad, a + Math.PI + 0.18, a + Math.PI + 1.42); ctx.stroke();
    ctx.strokeStyle = "rgba(201,178,124,0.76)"; ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.arc(cx, cy, rad * 0.72, a + 1.75, a + 2.65); ctx.stroke();
    const dx = rad * Math.cos(a), dy = rad * Math.sin(a);
    ctx.fillStyle = C.crimson; ctx.beginPath(); ctx.arc(cx + dx, cy + dy, 3.0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = C.indigo; ctx.beginPath(); ctx.arc(cx - dx, cy - dy, 3.0, 0, Math.PI * 2); ctx.fill();

    // 5. Top-right HUD & Fail-Closed Privacy Shield
    const hud = "DAEHAN SOLACE · " + st.mode.toUpperCase() + " · ESCx2 STOP";
    ctx.font = "700 11px JetBrains Mono, monospace";
    const hw = ctx.measureText(hud).width + 24;
    ctx.fillStyle = "rgba(16,21,27,0.90)"; ctx.strokeStyle = "rgba(201,178,124,0.72)"; ctx.lineWidth = 1;
    roundBox(w - hw - 12, 12, hw, 24, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = C.jade; ctx.beginPath(); ctx.arc(w - hw - 2, 24, 3, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = C.pearl; ctx.fillText(hud, w - hw + 6, 28);
    if (SCENARIOS[st.scenario].sensitive) {
      ctx.fillStyle = "rgba(11,14,17,0.80)"; ctx.strokeStyle = C.warn; ctx.lineWidth = 1.5;
      roundBox(14, h - 46, Math.min(w - 28, 396), 32, 8); ctx.fill(); ctx.stroke();
      ctx.fillStyle = C.warn; ctx.font = "700 11.5px Noto Sans CJK KR, sans-serif";
      ctx.fillText("FAIL-CLOSED PRIVACY GUARD · 비밀번호 화면 감지 (27L ViT 캡처 0 B 차단)", 24, h - 26);
    }
  }

  document.querySelectorAll("[data-solace-scenario]").forEach((b) => b.addEventListener("click", () => applyScenario(b.dataset.solaceScenario)));
  document.querySelectorAll("[data-solace-mode]").forEach((b) => {
    b.addEventListener("click", () => {
      st.mode = b.dataset.solaceMode || "CoPilot";
      document.querySelectorAll("[data-solace-mode]").forEach((o) => { o.classList.toggle("is-active", o === b); o.setAttribute("aria-pressed", String(o === b)); });
      if (elFeedback) elFeedback.textContent = "모드 전환 완료: " + st.mode + " · 광학 오버레이 HUD 동기화";
      drawFrame(0);
    });
  });
  if (elVlmBtn) {
    elVlmBtn.addEventListener("click", () => {
      if (SCENARIOS[st.scenario].sensitive) { if (elFeedback) elFeedback.textContent = "비밀번호 화면에서는 27L ViT 캡처를 켤 수 없습니다 (Fail-Closed)."; return; }
      st.vlmEnabled = !st.vlmEnabled; syncVlmUi();
      if (elFeedback) elFeedback.textContent = st.vlmEnabled ? "27L ViT 시각 그라운딩 활성화 (BMP 0-Disk)" : "27L ViT 시각 그라운딩 비활성화 (AT-SPI2 전용)";
    });
  }
  const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
  on("solace-approve-btn", () => {
    if (elHmacCard) elHmacCard.classList.remove("is-err", "is-warn");
    if (elFeedback) elFeedback.textContent = "0600 HMAC-SHA256 서명 검증 완료 · Set-of-Mark [" + st.activeSomId + "] 클릭 실행";
    spawnRipple(st.pointer.x, st.pointer.y); drawFrame(0);
  });
  on("solace-reject-btn", () => { if (elFeedback) elFeedback.textContent = "요청 거절 (operator_reject) · gate_hmac.key 파일 미접근"; });
  on("solace-estop-btn", () => {
    st.trail.length = 0; st.ripples.length = 0;
    if (elHmacCard) elHmacCard.classList.add("is-err");
    if (elPill) { elPill.textContent = "E-STOP · RELEASE ALL"; elPill.className = "solace-pill tnum sev-err"; }
    if (elFeedback) elFeedback.textContent = "Escx2 비상 중단 완료 · 모든 키/포인터 즉시 해제 (0.190 ms)";
    drawFrame(0);
  });
  on("solace-rollback-btn", () => {
    if (elHmacCard) elHmacCard.classList.remove("is-err");
    applyScenario("idle");
    if (elFeedback) elFeedback.textContent = "TxJournal 2-Phase WAL 롤백 완료 (20.6 ms) · 정상 공존 복귀";
  });
  document.querySelectorAll("[data-som-id]").forEach((b) => b.addEventListener("click", () => selectSom(Number(b.dataset.somId), true)));

  const toNorm = (ev) => {
    const r = canvas.getBoundingClientRect();
    return { x: Math.max(0, Math.min(1, (ev.clientX - r.left) / Math.max(1, r.width))), y: Math.max(0, Math.min(1, (ev.clientY - r.top) / Math.max(1, r.height))) };
  };
  canvas.addEventListener("pointermove", (ev) => {
    const p = toNorm(ev); st.pointer = p; st.trail.push(p); if (st.trail.length > 14) st.trail.shift();
    const hit = SOM.find((t) => p.x >= t.x && p.x <= t.x + t.w && p.y >= t.y && p.y <= t.y + t.h);
    updateCoordReadout(p.x, p.y, hit ? hit.label : "자유 좌표 매핑");
    if (st.reducedMotion) drawFrame(0);
  });
  canvas.addEventListener("click", (ev) => {
    const p = toNorm(ev); st.pointer = p;
    const hit = SOM.find((t) => p.x >= t.x && p.x <= t.x + t.w && p.y >= t.y && p.y <= t.y + t.h);
    if (hit) selectSom(hit.id, true); else { updateCoordReadout(p.x, p.y, "사용자 클릭 좌표"); spawnRipple(p.x, p.y); drawFrame(0); }
  });

  applyScenario("idle");
  if (st.reducedMotion) {
    const hz = $("reticle-hz-label"); if (hz) hz.textContent = "Reduced Motion · Static Reticle";
    drawFrame(0);
  } else {
    let lastTs = performance.now();
    (function tick(now) {
      const dt = Math.min(0.1, Math.max(0, (now - lastTs) / 1000)); lastTs = now;
      st.angle = (st.angle + 2.4 * dt) % (Math.PI * 2);
      drawFrame(dt);
      requestAnimationFrame(tick);
    })(lastTs);
  }
})();
