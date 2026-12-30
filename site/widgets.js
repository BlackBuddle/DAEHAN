(() => {
  'use strict';

  const I18N = {
    en: {
      nav_fleet: 'Agent Fleet',
      nav_roofline: 'Roofline',
      nav_arch: 'Architecture',
      nav_bench: 'Benchmarks',
      nav_desktop: 'Desktop',
      nav_spec: 'Spec',
      hero_h1_1: '35B Intelligence.',
      hero_h1_2: '12 GiB Silicon. Zero Crates.',
      hero_sub: 'Pure-Rust heterogeneous GPU+CPU Linux runtime executing 35B-A3B MoE models at 124.9 tok/s within 12 GiB VRAM — with air-gapped IPC, Planar RHT_INT8 KV, and 20.6 ms atomic WAL rollback.',
      hero_cta: 'Explore Runtime',
      m_spec: 'SPEC Agentic',
      m_kv: '32K RHT_INT8 KV',
      m_vram: 'Idle Free VRAM',
      m_preempt: 'Human Preempt',
      stage_hint: 'OBSIDIAN CLEARCOAT · CELADON NAJEON · POINTER PARALLAX',
      w1_title: '5-Agent Native Fleet & Multi-Turn SSE Stream',
      w1_desc: 'One unified 3-route local gateway connects five agentic coding harnesses with live reasoning split, structured tool dispatch, and 94.2% prefix reuse.',
      w1_replay: 'Replay SSE Turn',
      w1_sse_head: 'LIVE SSE WIRE REPLAY',
      w2_title: '12 GiB VRAM Coexistence & 32K RHT_INT8 Calculator',
      w2_desc: 'Sweep context length and KV quantization to inspect how DAEHAN enforces a 12% desktop VRAM floor while preventing host RSS bloat.',
      w3_title: 'Zero-Socket Compute & Spinal Fault Simulator',
      w3_desc: 'Trigger live safety and fault scenarios across the network control plane, air-gapped compute daemon, and kernel-isolated spinal gate.',
      w4_title: 'Measured Throughput & 6-System Comparison',
      w4_desc: 'Direct equal-hardware measurements on 12 GiB desktop silicon (RTX 4070 SUPER · i7-11700K · 31 GiB DDR4, 0 B swap) alongside open-source MoE runtimes.',
      w5_title: 'Dual-Monitor Native Theme & Pointer-Reactive Reticle',
      w5_desc: 'Coexists seamlessly with stock Ubuntu 24.04 GNOME Shell across 16:9 landscape and 9:16 vertical portrait displays. Move or click inside the screens.',
      empty_title: 'No Live IPC Stream Attached',
      empty_desc: 'The local daemon socket is idle. Load the verified v3.6.0 benchmark and architecture replay to inspect all five interactive modules.',
      error_title: 'Local Daemon Ring Unreachable',
      error_desc: 'Connection to /run/daehan/ipc.ring failed closed with zero fallback to unverified network endpoints. Retry or restore the verified offline replay below.',
      recover_replay: 'Load Verified Replay',
      retry_replay: 'Retry · Load Verified Replay',
      view_spec: 'Architecture Spec',
    },
    kr: {
      nav_fleet: '에이전트 플릿',
      nav_roofline: '루프라인',
      nav_arch: '아키텍처',
      nav_bench: '벤치마크',
      nav_desktop: '데스크톱',
      nav_spec: '아키텍처 스펙',
      hero_h1_1: '35B 지능.',
      hero_h1_2: '12 GiB 실리콘. 외부 크레이트 0.',
      hero_sub: '12 GiB VRAM 한계에서 35B-A3B MoE 모델을 124.9 tok/s로 구동하는 순수 Rust 이기종 Linux 런타임 — 에어갭 IPC, Planar RHT_INT8 KV, 20.6 ms 원자 WAL 롤백을 단일 폐루프로 통합했습니다.',
      hero_cta: '런타임 탐색',
      m_spec: 'SPEC 에이전트 추론',
      m_kv: '32K RHT_INT8 KV',
      m_vram: '유휴 가용 VRAM',
      m_preempt: '사람 입력 선점',
      stage_hint: '흑칠 클리어코트 · 청옥 나전 · 포인터 시차',
      w1_title: '5종 에이전트 플릿 연동 및 멀티턴 SSE 스트림',
      w1_desc: '단일 3라우트 로컬 게이트웨이로 5종 코딩 에이전트를 즉시 연결하며, 추론 분할, 구조화 도구 호출, 94.2% 프리픽스 재사용을 제공합니다.',
      w1_replay: 'SSE 턴 재생',
      w1_sse_head: '라이브 SSE 와이어 리플레이',
      w2_title: '12 GiB VRAM 공존 및 32K RHT_INT8 루프라인 계산기',
      w2_desc: '컨텍스트 길이와 KV 양자화를 조절해 데스크톱 12% VRAM 여유 하한과 호스트 RSS 억제 동작을 실시간으로 확인합니다.',
      w3_title: '무소켓 연산면 및 척수 장애·보안 시뮬레이터',
      w3_desc: '제어면, 에어갭 연산면, 커널 격리 척수 게이트 간 프롬프트 주입·입력 선점·SIGKILL 롤백 시나리오를 검증합니다.',
      w4_title: '동일 하드웨어 실측 및 6종 오픈소스 MoE 비교',
      w4_desc: '단일 12 GiB 데스크톱(RTX 4070 SUPER · i7-11700K · 31 GiB DDR4, 스왑 0 B) 실측 지표와 주요 MoE 런타임 구조를 비교합니다.',
      w5_title: '듀얼 모니터 DAEHAN-Najeon 테마 및 Solace HUD',
      w5_desc: 'Ubuntu 24.04 GNOME Shell 16:9 가로 및 9:16 세로 모니터와 완벽히 공존합니다. 화면 위에서 포인터를 움직이거나 클릭해 보세요.',
      empty_title: '연결된 라이브 IPC 스트림이 없습니다',
      empty_desc: '로컬 데몬 소켓이 대기 상태입니다. 검증된 v3.6.0 벤치마크·아키텍처 리플레이를 불러와 5개 인터랙티브 위젯을 탐색하세요.',
      error_title: '로컬 데몬 IPC 링에 연결할 수 없습니다',
      error_desc: '/run/daehan/ipc.ring 연결이 비검증 네트워크 우회 없이 Fail-Closed로 중단되었습니다. 재시도하거나 오프라인 리플레이로 복구할 수 있습니다.',
      recover_replay: '검증 리플레이 복구',
      retry_replay: '재시도 · 검증 리플레이 복구',
      view_spec: '아키텍처 스펙',
    },
  };

  const AGENTS = {
    antigravity: {
      route: 'MCP STDIO + /v1/chat/completions',
      file: '.gemini/config/mcp_config.json',
      cmd: 'daehanctl connect antigravity --apply --endpoint http://127.0.0.1:8080',
      ttft: '682.4 ms',
      prefix: '94.2%',
      tps: '124.9 tok/s',
      diff: [
        '+ "daehan-local": {',
        '+   "command": "daehanctl",',
        '+   "args": ["mcp-serve", "--bridge-url", "http://127.0.0.1:8080"],',
        '+   "env": { "DAEHAN_MODEL": "qwen4-35b-a3b" }',
        '+ }',
      ],
      think: 'PrefixStateSnapshot hit (94.2% KV/DeltaNet). Routing workspace patch check through Landlock-scoped SafeExecSpec.',
      tool: '{"name":"read_file","arguments":{"path":"crates/daehand/src/reclaim.rs","lines":"1..48"}}',
      resp: '{"status":"ok","sha256":"9f4c...2a1e","bytes":1842,"gate":"cfg_verified"}',
    },
    opencode: {
      route: 'OpenAI 3-Route + Local MCP Array Command',
      file: 'opencode.json',
      cmd: 'daehanctl connect opencode --apply --workspace . --endpoint http://127.0.0.1:8080',
      ttft: '688.1 ms',
      prefix: '93.8%',
      tps: '123.6 tok/s',
      diff: [
        '+ "provider": { "daehan": { "baseURL": "http://127.0.0.1:8080/v1" } },',
        '+ "mcp": {',
        '+   "daehan-local": {',
        '+     "type": "local",',
        '+     "command": ["daehanctl", "mcp-serve", "--bridge-url", "http://127.0.0.1:8080"]',
        '+   }',
        '+ }',
      ],
      think: 'OpenCode array-command schema verified. Checking 32K RHT_INT8 KV budget before streaming patch plan.',
      tool: '{"name":"daehan_gate_status","arguments":{"ring":"/run/daehan/ipc.ring"}}',
      resp: '{"plane2":"AF_UNIX","vram_free_pct":66.4,"kv_mode":"RHT_INT8","wal":"clean"}',
    },
    codex: {
      route: 'Responses API (/v1/responses) + Wire Profile',
      file: '.codex/config.toml',
      cmd: 'daehanctl connect codex --apply --workspace . --endpoint http://127.0.0.1:8080',
      ttft: '694.0 ms',
      prefix: '94.0%',
      tps: '124.2 tok/s',
      diff: [
        '+ model_provider = "daehan"',
        '+ model = "qwen4-35b-a3b"',
        '+ [model_providers.daehan]',
        '+ base_url = "http://127.0.0.1:8080/v1"',
        '+ wire_api = "responses"',
      ],
      think: 'Using /v1/responses structured tool delta stream. Verifying TxJournal pre-image snapshot prior to atomic edit.',
      tool: '{"name":"apply_tx_patch","arguments":{"target":"crates/daehan-core/src/rht_math.rs","dry_run":true}}',
      resp: '{"pre_image":"captured","rollback_budget_ms":20.6,"verdict":"ready"}',
    },
    herdr: {
      route: 'Unified Harness Profile (/v1/harness/*)',
      file: 'daehan.toml',
      cmd: 'daehanctl connect herdr --apply --endpoint http://127.0.0.1:8080',
      ttft: '679.5 ms',
      prefix: '94.6%',
      tps: '124.9 tok/s',
      diff: [
        '+ [harness.herdr]',
        '+ endpoint = "http://127.0.0.1:8080/v1"',
        '+ admission_queue = "single_drain"',
        '+ kv_quant = "planar_rht_int8"',
        '+ max_context = 32768',
      ],
      think: 'Single admission queue active. Parallel GET /v1/models stays non-blocking at 3.04 ms during speculative decode.',
      tool: '{"name":"probe_rooflines","arguments":{"context":32768,"kv":"RHT_INT8"}}',
      resp: '{"kv_mib":165,"free_vram_pct":66.4,"spec_tps":124.86}',
    },
    orca: {
      route: 'Multi-Agent Cascade + Anthropic /v1/messages',
      file: 'orca.config.json',
      cmd: 'daehanctl connect orca --apply --workspace . --endpoint http://127.0.0.1:8080',
      ttft: '685.2 ms',
      prefix: '93.5%',
      tps: '122.8 tok/s',
      diff: [
        '+ "backends": {',
        '+   "daehan": {',
        '+     "messagesUrl": "http://127.0.0.1:8080/v1/messages",',
        '+     "drainGraceMs": 1500,',
        '+     "model": "qwen3.6-35b-a3b"',
        '+   }',
        '+ }',
      ],
      think: 'Orchestrating Orca sub-turn over /v1/messages with CascadeRouter leak guard active and zero external network hops.',
      tool: '{"name":"inspect_sensory_ring","arguments":{"slots":16,"zero_disk_write":true}}',
      resp: '{"static_suppressed":10,"wake_frames":1,"disk_writes":0}',
    },
  };

  const ROOFLINE_MODES = {
    idle: {
      hot: 3962,
      vit: 0,
      rss: 11240,
      tps: '0.00 tok/s',
      tpsSub: 'P8 LightSleep · 500 ms auto-reclaim',
      rssSub: 'vs 21,475 / 25,524 MiB baseline',
    },
    m1: {
      hot: 7240,
      vit: 436,
      rss: 15667,
      tps: '44.50 tok/s',
      tpsSub: 'M=1 Free Decode (54–63 tok/s I8+IQ4_XS)',
      rssSub: 'vs 21,475 / 25,524 MiB llama.cpp',
    },
    spec: {
      hot: 7240,
      vit: 610,
      rss: 15667,
      tps: '124.86 tok/s',
      tpsSub: '106.61–124.86 tok/s SPEC online EMA gate',
      rssSub: 'vs 21,475 / 25,524 MiB llama.cpp',
    },
    cpu: {
      hot: 0,
      vit: 0,
      rss: 14820,
      tps: '70.44 tok/s',
      tpsSub: 'Zero-VRAM AVX-512 1.65b LUT + Q24.40',
      rssSub: '100% GPU free for desktop & CUDA apps',
    },
  };

  const FAULT_SCENARIOS = {
    normal: {
      verdict: 'ALLOWED · CFG VERIFIED',
      latency: '0.190 ms',
      guarantee: '0 disk sensory writes · 0 shell',
      trace: 'sensory://slot0 -> daehand 27L ViT -> CFG SafeExecSpec -> TxJournal commit',
      p1: ['is-active', 'ACTIVE · SSE STREAM'],
      p2: ['is-active', 'INFER · 0.0 DRIFT'],
      p3: ['is-active', 'VERIFIED · FAIL-CLOSED'],
      linkGateClass: 'flow-line flow-jade',
      marker: 'url(#arrow-jade)',
    },
    injection: {
      verdict: 'BLOCKED · 403 / 0 SHELL EXEC',
      latency: '0.084 ms',
      guarantee: 'SafeExecSpec CFG + TaintLattice deny',
      trace: 'Untrusted payload "sh -c curl..." -> TaintLattice HIGH -> daehan-gated 403 DENY (0 proc)',
      p1: ['is-gold', 'WARN · TAINT INPUT'],
      p2: ['is-active', '0 std::net · ISOLATED'],
      p3: ['is-alert', '403 BLOCKED · 0 SHELL'],
      linkGateClass: 'flow-line flow-err',
      marker: 'url(#arrow-err)',
    },
    evdev: {
      verdict: 'PREEMPTED · HUMAN FIRST',
      latency: '0.190 ms',
      guarantee: '25 ms 10 ms PSI yield · 0 stuck keys',
      trace: 'Physical evdev key/pointer -> VirtWayland pause (0.190 ms) -> GPU P8 yield (25 ms)',
      p1: ['is-active', 'HUMAN INPUT PRIORITY'],
      p2: ['is-gold', 'YIELD · 10ms PSI'],
      p3: ['is-active', 'PREEMPT · 0.190 ms'],
      linkGateClass: 'flow-line flow-gold',
      marker: 'url(#arrow-gold)',
    },
    sigkill: {
      verdict: 'ROLLED BACK · 100% RESTORED',
      latency: '20.600 ms',
      guarantee: '2-Phase TxJournal WAL · 0 corrupted files',
      trace: 'SIGKILL mid-write -> daehan-gated kills child -> WAL pre-image SHA-256 restore (20.6 ms)',
      p1: ['is-gold', 'RETRY · CLEAN STATE'],
      p2: ['is-active', 'WATCHDOG OK · 15s'],
      p3: ['is-alert', 'WAL ROLLBACK · 20.6ms'],
      linkGateClass: 'flow-line flow-err',
      marker: 'url(#arrow-err)',
    },
  };

  const BENCH_MEASURED = [
    {
      title: 'SPEC Agentic Decode',
      unit: 'tok/s (higher better)',
      max: 135,
      rows: [
        { name: 'DAEHAN v3.6.0 (RHT_INT8)', val: 124.86, label: '124.9', hero: true },
        { name: 'DAEHAN v3.4 Baseline', val: 106.61, label: '106.6' },
        { name: 'llama.cpp b13356 (-ot Fit)', val: 38.4, label: '38.4' },
        { name: 'llama.cpp b13356 (-ot Max)', val: 52.1, label: '52.1' },
      ],
    },
    {
      title: 'M=1 Free Decode',
      unit: 'tok/s (higher better)',
      max: 70,
      rows: [
        { name: 'DAEHAN v3.6.0 (I8+IQ4_XS)', val: 63.0, label: '63.0', hero: true },
        { name: 'DAEHAN v3.4 Baseline', val: 44.5, label: '44.5' },
        { name: 'llama.cpp b13356 (-ot Fit)', val: 28.9, label: '28.9' },
        { name: 'llama.cpp b13356 (-ot Max)', val: 39.2, label: '39.2' },
      ],
    },
    {
      title: 'Idle Free VRAM Headroom',
      unit: '% of 12 GiB (higher better)',
      max: 75,
      rows: [
        { name: 'DAEHAN v3.6.0 (Auto-Reclaim)', val: 66.4, label: '66.4%', hero: true },
        { name: 'DAEHAN v3.4 Baseline', val: 51.8, label: '51.8%' },
        { name: 'llama.cpp b13356 (-ot Fit)', val: 18.2, label: '18.2%' },
        { name: 'llama.cpp b13356 (-ot Max)', val: 3.35, label: '3.35%', warn: true },
      ],
    },
    {
      title: 'Peak Host RSS & 32K Warm TTFT',
      unit: 'MiB RSS / ms TTFT (lower better)',
      max: 27000,
      rows: [
        { name: 'DAEHAN v3.6.0 (682.4 ms TTFT)', val: 15667, label: '15,667', hero: true },
        { name: 'DAEHAN v3.4 (910 ms TTFT)', val: 16920, label: '16,920' },
        { name: 'llama.cpp (-ot Fit · 2.4s)', val: 21475, label: '21,475' },
        { name: 'llama.cpp (-ot Max · 2.9s)', val: 25524, label: '25,524', warn: true },
      ],
    },
  ];

  const BENCH_MATRIX = [
    ['DAEHAN v3.6.0', 'Yes (0 std::net)', 'Yes (>= 12% Floor)', 'Yes (-74.6% KV)', 'Yes (20.6 ms WAL)', 'Yes (5 Native)', true],
    ['KTransformers', 'No', 'Partial', 'No (FP16/Q8)', 'No', 'No', false],
    ['llama.cpp', 'No', 'No (3.35% Max)', 'Q8_0/Q4_0', 'No', 'HTTP Only', false],
    ['PowerInfer-2', 'No', 'Mobile NPU/RAM', 'No', 'No', 'No', false],
    ['vLLM / SGLang', 'No', 'No (Datacenter)', 'FP8 KV', 'No', 'HTTP Only', false],
    ['Ollama', 'No', 'Best-Effort', 'Q8_0 Opt-in', 'No', 'Partial', false],
    ['Sandlock / AgentsOS', 'Sandbox Only', 'No Inference', 'No', 'Partial Snapshot', 'Partial', false],
  ];

  let lang = 'en';
  let currentAgent = 'antigravity';
  let currentRoofline = 'idle';
  let currentCtx = 32;
  let kvRhtInt8 = true;
  let sseTimer = null;
  let toastTimer = null;

  function showToast(msg) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 2000);
  }

  function positionSlidingPill(groupEl) {
    if (!groupEl) return;
    const pill = groupEl.querySelector('.sliding-pill');
    const active = groupEl.querySelector('.is-active');
    if (!pill || !active) return;
    const gr = groupEl.getBoundingClientRect();
    const ar = active.getBoundingClientRect();
    if (ar.width <= 0) { pill.style.opacity = '0'; return; }
    pill.style.opacity = '1';
    pill.style.transform = `translate3d(${ar.left - gr.left}px, 0, 0) scaleX(${ar.width})`;
  }

  function syncAllPills() {
    document.querySelectorAll('.pill-track').forEach(positionSlidingPill);
  }

  function applyLanguage(nextLang) {
    lang = nextLang;
    document.documentElement.lang = lang === 'kr' ? 'ko' : 'en';
    document.documentElement.dataset.lang = lang;
    const dict = I18N[lang];
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const k = el.getAttribute('data-i18n');
      if (dict[k]) el.textContent = dict[k];
    });
    const btn = document.getElementById('lang-toggle');
    if (btn) btn.textContent = lang === 'en' ? 'KR' : 'EN';
    requestAnimationFrame(syncAllPills);
  }

  function applyUrlState(forceState) {
    const params = new URLSearchParams(window.location.search);
    const st = forceState !== undefined ? forceState : (params.get('state') || 'default');
    const main = document.getElementById('app-main');
    const views = {
      loading: document.getElementById('state-loading'),
      empty: document.getElementById('state-empty'),
      error: document.getElementById('state-error'),
      forbidden: document.getElementById('state-forbidden'),
    };
    const isSpecial = Object.prototype.hasOwnProperty.call(views, st);
    main.hidden = isSpecial;
    Object.entries(views).forEach(([k, el]) => {
      if (el) el.hidden = st !== k;
    });
    if (!isSpecial) requestAnimationFrame(syncAllPills);
  }

  function toggleSpecDrawer(open) {
    const drawer = document.getElementById('spec-drawer');
    const scrim = document.getElementById('drawer-scrim');
    const triggers = document.querySelectorAll('[data-ui-cap="open_spec_drawer"]');
    if (!drawer || !scrim) return;
    drawer.hidden = !open;
    scrim.hidden = !open;
    triggers.forEach((t) => t.setAttribute('aria-expanded', String(open)));
    if (open) {
      const closeBtn = drawer.querySelector('[data-ui-cap="close_spec_drawer"]');
      if (closeBtn) closeBtn.focus();
    }
  }

  function renderAgent(key, animateSse) {
    currentAgent = key;
    const data = AGENTS[key];
    if (!data) return;

    document.querySelectorAll('[data-ui-cap="agent_tab"]').forEach((btn) => {
      const active = btn.dataset.agent === key;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    positionSlidingPill(document.querySelector('[data-pill-group="agent"]'));

    document.getElementById('agent-route-badge').textContent = data.route;
    document.getElementById('agent-file-path').textContent = data.file;
    document.getElementById('agent-cmd-text').textContent = data.cmd;
    document.getElementById('sse-ttft').textContent = data.ttft;
    document.getElementById('sse-prefix').textContent = data.prefix;
    document.getElementById('sse-tps').textContent = data.tps;
    document.getElementById('agent-diff-view').innerHTML = data.diff
      .map((line) => `<div class="diff-add">${line.replace(/</g, '&lt;')}</div>`)
      .join('');

    const slot = document.querySelector('[data-ui-slot="spec_throughput"]');
    if (slot) slot.innerHTML = `${data.tps.replace(' tok/s', '')} <span class="metric-unit">tok/s</span>`;
    runSseReplay(data, animateSse);
  }

  function runSseReplay(data, animate) {
    const out = document.getElementById('sse-output');
    const tag = document.getElementById('sse-status-tag');
    if (!out || !tag) return;
    clearTimeout(sseTimer);

    const blocks = [
      { cls: 'sse-think', label: '<think>', text: data.think },
      { cls: 'sse-tool', label: '<tool_call>', text: data.tool },
      { cls: 'sse-resp', label: '<tool_response>', text: data.resp },
    ];

    if (!animate || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      out.setAttribute('aria-busy', 'false');
      tag.textContent = 'COMPLETE · 32K WARM';
      out.innerHTML = blocks
        .map((b) => `<div class="sse-block ${b.cls}"><span class="sse-tag">${b.label.replace(/</g, '&lt;')}</span><div>${b.text}</div></div>`)
        .join('');
      return;
    }

    out.innerHTML = '';
    out.setAttribute('aria-busy', 'true');
    tag.textContent = 'STREAMING SSE...';
    let step = 0;
    const pushNext = () => {
      if (step >= blocks.length) {
        out.setAttribute('aria-busy', 'false');
        tag.textContent = 'COMPLETE · 32K WARM';
        return;
      }
      const b = blocks[step++];
      const div = document.createElement('div');
      div.className = `sse-block ${b.cls}`;
      div.innerHTML = `<span class="sse-tag">${b.label.replace(/</g, '&lt;')}</span><div>${b.text}</div>`;
      out.appendChild(div);
      sseTimer = setTimeout(pushNext, 220);
    };
    pushNext();
  }

  function renderRoofline() {
    const m = ROOFLINE_MODES[currentRoofline];
    const totalVram = 12282;
    const kvMib = currentRoofline === 'cpu'
      ? 0
      : Math.round((kvRhtInt8 ? 165 : 650) * (currentCtx / 32));
    const used = Math.min(totalVram, m.hot + kvMib + m.vit);
    const free = Math.max(0, totalVram - used);
    const freePct = ((free / totalVram) * 100).toFixed(1);

    document.querySelectorAll('[data-ui-cap="roofline_mode"]').forEach((btn) => {
      const active = btn.dataset.mode === currentRoofline;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    positionSlidingPill(document.querySelector('[data-pill-group="roofline"]'));

    document.getElementById('ctx-readout').textContent = `${currentCtx}K`;
    const kvBtn = document.getElementById('kv-mode-btn');
    kvBtn.textContent = kvRhtInt8 ? 'KV: RHT_INT8 (1.02 B/dim)' : 'KV: F32 (4.00 B/dim)';
    kvBtn.setAttribute('aria-pressed', String(kvRhtInt8));

    document.getElementById('seg-hot').style.width = `${(m.hot / totalVram) * 100}%`;
    document.getElementById('seg-kv').style.width = `${(kvMib / totalVram) * 100}%`;
    document.getElementById('seg-vit').style.width = `${(m.vit / totalVram) * 100}%`;
    document.getElementById('seg-free').style.width = `${(free / totalVram) * 100}%`;

    document.getElementById('leg-hot').textContent = `${m.hot.toLocaleString()} MiB`;
    document.getElementById('leg-kv').textContent = `${kvMib.toLocaleString()} MiB`;
    document.getElementById('leg-vit').textContent = `${m.vit.toLocaleString()} MiB`;
    document.getElementById('leg-free').textContent = `${free.toLocaleString()} MiB`;

    document.getElementById('vram-summary-tag').textContent = `${free.toLocaleString()} MiB FREE (${freePct}%)`;
    document.getElementById('rf-free-vram').textContent = `${freePct}%`;
    document.getElementById('rf-free-sub').textContent = `${free.toLocaleString()} MiB / ${totalVram.toLocaleString()} MiB`;
    document.getElementById('rf-rss').textContent = `${m.rss.toLocaleString()} MiB`;
    document.getElementById('rf-rss-sub').textContent = m.rssSub;
    document.getElementById('rf-kv').textContent = `${kvMib.toLocaleString()} MiB`;
    document.getElementById('rf-kv-sub').textContent = kvRhtInt8
      ? `-74.6% vs F32 (${Math.round(650 * (currentCtx / 32))} MiB)`
      : 'Uncompressed F32 baseline (4.00 B/dim)';
    document.getElementById('rf-tps').textContent = m.tps;
    document.getElementById('rf-tps-sub').textContent = m.tpsSub;

    const vramSlot = document.querySelector('[data-ui-slot="vram_headroom"]');
    if (vramSlot) vramSlot.innerHTML = `${freePct}% <span class="metric-unit">FREE</span>`;
  }

  function renderFault(key) {
    const s = FAULT_SCENARIOS[key];
    if (!s) return;
    document.querySelectorAll('[data-ui-cap="fault_sim"]').forEach((btn) => {
      const active = btn.dataset.fault === key;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    positionSlidingPill(document.querySelector('[data-pill-group="fault"]'));

    document.getElementById('fault-verdict').textContent = s.verdict;
    document.getElementById('fault-latency').textContent = s.latency;
    document.getElementById('fault-guarantee').textContent = s.guarantee;
    document.getElementById('fault-trace').textContent = s.trace;

    const setNode = (id, badgeId, pair) => {
      const g = document.getElementById(id);
      if (g) g.setAttribute('class', `svg-node ${pair[0]}`);
      const b = document.getElementById(badgeId);
      if (b) b.textContent = pair[1];
    };
    setNode('node-p1', 'badge-p1', s.p1);
    setNode('node-p2', 'badge-p2', s.p2);
    setNode('node-p3', 'badge-p3', s.p3);

    const link = document.getElementById('link-gate');
    if (link) {
      link.setAttribute('class', s.linkGateClass);
      link.setAttribute('marker-end', s.marker);
    }

    const latSlot = document.querySelector('[data-ui-slot="preempt_latency"]');
    if (latSlot) latSlot.innerHTML = `${s.latency.replace(' ms', '')} <span class="metric-unit">ms</span>`;
  }

  function buildBenchmarks() {
    const barsRoot = document.getElementById('bench-bars-root');
    if (barsRoot) {
      barsRoot.innerHTML = BENCH_MEASURED.map((g) => {
        const rows = g.rows.map((r) => {
          const ratio = Math.max(0.04, Math.min(1, r.val / g.max));
          const cls = r.hero ? 'is-hero' : (r.warn ? 'is-warn' : '');
          return `<div class="bench-row ${cls}"><span class="bench-name">${r.name}</span><div class="bench-track"><div class="bench-fill" style="transform:scaleX(${ratio.toFixed(3)})"></div></div><span class="bench-val">${r.label}</span></div>`;
        }).join('');
        return `<div><div class="bench-group-head"><span>${g.title}</span><span class="bench-group-unit">${g.unit}</span></div>${rows}</div>`;
      }).join('');
    }

    const tbody = document.getElementById('bench-matrix-body');
    if (tbody) {
      tbody.innerHTML = BENCH_MATRIX.map((row) => {
        const cls = row[6] ? ' class="row-daehan"' : '';
        const cells = row.slice(0, 6).map((c, idx) => {
          if (idx === 0) return `<td>${c}</td>`;
          return `<td class="${c.startsWith('Yes') ? 'cell-yes' : 'cell-no'}">${c}</td>`;
        }).join('');
        return `<tr${cls}>${cells}</tr>`;
      }).join('');
    }
  }

  function setBenchView(mode) {
    document.querySelectorAll('[data-ui-cap="bench_mode"]').forEach((btn) => {
      const active = btn.dataset.bench === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    positionSlidingPill(document.querySelector('[data-pill-group="bench"]'));
    document.getElementById('bench-measured-view').hidden = mode !== 'measured';
    document.getElementById('bench-matrix-view').hidden = mode !== 'matrix';
  }

  function setDesktopLayout(orient) {
    document.querySelectorAll('[data-ui-cap="desktop_orient"]').forEach((btn) => {
      const active = btn.dataset.orient === orient;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    positionSlidingPill(document.querySelector('[data-pill-group="desktop"]'));
    const stage = document.getElementById('desktop-stage');
    if (stage) stage.dataset.orient = orient;
  }

  function bindReticleSurfaces() {
    document.querySelectorAll('[data-reticle-surface]').forEach((surface) => {
      let raf = 0;
      surface.addEventListener('pointermove', (e) => {
        if (raf) return;
        raf = requestAnimationFrame(() => {
          const r = surface.getBoundingClientRect();
          surface.style.setProperty('--rx', `${e.clientX - r.left}px`);
          surface.style.setProperty('--ry', `${e.clientY - r.top}px`);
          raf = 0;
        });
      }, { passive: true });

      surface.addEventListener('click', (e) => {
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
        const r = surface.getBoundingClientRect();
        const ring = document.createElement('span');
        ring.className = 'solace-ripple';
        ring.style.left = `${e.clientX - r.left}px`;
        ring.style.top = `${e.clientY - r.top}px`;
        surface.appendChild(ring);
        setTimeout(() => ring.remove(), 540);
      });
    });
  }

  function copyText(text, label) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).catch(() => {});
    }
    showToast(label || `Copied: ${text}`);
  }

  document.getElementById('lang-toggle')?.addEventListener('click', () => applyLanguage(lang === 'en' ? 'kr' : 'en'));
  document.querySelector('[data-ui-cap="hero_explore"]')?.addEventListener('click', () => {
    document.getElementById('fleet')?.scrollIntoView({ behavior: 'smooth' });
  });
  document.getElementById('hero-copy-cli')?.addEventListener('click', () => {
    copyText('daehanctl connect all --apply', 'Copied: daehanctl connect all --apply');
    const lbl = document.getElementById('hero-copy-label');
    if (lbl) { lbl.textContent = 'Copied'; setTimeout(() => { lbl.textContent = 'Copy'; }, 1400); }
  });

  document.querySelectorAll('[data-ui-cap="open_spec_drawer"], [data-open-spec]').forEach((btn) => {
    btn.addEventListener('click', () => toggleSpecDrawer(true));
  });
  document.querySelectorAll('[data-ui-cap="close_spec_drawer"]').forEach((btn) => {
    btn.addEventListener('click', () => toggleSpecDrawer(false));
  });
  document.getElementById('drawer-scrim')?.addEventListener('click', () => toggleSpecDrawer(false));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') toggleSpecDrawer(false); });

  ['recover-empty', 'recover-error', 'recover-forbidden'].forEach((id) => {
    document.getElementById(id)?.addEventListener('click', () => {
      history.replaceState({}, '', window.location.pathname);
      applyUrlState('default');
    });
  });

  document.querySelectorAll('.nav-item').forEach((link) => {
    link.addEventListener('click', () => {
      document.querySelectorAll('.nav-item').forEach((n) => n.classList.remove('is-active'));
      link.classList.add('is-active');
      positionSlidingPill(document.querySelector('[data-pill-group="nav"]'));
    });
  });

  document.querySelectorAll('[data-ui-cap="agent_tab"]').forEach((btn) => {
    btn.addEventListener('click', () => renderAgent(btn.dataset.agent, true));
  });
  document.getElementById('sse-replay-btn')?.addEventListener('click', () => runSseReplay(AGENTS[currentAgent], true));
  document.getElementById('agent-copy-btn')?.addEventListener('click', () => copyText(AGENTS[currentAgent].cmd, `Copied ${currentAgent} connect command`));

  document.querySelectorAll('[data-ui-cap="roofline_mode"]').forEach((btn) => {
    btn.addEventListener('click', () => { currentRoofline = btn.dataset.mode; renderRoofline(); });
  });
  document.getElementById('ctx-slider')?.addEventListener('input', (e) => { currentCtx = Number(e.target.value) || 32; renderRoofline(); });
  document.getElementById('kv-mode-btn')?.addEventListener('click', () => { kvRhtInt8 = !kvRhtInt8; renderRoofline(); });

  document.querySelectorAll('[data-ui-cap="fault_sim"]').forEach((btn) => {
    btn.addEventListener('click', () => renderFault(btn.dataset.fault));
  });
  document.querySelectorAll('[data-ui-cap="bench_mode"]').forEach((btn) => {
    btn.addEventListener('click', () => setBenchView(btn.dataset.bench));
  });
  document.querySelectorAll('[data-ui-cap="desktop_orient"]').forEach((btn) => {
    btn.addEventListener('click', () => setDesktopLayout(btn.dataset.orient));
  });
  document.getElementById('hud-toggle-btn')?.addEventListener('click', (e) => {
    const stage = document.getElementById('desktop-stage');
    const hidden = stage.classList.toggle('hud-hidden');
    e.currentTarget.textContent = hidden ? 'Solace HUD: OFF' : 'Solace HUD: ON';
    e.currentTarget.setAttribute('aria-pressed', String(!hidden));
  });

  window.addEventListener('resize', syncAllPills, { passive: true });

  buildBenchmarks();
  renderAgent('antigravity', false);
  renderRoofline();
  renderFault('normal');
  setBenchView('measured');
  setDesktopLayout('dual');
  bindReticleSurfaces();
  applyUrlState();
  requestAnimationFrame(syncAllPills);
})();
