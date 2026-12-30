/* DAEHAN-Najeon Ubuntu Desktop & Theme Studio — Interactive Controller (<= 750 LOC) */
(function () {
  "use strict";

  const stage = document.getElementById("monitor-stage");
  const layoutMeta = document.getElementById("monitor-layout-meta");
  const layoutLabels = {
    landscape: "16:9 Landscape · 1920x1080 Dithered PNG · DING Safe (<= 75)",
    portrait: "9:16 Vertical Portrait · 1080x1920 Dithered PNG · DING Safe (<= 70)",
    dual: "Dual-Monitor (9:16 Left + 16:9 Primary) · Asymmetric Multi-Display",
  };

  document.querySelectorAll("[data-layout-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.layoutBtn;
      if (!stage || !mode) return;
      stage.dataset.layout = mode;
      document.querySelectorAll("[data-layout-btn]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      if (layoutMeta && layoutLabels[mode]) {
        layoutMeta.textContent = layoutLabels[mode];
      }
    });
  });

  // Top bar interactive popovers (Quick Settings & Calendar)
  const qsPanel = document.getElementById("qs-panel");
  const qsBtn = document.getElementById("topbar-qs-btn");
  const calPanel = document.getElementById("calendar-popover");
  const clockBtn = document.getElementById("topbar-clock-btn");
  const toastEl = document.getElementById("shell-toast");
  const toastTitle = document.getElementById("toast-title");
  const toastBody = document.getElementById("toast-body");
  let toastTimer = null;

  function showToast(title, body) {
    if (!toastEl || !toastTitle || !toastBody) return;
    toastTitle.textContent = title;
    toastBody.textContent = body;
    toastEl.classList.add("is-visible");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("is-visible"), 4200);
  }

  if (qsBtn && qsPanel) {
    qsBtn.addEventListener("click", () => {
      const nowHidden = !qsPanel.hidden;
      qsPanel.hidden = nowHidden;
      qsBtn.classList.toggle("is-open", !nowHidden);
      if (!nowHidden && calPanel) {
        calPanel.hidden = true;
        if (clockBtn) clockBtn.classList.remove("is-open");
      }
    });
  }

  if (clockBtn && calPanel) {
    clockBtn.addEventListener("click", () => {
      const nowHidden = !calPanel.hidden;
      calPanel.hidden = nowHidden;
      clockBtn.classList.toggle("is-open", !nowHidden);
      if (!nowHidden && qsPanel) {
        qsPanel.hidden = true;
        if (qsBtn) qsBtn.classList.remove("is-open");
      }
    });
  }

  const toastTrigger = document.getElementById("trigger-toast-btn");
  const toastMessages = [
    ["DAEHAN Solace · Guard Active", "10 ms PSI 1.4% · Idle VRAM 66.4% free (32K RHT_INT8 KV)"],
    ["DHSLEEP1 Consolidation", "GenB active · 0.0 KV/DeltaNet drift · 0.190 ms evdev yield"],
    ["Spinal Gate · Landlock Enforced", "Air-gapped compute plane verified · 0 std::net sockets"],
  ];
  let toastIdx = 0;
  if (toastTrigger) {
    toastTrigger.addEventListener("click", () => {
      const pair = toastMessages[toastIdx % toastMessages.length];
      toastIdx += 1;
      showToast(pair[0], pair[1]);
    });
  }
  const toastClose = document.getElementById("toast-dismiss-btn");
  if (toastClose && toastEl) {
    toastClose.addEventListener("click", () => toastEl.classList.remove("is-visible"));
  }

  // Dock launcher interaction
  const activeAppLabel = document.getElementById("active-app-label");
  document.querySelectorAll(".dock-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".dock-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      if (activeAppLabel && btn.dataset.app) {
        activeAppLabel.textContent = btn.dataset.app;
        showToast("Window Focused", btn.dataset.app + " · DAEHAN-Najeon Surface");
      }
    });
  });

  // Quick Settings toggle pills
  document.querySelectorAll(".qs-tile").forEach((tile) => {
    tile.addEventListener("click", () => {
      const isOn = tile.classList.toggle("is-on");
      tile.setAttribute("aria-pressed", String(isOn));
      const img = tile.querySelector("img");
      if (img) {
        img.classList.toggle("symbolic-img-dark", isOn);
        img.classList.toggle("symbolic-img", !isOn);
      }
    });
  });

  // Boot & Lock tab switcher (Plymouth vs GDM3)
  document.querySelectorAll("[data-boot-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.bootTab;
      document.querySelectorAll("[data-boot-tab]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".boot-panel").forEach((p) => {
        p.hidden = p.dataset.bootPanel !== target;
      });
    });
  });

  // Interactive GTK4 playground live state readout
  const playgroundOut = document.getElementById("gtk-playground-status");
  document.querySelectorAll("[data-gtk-demo]").forEach((el) => {
    el.addEventListener("click", () => {
      if (playgroundOut) {
        playgroundOut.textContent = "선택 상태: " + el.dataset.gtkDemo + " · WCAG 2.2 AA 검증 완료";
      }
    });
  });

  // Compute live WCAG 2.2 contrast ratios for token badges
  function hexToLum(hex) {
    const clean = hex.replace("#", "");
    const rgb = [0, 2, 4].map((i) => {
      const s = parseInt(clean.slice(i, i + 2), 16) / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
  }
  document.querySelectorAll(".contrast-badge[data-fg][data-bg]").forEach((el) => {
    const l1 = hexToLum(el.dataset.fg);
    const l2 = hexToLum(el.dataset.bg);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    const out = el.querySelector(".ratio-val");
    if (out) {
      const tier = ratio >= 7.0 ? "AAA" : ratio >= 4.5 ? "AA" : "LOW";
      out.textContent = ratio.toFixed(2) + ":1 " + tier;
    }
  });

  // 48-Icon Matrix Filter & Size Controls
  const iconGrid = document.getElementById("icon-grid");
  const tiles = iconGrid ? Array.from(iconGrid.querySelectorAll(".icon-tile")) : [];
  const countLabel = document.getElementById("icon-count-label");
  let currentFilter = "all";
  let currentSize = "48";

  function updateIconMeta() {
    let visible = 0;
    tiles.forEach((tile) => {
      const match = currentFilter === "all" || tile.dataset.cat === currentFilter;
      tile.hidden = !match;
      if (match) visible += 1;
    });
    if (countLabel) {
      countLabel.textContent = "표시 중: " + visible + " / " + tiles.length + " Icons · 크기 " + currentSize + "px";
    }
  }

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      currentFilter = btn.dataset.filter || "all";
      updateIconMeta();
    });
  });

  document.querySelectorAll(".size-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".size-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      currentSize = btn.dataset.size || "48";
      if (iconGrid) iconGrid.style.setProperty("--icon-size", currentSize + "px");
      updateIconMeta();
    });
  });
})();
