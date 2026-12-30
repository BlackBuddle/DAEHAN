(() => {
  const canvas = document.getElementById('hero-stage');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let width = 0;
  let height = 0;
  let dpr = Math.max(2, Math.min(3, window.devicePixelRatio || 2));
  let rafId = 0;
  let isVisible = true;
  let time = 0;
  let lastTs = 0;
  let targetX = 0;
  let targetY = 0;
  let tiltX = 0;
  let tiltY = 0;

  const particles = Array.from({ length: 32 }, (_, idx) => ({
    t: idx / 32,
    ribbon: idx % 2,
    speed: 0.042 + (idx % 5) * 0.008,
    radius: 1.1 + (idx % 3) * 0.55,
    phase: idx * 0.73,
    isGold: idx % 5 === 0,
  }));

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    dpr = Math.max(2, Math.min(3, window.devicePixelRatio || 2));
    width = rect.width;
    height = rect.height;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (reducedMotion) drawFrame(0.35);
  }

  function ribbonPoint(u, sign, cx, cy, scale, px, py) {
    const a = -0.92 + u * 2.48;
    const rx = Math.sin(a) * 1.05 + Math.cos(a * 1.5) * 0.14;
    const ry = -Math.cos(a) * 0.94 + Math.sin(a * 2.0) * 0.16;
    const rz = Math.sin(a * 1.35) * 0.68;
    const x3 = sign * rx + px * (0.26 + rz * 0.15);
    const y3 = sign * ry + py * (0.22 + rz * 0.13);
    const z3 = sign * rz;
    const persp = 1 + z3 * 0.2;
    return {
      x: cx + x3 * scale * persp,
      y: cy + y3 * scale * persp,
      z: z3,
      w: (0.08 + Math.pow(Math.sin(u * Math.PI), 0.75) * 0.24) * scale * persp,
    };
  }

  function traceContinuousBand(pts, rInner, rOuter) {
    if (pts.length < 2) return false;
    const left = [];
    const right = [];
    for (let i = 0; i < pts.length; i++) {
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(pts.length - 1, i + 1)];
      const dx = next.x - prev.x;
      const dy = next.y - prev.y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      left.push({ x: pts[i].x + nx * pts[i].w * rOuter, y: pts[i].y + ny * pts[i].w * rOuter });
      right.push({ x: pts[i].x + nx * pts[i].w * rInner, y: pts[i].y + ny * pts[i].w * rInner });
    }
    ctx.beginPath();
    ctx.moveTo(left[0].x, left[0].y);
    for (let i = 1; i < left.length; i++) ctx.lineTo(left[i].x, left[i].y);
    for (let i = right.length - 1; i >= 0; i--) ctx.lineTo(right[i].x, right[i].y);
    ctx.closePath();
    return { left, right };
  }

  function drawOrbitalRings(cx, cy, r, t, px, py, frontPass) {
    ctx.save();
    ctx.translate(cx + px * 8, cy + py * 8);
    ctx.rotate(-0.42 + px * 0.14 + Math.sin(t * 0.4) * 0.04);
    const startA = frontPass ? 0 : Math.PI;
    const endA = frontPass ? Math.PI : Math.PI * 2;

    ctx.beginPath();
    ctx.ellipse(0, 0, r * 1.3, r * 0.56, 0, startA, endA);
    ctx.strokeStyle = frontPass ? 'rgba(201, 178, 124, 0.55)' : 'rgba(201, 178, 124, 0.22)';
    ctx.lineWidth = frontPass ? 1.5 : 1.0;
    ctx.stroke();

    ctx.rotate(0.68);
    ctx.beginPath();
    ctx.ellipse(0, 0, r * 1.48, r * 0.64, 0, startA, endA);
    ctx.strokeStyle = frontPass ? 'rgba(62, 201, 176, 0.42)' : 'rgba(62, 201, 176, 0.16)';
    ctx.lineWidth = 1.15;
    ctx.stroke();
    ctx.restore();
  }

  function drawSmoothObsidianRibbon(sign, cx, cy, scale, t, px, py, pass) {
    const steps = 64;
    const run = [];
    for (let i = 0; i <= steps; i++) {
      const p = ribbonPoint(i / steps, sign, cx, cy, scale, px, py);
      if ((pass === 'back' && p.z < 0.04) || (pass === 'front' && p.z >= -0.04)) {
        run.push(p);
      }
    }
    if (run.length < 3) return;

    const pStart = run[0];
    const pEnd = run[run.length - 1];

    // 1. Continuous black-obsidian clearcoated glass body (zero radial seams)
    const bodyEdges = traceContinuousBand(run, -1.0, 1.0);
    const bodyGrad = ctx.createLinearGradient(pStart.x, pStart.y, pEnd.x, pEnd.y);
    bodyGrad.addColorStop(0, 'rgba(30, 44, 52, 0.92)');
    bodyGrad.addColorStop(0.35, 'rgba(13, 19, 25, 0.97)');
    bodyGrad.addColorStop(0.7, 'rgba(10, 14, 18, 0.98)');
    bodyGrad.addColorStop(1, 'rgba(38, 58, 66, 0.9)');
    ctx.fillStyle = bodyGrad;
    ctx.fill();

    // 2. Smooth iridescent celadon mother-of-pearl inlay ribbon
    traceContinuousBand(run, 0.22, 0.84);
    const shift = 0.5 + 0.5 * Math.sin(t * 0.95 + px * 2.0);
    const nacre = ctx.createLinearGradient(pStart.x, pStart.y, pEnd.x, pEnd.y);
    const k = pass === 'front' ? 0.88 : 0.42;
    nacre.addColorStop(0, `rgba(42, 157, 143, ${(k * 0.55).toFixed(3)})`);
    nacre.addColorStop(0.28, `rgba(62, 201, 176, ${(k * (0.78 + shift * 0.22)).toFixed(3)})`);
    nacre.addColorStop(0.54, `rgba(220, 240, 236, ${(k * (0.72 + shift * 0.24)).toFixed(3)})`);
    nacre.addColorStop(0.78, `rgba(62, 201, 176, ${(k * 0.82).toFixed(3)})`);
    nacre.addColorStop(1, `rgba(201, 178, 124, ${(k * 0.48).toFixed(3)})`);
    ctx.fillStyle = nacre;
    ctx.fill();

    // 3. Continuous glass clearcoat specular outer & inner rim strokes
    if (bodyEdges) {
      ctx.beginPath();
      ctx.moveTo(bodyEdges.left[0].x, bodyEdges.left[0].y);
      for (let i = 1; i < bodyEdges.left.length; i++) ctx.lineTo(bodyEdges.left[i].x, bodyEdges.left[i].y);
      ctx.strokeStyle = pass === 'front' ? 'rgba(230, 242, 238, 0.58)' : 'rgba(230, 242, 238, 0.22)';
      ctx.lineWidth = pass === 'front' ? 1.6 : 1.0;
      ctx.lineCap = 'round';
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(bodyEdges.right[0].x, bodyEdges.right[0].y);
      for (let i = 1; i < bodyEdges.right.length; i++) ctx.lineTo(bodyEdges.right[i].x, bodyEdges.right[i].y);
      ctx.strokeStyle = pass === 'front' ? 'rgba(62, 201, 176, 0.42)' : 'rgba(62, 201, 176, 0.16)';
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }
  }

  function drawTaegeukCore(cx, cy, r, t, px, py) {
    const ox = cx + px * 9;
    const oy = cy + py * 9;

    ctx.save();
    ctx.beginPath();
    ctx.arc(ox, oy, r, 0, Math.PI * 2);
    ctx.clip();

    // Authentic muted satin lacquer crimson + deep Taegeuk indigo (matches Sian A chroma discipline)
    const base = ctx.createRadialGradient(ox - r * 0.26 + px * 10, oy - r * 0.28 + py * 10, r * 0.08, ox, oy, r * 1.12);
    base.addColorStop(0, '#9E5450');
    base.addColorStop(0.28, '#7A3534');
    base.addColorStop(0.56, '#274354');
    base.addColorStop(0.84, '#1B3A52');
    base.addColorStop(1, '#0C1620');
    ctx.fillStyle = base;
    ctx.fillRect(ox - r, oy - r, r * 2, r * 2);

    const sway = Math.sin(t * 0.5) * 0.06;
    const softWarm = ctx.createRadialGradient(ox - r * (0.24 - sway), oy - r * 0.3, r * 0.06, ox - r * 0.12, oy - r * 0.16, r * 0.78);
    softWarm.addColorStop(0, 'rgba(182, 108, 104, 0.55)');
    softWarm.addColorStop(0.5, 'rgba(122, 52, 50, 0.28)');
    softWarm.addColorStop(1, 'rgba(122, 52, 50, 0)');
    ctx.fillStyle = softWarm;
    ctx.fillRect(ox - r, oy - r, r * 2, r * 2);

    const coolLobe = ctx.createRadialGradient(ox + r * (0.3 + sway), oy + r * 0.32, r * 0.05, ox + r * 0.2, oy + r * 0.22, r * 0.86);
    coolLobe.addColorStop(0, 'rgba(62, 148, 168, 0.48)');
    coolLobe.addColorStop(0.5, 'rgba(34, 86, 122, 0.34)');
    coolLobe.addColorStop(1, 'rgba(16, 36, 54, 0)');
    ctx.fillStyle = coolLobe;
    ctx.fillRect(ox - r, oy - r, r * 2, r * 2);

    // Subtle celadon-pearl Fresnel bounce
    const rim = ctx.createRadialGradient(ox, oy, r * 0.7, ox, oy, r);
    rim.addColorStop(0, 'rgba(0, 0, 0, 0)');
    rim.addColorStop(0.75, 'rgba(62, 201, 176, 0.16)');
    rim.addColorStop(1, 'rgba(230, 242, 238, 0.3)');
    ctx.fillStyle = rim;
    ctx.fillRect(ox - r, oy - r, r * 2, r * 2);
    ctx.restore();

    ctx.beginPath();
    ctx.arc(ox, oy, r, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(230, 242, 238, 0.18)';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  function drawParticles(cx, cy, scale, t, px, py) {
    for (const p of particles) {
      const u = (p.t + t * p.speed) % 1;
      const sign = p.ribbon === 0 ? 1 : -1;
      const pt = ribbonPoint(u, sign, cx, cy, scale * 1.07, px, py);
      const alpha = Math.sin(u * Math.PI) * (0.55 + 0.45 * Math.sin(t * 2.3 + p.phase)) * 0.76;
      if (alpha <= 0.04) continue;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, p.radius, 0, Math.PI * 2);
      ctx.fillStyle = p.isGold
        ? `rgba(201, 178, 124, ${alpha.toFixed(3)})`
        : `rgba(62, 201, 176, ${alpha.toFixed(3)})`;
      ctx.fill();
    }
  }

  function drawFrame(t) {
    if (!width || !height) return;
    ctx.clearRect(0, 0, width, height);

    const cx = width * 0.51;
    const cy = height * 0.5;
    const scale = Math.min(width, height) * 0.335;
    const coreR = scale * 0.5;

    const breath = 0.88 + 0.12 * Math.sin(t * 0.9);
    const halo = ctx.createRadialGradient(cx, cy, coreR * 0.35, cx, cy, scale * 1.8);
    halo.addColorStop(0, `rgba(62, 201, 176, ${(0.18 * breath).toFixed(3)})`);
    halo.addColorStop(0.48, `rgba(42, 157, 143, ${(0.08 * breath).toFixed(3)})`);
    halo.addColorStop(1, 'rgba(11, 14, 17, 0)');
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, width, height);

    drawOrbitalRings(cx, cy, coreR, t, tiltX, tiltY, false);
    drawSmoothObsidianRibbon(1, cx, cy, scale, t, tiltX, tiltY, 'back');
    drawSmoothObsidianRibbon(-1, cx, cy, scale, t, tiltX, tiltY, 'back');

    drawTaegeukCore(cx, cy, coreR, t, tiltX, tiltY);

    drawOrbitalRings(cx, cy, coreR, t, tiltX, tiltY, true);
    drawSmoothObsidianRibbon(1, cx, cy, scale, t, tiltX, tiltY, 'front');
    drawSmoothObsidianRibbon(-1, cx, cy, scale, t, tiltX, tiltY, 'front');
    drawParticles(cx, cy, scale, t, tiltX, tiltY);
  }

  function tick(ts) {
    if (!isVisible) { rafId = 0; return; }
    if (!lastTs) lastTs = ts;
    const dt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    time += dt;
    tiltX += (targetX - tiltX) * 0.08;
    tiltY += (targetY - tiltY) * 0.08;
    drawFrame(time);
    rafId = requestAnimationFrame(tick);
  }

  function startLoop() {
    if (reducedMotion || rafId || !isVisible) return;
    lastTs = 0;
    rafId = requestAnimationFrame(tick);
  }

  canvas.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect();
    targetX = ((e.clientX - r.left) / r.width - 0.5) * 2;
    targetY = ((e.clientY - r.top) / r.height - 0.5) * 2;
    if (reducedMotion) { tiltX = targetX * 0.4; tiltY = targetY * 0.4; drawFrame(0.35); }
  }, { passive: true });

  canvas.addEventListener('pointerleave', () => {
    targetX = 0;
    targetY = 0;
    if (reducedMotion) { tiltX = 0; tiltY = 0; drawFrame(0.35); }
  });

  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      isVisible = Boolean(entries[0] && entries[0].isIntersecting);
      if (isVisible) startLoop();
    }, { threshold: 0.05 });
    io.observe(canvas);
  }

  window.addEventListener('resize', resize, { passive: true });
  resize();
  if (reducedMotion) drawFrame(0.35);
  else startLoop();
})();
