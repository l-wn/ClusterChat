// Minimalist editorial arc animation for the DeepSeek-V4.1-Flash blog hero.
// Animates soft light pulses gliding along the European hop arcs with quiet
// landing ripples. Uses SVG presentation attributes only (strict CSP safe).
(() => {
  const root = document.querySelector('[data-hero-arc]');
  if (!root) return;

  const hops = Array.from(root.querySelectorAll('[data-hop]')).map((path) => {
    const len = path.getTotalLength();
    const trail = root.querySelector(`[data-trail="${path.getAttribute('data-hop')}"]`);
    if (trail) {
      trail.setAttribute('stroke-dasharray', `${Math.min(56, len * 0.28).toFixed(1)} ${(len + 80).toFixed(1)}`);
      trail.setAttribute('stroke-dashoffset', (len + 80).toFixed(1));
    }
    return {
      path,
      trail,
      len,
      to: path.getAttribute('data-to'),
      weight: Math.max(0.75, Math.min(1.5, len / 220)),
    };
  });

  if (!hops.length) return;

  const ripples = new Map();
  root.querySelectorAll('[data-ripple]').forEach((el) => {
    ripples.set(el.getAttribute('data-ripple'), { el, t: 1 });
  });

  const hubs = new Map();
  root.querySelectorAll('[data-hub]').forEach((el) => {
    hubs.set(el.getAttribute('data-hub'), { el, activeUntil: 0 });
  });

  const pulses = Array.from(root.querySelectorAll('[data-pulse]')).map((g, i, arr) => ({
    dot: g.querySelector('.ha-dot-core'),
    halo: g.querySelector('.ha-dot-halo'),
    phase: i / arr.length,
    lastHop: -1,
  }));

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Build cumulative normalized time ranges for each hop so longer arcs take
  // slightly more time, giving a natural constant visual speed.
  const totalWeight = hops.reduce((s, h) => s + h.weight, 0);
  let acc = 0;
  for (const h of hops) {
    h.start = acc / totalWeight;
    acc += h.weight;
    h.end = acc / totalWeight;
  }

  function findHop(u) {
    for (let i = 0; i < hops.length; i++) {
      if (u >= hops[i].start && u < hops[i].end) {
        const local = (u - hops[i].start) / (hops[i].end - hops[i].start);
        return { index: i, hop: hops[i], local };
      }
    }
    return { index: 0, hop: hops[0], local: 0 };
  }

  // Smooth ease-in-out per hop for graceful lift-off and landing.
  function ease(t) {
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }

  function positionPulse(p, u) {
    const { hop, local } = findHop(u);
    const e = ease(local);
    const pt = hop.path.getPointAtLength(e * hop.len);
    const cx = pt.x.toFixed(2);
    const cy = pt.y.toFixed(2);
    // Gentle fade right at endpoints so transitions feel liquid.
    const edgeFade = Math.min(1, local * 9, (1 - local) * 9);
    if (p.dot) {
      p.dot.setAttribute('cx', cx);
      p.dot.setAttribute('cy', cy);
      p.dot.setAttribute('opacity', edgeFade.toFixed(3));
    }
    if (p.halo) {
      p.halo.setAttribute('cx', cx);
      p.halo.setAttribute('cy', cy);
      p.halo.setAttribute('opacity', (edgeFade * 0.22).toFixed(3));
    }
    return { hop, local, e };
  }

  if (reduced) {
    pulses.forEach((p, i) => positionPulse(p, (i * 0.5 + 0.22) % 1));
    return;
  }

  const CYCLE_MS = 5800;
  const RIPPLE_MS = 650;
  const HUB_MS = 420;
  let visible = true;
  let rafId = 0;
  let lastTs = 0;
  let elapsed = 0;

  function step(ts) {
    if (!visible) { rafId = 0; return; }
    if (!lastTs) lastTs = ts;
    const dt = Math.min(ts - lastTs, 64);
    lastTs = ts;
    elapsed += dt;

    // Reset trails each frame; active pulses paint their current hop's trail.
    for (const h of hops) {
      if (h.trail) h.trail.setAttribute('opacity', '0');
    }

    const baseU = (elapsed / CYCLE_MS) % 1;

    for (const p of pulses) {
      const u = (baseU + p.phase) % 1;
      const { index, hop, local } = findHop(u);
      const { e } = positionPulse(p, u);

      if (p.lastHop !== -1 && p.lastHop !== index) {
        const landed = hops[p.lastHop].to;
        const rip = ripples.get(landed);
        if (rip) rip.t = 0;
        const hub = hubs.get(landed);
        if (hub) hub.activeUntil = elapsed + HUB_MS;
      }
      p.lastHop = index;

      if (hop.trail) {
        const tailLen = Math.min(56, hop.len * 0.28);
        const offset = tailLen - e * hop.len;
        const alpha = Math.min(1, local * 7, (1 - local) * 7) * 0.55;
        hop.trail.setAttribute('stroke-dashoffset', offset.toFixed(2));
        hop.trail.setAttribute('opacity', alpha.toFixed(3));
      }
    }

    // Update landing ripples.
    for (const rip of ripples.values()) {
      if (rip.t < 1) {
        rip.t = Math.min(1, rip.t + dt / RIPPLE_MS);
        const eased = 1 - Math.pow(1 - rip.t, 3);
        rip.el.setAttribute('r', (4 + eased * 13).toFixed(2));
        rip.el.setAttribute('opacity', ((1 - rip.t) * 0.55).toFixed(3));
      } else {
        rip.el.setAttribute('opacity', '0');
      }
    }

    // Soft hub highlight.
    for (const hub of hubs.values()) {
      hub.el.classList.toggle('is-active', elapsed < hub.activeUntil);
    }

    rafId = requestAnimationFrame(step);
  }

  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      visible = entries.some((e) => e.isIntersecting);
      if (visible && !rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(step);
      }
    }, { threshold: 0.05 });
    io.observe(root);
  }

  rafId = requestAnimationFrame(step);
})();
