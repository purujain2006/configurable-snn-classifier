/* Shared navigation, tables of contents, themes, and chart helpers. */
(function () {
  "use strict";

  /* Keep the theme choice in local storage. Each page applies it before paint. */
  const root = document.documentElement;
  function savedTheme() { try { return localStorage.getItem("theme") === "dark" ? "dark" : "light"; } catch (e) { return "light"; } }
  if (savedTheme() === "dark") root.dataset.theme = "dark";
  const css = getComputedStyle(root);
  const tok = name => css.getPropertyValue(name).trim();
  const C = {
    text: tok("--text"), dim: tok("--text-dim"), muted: tok("--muted"), faint: tok("--viz-faint"),
    accent: tok("--motion-accent") || tok("--accent"), accentDim: tok("--motion-accent-dim") || tok("--accent-dim"), rust: tok("--series-2"), green: tok("--viz-green"),
    red: tok("--viz-red"), orange: tok("--viz-orange"), s1: tok("--series-1"), s4: tok("--series-4"),
    line: tok("--line"), lineSoft: tok("--line-soft"), lineStrong: tok("--line-strong"),
    bg: tok("--viz-bg"), cell: tok("--viz-cell"), panel: tok("--viz-panel"), mid: tok("--viz-mid"), ink: tok("--ink"),
    grid: tok("--viz-grid"), axis: tok("--viz-axis"), onAccent: tok("--on-accent"),
    frames: tok("--viz-frames").split(",").map(s => s.trim())
  };
  /* rgb(color): [r, g, b] of a token color, for code that writes pixels */
  function rgb(color) { return a(color, 1).match(/[\d.]+/g).slice(0, 3).map(Number); }
  /* a(color, alpha): a token color at the given opacity, as rgba() */
  function a(color, alpha) {
    let r, g, b, base = 1;
    const c = String(color).trim();
    if (c[0] === "#") {
      let h = c.slice(1);
      if (h.length === 3) h = h.split("").map(x => x + x).join("");
      r = parseInt(h.slice(0, 2), 16); g = parseInt(h.slice(2, 4), 16); b = parseInt(h.slice(4, 6), 16);
      if (h.length === 8) base = parseInt(h.slice(6, 8), 16) / 255;
    } else {
      const m = c.match(/[\d.]+/g) || [0, 0, 0];
      [r, g, b] = m.map(Number); if (m.length > 3) base = +m[3];
    }
    return `rgba(${r},${g},${b},${+(base * alpha).toFixed(3)})`;
  }
  /* color words in the prose name the color the active theme draws */
  const COLOR_NAMES = {
    light: { accent: "teal", rust: "rose", orange: "orange", s1: "dark gray", muted: "gray", red: "red", green: "green" },
    dark: { accent: "violet", rust: "pink", orange: "orange", s1: "pale", muted: "gray", red: "red", green: "green" }
  };
  function nameColors() {
    const names = COLOR_NAMES[root.dataset.theme === "dark" ? "dark" : "light"];
    document.querySelectorAll(".cw[data-c]").forEach(el => {
      const n = names[el.dataset.c];
      if (!n) return;
      const cap = /^[A-Z]/.test(el.textContent);
      el.textContent = cap ? n[0].toUpperCase() + n.slice(1) : n;
    });
  }
  function toggleTheme() {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", next); } catch (e) { /* the choice lasts this page only */ }
    location.reload();
  }

  /* ---------- navigation ---------- */
  const PRIMARY = [
    ["index.html", "Overview", ["index.html", "why.html"]],
    ["basics.html", "Learn", ["basics.html", "data.html", "bits.html", "neurons.html"]],
    ["pipeline.html", "Search", ["pipeline.html", "settings.html", "hardware.html"]],
    ["results.html", "Results", ["results.html"]],
    ["guide.html", "Use the tool", ["guide.html", "reference.html", "glossary.html"]]
  ];
  const ALL_DOCS = [
    ["why.html", "0", "Why this project exists"],
    ["basics.html", "A", "Neural-network basics"],
    ["data.html", "B", "Data and evaluation"],
    ["pipeline.html", "C", "Pipeline and search"],
    ["settings.html", "D", "Search settings"],
    ["bits.html", "E", "Bit encoding"],
    ["neurons.html", "F", "Chip neuron"],
    ["hardware.html", "G", "Hardware constraints"],
    ["results.html", "H", "Results"],
    ["guide.html", "", "User guide"],
    ["glossary.html", "", "Glossary"],
    ["reference.html", "", "Code reference"]
  ];

  function currentPage() {
    const p = location.pathname.split("/").pop();
    return p === "" ? "index.html" : p;
  }

  function buildNav() {
    const nav = document.createElement("nav");
    nav.className = "nav";
    nav.setAttribute("aria-label", "Primary");
    const cur = currentPage();
    const links = PRIMARY.map(([href, label, members]) =>
      `<a href="${href}" class="${members.includes(cur) ? "active" : ""}">${label}</a>`
    ).join("");
    const menu = ALL_DOCS.map(([href, code, label]) =>
      `<a href="${href}" class="${href === cur ? "active" : ""}>${code ? `<span>${code}</span>` : ""}${label}</a>`
    ).join("");
    nav.innerHTML = `
      <a class="nav-logo" href="index.html" aria-label="snnsearch home">
        <img class="mark" src="assets/mark.svg" width="24" height="24" alt=""><span>snnsearch</span>
      </a>
      <div class="nav-product">HiAER-Spike classifier search</div>
      <div class="nav-links">${links}</div>
      <details class="nav-more">
        <summary>All docs</summary>
        <div class="nav-menu">${menu}<a href="https://github.com/purujain2006/configurable-snn-classifier">GitHub repository</a></div>
      </details>
      <button class="nav-theme" type="button" aria-label="${root.dataset.theme === "dark" ? "Use the light theme" : "Use the dark theme"}" title="${root.dataset.theme === "dark" ? "Light theme" : "Dark theme"}">
        ${root.dataset.theme === "dark"
          ? `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></svg>`
          : `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/></svg>`}
      </button>`;
    nav.querySelector(".nav-theme").addEventListener("click", toggleTheme);
    document.body.prepend(nav);
  }

  /* A quiet progress cue for long technical pages. It reports position without
     adding another control or animating content into view. */
  function buildReadingProgress() {
    const nav = document.querySelector('.nav');
    if (!nav) return;
    const bar = document.createElement('div');
    bar.className = 'reading-progress';
    bar.setAttribute('aria-hidden', 'true');
    nav.append(bar);

    let queued = false;
    const update = () => {
      const page = document.documentElement;
      const remaining = page.scrollHeight - window.innerHeight;
      const amount = remaining > 0 ? Math.min(1, Math.max(0, window.scrollY / remaining)) : 1;
      bar.style.setProperty('--reading-progress', amount);
      queued = false;
    };
    const queue = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', queue, {passive: true});
    window.addEventListener('resize', queue);
  }

  /* Let the specular highlight track the pointer across glass surfaces. */
  function glassLight() {
    if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) return;
    const selector = [
      '.demo', '.rule-sheet', '.evidence-row', '.set-card',
      '.technical-details', '.reading-notes', '.figure', '.tbl-wrap', '.term-block',
      '.formula', '.stage-cap'
    ].join(',');
    document.querySelectorAll(selector).forEach(surface => {
      surface.classList.add('glass-surface');
      let frame = 0, x = 0, y = 0;
      surface.addEventListener('pointermove', event => {
        const box = surface.getBoundingClientRect();
        x = event.clientX - box.left;
        y = event.clientY - box.top;
        if (frame) return;
        frame = requestAnimationFrame(() => {
          surface.style.setProperty('--glass-x', `${x}px`);
          surface.style.setProperty('--glass-y', `${y}px`);
          frame = 0;
        });
      }, {passive: true});
      surface.addEventListener('pointerleave', () => {
        surface.style.removeProperty('--glass-x');
        surface.style.removeProperty('--glass-y');
      });
    });
  }

  /* ---------- table of contents (from h2[id]) ---------- */
  function buildTOC() {
    const toc = document.querySelector(".toc");
    if (!toc) return;
    const heads = document.querySelectorAll("main h2");
    if (!heads.length) { toc.remove(); return; }
    let html = '<div class="toc-title">On this page</div>';
    heads.forEach((h, index) => {
      const section = h.closest("section[id]");
      const target = h.id || (section && section.id) || `section-${index + 1}`;
      if (!h.id && !section) h.id = target;
      const label = h.cloneNode(true);
      label.querySelectorAll(".sec-num").forEach(n => n.remove());
      html += `<a href="#${target}" data-target="${target}">${label.textContent.trim()}</a>`;
    });
    toc.innerHTML = html;

    const links = toc.querySelectorAll("a");
    const map = new Map();
    links.forEach(a => map.set(a.dataset.target, a));
    const obs = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          links.forEach(a => a.classList.remove("active"));
          const section = e.target.closest("section[id]");
          const a = map.get(e.target.id || (section && section.id));
          if (a) a.classList.add("active");
        }
      });
    }, { rootMargin: "-15% 0px -70% 0px" });
    heads.forEach(h => obs.observe(h));
  }

  /* ---------- canvas helpers ---------- */
  // Prepare a canvas for crisp drawing at devicePixelRatio; returns ctx and CSS-pixel size.
  function setupCanvas(canvas, cssHeight) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.parentElement.clientWidth || 600;
    const h = cssHeight || canvas.clientHeight || 300;
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  const PALETTE = {
    bg: C.bg, grid: C.grid, axis: C.axis,
    text: C.muted, accent: C.s1, accent2: C.orange,
    spike: C.accent, good: C.green, bad: C.red, warn: C.accent
  };

  // Minimal line plot. series: [{xs, ys, color, width, dash, label, step}]
  function linePlot(canvas, series, opts) {
    opts = opts || {};
    const { ctx, w, h } = setupCanvas(canvas, opts.height || 305);
    const padL = opts.padL ?? 58, padR = opts.padR ?? 18, padT = opts.padT ?? 18, padB = opts.padB ?? 40;
    const pw = w - padL - padR, ph = h - padT - padB;

    let xmin = opts.xmin, xmax = opts.xmax, ymin = opts.ymin, ymax = opts.ymax;
    const allX = [], allY = [];
    series.forEach(s => { allX.push(...s.xs); allY.push(...s.ys); });
    if (xmin === undefined) xmin = Math.min(...allX);
    if (xmax === undefined) xmax = Math.max(...allX);
    if (ymin === undefined) ymin = Math.min(...allY);
    if (ymax === undefined) ymax = Math.max(...allY);
    if (ymax === ymin) { ymax += 1; ymin -= 1; }
    if (xmax === xmin) { xmax += 1; }
    const X = x => padL + (x - xmin) / (xmax - xmin) * pw;
    const Y = y => padT + (1 - (y - ymin) / (ymax - ymin)) * ph;

    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    // grid + ticks
    ctx.strokeStyle = PALETTE.grid; ctx.fillStyle = PALETTE.text;
    ctx.font = "13px 'JetBrains Mono', monospace"; ctx.lineWidth = 1;
    const yticks = opts.yticks || niceTicks(ymin, ymax, 5);
    yticks.forEach(t => {
      if (t < ymin - 1e-9 || t > ymax + 1e-9) return;
      ctx.beginPath(); ctx.moveTo(padL, Y(t)); ctx.lineTo(w - padR, Y(t)); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(t), padL - 7, Y(t));
    });
    const xticks = opts.xticks || niceTicks(xmin, xmax, 7);
    xticks.forEach(t => {
      if (t < xmin - 1e-9 || t > xmax + 1e-9) return;
      ctx.beginPath(); ctx.moveTo(X(t), padT); ctx.lineTo(X(t), h - padB); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(fmtTick(t), X(t), h - padB + 6);
    });

    // axis labels
    if (opts.xlabel) { ctx.textAlign = "center"; ctx.fillText(opts.xlabel, padL + pw / 2, h - 10); }
    if (opts.ylabel) {
      ctx.save(); ctx.translate(15, padT + ph / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center"; ctx.fillText(opts.ylabel, 0, 0); ctx.restore();
    }

    // horizontal reference lines
    (opts.hlines || []).forEach(hl => {
      ctx.strokeStyle = hl.color || PALETTE.warn;
      ctx.setLineDash(hl.dash || [5, 4]); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(padL, Y(hl.y)); ctx.lineTo(w - padR, Y(hl.y)); ctx.stroke();
      ctx.setLineDash([]);
      if (hl.label) {
        ctx.fillStyle = hl.color || PALETTE.warn;
        ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.fillText(hl.label, padL + 5, Y(hl.y) - 3);
      }
    });

    // series
    series.forEach(s => {
      ctx.strokeStyle = s.color || PALETTE.accent;
      ctx.lineWidth = s.width || 2;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      for (let i = 0; i < s.xs.length; i++) {
        const px = X(s.xs[i]), py = Y(s.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else if (s.step) { ctx.lineTo(px, Y(s.ys[i - 1])); ctx.lineTo(px, py); }
        else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (s.dots) {
        ctx.fillStyle = s.color || PALETTE.accent;
        for (let i = 0; i < s.xs.length; i++) {
          ctx.beginPath(); ctx.arc(X(s.xs[i]), Y(s.ys[i]), s.dotR || 2.5, 0, Math.PI * 2); ctx.fill();
        }
      }
    });

    // legend
    if (opts.legend !== false) {
      let lx = padL + 10, ly = padT + 8;
      series.filter(s => s.label).forEach(s => {
        ctx.fillStyle = s.color || PALETTE.accent;
        ctx.fillRect(lx, ly + 2, 14, 3);
        ctx.fillStyle = PALETTE.text; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(s.label, lx + 22, ly + 4);
        ly += 19;
      });
    }
    return { X, Y, ctx, w, h, padL, padR, padT, padB };
  }

  function niceTicks(lo, hi, n) {
    const span = hi - lo;
    if (!(span > 0)) return [lo];
    const step0 = span / Math.max(1, n - 1);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    let step = mag;
    for (const m of [1, 2, 2.5, 5, 10]) { if (step0 <= m * mag) { step = m * mag; break; } }
    const ticks = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(10));
    return ticks;
  }
  function fmtTick(t) {
    if (Math.abs(t) >= 1e6) return (t / 1e6) + "M";
    if (Math.abs(t) >= 1e4) return (t / 1e3) + "k";
    if (Math.abs(t) < 1e-3 && t !== 0) return t.toExponential(0);
    return +t.toFixed(4) + "";
  }

  // horizontal bar chart into a container div (DOM-based; accessible + crisp)
  function barChart(el, items, opts) {
    opts = opts || {};
    const max = opts.max || Math.max(...items.map(i => i.value), 1e-9);
    el.innerHTML = items.map(i => {
      const pct = Math.max(0.5, i.value / max * 100);
      const col = i.color || "var(--accent)";
      return `<div class="bar-chart-row" style="display:flex;align-items:center;gap:10px;margin:7px 0;">
        <div style="flex:0 0 ${opts.labelW || 130}px;font-family:var(--mono);font-size:13.5px;color:var(--muted);text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${i.label}</div>
        <div style="flex:1;height:${opts.barH || 20}px;background:var(--bg-3);border-radius:5px;overflow:hidden;">
          <div style="width:${pct}%;height:100%;background:${col};border-radius:5px;transition:width .35s ease;"></div>
        </div>
        <div style="flex:0 0 ${opts.valueW || 100}px;font-family:var(--mono);font-size:13.5px;color:var(--text);">${i.display !== undefined ? i.display : i.value}</div>
      </div>`;
    }).join("");
  }

  /* ---------- boot ---------- */
  function openLinkedDetails() {
    if (!location.hash) return;
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    if (!target) return;
    let parent = target.parentElement;
    while (parent) {
      if (parent.tagName === 'DETAILS') parent.open = true;
      parent = parent.parentElement;
    }
    requestAnimationFrame(() => target.scrollIntoView({block: 'start'}));
  }

  function demoControls() {
    document.querySelectorAll('.demo').forEach(demo => {
      const controls = demo.querySelector('.controls');
      if (!controls) return;
      const inputs = [...demo.querySelectorAll('input, select')];
      const defaults = inputs.map(el => ({el, value: el.value, checked: el.checked}));
      const reset = document.createElement('button');
      reset.type = 'button'; reset.className = 'btn demo-defaults'; reset.textContent = 'Reset controls';
      reset.addEventListener('click', () => {
        defaults.forEach(({el, value, checked}) => {
          el.value = value;
          if (el.type === 'checkbox' || el.type === 'radio') el.checked = checked;
          el.dispatchEvent(new Event('input', {bubbles: true}));
          el.dispatchEvent(new Event('change', {bubbles: true}));
        });
        demo.dispatchEvent(new Event('demo:reset'));
      });
      controls.append(reset);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const main = document.querySelector("main");
    if (main) {
      if (!main.id) main.id = "main-content";
      const skip = document.createElement("a");
      skip.className = "skip-link";
      skip.href = `#${main.id}`;
      skip.textContent = "Skip to content";
      document.body.prepend(skip);
    }
    buildNav();
    buildReadingProgress();
    glassLight();
    nameColors();
    buildTOC();
    demoControls();
    openLinkedDetails();
    window.addEventListener('hashchange', openLinkedDetails);
    // Plots inside disclosures must measure their visible width after opening.
    document.querySelectorAll('details').forEach(details => details.addEventListener('toggle', () => {
      if (details.open) window.dispatchEvent(new Event('resize'));
    }));
    document.querySelectorAll(".tbl-wrap").forEach((table, index) => {
      table.tabIndex = 0;
      table.setAttribute("role", "region");
      const heading = table.closest("section")?.querySelector("h2");
      table.setAttribute("aria-label", `${heading?.textContent.trim() || "Data"}, table ${index + 1}`);
    });
  });

  window.Site = { setupCanvas, linePlot, barChart, PALETTE, niceTicks, C, a, rgb, toggleTheme };
})();
