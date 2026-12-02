/* PISCES project page interactions. No dependencies. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const COL = { blue: '#3B6BB0', orange: '#DD7A35', green: '#4C8C5B', ink: '#15233F', muted: '#66748A', line: '#D9DFE8', soft: '#E8EDF4', gray: '#97A3B5' };

  // segmented-control helper
  function seg(group, onChange) {
    $$('button', group).forEach(b => b.addEventListener('click', () => {
      $$('button', group).forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      onChange(b.dataset.v ?? b.dataset.ot);
    }));
  }

  /* ---------------- nav ---------------- */
  const nav = $('#nav');
  const onScroll = () => nav.classList.toggle('is-scrolled', scrollY > 8);
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  const navLinks = $$('.nav-links a');
  const secObs = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) navLinks.forEach(a => a.setAttribute('aria-current', String(a.hash === '#' + e.target.id)));
  }), { rootMargin: '-45% 0px -50% 0px' });
  navLinks.forEach(a => { const t = $(a.hash); if (t) secObs.observe(t); });

  /* ---------------- hero film ---------------- */
  const film = $('#film'), filmBtn = $('#film-toggle');
  let filmUserPaused = reduceMotion;
  const setFilmBtn = () => { const p = film.paused; filmBtn.textContent = p ? 'Play' : 'Pause'; filmBtn.setAttribute('aria-pressed', String(p)); };
  filmBtn.addEventListener('click', () => { if (film.paused) { filmUserPaused = false; film.play(); } else { filmUserPaused = true; film.pause(); } });
  film.addEventListener('play', setFilmBtn); film.addEventListener('pause', setFilmBtn);
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !filmUserPaused) film.play().catch(() => {}); else if (!e.isIntersecting) film.pause();
  }, { threshold: .25 }).observe(film);
  setFilmBtn();
  $('#film-fs')?.addEventListener('click', () => {
    if (film.requestFullscreen) film.requestFullscreen(); else if (film.webkitEnterFullscreen) film.webkitEnterFullscreen();
    film.play().catch(() => {});
  });

  /* ---------------- OT playground ---------------- */
  (function playground() {
    const cv = $('#pg-canvas'); if (!cv) return;
    const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    const readout = $('#pg-readout');
    let seed = 11; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const g = () => { let u = 0, v = 0; while (!u) u = rnd(); while (!v) v = rnd(); return Math.max(-1.8, Math.min(1.8, Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v))); };
    const SRC = { cx: 250, cy: 430, rx: 118, ry: 62, rot: -0.5 }, VID = { cx: 610, cy: 270, rx: 100, ry: 130, rot: 0.3 };
    const place = (z, G) => { const c = Math.cos(G.rot), s = Math.sin(G.rot), x = z[0] * G.rx * .55, y = z[1] * G.ry * .55; return [G.cx + c * x - s * y, G.cy + s * x + c * y]; };
    // video points (real videos), text points; OT between two Gaussians is affine, so we map in the whitened frame
    const vids = Array.from({ length: 34 }, () => [g(), g()]).map(z => place(z, VID));
    const texts = Array.from({ length: 30 }, () => { const z = [g(), g()]; return { z, a: place(z, SRC), b: place([z[0] * .96, z[1] * .96], VID) }; });
    let t = 0, target = 0, sel = 3, raf = null;
    const ease = x => x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
    const rgba = (h, a) => { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${n >> 8 & 255},${n & 255},${a})`; };
    const mix = (a, b, k) => { const A = parseInt(a.slice(1), 16), B = parseInt(b.slice(1), 16); const c = s => Math.round(((A >> s) & 255) * (1 - k) + ((B >> s) & 255) * k); return `rgb(${c(16)},${c(8)},${c(0)})`; };
    function blob(G, col, a) { ctx.save(); ctx.translate(G.cx, G.cy); ctx.rotate(G.rot); for (let i = 6; i >= 1; i--) { const s = i / 6 * 1.25; ctx.beginPath(); ctx.ellipse(0, 0, G.rx * s, G.ry * s, 0, 0, 7); ctx.fillStyle = rgba(col, .07 * a); ctx.fill(); ctx.strokeStyle = rgba(col, .15 * a); ctx.lineWidth = 1; ctx.stroke(); } ctx.restore(); }
    const pos = p => { const k = ease(t); const mx = (p.a[0] + p.b[0]) / 2, my = Math.min(p.a[1], p.b[1]) - 90; return [(1 - k) * (1 - k) * p.a[0] + 2 * (1 - k) * k * mx + k * k * p.b[0], (1 - k) * (1 - k) * p.a[1] + 2 * (1 - k) * k * my + k * k * p.b[1]]; };
    const nearest = ([x, y]) => { let bi = 0, bd = 1e9; vids.forEach((v, i) => { const d = Math.hypot(v[0] - x, v[1] - y); if (d < bd) { bd = d; bi = i; } }); return [bi, bd]; };
    function draw() {
      ctx.clearRect(0, 0, W, H);
      ctx.font = '600 22px Bricolage, sans-serif';
      blob(SRC, COL.blue, 1 - .6 * ease(t)); blob(VID, COL.orange, 1);
      ctx.fillStyle = COL.blue; ctx.globalAlpha = 1 - .5 * ease(t); ctx.fillText('Text embeddings', 70, 580); ctx.globalAlpha = 1;
      ctx.fillStyle = '#B85E1F'; ctx.fillText('Real-video embeddings', 600, 70);
      ctx.fillStyle = COL.green; ctx.globalAlpha = ease(t); ctx.fillText('Text after T*', 640, 500); ctx.globalAlpha = 1;
      // transport paths
      if (t > 0) texts.forEach(p => { const [x, y] = pos(p); ctx.beginPath(); ctx.moveTo(p.a[0], p.a[1]); ctx.lineTo(x, y); ctx.strokeStyle = rgba(COL.green, .12); ctx.lineWidth = 1.2; ctx.stroke(); });
      vids.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fillStyle = COL.orange; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#fff'; ctx.stroke(); });
      texts.forEach((p, i) => { const [x, y] = pos(p); ctx.beginPath(); ctx.arc(x, y, i === sel ? 9 : 6, 0, 7); ctx.fillStyle = mix(COL.blue, COL.green, ease(t)); ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#fff'; ctx.stroke(); });
      // selected link to nearest video
      const sp = pos(texts[sel]); const [ni] = nearest(sp); const v = vids[ni];
      ctx.save(); ctx.setLineDash(t > .98 ? [] : [8, 8]); ctx.strokeStyle = t > .98 ? COL.green : COL.ink; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(sp[0], sp[1]); ctx.lineTo(v[0], v[1]); ctx.stroke(); ctx.restore();
      ctx.beginPath(); ctx.arc(sp[0], sp[1], 15, 0, 7); ctx.strokeStyle = mix(COL.blue, COL.green, ease(t)); ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.arc(v[0], v[1], 13, 0, 7); ctx.strokeStyle = COL.orange; ctx.stroke();
    }
    function meanDist() { return texts.reduce((s, p) => s + nearest(pos(p))[1], 0) / texts.length; }
    function updateReadout() {
      const d = meanDist(), d0 = texts.reduce((s, p) => s + nearest(p.a)[1], 0) / texts.length;
      readout.innerHTML = target ? `In this toy example, the distance from a text point to its nearest real video drops to <strong>${Math.round(100 * d / d0)}% of the raw distance</strong>. Similarity is now measured inside the video distribution.`
        : `Text points sit <strong>far from every real video</strong>. Any reward computed here compares points from two different distributions.`;
    }
    function animate() {
      const step = () => { const dir = Math.sign(target - t); t = Math.max(0, Math.min(1, t + dir * 0.022)); draw(); if (t !== target) raf = requestAnimationFrame(step); else { raf = null; updateReadout(); } };
      if (reduceMotion) { t = target; draw(); updateReadout(); return; }
      if (!raf) raf = requestAnimationFrame(step);
    }
    seg($('.seg', $('#playground')), v => { target = Number(v); animate(); });
    cv.addEventListener('click', e => {
      const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width, y = (e.clientY - r.top) * H / r.height;
      let bi = -1, bd = 30; texts.forEach((p, i) => { const [px, py] = pos(p); const d = Math.hypot(px - x, py - y); if (d < bd) { bd = d; bi = i; } });
      if (bi >= 0) { sel = bi; draw(); }
    });
    document.fonts.ready.then(() => { draw(); updateReadout(); });
  })();

  /* ---------------- VBench dot plot ---------------- */
  const VB = {
    vc2: { base: [80.44, 82.20, 73.42], rows: { 'T2V-Turbo': [81.01, 82.57, 74.76], 'T2V-Turbo-v2': [81.87, 83.26, 76.30], 'VideoReward-DPO': [80.75, 82.11, 75.29], 'VideoDPO': [81.93, 83.07, 77.38], 'UnifiedReward': [81.43, 83.26, 74.12], 'PISCES': [82.75, 84.05, 77.54] } },
    hv: { base: [83.24, 85.09, 75.82], rows: { 'T2V-Turbo': [83.86, 85.57, 77.00], 'T2V-Turbo-v2': [84.25, 85.93, 77.52], 'VideoReward-DPO': [83.54, 85.02, 77.63], 'VideoDPO': [84.13, 85.71, 77.83], 'UnifiedReward': [83.80, 85.46, 77.15], 'PISCES': [85.45, 86.73, 80.33] } }
  };
  const MI = { total: 0, quality: 1, semantic: 2 }, MNAME = { total: 'Total', quality: 'Quality', semantic: 'Semantic' }, BNAME = { hv: 'HunyuanVideo', vc2: 'VideoCrafter2' };
  const state = { model: 'hv', metric: 'total' };
  const svg = $('#dotplot'), tip = $('#tip'), NS = 'http://www.w3.org/2000/svg';
  const el = (n, a = {}, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
  let VW = 720, L = 150, R = 655, FS = 15; const ROWH = 46, TOP = 26;
  const names = Object.keys(VB.hv.rows);
  const rowEls = {};
  const axis = el('g', {}, svg), refG = el('g', {}, svg);
  names.forEach(n => {
    const g = el('g', { class: 'row', tabindex: 0, role: 'listitem' }, svg);
    const ours = n === 'PISCES';
    el('rect', { class: 'hit', x: 0, y: -ROWH / 2, width: 720, height: ROWH, fill: 'transparent' }, g);
    el('line', { class: 'grid', x1: L, x2: R, y1: 0, y2: 0, stroke: COL.soft, 'stroke-width': 1 }, g);
    const stem = el('line', { class: 'stem', x1: L, x2: L, y1: 0, y2: 0, stroke: ours ? COL.green : COL.gray, 'stroke-width': 2, 'stroke-linecap': 'round' }, g);
    const name = el('text', { class: 'name', x: L - 16, y: 5, 'text-anchor': 'end', 'font-size': 15, 'font-weight': ours ? 750 : 500, fill: COL.ink }, g); name.textContent = n;
    const dot = el('circle', { class: 'dot', cx: L, cy: 0, r: ours ? 9 : 7, fill: ours ? COL.green : COL.gray, stroke: '#fff', 'stroke-width': 2 }, g);
    const val = el('text', { class: 'val', x: L, y: 5, 'font-size': 14, 'font-weight': ours ? 750 : 550, fill: COL.ink }, g);
    rowEls[n] = { g, dot, val, stem };
    const show = ev => {
      const d = VB[state.model].rows[n], b = VB[state.model].base;
      tip.innerHTML = `<b>${n}</b> on ${BNAME[state.model]}<br>Total ${d[0].toFixed(2)} &nbsp; Quality ${d[1].toFixed(2)} &nbsp; Semantic ${d[2].toFixed(2)}<br>vs. base model: ${['Total', 'Quality', 'Semantic'].map((k, i) => `${(d[i] - b[i] >= 0 ? '+' : '')}${(d[i] - b[i]).toFixed(2)}`).join(' / ')}`;
      const card = $('#chart-card').getBoundingClientRect(), rr = g.getBoundingClientRect();
      tip.style.left = Math.min(card.width - tip.offsetWidth - 10, Math.max(10, rr.left - card.left + 120)) + 'px';
      tip.style.top = (rr.top - card.top - tip.offsetHeight - 6) + 'px'; tip.classList.add('on');
    };
    g.addEventListener('mouseenter', show); g.addEventListener('focus', show);
    g.addEventListener('mouseleave', () => tip.classList.remove('on')); g.addEventListener('blur', () => tip.classList.remove('on'));
  });
  svg.setAttribute('role', 'list');
  function layout() {
    const w = Math.round(svg.getBoundingClientRect().width) || 720;
    VW = Math.max(300, w); const small = VW < 520; FS = small ? 13 : 15;
    L = small ? Math.min(118, VW * .36) : 150; R = VW - (small ? 58 : 65);
    names.forEach(n => { const r = rowEls[n];
      $('.hit', r.g).setAttribute('width', VW); const gl = $('.grid', r.g); gl.setAttribute('x1', L); gl.setAttribute('x2', R);
      const nm = $('.name', r.g); nm.setAttribute('x', L - 12); nm.setAttribute('font-size', FS); r.val.setAttribute('font-size', FS - 1); });
  }
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(svg.getBoundingClientRect().width); if (w && Math.abs(w - lastW) > 2) { lastW = w; layout(); renderDots(); } }).observe(svg);
  function renderDots() {
    const D = VB[state.model], i = MI[state.metric];
    const vals = names.map(n => D.rows[n][i]).concat(D.base[i]);
    let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo) * 0.12; lo = Math.floor((lo - pad) * 2) / 2; hi = Math.ceil((hi + pad) * 2) / 2;
    const X = v => L + (v - lo) / (hi - lo) * (R - L);
    const order = names.slice().sort((a, b) => D.rows[b][i] - D.rows[a][i]);
    const h = TOP + order.length * ROWH + 34; svg.setAttribute('viewBox', `0 0 ${VW} ${h}`);
    order.forEach((n, k) => {
      const r = rowEls[n], v = D.rows[n][i];
      r.g.style.transform = `translate(0px, ${TOP + k * ROWH + ROWH / 2}px)`;
      r.dot.setAttribute('cx', X(v)); r.val.setAttribute('x', X(v) + 14); r.val.textContent = v.toFixed(2);
      r.stem.setAttribute('x1', X(D.base[i])); r.stem.setAttribute('x2', X(v));
      r.g.setAttribute('aria-label', `${n}: ${v.toFixed(2)}`);
    });
    // axis
    axis.replaceChildren(); refG.replaceChildren();
    const yb = TOP + order.length * ROWH + 8;
    const stepV = (hi - lo) > 4 || VW < 520 ? 1 : 0.5;
    for (let v = Math.ceil(lo / stepV) * stepV; v <= hi + 1e-9; v += stepV) {
      el('line', { x1: X(v), x2: X(v), y1: TOP, y2: yb, stroke: COL.soft, 'stroke-width': 1 }, axis);
      const tx = el('text', { x: X(v), y: yb + 20, 'text-anchor': 'middle', 'font-size': 12.5, fill: COL.muted }, axis); tx.textContent = Number.isInteger(v) ? v : v.toFixed(1);
    }
    const bx = X(D.base[i]);
    el('line', { x1: bx, x2: bx, y1: TOP - 10, y2: yb, stroke: COL.ink, 'stroke-width': 1.5, 'stroke-dasharray': '5 5', opacity: .7 }, refG);
    const bt = el('text', { x: bx, y: TOP - 14, 'text-anchor': 'middle', 'font-size': 12.5, 'font-weight': 600, fill: COL.ink }, refG); bt.textContent = `base model ${D.base[i].toFixed(2)}`;
    svg.insertBefore(axis, svg.firstChild); svg.insertBefore(refG, axis.nextSibling);
    $('#chart-title').textContent = `VBench ${MNAME[state.metric]}, ${BNAME[state.model]}`;
    // deltas
    const p = D.rows.PISCES, b = D.base;
    const best = names.filter(n => n !== 'PISCES').map(n => [n, D.rows[n][i]]).sort((a, c) => c[1] - a[1])[0];
    const f = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(2);
    $('#deltas').innerHTML = `
      <li><span class="num">${f(p[i] - b[i])}</span><span class="lab">${MNAME[state.metric]} over the base ${BNAME[state.model]} (${b[i].toFixed(2)} → ${p[i].toFixed(2)})</span></li>
      <li><span class="num">${f(p[i] - best[1])}</span><span class="lab">${MNAME[state.metric]} over the next-best post-training method, ${best[0]}</span></li>
      <li><span class="num">${f(p[2] - b[2])}</span><span class="lab">Semantic score over the base model, the biggest of the three gains</span></li>`;
  }
  seg($('#ctl-model'), v => { state.model = v; renderDots(); });
  seg($('#ctl-metric'), v => { state.metric = v; renderDots(); });
  document.fonts.ready.then(renderDots); renderDots();

  /* ---------------- video comparison ---------------- */
  const PROMPTS = [
    { id: 0, name: 'Zen garden in a glass sphere', text: 'A close up view of a glass sphere that has a zen garden within it. There is a small dwarf in the sphere who is raking the zen garden and creating patterns in the sand.' },
    { id: 1, name: 'Paper airplanes in a jungle', text: 'A flock of paper airplanes flutters through a dense jungle, weaving around trees as if they were migrating birds.' },
    { id: 2, name: 'Neon street in Tokyo', text: 'A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about.' },
    { id: 3, name: 'A robot wakes up', text: 'A superintelligent humanoid robot waking up. The robot has a sleek metallic body with futuristic design features. Its glowing red eyes are the focal point, emanating a sharp, intense light as it powers on. The scene is set in a dimly lit, high-tech laboratory filled with glowing control panels, robotic arms, and holographic screens. The setting emphasizes advanced technology and an atmosphere of mystery. The ambiance is eerie and dramatic, highlighting the moment of awakening and the robot\'s immense intelligence. Photorealistic style with a cinematic, dark sci-fi aesthetic. Aspect ratio: 16:9 --v 6.1' },
    { id: 4, name: 'A professor in a Paris café', text: 'An extreme close-up of an gray-haired man with a beard in his 60s, he is deep in thought pondering the history of the universe as he sits at a cafe in Paris, his eyes focus on people offscreen as they walk as he sits mostly motionless, he is dressed in a wool coat suit coat with a button-down shirt, he wears a brown beret and glasses and has a very professorial appearance, and the end he offers a subtle closed-mouth smile as if he found the answer to the mystery of life, the lighting is very cinematic with the golden light and the Parisian streets and city in the background, depth of field, cinematic 35mm film.' },
    { id: 8, name: 'New York as Atlantis', text: 'New York City submerged like Atlantis. Fish, whales, sea turtles and sharks swim through the streets of New York.' }
  ];
  const METHODS = [
    { k: 'pretrained', name: 'Pre-trained HunyuanVideo', short: 'Base model', note: 'before post-training, 50 sampling steps' },
    { k: 't2v_turbo', name: 'T2V-Turbo reward', short: 'T2V-Turbo reward', note: 'quality reward only, no OT, 50 steps' },
    { k: 'no_ot', name: 'PISCES without OT', short: 'PISCES w/o OT', note: 'same rewards on raw embeddings, 50 steps' },
    { k: 'pisces', name: 'PISCES', short: 'PISCES', note: 'OT-aligned quality + semantic rewards, 50 steps', ours: true },
    { k: 'pisces_cd', name: 'PISCES + consistency distillation', short: 'PISCES + CD', note: 'same rewards, only 25 sampling steps', ours: true }
  ];
  const cmp = $('#cmp');
  if (cmp) {
    const stage = $('#stage'), vl = $('video.left', stage), vr = $('video.right', stage), handle = $('#handle');
    const selL = $('#sel-l'), selR = $('#sel-r'), picker = $('#prompt-picker'), grid = $('#grid5');
    const playBtn = $('#cmp-play');
    const cs = { p: 4, l: 'pretrained', r: 'pisces', layout: 'wipe', split: 50, loaded: false, paused: false };
    const src = (k, p) => `static/videos/results/${k}_${p}.mp4`, poster = (k, p) => `static/images/results/${k}_${p}.jpg`;
    METHODS.forEach(m => { selL.add(new Option(m.name, m.k)); selR.add(new Option(m.name, m.k)); });
    selL.value = cs.l; selR.value = cs.r;
    PROMPTS.forEach(P => {
      const b = document.createElement('button'); b.type = 'button'; b.dataset.p = P.id; b.setAttribute('aria-pressed', String(P.id === cs.p));
      b.innerHTML = `<img src="${poster('pisces', P.id)}" alt="" loading="lazy" width="320" height="180"><span>${P.name}</span>`;
      b.addEventListener('click', () => { cs.p = P.id; $$('button', picker).forEach(x => x.setAttribute('aria-pressed', String(x === b))); load(); });
      picker.appendChild(b);
    });
    const gridVids = METHODS.map(m => {
      const f = document.createElement('figure'); if (m.ours) f.className = 'ours';
      f.innerHTML = `<video muted loop playsinline preload="none"></video><figcaption>${m.name}<small>${m.note}</small></figcaption>`;
      grid.appendChild(f); return $('video', f);
    });
    function setSrc(v, s, pst) { if (v.dataset.src === s) return; v.dataset.src = s; v.poster = pst; v.src = s; v.load(); }
    function load() {
      if (!cs.loaded) return;
      const P = PROMPTS.find(x => x.id === cs.p), Ml = METHODS.find(m => m.k === cs.l), Mr = METHODS.find(m => m.k === cs.r);
      if (cs.layout === 'wipe') {
        setSrc(vl, src(cs.l, cs.p), poster(cs.l, cs.p)); setSrc(vr, src(cs.r, cs.p), poster(cs.r, cs.p));
      } else {
        METHODS.forEach((m, i) => setSrc(gridVids[i], src(m.k, cs.p), poster(m.k, cs.p)));
      }
      $('#tag-l').textContent = Ml.short; const tr = $('#tag-r'); tr.textContent = Mr.short; tr.classList.toggle('ours', !!Mr.ours);
      $('#prompt-text').innerHTML = `<b>Prompt ${P.id}</b>${P.text}`;
      $('#legend-line').textContent = `${Ml.name}: ${Ml.note}. ${Mr.name}: ${Mr.note}. All post-trained models use 192 post-training steps with LoRA. Prompts are reproduced verbatim from MovieGenBench.`;
      playAll();
    }
    const active = () => cs.layout === 'wipe' ? [vl, vr] : gridVids;
    function playAll() { if (cs.paused) return; const vs = active(); vs.forEach(v => { v.currentTime = 0; v.play().catch(() => {}); }); }
    function syncLoop() {
      const vs = active(), m = vs[0];
      if (m && !m.paused) vs.slice(1).forEach(v => { if (v.readyState > 1 && Math.abs(v.currentTime - m.currentTime) > 0.08) v.currentTime = m.currentTime; });
      requestAnimationFrame(syncLoop);
    }
    requestAnimationFrame(syncLoop);
    playBtn.addEventListener('click', () => {
      cs.paused = !cs.paused; playBtn.textContent = cs.paused ? 'Play' : 'Pause'; playBtn.setAttribute('aria-pressed', String(cs.paused));
      active().forEach(v => cs.paused ? v.pause() : v.play().catch(() => {}));
    });
    selL.addEventListener('change', () => { cs.l = selL.value; load(); });
    selR.addEventListener('change', () => { cs.r = selR.value; load(); });
    seg($('#ctl-layout'), v => {
      cs.layout = v; cmp.classList.toggle('is-grid', v === 'grid');
      (v === 'grid' ? [vl, vr] : gridVids).forEach(x => x.pause());
      $$('select', cmp).forEach(s => s.disabled = v === 'grid'); load();
    });
    // divider
    const setSplit = x => { cs.split = Math.max(0, Math.min(100, x)); stage.style.setProperty('--split', cs.split + '%'); handle.setAttribute('aria-valuenow', Math.round(cs.split)); };
    let dragging = false;
    const fromEvent = e => { const r = stage.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width * 100); };
    stage.addEventListener('pointerdown', e => { dragging = true; stage.setPointerCapture(e.pointerId); stage.classList.add('touched'); fromEvent(e); });
    stage.addEventListener('pointermove', e => { if (dragging) fromEvent(e); });
    stage.addEventListener('pointerup', () => { dragging = false; });
    stage.addEventListener('pointercancel', () => { dragging = false; });
    handle.addEventListener('keydown', e => {
      const d = { ArrowLeft: -5, ArrowRight: 5, Home: -100, End: 100 }[e.key]; if (d === undefined) return;
      e.preventDefault(); stage.classList.add('touched'); setSplit(cs.split + d);
    });
    setSplit(50);
    // lazy start + pause offscreen
    new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { if (!cs.loaded) { cs.loaded = true; load(); } else if (!cs.paused) active().forEach(v => v.play().catch(() => {})); }
      else active().forEach(v => v.pause());
    }, { rootMargin: '200px 0px' }).observe(cmp);
    if (reduceMotion) { cs.paused = true; playBtn.textContent = 'Play'; playBtn.setAttribute('aria-pressed', 'true'); }
  }

  /* ---------------- published-baseline film ---------------- */
  const pub = $('#pub-film');
  if (pub) new IntersectionObserver(([e]) => { if (e.isIntersecting && !reduceMotion) pub.play().catch(() => {}); else pub.pause(); }, { threshold: .3 }).observe(pub);

  /* ---------------- tabs ---------------- */
  const tabs = $$('[role="tab"]');
  function selectTab(t, focus) {
    tabs.forEach(x => { const on = x === t; x.setAttribute('aria-selected', String(on)); x.tabIndex = on ? 0 : -1; $('#' + x.getAttribute('aria-controls')).hidden = !on; });
    if (focus) t.focus();
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => selectTab(t));
    t.addEventListener('keydown', e => {
      const n = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!n) return;
      e.preventDefault(); selectTab(tabs[(i + n + tabs.length) % tabs.length], true);
    });
  });

  /* ---------------- partial OT bars ---------------- */
  const POT = [
    ['Full OT (m = 1.0)', 86.87], ['Partial OT, m = 0.5', 78.92], ['Partial OT, m = 0.9', 87.54],
    ['m = 0.9 + spatial cost', 88.17], ['m = 0.9 + temporal cost', 87.98], ['m = 0.9 + both, weights 0.1', 87.06], ['m = 0.9 + both, weights 0.2 (PISCES)', 89.36, true]
  ];
  const bars = $('#pot-bars');
  if (bars) {
    const lo = 75, hi = 90, X = v => (v - lo) / (hi - lo) * 100;
    bars.innerHTML = POT.map(([n, v, ours]) => `<div class="bar${ours ? ' ours' : ''}"><span>${n}</span><span class="track"><span class="fill" style="width:${X(v)}%"></span><span class="ref" style="left:${X(81.25)}%"></span></span><span class="v">${v.toFixed(2)}%</span></div>`).join('')
      + `<div class="bar" aria-hidden="true"><span></span><span style="display:flex;justify-content:space-between;font-size:.78rem;color:#66748A"><span>75%</span><span>90%</span></span><span></span></div>`;
  }

  /* ---------------- lightbox ---------------- */
  const dlg = $('#lightbox');
  $('#fig-open')?.addEventListener('click', () => dlg.showModal());
  $('#fig-close')?.addEventListener('click', () => dlg.close());
  dlg?.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });

  /* ---------------- copy buttons ---------------- */
  $$('[data-copy]').forEach(b => b.addEventListener('click', async () => {
    const code = $('#' + b.dataset.copy + ' code').innerText;
    try { await navigator.clipboard.writeText(code); b.textContent = 'Copied'; }
    catch { b.textContent = 'Press Ctrl+C'; const r = document.createRange(); r.selectNodeContents($('#' + b.dataset.copy + ' code')); getSelection().removeAllRanges(); getSelection().addRange(r); }
    setTimeout(() => (b.textContent = 'Copy'), 1600);
  }));
})();
