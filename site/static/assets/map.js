/* The map on the start page. train.js trains a small model and sends every step; this file draws the step the slider asks for:
   a filled and an open dot for the two copies of every cell, and land where cells lie densely (coastline by marching squares). */
(() => {
  const root = document.querySelector('#map'); if (!root) return;
  const $ = (s) => root.querySelector(s), canvas = $('canvas'), ctx = canvas.getContext('2d'), sheet = document.createElement('canvas');
  const code = new URL('train.js', document.currentScript.src), calm = matchMedia('(prefers-reduced-motion: reduce)');
  const STEPS = +$('.dial input').max, SPEED = 42, SPREAD = .15, COAST = 2.2, DEPTHS = [.9, .3], NAMES = 'ABCD';
  const runs = {}; let run, at = 0, playing = false, picked = 98, W = 0, H = 0, k = 1, paint, before, names;

  // ---- colours: one per group, mixed for the cells between two groups
  const hex = (v) => [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)), mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const colours = () => {
    const s = getComputedStyle(root), v = (n) => s.getPropertyValue(n).trim(), groups = ['--data', '--sim', '--method', '--code'];
    const each = (tail) => { const c = groups.map((g) => hex(v(g + tail))), t = run.cells.kinds; return Array.from({ length: t.length / 3 }, (_, i) => mix(c[t[3 * i]], c[t[3 * i + 1]], t[3 * i + 2])); };
    paint = { dots: each('').map((c) => `rgb(${c})`), ground: each('-g'), text: groups.map((g) => v(g + '-t')), ink: v('--ink'), paper: v('--paper'), strong: v('--strong') };
  };

  // ---- the land: how densely the cells lie, on a grid of a few pixels, and which groups they belong to
  const survey = (p) => {
    const g = W < 500 ? 4 : 5, nx = Math.ceil(W / g) + 3, ny = Math.ceil(H / g) + 3, D = new Float32Array(nx * ny), C = new Float32Array(3 * nx * ny), s = SPREAD * k / g, far = 3 * s;
    for (let i = 0; i < p.length; i += 2) {
      const x = (W / 2 + p[i] * k) / g + 1, y = (H / 2 - p[i + 1] * k) / g + 1, c = paint.ground[i >> 2];
      const x0 = Math.max(1, Math.ceil(x - far)), x1 = Math.min(nx - 2, Math.floor(x + far)), y1 = Math.min(ny - 2, Math.floor(y + far)), row = [];
      for (let a = x0; a <= x1; a++) row.push(Math.exp(-((a - x) ** 2) / 2 / s / s));
      for (let b = Math.max(1, Math.ceil(y - far)); b <= y1; b++) { const f = Math.exp(-((b - y) ** 2) / 2 / s / s); for (let a = x0; a <= x1; a++) { const w = f * row[a - x0], n = b * nx + a; D[n] += w; C[3 * n] += w * c[0]; C[3 * n + 1] += w * c[1]; C[3 * n + 2] += w * c[2]; } }
    }
    return { g, nx, ny, D, C };
  };
  // closed lines of equal density. A line enters a square of the grid through one side (0 top, 1 right, 2 bottom, 3 left) and leaves through another.
  const WAYS = [[], [0, 3], [1, 0], [1, 3], [2, 1], [0, 3, 2, 1], [2, 0], [2, 3], [3, 2], [0, 2], [1, 0, 3, 2], [1, 2], [3, 1], [0, 1], [3, 0], []];
  const lines = ({ g, nx, ny, D }, level) => {
    const next = new Map(), path = new Path2D(), side = (n, e) => e === 0 ? 2 * n : e === 1 ? 2 * (n + 1) + 1 : e === 2 ? 2 * (n + nx) : 2 * n + 1;
    for (let j = 0; j < ny - 1; j++) for (let i = 0, n = j * nx; i < nx - 1; i++, n++) { const w = WAYS[(D[n] > level) + 2 * (D[n + 1] > level) + 4 * (D[n + nx + 1] > level) + 8 * (D[n + nx] > level)]; for (let e = 0; e < w.length; e += 2) next.set(side(n, w[e]), side(n, w[e + 1])); }
    const spot = (e) => { const n = e >> 1, m = e & 1 ? n + nx : n + 1, t = (level - D[n]) / (D[m] - D[n]), i = n % nx, j = (n - i) / nx; return e & 1 ? [(i - 1) * g, (j + t - 1) * g] : [(i + t - 1) * g, (j - 1) * g]; };
    while (next.size) {
      const dots = []; let e = next.keys().next().value; for (let f; (f = next.get(e)) !== undefined; e = f) { dots.push(spot(e)); next.delete(e); }
      const half = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], n = dots.length; path.moveTo(...half(dots[n - 1], dots[0]));
      for (let i = 0; i < n; i++) path.quadraticCurveTo(...dots[i], ...half(dots[i], dots[(i + 1) % n])); path.closePath();
    }
    return path;
  };
  // which groups stand on the same piece of land
  const islands = (p, { g, nx, D }) => {
    const id = new Int16Array(D.length); let n = 0;
    for (let s = 0; s < D.length; s++) if (D[s] > COAST && !id[s]) { n++; id[s] = n; for (const todo = [s]; todo.length;) { const q = todo.pop(); for (const d of [1, -1, nx, -nx]) if (D[q + d] > COAST && !id[q + d]) { id[q + d] = n; todo.push(q + d); } } }
    const t = run.cells.kinds, votes = [{}, {}, {}, {}];
    for (let i = 0; i < p.length; i += 2) { const c = i >> 2; if (t[3 * c + 2]) continue; const x = Math.round((W / 2 + p[i] * k) / g) + 1, y = Math.round((H / 2 - p[i + 1] * k) / g) + 1, l = x > 0 && x < nx ? id[y * nx + x] : 0; if (l) votes[t[3 * c]][l] = (votes[t[3 * c]][l] || 0) + 1; }
    const lands = {}; votes.forEach((v, i) => { const l = Object.keys(v).sort((a, b) => v[b] - v[a])[0]; (lands[l] ||= []).push(NAMES[i]); }); return Object.values(lands).sort((a, b) => b.length - a.length || (a[0] < b[0] ? -1 : 1));
  };
  const list = (a) => a.length > 1 ? `${a.slice(0, -1).join(', ')} and ${a.at(-1)}` : a[0];
  const sentence = (l) => l.length === 1 ? 'One island holds all four groups.' : `${['', '', 'Two', 'Three', 'Four'][l.length]} islands: ${l.map((a) => a.length > 1 ? `${list(a)} joined by ${a.length > 2 ? 'bridges' : 'a bridge'}` : `${a[0]} alone`).join(', ')}.`;

  // ---- names, placed once per run in the water nearest to what they name
  const place = () => {
    const p = run.frames[STEPS], land = survey(p), t = run.cells.kinds, taken = [], out = [], small = W < 500;
    const middle = (test) => { let x = 0, y = 0, n = 0; for (let i = 0; i < t.length / 3; i++) if (test(i)) { x += p[4 * i] + p[4 * i + 2]; y += p[4 * i + 1] + p[4 * i + 3]; n += 2; } return [W / 2 + x / n * k, H / 2 - y / n * k]; };
    const wet = (x, y) => x > 6 && y > 6 && x < W - 6 && y < H - 6 && land.D[(Math.round(y / land.g) + 1) * land.nx + Math.round(x / land.g) + 1] < .3;
    const homes = [0, 1, 2, 3].map((g) => middle((i) => t[3 * i] === g && !t[3 * i + 2]));
    const put = (text, [x, y], size, colour, line) => {
      ctx.font = `${size > 16 ? 700 : 400} ${size}px Atkinson, sans-serif`; const w = ctx.measureText(text).width / 2 + 5, h = size * .62; let best, cost = Infinity;
      for (let r = 20; r < W / 2; r += 5) for (let a = 0; a < 24; a++) {
        const X = x + r * Math.cos(a * Math.PI / 12), Y = y - r * Math.sin(a * Math.PI / 12), other = Math.min(...homes.filter(([q, s]) => q !== x || s !== y).map(([q, s]) => Math.hypot(q - X, s - Y))), c = r - .45 * other;
        if (c < cost && [-1, 0, 1].every((u) => [-1, 0, 1].every((v) => wet(X + u * w, Y + v * h))) && taken.every(([q, s, d, e]) => Math.abs(q - X) > w + d || Math.abs(s - Y) > h + e)) { best = { text, X, Y, x, y, size, colour, line, w, h }; cost = c; }
      }
      if (best) { taken.push([best.X, best.Y, w, h]); out.push(best); }
    };
    for (let g = 0; g < 4; g++) put(NAMES[g], homes[g], small ? 18 : 22, paint.text[g]);
    for (const g of [0, 1]) put(`from ${NAMES[g]} to ${NAMES[g + 1]}`, middle((i) => t[3 * i] === g && t[3 * i + 2]), small ? 14 : 16, paint.ink, true);
    return out;
  };

  // ---- one picture
  const draw = () => {
    if (!run?.frames.length || !W) return;
    const last = run.frames.length - 1, a = Math.min(Math.floor(at), last), b = Math.min(a + 1, last), q = run.frames[b], p = run.frames[a].map((v, i) => v + (q[i] - v) * (at - a));
    const land = survey(p), X = (i) => W / 2 + p[i] * k, Y = (i) => H / 2 - p[i] * k, dpr = canvas.width / W, dot = W < 500 ? 2.7 : 3.6;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); ctx.lineJoin = 'round';
    ctx.strokeStyle = paint.strong; ctx.lineWidth = 1; DEPTHS.forEach((d, i) => { ctx.globalAlpha = .75 - .35 * i; ctx.stroke(lines(land, d)); }); ctx.globalAlpha = 1;
    const coast = lines(land, COAST), { g, nx, ny, D, C } = land; sheet.width = nx; sheet.height = ny; const s = sheet.getContext('2d'), im = s.createImageData(nx, ny);
    for (let n = 0; n < D.length; n++) if (D[n]) { im.data[4 * n] = C[3 * n] / D[n]; im.data[4 * n + 1] = C[3 * n + 1] / D[n]; im.data[4 * n + 2] = C[3 * n + 2] / D[n]; im.data[4 * n + 3] = 255; } s.putImageData(im, 0, 0);
    ctx.save(); ctx.clip(coast, 'evenodd'); ctx.drawImage(sheet, -1.5 * g, -1.5 * g, nx * g, ny * g); ctx.restore(); ctx.strokeStyle = paint.ink; ctx.lineWidth = 1.6; ctx.stroke(coast);
    const n = p.length / 4; ctx.lineWidth = 1; ctx.globalAlpha = .55;
    for (let i = 0; i < n; i++) { ctx.strokeStyle = paint.dots[i]; ctx.beginPath(); ctx.moveTo(X(4 * i), Y(4 * i + 1)); ctx.lineTo(X(4 * i + 2), Y(4 * i + 3)); ctx.stroke(); } ctx.globalAlpha = 1;
    const ring = (i, c, r, full) => { ctx.beginPath(); ctx.arc(X(4 * i + (full ? 0 : 2)), Y(4 * i + (full ? 1 : 3)), r, 0, 7); ctx.fillStyle = full ? c : paint.paper; ctx.strokeStyle = c; ctx.fill(); if (!full) ctx.stroke(); };
    ctx.lineWidth = 1.5; for (let i = 0; i < n; i++) ring(i, paint.dots[i], dot - .5); for (let i = 0; i < n; i++) ring(i, paint.dots[i], dot, true);
    const i = picked; ctx.strokeStyle = paint.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(4 * i), Y(4 * i + 1)); ctx.lineTo(X(4 * i + 2), Y(4 * i + 3)); ctx.stroke(); ctx.lineWidth = 2.6; ring(i, paint.ink, dot + 2.4); ring(i, paint.ink, dot + 3.4, true); ring(i, paint.dots[i], dot + .6, true);
    const near = Math.max(0, Math.min(1, (at - STEPS + 45) / 35));
    if (near) { names ||= place(); ctx.globalAlpha = near; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; for (const l of names) { ctx.fillStyle = l.colour; ctx.font = `${l.size > 16 ? 700 : 400} ${l.size}px Atkinson, sans-serif`; if (l.line) { const d = Math.hypot(l.x - l.X, l.y - l.Y), u = Math.min(l.w / Math.abs((l.x - l.X) / d || 1e-6), l.h / Math.abs((l.y - l.Y) / d || 1e-6)); ctx.strokeStyle = paint.ink; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(l.X + (l.x - l.X) / d * u, l.Y + (l.y - l.Y) / d * u); ctx.lineTo(l.x, l.y); ctx.stroke(); } ctx.fillText(l.text, l.X, l.Y + 1); } ctx.globalAlpha = 1; }
    const say = sentence(islands(p, land)); if ($('.map-say').textContent !== say) $('.map-say').textContent = say; dial();
  };
  const dial = () => {
    const step = Math.round(at), label = playing ? 'Pause' : at >= STEPS ? 'Train again' : at ? 'Go on' : 'Train';
    $('.dial output').textContent = step; $('.dial input').value = step; $('.dial input').setAttribute('aria-valuetext', `Step ${step} of ${STEPS}`); if ($('.dial button').textContent !== label) $('.dial button').textContent = label;
  };
  const curve = () => { const y = (l) => (58 - (l - 24) / 96 * 56).toFixed(1), d = run.loss.map((l, i) => `${i} ${y(l)}`).join('L'); $('.dial path.is-line').setAttribute('d', d && 'M' + d); $('.dial path.is-area').setAttribute('d', d && `M0 60L${d}L${run.loss.length - 1} 60Z`); };

  // ---- the genes of one cell: as measured, and in its two copies
  const genes = () => {
    const c = run.cells, n = c.perCell, [a, b, t] = c.kinds.slice(3 * picked, 3 * picked + 3), rows = [[c.genes], [c.one, c.goneA], [c.two, c.goneB]], own = n / 4;
    rows.forEach(([v, gone], r) => { let out = ''; for (let i = 0; i < n; i++) { const h = Math.min(38, v[picked * n + i] * 13), x = i * 10 + 1.2; out += gone?.[picked * n + i] ? `<rect class="is-gone" x="${x}" y="0" width="7.6" height="40"/>` : `<rect class="g${Math.floor(i / own)}" x="${x}" y="${(40 - h).toFixed(1)}" width="7.6" height="${h.toFixed(1)}"/>`; } root.querySelectorAll('.genes svg')[r].innerHTML = out; });
    $('.map-cell').textContent = t ? `Cell ${picked + 1}, ${Math.round(t * 100)} % of the way from ${NAMES[a]} to ${NAMES[b]}` : `Cell ${picked + 1}, group ${NAMES[a]}`;
  };
  const pick = (i) => { picked = i; genes(); if (!playing) draw(); };

  // ---- training
  const tick = (now) => { const d = Math.min(.1, (now - before) / 1000 || 0); before = now; if (!playing) return; at = Math.min(at + d * SPEED, run.frames.length - 1); if (at >= STEPS) playing = false; draw(); if (playing) requestAnimationFrame(tick); };
  const play = () => { playing = true; before = undefined; requestAnimationFrame(tick); };
  const begin = (hide) => {
    names = null; at = 0; playing = false; dial(); root.querySelectorAll('.f-seg button').forEach((b) => b.setAttribute('aria-pressed', String(+b.value === hide)));
    const ready = () => { if (calm.matches) at = run.frames.length - 1; else if (!playing) play(); curve(); draw(); };
    if (runs[hide]) { run = runs[hide]; genes(); ready(); return; }
    const mine = run = runs[hide] = { frames: [], loss: [] }, w = new Worker(code);
    w.onmessage = ({ data: m }) => {
      if (m.cells) { mine.cells = m.cells; if (run === mine) { colours(); genes(); } return; }
      const n = mine.cells.kinds.length / 3 * 4; for (let i = 0; i < m.frames.length; i += n) mine.frames.push(m.frames.subarray(i, i + n)); mine.loss.push(...m.loss);
      const done = mine.frames.length > STEPS; if (done) w.terminate(); if (run !== mine) return;
      curve(); if (calm.matches ? done : mine.frames.length <= 12) ready();
    };
    w.postMessage({ hide, steps: STEPS });
  };

  // ---- hands on
  const size = () => { const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1); W = r.width; H = r.height; canvas.width = Math.round(W * d); canvas.height = Math.round(H * d); k = Math.min(W / 4.5, H / 3.15); names = null; draw(); };
  const nearest = (e) => { if (!run?.frames.length) return; const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, p = run.frames[Math.min(Math.round(at), run.frames.length - 1)]; let best = 30, who = -1; for (let i = 0; i < p.length; i += 2) { const d = Math.hypot(W / 2 + p[i] * k - x, H / 2 - p[i + 1] * k - y); if (d < best) { best = d; who = i >> 2; } } if (who >= 0 && who !== picked) pick(who); };
  canvas.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') nearest(e); }); canvas.addEventListener('pointerdown', nearest);
  $('.dial button').onclick = () => { if (playing) { playing = false; draw(); } else { if (at >= STEPS) at = 0; if (calm.matches) { at = STEPS; draw(); } else play(); } };
  $('.dial input').oninput = (e) => { playing = false; at = Math.max(0, Math.min(+e.target.value, (run?.frames.length ?? 1) - 1)); draw(); };
  root.querySelectorAll('.f-seg button').forEach((b) => { b.onclick = () => begin(+b.value); });
  const tour = [98, 109, 4, 30, 52, 80]; $('.map-next').onclick = () => pick(tour[(tour.indexOf(picked) + 1) % tour.length]);
  const again = () => { if (run?.cells) { colours(); names = null; draw(); } }; addEventListener('zf-theme', again); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', again);
  new ResizeObserver(size).observe(canvas); document.fonts?.ready.then(() => { names = null; draw(); });
  new IntersectionObserver((seen, o) => { if (seen.some((s) => s.isIntersecting)) { o.disconnect(); begin(.2); } }, { rootMargin: '100px' }).observe(canvas);
})();
