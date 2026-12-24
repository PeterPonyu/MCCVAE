// Small drawings for the metrics page: for every metric one arrangement with a low value and one with a high value.
// The cells and the spectra are made up. `data` holds what was drawn, so that a check can compute the metric from it.
const W = 176, H = 116, f = (v) => (+v).toFixed(1);
const random = (seed) => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const cloud = (seed, n, spread) => { const r = random(seed), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return Array.from({ length: n }, () => [g() * spread, g() * spread]); };
const dot = ([x, y], c = 'c0', r = 2.7) => `<circle class="${c}" cx="${f(x)}" cy="${f(y)}" r="${r}"/>`;
const line = ([a, b], [c, d], k = 'l') => `<path class="${k}" d="M${f(a)} ${f(b)}L${f(c)} ${f(d)}"/>`;
const mean = (p) => [p.reduce((s, q) => s + q[0], 0) / p.length, p.reduce((s, q) => s + q[1], 0) / p.length], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// three groups of cells around the given centres
const groups = (centres, spread) => centres.map(([x, y], i) => cloud(20 + i, 16, spread).map(([a, b]) => [x + a, y + b]));
const apart = [[36, 36], [140, 32], [92, 88]], close = [[70, 44], [106, 46], [88, 72]];
const dots = (g) => g.map((p, i) => p.map((q) => dot(q, `c${i}`)).join('')).join('');
const three = (extra) => ({ low: [close, 15], high: [apart, 7] }[extra]);
const silhouette = (which) => { const g = groups(...three(which)), m = g.map(mean), x = g[0].reduce((a, b) => dist(a, m[1]) < dist(b, m[1]) ? a : b), near = dist(x, m[1]) < dist(x, m[2]) ? 1 : 2; return { svg: dots(g) + line(x, m[0], 'l') + line(x, m[near], 'l is-dash') + dot(x, 'c0 is-one', 4.6), data: { g } }; };
const spreadOut = (which) => { const g = groups(...three(which)), m = g.map(mean), all = mean(g.flat()); return { svg: dots(g) + m.map((c) => line(all, c)).join('') + m.map((c, i) => `<circle class="r" cx="${f(c[0])}" cy="${f(c[1])}" r="${f(Math.sqrt(g[i].reduce((s, q) => s + dist(q, c) ** 2, 0) / g[i].length))}"/>`).join('') + dot(all, 'mid', 4), data: { g } }; };
const compact = (which) => { const g = groups(...three(which === 'low' ? 'high' : 'low')), m = g.map(mean); return { svg: dots(g) + [[0, 1], [1, 2], [2, 0]].map(([a, b]) => line(m[a], m[b])).join('') + m.map((c, i) => `<circle class="r" cx="${f(c[0])}" cy="${f(c[1])}" r="${f(g[i].reduce((s, q) => s + dist(q, c), 0) / g[i].length)}"/>`).join(''), data: { g } }; };
const axes = '<path class="axis" d="M22 6V102H168"/>';
const pair = (which) => { const t = which === 'high' ? .94 : 0, p = cloud(7, 60, 1).map(([a, b]) => { const y = t * a + Math.sqrt(1 - t * t) * b; return [95 + a * 25, 54 - y * 17]; }); return { svg: axes + p.map((q) => dot(q, 'c4')).join(''), data: { p } }; };

// a latent space (left out of the drawing) and its view in the plane: does the view keep distances and neighbours?
const latent = () => { const r = random(3); return Array.from({ length: 5 }, (_, i) => cloud(40 + i, 14, 6).map(([a, b]) => [25 + i * 32 + a, 60 + 26 * Math.sin(i * 1.35) + b, i])).flat().map((q) => [...q, r()]); };
const view = (which, big) => { const p = latent(); if (which === 'high') return p.map(([x, y], i) => [x + cloud(60, p.length, 1.6)[i][0], y + cloud(61, p.length, 1.6)[i][1]]); if (big) { const to = [3, 0, 4, 1, 2]; return p.map(([x, y, i]) => [x + (to[i] - i) * 32, y - 26 * Math.sin(i * 1.35) + 26 * Math.sin(to[i] * 1.35)]); } const mix = random(9), o = p.map((_, i) => i).sort((a, b) => p[a][3] * .7 + mix() * .3 - p[b][3] * .7 - mix() * .3); return o.map((i) => [p[i][0], p[i][1]]); };
const distances = (which) => {
  const a = latent(), b = view(which), r = random(5), q = []; for (let i = 0; i < a.length; i++) for (let j = 0; j < i; j++) if (r() < .055) q.push([dist(a[i], a[j]), dist(b[i], b[j])]);
  return { svg: axes + q.map(([x, y]) => dot([26 + x * .88, 98 - y * .56], 'c4', 2.2)).join(''), data: { a, b } };
};
const neighbours = (which) => { const a = latent(), b = view(which), one = 30, near = a.map((q, i) => [dist(q, a[one]), i]).sort((x, y) => x[0] - y[0]).slice(1, 9).map((x) => x[1]); return { svg: b.map((q, i) => i === one || near.includes(i) ? '' : dot(q, 'c9')).join('') + near.map((i) => line(b[one], b[i])).join('') + near.map((i) => dot(b[i], 'c4', 3.6)).join('') + dot(b[one], 'mid', 4.6), data: { a, b } }; };
const order = (which) => { const a = latent(), b = view(which, true); return { svg: b.map((q, i) => `<circle class="s${a[i][2]}" cx="${f(q[0])}" cy="${f(q[1])}" r="3"/>`).join(''), data: { a, b } }; };

// ten latent directions, ordered by how much of the variance they carry
const spectrum = { steep: [58, 25, 11, 3, 1.4, .7, .4, .25, .15, .1], flat: [13, 12.2, 11.4, 10.8, 10.2, 9.6, 9, 8.5, 8, 7.3], even: Array(10).fill(10), one: [82, 4, 3, 2.6, 2.2, 1.8, 1.5, 1.2, 1, .7], two: [46, 38, 4, 3, 2.4, 2, 1.7, 1.3, 1, .6] };
const bars = (v, on, top = Math.max(...v)) => '<path class="axis" d="M12 104H164"/>' + v.map((x, i) => { const h = Math.max(1.6, x / top * 92); return `<rect class="${on(i) ? 'on' : 'off'}" x="${14 + i * 15}" y="${f(104 - h)}" width="11" height="${f(h)}"/>`; }).join('');
const needed = (v) => { let s = 0; const all = v.reduce((a, b) => a + b); return v.findIndex((x) => (s += x) >= .95 * all) + 1; };
const dimension = (which) => { const v = which === 'high' ? spectrum.steep : spectrum.flat, n = needed(v); return { svg: bars(v, (i) => i < n), data: { v } }; };
const decay = (which) => { const v = which === 'high' ? spectrum.steep : spectrum.flat, top = Math.max(...v); return { svg: bars(v, () => false) + `<path class="l is-thick" d="M${v.map((x, i) => `${19.5 + i * 15} ${f(104 - Math.max(1.6, x / top * 92))}`).join('L')}"/>`, data: { v } }; };
const share = (which) => { const v = which === 'high' ? spectrum.even : spectrum.one; return { svg: bars(v, () => true, which === 'high' ? 14 : 82), data: { v } }; };
const noise = (which) => { const v = which === 'high' ? spectrum.two : spectrum.flat; return { svg: bars(v, (i) => i < 2), data: { v } }; };
const stretched = (long, wide, turn) => { const c = Math.cos(turn), s = Math.sin(turn); return cloud(31, 70, 1).map(([a, b]) => [88 + a * long * c - b * wide * s, 58 - a * long * s - b * wide * c]); };
const shape = (which) => { const [a, b, t] = which === 'high' ? [33, 7, .42] : [16, 16, 0]; return { svg: stretched(a, b, t).map((q) => dot(q, 'c9')).join('') + `<ellipse class="r" cx="88" cy="58" rx="${a * 1.9}" ry="${b * 1.9}" transform="rotate(${f(-t * 180 / Math.PI)} 88 58)"/>`, data: { v: [a * a, b * b] } }; };
const direction = (which) => { const [a, b, t] = which === 'high' ? [33, 7, .42] : [17, 15, .42], c = Math.cos(t), s = Math.sin(t), arrow = (l, x, y, k) => { const X = 88 + x * l, Y = 58 - y * l, u = 6; return line([88 - x * l, 58 + y * l], [X, Y], k) + `<path class="${k} is-tip" d="M${f(X - u * x - u * .6 * y)} ${f(Y + u * y - u * .6 * x)}L${f(X)} ${f(Y)}L${f(X - u * x + u * .6 * y)} ${f(Y + u * y + u * .6 * x)}"/>`; }; return { svg: stretched(a, b, t).map((q) => dot(q, 'c9')).join('') + arrow(a * 2, c, s, 'l is-thick') + arrow(b * 2, -s, c, 'l'), data: { v: [a * a, b * b] } }; };

const draw = {
  ASW: [silhouette, 'Solid line: from one cell to its own group. Dashed: to the nearest other group.'],
  CAL: [spreadOut, 'Lines: from the middle of all cells to each group. Circles: how far a group spreads.'],
  DAV: [compact, 'Circles: how far a group spreads. Lines: from group to group.'],
  COR: [pair, 'Each dot is a cell; the axes are two latent dimensions.'],
  distance_correlation: [distances, 'Every dot is a pair of cells: distance in the latent space across, in the two-dimensional view upwards.'],
  Q_local: [neighbours, 'The two-dimensional view. Marked: the eight cells that are nearest to one cell in the latent space.'],
  Q_global: [order, 'The two-dimensional view. The shade gives the place of the group in the latent space.'],
  manifold_dimensionality: [dimension, 'Bars: variance along the ten latent directions. Marked: those needed for 95 % of it.'],
  spectral_decay_rate: [decay, 'Bars: variance along the ten latent directions. The line shows how fast it falls.'],
  participation_ratio: [share, 'Bars: variance along the ten latent directions.'],
  anisotropy_score: [shape, 'Cells in the latent space, round or drawn out.'],
  trajectory_directionality: [direction, 'Cells in the latent space with their two main directions.'],
  noise_resilience: [noise, 'Bars: variance along the ten latent directions. Marked: the first two, taken as signal.'],
};
export const sketch = (id) => { const [make, say] = draw[id], [low, high] = ['low', 'high'].map((w) => make(w)); return { say, low: low.data, high: high.data, svg: { low: `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">${low.svg}</svg>`, high: `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">${high.svg}</svg>` } }; };
