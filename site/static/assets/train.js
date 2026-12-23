/* A small copy of MCCVAE that trains on made-up cells in the visitor's browser. It runs beside the page, as a worker.
   Same parts and same kind of losses as the package: an encoder and a decoder; a second encoder that follows the first one
   (momentum); a queue of older copies; the contrastive InfoNCE loss; the bottleneck of two numbers; the KL term.
   In:  { hide: share of the genes hidden in each copy, steps }
   Out: { cells } once, then { from, frames, loss }: for every step, both copies of every cell in the bottleneck plane. */
const GENES = 40, SETS = 4, PER = 23, BETWEEN = 12;                       // the cells
const LATENT = 10, HIDDEN = 24, FLAT = 2, QUEUE = 232;                    // the model
const FOLLOW = .97, HEAT = .2, CONTRAST = 5, RATE = 5e-3;                 // the training
const TURN = 33 * Math.PI / 180;                                          // the plane is turned to fit a wide picture

const random = (seed) => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const poisson = (r, mean) => { const end = Math.exp(-mean); let k = -1, p = 1; do { k++; p *= r(); } while (p > end); return k; };

// Four groups with ten genes of their own, and cells part-way from the first group to the second and from the second to the third.
function makeCells() {
  const r = random(5), genes = [], kinds = [], own = GENES / SETS;
  const cell = (a, b, t) => {
    const depth = .8 + .4 * r();
    for (let g = 0; g < GENES; g++) { const s = Math.floor(g / own), share = (s === a ? 1 - t : 0) + (s === b ? t : 0); genes.push(Math.log1p(poisson(r, (.3 + 5.2 * share) * depth))); }
    kinds.push(a, b, t);
  };
  for (let s = 0; s < SETS; s++) for (let i = 0; i < PER; i++) cell(s, s, 0);
  for (const a of [0, 1]) for (let i = 0; i < BETWEEN; i++) cell(a, a + 1, .1 + .8 * (i + .5) / BETWEEN);
  return { genes: Float64Array.from(genes), kinds: Float32Array.from(kinds) };
}

class Layer {
  constructor(from, to, r) {
    const n = from * to, s = Math.sqrt(2 / (from + to));
    Object.assign(this, { from, to, w: new Float64Array(n + to).fill(.01), g: new Float64Array(n + to), m: new Float64Array(n + to), v: new Float64Array(n + to) });
    for (let i = 0; i < n; i++) this.w[i] = normal(r) * s;
  }
  run(x, n) {
    const { from, to, w } = this, y = new Float64Array(n * to), bias = from * to;
    for (let i = 0, p = 0; i < n; i++, p += from) for (let o = 0, q = 0; o < to; o++, q += from) { let s = w[bias + o]; for (let j = 0; j < from; j++) s += w[q + j] * x[p + j]; y[i * to + o] = s; }
    return y;
  }
  back(x, d, n) {                                                          // from the gradient of the output to the gradient of weights and input
    const { from, to, w, g } = this, out = new Float64Array(n * from), bias = from * to;
    for (let i = 0, p = 0; i < n; i++, p += from) for (let o = 0, q = 0; o < to; o++, q += from) { const e = d[i * to + o]; if (!e) continue; g[bias + o] += e; for (let j = 0; j < from; j++) { g[q + j] += e * x[p + j]; out[p + j] += e * w[q + j]; } }
    return out;
  }
  learn(t) {                                                               // one step of Adam, the optimizer of the package
    const { w, g, m, v } = this, a = RATE / (1 - .9 ** t), b = 1 - .999 ** t;
    for (let i = 0; i < w.length; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; w[i] -= a * m[i] / (Math.sqrt(v[i] / b) + 1e-8); g[i] = 0; }
  }
  follow(other, m) { for (let i = 0; i < this.w.length; i++) this.w[i] = m * this.w[i] + (1 - m) * other.w[i]; }
}
const rise = (x) => x.map((v) => v > 0 ? v : 0), only = (d, x) => { for (let i = 0; i < d.length; i++) if (x[i] <= 0) d[i] = 0; return d; };
class Net {                                                                // two hidden layers with ReLU
  constructor(from, to, r) { this.layers = [new Layer(from, HIDDEN, r), new Layer(HIDDEN, HIDDEN, r), new Layer(HIDDEN, to, r)]; }
  run(x, n) { const [a, b, c] = this.layers, h = a.run(x, n), i = rise(h), k = b.run(i, n), l = rise(k); return [c.run(l, n), (d) => a.back(x, only(b.back(i, only(c.back(l, d, n), k), n), h), n)]; }
}

function train({ hide, steps }) {
  const { genes: x, kinds } = makeCells(), N = x.length / GENES, K = LATENT, r = random(23);
  const encoder = new Net(GENES, 2 * K, r), second = new Net(GENES, 2 * K, r), decoder = new Net(K, GENES, r), squeeze = new Layer(K, FLAT, r), widen = new Layer(FLAT, K, r);
  const follow = (m) => second.layers.forEach((l, i) => l.follow(encoder.layers[i], m)); follow(0);
  // a disturbed copy: some genes hidden, a little noise on most of the others
  const copy = (q, gone) => { const y = x.slice(); for (let i = 0; i < y.length; i++) { const off = q() < hide, noisy = q() < .7, e = normal(q); if (off) { y[i] = 0; if (gone) gone[i] = 1; } else if (noisy) y[i] = Math.max(0, y[i] + .2 * e); } return y; };
  const mean = (e, n = N) => { const m = new Float64Array(n * K); for (let i = 0; i < n; i++) for (let j = 0; j < K; j++) m[i * K + j] = e[i * 2 * K + j]; return m; };
  const unit = (m) => { const u = new Float64Array(m.length), size = new Float64Array(m.length / K); for (let i = 0; i < size.length; i++) { let s = 1e-12; for (let j = 0; j < K; j++) s += m[i * K + j] ** 2; size[i] = s = Math.sqrt(s); for (let j = 0; j < K; j++) u[i * K + j] = m[i * K + j] / s; } return [u, size]; };
  const [queue] = unit(Float64Array.from({ length: QUEUE * K }, () => normal(r))); let next = 0;

  // the pair of copies that the page draws; it stays the same during the training
  const goneA = new Uint8Array(x.length), goneB = new Uint8Array(x.length), one = copy(random(11), goneA), two = copy(random(12), goneB);
  self.postMessage({ cells: { genes: Float32Array.from(x), one: Float32Array.from(one), two: Float32Array.from(two), goneA, goneB, kinds, perCell: GENES } });
  const cos = Math.cos(TURN), sin = Math.sin(TURN);
  const look = (out, at) => {
    const a = squeeze.run(mean(encoder.run(one, N)[0]), N), b = squeeze.run(mean(second.run(two, N)[0]), N); let mx = 0, my = 0, s = 0;
    for (let i = 0; i < 2 * N; i += 2) { mx += a[i] + b[i]; my += a[i + 1] + b[i + 1]; } mx /= 2 * N; my /= 2 * N;
    for (let i = 0; i < 2 * N; i += 2) s += (a[i] - mx) ** 2 + (b[i] - mx) ** 2 + (a[i + 1] - my) ** 2 + (b[i + 1] - my) ** 2; s = Math.sqrt(s / (2 * N));
    for (let i = 0; i < N; i++) [a, b].forEach((p, c) => { const u = (p[2 * i] - mx) / s, v = (p[2 * i + 1] - my) / s; out[at + 4 * i + 2 * c] = u * cos - v * sin; out[at + 4 * i + 2 * c + 1] = u * sin + v * cos; });
  };

  const step = (t) => {
    let total = 0;
    // 1. encode, draw the latent numbers, rebuild the genes from them, and once more from the bottleneck
    const [e, encoded] = encoder.run(x, N), z = new Float64Array(N * K), noise = z.map(() => normal(r)), dz = new Float64Array(N * K), de = new Float64Array(2 * N * K);
    for (let i = 0; i < N; i++) for (let j = 0; j < K; j++) { const n = i * K + j, m = i * 2 * K + j; z[n] = e[m] + Math.log1p(Math.exp(e[m + K])) * noise[n]; }                    // the spread is softplus, as in the package
    const miss = (y) => { const d = new Float64Array(y.length); for (let i = 0; i < y.length; i++) { const q = y[i] - x[i]; total += q * q / N; d[i] = 2 * q / N; } return d; }, add = (d) => { for (let i = 0; i < d.length; i++) dz[i] += d[i]; };
    { const [y, back] = decoder.run(z, N); add(back(miss(y))); }
    { const flat = squeeze.run(z, N), wide = widen.run(flat, N), [y, back] = decoder.run(wide, N); add(squeeze.back(z, widen.back(flat, back(miss(y)), N), N)); }
    for (let i = 0; i < N; i++) for (let j = 0; j < K; j++) { const n = i * K + j, m = i * 2 * K + j, l = e[m + K], v = Math.exp(l); total += .5 * (v + e[m] ** 2 - 1 - l) / N; de[m] = dz[n] + e[m] / N; de[m + K] = dz[n] * noise[n] / (1 + 1 / v) + .5 * (v - 1) / N; }
    encoded(de);
    // 2. contrast: the two copies of a cell are pulled together, the older copies in the queue are pushed away
    const [q, back] = encoder.run(copy(r), N), [u, size] = unit(mean(q));
    follow(FOLLOW);
    const [k] = unit(mean(second.run(copy(r), N)[0])), dq = new Float64Array(2 * N * K), near = new Float64Array(QUEUE + 1), pull = new Float64Array(K);
    for (let i = 0; i < N; i++) {
      const p = i * K; let top = -1e9, sum = 0, along = 0;
      for (let c = 0; c <= QUEUE; c++) { const from = c < QUEUE ? queue : k, a = c < QUEUE ? c * K : p; let s = 0; for (let j = 0; j < K; j++) s += u[p + j] * from[a + j]; near[c] = s / HEAT; if (near[c] > top) top = near[c]; }
      for (let c = 0; c <= QUEUE; c++) sum += near[c] = Math.exp(near[c] - top);
      total -= CONTRAST * Math.log(near[QUEUE] / sum) / N; pull.fill(0);
      for (let c = 0; c <= QUEUE; c++) { const from = c < QUEUE ? queue : k, a = c < QUEUE ? c * K : p, w = near[c] / sum - (c === QUEUE ? 1 : 0); for (let j = 0; j < K; j++) pull[j] += w * from[a + j]; }
      for (let j = 0; j < K; j++) along += pull[j] * u[p + j];
      for (let j = 0; j < K; j++) dq[i * 2 * K + j] = CONTRAST * (pull[j] - along * u[p + j]) / size[i] / HEAT / N;
    }
    back(dq);
    for (let i = 0; i < N; i++) { for (let j = 0; j < K; j++) queue[next * K + j] = k[i * K + j]; next = (next + 1) % QUEUE; }
    // 3. one step of the optimizer
    [...encoder.layers, ...decoder.layers, squeeze, widen].forEach((l) => l.learn(t));
    return total;
  };

  const size = N * 4, chunk = 6;
  for (let from = 0; from <= steps; from += chunk) {
    const n = Math.min(chunk, steps + 1 - from), frames = new Float32Array(n * size), loss = [];
    for (let i = 0; i < n; i++) { look(frames, i * size); if (from + i < steps) loss.push(step(from + i + 1)); }
    self.postMessage({ from, frames, loss }, [frames.buffer]);
  }
}
self.onmessage = (e) => train(e.data);
