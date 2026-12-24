import { better, directions, esc, families } from './parts.mjs';
import { sketch } from './sketches.mjs';

const verdict = { high: 'Higher is better', low: 'Lower is better', depends: 'Depends on the data' };
const row = (m) => { const s = sketch(m.id), b = better(m); return `<article class="metric" id="${m.id}">
<div class="metric-name"><h3>${esc(m.name)}</h3><p class="is-${b}">${verdict[b]}</p><dl><div><dt>Range</dt><dd>${esc(m.range).replace('0-1', '0 to 1').replace('-1 to', '−1 to')}</dd></div><div><dt>Scope</dt><dd>${esc(m.category)}</dd></div><div><dt>Code</dt><dd><code>${m.id.replace(/_/g, '_<wbr>')}</code></dd></div></dl></div>
<figure><div class="pair">${['low', 'high'].map((w) => `<div${b === w ? ' class="is-better"' : ''}>${s.svg[w]}<b>${w === 'low' ? 'Low' : 'High'}${b === w ? ', better' : ''}</b></div>`).join('')}</div><figcaption>${s.say}</figcaption></figure>
<div class="metric-text"><p>${esc(m.description)}</p><p>${esc(m.interpretation).replace(/\.?$/, '.')}</p>${m.id === 'COR' ? '<p>The article uses it as coupling degree, where higher values indicate stronger coupling of the latent dimensions.</p>' : ''}</div>
</article>`; };

export const metrics = ({ metrics: d, base }) => {
  const total = families.reduce((n, f) => { const e = d.evaluators.find((x) => x.id === f.id); if (e.metrics.length !== f.short.length) throw new Error(`${f.id}: names do not fit`); return n + e.metrics.length * (f.twice ? 2 : 1); }, 0);
  if (total !== 16) throw new Error(`${total} metrics`);
  const title = { Clustering: 'Clusters', DRE: 'Two-dimensional view', LSE: 'Latent space' }, levels = [...d.quality_levels].sort((a, b) => a.threshold - b.threshold);
  return {
    at: 'metrics/', kind: 'metrics', title: '16 metrics of the MCCVAE benchmark',
    description: 'Definition, range and better direction of the 16 metrics of the MCCVAE article: clusters, two-dimensional view and latent space.',
    main: `<div class="f-wrap"><div class="f-two top">
<div><h1>16 evaluation metrics</h1>
<p class="f-lead">Definition, range and better direction, with an example of a low and a high value.</p>
<p class="after">Three metrics compare the latent space with its UMAP and t-SNE views. The article adds four overall scores.</p>
<p class="after">The examples use simulated cells.</p></div>
<div><h2 class="f-h3">Better direction</h2>${directions(d)}</div></div>
${families.map((f) => { const e = d.evaluators.find((x) => x.id === f.id), o = d.comparison.overview[f.id]; return `<section class="family" id="${f.id}"><header><div><h2>${title[f.id]}</h2><p>${esc(e.name)}${/^[A-Z]+$/.test(e.id) ? `, ${esc(e.id)}` : ''}</p></div><div><p>${esc(e.description)}</p>
<dl><div><dt>Scope</dt><dd>${esc(o.focus)}</dd></div><div><dt>Input</dt><dd>${esc(o.input)}</dd></div><div><dt>Use</dt><dd>${esc(o.use_case)}</dd></div></dl></div></header>
${e.metrics.map(row).join('\n')}</section>`; }).join('\n')}
<section class="family" id="levels"><header><h2>Score levels</h2><div><p>For metrics with the range 0 to 1 where higher is better.</p></div></header>
<ol class="levels">${levels.map((l, i) => { const to = levels[i + 1]?.threshold ?? 1; return `<li style="flex-grow:${Math.round((to - l.threshold) * 10)}"><b>${esc(l.level)}</b><span class="f-num">${i ? `from ${l.threshold}` : `below ${to}`}</span><span>${esc(l.description)}</span></li>`; }).join('')}</ol></section>
</div>`,
  };
};
