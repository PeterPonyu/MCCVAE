import { code, count, directions, esc, slug } from './parts.mjs';

const STEPS = 260;

const map = `<figure class="f-stage map" id="map">
<div class="map-top">
<div class="map-plane"><canvas role="img" aria-label="Map of 116 simulated cells in the plane of the bottleneck. Every cell is shown twice, as a filled and an open dot joined by a line. Shaded areas have a high density of cells. Training separates the groups A, B and C, joined by intermediate cells, from group D."></canvas>
<p class="map-say" aria-live="polite"></p><noscript><p>The drawing needs JavaScript.</p></noscript></div>
<div class="map-side">
<h2 class="f-h3">Contrastive training</h2>
<p>Two augmented copies of each cell, with masked genes and added noise, are pulled together; other cells are pushed apart.</p>
<div class="genes" role="img" aria-label="Bar charts of the 40 genes of the selected cell: original, copy 1 and copy 2. Masked genes are grey.">
<div><span>Original</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
<div><span><i class="f-well"></i> Copy 1</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
<div><span><i class="f-well is-open"></i> Copy 2</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
</div>
<p class="map-pick"><span class="map-cell">Cell 99</span><button type="button" class="map-next">Another cell</button></p>
<fieldset class="map-set"><legend>Masked genes per copy</legend>
<div class="f-seg">${[0, .2, .4, .6, .8].map((v) => `<button type="button" value="${v}" aria-pressed="${v === .2}">${v * 100}&thinsp;%</button>`).join('')}</div>
<p>Stronger masking gives looser groups and wider transitions. Package setting: <code>mask_prob</code>, default 0.2.</p></fieldset>
</div>
</div>
<div class="dial">
<button type="button" class="f-btn">Train</button>
<label class="dial-line"><span class="dial-name">Training loss</span><svg viewBox="0 0 ${STEPS} 60" preserveAspectRatio="none" aria-hidden="true"><path class="is-area"/><path class="is-line" vector-effect="non-scaling-stroke"/></svg><input class="f-slider" type="range" min="0" max="${STEPS}" value="0" aria-label="Training step"></label>
<p class="dial-step">Step <output>0</output></p>
</div>
<figcaption>Interactive example with simulated cells: four groups, A to D, with intermediate cells from A to B and from B to C. The map shows the two-dimensional bottleneck during training.</figcaption>
</figure>`;

const wells = (rna, atac) => `<span class="wells" aria-hidden="true">${'<i class="f-well"></i>'.repeat(rna)}${'<i class="f-well is-square" data-kind="simulated"></i>'.repeat(atac)}</span>`;
const machines = (all) => { const by = [...count(all, (d) => d.platform)].sort((x, y) => y[1] - x[1]), often = by.filter(([, n]) => n > 4), rest = by.filter(([, n]) => n <= 4); return `${often.map(([name, n]) => `${esc(name)} (${n})`).join(', ')} and ${rest.length} others (${rest.reduce((s, [, n]) => s + n, 0)})`; };
const species = ({ rna, atac }) => {
  const r = count(rna, (d) => d.species), a = count(atac, (d) => d.species), names = [...new Set([...r.keys(), ...a.keys()])], sum = (n) => (r.get(n) ?? 0) + (a.get(n) ?? 0);
  const row = (name, R, A) => `<div><dt>${name}</dt><dd>${wells(R, A)}<span>${[R && `${R} RNA`, A && `${A} ATAC`].filter(Boolean).join(', ')}</span></dd></div>`;
  const often = names.filter((n) => sum(n) > 1).sort((x, y) => sum(y) - sum(x)), once = names.filter((n) => sum(n) === 1);
  return `<dl class="tally">${often.map((n) => row(`<i>${esc(n)}</i>`, r.get(n) ?? 0, a.get(n) ?? 0)).join('')}${row(`One each: ${once.map((n) => `<i>${esc(n).replace(', ', '</i> with <i>')}</i>`).join(', ')}`, once.filter((n) => r.has(n)).length, once.filter((n) => a.has(n)).length)}
<div><dt>Platform</dt><dd>${machines([...rna, ...atac])}</dd></div></dl>`;
};

export const start = (d) => {
  const { rna, atac, base } = d, all = rna.length + atac.length, list = d.models.models;
  return {
    at: '', kind: 'methods', scripts: ['map.js', 'copy.js'],
    title: 'MCCVAE: islands and bridges in single-cell data',
    description: `A momentum contrastive variational autoencoder for single-cell RNA and ATAC data: method, ${all} studies, ${list.length} compared models, 16 metrics and the Python package.`,
    main: `<div class="f-wrap">
<div class="f-head-block"><h1>Islands and bridges in single-cell data</h1>
<p class="f-lead">MCCVAE is a variational autoencoder for single-cell RNA and ATAC data. Contrastive learning separates cell populations (islands); an information bottleneck preserves the transitions between them (bridges).</p></div>
${map}
<p class="f-row under"><a class="f-btn" href="#install">Install the package</a><a class="f-btn is-quiet" href="https://doi.org/10.1016/j.bspc.2026.110376">Read the article</a><a class="f-btn is-quiet" href="${base}datasets/">Browse the ${all} studies</a></p>
</div>

<section class="f-section" id="method"><div class="f-wrap f-two is-even">
<div><h2>Method</h2>
<ol class="steps">
<li>Two augmented copies are made of every cell: some genes are masked and noise is added.</li>
<li>Copy 1 passes through the encoder, copy 2 through a momentum encoder whose weights follow the first one slowly.</li>
<li>The contrastive loss pulls the two copies together and pushes away copies of other cells kept in a queue. This separates the populations.</li>
<li>The latent code is compressed to two dimensions and expanded again, and the counts are reconstructed from both versions. This preserves the transitions.</li>
</ol>
<p class="after">On public data, stronger masking raised the overall score and lowered the silhouette width (<a class="f-link" href="https://doi.org/10.1016/j.bspc.2026.110376">article, section 3.5</a>).</p></div>
<div><h3>Loss</h3>
<div class="f-tablebox"><table class="f-table loss"><thead><tr><th>Term</th><th>Description</th><th>Weight</th></tr></thead><tbody>
<tr><td class="is-id">L<sub>NB</sub></td><td>Reconstruction of the counts from the latent code <i>z</i> (negative binomial)</td><td><code>recon</code></td></tr>
<tr><td class="is-id">L<sub>KLD</sub></td><td>Kullback–Leibler divergence from a standard normal distribution</td><td><code>beta</code></td></tr>
<tr><td class="is-id">L<sub>MoCo</sub></td><td>Contrastive loss between the two copies of a cell (InfoNCE)</td><td><code>moco_weight</code></td></tr>
<tr><td class="is-id">L<sub>Cou</sub></td><td>Reconstruction of the counts from the bottleneck</td><td><code>irecon</code></td></tr>
</tbody></table></div>
<p class="f-note">Set <code>use_moco=True</code> and <code>irecon=1.</code> for the contrastive loss and the bottleneck.</p></div>
</div></section>

<section class="f-section" id="contents"><div class="f-wrap contents">
<div data-kind="data"><h2><a class="f-link" href="${base}datasets/">${all} studies</a></h2>
<p>Public single-cell studies: ${rna.length} RNA (round) and ${atac.length} ATAC (square).</p>
${species(d)}</div>
<div data-kind="methods"><h2><a class="f-link" href="${base}models/">${list.length} models</a></h2>
<p>Compared methods, with article and code.</p>
<dl class="index">${d.models.categories.map((c) => `<div><dt>${esc(c.name)}</dt><dd>${list.filter((m) => m.category === c.name).map((m) => `<a href="${base}models/#${slug(m.abbreviation)}">${esc(m.abbreviation)}</a>`).join(', ')}</dd></div>`).join('')}</dl></div>
<div data-kind="metrics"><h2><a class="f-link" href="${base}metrics/">16 metrics</a></h2>
<p>Definition and better direction of each metric.</p>
${directions(d.metrics, `${base}metrics/`)}</div>
</div></section>

<section class="f-section" id="install" data-kind="code"><div class="f-wrap f-two">
<div><h2>Installation and use</h2>
<div class="stack"><p>Python 3.9 or newer.</p>
${code('pip install mccvae', 'Install command')}
<p>With the benchmark metrics and the graph baselines:</p>
${code('pip install "mccvae[all]"', 'Install command with all extras')}
<p>Input: an AnnData file (<code>.h5ad</code>) with the counts in a layer. All settings: <a class="f-link" href="https://github.com/PeterPonyu/MCCVAE/blob/main/USAGE.md">usage guide</a>.</p></div></div>
<div class="stack">${code(`import scanpy as sc
from mccvae import Agent

adata = sc.read_h5ad("your_data.h5ad")

agent = Agent(
    adata=adata,
    layer="counts",     <i># the layer with the counts</i>
    latent_dim=10,      <i># latent dimensions</i>
    use_moco=True,      <i># contrastive learning</i>
    irecon=1.,          <i># information bottleneck</i>
)
agent.fit(epochs=1000)

latent = agent.get_latent()`, 'First run in Python')}</div>
<div class="wide"><h3>Outputs</h3>
<div class="f-tablebox"><table class="f-table is-stack out"><thead><tr><th>Call</th><th>Shape</th><th>Description</th></tr></thead><tbody>
<tr><td class="is-id"><code>get_latent()</code></td><td><code>(n_cells, latent_dim)</code></td><td class="is-main">Latent code <i>z</i>, for clusters, UMAP and trajectories</td></tr>
<tr><td class="is-id"><code>get_bottleneck()</code></td><td><code>(n_cells, i_dim)</code></td><td class="is-main">Bottleneck coordinates, two by default. Alias: <code>get_iembed()</code></td></tr>
<tr><td class="is-id"><code>get_refined()</code></td><td><code>(n_cells, latent_dim)</code></td><td class="is-main">Latent code after the bottleneck</td></tr>
</tbody></table></div></div>
</div></section>

<section class="f-section" id="article" data-kind="code"><div class="f-wrap f-two">
<div><h2>Article</h2>
<p class="cite"><b>Islands and bridges: Momentum contrastive coupling unifies discrete and continuous structure in single-cell omics.</b> Zeyu Fu, Chunlin Chen, Keyang Zhang. <i>Biomedical Signal Processing and Control</i> 122, 110376 (2026).</p>
<p class="links"><a class="f-link" href="https://doi.org/10.1016/j.bspc.2026.110376">doi:10.1016/j.bspc.2026.110376</a> <a class="f-link" href="https://www.sciencedirect.com/science/article/pii/S1746809426009304">ScienceDirect</a></p>
<p>In the article, this site is named MCC-LAB.</p>
<h3 class="after">Package</h3>
<p class="links"><a class="f-link" href="https://github.com/PeterPonyu/MCCVAE">GitHub</a> <a class="f-link" href="https://pypi.org/project/mccvae/">PyPI</a> <a class="f-link" href="https://doi.org/10.5281/zenodo.24268694">Zenodo</a> <a class="f-link" href="https://github.com/PeterPonyu/MCCVAE#readme">README</a></p></div>
<div><h3>Citation</h3>
${code(`@article{fu2026islands,
  title = {Islands and bridges: Momentum contrastive coupling unifies discrete and continuous structure in single-cell omics},
  author = {Fu, Zeyu and Chen, Chunlin and Zhang, Keyang},
  journal = {Biomedical Signal Processing and Control},
  volume = {122},
  pages = {110376},
  year = {2026},
  doi = {10.1016/j.bspc.2026.110376}
}`, 'BibTeX entry', true)}</div>
</div></section>`,
  };
};
