import { code, count, directions, esc, slug } from './parts.mjs';

const STEPS = 260;

const map = `<figure class="f-stage map" id="map">
<div class="map-top">
<div class="map-plane"><canvas role="img" aria-label="Map of 116 made-up cells in the plane of the bottleneck. Every cell is drawn twice, as a filled and an open dot joined by a line. Land is where cells lie densely. During the training the mixed heap turns into land for the groups A, B and C, joined by the cells between them, and an island for group D."></canvas>
<p class="map-say" aria-live="polite"></p><noscript><p>The drawing needs JavaScript.</p></noscript></div>
<div class="map-side">
<h2 class="f-h3">Two copies of every cell</h2>
<p>In each copy some genes are hidden and a little noise is added. Training pulls the two copies together and pushes other cells away.</p>
<div class="genes" role="img" aria-label="Bar charts of the 40 genes of the chosen cell: as measured, in copy 1 and in copy 2. Hidden genes are grey.">
<div><span>As measured</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
<div><span><i class="f-well"></i> Copy 1</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
<div><span><i class="f-well is-open"></i> Copy 2</span><svg viewBox="0 0 400 40" preserveAspectRatio="none"></svg></div>
</div>
<p class="map-pick"><span class="map-cell">Cell 99</span><button type="button" class="map-next">Another cell</button></p>
<fieldset class="map-set"><legend>Genes hidden in each copy</legend>
<div class="f-seg">${[0, .2, .4, .6, .8].map((v) => `<button type="button" value="${v}" aria-pressed="${v === .2}">${v * 100}&thinsp;%</button>`).join('')}</div>
<p>Few: tight islands, thin bridges. Many: the groups loosen and grow together. In the package this is <code>mask_prob</code>, 0.2 unless you change it.</p></fieldset>
</div>
</div>
<div class="dial">
<button type="button" class="f-btn">Train</button>
<label class="dial-line"><span class="dial-name">Training loss</span><svg viewBox="0 0 ${STEPS} 60" preserveAspectRatio="none" aria-hidden="true"><path class="is-area"/><path class="is-line" vector-effect="non-scaling-stroke"/></svg><input class="f-slider" type="range" min="0" max="${STEPS}" value="0" aria-label="Training step"></label>
<p class="dial-step">Step <output>0</output></p>
</div>
<figcaption>Computed in your browser from made-up cells, to show how the training works; not data. The cells were made in four groups, A to D, and part-way from A to B and from B to C; the model is not told. The plane is its bottleneck of two numbers. A small copy of the model trains again each time you change the setting.</figcaption>
<details class="map-more"><summary>How this small copy differs from the package</summary>
<div class="f-tablebox"><table class="f-table"><thead><tr><th></th><th>Here</th><th>Package, default</th></tr></thead><tbody>
<tr><td>Cells and genes</td><td>116 made-up cells, 40 genes, all in every step</td><td>your data, 1&nbsp;% of the cells in every step</td></tr>
<tr><td>Encoder and decoder</td><td>two hidden layers of 24</td><td>two hidden layers of 128</td></tr>
<tr><td>Hidden genes</td><td>each cell loses its own, in every step</td><td>the cells of one step lose the same, in half of the steps</td></tr>
<tr><td>Queue of earlier copies</td><td>232</td><td>65,536</td></tr>
<tr><td>Weights the second encoder keeps per step</td><td>97&nbsp;%</td><td>99.9&nbsp;%</td></tr>
<tr><td>Weight of the contrastive loss</td><td>5</td><td>1</td></tr>
<tr><td>Rebuilding error</td><td>squared error</td><td>negative binomial</td></tr>
</tbody></table></div></details>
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
    description: `A variational autoencoder for single-cell RNA and ATAC data: how it trains, the ${all} studies, ${list.length} models and 16 metrics of the comparison, and the Python package.`,
    main: `<div class="f-wrap">
<div class="f-head-block"><h1>Islands and bridges in single-cell data</h1>
<p class="f-lead">MCCVAE is a variational autoencoder for single-cell RNA and ATAC data. Contrastive learning separates cell populations, the islands. A narrow bottleneck keeps the gradual transitions between them, the bridges.</p></div>
${map}
<p class="f-row under"><a class="f-btn" href="#install">Install the package</a><a class="f-btn is-quiet" href="https://doi.org/10.1016/j.bspc.2026.110376">Read the article</a><a class="f-btn is-quiet" href="${base}datasets/">Browse the ${all} studies</a></p>
</div>

<section class="f-section" id="method"><div class="f-wrap f-two is-even">
<div><h2>One training step</h2>
<ol class="steps">
<li>Every cell is copied twice. In each copy some genes are set to zero and a little noise is added.</li>
<li>Copy 1 goes through the encoder. Copy 2 goes through a second encoder with the same shape, whose weights follow the first one slowly (momentum).</li>
<li>The contrastive loss pulls the two copies of a cell together and pushes away earlier copies of other cells, kept in a queue. This makes the islands.</li>
<li>The latent numbers are squeezed into two and widened again, and the genes are rebuilt from both versions. This keeps similar cells side by side and makes the bridges.</li>
</ol>
<p class="after">The article varied the share of hidden genes on real data too (<a class="f-link" href="https://doi.org/10.1016/j.bspc.2026.110376">section 3.5</a>). Hiding more genes raised the overall score and lowered the silhouette width, which measures how compact the groups are.</p></div>
<div><h3>The loss has four parts</h3>
<div class="f-tablebox"><table class="f-table loss"><thead><tr><th>Part</th><th>What it asks for</th><th>Weight</th></tr></thead><tbody>
<tr><td class="is-id">L<sub>NB</sub></td><td>The counts can be rebuilt from the latent numbers <i>z</i> (negative binomial).</td><td><code>recon</code></td></tr>
<tr><td class="is-id">L<sub>KLD</sub></td><td>The latent numbers stay close to a standard normal distribution.</td><td><code>beta</code></td></tr>
<tr><td class="is-id">L<sub>MoCo</sub></td><td>The two copies of a cell lie closer than other cells (InfoNCE).</td><td><code>moco_weight</code></td></tr>
<tr><td class="is-id">L<sub>Cou</sub></td><td>The counts can also be rebuilt from the bottleneck.</td><td><code>irecon</code></td></tr>
</tbody></table></div>
<p class="f-note">The contrastive part and the bottleneck part are switched off unless you ask for them: set <code>use_moco=True</code> and <code>irecon=1.</code>, as in the example below.</p></div>
</div></section>

<section class="f-section" id="contents"><div class="f-wrap contents">
<div data-kind="data"><h2><a class="f-link" href="${base}datasets/">${all} studies</a></h2>
<p>Public single-cell data, one well per study: ${rna.length} with RNA (round) and ${atac.length} with ATAC (square).</p>
${species(d)}</div>
<div data-kind="methods"><h2><a class="f-link" href="${base}models/">${list.length} models</a></h2>
<p>The methods in the comparison, each with its article and code.</p>
<dl class="index">${d.models.categories.map((c) => `<div><dt>${esc(c.name)}</dt><dd>${list.filter((m) => m.category === c.name).map((m) => `<a href="${base}models/#${slug(m.abbreviation)}">${esc(m.abbreviation)}</a>`).join(', ')}</dd></div>`).join('')}</dl></div>
<div data-kind="metrics"><h2><a class="f-link" href="${base}metrics/">16 metrics</a></h2>
<p>What each one measures, and whether a high or a low value is better.</p>
${directions(d.metrics, `${base}metrics/`)}</div>
</div></section>

<section class="f-section" id="install" data-kind="code"><div class="f-wrap f-two">
<div><h2>Install and first run</h2>
<div class="stack"><p>For Python 3.9 or newer.</p>
${code('pip install mccvae', 'Install command')}
<p>With the benchmark metrics and the graph baselines, which need PyTorch below 2.16 for now:</p>
${code('pip install "mccvae[all]" "torch<2.16"', 'Install command with all extras')}
<p>Your data: an AnnData file (<code>.h5ad</code>) with the counts in a layer. <a class="f-link" href="https://github.com/PeterPonyu/MCCVAE/blob/main/USAGE.md">The usage guide</a> explains every setting.</p></div></div>
<div class="stack">${code(`import scanpy as sc
from mccvae import Agent

adata = sc.read_h5ad("your_data.h5ad")

agent = Agent(
    adata=adata,
    layer="counts",     <i># the layer with the counts</i>
    latent_dim=10,      <i># how many latent numbers per cell</i>
    use_moco=True,      <i># contrastive learning: the islands</i>
    irecon=1.,          <i># the bottleneck: the bridges</i>
)
agent.fit(epochs=1000)

latent = agent.get_latent()`, 'First run in Python')}</div>
<div class="wide"><h3>What comes out</h3>
<div class="f-tablebox"><table class="f-table is-stack out"><thead><tr><th>Call</th><th>Shape</th><th>What it is</th></tr></thead><tbody>
<tr><td class="is-id"><code>get_latent()</code></td><td><code>(n_cells, latent_dim)</code></td><td class="is-main">The latent numbers <i>z</i>. The article uses them for clusters, UMAP and trajectories.</td></tr>
<tr><td class="is-id"><code>get_bottleneck()</code></td><td><code>(n_cells, i_dim)</code></td><td class="is-main">The narrow layer, two numbers unless you change <code>i_dim</code>. <code>get_iembed()</code> gives the same.</td></tr>
<tr><td class="is-id"><code>get_refined()</code></td><td><code>(n_cells, latent_dim)</code></td><td class="is-main">The latent numbers after the bottleneck.</td></tr>
</tbody></table></div></div>
</div></section>

<section class="f-section" id="article" data-kind="code"><div class="f-wrap f-two">
<div><h2>Article</h2>
<p class="cite"><b>Islands and bridges: Momentum contrastive coupling unifies discrete and continuous structure in single-cell omics.</b> Zeyu Fu, Chunlin Chen, Keyang Zhang. <i>Biomedical Signal Processing and Control</i> 122, 110376 (2026).</p>
<p class="links"><a class="f-link" href="https://doi.org/10.1016/j.bspc.2026.110376">doi:10.1016/j.bspc.2026.110376</a> <a class="f-link" href="https://www.sciencedirect.com/science/article/pii/S1746809426009304">ScienceDirect</a></p>
<p>The article calls this site MCC-LAB.</p>
<h3 class="after">Package</h3>
<p class="links"><a class="f-link" href="https://github.com/PeterPonyu/MCCVAE">GitHub</a> <a class="f-link" href="https://pypi.org/project/mccvae/">PyPI</a> <a class="f-link" href="https://doi.org/10.5281/zenodo.24268694">Zenodo</a> <a class="f-link" href="https://github.com/PeterPonyu/MCCVAE#readme">Read me</a></p></div>
<div><h3>Cite it</h3>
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
