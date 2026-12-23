// Small pieces that several pages use.
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
export const slug = (s) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/β/g, 'beta').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
export const count = (list, of) => list.reduce((m, x) => { const k = of(x); return m.set(k, (m.get(k) ?? 0) + 1); }, new Map());
// Ninety studies are GEO series; one accession belongs to BioStudies.
export const record = (accession) => accession.startsWith('GSE') ? `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=${accession}` : `https://www.ebi.ac.uk/biostudies/studies/${accession}`;
export const well = (atac) => `<i class="f-well${atac ? ' is-square' : ''}"></i>`;
export const assay = (atac) => `<span class="f-tag" data-kind="${atac ? 'simulated' : 'data'}">${well(atac)}${atac ? 'ATAC' : 'RNA'}</span>`;
export const code = (text, label, wrap) => `<div class="copy"><pre class="f-code${wrap ? ' is-wrap' : ''}" tabindex="0" aria-label="${label}">${text}</pre><button type="button" class="copy-it">Copy</button></div>`;
export const search = (hint) => `<div class="f-search"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/></svg><input type="search" id="q" placeholder="${hint}" aria-label="${hint}" autocomplete="off"></div>`;

// The sixteen metrics as the pages name them: three families, in the order of the article.
export const families = [
  { id: 'Clustering', name: 'Clusters', short: ['ASW', 'CAL', 'DAV', 'COR'] },
  { id: 'DRE', name: 'Two-dimensional view', short: ['Distance correlation', 'Q local', 'Q global'], twice: true },
  { id: 'LSE', name: 'Latent space', short: ['Manifold dimensionality', 'Spectral decay rate', 'Participation ratio', 'Anisotropy', 'Trajectory directionality', 'Noise resilience'] },
];
export const directions = ({ evaluators }, page = '') => `<dl class="jump">${families.map((f) => `<div><dt>${f.name}${f.twice ? ', for UMAP and for <span class="nb">t-SNE</span>' : ''}</dt><dd><ul>${evaluators.find((x) => x.id === f.id).metrics.map((m, i) => `<li><a href="${page}#${m.id}">${f.short[i]}</a> <span class="is-${better(m)}">${{ high: 'high', low: 'low', depends: 'it depends' }[better(m)]}</span></li>`).join('')}</ul></dd></div>`).join('')}</dl>`;
export const better = (m) => m.data_type_dependent ? 'depends' : /^lower/i.test(m.interpretation) ? 'low' : 'high';
