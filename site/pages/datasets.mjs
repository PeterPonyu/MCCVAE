import { assay, count, esc, record, search } from './parts.mjs';

const row = ({ d, atac }, mixed) => `<tr id="${d.accession}" data-species="${esc(d.species)}">
<td class="is-id"><a href="${record(d.accession)}">${d.accession}</a></td>
<td class="is-main"><details><summary>${esc(d.title)}</summary><p>${esc(d.description)}</p><p class="by">${esc(d.author)}. ${esc(d.platform)}.</p></details></td>
<td class="is-source">${esc(d.source)}</td>
<td class="is-species"><i>${esc(d.species)}</i></td>${mixed ? `\n<td class="is-assay">${assay(atac)}</td>` : ''}</tr>`;

const table = ({ base }, rows, at) => {
  const mixed = at === 'datasets/', kinds = count(rows, (r) => r.d.species), by = [...kinds].sort((a, b) => b[1] - a[1]);
  const head = (key, name) => `<th aria-sort="none"><button type="button" data-sort="${key}">${name}</button></th>`;
  const tab = (to, name) => `<a href="${base}${to}"${to === at ? ' aria-current="page"' : ''}>${name}</a>`;
  return `<div class="f-filter">${search('Accession, title, tissue, author or platform')}
<nav class="f-seg" aria-label="Assay">${tab('datasets/', 'All')}${tab('datasets/scrna/', '<i class="f-well" data-kind="data"></i>RNA')}${tab('datasets/scatac/', '<i class="f-well is-square" data-kind="simulated"></i>ATAC')}</nav>
<select class="f-select" id="species" aria-label="Species"><option value="">Any species</option>${by.map(([n, k]) => `<option value="${esc(n)}">${esc(n)} (${k})</option>`).join('')}</select>
<select class="f-select only-phone" id="order" aria-label="Order"><option value="">Order of the article list</option><option value="id">By accession</option><option value="title">By title</option><option value="source">By tissue or cells</option><option value="species">By species</option></select></div>
<p class="found" id="found" aria-live="polite">${rows.length} studies</p>
<div class="f-tablebox"><table class="f-table is-stack studies${mixed ? '' : ' is-one'}" id="list"><caption class="hidden">Studies with accession, title, tissue or cells, and species. Open a title to read the description.</caption>
<thead><tr>${head('id', 'Study')}${head('title', 'Title')}${head('source', 'Tissue or cells')}${head('species', 'Species')}${mixed ? head('assay', 'Assay') : ''}</tr></thead>
<tbody>
${rows.map((r) => row(r, mixed)).join('\n')}
</tbody></table></div>`;
};

export const datasets = [
  (all) => {
    const rows = [...all.rna.map((d) => ({ d })), ...all.atac.map((d) => ({ d, atac: true }))], geo = rows.filter((r) => r.d.accession.startsWith('GSE')).length;
    return {
      at: 'datasets/', kind: 'data', scripts: ['/assets/chain/plate.js', 'lists.js'], title: `${rows.length} public single-cell studies, MCCVAE`,
      description: `The ${all.rna.length} RNA and ${all.atac.length} ATAC studies used in the MCCVAE article, with accession number, tissue, species, platform, authors and description.`,
      main: `<div class="f-wrap"><div class="f-two top">
<div><h1>${rows.length} public studies</h1>
<p class="f-lead">The data of the MCCVAE article: 50 samples from ${all.rna.length} RNA studies and 87 samples from ${all.atac.length} ATAC studies. Open a title to read what was measured.</p>
<p class="after">${geo} of them are series in GEO and have a well here. <a class="f-link" href="${record('S-SUBS8')}">S-SUBS8</a> is kept in BioStudies.</p></div>
<div><well-plate site="mccvae"></well-plate><p class="to-row" id="to-row" hidden></p></div></div>
${table(all, rows, 'datasets/')}</div>`,
    };
  },
  (all) => ({
    at: 'datasets/scrna/', kind: 'data', scripts: ['lists.js'], title: `${all.rna.length} single-cell RNA studies, MCCVAE`,
    description: `The ${all.rna.length} single-cell RNA studies used in the MCCVAE article, with accession number, tissue, species, platform, authors and description.`,
    main: `<div class="f-wrap"><div class="f-head-block"><h1>${all.rna.length} RNA studies</h1>
<p class="f-lead">Single-cell RNA sequencing, 50 samples in the MCCVAE article. Open a title to read what was measured.</p></div>
${table(all, all.rna.map((d) => ({ d })), 'datasets/scrna/')}</div>`,
  }),
  (all) => ({
    at: 'datasets/scatac/', kind: 'simulated', scripts: ['lists.js'], title: `${all.atac.length} single-cell ATAC studies, MCCVAE`,
    description: `The ${all.atac.length} single-cell ATAC studies used in the MCCVAE article, with accession number, tissue, species, platform, authors and description.`,
    main: `<div class="f-wrap"><div class="f-head-block"><h1>${all.atac.length} ATAC studies</h1>
<p class="f-lead">Single-cell ATAC sequencing, which measures open chromatin: 87 samples in the MCCVAE article. Open a title to read what was measured.</p></div>
${table(all, all.atac.map((d) => ({ d, atac: true })), 'datasets/scatac/')}</div>`,
  }),
];
