import { esc, search, slug } from './parts.mjs';

const place = (url) => /github\.com/.test(url) ? 'Code' : 'Documentation';
const entry = (m) => `<article class="model" id="${slug(m.abbreviation)}">
<div class="model-name"><h3>${esc(m.abbreviation)}</h3><p>${esc(m.full_name)}</p></div>
<div class="model-text"><p>${esc(m.brief_description)}</p>
<dl><div><dt>Built from</dt><dd>${m.methodology.map(esc).join(', ')}</dd></div><div><dt>Features</dt><dd>${m.features.map(esc).join(', ')}</dd></div></dl></div>
<div class="model-ref"><p>${esc(m.paper_title)}. ${esc(m.authors)}${/[.)]$/.test(m.authors) ? '' : '.'} <i>${esc(m.journal)}</i>, ${m.publication_year}.</p>
<p class="links">${m.doi === 'N/A' ? '' : `<a class="f-link" href="https://doi.org/${esc(m.doi)}">Article</a>`}${m.github_url ? `<a class="f-link" href="${esc(m.github_url)}">${place(m.github_url)}</a>` : ''}</p></div>
</article>`;

export const models = ({ models: { models: list, categories }, base }) => {
  const years = [...new Set(list.map((m) => m.publication_year))].sort((a, b) => a - b), named = new Set(list.map((m) => m.abbreviation));
  for (const m of list) if (!m.id) throw new Error(`no id: ${m.abbreviation}`);
  if (named.size !== list.length) throw new Error('two models share a name');
  return {
    at: 'models/', kind: 'methods', scripts: ['lists.js'], title: `${list.length} models compared with MCCVAE`,
    description: `The ${list.length} methods in the MCCVAE comparison, from principal component analysis to diffusion models, with what they do, article and code.`,
    main: `<div class="f-wrap"><div class="f-two top">
<div><h1>${list.length} models</h1>
<p class="f-lead">The methods that MCCVAE is compared with, in ${['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][categories.length] ?? categories.length} groups, each with its article and its code.</p>
<p class="after">The article compares two more, scVI and scTour, which have no entry here. GM-VAE is listed as the origin of the four geometric models.</p></div>
<div><h2 class="f-h3">By year</h2><dl class="years">${years.map((y) => `<div><dt>${y}</dt><dd>${list.filter((m) => m.publication_year === y).map((m) => `<a href="#${slug(m.abbreviation)}">${esc(m.abbreviation)}</a>`).join(', ')}</dd></div>`).join('')}</dl></div></div>
<div class="f-filter">${search('Name, idea, author or journal')}
<select class="f-select" id="group" aria-label="Group"><option value="">All groups</option>${categories.map((c) => `<option value="${slug(c.name)}">${esc(c.name)} (${c.count})</option>`).join('')}</select></div>
<p class="found" id="found" aria-live="polite">${list.length} models</p>
<div id="list">
${categories.map((c) => { const mine = list.filter((m) => m.category === c.name); if (mine.length !== c.count) throw new Error(`${c.name}: ${mine.length} models, ${c.count} expected`);
    return `<section class="group" id="${slug(c.name)}"><header><h2>${esc(c.name)}</h2><p>${esc(c.description)}.</p></header>
${mine.map(entry).join('\n')}</section>`; }).join('\n')}
</div></div>`,
  };
};
