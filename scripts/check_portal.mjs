#!/usr/bin/env node
// Checks the pages in out/ before they are published: every page, every record on it, and every link inside the site.
import fs from 'node:fs';
import path from 'node:path';

const out = path.resolve(process.argv[2] ?? 'out'), base = '/MCCVAE/', home = `https://peterponyu.github.io${base}`;
const fail = (text) => { console.error(`FAIL ${text}`); process.exitCode = 1; };
const read = (file) => fs.readFileSync(path.join(out, file), 'utf8');
const pages = ['', 'datasets/', 'datasets/scrna/', 'datasets/scatac/', 'models/', 'metrics/'];

for (const file of [...pages.map((p) => `${p}index.html`), '404.html', 'og.png', 'robots.txt', 'sitemap.xml']) if (!fs.existsSync(path.join(out, file))) fail(`missing file ${file}`);
if (process.exitCode) process.exit();

// The records: 91 studies, 29 models, 16 metrics (three of them once for UMAP and once for t-SNE).
const data = Object.fromEntries(['scRNA', 'scATAC', 'models', 'metrics'].map((n) => [n, JSON.parse(read(`data/${n}.json`))]));
const text = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const studies = [...data.scRNA.datasets, ...data.scATAC.datasets], metrics = data.metrics.evaluators.flatMap((e) => e.metrics.flatMap((m) => e.supported_projections ?? ['']).map((_, i) => `${e.id} ${i}`));
for (const [what, n, want] of [['RNA studies', data.scRNA.datasets.length, 47], ['ATAC studies', data.scATAC.datasets.length, 44], ['different studies', new Set(studies.map((s) => s.accession)).size, 91], ['models', data.models.models.length, 29], ['metrics', metrics.length, 16]]) if (n !== want) fail(`${n} ${what} in the data, ${want} expected`);
for (const [page, rows] of [['datasets/', studies], ['datasets/scrna/', data.scRNA.datasets], ['datasets/scatac/', data.scATAC.datasets]]) {
  const html = read(`${page}index.html`), found = html.match(/<tr id="/g)?.length ?? 0;
  if (found !== rows.length) fail(`${page} shows ${found} studies, ${rows.length} expected`);
  for (const s of rows) for (const key of ['accession', 'title', 'species', 'author', 'source', 'platform', 'description']) if (!html.includes(text(s[key]))) fail(`${page} lacks the ${key} of ${s.accession}`);
}
for (const m of data.models.models) for (const v of [m.abbreviation, m.full_name, m.authors, m.paper_title, m.journal, m.brief_description, m.github_url, m.doi === 'N/A' ? '' : `https://doi.org/${m.doi}`, ...m.methodology, ...m.features]) if (v && !read('models/index.html').includes(text(v))) fail(`models/ lacks "${v}" of ${m.abbreviation}`);
for (const m of data.metrics.evaluators.flatMap((e) => e.metrics)) for (const v of [m.name, m.category, m.description, m.interpretation, `id="${m.id}"`]) if (!read('metrics/index.html').includes(v.startsWith('id=') ? v : text(v))) fail(`metrics/ lacks "${v}" of ${m.id}`);

// The pages: address, preview picture, links. earlier/ holds the former version of the site and is left alone.
let links = 0; const ids = new Map(), idsOf = (file) => ids.get(file) ?? ids.set(file, new Set([...read(file).matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]))).get(file);
for (const p of pages) if (!read(`${p}index.html`).includes(`<link rel="canonical" href="${home}${p}">`)) fail(`${p}index.html has no canonical address`);
for (const file of fs.readdirSync(out, { recursive: true }).map(String).filter((f) => f.endsWith('.html') && !f.startsWith('earlier'))) {
  const html = read(file);
  for (const [, url] of html.matchAll(/\ssrc="(https?:[^"]+)"/g)) fail(`${file} loads ${url} from another host`);
  for (const [, url] of html.matchAll(/\s(?:href|src)="([^"]+)"/g)) {
    if (/^(https?:)?\/\/(localhost|127\.|\[::1\])/.test(url)) fail(`${file} points to a local address: ${url}`);
    if ((!url.startsWith(base) && !url.startsWith('#')) || url.startsWith(`${base}earlier/`)) continue;
    const [to, id] = url.split('#'), name = to ? decodeURIComponent(to.slice(base.length).split('?')[0]) : file; links += 1;
    const target = [name, path.join(name, 'index.html')].find((f) => fs.existsSync(path.join(out, f)) && fs.statSync(path.join(out, f)).isFile());
    if (!target) fail(`${file} links to ${url}, which does not exist`); else if (id && !idsOf(target).has(id)) fail(`${file} links to ${url}, but there is no such place on that page`);
  }
}
if (!process.exitCode) console.log(`The pages are complete: 91 studies, 29 models, 16 metrics, ${links} internal links.`);
