#!/usr/bin/env node
// Checks the static portal in out/ before it is published: the pages, their data and every internal link.
import fs from 'node:fs';
import path from 'node:path';

const out = path.resolve(process.argv[2] ?? 'out');
const base = '/MCCVAE/';
const fail = (text) => { console.error(`FAIL ${text}`); process.exitCode = 1; };
const read = (file) => fs.readFileSync(path.join(out, file), 'utf8');

for (const page of ['index.html', 'datasets/index.html', 'datasets/scrna/index.html', 'datasets/scatac/index.html', 'models/index.html', 'metrics/index.html', 'robots.txt', 'sitemap.xml']) {
  if (!fs.existsSync(path.join(out, page))) fail(`missing page ${page}`);
}
const holds = { scRNA: ['datasets', 47], scATAC: ['datasets', 44], models: ['models', 29], metrics: ['evaluators', 3] };
for (const [name, [key, count]] of Object.entries(holds)) {
  const rows = JSON.parse(read(`data/${name}.json`))[key];
  if (!Array.isArray(rows) || rows.length !== count) fail(`data/${name}.json holds ${rows?.length ?? 0} ${key}, the pages say ${count}`);
  const studies = (rows ?? []).map((row) => row.accession).filter(Boolean);
  if (new Set(studies).size !== studies.length) fail(`data/${name}.json lists a study twice`);
}
for (const [page, address] of [['index.html', ''], ['datasets/index.html', 'datasets/'], ['datasets/scrna/index.html', 'datasets/scrna/'], ['datasets/scatac/index.html', 'datasets/scatac/'], ['models/index.html', 'models/'], ['metrics/index.html', 'metrics/']]) {
  if (!read(page).includes(`<link rel="canonical" href="https://peterponyu.github.io${base}${address}">`)) fail(`${page} has no canonical address`);
}
let links = 0;
for (const file of fs.readdirSync(out, { recursive: true }).filter((f) => f.endsWith('.html'))) {
  for (const [, url] of read(file).matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    if (/^(https?:)?\/\/(localhost|127\.|\[::1\])/.test(url)) fail(`${file} points to a local address: ${url}`);
    if (!url.startsWith(base)) continue;
    const target = path.join(out, decodeURIComponent(url.slice(base.length).split(/[?#]/)[0]));
    links += 1;
    if (![target, path.join(target, 'index.html')].some((p) => fs.existsSync(p) && fs.statSync(p).isFile())) fail(`${file} links to ${url}, which does not exist`);
  }
}
if (!process.exitCode) console.log(`Portal is complete: ${links} internal links resolve.`);
