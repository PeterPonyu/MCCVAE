#!/usr/bin/env node
// Writes the web pages of MCCVAE to out/. No dependencies: node site/build.mjs
// Records: site/data/*.json. Pages: site/pages/*.mjs. Everything in site/static/ is copied as it is.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { start } from './pages/start.mjs';
import { datasets } from './pages/datasets.mjs';
import { models } from './pages/models.mjs';
import { metrics } from './pages/metrics.mjs';
import { missing } from './pages/missing.mjs';

const site = path.dirname(fileURLToPath(import.meta.url)), out = path.resolve(process.argv[2] ?? path.join(site, '..', 'out'));
const origin = 'https://peterponyu.github.io', base = process.env.BASE_PATH ?? '/MCCVAE/';
const read = (name) => JSON.parse(fs.readFileSync(path.join(site, 'data', `${name}.json`), 'utf8'));
const data = { rna: read('scRNA').datasets, atac: read('scATAC').datasets, models: read('models'), metrics: read('metrics') };

const nav = [['datasets/', 'data', 'Data sets'], ['models/', 'methods', 'Models'], ['metrics/', 'metrics', 'Metrics'], ['#install', 'code', '<span>Install<span class="rest"> and cite</span></span>']];
const page = ({ at, title, description, kind, main, scripts = [] }) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${title}</title>
<script src="${base}assets/theme.js"></script>
<meta name="description" content="${description}">
${at === null ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${origin}${base}${at}">`}
<link rel="icon" href="${base}favicon.svg" type="image/svg+xml">
<link rel="alternate icon" href="${base}favicon.ico">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0d1116" media="(prefers-color-scheme: dark)">
<meta property="og:type" content="website">
<meta property="og:site_name" content="MCCVAE">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:url" content="${origin}${base}${at ?? ''}">
<meta property="og:image" content="${origin}${base}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A map of made-up cells: three groups joined by bridges and one island apart">
<meta name="twitter:card" content="summary_large_image">
<link rel="preload" href="${base}assets/fonts/atkinson-hyperlegible-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="${base}assets/fonts/atkinson-hyperlegible-latin-700-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${base}assets/family.css">
<link rel="stylesheet" href="${base}assets/site.css">
</head>
<body class="f-page">
<a class="f-skip" href="#main">Skip to the content</a>
<header class="f-head"><div class="f-wrap">
<a class="f-brand" href="${base}"${at === '' ? ' aria-current="page"' : ''}><img src="${base}favicon.svg" alt="">MCCVAE</a>
<nav class="f-nav" aria-label="Site">${nav.map(([to, k, name]) => `<a href="${base}${to}" data-kind="${k}"${at !== null && to.endsWith('/') && at.startsWith(to) ? ' aria-current="page"' : ''}>${name}</a>`).join('')}</nav>
<button class="f-theme" type="button" data-theme-toggle aria-label="Light or dark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor"/></svg></button>
</div></header>
<main id="main" data-kind="${kind}">
${main}
</main>
<footer class="f-foot"><div class="f-wrap"><a href="${origin}/">Zeyu Fu</a><a href="https://github.com/PeterPonyu/MCCVAE">Code on GitHub</a><a href="https://doi.org/10.5281/zenodo.24268694">doi:10.5281/zenodo.24268694</a><a href="https://github.com/PeterPonyu/MCCVAE/blob/main/LICENSE">MIT licence</a><a href="${base}earlier/">Earlier version of this site</a></div></footer>
${scripts.map((s) => `<script src="${s.startsWith('/') ? s : `${base}assets/${s}`}" defer></script>\n`).join('')}<script src="/assets/chain/chain.js" defer></script>
</body>
</html>
`;

const write = (name, text) => { const to = path.join(out, name); fs.mkdirSync(path.dirname(to), { recursive: true }); fs.writeFileSync(to, text); };
const pages = [start, ...datasets, models, metrics, missing].map((p) => p({ ...data, base }));
fs.rmSync(out, { recursive: true, force: true });
fs.cpSync(path.join(site, 'static'), out, { recursive: true });
fs.cpSync(path.join(site, 'data'), path.join(out, 'data'), { recursive: true });
for (const p of pages) write(p.at === null ? '404.html' : `${p.at}index.html`, page(p));
// An address of the former build that nothing links to: it leads to the start page.
write('200.html', `<!doctype html><html lang="en"><meta charset="utf-8"><title>MCCVAE</title><meta name="robots" content="noindex"><meta http-equiv="refresh" content="0;url=${base}"><a href="${base}">MCCVAE</a></html>\n`);
write('sitemap.xml', `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${pages.filter((p) => p.at !== null).map((p) => `  <url><loc>${origin}${base}${p.at}</loc></url>`).join('\n')}\n</urlset>\n`);
console.log(`${pages.length} pages in ${path.relative(process.cwd(), out) || out}: ${data.rna.length + data.atac.length} studies, ${data.models.models.length} models`);
