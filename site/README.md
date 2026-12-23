# The web pages of MCCVAE

`node site/build.mjs` writes https://peterponyu.github.io/MCCVAE/ to `out/`. It needs Node 18.17 or newer and nothing else.
`node scripts/check_portal.mjs` then checks that every record and every internal link is there. The workflow `pages.yml` does both and publishes the result.

- `data/`: the studies, models and metrics. Change a record here; the pages also offer these files under `/MCCVAE/data/`.
  GSE165784 is a study of human tissue; its species, listed as mouse before, was corrected on 23 December 2026 after the GEO record.
- `pages/`: one file per page. `sketches.mjs` draws the low and high value of each metric.
- `static/`: copied as it is. `assets/family.css`, `theme.js` and `fonts/` are shared with the other single-cell sites; `assets/site.css` holds what only this site needs.
- `static/assets/train.js`: the small copy of the model that trains on the start page; `map.js` draws it.

To look at the pages, serve them under `/MCCVAE/`: `BASE_PATH=/ node site/build.mjs && python3 -m http.server -d out`
