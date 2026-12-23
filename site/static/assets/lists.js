/* Search, filters and order of the lists of studies and models. Without this script the complete lists are on the page. */
(() => {
  const $ = (s) => document.querySelector(s), list = $('#list'), q = $('#q'), found = $('#found'), plate = $('well-plate'); if (!list) return;
  const table = list.tagName === 'TABLE', items = [...list.querySelectorAll(table ? 'tbody tr' : '.model')], word = table ? ['study', 'studies'] : ['model', 'models'];
  const plain = (s) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, ''), text = new Map(items.map((i) => [i, plain(i.textContent)]));
  const species = $('#species'), group = $('#group'), order = $('#order'), tabs = [...document.querySelectorAll('.f-seg a')], home = tabs.map((a) => a.getAttribute('href'));
  const show = () => {
    const words = plain(q.value).split(/\s+/).filter(Boolean); let n = 0;
    for (const i of items) { const ok = words.every((w) => text.get(i).includes(w)) && (!species?.value || i.dataset.species === species.value) && (!group?.value || i.parentElement.id === group.value); i.hidden = !ok; n += ok; }
    list.querySelectorAll('.group').forEach((s) => { s.hidden = !s.querySelector('.model:not([hidden])'); });
    found.textContent = n === items.length ? `${n} ${word[1]}` : n ? `${n} of ${items.length} ${word[1]}` : `No ${word[0]} fits. Try fewer words.`;
    const all = n === items.length; if (plate?.show) plate.show(all ? undefined : items.filter((i) => !i.hidden).map((i) => i.id));
    tabs.forEach((a, k) => { a.href = home[k] + (q.value.trim() ? `?q=${encodeURIComponent(q.value.trim())}` : ''); });
  };
  const value = (tr, key) => key === 'id' ? +tr.id.replace(/\D/g, '') : plain(tr.querySelector({ title: 'summary', source: '.is-source', species: '.is-species', assay: '.is-assay' }[key]).textContent);
  const sort = (key, down) => {
    const rows = key ? [...items].sort((a, b) => { const x = value(a, key), y = value(b, key); return (x < y ? -1 : x > y ? 1 : 0) * (down ? -1 : 1); }) : items; list.tBodies[0].append(...rows);
    list.querySelectorAll('[data-sort]').forEach((b) => b.parentElement.setAttribute('aria-sort', b.dataset.sort === key ? down ? 'descending' : 'ascending' : 'none')); if (order) order.value = key;
  };
  [q, species, group].forEach((e) => e?.addEventListener('input', show));
  list.querySelectorAll('[data-sort]').forEach((b) => b.addEventListener('click', () => sort(b.dataset.sort, b.parentElement.getAttribute('aria-sort') === 'ascending')));
  order?.addEventListener('input', () => sort(order.value));
  const open = () => { const i = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))), d = i?.querySelector?.('details'); if (d && table) d.open = true; };
  addEventListener('hashchange', open); open();
  plate?.addEventListener('well', (e) => { const p = $('#to-row'), id = e.detail.accession, here = document.getElementById(id); p.hidden = !here; p.innerHTML = here ? `<a class="f-link" href="#${id}">Go to ${id} in the table</a>` : ''; });
  const asked = new URLSearchParams(location.search).get('q'); if (asked) { q.value = asked; show(); }
})();
