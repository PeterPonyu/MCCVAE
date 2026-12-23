/* One light/dark choice for all public sites: they share one address, so they share this key. Put this file first in <head>.
   Any element with data-theme-toggle switches it. Without a choice the page follows the system. */
(() => {
  const key = 'zf-theme', root = document.documentElement, saved = () => { try { return localStorage.getItem(key); } catch { return null; } };
  const set = (t) => { if (t) root.dataset.theme = t; else delete root.dataset.theme; };
  set(saved());
  const dark = () => (root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
  addEventListener('click', (e) => {
    const b = e.target.closest?.('[data-theme-toggle]'); if (!b) return;
    const t = dark() ? 'light' : 'dark'; set(t); try { localStorage.setItem(key, t); } catch { /* private window */ }
    b.setAttribute('aria-pressed', String(t === 'dark')); dispatchEvent(new CustomEvent('zf-theme', { detail: t }));
  });
  addEventListener('storage', (e) => { if (e.key === key) set(e.newValue); });
})();
