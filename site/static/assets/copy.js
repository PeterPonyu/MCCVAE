/* The copy buttons next to commands and code. */
document.querySelectorAll('.copy-it').forEach((b) => b.addEventListener('click', async () => {
  const pre = b.parentElement.querySelector('pre'); let ok = true;
  try { await navigator.clipboard.writeText(pre.textContent); } catch { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); ok = document.execCommand?.('copy'); }
  b.textContent = ok ? 'Copied' : 'Selected'; setTimeout(() => { b.textContent = 'Copy'; }, 1600);
}));
