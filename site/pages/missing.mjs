export const missing = ({ base }) => ({
  at: null, kind: 'methods', title: 'Page not found, MCCVAE', description: 'The pages of the MCCVAE site.',
  main: `<div class="f-wrap"><div class="f-head-block"><h1>Page not found</h1>
<p class="f-lead">Pages of this site: <a href="${base}">the start page</a>, <a href="${base}datasets/">the 91 studies</a>, <a href="${base}models/">the 29 models</a> and <a href="${base}metrics/">the 16 metrics</a>.</p></div></div>`,
});
