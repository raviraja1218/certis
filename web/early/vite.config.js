import { defineConfig } from 'vite';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const here = import.meta.dirname;

// Only for the speed check on this computer: ?check sends its result here. The published site has no server.
function saveCheck(server) {
  server.middlewares.use('/save-check', (req, res) => {
    let body = '';
    req.on('data', (part) => { body += part; });
    req.on('end', () => {
      const report = JSON.parse(body);
      const name = { Chrome: 'chrome', Safari: 'safari' }[report.browser] ?? 'other';
      const kind = report.kind === 'charts' ? 'charts_' : '';
      writeFileSync(resolve(here, `check_${kind}${name}.json`), JSON.stringify(report, null, 1));
      // Every measurement stays in the log, also the failed ones.
      appendFileSync(resolve(here, 'check_log.jsonl'), `${JSON.stringify({ when: new Date().toISOString(), ...report })}\n`);
      res.end('saved');
    });
  });
}

// Every {{name}} in index.html is replaced by a number from results.json, made by export/early_results.py.
const numbers = {
  name: 'numbers',
  transformIndexHtml: {
    order: 'pre',
    handler(html) {
      const { text } = JSON.parse(readFileSync(resolve(here, 'results.json'), 'utf8'));
      return html.replace(/\{\{(\w+)\}\}/g, (all, name) => {
        if (!(name in text)) throw new Error(`No result with the name ${name}`);
        return text[name];
      });
    },
  },
};

export default defineConfig({
  base: './',
  build: { chunkSizeWarningLimit: 800 },
  plugins: [numbers, { name: 'save-check', configureServer: saveCheck, configurePreviewServer: saveCheck }],
});
