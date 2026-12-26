import { defineConfig } from 'vite';
import { appendFileSync, writeFileSync } from 'node:fs';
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

export default defineConfig({
  base: './',
  build: { chunkSizeWarningLimit: 800 },
  plugins: [{ name: 'save-check', configureServer: saveCheck, configurePreviewServer: saveCheck }],
});
