import { defineConfig } from 'vite';
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const out = resolve(import.meta.dirname, '../../results/phase1/tiny_chain');

export default defineConfig({
  publicDir: out,
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  plugins: [{
    name: 'save-result',
    configureServer(server) {
      server.middlewares.use('/save', (req, res) => {
        let body = '';
        req.on('data', (part) => { body += part; });
        req.on('end', () => {
          const report = JSON.parse(body);
          const name = { Chrome: 'chrome', Safari: 'safari' }[report.browser] ?? 'other';
          writeFileSync(resolve(out, `browser_${name}.json`), JSON.stringify(report, null, 1));
          res.end('saved');
        });
      });
    },
  }],
});
