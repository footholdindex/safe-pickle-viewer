'use strict';
// Serves the viewer UI in an ordinary browser, backed by the real host logic.
// Usage: node test/harness/server.js <file.pkl> [--port 8123]

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { createHost } = require('../../src/host');
const { openFileReader } = require('../../src/fileio');
const { buildHtml, makeNonce } = require('../../src/html');

const MEDIA = path.join(__dirname, '..', '..', 'media');

async function start(file, port = 0) {
  const reader = await openFileReader(file);
  const host = createHost({ read: reader.read, size: reader.size, name: path.basename(file) });
  const mock = fs.readFileSync(path.join(__dirname, 'mock.js'), 'utf8');
  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    if (req.method === 'GET' && (url === '/' || url === '/index.html')) {
      const html = buildHtml({ cspSource: "'self'", nonce: makeNonce(), cssUri: '/media/main.css', jsUri: '/media/main.js', preludeScript: mock, connectSrc: "'self'" });
      // buildHtml puts the nonce into the CSP and the script tags; the mock script is inlined with it.
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(html);
    } else if (req.method === 'GET' && (url === '/media/main.js' || url === '/media/main.css')) {
      res.writeHead(200, { 'Content-Type': url.endsWith('.js') ? 'text/javascript' : 'text/css', 'Cache-Control': 'no-store' });
      fs.createReadStream(path.join(MEDIA, path.basename(url))).pipe(res);
    } else if (req.method === 'POST' && url === '/rpc') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', async () => {
        res.writeHead(200, { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-store' });
        try {
          const msg = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          await host.handle(msg, (m) => res.write(JSON.stringify(m) + '\n'));
        } catch (e) {
          res.write(JSON.stringify({ type: 'error', message: String(e.message || e) }) + '\n');
        }
        res.end();
      });
    } else {
      res.writeHead(404); res.end('not found');
    }
  });
  await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve));
  return { server, url: `http://127.0.0.1:${server.address().port}/`, close: () => { host.dispose(); reader.close(); server.close(); } };
}

if (require.main === module && !process.env.NODE_TEST_CONTEXT) { // not when collected by `node --test`
  const args = process.argv.slice(2);
  const pi = args.indexOf('--port');
  const port = pi >= 0 ? Number(args.splice(pi, 2)[1]) : 0;
  if (!args[0]) { console.error('usage: node test/harness/server.js <file.pkl> [--port N]'); process.exit(2); }
  start(path.resolve(args[0]), port).then((s) => console.log('Serving ' + s.url + ' (Ctrl+C to stop)'), (e) => { console.error(e.message); process.exit(1); });
}

module.exports = { start };
