'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { start } = require('./harness/server');

async function rpc(url, msg) {
  const res = await fetch(url + 'rpc', { method: 'POST', body: JSON.stringify(msg) });
  return (await res.text()).split('\n').filter(Boolean).map((l) => JSON.parse(l));
}

test('harness serves the page with a strict CSP and answers metadata + slice requests', async (t) => {
  const s = await start(path.join(__dirname, 'fixtures', 'df_float_p4.pkl'));
  t.after(() => s.close());
  const page = await (await fetch(s.url)).text();
  const csp = /Content-Security-Policy" content="([^"]+)"/.exec(page)[1];
  assert.match(csp, /default-src 'none'/);
  assert.match(csp, /script-src 'nonce-[A-Za-z0-9]+'/);
  assert.doesNotMatch(page, /\son[a-z]+=/i, 'no inline event handlers');
  assert.doesNotMatch(page, /https?:\/\/(?!127\.0\.0\.1)/, 'no remote resources');
  const [meta] = await rpc(s.url, { type: 'init' });
  assert.equal(meta.kind, 'pickle');
  assert.deepEqual(meta.array.shape, [4, 3]);
  const [sl] = await rpc(s.url, { type: 'slice', id: 1, req: { rowStart: 0, rowCount: 2, colStart: 0, colCount: 2 } });
  assert.deepEqual(sl.values, [[0, 0.5], [1.5, 2]]);
  const js = await (await fetch(s.url + 'media/main.js')).text();
  assert.ok(js.length > 1000);
});
