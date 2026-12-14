'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createHost, callText } = require('../src/host');
const { bufferReader, openFileReader } = require('../src/fileio');
const { looksLikeText } = require('../src/textdetect');

const FIX = path.join(__dirname, 'fixtures');
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'expected.json'), 'utf8'));

async function openBuf(buf, name = 'x.pkl', extra = {}) {
  const rd = bufferReader(buf);
  const host = createHost({ read: rd.read, size: rd.size, name, ...extra });
  const call = async (msg) => { const out = []; await host.handle(msg, (m) => out.push(m)); return out; };
  const [meta] = await call({ type: 'init' });
  return { host, call, meta };
}
const openFix = (n, extra) => openBuf(fs.readFileSync(path.join(FIX, n)), n, extra);
const byName = (meta, nm) => { const e = meta.entries.find((x) => x.name === nm); assert.ok(e, `entry ${nm} in ${meta.entries.map((x) => x.name).join(' | ')}`); return e; };
async function slice(h, id, req = {}) {
  const [o] = await h.call({ type: 'open', entry: id });
  assert.ok(!o.array.error, o.array.error);
  const n = o.array.shape;
  const [s] = await h.call({ type: 'slice', id: 1, req: { rowStart: 0, rowCount: n[0], colStart: 0, colCount: n.length > 1 ? n[1] : 1, ...req } });
  assert.equal(s.type, 'slice', JSON.stringify(s));
  return { info: o.array, w: s };
}
const norm = (v) => (typeof v === 'number' ? String(v) : String(v));

test('numpy_p4: meta, entries and values straight from the file', async () => {
  const h = await openFix('numpy_p4.pkl');
  const m = h.meta;
  assert.equal(m.kind, 'pickle');
  assert.equal(m.protocol, 4);
  assert.equal(m.calls.length, 0);
  assert.ok(m.imports.length > 0 && m.imports.every((i) => i.risk === 'known'));
  assert.deepEqual(m.entries.map((e) => e.name), ["obj['f8']", "obj['i4F']", "obj['b']", "obj['U5']", "obj['O']", "obj['be']"]);
  assert.equal(m.root.label, 'dict, 7 keys');
  assert.equal(m.rootPage.children.find((c) => c.key === "'f8'").label, 'ndarray float64 (2, 3)');
  assert.equal(m.rootPage.children.find((c) => c.key === "'scalar'").label, 'numpy float64 scalar');
  assert.equal(m.rootPage.children.find((c) => c.key === "'f8'").entry, byName(m, "obj['f8']").entry);

  let r = await slice(h, byName(m, "obj['f8']").entry);
  assert.deepEqual(r.w.values, [[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]]);
  assert.equal(r.info.fortranOrder, false);
  r = await slice(h, byName(m, "obj['i4F']").entry);
  assert.equal(r.info.fortranOrder, true);
  assert.deepEqual(r.w.values, [[-5, -4, -3, -2], [-1, 0, 1, 2], [3, 4, 5, 6]]);
  r = await slice(h, byName(m, "obj['be']").entry);
  assert.deepEqual(r.w.values.map((x) => x[0]), [0, 1, 2]);
  r = await slice(h, byName(m, "obj['U5']").entry, { rowCount: 3 });
  assert.deepEqual(r.w.values.map((x) => x[0]), ['ab', 'cdefg', 'éè']);
  r = await slice(h, byName(m, "obj['b']").entry, { rowCount: 4 });
  assert.deepEqual(r.w.values.map((x) => x[0]), [true, false, true, true]);
  // object array: served from parsed nodes, no heatmap or statistics
  r = await slice(h, byName(m, "obj['O']").entry, { rowCount: 4 });
  assert.deepEqual(r.w.values.map((x) => x[0]), ['x', 'None', '3', '(1, 2)']);
  assert.equal(r.info.inMemory, true);
  assert.equal(r.info.numeric, false);
  const hm = await h.call({ type: 'heatmap', id: 2, req: {} });
  assert.equal(hm[0].type, 'error');
  const st = await h.call({ type: 'stats', id: 3 });
  assert.equal(st[0].type, 'error');
  // statistics and heatmap work unchanged on a binary array
  await h.call({ type: 'open', entry: byName(m, "obj['f8']").entry });
  const stats = await h.call({ type: 'stats', id: 4 });
  const sm = stats.find((x) => x.type === 'stats');
  assert.equal(sm.stats.count, 6);
  assert.equal(sm.stats.min, 0.5);
  assert.equal(sm.stats.max, 5.5);
  const heat = await h.call({ type: 'heatmap', id: 5, req: {} });
  assert.equal(heat[0].type, 'heatmap');
  assert.deepEqual(heat[0].data, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
  // copy
  const cp = await h.call({ type: 'copy', id: 6, format: 'tsv', req: { rowStart: 0, rowCount: 2, colStart: 1, colCount: 2 } });
  assert.equal(cp[0].text, '1.5\t2.5\n4.5\t5.5');
  const cpy = await h.call({ type: 'copy', id: 7, format: 'python', req: { rowStart: 0, rowCount: 1, colStart: 0, colCount: 3 } });
  assert.equal(cpy[0].text, '[[0.5, 1.5, 2.5]]');
});

test('basic_p0: no arrays, a lazy tree with 200 children per page', async () => {
  const h = await openFix('basic_p0.pkl');
  const m = h.meta;
  assert.equal(m.protocol, 0);
  assert.equal(m.entries.length, 0);
  assert.equal(m.array, null);
  assert.equal(m.calls.length, 0);
  assert.ok(m.imports.length > 0);
  assert.equal(m.rootPage.children.find((c) => c.key === "'nested'").label, 'dict, 3 keys');
  assert.equal(m.rootPage.children.find((c) => c.key === "'ints'").label, 'list, 11 items');
  const nested = m.rootPage.children.find((c) => c.key === "'nested'");
  const [n] = await h.call({ type: 'node', id: 1, node: nested.node });
  assert.equal(n.type, 'node');
  assert.deepEqual(n.children.map((c) => c.key), ["'a'", "'b'", "'e'"]);
  assert.equal(n.children[0].label, 'list, 3 items');
  assert.equal(n.more, 0);
});

test('a list of 450 items is sent 200 at a time', async () => {
  const body = Buffer.concat([Buffer.from([0x80, 2, 0x5d, 0x28]), Buffer.from(Array.from({ length: 450 }, (_, i) => [0x4b, i % 256]).flat()), Buffer.from([0x65, 0x2e])]);
  const h = await openBuf(body);
  assert.equal(h.meta.root.label, 'list, 450 items');
  assert.equal(h.meta.rootPage.children.length, 200);
  assert.equal(h.meta.rootPage.more, 250);
  const [p2] = await h.call({ type: 'node', id: 1, node: h.meta.root.node, start: 200 });
  assert.equal(p2.children.length, 200);
  assert.equal(p2.more, 50);
  assert.equal(p2.children[0].key, '[200]');
  const [bad] = await h.call({ type: 'node', id: 2, node: 99999 });
  assert.equal(bad.type, 'error');
});

test('DataFrame with a RangeIndex: one entry per block, values equal pandas', async () => {
  const h = await openFix('df_range_p4.pkl');
  const m = h.meta;
  assert.deepEqual(m.entries.map((e) => e.name), ["obj['a']", "obj['b']", "obj['c']"]);
  const exp = expected.frames.df_range;
  for (let c = 0; c < 3; c++) {
    const { info, w } = await slice(h, byName(m, `obj['${exp.columns[c]}']`).entry);
    assert.deepEqual(info.shape, [3, 1]);
    assert.deepEqual(w.values.map((r) => norm(r[0])), exp.rows.map((r) => norm(r[c])));
  }
  assert.equal(m.root.label, 'DataFrame 3 rows x 3 columns');
});

test('DataFrame in one binary block: the block transposed, with column names and index values', async () => {
  const h = await openFix('df_float_p4.pkl');
  const m = h.meta;
  assert.equal(m.entries.length, 1);
  assert.equal(m.entries[0].name, 'obj');
  assert.deepEqual(m.entries[0].shape, [4, 3]);
  const { info, w } = await slice(h, m.entries[0].entry);
  const exp = expected.frames.df_float;
  assert.deepEqual(info.colLabels, exp.columns);
  assert.deepEqual(info.rowLabels, exp.index);
  assert.deepEqual(w.values, exp.rows);
  // a window in the middle
  const mid = await h.call({ type: 'slice', id: 9, req: { rowStart: 2, rowCount: 2, colStart: 1, colCount: 2 } });
  assert.deepEqual(mid[0].values, exp.rows.slice(2, 4).map((r) => r.slice(1, 3)));
  assert.equal(info.numeric, true);
});

test('DataFrame with string index (protocol 5)', async () => {
  const h = await openFix('df_strindex_p5.pkl');
  const m = h.meta;
  assert.deepEqual(m.entries.map((e) => e.name), ["obj['v']", "obj['w']"]); // an integer block and a float block
  const exp = expected.frames.df_strindex;
  for (const [i, c] of ['v', 'w'].entries()) {
    const { info, w } = await slice(h, byName(m, `obj['${c}']`).entry);
    assert.deepEqual(info.rowLabels, ['r1', 'r2', 'r3']);
    assert.deepEqual(info.colLabels, [c]);
    assert.deepEqual(w.values.map((r) => Number(r[0])), exp.rows.map((r) => Number(r[i])));
  }
});

test('mixed DataFrame: block entries, column entries and object columns return strings', async () => {
  const h = await openFix('df_mixed_p4.pkl');
  const m = h.meta;
  const names = m.entries.map((e) => e.name);
  assert.ok(names.includes("obj[['a', 'b']]"), names.join(' | '));
  assert.ok(names.includes("obj[['c', 'd']]"));
  assert.ok(names.includes("obj[['e', 'f']]"));
  for (const c of ['a', 'b', 'c', 'd', 'e', 'f']) assert.ok(names.includes(`obj['${c}']`), c);
  const exp = expected.frames.df_mixed;
  const cols = exp.columns;
  for (const [nm, group] of [["obj[['a', 'b']]", ['a', 'b']], ["obj[['c', 'd']]", ['c', 'd']], ["obj[['e', 'f']]", ['e', 'f']]]) {
    const { info, w } = await slice(h, byName(m, nm).entry);
    assert.deepEqual(info.colLabels, group);
    assert.deepEqual(w.values.map((r) => r.map(norm)), exp.rows.map((r) => group.map((g) => norm(r[cols.indexOf(g)]))), nm);
  }
  const obj = await slice(h, byName(m, "obj['e']").entry);
  assert.equal(obj.info.inMemory, true);
  assert.deepEqual(obj.w.values.map((r) => r[0]), ['p', 'q', 'r']);
  const col = await slice(h, byName(m, "obj['d']").entry);
  assert.deepEqual(col.info.shape, [3]);
  assert.deepEqual(col.w.values.map((r) => r[0]), [9, 8, 7]);
  await h.call({ type: 'open', entry: byName(m, "obj['e']").entry });
  const copy = await h.call({ type: 'copy', id: 3, format: 'python', req: { rowStart: 0, rowCount: 3, colStart: 0, colCount: 1 } });
  assert.equal(copy[0].text, "['p', 'q', 'r']");
});

test('all-string DataFrame: one in-memory block, strings without quotes', async () => {
  const h = await openFix('df_str_p4.pkl');
  const m = h.meta;
  assert.equal(m.entries.length, 3, 'the table and one entry per column');
  const { info, w } = await slice(h, m.entries[0].entry);
  assert.deepEqual(w.values, expected.frames.df_str.rows);
  assert.equal(info.statsPerColumn, true);
  const col = await slice(h, m.entries[2].entry);
  assert.deepEqual(col.w.values.map((r) => r[0]), expected.frames.df_str.rows.map((r) => r[1]));
  await slice(h, m.entries[0].entry); // back to the table for the copy checks
  assert.deepEqual(info.colLabels, ['s1', 's2']);
  const tsv = await h.call({ type: 'copy', id: 4, format: 'tsv', req: { rowStart: 0, rowCount: 2, colStart: 0, colCount: 2 } });
  assert.equal(tsv[0].text, 'aa\tdd\nbb\tee');
  const py = await h.call({ type: 'copy', id: 5, format: 'python', req: { rowStart: 0, rowCount: 1, colStart: 0, colCount: 2 } });
  assert.equal(py[0].text, "[['aa', 'dd']]");
});

test('Series: a 1-d entry with its index as row labels', async () => {
  const h = await openFix('series_p4.pkl');
  const m = h.meta;
  assert.equal(m.entries.length, 1);
  assert.equal(m.entries[0].kind, 'series');
  const { info, w } = await slice(h, m.entries[0].entry, { rowCount: 4 });
  assert.deepEqual(w.values.map((r) => r[0]), expected.frames.series.rows.map((r) => r[0]));
  assert.equal(info.valueLabel, 'vals');
  assert.equal(info.rowLabels, undefined); // a RangeIndex from 0 is just the row numbers
  assert.equal(m.root.label, "Series 'vals', 4 rows float64");
});

test('2-d object array reads in C order', async () => {
  const h = await openFix('obj2d_p4.pkl');
  const m = h.meta;
  const { w, info } = await slice(h, byName(m, "obj['grid']").entry);
  assert.deepEqual(info.shape, [2, 3]);
  assert.deepEqual(w.values, expected.frames.obj2d.rows);
});

test('evil pickle: the call is reported in plain words and nothing is run', async () => {
  for (const f of ['evil_p4.pkl', 'evil_p2.pkl', 'evil_p0.pkl']) {
    const h = await openFix(f);
    const m = h.meta;
    assert.equal(m.calls.length, 1, f);
    assert.equal(m.calls[0].text, "os.system('echo pwned')".replace(/^os/, m.calls[0].module));
    assert.match(m.calls[0].text, /^(os|posix|nt)\.system\('echo pwned'\)$/);
    assert.ok(m.imports.some((i) => i.name === 'system' && i.risk === 'danger'));
    assert.equal(m.entries.length, 0);
    assert.equal(m.array, null);
  }
  const h = await openFix('evil_p4.pkl');
  assert.equal(h.meta.calls[0].module, 'os');
  assert.equal(h.meta.calls[0].text, "os.system('echo pwned')");
  const x = h.meta.rootPage.children[0];
  assert.match(x.label, /dangerous/);
  assert.equal(callText({ module: 'a', name: 'f', argsPreview: "(1, 'x')" }), "a.f(1, 'x')");
  assert.equal(callText({ module: 'a', name: 'f', argsPreview: '()' }), 'a.f()');
});

test('protocol 5 out-of-band buffer: the entry is listed as not readable, no crash', async () => {
  const h = await openFix('oob_p5.pkl');
  assert.equal(h.meta.entries.length, 1);
  assert.match(h.meta.entries[0].error, /outside the pickle/);
  assert.match(h.meta.array.error, /outside the pickle/);
});

test('bytes after STOP and concatenated pickles: the first is shown with a plain note', async () => {
  const h = await openFix('concat.pkl');
  assert.equal(h.meta.kind, 'pickle');
  assert.ok(h.meta.notes.some((n) => /continues after the pickle ends/.test(n)));
  const t = Buffer.concat([fs.readFileSync(path.join(FIX, 'numpy_p4.pkl')), Buffer.from('extra data after STOP')]);
  const h2 = await openBuf(t);
  assert.equal(h2.meta.entries.length, 6);
  assert.ok(h2.meta.notes.some((n) => /joblib/.test(n)));
});

test('broken files: an error with its offset; text files are handed to the text editor', async () => {
  for (const f of ['truncated.pkl', 'garbage.pkl']) {
    const h = await openFix(f);
    assert.equal(h.meta.kind, 'unknown');
    assert.match(h.meta.fatal, /not a readable pickle/);
    assert.equal(typeof h.meta.errorOffset, 'number');
    assert.ok(!h.meta.openAsText, f);
  }
  const pkl = Buffer.from('amends "package://pkg.pkl-lang.org/pkl-pantry/pkl.csv@1.0.0#/csv.pkl"\n\nname = "héllo"\nport = 8080\n');
  const h = await openBuf(pkl, 'config.pkl');
  assert.equal(h.meta.openAsText, true);
  assert.equal(h.meta.kind, 'unknown');
  const h2 = await openBuf(Buffer.alloc(0), 'empty.pkl');
  assert.equal(h2.meta.openAsText, true);
  const h3 = await openBuf(Buffer.from('((((((((((('), 'x.pkl');
  assert.ok(h3.meta.fatal);
});

test('maxOps stops a runaway file without a crash', async () => {
  const h = await openBuf(Buffer.from('\x80\x02'.repeat(50000), 'latin1'), 'many.pkl', { maxOps: 1000 });
  assert.equal(h.meta.kind, 'unknown');
  assert.match(h.meta.fatal, /more than 1000/);
});

test('text detector', () => {
  assert.equal(looksLikeText(Buffer.from('a = 1\nb = "ü"\n')), true);
  assert.equal(looksLikeText(Buffer.alloc(0)), true);
  assert.equal(looksLikeText(Buffer.from([0x80, 0x04, 0x95, 0, 0])), false);
  assert.equal(looksLikeText(Buffer.from('abc\0def')), false);
  assert.equal(looksLikeText(Buffer.from([0xff, 0xfe, 0x41])), false);
  const cut = Buffer.from('abü').subarray(0, 3); // 'ab' + first byte of a 2-byte character
  assert.equal(looksLikeText(cut, true), true, 'a character cut by the 64 KB probe is fine');
  assert.equal(looksLikeText(cut, false), false, 'but not at the real end of a file');
  for (const f of ['basic_p4.pkl', 'numpy_p4.pkl', 'df_range_p4.pkl', 'evil_p4.pkl', 'garbage.pkl']) {
    assert.equal(looksLikeText(fs.readFileSync(path.join(FIX, f))), false, f);
  }
});

test('a 30 MB array: opening and showing a window reads under 2 MB of the file', async () => {
  const tmp = path.join(os.tmpdir(), `pickleviewer-big-${process.pid}.pkl`);
  const n = 3000 * 2500 * 4;
  const i32 = (v) => { const b = Buffer.alloc(4); b.writeInt32LE(v); return b; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b; };
  const s = (x) => Buffer.concat([Buffer.from([0x8c, x.length]), Buffer.from(x), Buffer.from([0x94])]);
  const G = (m, nm) => Buffer.concat([s(m), s(nm), Buffer.from([0x93, 0x94])]);
  const head = Buffer.concat([
    Buffer.from([0x80, 4]),
    G('numpy._core.multiarray', '_reconstruct'), G('numpy', 'ndarray'),
    Buffer.from([0x4b, 0, 0x85, 0x94, 0x43, 1, 0x62, 0x94, 0x87, 0x94, 0x52, 0x94]),
    Buffer.from([0x28, 0x4b, 1, 0x4a]), i32(3000), Buffer.from([0x4a]), i32(2500), Buffer.from([0x86, 0x94]),
    G('numpy', 'dtype'), s('f4'), Buffer.from([0x89, 0x88, 0x87, 0x94, 0x52, 0x94]),
    Buffer.from([0x28, 0x4b, 3]), s('<'), Buffer.from([0x4e, 0x4e, 0x4e, 0x4a]), i32(-1), Buffer.from([0x4a]), i32(-1),
    Buffer.from([0x4b, 0, 0x74, 0x94, 0x62]),
    Buffer.from([0x89, 0x8e]), u64(n),
  ]);
  const tail = Buffer.from([0x94, 0x74, 0x94, 0x62, 0x2e]);
  const fh = await fs.promises.open(tmp, 'w');
  try {
    await fh.write(head);
    const z = Buffer.alloc(n / 30);
    for (let i = 0; i < 30; i++) { z.writeFloatLE(i + 0.25, 0); await fh.write(z); }
    await fh.write(tail);
    await fh.close();
    const rd = await openFileReader(tmp);
    let bytes = 0;
    const host = createHost({ read: async (o, l) => { const b = await rd.read(o, l); bytes += b.length; return b; }, size: rd.size, name: 'big.pkl' });
    const out = [];
    await host.handle({ type: 'init' }, (m) => out.push(m));
    const meta = out[0];
    assert.equal(meta.entries.length, 1);
    assert.deepEqual(meta.array.shape, [3000, 2500]);
    assert.equal(meta.array.autoStats, true);
    const sl = [];
    await host.handle({ type: 'slice', id: 1, req: { rowStart: 1500, rowCount: 20, colStart: 0, colCount: 5 } }, (m) => sl.push(m));
    assert.equal(sl[0].rows, 20);
    assert.ok(bytes < 2 * 1024 * 1024, `read ${bytes} bytes`);
    const first = await rd.read(head.length, 4);
    assert.equal(sl[0].values[0][0], new Float32Array(new Uint8Array(await rd.read(head.length + 1500 * 2500 * 4, 4)).buffer)[0]);
    assert.equal(first.readFloatLE(0), 0.25);
    host.dispose();
    await rd.close();
  } finally {
    await fs.promises.rm(tmp, { force: true });
  }
});
