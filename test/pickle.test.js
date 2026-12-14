'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { openFileReader, bufferReader } = require('../src/fileio');
const P = require('../src/pickle');
const { parsePickle, parseAll, walk, describeNumpy, describePandas, PickleError } = P;

const FIX = path.join(__dirname, 'fixtures');
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'expected.json'), 'utf8'));
const fbuf = (n) => fs.readFileSync(path.join(FIX, n));
const parseFix = (n, opts) => parsePickle(bufferReader(fbuf(n)), opts);

// Same canonical form that make_fixtures.py's enc() produces.
function fhex(x) { const b = Buffer.alloc(8); b.writeDoubleBE(x); return b.toString('hex'); }
function toPlain(n) {
  switch (n.kind) {
    case 'none': return { t: 'none' };
    case 'bool': return { t: 'bool', v: n.value };
    case 'int': return { t: 'int', v: n.big !== undefined ? n.big : String(n.value) };
    case 'float': return { t: 'float', v: fhex(n.value) };
    case 'str': assert.ok(!n.truncated); return { t: 'str', v: n.value };
    case 'bytes': return { t: 'bytes', hex: n.value.toString('hex') };
    case 'bytearray': return { t: 'bytearray', hex: n.value.toString('hex') };
    case 'list': return { t: 'list', v: n.items.map(toPlain) };
    case 'tuple': return { t: 'tuple', v: n.items.map(toPlain) };
    case 'set': return { t: 'set', v: n.items.map(toPlain) };
    case 'frozenset': return { t: 'frozenset', v: n.items.map(toPlain) };
    case 'dict': return { t: 'dict', v: n.entries.map(([k, v]) => [toPlain(k), toPlain(v)]) };
    case 'call': {
      const f = `${n.func.module}.${n.func.name}`;
      if (f === 'collections.OrderedDict') return { t: 'odict', v: (n.entries || []).map(([k, v]) => [toPlain(k), toPlain(v)]) };
      if (f === 'decimal.Decimal') return { t: 'decimal', v: n.args[0].value };
      if (f === 'datetime.datetime') return datetimePlain(n.args[0].value);
      throw new Error('unexpected call ' + f);
    }
    case 'newobj':
      assert.equal(`${n.cls.module}.${n.cls.name}`, 'datetime.datetime');
      return datetimePlain(n.args[0].value);
    default: throw new Error('cannot plain ' + n.kind);
  }
}
function datetimePlain(b) {
  const year = b[0] * 256 + b[1];
  const us = (b[7] << 16) | (b[8] << 8) | b[9];
  const p2 = (x) => String(x).padStart(2, '0');
  return { t: 'datetime', v: `${year}-${p2(b[2])}-${p2(b[3])}T${p2(b[4])}:${p2(b[5])}:${p2(b[6])}` + (us ? '.' + String(us).padStart(6, '0') : '') };
}
function canon(x) { // sort set members so ordering differences do not matter
  if (Array.isArray(x)) return x.map(canon);
  if (x && typeof x === 'object') {
    const o = {};
    for (const k of Object.keys(x)) o[k] = canon(x[k]);
    if ((o.t === 'set' || o.t === 'frozenset') && Array.isArray(o.v)) o.v.sort((a, b) => (JSON.stringify(a) < JSON.stringify(b) ? -1 : 1));
    return o;
  }
  return x;
}
function countingReader(reader) {
  const r = { size: reader.size, bytes: 0, reads: 0, close: reader.close };
  r.read = async (o, l) => { const b = await reader.read(o, l); r.bytes += b.length; r.reads++; return b; };
  return r;
}
const entry = (root, k) => root.entries.find(([key]) => key.value === k)[1];

test('every basic fixture parses to the values Python wrote, for every protocol', async () => {
  for (let p = 0; p <= 5; p++) {
    const r = await parseFix(`basic_p${p}.pkl`);
    assert.equal(r.protocol, p, `protocol ${p}`);
    assert.equal(r.end, fbuf(`basic_p${p}.pkl`).length);
    assert.deepEqual(canon(toPlain(r.root)), canon(expected.basic), `values at protocol ${p}`);
    assert.deepEqual(r.warnings, []);
  }
});

test('imports are classified and counted', async () => {
  const r = await parseFix('basic_p4.pkl');
  const by = Object.fromEntries(r.imports.map((i) => [`${i.module}.${i.name}`, i]));
  assert.equal(by['collections.OrderedDict'].risk, 'known');
  assert.equal(by['decimal.Decimal'].risk, 'known');
  assert.equal(by['datetime.datetime'].risk, 'known');
  assert.ok(by['collections.OrderedDict'].count >= 1);
  assert.deepEqual(r.calls, []);
  assert.equal(P.classifyRisk('os', 'system'), 'danger');
  assert.equal(P.classifyRisk('builtins', 'eval'), 'danger');
  assert.equal(P.classifyRisk('subprocess', 'Popen'), 'danger');
  assert.equal(P.classifyRisk('importlib.util', 'x'), 'danger');
  assert.equal(P.classifyRisk('numpy._core.multiarray', '_reconstruct'), 'known');
  assert.equal(P.classifyRisk('torch', 'FloatStorage'), 'known');
  assert.equal(P.classifyRisk('mylib', 'Thing'), 'unknown');
  assert.ok(P.DANGER.length > 10 && P.KNOWN.length > 10);
});

test('shared references are one object and a self-referencing list does not loop walk()', async () => {
  for (let p = 0; p <= 5; p++) {
    const r = await parseFix(`refs_p${p}.pkl`);
    const pair = entry(r.root, 'pair');
    assert.equal(pair.items[0], pair.items[1], `shared at protocol ${p}`);
    const selfref = entry(r.root, 'selfref');
    assert.equal(selfref.items[0], selfref, `cycle at protocol ${p}`);
    assert.equal(selfref.items.length, expected.refs.selfref_len);
    let count = 0;
    const seen = new Set();
    walk(r.root, (n) => { count++; assert.ok(!seen.has(n)); seen.add(n); });
    assert.ok(count > 5 && count < 100);
  }
});

test('a 200 KB bytes is recorded by offset and length, never read', async () => {
  for (let p = 3; p <= 5; p++) {
    const name = `bigbytes_p${p}.pkl`;
    const rd = countingReader(bufferReader(fbuf(name)));
    const r = await parsePickle(rd, { chunk: 4096 });
    const big = entry(r.root, 'big');
    assert.equal(big.kind, 'bytes');
    assert.equal(big.length, expected.big.length);
    assert.equal(big.value, undefined);
    assert.equal(big.preview, expected.big.head_hex);
    const file = fbuf(name);
    const payload = file.subarray(big.offset, big.offset + big.length);
    assert.equal(payload.length, 204800);
    assert.equal(payload[255], 255);
    assert.equal(payload.subarray(0, 64).toString('hex'), expected.big.head_hex);
    assert.ok(rd.bytes < 40000, `read ${rd.bytes} bytes of ${file.length}`);
    assert.equal(entry(r.root, 'tail').value, 7);
  }
});

test('long strings are truncated with a preview, offset and length', async () => {
  const body = Buffer.from('abcé'.repeat(5000), 'utf8');
  const hdr = Buffer.alloc(5); hdr[0] = 0x58; hdr.writeUInt32LE(body.length, 1); // BINUNICODE
  const file = Buffer.concat([Buffer.from([0x80, 2]), hdr, body, Buffer.from('.')]);
  const r = await parsePickle(bufferReader(file), { inlineLimit: 100 });
  assert.equal(r.root.truncated, true);
  assert.equal(r.root.length, body.length);
  assert.equal(file.subarray(r.root.offset, r.root.offset + 5).toString(), 'abcé');
  assert.ok(r.root.value.startsWith('abcéabc'));
  assert.ok(r.root.value.length <= 100);
});

function arrayBytes(desc, file) { // gets the array bytes the way a viewer would
  assert.ok(desc.data, 'has data');
  if (desc.data.value) return desc.data.value;
  return file.subarray(desc.data.offset, desc.data.offset + desc.data.length);
}
function toPlainLoose(x) {
  if (x && x.kind) return x.kind === 'tuple' ? { t: 'tuple', v: x.items.map(toPlainLoose) } : toPlain(x);
  return x;
}

test('describeNumpy: shape, dtype string, order and data location at every protocol', async () => {
  for (let p = 0; p <= 5; p++) {
    const file = fbuf(`numpy_p${p}.pkl`);
    const r = await parsePickle(bufferReader(file));
    for (const k of ['f8', 'i4F', 'b', 'U5', 'O', 'be']) {
      const d = describeNumpy(entry(r.root, k));
      const e = expected.numpy[k];
      assert.ok(d, `${k} at p${p}`);
      assert.deepEqual(d.shape, e.shape, `${k} shape p${p}`);
      assert.equal(d.descr, e.descr, `${k} descr p${p}`);
      assert.equal(d.fortran, e.fortran, `${k} order p${p}`);
      if (k === 'O') {
        assert.deepEqual(d.data.items.map(toPlainLoose), e.items);
      } else {
        assert.equal(arrayBytes(d, file).toString('hex'), e.raw_hex, `${k} bytes p${p}`);
        if (d.data.offset !== undefined) {
          assert.equal(file.subarray(d.data.offset, d.data.offset + d.data.length).toString('hex'), e.raw_hex);
        }
      }
    }
    const sc = describeNumpy(entry(r.root, 'scalar'));
    assert.equal(sc.scalar, true);
    assert.equal(sc.descr, expected.numpy.scalar.descr);
    assert.equal(sc.value.toString('hex'), expected.numpy.scalar.raw_hex);
    assert.equal(sc.value.readDoubleLE(0), 2.5);
  }
});

test('numeric values can be read straight from the file at the reported offset', async () => {
  const file = fbuf('numpy_p4.pkl');
  const r = await parsePickle(bufferReader(file));
  const f8 = describeNumpy(entry(r.root, 'f8'));
  assert.ok(f8.data.offset > 0);
  const b = arrayBytes(f8, file);
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((i) => b.readDoubleLE(i * 8)), [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
  const i4 = describeNumpy(entry(r.root, 'i4F'));
  assert.equal(i4.fortran, true);
  const ib = arrayBytes(i4, file);
  assert.deepEqual([0, 1, 2].map((i) => ib.readInt32LE(i * 4)), [-5, -1, 3]); // column 0 first
  assert.deepEqual(P.decodeValues(describeNumpy(entry(r.root, 'U5'))), ['ab', 'cdefg', 'éè']);
  assert.deepEqual(P.decodeValues(describeNumpy(entry(r.root, 'be'))), [0, 1, 2]);
});

test('describePandas: DataFrame with a RangeIndex', async () => {
  for (const p of [2, 4, 5]) {
    const r = await parsePickle(bufferReader(fbuf(`df_range_p${p}.pkl`)));
    const d = describePandas(r.root);
    const e = expected.pandas.df_range;
    assert.equal(d.kind, 'dataframe');
    assert.deepEqual(d.columns, e.columns);
    assert.deepEqual(d.index.range, e.index);
    assert.equal(d.blocks.length, e.blocks.length);
    const byLocs = (arr) => [...arr].sort((a, b) => a.locs[0] - b.locs[0]);
    const got = byLocs(d.blocks);
    const exp = byLocs(e.blocks);
    got.forEach((b, i) => {
      assert.deepEqual(b.locs, exp[i].locs);
      assert.deepEqual(b.numpy.shape, exp[i].shape);
      assert.equal(b.numpy.descr, exp[i].descr);
      assert.deepEqual(P.decodeValues(b.numpy), exp[i].values, `block ${i} values p${p}`);
    });
  }
});

test('describePandas: DataFrame with a string index, and a Series', async () => {
  for (const p of [2, 4, 5]) {
    let r = await parsePickle(bufferReader(fbuf(`df_strindex_p${p}.pkl`)));
    let d = describePandas(r.root);
    const e = expected.pandas.df_strindex;
    assert.deepEqual(d.columns, e.columns);
    assert.equal(d.index.range, undefined);
    assert.deepEqual(d.index.list, e.index_values);
    assert.deepEqual(d.blocks.map((b) => b.locs), e.blocks.map((b) => b.locs));

    r = await parsePickle(bufferReader(fbuf(`series_p${p}.pkl`)));
    d = describePandas(r.root);
    const s = expected.pandas.series;
    assert.equal(d.kind, 'series');
    assert.equal(d.name, s.name);
    assert.deepEqual(d.index.range, s.index);
    assert.deepEqual(d.numpy.shape, s.shape);
    assert.equal(d.numpy.descr, s.descr);
    assert.deepEqual(P.decodeValues(d.numpy), s.values);
  }
  assert.equal(describePandas({ kind: 'none' }), null);
});

test('protocol 5 out-of-band buffers become buffer nodes', async () => {
  const r = await parseFix('oob_p5.pkl');
  assert.equal(r.protocol, 5);
  const items = r.root.items;
  assert.equal(items.length, 3);
  const d = describeNumpy(items[0]);
  assert.deepEqual(d.shape, [2, 3]);
  assert.equal(d.descr, '<f8');
  assert.equal(d.data.buffer, 0);
  assert.deepEqual([items[1].kind, items[1].index, items[1].readonly], ['buffer', 1, false]);
  assert.deepEqual([items[2].kind, items[2].index, items[2].readonly], ['buffer', 2, true]);
  assert.equal(expected.oob.buffers, 3);
});

test('malicious pickles are described, never executed', async () => {
  for (const n of ['evil_p0.pkl', 'evil_p2.pkl', 'evil_p4.pkl']) {
    const r = await parseFix(n);
    const imp = r.imports.find((i) => ['posix', 'os', 'nt'].includes(i.module) && i.name === 'system');
    assert.ok(imp, n);
    assert.equal(imp.risk, 'danger');
    assert.equal(r.calls.length, 1);
    assert.equal(r.calls[0].name, 'system');
    assert.equal(r.calls[0].argsPreview, "('echo pwned',)");
  }
  const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'pickle.js'), 'utf8');
  assert.ok(!/\beval\s*\(/.test(src), 'no eval call');
  assert.ok(!/new Function/.test(src));
  assert.ok(!/child_process/.test(src));
});

test('INST and OBJ with a dangerous class are reported as calls', async () => {
  const f = (s) => parsePickle(bufferReader(Buffer.from(s, 'latin1')));
  const r = await f("(S'ls'\ni__builtin__\neval\n.");
  assert.equal(r.root.kind, 'newobj');
  assert.equal(r.calls[0].name, 'eval');
  assert.equal(r.calls[0].argsPreview, "('ls',)");
  const r2 = await f("(c__builtin__\nexec\nS'x'\no.");
  assert.equal(r2.calls[0].name, 'exec');
  assert.equal(r2.imports[0].risk, 'danger');
});

test('parseAll returns both pickles of a concatenated file', async () => {
  const all = await parseAll(bufferReader(fbuf('concat.pkl')));
  assert.equal(all.length, 2);
  assert.equal(all[0].protocol, 4);
  assert.equal(all[1].protocol, 2);
  assert.equal(all[1].root.value, 'second');
  assert.equal(all[1].start, all[0].end);
  assert.deepEqual(all[0].root.entries[0][1].items.map((x) => x.value), [1, 2, 3]);
  const sec = await parsePickle(bufferReader(fbuf('concat.pkl')), { offset: all[0].end });
  assert.equal(sec.root.value, 'second');
});

test('truncated and garbage inputs throw PickleError, quickly', async () => {
  for (const n of ['truncated.pkl', 'garbage.pkl', 'garbage2.pkl']) {
    const t0 = Date.now();
    await assert.rejects(() => parseFix(n), (e) => {
      assert.ok(e instanceof PickleError, `${n}: ${e}`);
      assert.equal(typeof e.offset, 'number');
      return true;
    });
    assert.ok(Date.now() - t0 < 1000, n);
  }
  const bad = (b) => assert.rejects(() => parsePickle(bufferReader(Buffer.from(b, 'latin1'))), PickleError);
  await bad('');
  await bad('((((((((((');
  await bad('h\x05.');
  await bad('\x80\x04\x8e\xff\xff\xff\xff\xff\xff\xff\x7f.');
  await bad('\x80\x04\x8e\xff\xff\xff\xff\xff\xff\xff\xff.');
  await bad('\x80\x09.');
});

test('maxOps stops runaway input', async () => {
  const many = Buffer.alloc(100000, 'N'.charCodeAt(0));
  await assert.rejects(() => parsePickle(bufferReader(many), { maxOps: 1000 }), /more than 1000/);
});

test('a 30 MB array pickle is parsed by reading under 1 MB', async () => {
  const tmp = path.join(os.tmpdir(), `pickle-big-${process.pid}.pkl`);
  const n = 30 * 1024 * 1024;
  const i32 = (v) => { const b = Buffer.alloc(4); b.writeInt32LE(v); return b; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b; };
  const s = (x) => Buffer.concat([Buffer.from([0x8c, x.length]), Buffer.from(x), Buffer.from([0x94])]); // SHORT_BINUNICODE MEMOIZE
  const G = (m, nm) => Buffer.concat([s(m), s(nm), Buffer.from([0x93, 0x94])]); // STACK_GLOBAL MEMOIZE
  const head = Buffer.concat([
    Buffer.from([0x80, 4]),
    G('numpy._core.multiarray', '_reconstruct'), G('numpy', 'ndarray'),
    Buffer.from([0x4b, 0, 0x85, 0x94, 0x43, 1, 0x62, 0x94, 0x87, 0x94, 0x52, 0x94]), // 0 TUPLE1 b'b' TUPLE3 REDUCE
    Buffer.from([0x28, 0x4b, 1, 0x4a]), i32(3000), Buffer.from([0x4a]), i32(2500), Buffer.from([0x86, 0x94]), // MARK 1 (3000,2500)
    G('numpy', 'dtype'), s('f4'), Buffer.from([0x89, 0x88, 0x87, 0x94, 0x52, 0x94]),
    Buffer.from([0x28, 0x4b, 3]), s('<'), Buffer.from([0x4e, 0x4e, 0x4e, 0x4a]), i32(-1), Buffer.from([0x4a]), i32(-1),
    Buffer.from([0x4b, 0, 0x74, 0x94, 0x62]), // 0 TUPLE MEMOIZE BUILD
    Buffer.from([0x89, 0x8e]), u64(n), // is_fortran=False, BINBYTES8
  ]);
  const tail = Buffer.from([0x94, 0x74, 0x94, 0x62, 0x2e]); // MEMOIZE TUPLE MEMOIZE BUILD STOP
  const fh = await fs.promises.open(tmp, 'w');
  try {
    await fh.write(head);
    const z = Buffer.alloc(1 << 20);
    z.writeFloatLE(1.25, 0);
    for (let i = 0; i < 30; i++) await fh.write(z);
    await fh.write(tail);
    await fh.close();
    const rd = await openFileReader(tmp);
    const cr = countingReader(rd);
    const r = await parsePickle(cr);
    const d = describeNumpy(r.root);
    assert.deepEqual(d.shape, [3000, 2500]);
    assert.equal(d.descr, '<f4');
    assert.equal(d.fortran, false);
    assert.equal(d.data.length, n);
    assert.equal(d.data.offset, head.length);
    assert.ok(cr.bytes < 1 << 20, `read ${cr.bytes} bytes`);
    assert.equal((await rd.read(d.data.offset, 4)).readFloatLE(0), 1.25);
    assert.equal(r.end, head.length + n + tail.length);
    await rd.close();
  } finally {
    await fs.promises.rm(tmp, { force: true });
  }
});

test('protocol 0 text forms: INT bools, LONG with L, STRING, UNICODE escapes, FLOAT', async () => {
  const f = (s) => parsePickle(bufferReader(Buffer.from(s, 'latin1')));
  assert.deepEqual((await f('I01\n.')).root, { kind: 'bool', value: true });
  assert.deepEqual((await f('I00\n.')).root, { kind: 'bool', value: false });
  assert.deepEqual((await f('L123456789012345678901234567890L\n.')).root, { kind: 'int', big: '123456789012345678901234567890' });
  assert.deepEqual((await f('L-5L\n.')).root, { kind: 'int', value: -5 });
  assert.equal((await f("S'a\\'b\\n\\x41'\n.")).root.value, "a'b\nA");
  assert.equal((await f('V\\u00e9\\U0001f600 x\n.')).root.value, 'é😀 x');
  assert.equal((await f('F1.5e3\n.')).root.value, 1500);
  assert.ok(Number.isNaN((await f('Fnan\n.')).root.value));
  assert.equal((await f('Finf\n.')).root.value, Infinity);
});

test("LONG1/LONG4 two's complement, safe vs big", async () => {
  const f = (arr) => parsePickle(bufferReader(Buffer.from(arr)));
  assert.deepEqual((await f([0x80, 2, 0x8a, 0, 0x2e])).root, { kind: 'int', value: 0 });
  assert.deepEqual((await f([0x80, 2, 0x8a, 1, 0xff, 0x2e])).root, { kind: 'int', value: -1 });
  assert.deepEqual((await f([0x80, 2, 0x8a, 2, 0x00, 0x80, 0x2e])).root, { kind: 'int', value: -32768 });
  assert.deepEqual((await f([0x80, 2, 0x8a, 9, 0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0x2e])).root, { kind: 'int', big: '9223372036854775808' });
  assert.deepEqual((await f([0x80, 2, 0x8b, 1, 0, 0, 0, 0x7f, 0x2e])).root, { kind: 'int', value: 127 });
});

test('the parser uses no requires at all', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'pickle.js'), 'utf8');
  assert.deepEqual(src.match(/require\([^)]*\)/g) || [], []);
});

test('risk lists: pandas data types are known, its readers and eval are danger', () => {
  const { classifyRisk } = require('../src/pickle');
  assert.equal(classifyRisk('pandas.core.frame', 'DataFrame'), 'known');
  assert.equal(classifyRisk('pandas._libs.internals', '_unpickle_block'), 'known');
  assert.equal(classifyRisk('pandas.core.indexes.base', '_new_Index'), 'known');
  assert.equal(classifyRisk('pandas.io.pickle', 'read_pickle'), 'danger');
  assert.equal(classifyRisk('pandas', 'read_csv'), 'danger');
  assert.equal(classifyRisk('pandas.core.computation.eval', 'eval'), 'danger');
  assert.equal(classifyRisk('numpy.testing._private.utils', 'runstring'), 'danger');
  assert.equal(classifyRisk('posix', 'system'), 'danger');
  assert.equal(classifyRisk('mypackage.models', 'Net'), 'unknown');
});

test('a batch of 300,000 appended items does not overflow the engine', async () => {
  const { parsePickle } = require('../src/pickle');
  const { bufferReader } = require('../src/fileio');
  const n = 300000;
  const parts = [Buffer.from([0x80, 4, 0x5d, 0x28])]; // PROTO 4, EMPTY_LIST, MARK
  const body = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) { body[2 * i] = 0x4b; body[2 * i + 1] = i & 0xff; } // BININT1
  parts.push(body, Buffer.from([0x65, 0x2e])); // APPENDS, STOP
  const r = await parsePickle(bufferReader(Buffer.concat(parts)));
  assert.equal(r.root.items.length, n);
  assert.equal(r.root.items[n - 1].value, (n - 1) & 0xff);
});
