'use strict';
// Finds every array in a parsed pickle and turns it into something the NumPy viewer's code can read:
// a .npy-style header (made as text and run through npy.js) plus a reader over the bytes inside the pickle file.
// Object arrays and object columns are served from the parsed nodes in memory. Nothing from the file is run.

const npy = require('./npy');
const { describeNumpy, describePandas, preview } = require('./pickle');
const { readWindow } = require('./slice');
const { makeFormatters } = require('./format');
const { childrenOf, dtypeName, shapeText, pyq } = require('./tree');

const MAX_ENTRIES = 500;
const MAX_VISIT = 1000000;
const LABEL_MAX = 100000;
const OBJECT_DTYPE = { str: 'object', kind: 'O', size: 8, words: 'Python objects, shown as text', byteOrder: 'not applicable', floatBits: 0 };

// ---------------------------------------------------------------- header and data source

function headerText(descr, shape, fortran) {
  const sh = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  return `{'descr': '${descr}', 'fortran_order': ${fortran ? 'True' : 'False'}, 'shape': ${sh}, }`;
}

// The header exactly as a .npy file would carry it, parsed by the NumPy viewer's own parser.
function headerFrom(descr, shape, fortran) {
  if (shape.some((x) => !Number.isInteger(x) || x < 0)) throw new Error('This array has a shape that cannot be read.');
  let text = headerText(descr, shape, fortran);
  const total = 10 + text.length + 1;
  text += ' '.repeat((64 - (total % 64)) % 64) + '\n';
  const h = Buffer.alloc(10 + text.length);
  npy.MAGIC.copy(h);
  h[6] = 1; h[7] = 0;
  h.writeUInt16LE(text.length, 8);
  h.write(text, 10, 'latin1');
  const header = npy.parseHeader(h);
  header.dataOffset = 0; // the reader below starts at the first data byte
  return header;
}

function sub(src, off, len) {
  return {
    length: len,
    read: async (o, l) => {
      if (o >= len) return Buffer.alloc(0);
      return src.read(off + o, Math.min(l, len - o));
    },
  };
}

function sourceOf(data, fileRead) {
  if (!data) throw new Error('This array has no data in the file.');
  if (data.offset !== undefined && data.length !== undefined) return sub({ read: fileRead }, data.offset, data.length);
  if (data.value) return sub({ read: async (o, l) => data.value.subarray(o, Math.min(o + l, data.value.length)) }, 0, data.value.length);
  if (data.buffer !== undefined) throw new Error('The values are stored outside the pickle (a protocol 5 out-of-band buffer), so they are not in this file.');
  throw new Error('The values are not stored in a form this viewer can read.');
}

// ---------------------------------------------------------------- text of in-memory values

function cellText(node) {
  if (!node) return '';
  if (node.kind === 'str') return node.value.length > 500 ? node.value.slice(0, 499) + '…' : node.value + (node.truncated ? '…' : '');
  const t = preview(node);
  return t.length > 500 ? t.slice(0, 499) + '…' : t;
}
const cellPy = (node) => (node ? preview(node) : '');

const isObject = (descr) => /^[<>|=]?O/.test(String(descr));

// ---------------------------------------------------------------- labels

async function labelsOf(np, n, fileRead) {
  if (!np || np.shape.length !== 1 || np.shape[0] !== n || n > LABEL_MAX) return null;
  if (isObject(np.descr)) return np.data && np.data.items ? np.data.items.map(cellText) : null;
  try {
    const header = headerFrom(np.descr, np.shape, np.fortran);
    const src = sourceOf(np.data, fileRead);
    const w = await readWindow(header, src.read, { rowStart: 0, rowCount: n });
    const fm = makeFormatters(header.dtype).text;
    return w.values.map((r) => fm(r[0]));
  } catch (e) { return null; }
}

async function indexLabels(index, n, fileRead) {
  if (!index) return null;
  if (index.range) {
    const r = index.range;
    if (r.start === 0 && r.step === 1) return null; // the default numbers are the labels
    if (n > LABEL_MAX) return null;
    return Array.from({ length: n }, (_, i) => String(r.start + i * r.step));
  }
  if (index.values) return labelsOf(index.values, n, fileRead);
  return null;
}

// ---------------------------------------------------------------- collection

function collectEntries(root, fileRead, opts = {}) {
  const max = opts.max || MAX_ENTRIES;
  const entries = [];
  const byNode = new Map();
  const notes = [];
  let full = false;

  const add = (e, node) => {
    if (entries.length >= max) { full = true; return null; }
    e.id = 'e' + entries.length;
    entries.push(e);
    if (node && !byNode.has(node)) byNode.set(node, e.id);
    return e;
  };

  function binaryEntry({ name, kind, descr, shape, fortran, data, nodeData, extra }) {
    let itemSize = null, err = null;
    try {
      itemSize = headerFrom(descr, shape, fortran).itemSize;
      if (!nodeData) sourceOf(data, fileRead); // fails at once when the values are not in this file
    } catch (e) { err = e.message; }
    return {
      name, kind, shape, dtype: descr, itemSize, error: err,
      make: async () => {
        const header = headerFrom(descr, shape, fortran);
        const src = nodeData ? nodeData() : sourceOf(data, fileRead);
        return { header, read: src.read, avail: src.length };
      },
      ...extra,
    };
  }

  function memEntry({ name, kind, shape, get, extra }) {
    const count = shape.reduce((a, b) => a * b, 1);
    return { name, kind, shape, dtype: 'object', mem: { shape, count, get }, ...extra };
  }

  function addArray(path, node, d) {
    if (d.shape.some((x) => !Number.isInteger(x))) { add({ name: path, kind: 'array', shape: [], dtype: d.descr, error: 'This array has a shape that cannot be read.' }, node); return; }
    if (isObject(d.descr)) {
      const items = d.data && d.data.items;
      const count = d.shape.reduce((a, b) => a * b, 1);
      if (!items || items.length !== count) {
        add({ name: path, kind: 'array', shape: d.shape, dtype: 'object', error: 'The objects in this array are not stored as a plain list.' }, node);
        return;
      }
      add(memEntry({ name: path, kind: 'array', shape: d.shape, get: (i) => items[i] }), node);
      return;
    }
    add(binaryEntry({ name: path, kind: 'array', descr: d.descr, shape: d.shape, fortran: d.fortran, data: d.data }), node);
  }

  function addSeries(path, node, pd) {
    const d = pd.numpy;
    if (!d || d.shape.length !== 1 || !Number.isInteger(d.shape[0])) { add({ name: path, kind: 'series', shape: [], dtype: '', error: 'This Series has a layout this viewer cannot read.' }, node); return; }
    const n = d.shape[0];
    const extra = { rowLabels: () => indexLabels(pd.index, n, fileRead), valueLabel: pd.name === null ? null : String(pd.name), frame: { rows: n, series: true } };
    if (isObject(d.descr)) {
      const items = d.data && d.data.items;
      if (!items || items.length !== n) { add({ name: path, kind: 'series', shape: d.shape, dtype: 'object', error: 'The objects in this Series are not stored as a plain list.' }, node); return; }
      add(memEntry({ name: path, kind: 'series', shape: d.shape, get: (i) => items[i], extra }), node);
    } else add(binaryEntry({ name: path, kind: 'series', descr: d.descr, shape: d.shape, fortran: false, data: d.data, extra }), node);
  }

  function addFrame(path, node, pd) {
    const blocks = pd.blocks.filter((b) => b.numpy && b.numpy.shape.length === 2 && b.numpy.shape.every(Number.isInteger));
    if (!blocks.length || blocks.length !== pd.blocks.length) {
      add({ name: path, kind: 'dataframe', shape: [], dtype: '', error: 'This DataFrame has a layout this viewer cannot read.' }, node);
      return;
    }
    const n = blocks[0].numpy.shape[1];
    if (blocks.some((b) => b.numpy.shape[1] !== n)) { add({ name: path, kind: 'dataframe', shape: [], dtype: '', error: 'The blocks of this DataFrame have different lengths.' }, node); return; }
    const totalCols = blocks.reduce((a, b) => a + b.numpy.shape[0], 0);
    const rowLabels = () => indexLabels(pd.index, n, fileRead);
    const names = (b) => {
      const k = b.numpy.shape[0];
      const locs = b.locs && b.locs.length === k ? b.locs : null;
      const label = (i) => (pd.columns && pd.columns[locs[i]] !== undefined ? pd.columns[locs[i]] : locs[i]);
      return locs ? Array.from({ length: k }, (_, i) => label(i)) : null;
    };
    const single = blocks.length === 1;
    let first = true;
    for (const b of blocks) {
      const d = b.numpy;
      const k = d.shape[0];
      const cn = names(b);
      const nm = k === 1 && !single && cn ? `${path}[${pyq(cn[0])}]` : single ? path : cn ? `${path}[[${cn.map(pyq).join(', ')}]]` : `${path}[block ${blocks.indexOf(b)}]`;
      const colLabels = cn ? cn.map(String) : null;
      const extra = { rowLabels, colLabels, frame: { rows: n, columns: single ? totalCols : k, whole: single } };
      let e;
      if (isObject(d.descr)) {
        const items = d.data && d.data.items;
        if (!items || items.length !== k * n) e = { name: nm, kind: 'dataframe', shape: [n, k], dtype: 'object', error: 'The objects in this block are not stored as a plain list.' };
        else e = memEntry({ name: shorten(nm), kind: single ? 'dataframe' : 'block', shape: [n, k], get: (i) => items[(i % k) * n + Math.floor(i / k)], extra });
      } else {
        // The block is (k, n) with one row per column of the frame. Its transpose is (n, k) over the same bytes.
        e = binaryEntry({ name: shorten(nm), kind: single ? 'dataframe' : 'block', descr: d.descr, shape: [n, k], fortran: !d.fortran, data: d.data, extra });
      }
      add(e, first ? node : null);
      first = false;
      // One entry per column when a block holds several columns and its bytes are contiguous per column.
      if (k > 1) {
        for (let i = 0; i < k; i++) {
          const cname = shorten(cn ? `${path}[${pyq(cn[i])}]` : `${path}[column ${i}]`);
          const cextra = { rowLabels, valueLabel: cn ? String(cn[i]) : null, frame: { rows: n, column: true } };
          if (isObject(d.descr)) {
            const items = d.data && d.data.items;
            if (items && items.length === k * n) add(memEntry({ name: cname, kind: 'column', shape: [n], get: (r) => items[i * n + r], extra: cextra }), null);
          } else if (!d.fortran) {
            let isz = null;
            try { isz = headerFrom(d.descr, [n], false).itemSize; } catch (err) { isz = null; }
            if (isz !== null) {
              add(binaryEntry({
                name: cname, kind: 'column', descr: d.descr, shape: [n], fortran: false, data: d.data, extra: cextra,
                nodeData: () => sub(sourceOf(d.data, fileRead), i * n * isz, n * isz),
              }), null);
            }
          } else if (!notes.includes(COLUMN_NOTE)) notes.push(COLUMN_NOTE);
        }
      }
    }
  }
  const COLUMN_NOTE = 'Some DataFrame blocks store their values column by column interleaved, so only the block as a whole is listed for them, with column names in the headers.';

  const stack = [{ node: root, path: 'obj' }];
  const seen = new Set();
  let visited = 0;
  while (stack.length && !full) {
    const { node, path } = stack.pop();
    if (!node || typeof node !== 'object' || seen.has(node)) continue;
    seen.add(node);
    if (++visited > MAX_VISIT) { notes.push('The file is very large: only part of it was searched for arrays.'); break; }
    const np = describeNumpy(node);
    if (np) { if (!np.scalar) addArray(path, node, np); continue; }
    const pd = describePandas(node);
    if (pd) { if (pd.kind === 'dataframe') addFrame(path, node, pd); else addSeries(path, node, pd); continue; }
    const kids = childrenOf(node);
    for (let i = kids.length - 1; i >= 0; i--) stack.push({ node: kids[i].node, path: path + kids[i].path });
  }
  if (full) notes.push(`Only the first ${max} arrays are listed.`);
  return { entries, byNode, notes };
}

function shorten(s) { return s.length > 120 ? s.slice(0, 119) + '…' : s; }

module.exports = { collectEntries, headerFrom, sourceOf, cellText, cellPy, OBJECT_DTYPE, MAX_ENTRIES, shapeText, dtypeName };
