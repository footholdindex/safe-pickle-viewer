'use strict';
// Host-side message handling shared by the VS Code extension and the browser harness. No vscode import.
// Parses the pickle symbolically (nothing in the file is run or imported) and serves its arrays to the NumPy viewer's UI.

const npy = require('./npy');
const { readWindow, sampleSlice, plan } = require('./slice');
const { computeStats } = require('./stats');
const { makeFormatters } = require('./format');
const { parsePickle, PickleError } = require('./pickle');
const { describeNode, childrenOf, PAGE, cut } = require('./tree');
const { collectEntries, cellText, cellPy, OBJECT_DTYPE } = require('./entries');
const { looksLikeText, TEXT_PROBE_BYTES } = require('./textdetect');

const AUTO_STATS_BYTES = 256 * 1024 * 1024;
const COPY_MAX_CELLS = 1000000;
const MAX_MEM_CELLS = 200000;
const MAX_CALL_LINES = 20;

function dtypeInfo(dt) {
  const info = {
    str: dt.str, kind: dt.kind, size: dt.size,
    words: npy.describeDtype(dt), byteOrder: npy.byteOrderWords(dt),
    floatBits: dt.kind === 'f' ? dt.size * 8 : (dt.kind === 'c' ? dt.size * 4 : 0),
  };
  if (dt.unit) info.unit = dt.unit;
  if (dt.fields) {
    info.fields = dt.fields.map((f) => ({
      name: f.name, dtype: f.dtype.str, shape: f.shape, offset: f.offset, size: f.size,
      kind: f.dtype.kind, fields: f.dtype.fields ? f.dtype.fields.length : 0,
      floatBits: f.dtype.kind === 'f' ? f.dtype.size * 8 : (f.dtype.kind === 'c' ? f.dtype.size * 4 : 0),
    }));
  }
  return info;
}

function arrayInfo(name, header, dataAvailable, opts) {
  const dt = header.dtype;
  const dataBytes = header.count * header.itemSize;
  const info = {
    name, shape: header.shape, ndim: header.ndim, count: header.count,
    fortranOrder: header.fortranOrder, itemSize: header.itemSize, dataBytes,
    dtype: dtypeInfo(dt),
    numeric: !!npy.makeNumericReader(dt),
    structured: !!dt.fields,
  };
  info.autoStats = info.numeric && dataBytes < (opts.autoStatsBytes || AUTO_STATS_BYTES);
  if (dt.unreadable) info.error = 'Not readable: this array stores Python objects.';
  else if (dataAvailable !== null && header.dataOffset + dataBytes > dataAvailable) {
    info.warning = `The array is shorter than its header says (${Math.max(0, dataAvailable - header.dataOffset)} of ${dataBytes} data bytes are present). Only the bytes that exist can be shown.`;
  }
  return info;
}

function memInfo(name, mem) {
  return {
    name, shape: mem.shape, ndim: mem.shape.length, count: mem.count,
    fortranOrder: false, itemSize: 0, dataBytes: 0, dtype: OBJECT_DTYPE,
    numeric: false, structured: false, autoStats: false, inMemory: true,
  };
}

function errMessage(e) { return e && e.message ? e.message : String(e); }

// "('echo pwned',)" -> "echo pwned" arguments text: os.system('echo pwned')
function callText(c) {
  let a = c.argsPreview || '()';
  if (a.startsWith('(') && a.endsWith(')')) {
    a = a.slice(1, -1);
    if (a.endsWith(',')) a = a.slice(0, -1);
  }
  return `${c.module}.${c.name}(${a})`;
}

function createHost({ read, size, name, autoStatsBytes, maxOps }) {
  const opts = { autoStatsBytes };
  let parsed = null;        // {root, protocol, imports, calls, warnings, end}
  let entries = [];
  let byNode = new Map();
  let entryNotes = [];
  let nodes = [];           // id -> node
  const nodeIds = new Map();
  let loaded = null;        // {id, name, header|mem, read, info, epoch}
  let initFailure = null;
  const jobs = new Map();
  let epoch = 0;

  function cancelAll() { for (const j of jobs.values()) j.cancelled = true; jobs.clear(); }

  const idOf = (node) => {
    let id = nodeIds.get(node);
    if (id === undefined) { id = nodes.length; nodes.push(node); nodeIds.set(node, id); }
    return id;
  };

  function summarize(node, key) {
    const d = describeNode(node);
    const out = { node: idOf(node), label: d.label, kind: d.kind, expandable: d.expandable, count: d.count };
    if (key !== undefined) out.key = key;
    const e = byNode.get(node);
    if (e) out.entry = e;
    return out;
  }

  function nodePage(id, start) {
    const node = nodes[id];
    if (!node) throw new Error('Unknown node');
    const kids = childrenOf(node);
    const from = Math.max(0, start || 0);
    const slice = kids.slice(from, from + PAGE);
    return { node: id, start: from, total: kids.length, children: slice.map((k) => summarize(k.node, cut(k.key, 80))), more: Math.max(0, kids.length - from - slice.length) };
  }

  async function parse() {
    try {
      parsed = await parsePickle({ size, read }, maxOps === undefined ? {} : { maxOps });
    } catch (e) {
      let text = false;
      if (e instanceof PickleError || !(e && e.code)) {
        try {
          const head = await read(0, TEXT_PROBE_BYTES);
          text = looksLikeText(head, size > head.length);
        } catch (e2) { text = false; }
      }
      initFailure = { message: errMessage(e), offset: e instanceof PickleError ? e.offset : undefined, text };
      return;
    }
    const col = collectEntries(parsed.root, read);
    entries = col.entries; byNode = col.byNode; entryNotes = col.notes;
  }

  function safety() {
    const imports = parsed.imports.map((i) => ({ module: i.module, name: i.name, count: i.count, risk: i.risk }));
    const calls = parsed.calls.slice(0, MAX_CALL_LINES).map((c) => ({ module: c.module, name: c.name, argsPreview: c.argsPreview, text: callText(c) }));
    return { imports, calls, callsTotal: parsed.calls.length };
  }

  function entryList() {
    return entries.map((e) => ({
      entry: e.id, name: e.name, kind: e.kind, shape: e.shape, dtype: e.dtype, error: e.error || undefined,
    }));
  }

  async function loadEntry(id) {
    cancelAll();
    epoch++;
    loaded = null;
    const e = entries.find((x) => x.id === id);
    if (!e) return { error: 'No array with that id' };
    if (e.error) return { name: e.name, error: e.error };
    try {
      let info;
      const L = { id, epoch, entry: e };
      if (e.mem) {
        info = memInfo(e.name, e.mem);
        L.mem = e.mem;
      } else {
        const m = await e.make();
        info = arrayInfo(e.name, m.header, m.avail, opts);
        L.header = m.header; L.read = m.read;
      }
      info.kindOfEntry = e.kind;
      if (e.frame) info.frame = e.frame;
      // A table of several columns: statistics over all of them mix unrelated quantities, so they are offered per column.
      if (e.frame && !e.frame.column && !e.frame.series && info.shape.length === 2 && info.shape[1] > 1) { info.autoStats = false; info.statsPerColumn = true; }
      if (e.valueLabel) info.valueLabel = e.valueLabel;
      if (e.rowLabels) { const rl = await e.rowLabels(); if (rl) info.rowLabels = rl; }
      if (e.colLabels) info.colLabels = e.colLabels;
      if (e.rowLabels && !info.rowLabels && e.frame && e.frame.rows > 100000) info.warning = (info.warning ? info.warning + ' ' : '') + 'Row labels (the index) are not shown for frames of more than 100,000 rows.';
      L.info = info;
      loaded = L;
      return info;
    } catch (err) { return { name: e.name, error: errMessage(err) }; }
  }

  async function init(post, entryId) {
    if (!parsed && !initFailure) await parse();
    if (initFailure) {
      const f = initFailure;
      post({
        type: 'meta', fileName: name, fileSize: size, kind: 'unknown',
        fatal: f.text ? 'This file is text, not a binary pickle.' : `This is not a readable pickle file: ${f.message}`,
        errorOffset: f.offset, openAsText: f.text || undefined,
      });
      return;
    }
    const notes = [...entryNotes];
    if (parsed.end >= 0 && parsed.end < size) {
      notes.push(`The file continues after the pickle ends (at byte ${parsed.end}, ${size - parsed.end} more bytes). Programs such as joblib and PyTorch write extra data there. This viewer shows the first pickle only and reads none of the rest.`);
    }
    for (const w of parsed.warnings) notes.push(w);
    const msg = {
      type: 'meta', fileName: name, fileSize: size, kind: 'pickle', protocol: parsed.protocol, ops: parsed.ops,
      ...safety(), warnings: parsed.warnings, notes,
      root: summarize(parsed.root), entries: entryList(),
    };
    msg.rootPage = nodePage(msg.root.node, 0);
    const wanted = entryId || (entries.find((x) => !x.error) || entries[0] || {}).id || null;
    msg.current = wanted;
    msg.array = wanted ? await loadEntry(wanted) : null;
    post(msg);
  }

  const ready = () => {
    if (!loaded || loaded.info.error) throw new Error(loaded && loaded.info.error ? loaded.info.error : 'No array is open');
    return loaded;
  };

  // ---- in-memory (object) windows
  function memPlan(L, req) {
    return plan({ shape: L.mem.shape, fortranOrder: false }, req);
  }
  function memWindow(L, req, text) {
    const p = memPlan(L, req);
    const rowStart = req.rowStart || 0, colStart = req.colStart || 0;
    const rows = Math.max(0, Math.min(req.rowCount === undefined ? 1 : req.rowCount, p.nr - rowStart));
    const cols = Math.max(0, Math.min(req.colCount === undefined ? 1 : req.colCount, p.nc - colStart));
    if (rows * cols > MAX_MEM_CELLS) throw new Error('Requested window is too large');
    const values = [];
    for (let r = 0; r < rows; r++) {
      const row = new Array(cols);
      for (let c = 0; c < cols; c++) {
        const i = p.base + (rowStart + r) * p.rs + (colStart + c) * p.cs;
        row[c] = text(L.mem.get(i));
      }
      values.push(row);
    }
    return { rows, cols, rowStart, colStart, nr: p.nr, nc: p.nc, values };
  }

  async function copyText(msg) {
    const L = ready();
    const req = msg.req || {};
    const p = L.mem ? memPlan(L, req) : plan(L.header, req);
    const rowStart = req.rowStart || 0, colStart = req.colStart || 0;
    const rows = Math.min(req.rowCount, p.nr - rowStart), cols = Math.min(req.colCount, p.nc - colStart);
    if (!(rows > 0 && cols > 0)) return '';
    if (rows * cols > COPY_MAX_CELLS) throw new Error(`The selection has ${rows * cols} cells; copying is limited to ${COPY_MAX_CELLS}. Select fewer cells.`);
    const lines = [];
    if (L.mem) {
      const per = Math.max(1, Math.floor(MAX_MEM_CELLS / cols));
      for (let r0 = 0; r0 < rows; r0 += per) {
        const w = memWindow(L, { ...req, rowStart: rowStart + r0, rowCount: Math.min(per, rows - r0), colStart, colCount: cols }, msg.format === 'python' ? cellPy : cellText);
        for (const row of w.values) lines.push(row);
      }
    } else {
      const fm = makeFormatters(L.header.dtype);
      const per = Math.max(1, Math.min(4096, Math.floor(1000000 / cols)));
      for (let r0 = 0; r0 < rows; r0 += per) {
        const w = await readWindow(L.header, L.read, { ...req, rowStart: rowStart + r0, rowCount: Math.min(per, rows - r0), colStart, colCount: cols });
        for (const row of w.values) lines.push(row.map(msg.format === 'python' ? fm.py : fm.text));
      }
    }
    if (msg.format === 'python') {
      if (p.colAxis === null) return '[' + lines.map((l) => l[0]).join(', ') + ']';
      return '[' + lines.map((l) => '[' + l.join(', ') + ']').join(', ') + ']';
    }
    return lines.map((l) => l.join('\t')).join('\n');
  }

  async function handle(msg, post) {
    const id = msg.id;
    try {
      switch (msg.type) {
        case 'init': return await init(post, null);
        case 'open': return await init(post, msg.entry);
        case 'node': {
          if (!parsed) throw new Error('No file is open');
          post({ type: 'node', id, ...nodePage(Number(msg.node), msg.start) });
          return undefined;
        }
        case 'slice': {
          const L = ready(); const ep = L.epoch;
          const w = L.mem ? memWindow(L, msg.req || {}, cellText) : await readWindow(L.header, L.read, msg.req || {});
          if (loaded && loaded.epoch === ep) post({ type: 'slice', id, ...w });
          return undefined;
        }
        case 'heatmap': {
          const L = ready();
          if (L.mem) throw new Error('A heatmap needs numbers.');
          const s = await sampleSlice(L.header, L.read, msg.req || {}, 512);
          let min = Infinity, max = -Infinity;
          for (let i = 0; i < s.data.length; i++) { const v = s.data[i]; if (v === v && v !== Infinity && v !== -Infinity) { if (v < min) min = v; if (v > max) max = v; } }
          const data = Array.from(s.data, (v) => (v === v && v !== Infinity && v !== -Infinity ? v : null));
          post({ type: 'heatmap', id, rows: s.rows, cols: s.cols, rowStep: s.rowStep, colStep: s.colStep, nr: s.nr, nc: s.nc, min: min === Infinity ? null : min, max: max === -Infinity ? null : max, data });
          return undefined;
        }
        case 'stats': {
          const L = ready();
          if (L.mem) throw new Error('Statistics need numbers.');
          const job = { cancelled: false };
          jobs.set(id, job);
          let last = 0;
          const res = await computeStats(L.header, L.read, {
            isCancelled: () => job.cancelled,
            onProgress: (p) => { const t = Date.now(); if (t - last > 80 || p.fraction >= 1) { last = t; post({ type: 'statsProgress', id, fraction: p.fraction, phase: p.phase }); } },
          });
          jobs.delete(id);
          if (res.cancelled) post({ type: 'statsCancelled', id });
          else post({ type: 'stats', id, stats: res });
          return undefined;
        }
        case 'cancel': { const j = jobs.get(msg.target); if (j) j.cancelled = true; return undefined; }
        case 'copy': {
          const text = await copyText(msg);
          post({ type: 'clipboard', id, text, format: msg.format });
          return undefined;
        }
        default: return undefined;
      }
    } catch (e) {
      jobs.delete(id);
      post({ type: 'error', id, requestType: msg.type, message: errMessage(e) });
      return undefined;
    }
  }

  return { handle, dispose: cancelAll };
}

module.exports = { createHost, callText, AUTO_STATS_BYTES };
