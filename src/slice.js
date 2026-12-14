'use strict';
// Pure windowed / strided reads of an .npy data region through read(offset, length).

const { NpyError, makeDecoder, makeNumericReader, viewOf } = require('./npy');

const MAX_READ = 4 * 1024 * 1024;      // largest single read() request
const MAX_WINDOW_BYTES = 16 * 1024 * 1024;
const MAX_WINDOW_CELLS = 1 << 20;
const DEFAULT_GAP = 64 * 1024;
const HEATMAP_GAP = 4096;

function defaultAxes(shape) {
  const n = shape.length;
  if (n === 0) return { rowAxis: null, colAxis: null };
  if (n === 1) return { rowAxis: 0, colAxis: null };
  return { rowAxis: n - 2, colAxis: n - 1 };
}

function elementStrides(header) {
  const { shape, fortranOrder } = header;
  const st = new Array(shape.length);
  let acc = 1;
  if (fortranOrder) for (let i = 0; i < shape.length; i++) { st[i] = acc; acc *= shape[i]; }
  else for (let i = shape.length - 1; i >= 0; i--) { st[i] = acc; acc *= shape[i]; }
  return st;
}

function toIndex(v, name) {
  if (!Number.isInteger(v) || v < 0) throw new NpyError(`${name} must be a non-negative integer`);
  return v;
}

// Resolve axes, strides and the base element offset of the 2-d slice.
function plan(header, req) {
  const { shape } = header;
  const def = defaultAxes(shape);
  const rowAxis = req.rowAxis === undefined ? def.rowAxis : req.rowAxis;
  const colAxis = req.colAxis === undefined ? def.colAxis : req.colAxis;
  for (const [nm, ax] of [['rowAxis', rowAxis], ['colAxis', colAxis]]) {
    if (ax !== null && (!Number.isInteger(ax) || ax < 0 || ax >= shape.length)) throw new NpyError(`${nm} out of range`);
  }
  if (rowAxis !== null && rowAxis === colAxis) throw new NpyError('rowAxis and colAxis must differ');
  const st = elementStrides(header);
  const fixed = req.fixed || {};
  let base = 0;
  for (let ax = 0; ax < shape.length; ax++) {
    if (ax === rowAxis || ax === colAxis) continue;
    const idx = fixed[ax] === undefined ? 0 : toIndex(Number(fixed[ax]), 'fixed index');
    if (idx >= shape[ax]) throw new NpyError(`Index ${idx} out of range for axis ${ax} (size ${shape[ax]})`);
    base += idx * st[ax];
  }
  return {
    rowAxis, colAxis,
    nr: rowAxis === null ? 1 : shape[rowAxis],
    nc: colAxis === null ? 1 : shape[colAxis],
    rs: rowAxis === null ? 0 : st[rowAxis],
    cs: colAxis === null ? 0 : st[colAxis],
    base,
  };
}

// runs: [{off (bytes), n (elements), r, c, dr, dc}] -> reads blocks, calls visit(r, c, dv, pos) per element.
async function gatherRuns(header, read, runs, visit, gap) {
  const isz = header.itemSize;
  const order = runs.map((_, i) => i).sort((a, b) => runs[a].off - runs[b].off);
  const blocks = [];
  for (const i of order) {
    const r = runs[i];
    const end = r.off + r.n * isz;
    const last = blocks[blocks.length - 1];
    if (last && r.off <= last.end + gap) { if (end > last.end) last.end = end; }
    else blocks.push({ start: r.off, end });
  }
  const pieces = [];
  for (const b of blocks) {
    b.buf = null;
    for (let p = b.start; p < b.end; p += MAX_READ) pieces.push({ b, p, len: Math.min(MAX_READ, b.end - p) });
  }
  const parts = new Map();
  for (let i = 0; i < pieces.length; i += 32) {
    const batch = pieces.slice(i, i + 32);
    const got = await Promise.all(batch.map((pc) => read(pc.p, pc.len)));
    batch.forEach((pc, k) => {
      if (got[k].length < pc.len) throw new NpyError('The file is shorter than its header says (truncated?)');
      if (!parts.has(pc.b)) parts.set(pc.b, []);
      parts.get(pc.b).push(got[k]);
    });
  }
  for (const b of blocks) {
    const ps = parts.get(b);
    b.buf = ps.length === 1 ? ps[0] : Buffer.concat(ps);
    b.dv = viewOf(b.buf);
  }
  let bi = 0;
  for (const i of order) {
    const r = runs[i];
    while (blocks[bi].end < r.off + r.n * isz) bi++;
    const b = blocks[bi];
    let pos = r.off - b.start;
    for (let k = 0; k < r.n; k++, pos += isz) visit(r.r + k * r.dr, r.c + k * r.dc, b.dv, pos);
  }
}

// rowIdx(r)/colIdx(c): element offset along each axis for output row r / col c.
function buildRuns(header, p, rows, cols, rowStep, colStep) {
  const isz = header.itemSize, dataOffset = header.dataOffset;
  const runs = [];
  const at = (r, c) => dataOffset + (p.base + r * rowStep * p.rs + c * colStep * p.cs) * isz;
  if (p.cs * colStep === 1 && cols > 1) {
    for (let r = 0; r < rows; r++) runs.push({ off: at(r, 0), n: cols, r, c: 0, dr: 0, dc: 1 });
  } else if (p.rs * rowStep === 1 && rows > 1) {
    for (let c = 0; c < cols; c++) runs.push({ off: at(0, c), n: rows, r: 0, c, dr: 1, dc: 0 });
  } else {
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) runs.push({ off: at(r, c), n: 1, r, c, dr: 0, dc: 0 });
  }
  return runs;
}

// Exact 2-d window. Returns {rows, cols, rowStart, colStart, nr, nc, values: [rows][cols]}.
async function readWindow(header, read, req) {
  const p = plan(header, req);
  const rowStart = toIndex(req.rowStart || 0, 'rowStart');
  const colStart = toIndex(req.colStart || 0, 'colStart');
  const rowCount = toIndex(req.rowCount === undefined ? 1 : req.rowCount, 'rowCount');
  const colCount = toIndex(req.colCount === undefined ? 1 : req.colCount, 'colCount');
  const rows = Math.max(0, Math.min(rowCount, p.nr - rowStart));
  const cols = Math.max(0, Math.min(colCount, p.nc - colStart));
  const res = { rows, cols, rowStart, colStart, nr: p.nr, nc: p.nc, values: [] };
  if (rows === 0 || cols === 0) return res;
  if (rows * cols > MAX_WINDOW_CELLS || rows * cols * header.itemSize > MAX_WINDOW_BYTES) {
    throw new NpyError('Requested window is too large');
  }
  const decode = makeDecoder(header.dtype);
  const q = { ...p, base: p.base + rowStart * p.rs + colStart * p.cs };
  const runs = buildRuns(header, q, rows, cols, 1, 1);
  for (let r = 0; r < rows; r++) res.values.push(new Array(cols));
  await gatherRuns(header, read, runs, (r, c, dv, pos) => { res.values[r][c] = decode(dv, pos); }, DEFAULT_GAP);
  return res;
}

// Strided sample of the whole current 2-d slice, at most maxPoints x maxPoints.
// Returns {rows, cols, rowStep, colStep, nr, nc, data: Float64Array(rows*cols)} (NaN where missing).
async function sampleSlice(header, read, req, maxPoints = 512) {
  const p = plan(header, req);
  const reader = makeNumericReader(header.dtype);
  if (!reader) throw new NpyError('A heatmap needs a numeric dtype');
  const rowStep = Math.max(1, Math.ceil(p.nr / maxPoints));
  const colStep = Math.max(1, Math.ceil(p.nc / maxPoints));
  const rows = p.nr === 0 ? 0 : Math.ceil(p.nr / rowStep);
  const cols = p.nc === 0 ? 0 : Math.ceil(p.nc / colStep);
  const res = { rows, cols, rowStep, colStep, nr: p.nr, nc: p.nc, data: new Float64Array(rows * cols) };
  if (rows === 0 || cols === 0) return res;
  const runs = buildRuns(header, p, rows, cols, rowStep, colStep);
  await gatherRuns(header, read, runs, (r, c, dv, pos) => { res.data[r * cols + c] = reader(dv, pos); }, HEATMAP_GAP);
  return res;
}

module.exports = { readWindow, sampleSlice, plan, defaultAxes, elementStrides, MAX_READ };
