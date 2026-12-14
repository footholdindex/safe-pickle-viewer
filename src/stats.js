'use strict';
// Streaming whole-array statistics. Pure; reads through read(offset, length).

const { NpyError, makeNumericReader, toFloat64Array } = require('./npy');

const CHUNK_BYTES = 8 * 1024 * 1024;

// numpy.linspace(lo, hi, n + 1) edges, computed the same way.
function linspaceEdges(lo, hi, n) {
  const step = (hi - lo) / n;
  const e = new Array(n + 1);
  for (let i = 0; i <= n; i++) e[i] = lo + i * step;
  e[n] = hi;
  return e;
}

function binIndex(v, lo, hi, edges, n) {
  const norm = n / (hi - lo);
  let i = Math.trunc((v - lo) * norm);
  if (i === n) i -= 1;
  if (v < edges[i]) i -= 1;
  else if (v >= edges[i + 1] && i !== n - 1) i += 1;
  return i;
}

async function forEachChunk(header, read, chunkBytes, isCancelled, fn) {
  const isz = header.itemSize;
  const per = Math.max(1, Math.floor(chunkBytes / isz));
  let done = 0;
  while (done < header.count) {
    if (isCancelled()) return false;
    const n = Math.min(per, header.count - done);
    const buf = await read(header.dataOffset + done * isz, n * isz);
    if (buf.length < n * isz) throw new NpyError('The file is shorter than its header says (truncated?)');
    fn(toFloat64Array(header.dtype, buf, n), n);
    done += n;
  }
  return true;
}

async function computeStats(header, read, opts = {}) {
  const chunkBytes = opts.chunkBytes || CHUNK_BYTES;
  const bins = opts.bins || 64;
  const onProgress = opts.onProgress || (() => {});
  const isCancelled = opts.isCancelled || (() => (opts.signal ? opts.signal.aborted : false));
  if (!makeNumericReader(header.dtype)) return { supported: false };
  const total = header.count;
  const s = { supported: true, count: total, finite: 0, nan: 0, posInf: 0, negInf: 0, zeros: 0, min: null, max: null, mean: null, std: null };
  let mean = 0, m2 = 0, min = Infinity, max = -Infinity;
  let doneElems = 0;
  const complete = await forEachChunk(header, read, chunkBytes, isCancelled, (a, n) => {
    for (let k = 0; k < n; k++) {
      const v = a[k];
      if (v !== v) { s.nan++; continue; }
      if (v === Infinity) { s.posInf++; continue; }
      if (v === -Infinity) { s.negInf++; continue; }
      s.finite++;
      if (v === 0) s.zeros++;
      if (v < min) min = v;
      if (v > max) max = v;
      const d = v - mean;
      mean += d / s.finite;
      m2 += d * (v - mean);
    }
    doneElems += n;
    onProgress({ done: doneElems, total, fraction: total ? doneElems / total / 2 : 0, phase: 'statistics' });
  });
  if (!complete) return { cancelled: true };
  s.inf = s.posInf + s.negInf;
  if (s.finite > 0) {
    s.min = min; s.max = max; s.mean = mean; s.std = Math.sqrt(m2 / s.finite);
    let lo = min, hi = max;
    if (lo === hi) { lo -= 0.5; hi += 0.5; }
    const edges = linspaceEdges(lo, hi, bins);
    const counts = new Array(bins).fill(0);
    doneElems = 0;
    const ok = await forEachChunk(header, read, chunkBytes, isCancelled, (a, n) => {
      for (let k = 0; k < n; k++) {
        const v = a[k];
        if (v !== v || v === Infinity || v === -Infinity) continue;
        counts[binIndex(v, lo, hi, edges, bins)]++;
      }
      doneElems += n;
      onProgress({ done: doneElems, total, fraction: 0.5 + doneElems / total / 2, phase: 'histogram' });
    });
    if (!ok) return { cancelled: true };
    s.histogram = { lo, hi, counts, edges };
  } else {
    s.histogram = null;
  }
  onProgress({ done: total, total, fraction: 1, phase: 'done' });
  return s;
}

module.exports = { computeStats, CHUNK_BYTES };
