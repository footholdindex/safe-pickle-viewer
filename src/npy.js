'use strict';
// Pure NumPy .npy header parsing and element decoding. No vscode import.

const MAGIC = Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]); // \x93NUMPY
const HOST_LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const MAX_HEADER = 64 * 1024 * 1024;

class NpyError extends Error {}

// ---------- Python literal parser (header dict) ----------

function parsePyLiteral(text) {
  let i = 0;
  const n = text.length;
  function ws() { while (i < n && /\s/.test(text[i])) i++; }
  function fail(msg) { throw new NpyError('Bad header: ' + msg + ' at ' + i); }
  function value() {
    ws();
    const c = text[i];
    if (c === "'" || c === '"') return str();
    if (c === '(') return seq(')');
    if (c === '[') return seq(']');
    if (c === '{') return dict();
    const m = /^(-?\d+)L?/.exec(text.slice(i, i + 40));
    if (m) { i += m[0].length; return Number(m[1]); }
    if (text.startsWith('True', i)) { i += 4; return true; }
    if (text.startsWith('False', i)) { i += 5; return false; }
    if (text.startsWith('None', i)) { i += 4; return null; }
    return fail('unexpected character');
  }
  function str() {
    const q = text[i++];
    let out = '';
    while (i < n && text[i] !== q) {
      if (text[i] === '\\' && i + 1 < n) {
        i++;
        const e = text[i];
        if (e === 'n') out += '\n'; else if (e === 't') out += '\t';
        else if (e === 'x') { out += String.fromCharCode(parseInt(text.substr(i + 1, 2), 16)); i += 2; }
        else if (e === 'u') { out += String.fromCharCode(parseInt(text.substr(i + 1, 4), 16)); i += 4; }
        else out += e;
        i++;
      } else out += text[i++];
    }
    if (i >= n) fail('unterminated string');
    i++;
    return out;
  }
  function seq(close) {
    i++;
    const out = [];
    for (;;) {
      ws();
      if (text[i] === close) { i++; return out; }
      out.push(value());
      ws();
      if (text[i] === ',') i++;
      else if (text[i] !== close) fail('expected , or ' + close);
    }
  }
  function dict() {
    i++;
    const out = {};
    for (;;) {
      ws();
      if (text[i] === '}') { i++; return out; }
      const k = value();
      ws();
      if (text[i] !== ':') fail('expected :');
      i++;
      out[k] = value();
      ws();
      if (text[i] === ',') i++;
      else if (text[i] !== '}') fail('expected , or }');
    }
  }
  const v = value();
  return v;
}

// ---------- dtype ----------

const KIND_WORDS = {
  b: 'boolean', i: 'signed integer', u: 'unsigned integer', f: 'floating point',
  c: 'complex floating point', S: 'byte string', U: 'unicode string',
  M: 'datetime', m: 'timedelta', V: 'raw bytes', O: 'Python object',
};

function product(a) { let p = 1; for (const x of a) p *= x; return p; }

function parseDtype(descr) {
  if (typeof descr === 'string') {
    const m = /^([<>|=]?)([a-zA-Z])(\d*)(?:\[(.*)\])?$/.exec(descr);
    if (!m) throw new NpyError('Unrecognised dtype ' + JSON.stringify(descr));
    const kind = m[2];
    const num = m[3] === '' ? 0 : Number(m[3]);
    const dt = { descr, str: descr, kind, little: m[1] !== '>', order: m[1] || '|' };
    if (!'biufcSUMmVO'.includes(kind)) throw new NpyError('Unsupported dtype kind "' + kind + '" in ' + descr);
    switch (kind) {
      case 'b': dt.size = num || 1; break;
      case 'i': case 'u': case 'f': case 'c':
        dt.size = num;
        if (kind === 'f' && ![2, 4, 8].includes(num)) throw new NpyError('Unsupported float size in ' + descr);
        if (kind === 'c' && ![8, 16].includes(num)) throw new NpyError('Unsupported complex size in ' + descr);
        if ((kind === 'i' || kind === 'u') && ![1, 2, 4, 8].includes(num)) throw new NpyError('Unsupported integer size in ' + descr);
        break;
      case 'S': dt.size = num; break;
      case 'U': dt.size = num * 4; dt.chars = num; break;
      case 'M': case 'm': {
        dt.size = num || 8;
        const um = /^(\d*)([A-Za-z]+)$/.exec(m[4] || '');
        dt.unitCount = um && um[1] ? Number(um[1]) : 1;
        dt.unit = um ? um[2] : 'generic';
        break;
      }
      case 'V': dt.size = num; break;
      case 'O': dt.size = num || 8; dt.unreadable = 'not readable: this array stores Python objects'; break;
    }
    return dt;
  }
  if (Array.isArray(descr)) {
    const fields = [];
    let offset = 0;
    for (const ent of descr) {
      if (!Array.isArray(ent) || ent.length < 2) throw new NpyError('Bad structured dtype entry');
      let name = ent[0];
      if (Array.isArray(name)) name = name[1];
      const sub = parseDtype(ent[1]);
      const shape = Array.isArray(ent[2]) ? ent[2] : (typeof ent[2] === 'number' ? [ent[2]] : null);
      const size = sub.size * (shape ? product(shape) : 1);
      if (name !== '') fields.push({ name, dtype: sub, shape, offset, size });
      offset += size;
    }
    const dt = { descr, kind: 'V', size: offset, little: true, order: '|', fields };
    dt.str = '[' + fields.map((f) => `('${f.name}', '${f.dtype.str}'${f.shape ? ', (' + f.shape.join(', ') + ',)' : ''})`).join(', ') + ']';
    const bad = fields.find((f) => f.dtype.unreadable);
    if (bad) dt.unreadable = 'not readable: this array stores Python objects';
    return dt;
  }
  throw new NpyError('Unrecognised dtype descriptor');
}

function describeDtype(dt) {
  if (dt.fields) return `structured record with ${dt.fields.length} field${dt.fields.length === 1 ? '' : 's'}, ${dt.size} bytes each`;
  const bits = dt.size * 8;
  switch (dt.kind) {
    case 'b': return 'boolean (8-bit)';
    case 'i': return `signed integer, ${bits}-bit (int${bits})`;
    case 'u': return `unsigned integer, ${bits}-bit (uint${bits})`;
    case 'f': return `floating point, ${bits}-bit (float${bits})`;
    case 'c': return `complex, two ${bits / 2}-bit floats (complex${bits})`;
    case 'S': return `byte string, up to ${dt.size} bytes`;
    case 'U': return `unicode string, up to ${dt.chars} characters`;
    case 'M': return `datetime, unit ${dt.unitCount > 1 ? dt.unitCount : ''}${dt.unit}`;
    case 'm': return `time delta, unit ${dt.unitCount > 1 ? dt.unitCount : ''}${dt.unit}`;
    case 'V': return `raw bytes, ${dt.size} per element`;
    case 'O': return 'Python object';
  }
  return dt.str;
}

function byteOrderWords(dt) {
  if (dt.fields) return 'per field';
  if (dt.size === 1 || 'SVOb'.includes(dt.kind)) return 'not applicable';
  return dt.little ? 'little endian' : 'big endian';
}

// ---------- header ----------

// Parse from a buffer holding at least the whole header.
function parseHeader(buf) {
  if (buf.length < 10 || !buf.subarray(0, 6).equals(MAGIC)) {
    throw new NpyError('Not a NumPy .npy file (missing magic string)');
  }
  const major = buf[6], minor = buf[7];
  let hlen, start;
  if (major === 1) { hlen = buf.readUInt16LE(8); start = 10; }
  else if (major === 2 || major === 3) {
    if (buf.length < 12) throw new NpyError('Truncated header');
    hlen = buf.readUInt32LE(8); start = 12;
  } else throw new NpyError(`Unsupported .npy format version ${major}.${minor}`);
  if (buf.length < start + hlen) throw new NpyError('Truncated header');
  const text = buf.subarray(start, start + hlen).toString(major === 3 ? 'utf8' : 'latin1');
  const d = parsePyLiteral(text);
  if (!d || typeof d !== 'object' || !('descr' in d) || !('shape' in d)) throw new NpyError('Header is missing descr or shape');
  const shape = d.shape;
  if (!Array.isArray(shape) || shape.some((x) => !Number.isInteger(x) || x < 0)) throw new NpyError('Bad shape in header');
  const dtype = parseDtype(d.descr);
  const count = product(shape);
  return {
    version: `${major}.${minor}`,
    dtype,
    shape,
    fortranOrder: !!d.fortran_order,
    dataOffset: start + hlen,
    itemSize: dtype.size,
    count,
    ndim: shape.length,
  };
}

// Read header through a read(offset,length) function.
async function readHeader(read) {
  const first = await read(0, 12);
  if (first.length < 10 || !first.subarray(0, 6).equals(MAGIC)) {
    throw new NpyError('Not a NumPy .npy file (missing magic string)');
  }
  const major = first[6];
  let total;
  if (major === 1) total = 10 + first.readUInt16LE(8);
  else if (major === 2 || major === 3) {
    if (first.length < 12) throw new NpyError('Truncated header');
    total = 12 + first.readUInt32LE(8);
  } else throw new NpyError(`Unsupported .npy format version ${major}.${first[7]}`);
  if (total > MAX_HEADER) throw new NpyError('Header is implausibly large');
  const full = await read(0, total);
  return parseHeader(full);
}

// ---------- number helpers ----------

function special(x) {
  if (x !== x) return 'NaN';
  if (x === Infinity) return 'Infinity';
  if (x === -Infinity) return '-Infinity';
  return x;
}

function halfToNumber(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * Math.pow(2, -24);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * Math.pow(2, e - 15);
}

function floorDiv(a, b) { // BigInt
  let q = a / b;
  if ((a % b !== 0n) && ((a < 0n) !== (b < 0n))) q -= 1n;
  return q;
}

function civil(days) { // days since 1970-01-01 -> [y, m, d]
  const z = days + 719468;
  const era = Math.floor(z / 146097);
  const doe = z - era * 146097;
  const yoe = Math.floor((doe - Math.floor(doe / 1460) + Math.floor(doe / 36524) - Math.floor(doe / 146096)) / 365);
  const y = yoe + era * 400;
  const doy = doe - (365 * yoe + Math.floor(yoe / 4) - Math.floor(yoe / 100));
  const mp = Math.floor((5 * doy + 2) / 153);
  const d = doy - Math.floor((153 * mp + 2) / 5) + 1;
  const m = mp < 10 ? mp + 3 : mp - 9;
  return [m <= 2 ? y + 1 : y, m, d];
}

const pad = (v, w) => String(v).padStart(w, '0');
const yearText = (y) => (y < 0 ? '-' + pad(-y, 4) : pad(y, 4));
const PER_DAY = { h: 24n, m: 1440n, s: 86400n, ms: 86400000n, us: 86400000000n, ns: 86400000000000n,
  ps: 86400000000000000n, fs: 86400000000000000000n, as: 86400000000000000000000n };
const FRAC_DIGITS = { ms: 3, us: 6, ns: 9, ps: 12, fs: 15, as: 18 };
const PER_SEC = { ms: 1000n, us: 1000000n, ns: 1000000000n, ps: 1000000000000n, fs: 1000000000000000n, as: 1000000000000000000n };
const NAT = -(2n ** 63n);

// v: BigInt. Returns ISO text or the raw integer string if the unit cannot be rendered.
function formatDatetime(v, unit, unitCount) {
  if (v === NAT) return 'NaT';
  if (unitCount && unitCount !== 1) return v.toString();
  if (unit === 'Y') return yearText(1970 + Number(v));
  if (unit === 'M') {
    const y = 1970 + Number(floorDiv(v, 12n));
    return `${yearText(y)}-${pad(Number(v - floorDiv(v, 12n) * 12n) + 1, 2)}`;
  }
  const dateOf = (days) => { const [y, m, d] = civil(days); return `${yearText(y)}-${pad(m, 2)}-${pad(d, 2)}`; };
  if (unit === 'W') return dateOf(Number(v) * 7);
  if (unit === 'D') return dateOf(Number(v));
  if (!PER_DAY[unit]) return v.toString();
  const days = floorDiv(v, PER_DAY[unit]);
  const rem = v - days * PER_DAY[unit];
  let out = dateOf(Number(days));
  if (unit === 'h') return out + 'T' + pad(Number(rem), 2);
  let secs;
  let frac = null;
  if (unit === 'm') {
    out += 'T' + pad(Number(rem / 60n), 2) + ':' + pad(Number(rem % 60n), 2);
    return out;
  }
  if (unit === 's') secs = rem;
  else { secs = rem / PER_SEC[unit]; frac = rem % PER_SEC[unit]; }
  const s = Number(secs);
  out += 'T' + pad(Math.floor(s / 3600), 2) + ':' + pad(Math.floor((s % 3600) / 60), 2) + ':' + pad(s % 60, 2);
  if (frac !== null) out += '.' + pad(frac.toString(), FRAC_DIGITS[unit]);
  return out;
}

// ---------- element decoding ----------

function viewOf(buf) { return new DataView(buf.buffer, buf.byteOffset, buf.byteLength); }

// Returns decode(dv, offset) -> JSON-friendly value.
function makeDecoder(dt) {
  if (dt.unreadable) throw new NpyError(dt.unreadable);
  if (dt.fields) {
    const subs = dt.fields.map((f) => {
      const d = makeDecoder(f.dtype);
      if (!f.shape) return (dv, off) => d(dv, off + f.offset);
      const total = product(f.shape);
      return (dv, off) => {
        const flat = [];
        for (let k = 0; k < total; k++) flat.push(d(dv, off + f.offset + k * f.dtype.size));
        return reshape(flat, f.shape);
      };
    });
    return (dv, off) => subs.map((d) => d(dv, off));
  }
  const le = dt.little;
  switch (dt.kind) {
    case 'b': return (dv, o) => dv.getUint8(o) !== 0;
    case 'i':
      switch (dt.size) {
        case 1: return (dv, o) => dv.getInt8(o);
        case 2: return (dv, o) => dv.getInt16(o, le);
        case 4: return (dv, o) => dv.getInt32(o, le);
        default: return (dv, o) => dv.getBigInt64(o, le).toString();
      }
    case 'u':
      switch (dt.size) {
        case 1: return (dv, o) => dv.getUint8(o);
        case 2: return (dv, o) => dv.getUint16(o, le);
        case 4: return (dv, o) => dv.getUint32(o, le);
        default: return (dv, o) => dv.getBigUint64(o, le).toString();
      }
    case 'f':
      if (dt.size === 2) return (dv, o) => special(halfToNumber(dv.getUint16(o, le)));
      if (dt.size === 4) return (dv, o) => special(dv.getFloat32(o, le));
      return (dv, o) => special(dv.getFloat64(o, le));
    case 'c': {
      const h = dt.size / 2;
      const g = h === 4 ? (dv, o) => dv.getFloat32(o, le) : (dv, o) => dv.getFloat64(o, le);
      return (dv, o) => ({ re: special(g(dv, o)), im: special(g(dv, o + h)) });
    }
    case 'S': return (dv, o) => {
      let end = dt.size;
      while (end > 0 && dv.getUint8(o + end - 1) === 0) end--;
      return Buffer.from(dv.buffer, dv.byteOffset + o, end).toString('latin1');
    };
    case 'U': return (dv, o) => {
      let end = dt.chars;
      while (end > 0 && dv.getUint32(o + (end - 1) * 4, le) === 0) end--;
      let s = '';
      for (let k = 0; k < end; k++) {
        const cp = dv.getUint32(o + k * 4, le);
        s += cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff) ? String.fromCodePoint(cp) : '�';
      }
      return s;
    };
    case 'M': return (dv, o) => formatDatetime(dv.getBigInt64(o, le), dt.unit, dt.unitCount);
    case 'm': return (dv, o) => { const v = dv.getBigInt64(o, le); return v === NAT ? 'NaT' : v.toString(); };
    case 'V': return (dv, o) => Buffer.from(dv.buffer, dv.byteOffset + o, dt.size).toString('hex');
  }
  throw new NpyError('Unsupported dtype ' + dt.str);
}

function reshape(flat, shape) {
  if (shape.length <= 1) return flat;
  const inner = product(shape.slice(1));
  const out = [];
  for (let k = 0; k < shape[0]; k++) out.push(reshape(flat.slice(k * inner, (k + 1) * inner), shape.slice(1)));
  return out;
}

// Numeric reader for heatmap/statistics: (dv, off) -> number (NaN when missing). null if not numeric.
function makeNumericReader(dt) {
  if (dt.fields || dt.unreadable) return null;
  const le = dt.little;
  switch (dt.kind) {
    case 'b': return (dv, o) => (dv.getUint8(o) ? 1 : 0);
    case 'i':
      switch (dt.size) {
        case 1: return (dv, o) => dv.getInt8(o);
        case 2: return (dv, o) => dv.getInt16(o, le);
        case 4: return (dv, o) => dv.getInt32(o, le);
        default: return (dv, o) => Number(dv.getBigInt64(o, le));
      }
    case 'u':
      switch (dt.size) {
        case 1: return (dv, o) => dv.getUint8(o);
        case 2: return (dv, o) => dv.getUint16(o, le);
        case 4: return (dv, o) => dv.getUint32(o, le);
        default: return (dv, o) => Number(dv.getBigUint64(o, le));
      }
    case 'f':
      if (dt.size === 2) return (dv, o) => halfToNumber(dv.getUint16(o, le));
      if (dt.size === 4) return (dv, o) => dv.getFloat32(o, le);
      return (dv, o) => dv.getFloat64(o, le);
    case 'c': {
      const h = dt.size / 2;
      const g = h === 4 ? (dv, o) => dv.getFloat32(o, le) : (dv, o) => dv.getFloat64(o, le);
      return (dv, o) => Math.hypot(g(dv, o), g(dv, o + h));
    }
    case 'M': case 'm':
      return (dv, o) => { const v = dv.getBigInt64(o, le); return v === NAT ? NaN : Number(v); };
  }
  return null;
}

// Convert n consecutive elements in buf (starting at 0) into a Float64Array of numbers (magnitudes for complex).
function toFloat64Array(dt, buf, n) {
  const reader = makeNumericReader(dt);
  if (!reader) throw new NpyError('Not a numeric dtype');
  const size = dt.size;
  const native = size === 1 || dt.little === HOST_LE;
  const out = new Float64Array(n);
  const fast = native && (('iub'.includes(dt.kind) && size <= 4) || (dt.kind === 'f' && (size === 4 || size === 8)));
  if (fast) {
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + n * size);
    let t;
    if (dt.kind === 'f') t = size === 4 ? new Float32Array(ab) : new Float64Array(ab);
    else if (dt.kind === 'i') t = size === 1 ? new Int8Array(ab) : size === 2 ? new Int16Array(ab) : new Int32Array(ab);
    else t = size === 1 ? new Uint8Array(ab) : size === 2 ? new Uint16Array(ab) : new Uint32Array(ab);
    for (let k = 0; k < n; k++) out[k] = t[k];
    return out;
  }
  const dv = viewOf(buf);
  for (let k = 0; k < n; k++) out[k] = reader(dv, k * size);
  return out;
}

module.exports = {
  NpyError, MAGIC, HOST_LE, parsePyLiteral, parseDtype, describeDtype, byteOrderWords, KIND_WORDS,
  parseHeader, readHeader, makeDecoder, makeNumericReader, toFloat64Array, viewOf, formatDatetime,
  product, special, halfToNumber,
};
