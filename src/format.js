'use strict';
// Text formatting of decoded values for clipboard output (full precision, no rounding).

const NUMBER_WORDS = { NaN: 'nan', Infinity: 'inf', '-Infinity': '-inf' };

function pyStr(s, bytes) {
  let out = '';
  for (const ch of s) {
    const c = ch.codePointAt(0);
    if (ch === '\\') out += '\\\\';
    else if (ch === "'") out += "\\'";
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (c < 32 || c === 127 || (bytes && c > 126)) out += '\\x' + c.toString(16).padStart(2, '0');
    else out += ch;
  }
  return (bytes ? "b'" : "'") + out + "'";
}

// Python float literal: integral values keep a ".0" so they stay floats; -0 stays negative.
function pyFloat(v) {
  if (typeof v === 'string') return `float('${NUMBER_WORDS[v]}')`;
  if (Object.is(v, -0)) return '-0.0';
  return Number.isInteger(v) && Math.abs(v) < 1e16 ? v.toFixed(1) : String(v);
}

function makeFormatters(dt) {
  function scalar(d) {
    const k = d.kind;
    const text = (v) => {
      if (k === 'b') return v ? 'True' : 'False';
      if (k === 'c') {
        const im = typeof v.im === 'string' ? NUMBER_WORDS[v.im] : String(v.im);
        const re = typeof v.re === 'string' ? NUMBER_WORDS[v.re] : String(v.re);
        return `${re}${im[0] === '-' ? '' : '+'}${im}j`;
      }
      if (k === 'f') return typeof v === 'string' ? NUMBER_WORDS[v] : (Object.is(v, -0) ? '-0' : String(v));
      return String(v);
    };
    const py = (v) => {
      if (k === 'b') return v ? 'True' : 'False';
      if (k === 'f') return pyFloat(v);
      if (k === 'c') return `complex(${pyFloat(v.re)}, ${pyFloat(v.im)})`;
      if (k === 'S') return pyStr(v, true);
      if (k === 'U' || k === 'M') return pyStr(v, false);
      if (k === 'V') return pyStr(v, false);
      return String(v); // integers (64-bit as digit strings), timedelta
    };
    return { text, py };
  }
  function build(d) {
    if (!d.fields) return scalar(d);
    const subs = d.fields.map((f) => ({ f, s: build(f.dtype) }));
    const wrap = (pick) => (v) => {
      const items = subs.map(({ f, s }, i) => (f.shape ? nest(v[i], f.shape.length, pick(s)) : pick(s)(v[i])));
      return '(' + items.join(', ') + (items.length === 1 ? ',' : '') + ')';
    };
    return { text: wrap((s) => s.text), py: wrap((s) => s.py) };
  }
  function nest(v, depth, fn) {
    return depth === 0 ? fn(v) : '[' + v.map((x) => nest(x, depth - 1, fn)).join(', ') + ']';
  }
  return build(dt);
}

module.exports = { makeFormatters };
