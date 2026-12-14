'use strict';
// Lazy browsing of the parsed pickle tree: short labels, kinds and children. Pure, no vscode import.
// Nothing here runs anything from the file: it only reads the plain objects built by pickle.js.

const { describeNumpy, describePandas, preview } = require('./pickle');

const PAGE = 200;
const NP_NAMES = {
  b1: 'bool', i1: 'int8', i2: 'int16', i4: 'int32', i8: 'int64', u1: 'uint8', u2: 'uint16', u4: 'uint32', u8: 'uint64',
  f2: 'float16', f4: 'float32', f8: 'float64', c8: 'complex64', c16: 'complex128',
};

function dtypeName(descr) {
  const k = String(descr).replace(/^[<>|=]/, '');
  if (NP_NAMES[k]) return NP_NAMES[k];
  if (k === 'O') return 'object';
  return String(descr);
}
const shapeText = (s) => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
const IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;

function pyq(v) { // Python-like text of a column label or key (a JS value from describePandas)
  if (typeof v === 'string') return "'" + v.replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n') + "'";
  return String(v);
}

function classOf(n) {
  const c = n.kind === 'newobj' ? n.cls : n.kind === 'call' ? n.func : null;
  return c && c.kind === 'global' ? c : null;
}

function frameShape(pd) {
  let rows = null;
  if (pd.index && pd.index.range) { const r = pd.index.range; rows = Math.max(0, Math.ceil((r.stop - r.start) / r.step)); }
  else if (pd.index && pd.index.list) rows = pd.index.list.length;
  else if (pd.blocks[0] && pd.blocks[0].numpy && pd.blocks[0].numpy.shape.length === 2) rows = pd.blocks[0].numpy.shape[1];
  const cols = pd.columns ? pd.columns.length : pd.blocks.reduce((a, b) => a + (b.numpy && b.numpy.shape.length === 2 ? b.numpy.shape[0] : 0), 0);
  return { rows, cols };
}

// One-line description of a node: {kind, label, expandable, count}.
function describeNode(node) {
  const k = node.kind;
  const np = describeNumpy(node);
  if (np) {
    if (np.scalar) return { kind: 'scalar', label: `numpy ${dtypeName(np.descr)} scalar`, expandable: false, count: 0 };
    return { kind: 'array', label: `ndarray ${dtypeName(np.descr)} ${shapeText(np.shape)}`, expandable: false, count: 0 };
  }
  const pd = describePandas(node);
  if (pd && pd.kind === 'dataframe') {
    const s = frameShape(pd);
    return { kind: 'dataframe', label: `DataFrame ${s.rows === null ? '?' : s.rows} rows x ${s.cols === null ? '?' : s.cols} columns`, expandable: false, count: 0 };
  }
  if (pd && pd.kind === 'series') {
    const n = pd.numpy ? pd.numpy.shape[0] : '?';
    return { kind: 'series', label: `Series${pd.name === null ? '' : ' ' + pyq(pd.name)}, ${n} rows${pd.numpy ? ' ' + dtypeName(pd.numpy.descr) : ''}`, expandable: false, count: 0 };
  }
  switch (k) {
    case 'dict': return { kind: 'dict', label: `dict, ${node.entries.length} key${node.entries.length === 1 ? '' : 's'}`, expandable: node.entries.length > 0, count: node.entries.length };
    case 'list': case 'tuple': case 'set': case 'frozenset':
      return { kind: k, label: `${k}, ${node.items.length} item${node.items.length === 1 ? '' : 's'}`, expandable: node.items.length > 0, count: node.items.length };
    case 'bytes': case 'bytearray': return { kind: k, label: `${k}, ${node.length} bytes`, expandable: false, count: 0 };
    case 'str': return { kind: 'str', label: cut(preview(node), 100), expandable: false, count: 0 };
    case 'none': case 'bool': case 'int': case 'float': return { kind: 'scalar', label: preview(node), expandable: false, count: 0 };
    case 'global': return { kind: 'global', label: preview(node) + (node.risk === 'danger' ? ' (runs code if loaded)' : ''), expandable: false, count: 0 };
    case 'call': case 'newobj': {
      const cls = classOf(node);
      const kids = childrenOf(node).length;
      if (!cls) return { kind: 'object', label: cut(preview(node), 100), expandable: kids > 0, count: kids };
      const full = `${cls.module}.${cls.name}`;
      if (node.entries && cls.risk === 'known') return { kind: 'dict', label: `${cls.name}, ${node.entries.length} key${node.entries.length === 1 ? '' : 's'}`, expandable: kids > 0, count: kids };
      if (cls.risk === 'danger') return { kind: 'call', label: cut(`${full}${preview({ kind: 'tuple', items: node.args || [] })} (dangerous: runs when loaded in Python)`, 140), expandable: kids > 0, count: kids };
      if (cls.risk === 'known' && !node.state && !(node.items && node.items.length)) return { kind: 'object', label: cut(preview(node), 100), expandable: kids > 0, count: kids };
      const word = cls.risk === 'known' ? 'known class' : 'unknown class';
      return { kind: 'object', label: `${cls.name} object (${word} ${full})`, expandable: kids > 0, count: kids };
    }
    case 'persid': return { kind: 'persid', label: cut(preview(node), 100), expandable: false, count: 0 };
    case 'buffer': return { kind: 'buffer', label: 'out-of-band buffer ' + node.index, expandable: false, count: 0 };
    default: return { kind: k || 'unknown', label: cut(preview(node), 100), expandable: false, count: 0 };
  }
}

const synth = new WeakMap(); // synthetic tuple nodes (call arguments), so a node keeps one identity
function synthArgs(node) {
  let s = synth.get(node);
  if (!s) { s = { kind: 'tuple', items: node.args }; synth.set(node, s); }
  return s;
}

const keyPath = (k) => '[' + preview(k) + ']';
const itemPath = (i) => '[' + i + ']';

// Children as {key (display), path (Python accessor text), node}.
function childrenOf(node) {
  const out = [];
  if (!node || typeof node !== 'object') return out;
  if (describeNumpy(node) || describePandas(node)) return out;
  switch (node.kind) {
    case 'dict': for (const [k, v] of node.entries) out.push({ key: preview(k), path: keyPath(k), node: v }); break;
    case 'list': case 'tuple': case 'set': case 'frozenset': node.items.forEach((v, i) => out.push({ key: '[' + i + ']', path: itemPath(i), node: v })); break;
    case 'call': case 'newobj': {
      if (node.entries) for (const [k, v] of node.entries) out.push({ key: preview(k), path: keyPath(k), node: v });
      if (node.items) node.items.forEach((v, i) => out.push({ key: '[' + i + ']', path: itemPath(i), node: v }));
      const st = node.state;
      if (st && st.kind === 'dict') {
        for (const [k, v] of st.entries) {
          if (k.kind === 'str' && IDENT.test(k.value)) out.push({ key: '.' + k.value, path: '.' + k.value, node: v });
          else out.push({ key: preview(k), path: keyPath(k), node: v });
        }
      } else if (st) out.push({ key: '.__state__', path: '.__state__', node: st });
      if (node.args && node.args.length) out.push({ key: '.args', path: '.args', node: synthArgs(node) });
      break;
    }
    default: break;
  }
  return out;
}

module.exports = { describeNode, childrenOf, dtypeName, shapeText, pyq, classOf, PAGE, cut };
