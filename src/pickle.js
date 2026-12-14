'use strict';
// Symbolic Python pickle parser. It reads the opcode stream and builds a tree of plain objects.
// It never executes, imports or evaluates anything named in the file, and never reads big payloads.
// No vscode import, no dependencies.

class PickleError extends Error {
  constructor(message, offset) {
    super(offset === undefined ? message : `${message} (at offset ${offset})`);
    this.name = 'PickleError';
    this.offset = offset;
  }
}

// ---------------------------------------------------------------- risk lists (exported for review)

// A rule is [module matcher, name matcher]. Module matcher: string (exact) or a trailing '.*' (module or submodule).
// Name matcher: '*' (anything), a string (exact) or a RegExp.
const DANGER = [
  [['builtins', '__builtin__'], ['eval', 'exec', 'compile', 'open', '__import__', 'getattr', 'setattr', 'delattr', 'execfile', 'apply', 'input', 'breakpoint', 'globals', 'vars', 'locals', 'memoryview']],
  [['os', 'posix', 'nt'], /^(system|popen\d?|exec[a-z]*|spawn[a-z]*|remove|unlink|rmdir|removedirs|rename|renames|replace|kill|killpg|fork|forkpty|putenv|unsetenv|chmod|chown|symlink|link|truncate|startfile|walk|listdir|scandir)$/],
  [['subprocess', 'subprocess.*', 'commands'], '*'],
  [['pty'], ['spawn']],
  [['runpy', 'runpy.*'], '*'],
  [['importlib', 'importlib.*'], '*'],
  [['code', 'codeop'], '*'],
  [['pdb', 'bdb'], '*'],
  [['ctypes', 'ctypes.*'], '*'],
  [['socket', 'socketserver', 'ssl'], '*'],
  [['http.client', 'urllib.request', 'urllib2', 'ftplib', 'smtplib', 'telnetlib', 'requests', 'requests.*'], '*'],
  [['shutil'], /^(rmtree|move|copy.*|make_archive|unpack_archive|chown)$/],
  [['webbrowser'], '*'],
  [['marshal'], ['loads', 'load']],
  [['pickle', 'cPickle', '_pickle'], '*'],
  [['types'], ['FunctionType', 'CodeType', 'LambdaType']],
  [['sys'], ['modules', 'exit', 'settrace', 'setprofile']],
  [['operator'], ['attrgetter', 'methodcaller', 'itemgetter']],
  [['io', '_io'], ['open', 'FileIO', 'open_code']],
  [['torch'], ['load', 'save']],
  [['joblib', 'joblib.*'], ['load']],
  [['numpy', 'numpy.lib.npyio'], ['load', 'save', 'fromfile', 'memmap']],
  [['numpy.lib.format', 'numpy.lib._format_impl'], ['read_array', 'open_memmap']],
  [['numpy.lib._npyio_impl'], ['load', 'save']],
  [['numpy.testing', 'numpy.testing.*', 'numpy.f2py', 'numpy.f2py.*', 'numpy.distutils', 'numpy.distutils.*'], '*'],
  [['pandas'], /^(read_|eval$|to_pickle$)/],
  [['pandas.io', 'pandas.io.*', 'pandas.core.computation', 'pandas.core.computation.*'], '*'],
  [['asyncio', 'asyncio.*'], /subprocess|_exec|shell/],
  [['platform'], ['popen']],
  [['distutils.*', 'setuptools.*'], /spawn|exec|run/],
  [['uuid'], ['_get_command_stdout']],
];

const KNOWN = [
  [['numpy.core.multiarray', 'numpy._core.multiarray'], ['_reconstruct', 'scalar', '_frombuffer']],
  [['numpy.core.numeric', 'numpy._core.numeric'], ['_frombuffer']],
  [['numpy'], ['ndarray', 'dtype']],
  [['collections'], ['OrderedDict', 'defaultdict', 'deque', 'Counter', 'namedtuple']],
  [['builtins', '__builtin__'], ['set', 'frozenset', 'bytearray', 'complex', 'slice', 'range', 'object', 'int', 'float', 'str', 'bytes', 'list', 'dict', 'tuple', 'bool']],
  [['copyreg', 'copy_reg'], ['_reconstructor', '__newobj__', '__newobj_ex__']],
  [['_codecs'], ['encode']],
  [['datetime', 'datetime.*'], '*'],
  [['decimal'], ['Decimal']],
  [['uuid'], ['UUID']],
  [['pathlib'], /Path$/],
  [['pandas.core.frame'], ['DataFrame']],
  [['pandas.core.series'], ['Series']],
  [['pandas.core.internals', 'pandas.core.internals.*', 'pandas.core.indexes.*', 'pandas.core.arrays.*', 'pandas.core.dtypes.*', 'pandas._libs.*'], '*'],
  [['torch._utils'], ['_rebuild_tensor_v2', '_rebuild_tensor', '_rebuild_parameter']],
  [['torch'], /Storage$/],
];

function moduleMatches(pattern, module) {
  if (pattern.endsWith('.*')) {
    const base = pattern.slice(0, -2);
    return module === base || module.startsWith(base + '.');
  }
  return pattern === module;
}
function nameMatches(m, name) {
  if (m === '*') return true;
  if (m instanceof RegExp) return m.test(name);
  return m.includes(name);
}
function matchesAny(list, module, name) {
  for (const [mods, names] of list) {
    if (mods.some((p) => moduleMatches(p, module)) && nameMatches(names, name)) return true;
  }
  return false;
}
function classifyRisk(module, name) {
  module = String(module);
  name = String(name);
  if (matchesAny(DANGER, module, name)) return 'danger';
  if (matchesAny(KNOWN, module, name)) return 'known';
  return 'unknown';
}

// ---------------------------------------------------------------- opcodes

const OP = {};
const OPNAME = new Array(256).fill(null);
const OPPROTO = new Array(256).fill(0);
function def(name, ch, proto) {
  const code = typeof ch === 'number' ? ch : ch.charCodeAt(0);
  OP[name] = code;
  OPNAME[code] = name;
  OPPROTO[code] = proto;
}
[
  ['MARK', '(', 0], ['STOP', '.', 0], ['POP', '0', 0], ['POP_MARK', '1', 1], ['DUP', '2', 0], ['FLOAT', 'F', 0],
  ['INT', 'I', 0], ['BININT', 'J', 1], ['BININT1', 'K', 1], ['LONG', 'L', 0], ['BININT2', 'M', 1], ['NONE', 'N', 0],
  ['PERSID', 'P', 0], ['BINPERSID', 'Q', 1], ['REDUCE', 'R', 0], ['STRING', 'S', 0], ['BINSTRING', 'T', 1],
  ['SHORT_BINSTRING', 'U', 1], ['UNICODE', 'V', 0], ['BINUNICODE', 'X', 1], ['APPEND', 'a', 0], ['BUILD', 'b', 0],
  ['GLOBAL', 'c', 0], ['DICT', 'd', 0], ['EMPTY_DICT', '}', 1], ['APPENDS', 'e', 1], ['GET', 'g', 0], ['BINGET', 'h', 1],
  ['INST', 'i', 0], ['LONG_BINGET', 'j', 1], ['LIST', 'l', 0], ['EMPTY_LIST', ']', 1], ['OBJ', 'o', 1], ['PUT', 'p', 0],
  ['BINPUT', 'q', 1], ['LONG_BINPUT', 'r', 1], ['SETITEM', 's', 0], ['TUPLE', 't', 0], ['EMPTY_TUPLE', ')', 1],
  ['SETITEMS', 'u', 1], ['BINFLOAT', 'G', 1],
  ['PROTO', 0x80, 2], ['NEWOBJ', 0x81, 2], ['EXT1', 0x82, 2], ['EXT2', 0x83, 2], ['EXT4', 0x84, 2], ['TUPLE1', 0x85, 2],
  ['TUPLE2', 0x86, 2], ['TUPLE3', 0x87, 2], ['NEWTRUE', 0x88, 2], ['NEWFALSE', 0x89, 2], ['LONG1', 0x8a, 2], ['LONG4', 0x8b, 2],
  ['BINBYTES', 'B', 3], ['SHORT_BINBYTES', 'C', 3],
  ['SHORT_BINUNICODE', 0x8c, 4], ['BINUNICODE8', 0x8d, 4], ['BINBYTES8', 0x8e, 4], ['EMPTY_SET', 0x8f, 4], ['ADDITEMS', 0x90, 4],
  ['FROZENSET', 0x91, 4], ['NEWOBJ_EX', 0x92, 4], ['STACK_GLOBAL', 0x93, 4], ['MEMOIZE', 0x94, 4], ['FRAME', 0x95, 4],
  ['BYTEARRAY8', 0x96, 5], ['NEXT_BUFFER', 0x97, 5], ['READONLY_BUFFER', 0x98, 5],
].forEach(([n, c, p]) => def(n, c, p));

// ---------------------------------------------------------------- buffered source

class Source {
  constructor(reader, start, chunk) {
    this.reader = reader;
    this.size = reader.size;
    this.abs = start;
    this.buf = Buffer.alloc(0);
    this.bufOff = start;
    this.chunk = Math.max(4096, chunk | 0);
    this.grow = Math.min(16384, this.chunk);
  }
  async fill(n) {
    if (this.abs + n > this.size) throw new PickleError('unexpected end of file', this.abs);
    const want = Math.min(Math.max(n, this.grow), this.size - this.abs);
    const b = await this.reader.read(this.abs, want);
    if (b.length < n) throw new PickleError('unexpected end of file', this.abs);
    this.buf = b;
    this.bufOff = this.abs;
    this.grow = Math.min(this.chunk, this.grow * 2);
  }
  async need(n) {
    if (this.abs < this.bufOff || this.abs + n > this.bufOff + this.buf.length) await this.fill(n);
  }
  async take(n) {
    if (n > 1 << 26) throw new PickleError('read too large', this.abs);
    await this.need(n);
    const o = this.abs - this.bufOff;
    this.abs += n;
    return this.buf.subarray(o, o + n);
  }
  async peek(n) {
    await this.need(n);
    const o = this.abs - this.bufOff;
    return this.buf.subarray(o, o + n);
  }
  async u8() { return (await this.take(1))[0]; }
  skip(n) {
    if (this.abs + n > this.size) throw new PickleError('payload runs past end of file', this.abs);
    this.abs += n;
    this.grow = Math.min(16384, this.chunk);
  }
  // Reads up to a newline; keeps at most `keep` bytes, counts the rest.
  async line(keep) {
    const start = this.abs;
    const parts = [];
    let kept = 0;
    let total = 0;
    for (;;) {
      if (this.abs >= this.bufOff + this.buf.length || this.abs < this.bufOff) await this.fill(1);
      const from = this.abs - this.bufOff;
      const idx = this.buf.indexOf(10, from);
      const end = idx < 0 ? this.buf.length : idx;
      const seg = this.buf.subarray(from, end);
      if (kept < keep) {
        const t = Math.min(seg.length, keep - kept);
        parts.push(seg.subarray(0, t));
        kept += t;
      }
      total += seg.length;
      this.abs = this.bufOff + end;
      if (idx >= 0) { this.abs++; break; }
    }
    return { buf: Buffer.concat(parts), offset: start, length: total, truncated: total > kept };
  }
}

// ---------------------------------------------------------------- helpers

const SAFE_MAX = BigInt(Number.MAX_SAFE_INTEGER);
const SAFE_MIN = -SAFE_MAX;

function intNode(big) {
  if (big >= SAFE_MIN && big <= SAFE_MAX) return { kind: 'int', value: Number(big) };
  return { kind: 'int', big: big.toString() };
}
function decodeLong(buf) {
  const n = buf.length;
  if (n === 0) return 0n;
  let hex = '';
  for (let i = n - 1; i >= 0; i--) hex += buf[i].toString(16).padStart(2, '0');
  let v = BigInt('0x' + hex);
  if (buf[n - 1] & 0x80) v -= 1n << BigInt(8 * n);
  return v;
}
function hexPreview(buf) {
  return buf.subarray(0, 64).toString('hex');
}
function unescapeRaw(s) { // raw-unicode-escape: only \uXXXX and \UXXXXXXXX are escapes
  return s.replace(/\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})/g, (m, a, b) => {
    const cp = parseInt(a || b, 16);
    return cp <= 0x10ffff ? String.fromCodePoint(cp) : '�';
  });
}
function unquotePy(s, offset) {
  s = s.trim();
  const q = s[0];
  if ((q !== "'" && q !== '"') || s.length < 2 || s[s.length - 1] !== q) throw new PickleError('malformed string literal', offset);
  const body = s.slice(1, -1);
  const simple = { n: '\n', r: '\r', t: '\t', a: '\x07', b: '\b', f: '\f', v: '\v', '\\': '\\', "'": "'", '"': '"' };
  return body.replace(/\\(x[0-9a-fA-F]{2}|[0-7]{1,3}|.)/g, (m, c) => {
    if (c[0] === 'x' && c.length === 3) return String.fromCharCode(parseInt(c.slice(1), 16));
    if (/^[0-7]+$/.test(c)) return String.fromCharCode(parseInt(c, 8));
    return Object.prototype.hasOwnProperty.call(simple, c) ? simple[c] : m;
  });
}

function pyRepr(s) {
  return "'" + String(s).replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n') + "'";
}
function preview(n, depth = 0) {
  if (n === null || typeof n !== 'object') return String(n);
  if (depth > 4) return '...';
  const list = (items, open, close, one) => {
    const arr = items.slice(0, 12).map((x) => preview(x, depth + 1));
    if (items.length > 12) arr.push('...');
    return open + arr.join(', ') + (one && items.length === 1 ? ',' : '') + close;
  };
  switch (n.kind) {
    case 'none': return 'None';
    case 'bool': return n.value ? 'True' : 'False';
    case 'int': return n.big !== undefined ? n.big : String(n.value);
    case 'float': return Number.isNaN(n.value) ? 'nan' : n.value === Infinity ? 'inf' : n.value === -Infinity ? '-inf' : Object.is(n.value, -0) ? '-0.0' : String(n.value);
    case 'str': return pyRepr(n.value) + (n.truncated ? '...' : '');
    case 'bytes': case 'bytearray': {
      const p = n.kind === 'bytes' ? 'b' : 'bytearray(b';
      const tail = n.kind === 'bytes' ? '' : ')';
      if (n.value) return p + "'" + [...n.value.subarray(0, 40)].map((c) => (c >= 32 && c < 127 && c !== 39 && c !== 92 ? String.fromCharCode(c) : '\\x' + c.toString(16).padStart(2, '0'))).join('') + (n.value.length > 40 ? '...' : '') + "'" + tail;
      return `<${n.kind} ${n.length} bytes>`;
    }
    case 'list': return list(n.items, '[', ']');
    case 'tuple': return list(n.items, '(', ')', true);
    case 'set': return n.items.length ? list(n.items, '{', '}') : 'set()';
    case 'frozenset': return 'frozenset(' + list(n.items, '{', '}') + ')';
    case 'dict': return '{' + n.entries.slice(0, 12).map(([k, v]) => preview(k, depth + 1) + ': ' + preview(v, depth + 1)).join(', ') + (n.entries.length > 12 ? ', ...' : '') + '}';
    case 'global': return `${n.module}.${n.name}`;
    case 'call': return `${preview(n.func, depth + 1)}${list(n.args, '(', ')')}`;
    case 'newobj': return `${preview(n.cls, depth + 1)}.__new__${list(n.args, '(', ')')}`;
    case 'ext': return `<ext ${n.code}>`;
    case 'persid': return `<persistent ${typeof n.pid === 'object' ? preview(n.pid, depth + 1) : n.pid}>`;
    case 'buffer': return `<buffer ${n.index}>`;
    default: return `<${n.kind}>`;
  }
}
function argsPreview(args) {
  const s = preview({ kind: 'tuple', items: args });
  return s.length > 200 ? s.slice(0, 199) + '…' : s;
}

// ---------------------------------------------------------------- parser

async function parsePickle(reader, opts = {}) {
  const offset = opts.offset || 0;
  const maxOps = opts.maxOps === undefined ? 5e6 : opts.maxOps;
  const inlineLimit = opts.inlineLimit === undefined ? 4096 : opts.inlineLimit;
  const src = new Source(reader, offset, opts.chunk === undefined ? 1 << 20 : opts.chunk);

  const stack = [];
  const marks = [];
  const memo = new Map();
  const importMap = new Map();
  const calls = [];
  const warnings = [];
  let nops = 0;
  let protocol = 0;
  let sawProto = false;
  let maxProto = 0;
  let bufferIndex = 0;
  let root;
  let end = -1;

  const fail = (msg) => new PickleError(msg, src.abs);
  const pop = () => {
    if (stack.length === 0 || (marks.length && stack.length <= marks[marks.length - 1])) throw fail('stack underflow');
    return stack.pop();
  };
  const top = () => {
    if (stack.length === 0) throw fail('stack underflow');
    return stack[stack.length - 1];
  };
  const popMark = () => {
    if (!marks.length) throw fail('no MARK on stack');
    const m = marks.pop();
    if (m > stack.length) throw fail('stack underflow');
    return stack.splice(m);
  };
  const globalNode = (module, name) => {
    const key = module + '\u0000' + name;
    let rec = importMap.get(key);
    if (!rec) {
      rec = { module, name, count: 0, risk: classifyRisk(module, name) };
      importMap.set(key, rec);
    }
    rec.count++;
    return { kind: 'global', module, name, risk: rec.risk };
  };
  const argList = (n) => (n.kind === 'tuple' ? n.items : [n]);
  const noteCall = (func, args) => {
    if (func.kind === 'global' && func.risk === 'danger') {
      calls.push({ module: func.module, name: func.name, argsPreview: argsPreview(args) });
    }
  };
  const textLen = async (lenBytes, signed) => {
    const b = await src.take(lenBytes);
    let n;
    if (lenBytes === 1) n = b[0];
    else if (lenBytes === 4) n = signed ? b.readInt32LE(0) : b.readUInt32LE(0);
    else {
      const big = b.readBigUInt64LE(0);
      if (big > BigInt(Number.MAX_SAFE_INTEGER)) throw fail('payload length too large');
      n = Number(big);
    }
    if (n < 0) throw fail('negative length');
    return n;
  };
  const readBytesNode = async (kind, len) => {
    const off = src.abs;
    if (len > src.size - off) throw fail('payload runs past end of file');
    if (len <= inlineLimit) {
      const v = Buffer.from(await src.take(len));
      return { kind, offset: off, length: len, preview: hexPreview(v), value: v };
    }
    const head = Buffer.from(await src.peek(Math.min(64, len)));
    src.skip(len);
    return { kind, offset: off, length: len, preview: hexPreview(head) };
  };
  const readStrNode = async (len, enc) => {
    const off = src.abs;
    if (len > src.size - off) throw fail('payload runs past end of file');
    if (len <= inlineLimit) {
      return { kind: 'str', value: (await src.take(len)).toString(enc) };
    }
    const head = Buffer.from(await src.peek(inlineLimit));
    src.skip(len);
    return { kind: 'str', value: head.toString(enc), truncated: true, offset: off, length: len };
  };
  const lineStr = (l, enc) => {
    if (l.truncated) return { kind: 'str', value: l.buf.toString(enc), truncated: true, offset: l.offset, length: l.length };
    return { kind: 'str', value: l.buf.toString(enc) };
  };
  const textLine = async () => (await src.line(Math.max(inlineLimit, 256))).buf.toString('latin1').replace(/\r$/, '');
  const addTo = (target, arrKey, vals) => {
    let arr;
    if (target.kind === 'list' || target.kind === 'set' || (arrKey === 'items' && target.kind === 'tuple')) arr = target.items;
    else if (arrKey === 'entries' && target.kind === 'dict') arr = target.entries;
    else arr = target[arrKey] || (target[arrKey] = []);
    for (const v of vals) arr.push(v); // no spread: a batch can be larger than the engine's argument limit
  };
  const pairs = (items) => {
    if (items.length % 2) throw fail('odd number of dict items');
    const out = [];
    for (let i = 0; i < items.length; i += 2) out.push([items[i], items[i + 1]]);
    return out;
  };
  const makeReduce = (func, argsNode) => {
    const args = argList(argsNode);
    noteCall(func, args);
    if (func.kind === 'global' && func.risk !== 'danger') {
      const m = func.module;
      if (m === '_codecs' && func.name === 'encode' && args.length === 2 && args[0].kind === 'str' && !args[0].truncated && args[1].kind === 'str' && /^latin-?1$/i.test(args[1].value)) {
        const v = Buffer.from(args[0].value, 'latin1');
        return { kind: 'bytes', length: v.length, preview: hexPreview(v), value: v };
      }
      if ((m === 'builtins' || m === '__builtin__') && (func.name === 'set' || func.name === 'frozenset')) {
        if (args.length === 0) return { kind: func.name, items: [] };
        if (args.length === 1 && (args[0].kind === 'list' || args[0].kind === 'tuple')) return { kind: func.name, items: args[0].items };
      }
      if ((m === 'builtins' || m === '__builtin__') && func.name === 'bytearray') {
        let v = null;
        if (args.length >= 1 && args[0].kind === 'bytes' && args[0].value) v = args[0].value;
        else if (args.length === 2 && args[0].kind === 'str' && !args[0].truncated) v = Buffer.from(args[0].value, 'latin1');
        if (v) return { kind: 'bytearray', length: v.length, preview: hexPreview(v), value: v };
        if (args.length === 1 && args[0].kind === 'bytes') return { kind: 'bytearray', offset: args[0].offset, length: args[0].length, preview: args[0].preview };
      }
    }
    return { kind: 'call', func, args };
  };

  for (;;) {
    if (++nops > maxOps) throw new PickleError(`more than ${maxOps} opcodes`, src.abs);
    const opOff = src.abs;
    const code = await src.u8();
    const name = OPNAME[code];
    if (name === null) throw new PickleError(`unknown opcode 0x${code.toString(16).padStart(2, '0')}`, opOff);
    if (OPPROTO[code] > maxProto) maxProto = OPPROTO[code];
    let done = false;
    switch (code) {
      case OP.PROTO: {
        const p = await src.u8();
        if (p > 5) throw new PickleError(`unsupported protocol ${p}`, opOff);
        protocol = p; sawProto = true;
        break;
      }
      case OP.FRAME: await src.take(8); break;
      case OP.STOP: root = pop(); end = src.abs; done = true; break;
      case OP.MARK: marks.push(stack.length); break;
      case OP.POP: if (stack.length) stack.pop(); else popMark(); break;
      case OP.POP_MARK: popMark(); break;
      case OP.DUP: stack.push(top()); break;
      case OP.NONE: stack.push({ kind: 'none' }); break;
      case OP.NEWTRUE: stack.push({ kind: 'bool', value: true }); break;
      case OP.NEWFALSE: stack.push({ kind: 'bool', value: false }); break;
      case OP.INT: {
        const s = (await textLine()).trim();
        if (s === '01') stack.push({ kind: 'bool', value: true });
        else if (s === '00') stack.push({ kind: 'bool', value: false });
        else if (/^[-+]?\d+$/.test(s)) stack.push(intNode(BigInt(s)));
        else throw new PickleError('bad INT', opOff);
        break;
      }
      case OP.LONG: {
        const s = (await textLine()).trim().replace(/L$/, '');
        if (!/^[-+]?\d+$/.test(s)) throw new PickleError('bad LONG', opOff);
        stack.push(intNode(BigInt(s)));
        break;
      }
      case OP.BININT: stack.push({ kind: 'int', value: (await src.take(4)).readInt32LE(0) }); break;
      case OP.BININT1: stack.push({ kind: 'int', value: await src.u8() }); break;
      case OP.BININT2: stack.push({ kind: 'int', value: (await src.take(2)).readUInt16LE(0) }); break;
      case OP.LONG1: case OP.LONG4: {
        const n = code === OP.LONG1 ? await src.u8() : (await src.take(4)).readInt32LE(0);
        if (n < 0 || n > 1 << 20) throw new PickleError('bad long length', opOff);
        stack.push(intNode(decodeLong(await src.take(n))));
        break;
      }
      case OP.FLOAT: {
        const s = (await textLine()).trim();
        const low = s.toLowerCase();
        const v = /^[-+]?inf(inity)?$/.test(low) ? (low[0] === '-' ? -Infinity : Infinity) : /^[-+]?nan$/.test(low) ? NaN : Number(s);
        if (Number.isNaN(v) && !/nan/.test(low)) throw new PickleError('bad FLOAT', opOff);
        stack.push({ kind: 'float', value: v });
        break;
      }
      case OP.BINFLOAT: stack.push({ kind: 'float', value: (await src.take(8)).readDoubleBE(0) }); break;
      case OP.STRING: {
        const l = await src.line(Math.max(inlineLimit, 256));
        if (l.truncated) stack.push(lineStr(l, 'latin1'));
        else stack.push({ kind: 'str', value: unquotePy(l.buf.toString('latin1'), opOff) });
        break;
      }
      case OP.BINSTRING: stack.push(await readStrNode(await textLen(4, true), 'latin1')); break;
      case OP.SHORT_BINSTRING: stack.push(await readStrNode(await textLen(1), 'latin1')); break;
      case OP.UNICODE: {
        const l = await src.line(Math.max(inlineLimit, 256));
        const node = lineStr(l, 'latin1');
        node.value = unescapeRaw(node.value);
        stack.push(node);
        break;
      }
      case OP.BINUNICODE: stack.push(await readStrNode(await textLen(4), 'utf8')); break;
      case OP.SHORT_BINUNICODE: stack.push(await readStrNode(await textLen(1), 'utf8')); break;
      case OP.BINUNICODE8: stack.push(await readStrNode(await textLen(8), 'utf8')); break;
      case OP.BINBYTES: stack.push(await readBytesNode('bytes', await textLen(4))); break;
      case OP.SHORT_BINBYTES: stack.push(await readBytesNode('bytes', await textLen(1))); break;
      case OP.BINBYTES8: stack.push(await readBytesNode('bytes', await textLen(8))); break;
      case OP.BYTEARRAY8: stack.push(await readBytesNode('bytearray', await textLen(8))); break;
      case OP.NEXT_BUFFER: stack.push({ kind: 'buffer', index: bufferIndex++, readonly: false }); break;
      case OP.READONLY_BUFFER: {
        const t = top();
        if (t.kind !== 'buffer') warnings.push(`READONLY_BUFFER on a ${t.kind} at offset ${opOff}`);
        t.readonly = true;
        break;
      }
      case OP.PERSID: stack.push({ kind: 'persid', pid: (await textLine()) }); break;
      case OP.BINPERSID: stack.push({ kind: 'persid', pid: pop() }); break;
      case OP.EMPTY_LIST: stack.push({ kind: 'list', items: [] }); break;
      case OP.EMPTY_DICT: stack.push({ kind: 'dict', entries: [] }); break;
      case OP.EMPTY_TUPLE: stack.push({ kind: 'tuple', items: [] }); break;
      case OP.EMPTY_SET: stack.push({ kind: 'set', items: [] }); break;
      case OP.LIST: stack.push({ kind: 'list', items: popMark() }); break;
      case OP.TUPLE: stack.push({ kind: 'tuple', items: popMark() }); break;
      case OP.FROZENSET: stack.push({ kind: 'frozenset', items: popMark() }); break;
      case OP.DICT: stack.push({ kind: 'dict', entries: pairs(popMark()) }); break;
      case OP.TUPLE1: { const a = pop(); stack.push({ kind: 'tuple', items: [a] }); break; }
      case OP.TUPLE2: { const b = pop(); const a = pop(); stack.push({ kind: 'tuple', items: [a, b] }); break; }
      case OP.TUPLE3: { const c = pop(); const b = pop(); const a = pop(); stack.push({ kind: 'tuple', items: [a, b, c] }); break; }
      case OP.APPEND: { const v = pop(); addTo(top(), 'items', [v]); break; }
      case OP.APPENDS: { const vals = popMark(); addTo(top(), 'items', vals); break; }
      case OP.ADDITEMS: { const vals = popMark(); addTo(top(), 'items', vals); break; }
      case OP.SETITEM: { const v = pop(); const k = pop(); addTo(top(), 'entries', [[k, v]]); break; }
      case OP.SETITEMS: { const vals = pairs(popMark()); addTo(top(), 'entries', vals); break; }
      case OP.GLOBAL: {
        const mod = await textLine();
        const nm = await textLine();
        stack.push(globalNode(mod, nm));
        break;
      }
      case OP.STACK_GLOBAL: {
        const nm = pop(); const mod = pop();
        if (nm.kind !== 'str' || mod.kind !== 'str') throw new PickleError('STACK_GLOBAL needs two strings', opOff);
        stack.push(globalNode(mod.value, nm.value));
        break;
      }
      case OP.INST: {
        const mod = await textLine();
        const nm = await textLine();
        const cls = globalNode(mod, nm);
        const args = popMark();
        noteCall(cls, args);
        stack.push({ kind: 'newobj', cls, args });
        break;
      }
      case OP.OBJ: {
        const items = popMark();
        if (!items.length || items[0].kind !== 'global') throw new PickleError('OBJ needs a class', opOff);
        const cls = items[0];
        cls.risk = cls.risk || classifyRisk(cls.module, cls.name);
        const args = items.slice(1);
        noteCall(cls, args);
        stack.push({ kind: 'newobj', cls, args });
        break;
      }
      case OP.REDUCE: { const a = pop(); const f = pop(); stack.push(makeReduce(f, a)); break; }
      case OP.NEWOBJ: {
        const a = pop(); const c = pop();
        const args = argList(a);
        if (c.kind === 'global') noteCall(c, args);
        stack.push({ kind: 'newobj', cls: c, args });
        break;
      }
      case OP.NEWOBJ_EX: {
        const kw = pop(); const a = pop(); const c = pop();
        const args = argList(a);
        if (c.kind === 'global') noteCall(c, args);
        stack.push({ kind: 'newobj', cls: c, args, kwargs: kw });
        break;
      }
      case OP.BUILD: { const st = pop(); top().state = st; break; }
      case OP.EXT1: stack.push({ kind: 'ext', code: await src.u8() }); break;
      case OP.EXT2: stack.push({ kind: 'ext', code: (await src.take(2)).readUInt16LE(0) }); break;
      case OP.EXT4: stack.push({ kind: 'ext', code: (await src.take(4)).readInt32LE(0) }); break;
      case OP.GET: {
        const k = (await textLine()).trim();
        if (!memo.has(k)) throw new PickleError(`GET of unknown memo ${k}`, opOff);
        stack.push(memo.get(k));
        break;
      }
      case OP.BINGET: case OP.LONG_BINGET: {
        const k = String(code === OP.BINGET ? await src.u8() : (await src.take(4)).readUInt32LE(0));
        if (!memo.has(k)) throw new PickleError(`GET of unknown memo ${k}`, opOff);
        stack.push(memo.get(k));
        break;
      }
      case OP.PUT: memo.set((await textLine()).trim(), top()); break;
      case OP.BINPUT: memo.set(String(await src.u8()), top()); break;
      case OP.LONG_BINPUT: memo.set(String((await src.take(4)).readUInt32LE(0)), top()); break;
      case OP.MEMOIZE: memo.set(String(memo.size), top()); break;
      default: throw new PickleError(`unhandled opcode ${name}`, opOff);
    }
    if (done) break;
  }

  if (!sawProto) protocol = maxProto;
  if (stack.length) warnings.push(`${stack.length} item(s) left on the stack after STOP`);
  if (marks.length) warnings.push(`${marks.length} unmatched MARK(s)`);
  return {
    root, protocol, ops: nops, start: offset, end,
    imports: [...importMap.values()], calls, warnings,
  };
}

async function parseAll(reader, opts = {}) {
  const out = [];
  let off = opts.offset || 0;
  while (off < reader.size) {
    const r = await parsePickle(reader, { ...opts, offset: off });
    out.push(r);
    off = r.end;
  }
  return out;
}

// ---------------------------------------------------------------- walk

function walk(root, visit) {
  const seen = new Set();
  const todo = [root];
  while (todo.length) {
    const n = todo.pop();
    if (n === null || typeof n !== 'object' || seen.has(n)) continue;
    seen.add(n);
    visit(n);
    const next = [];
    const addAll = (a) => { if (Array.isArray(a)) for (const x of a) next.push(x); };
    addAll(n.items);
    if (n.entries) for (const e of n.entries) { next.push(e[0]); next.push(e[1]); }
    if (n.func) next.push(n.func);
    if (n.cls) next.push(n.cls);
    addAll(n.args);
    if (n.kwargs) next.push(n.kwargs);
    if (n.state) next.push(n.state);
    if (n.pid && typeof n.pid === 'object') next.push(n.pid);
    for (let i = next.length - 1; i >= 0; i--) todo.push(next[i]);
  }
}

// ---------------------------------------------------------------- numpy

const isGlobal = (n, modRe, name) => n && n.kind === 'global' && modRe.test(n.module) && (name === null || n.name === name);
const NP_MOD = /^numpy(\.|$)/;
const strOf = (n) => (n && n.kind === 'str' ? n.value : null);
const numOf = (n) => (n && n.kind === 'int' ? (n.value !== undefined ? n.value : Number(n.big)) : null);

function dataOf(n) {
  if (!n) return null;
  if (n.kind === 'bytes' || n.kind === 'bytearray') {
    const d = { length: n.length };
    if (n.offset !== undefined) d.offset = n.offset;
    if (n.value) d.value = n.value;
    return d;
  }
  if (n.kind === 'list' || n.kind === 'tuple') return { items: n.items };
  if (n.kind === 'buffer') return { buffer: n.index, readonly: !!n.readonly };
  return { unavailable: true };
}

function describeDtype(n) {
  if (!n || n.kind !== 'call' || !isGlobal(n.func, NP_MOD, 'dtype')) return null;
  const spec = strOf(n.args[0]);
  if (spec === null) return null;
  const st = n.state && n.state.kind === 'tuple' ? n.state.items : [];
  let bo = strOf(st[1]) || '|';
  if (bo === '=') bo = '<';
  const kind = spec[0];
  const names = st[3] && st[3].kind === 'tuple' ? st[3].items.map(strOf) : null;
  const elsize = numOf(st[5]);
  let descr;
  if (names) descr = `|V${elsize === null ? '' : elsize}`;
  else if (kind === 'O') descr = '|O';
  else if (kind === 'b' || kind === 'S' || kind === 'V') descr = '|' + spec;
  else if (/^[<>=|]/.test(spec)) descr = spec;
  else descr = bo + spec;
  if (!names && (spec === 'i1' || spec === 'u1')) descr = '|' + spec;
  return { descr, names };
}

function describeNumpy(node) {
  if (!node || node.kind !== 'call' || node.func.kind !== 'global' || !NP_MOD.test(node.func.module)) return null;
  const f = node.func;
  if (f.name === 'scalar' && node.args.length >= 2) {
    const dt = describeDtype(node.args[0]);
    const raw = node.args[1];
    if (!dt) return null;
    return { scalar: true, shape: [], descr: dt.descr, fortran: false, value: raw.kind === 'bytes' || raw.kind === 'bytearray' ? raw.value : undefined, data: dataOf(raw) };
  }
  if (f.name === '_reconstruct') {
    if (!node.state || node.state.kind !== 'tuple' || node.state.items.length < 5) return null;
    const [, shapeN, dtypeN, fortranN, raw] = node.state.items;
    const dt = describeDtype(dtypeN);
    if (!dt || !shapeN || shapeN.kind !== 'tuple') return null;
    return { shape: shapeN.items.map(numOf), descr: dt.descr, fortran: !!(fortranN && fortranN.value), data: dataOf(raw) };
  }
  if (f.name === '_frombuffer' && node.args.length >= 3) {
    const dt = describeDtype(node.args[1]);
    const shapeN = node.args[2];
    if (!dt || !shapeN) return null;
    const shape = shapeN.kind === 'tuple' ? shapeN.items.map(numOf) : [numOf(shapeN)];
    return { shape, descr: dt.descr, fortran: strOf(node.args[3]) === 'F', data: dataOf(node.args[0]) };
  }
  return null;
}

// ---------------------------------------------------------------- pandas

function dictGet(d, key) {
  if (!d || d.kind !== 'dict') return undefined;
  for (const [k, v] of d.entries) if (k.kind === 'str' && k.value === key) return v;
  return undefined;
}
function nodeValue(n) {
  if (!n) return null;
  switch (n.kind) {
    case 'none': return null;
    case 'bool': case 'float': case 'str': return n.value;
    case 'int': return n.value !== undefined ? n.value : n.big;
    case 'tuple': return n.items.map(nodeValue);
    default: return null;
  }
}
function decodeValues(desc, max = 100000) {
  if (!desc || !desc.data) return null;
  if (desc.data.items) return desc.data.items.slice(0, max).map(nodeValue);
  const buf = desc.data.value;
  if (!buf) return null;
  const m = /^([<>|])([a-zA-Z])(\d+)$/.exec(desc.descr);
  if (!m) return null;
  const le = m[1] !== '>';
  const k = m[2];
  const sz = Number(m[3]);
  const out = [];
  if (k === 'U') {
    const w = sz * 4;
    for (let o = 0; o + w <= buf.length && out.length < max; o += w) {
      let s = '';
      for (let i = 0; i < sz; i++) {
        const cp = le ? buf.readUInt32LE(o + i * 4) : buf.readUInt32BE(o + i * 4);
        if (cp === 0) break;
        s += String.fromCodePoint(cp);
      }
      out.push(s);
    }
    return out;
  }
  for (let o = 0; o + sz <= buf.length && out.length < max; o += sz) {
    let v;
    if (k === 'f' && sz === 8) v = le ? buf.readDoubleLE(o) : buf.readDoubleBE(o);
    else if (k === 'f' && sz === 4) v = le ? buf.readFloatLE(o) : buf.readFloatBE(o);
    else if (k === 'i' && sz === 8) v = Number(le ? buf.readBigInt64LE(o) : buf.readBigInt64BE(o));
    else if (k === 'u' && sz === 8) v = Number(le ? buf.readBigUInt64LE(o) : buf.readBigUInt64BE(o));
    else if (k === 'i' && sz === 4) v = le ? buf.readInt32LE(o) : buf.readInt32BE(o);
    else if (k === 'u' && sz === 4) v = le ? buf.readUInt32LE(o) : buf.readUInt32BE(o);
    else if (k === 'i' && sz === 2) v = le ? buf.readInt16LE(o) : buf.readInt16BE(o);
    else if (k === 'u' && sz === 2) v = le ? buf.readUInt16LE(o) : buf.readUInt16BE(o);
    else if (k === 'i' && sz === 1) v = buf.readInt8(o);
    else if (k === 'u' && sz === 1) v = buf[o];
    else if (k === 'b' && sz === 1) v = buf[o] !== 0;
    else return null;
    out.push(v);
  }
  return out;
}

function describeIndex(n) {
  if (!n) return null;
  if (n.kind === 'call' && n.func.kind === 'global' && n.func.name === '_new_Index' && n.args.length >= 2 && n.args[0].kind === 'global') {
    const cls = n.args[0].name;
    const d = n.args[1];
    const name = nodeValue(dictGet(d, 'name'));
    if (cls === 'RangeIndex') {
      return { kind: cls, name, range: { start: numOf(dictGet(d, 'start')), stop: numOf(dictGet(d, 'stop')), step: numOf(dictGet(d, 'step')) } };
    }
    if (cls === 'MultiIndex') return { kind: cls, name, raw: n };
    const np = describeNumpy(dictGet(d, 'data'));
    return { kind: cls, name, values: np, list: np ? decodeValues(np) : null };
  }
  return { kind: 'unknown', raw: n };
}

function describePlacement(p) {
  if (!p) return null;
  if (p.kind === 'call' && p.func.kind === 'global' && p.func.name === 'slice' && p.args.length >= 2) {
    const start = numOf(p.args[0]) || 0;
    const stop = numOf(p.args[1]);
    const step = p.args[2] ? numOf(p.args[2]) || 1 : 1;
    const out = [];
    for (let i = start; step > 0 ? i < stop : i > stop; i += step) { out.push(i); if (out.length > 1e6) break; }
    return out;
  }
  const np = describeNumpy(p);
  return np ? decodeValues(np) : null;
}

function managerParts(mgr) {
  if (!mgr) return null;
  if (mgr.kind === 'call' && mgr.func.kind === 'global' && /BlockManager$/.test(mgr.func.name) && mgr.args.length >= 2) {
    const blocksN = mgr.args[0];
    const axesN = mgr.args[1];
    const axes = axesN.items || [];
    const blocks = [];
    for (const b of blocksN.items || []) {
      if (b.kind === 'call' && b.func.kind === 'global' && b.func.name === '_unpickle_block') {
        blocks.push({ values: b.args[0], placement: b.args[1] });
      }
    }
    return { axes, blocks };
  }
  if (mgr.state && mgr.state.kind === 'tuple' && mgr.state.items.length >= 2) {
    const st = mgr.state.items;
    const axes = st[0].items || [];
    const values = st[1].items || [];
    let extra;
    for (const [, v] of (st[3] && st[3].kind === 'dict' ? st[3].entries : [])) extra = v;
    const eb = extra ? dictGet(extra, 'blocks') : null;
    const blocks = values.map((v, i) => ({ values: v, placement: eb && eb.items && eb.items[i] ? dictGet(eb.items[i], 'mgr_locs') : null }));
    return { axes, blocks };
  }
  return null;
}

function describePandas(node) {
  if (!node) return null;
  const cls = node.kind === 'newobj' ? node.cls : node.kind === 'call' ? node.func : null;
  if (!cls || cls.kind !== 'global' || !/^pandas\.core\.(frame|series)$/.test(cls.module)) return null;
  const mgr = dictGet(node.state, '_mgr') || dictGet(node.state, '_data');
  const parts = managerParts(mgr);
  if (!parts) return null;
  if (cls.name === 'DataFrame') {
    const columns = parts.axes[0] ? describeIndex(parts.axes[0]) : null;
    return {
      kind: 'dataframe',
      columns: columns && columns.list ? columns.list : columns && columns.range ? rangeList(columns.range) : null,
      columnsIndex: columns,
      index: describeIndexForOutput(parts.axes[1]),
      blocks: parts.blocks.map((b) => ({ numpy: describeNumpy(b.values), locs: describePlacement(b.placement) })),
    };
  }
  if (cls.name === 'Series') {
    const b = parts.blocks[0];
    return {
      kind: 'series',
      name: nodeValue(dictGet(node.state, '_name')),
      index: describeIndexForOutput(parts.axes[0]),
      numpy: b ? describeNumpy(b.values) : null,
    };
  }
  return null;
}
function rangeList(r) {
  const out = [];
  for (let i = r.start; r.step > 0 ? i < r.stop : i > r.stop; i += r.step) { out.push(i); if (out.length > 1e6) break; }
  return out;
}
function describeIndexForOutput(n) {
  const d = describeIndex(n);
  if (!d) return null;
  if (d.range) return { kind: d.kind, name: d.name, range: d.range };
  return d;
}

module.exports = {
  parsePickle, parseAll, walk, describeNumpy, describePandas, decodeValues, preview,
  classifyRisk, DANGER, KNOWN, PickleError, OPCODES: OP,
};
