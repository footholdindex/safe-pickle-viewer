/* Safe Pickle Viewer - webview UI (built on the NumPy viewer's grid). No framework, no remote resources. */
(function () {
  'use strict';
  const vscode = acquireVsCodeApi();
  const app = document.getElementById('app');

  const ROW_H = 22;
  const MAX_PX = 6000000; // largest scroll extent we ask the browser for; longer axes are scaled
  const MAX_COL_CHARS = 60;

  // ---------------------------------------------------------------- helpers
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    if (props) {
      for (const k of Object.keys(props)) {
        const v = props[k];
        if (v === undefined || v === null || v === false) continue;
        if (k === 'class') el.className = v;
        else if (k === 'text') el.textContent = v;
        else el.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const kid of kids) if (kid !== null && kid !== undefined) el.append(kid);
    return el;
  }
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function formatBytes(n) {
    if (n < 1024) return n + ' B';
    const u = ['KiB', 'MiB', 'GiB', 'TiB'];
    let i = -1; let v = n;
    do { v /= 1024; i++; } while (v >= 1024 && i < u.length - 1);
    return v.toFixed(v < 10 ? 2 : 1) + ' ' + u[i] + ' (' + n.toLocaleString('en-US') + ' B)';
  }
  const shapeText = (s) => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
  function cssVar(name, fallback) {
    const v = getComputedStyle(document.body).getPropertyValue(name).trim();
    return v || fallback;
  }

  // ---------------------------------------------------------------- messaging
  let seq = 0;
  const pending = new Map();
  function request(msg, cb) {
    const id = ++seq;
    pending.set(id, cb);
    vscode.postMessage({ ...msg, id });
    return id;
  }
  const FINAL = new Set(['slice', 'heatmap', 'stats', 'statsCancelled', 'error', 'clipboard', 'node']);
  window.addEventListener('message', (ev) => {
    const m = ev.data;
    if (!m || typeof m !== 'object') return;
    if (m.type === 'meta') { onMeta(m); vscode.postMessage({ type: 'ui' }); return undefined; }
    if (m.type === 'reload') return reload();
    if (m.type === 'copied') return onCopied(m);
    const cb = pending.get(m.id);
    if (!cb) return;
    if (FINAL.has(m.type)) pending.delete(m.id);
    cb(m);
  });

  // ---------------------------------------------------------------- state
  const S = {
    epoch: 0, meta: null, arr: null,
    rowAxis: null, colAxis: null, fixed: {},
    precision: null, sci: false, heat: false,
    grid: null, heatView: null, stats: { state: 'idle' }, entry: null,
    tree: null,
  };

  function saveState() {
    try {
      vscode.setState({
        entry: S.entry, shape: S.arr ? S.arr.shape : null,
        view: { rowAxis: S.rowAxis, colAxis: S.colAxis, fixed: S.fixed, precision: S.precision, sci: S.sci, heat: S.heat },
      });
    } catch (e) { /* state is a convenience only */ }
  }

  function reload() {
    pending.clear();
    S.tree = null;
    const st = vscode.getState();
    vscode.postMessage(S.entry ? { type: 'open', entry: S.entry } : { type: 'init' });
    if (st) S.restore = st;
  }

  function defaultAxes(shape) {
    const n = shape.length;
    if (n === 0) return [null, null];
    if (n === 1) return [0, null];
    return [n - 2, n - 1];
  }

  // ---------------------------------------------------------------- value formatting
  function f16round(x) {
    if (x === 0 || !isFinite(x)) return x;
    const a = Math.abs(x), s = x < 0 ? -1 : 1;
    if (a >= 65520) return s * Infinity;
    if (a < 6.103515625e-5) return s * Math.round(a / 5.960464477539063e-8) * 5.960464477539063e-8;
    const step = Math.pow(2, Math.floor(Math.log2(a)) - 10);
    return s * Math.round(a / step) * step;
  }
  function shortest(v, bits) {
    if (bits === 64 || v === 0 || !isFinite(v)) return String(v);
    const round = bits === 32 ? Math.fround : f16round;
    const max = bits === 32 ? 9 : 5;
    for (let p = 1; p <= max; p++) {
      const s = v.toPrecision(p);
      if (round(Number(s)) === v) return String(Number(s));
    }
    return String(v);
  }
  function fmtFloat(v, bits) {
    if (typeof v === 'string') return v === 'NaN' ? 'NaN' : (v === 'Infinity' ? 'Inf' : '-Inf');
    if (Object.is(v, -0)) v = -0;
    const p = S.precision;
    if (S.sci) {
      if (p === null) return Number(shortest(v, bits)).toExponential();
      return v.toExponential(p);
    }
    if (p === null) return shortest(v, bits);
    if (Math.abs(v) >= 1e21) return v.toExponential(p);
    return v.toFixed(p);
  }
  function fmtComplex(v, bits) {
    const re = fmtFloat(v.re, bits);
    let im = fmtFloat(v.im, bits);
    if (im[0] !== '-') im = '+' + im;
    return re + im + 'j';
  }
  function control(s) {
    return s.replace(/[\u0000-\u001f\u007f]/g, (c) => (c === '\n' ? '\\n' : c === '\t' ? '\\t' : c === '\r' ? '\\r' : c === '\u0000' ? '\\0' : '\\x' + c.charCodeAt(0).toString(16).padStart(2, '0')));
  }
  // kind: numpy dtype kind letter. Returns fn(value) -> text.
  function scalarFmt(kind, bits, quote) {
    switch (kind) {
      case 'b': return (v) => (v ? 'True' : 'False');
      case 'f': return (v) => fmtFloat(v, bits);
      case 'c': return (v) => fmtComplex(v, bits);
      case 'S': case 'U': return (v) => (quote ? "'" + control(v) + "'" : control(v));
      case 'M': case 'm': return (v) => String(v);
      default: return (v) => String(v);
    }
  }
  function nestedFmt(f, depth) {
    if (!depth) return f;
    const inner = nestedFmt(f, depth - 1);
    return (v) => '[' + v.map(inner).join(', ') + ']';
  }
  function cellFormatter(arr, colField) {
    const dt = arr.dtype;
    if (dt.fields) {
      const fs = dt.fields.map((f) => {
        if (f.fields) return (v) => JSON.stringify(v);
        return nestedFmt(scalarFmt(f.kind, f.floatBits, true), f.shape ? f.shape.length : 0);
      });
      if (colField !== undefined) return fs[colField];
      return (v) => '(' + v.map((x, i) => fs[i](x)).join(', ') + (fs.length === 1 ? ',' : '') + ')';
    }
    return scalarFmt(dt.kind, dt.floatBits, false);
  }
  function fullText(v) {
    if (Array.isArray(v)) return '[' + v.map(fullText).join(', ') + ']';
    if (v && typeof v === 'object') return v.re + (String(v.im)[0] === '-' ? '' : '+') + v.im + 'j';
    return String(v);
  }
  function fmtStat(x) {
    if (x === null || x === undefined) return '-';
    if (Number.isInteger(x) && Math.abs(x) < 1e15) return x.toLocaleString('en-US');
    return String(Number(x.toPrecision(10)));
  }

  // ---------------------------------------------------------------- shell
  function onMeta(m) {
    S.epoch++;
    S.meta = m;
    S.arr = m.array && !m.fatal ? m.array : null;
    S.entry = m.current || null;
    if (!S.tree && m.rootPage) {
      S.tree = { kids: new Map(), open: new Set([m.root.node]) };
      S.tree.kids.set(m.rootPage.node, { children: m.rootPage.children.slice(), more: m.rootPage.more, loading: false });
    }
    S.grid = null; S.heatView = null; S.stats = { state: 'idle' };
    const prev = S.restore || vscode.getState();
    S.restore = null;
    if (S.arr && !S.arr.error) {
      const [ra, ca] = defaultAxes(S.arr.shape);
      S.rowAxis = ra; S.colAxis = ca; S.fixed = {};
      S.heat = false;
      if (prev && prev.entry === S.entry && prev.shape && JSON.stringify(prev.shape) === JSON.stringify(S.arr.shape) && prev.view) {
        const v = prev.view;
        const okAxis = (a) => a === null || (Number.isInteger(a) && a >= 0 && a < S.arr.ndim);
        if (okAxis(v.rowAxis) && okAxis(v.colAxis) && (v.rowAxis === null || v.rowAxis !== v.colAxis)) {
          S.rowAxis = v.rowAxis; S.colAxis = v.colAxis; S.fixed = v.fixed || {};
        }
        S.heat = !!v.heat && S.arr.numeric;
      }
      if (prev && prev.view) { S.precision = prev.view.precision === undefined ? S.precision : prev.view.precision; S.sci = !!prev.view.sci; }
    }
    buildShell();
  }

  function fact(k, v, title) {
    return h('span', { class: 'fact' }, h('span', { class: 'k', text: k }), h('span', { class: 'v', text: v, title }));
  }

  function buildSummary() {
    const m = S.meta, a = S.arr;
    const box = h('header', { class: 'summary' });
    box.append(h('h1', { text: m.fileName }));
    if (m.fatal) return box;
    const facts = h('p', { class: 'facts' });
    facts.append(fact('Pickle protocol', String(m.protocol)), fact('File', formatBytes(m.fileSize)));
    facts.append(fact('Arrays found', String((m.entries || []).length)));
    if (a && !a.error && a.shape) {
      facts.append(fact('Showing', a.name));
      if (a.frame && a.frame.rows !== undefined && !a.frame.series && !a.frame.column) facts.append(fact('Table', a.frame.rows.toLocaleString('en-US') + ' rows x ' + (a.frame.columns === undefined ? a.shape[1] : a.frame.columns) + ' columns'));
      facts.append(fact('Shape', shapeText(a.shape)));
      facts.append(fact('Dtype', a.dtype.str + ' - ' + a.dtype.words));
      if (!a.inMemory) {
        facts.append(fact('Byte order', a.dtype.byteOrder));
        facts.append(fact('Memory order', a.fortranOrder ? 'Fortran (column-major)' : 'C (row-major)'));
      }
      facts.append(fact('Elements', a.count.toLocaleString('en-US')));
      if (!a.inMemory) facts.append(fact('Data', formatBytes(a.dataBytes)));
    }
    box.append(facts);
    if (a && a.dtype && a.dtype.fields) {
      const tb = h('table', { class: 'fields-table' }, h('thead', null, h('tr', null, ...['Field', 'Dtype', 'Shape', 'Offset'].map((t) => h('th', { text: t, scope: 'col' })))));
      const body = h('tbody');
      for (const f of a.dtype.fields) {
        body.append(h('tr', null, h('td', { text: f.name }), h('td', { text: f.dtype }), h('td', { text: f.shape ? shapeText(f.shape) : '' }), h('td', { text: String(f.offset) })));
      }
      tb.append(body);
      const det = h('details', null, h('summary', { text: 'Fields (' + a.dtype.fields.length + ')' }), tb);
      if (a.dtype.fields.length <= 12) det.open = true;
      box.append(det);
    }
    return box;
  }

  // ---------------------------------------------------------------- safety panel
  function listOf(items) {
    const ul = h('ul', { class: 'imp-list' });
    for (const i of items) ul.append(h('li', { text: i.module + '.' + i.name + (i.count > 1 ? '  (x' + i.count + ')' : '') }));
    return ul;
  }
  function buildSafety(m) {
    const box = h('section', { class: 'safety', 'aria-label': 'Safety of this file' });
    box.append(h('p', { class: 'safety-note' }, h('strong', { text: 'Safe to view here. ' }), 'This viewer never runs or imports anything from the file: it reads the file as plain data only.'));
    for (const c of m.calls || []) {
      box.append(h('p', { class: 'danger-line', role: 'alert', text: 'Loading this file in Python would run ' + c.text + '.' }));
    }
    if (m.callsTotal > (m.calls || []).length) box.append(h('p', { class: 'danger-line', role: 'alert', text: 'And ' + (m.callsTotal - m.calls.length) + ' more calls like these.' }));
    const imps = m.imports || [];
    const danger = imps.filter((i) => i.risk === 'danger'), known = imps.filter((i) => i.risk === 'known'), unknown = imps.filter((i) => i.risk === 'unknown');
    if (!imps.length) {
      box.append(h('p', { class: 'imp-line', text: 'Loading it in Python would import no names: the file holds only built-in value types.' }));
    } else if (!danger.length && !unknown.length) {
      const names = known.map((i) => i.module + '.' + i.name);
      box.append(h('p', { class: 'imp-line', text: 'Loading it in Python imports only common data types (' + names.slice(0, 12).join(', ') + (names.length > 12 ? ', and ' + (names.length - 12) + ' more' : '') + ').' }));
      if (names.length > 12) box.append(h('details', null, h('summary', { text: 'All ' + names.length + ' names' }), listOf(known)));
    } else {
      box.append(h('p', { class: 'imp-line' + (danger.length ? ' bad' : ' warn'), text: 'Loading it in Python would import ' + imps.length + ' name' + (imps.length === 1 ? '' : 's') + ': ' + danger.length + ' run commands or code, ' + known.length + ' are common data types, ' + unknown.length + ' are not on our list of known types (their code would run when loaded).' }));
      const sec = (title, list, cls) => { if (list.length) box.append(h('details', { class: cls }, h('summary', { text: title + ' (' + list.length + ')' }), listOf(list))); };
      sec('Names that run commands or code', danger, 'bad');
      sec('Names not on our list of known types', unknown, 'warn');
      sec('Common data types', known, '');
    }
    return box;
  }

  // ---------------------------------------------------------------- structure tree
  function loadKids(nodeId, more) {
    const k = S.tree.kids.get(nodeId) || { children: [], more: 0, loading: false };
    if (k.loading) return;
    k.loading = true;
    S.tree.kids.set(nodeId, k);
    request({ type: 'node', node: nodeId, start: more ? k.children.length : 0 }, (m) => {
      k.loading = false;
      if (!S.tree) return;
      if (m.type === 'node') {
        if (!more) k.children = [];
        k.children.push(...m.children); k.more = m.more;
      } else k.error = m.message;
      renderTree();
    });
    renderTree();
  }
  let treeEl = null;
  function renderTree() {
    if (!treeEl || !S.tree) return;
    const top = treeEl.scrollTop;
    treeEl.textContent = '';
    const root = S.meta.root;
    treeEl.append(h('ul', { class: 'tree', role: 'tree' }, treeItem(root, 0, 'obj')));
    treeEl.scrollTop = top;
  }
  function treeItem(c, depth, key) {
    const li = h('li', { role: 'treeitem', 'aria-level': String(depth + 1) });
    const open = S.tree.open.has(c.node);
    if (c.expandable) li.setAttribute('aria-expanded', open ? 'true' : 'false');
    const row = h('div', { class: 'trow' + (c.entry && c.entry === S.meta.current ? ' current' : '') });
    row.style.paddingLeft = depth * 14 + 'px';
    const tg = h('button', { type: 'button', class: 'tg', text: c.expandable ? (open ? '\u25be' : '\u25b8') : ' ', 'aria-label': c.expandable ? (open ? 'Collapse ' : 'Expand ') + key : null });
    tg.disabled = !c.expandable;
    const toggle = () => {
      if (S.tree.open.has(c.node)) S.tree.open.delete(c.node); else S.tree.open.add(c.node);
      if (S.tree.open.has(c.node) && !S.tree.kids.has(c.node)) loadKids(c.node, false); else renderTree();
    };
    tg.addEventListener('click', toggle);
    const lab = h('button', { type: 'button', class: 'tl', title: c.label });
    lab.append(h('span', { class: 'tk', text: key + ' ' }), h('span', { class: 'tv k-' + (c.kind || 'other'), text: c.label }));
    if (c.entry) lab.append(h('span', { class: 'go', text: ' \u2192 table' }));
    lab.addEventListener('click', () => {
      if (c.entry) { if (c.entry !== S.meta.current) vscode.postMessage({ type: 'open', entry: c.entry }); }
      else if (c.expandable) toggle();
    });
    row.append(tg, lab);
    li.append(row);
    if (c.expandable && open) {
      const k = S.tree.kids.get(c.node);
      const ul = h('ul', { role: 'group' });
      if (k) {
        for (const ch of k.children) ul.append(treeItem(ch, depth + 1, ch.key));
        if (k.more > 0) {
          const mb = h('button', { type: 'button', class: 'more', text: k.loading ? 'Loading\u2026' : 'Show ' + Math.min(200, k.more) + ' more (' + k.more + ' not shown)' });
          mb.disabled = !!k.loading;
          mb.addEventListener('click', () => loadKids(c.node, true));
          ul.append(h('li', null, mb));
        }
        if (k.error) ul.append(h('li', { class: 'bad', text: k.error }));
        if (k.loading && !k.children.length) ul.append(h('li', { text: 'Loading\u2026' }));
      }
      li.append(ul);
    }
    return li;
  }

  function buildSidebar() {
    const m = S.meta;
    const nav = h('nav', { class: 'sidebar', 'aria-label': 'Structure and arrays' });
    nav.append(h('h2', { text: 'Structure' }));
    treeEl = h('div', { class: 'treebox' });
    nav.append(treeEl);
    renderTree();
    if (m.root.expandable && S.tree.open.has(m.root.node) && !S.tree.kids.has(m.root.node)) loadKids(m.root.node, false);
    nav.append(h('h2', { text: 'Arrays (' + m.entries.length + ')' }));
    const ul = h('ul', { class: 'entries' });
    for (const e of m.entries) {
      const b = h('button', { type: 'button', 'aria-current': e.entry === m.current ? 'true' : null });
      b.append(h('span', { class: 'nm', text: e.name }));
      if (e.shape && e.shape.length !== undefined && !e.error) b.append(h('span', { class: 'meta', text: shapeText(e.shape) + ' ' + e.dtype }));
      if (e.error) b.append(h('span', { class: 'bad', text: 'Not readable: ' + e.error.replace(/^Not readable: /, '') }));
      b.setAttribute('aria-label', e.name + (e.shape && !e.error ? ', shape ' + shapeText(e.shape) + ', ' + e.dtype : '') + (e.error ? ', not readable' : ''));
      b.addEventListener('click', () => { if (e.entry !== m.current) vscode.postMessage({ type: 'open', entry: e.entry }); });
      ul.append(h('li', null, b));
    }
    nav.append(ul);
    if (!m.entries.length) nav.append(h('p', { class: 'meta-note', text: 'No arrays or tables were found in this file.' }));
    return nav;
  }

  let statusEl = null;
  function setStatus(t) { if (statusEl) statusEl.textContent = t; }

  function buildShell() {
    if (S.heatView) S.heatView.destroy();
    S.heatView = null;
    app.textContent = '';
    statusEl = null;
    const m = S.meta, a = S.arr;
    if (!m.fatal) app.append(buildSafety(m));
    app.append(buildSummary());
    if (m.fatal) {
      app.append(h('div', { class: 'banner error', role: 'alert' }, h('strong', { text: 'Cannot open this file. ' }), m.fatal + (m.errorOffset !== undefined && m.fatal.indexOf('offset') < 0 ? ' (at byte offset ' + m.errorOffset + ')' : '')));
      return;
    }
    const main = h('div', { class: 'main' });
    main.append(buildSidebar());
    const content = h('div', { class: 'content' });
    main.append(content);
    app.append(main);
    for (const n of m.notes || []) content.append(h('div', { class: 'banner', role: 'status' }, h('strong', { text: 'Note. ' }), n));
    if (!a) {
      content.append(h('div', { class: 'empty-msg' }, 'There is no array or table to show. Browse the structure on the left.'));
      return;
    }
    if (a.error) {
      content.append(h('div', { class: 'banner error', role: 'alert' }, h('strong', { text: 'Cannot show this array. ' }), a.error));
      return;
    }
    if (a.warning) content.append(h('div', { class: 'banner', role: 'status' }, h('strong', { text: 'Warning. ' }), a.warning));
    content.append(buildToolbar(), buildAxes());
    const view = h('div', { class: 'view', id: 'view' });
    content.append(view);
    statusEl = h('div', { class: 'status', role: 'status', 'aria-live': 'polite' });
    content.append(statusEl);
    if (!a.inMemory) content.append(h('section', { class: 'stats', id: 'stats', 'aria-label': 'Statistics' }));
    renderView();
    if (!a.inMemory) initStats();
  }

  // ---------------------------------------------------------------- toolbar and axes
  let heatBtn = null;
  function buildToolbar() {
    const a = S.arr;
    const bar = h('div', { class: 'toolbar', role: 'toolbar', 'aria-label': 'Display options' });
    const isFloat = a.dtype.kind === 'f' || a.dtype.kind === 'c' || (a.dtype.fields && a.dtype.fields.some((f) => f.kind === 'f' || f.kind === 'c'));
    const prec = h('input', { type: 'number', min: 0, max: 17, step: 1, id: 'prec', placeholder: 'auto', 'aria-label': 'Decimal places (empty for shortest exact)' });
    prec.value = S.precision === null ? '' : String(S.precision);
    prec.disabled = !isFloat;
    if (a.inMemory) { prec.disabled = true; }
    prec.addEventListener('input', () => {
      const t = prec.value.trim();
      S.precision = t === '' ? null : clamp(Math.round(Number(t)), 0, 17);
      if (t !== '' && isNaN(S.precision)) S.precision = null;
      saveState(); refreshValues();
    });
    const sci = h('input', { type: 'checkbox', id: 'sci', 'aria-label': 'Scientific notation' });
    sci.checked = S.sci; sci.disabled = !isFloat;
    sci.addEventListener('change', () => { S.sci = sci.checked; saveState(); refreshValues(); });
    if (!a.inMemory) bar.append(h('label', null, 'Decimals ', prec), h('label', null, sci, ' Scientific notation'));
    heatBtn = h('button', { type: 'button', id: 'heat', 'aria-pressed': S.heat ? 'true' : 'false', 'aria-label': 'Heatmap of the current 2-d slice' }, 'Heatmap');
    heatBtn.disabled = !a.numeric || a.count === 0;
    heatBtn.title = a.numeric ? 'Show the current 2-d slice as a heatmap' : 'A heatmap needs a numeric dtype';
    heatBtn.addEventListener('click', () => { S.heat = !S.heat; heatBtn.setAttribute('aria-pressed', S.heat ? 'true' : 'false'); saveState(); renderView(); });
    if (!a.inMemory) bar.append(heatBtn);
    const copyTsv = h('button', { type: 'button', 'aria-label': 'Copy the selected cells as tab-separated text' }, 'Copy TSV');
    const copyPy = h('button', { type: 'button', 'aria-label': 'Copy the selected cells as a Python list' }, 'Copy as Python list');
    copyTsv.addEventListener('click', () => copySelection('tsv'));
    copyPy.addEventListener('click', () => copySelection('python'));
    bar.append(copyTsv, copyPy);
    const gr = h('input', { type: 'number', min: 0, step: 1, 'aria-label': 'Go to row index', placeholder: 'row' });
    const gc = h('input', { type: 'number', min: 0, step: 1, 'aria-label': 'Go to column index', placeholder: 'col' });
    const go = () => {
      if (!S.grid) return;
      const r = gr.value === '' ? null : Number(gr.value), c = gc.value === '' ? null : Number(gc.value);
      S.grid.goTo(r, c);
    };
    for (const i of [gr, gc]) i.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    const gb = h('button', { type: 'button', 'aria-label': 'Go to the entered row and column' }, 'Go');
    gb.addEventListener('click', go);
    bar.append(h('span', { class: 'group' }, 'Go to ', gr, gc, gb));
    return bar;
  }

  function buildAxes() {
    const a = S.arr;
    const box = h('div', { class: 'axes', role: 'group', 'aria-label': 'Slice controls' });
    const n = a.ndim;
    if (n < 2) return box;
    const opts = (sel, allowNone) => {
      const s = h('select');
      if (allowNone) s.append(h('option', { value: 'none', text: 'none' }));
      for (let i = 0; i < n; i++) s.append(h('option', { value: String(i), text: 'axis ' + i + ' (size ' + a.shape[i] + ')' }));
      s.value = sel === null ? 'none' : String(sel);
      return s;
    };
    const rs = opts(S.rowAxis, false), cs = opts(S.colAxis, false);
    rs.setAttribute('aria-label', 'Row axis'); cs.setAttribute('aria-label', 'Column axis');
    const onAxis = (changed) => {
      let r = Number(rs.value), c = Number(cs.value);
      if (r === c) { if (changed === 'row') c = S.rowAxis; else r = S.colAxis; }
      S.rowAxis = r; S.colAxis = c;
      saveState(); buildShellAxesOnly();
    };
    rs.addEventListener('change', () => onAxis('row'));
    cs.addEventListener('change', () => onAxis('col'));
    box.append(h('label', null, 'Rows ', rs), h('label', null, 'Columns ', cs));
    for (let ax = 0; ax < n; ax++) {
      if (ax === S.rowAxis || ax === S.colAxis) continue;
      const size = a.shape[ax];
      const cur = clamp(S.fixed[ax] || 0, 0, Math.max(0, size - 1));
      S.fixed[ax] = cur;
      const num = h('input', { type: 'number', min: 0, max: Math.max(0, size - 1), step: 1, 'aria-label': 'Index along axis ' + ax });
      const rng = h('input', { type: 'range', min: 0, max: Math.max(0, size - 1), step: 1, 'aria-label': 'Slider for index along axis ' + ax });
      num.value = String(cur); rng.value = String(cur);
      const set = (v) => {
        const x = clamp(Math.round(Number(v)), 0, Math.max(0, size - 1));
        if (isNaN(x)) return;
        S.fixed[ax] = x; num.value = String(x); rng.value = String(x);
        saveState(); sliceChanged();
      };
      num.addEventListener('input', () => { if (num.value !== '') set(num.value); });
      rng.addEventListener('input', () => set(rng.value));
      box.append(h('span', { class: 'axis-ctl' }, h('span', { text: 'axis ' + ax + ' index' }), num, rng, h('span', { class: 'rng', text: '0 to ' + Math.max(0, size - 1) })));
    }
    return box;
  }

  function buildShellAxesOnly() {
    const old = app.querySelector('.axes');
    const fresh = buildAxes();
    old.replaceWith(fresh);
    S.epochSlice = (S.epochSlice || 0) + 1;
    renderView();
  }

  // ---------------------------------------------------------------- slice
  function sliceReq() {
    return { rowAxis: S.rowAxis, colAxis: S.colAxis, fixed: S.fixed };
  }
  function sliceDims() {
    const a = S.arr;
    return {
      nr: S.rowAxis === null ? 1 : a.shape[S.rowAxis],
      nc: S.colAxis === null ? 1 : a.shape[S.colAxis],
    };
  }
  function sliceChanged() {
    S.epochSlice = (S.epochSlice || 0) + 1;
    if (S.heat) renderView();
    else if (S.grid) S.grid.reset();
  }
  function refreshValues() {
    if (S.grid) S.grid.refresh();
    if (S.heatView) S.heatView.refreshText();
  }
  function sliceLabel() {
    const a = S.arr;
    if (a.ndim === 0) return 'a[()]';
    const parts = [];
    for (let ax = 0; ax < a.ndim; ax++) parts.push(ax === S.rowAxis || ax === S.colAxis ? ':' : String(S.fixed[ax] || 0));
    return 'a[' + parts.join(', ') + ']';
  }

  function renderView() {
    const view = document.getElementById('view');
    view.textContent = '';
    if (S.heatView) S.heatView.destroy();
    S.grid = null; S.heatView = null;
    const a = S.arr;
    if (a.count === 0) {
      view.append(h('div', { class: 'empty-msg' }, 'Empty array, shape ' + shapeText(a.shape) + ': there are no values to show.'));
      setStatus('');
      return;
    }
    if (a.ndim === 0) {
      const out = h('output', { class: 'scalar', 'aria-label': 'Value of the 0-d array' }, '…');
      view.append(out);
      request({ type: 'slice', req: { rowStart: 0, rowCount: 1, colStart: 0, colCount: 1 } }, (m) => {
        if (m.type === 'slice') out.textContent = cellFormatter(a)(m.values[0][0]);
        else out.textContent = m.message;
      });
      return;
    }
    if (S.heat) { S.heatView = makeHeat(view); return; }
    S.grid = makeGrid(view);
  }

  // ---------------------------------------------------------------- grid
  function makeGrid(host) {
    const a = S.arr;
    const structCols = !!a.dtype.fields && S.colAxis === null;
    const fieldNames = structCols ? a.dtype.fields.map((f) => f.name) : null;
    const dims = sliceDims();
    const nr = dims.nr;
    const nc = structCols ? a.dtype.fields.length : dims.nc;
    const fmtFor = (c) => (structCols ? cellFormatter(a, c) : cellFormatter(a));
    const fmts = [];
    const getFmt = (c) => { const k = structCols ? c : 0; return fmts[k] || (fmts[k] = fmtFor(c)); };

    const sc = h('div', { class: 'scroller', tabindex: '0', role: 'grid', 'aria-label': 'Array values, ' + sliceLabel(), 'aria-rowcount': String(nr + 1), 'aria-colcount': String(nc + 1) });
    const spacer = h('div', { class: 'spacer' });
    const vp = h('div', { class: 'vp' });
    sc.append(vp, spacer);
    host.append(sc);

    // metrics
    const probe = h('span', { text: '0000000000', class: 'vp' });
    probe.style.position = 'absolute'; probe.style.visibility = 'hidden';
    sc.append(probe);
    const charW = Math.max(6, probe.getBoundingClientRect().width / 10 || 8);
    probe.remove();
    const HDR_H = ROW_H;
    // Row and column labels (DataFrame index and column names) belong to axis 0 and axis 1 of the table.
    const labelsFor = (ax) => (ax === 0 ? a.rowLabels : ax === 1 ? a.colLabels : null) || null;
    const rowLabels = structCols ? null : labelsFor(S.rowAxis);
    const colLabels = structCols ? null : labelsFor(S.colAxis);
    const longest = (arr) => { let n = 0; if (arr) for (let i = 0; i < Math.min(arr.length, 2000); i++) n = Math.max(n, String(arr[i]).length); return Math.min(n, 24); };
    const rowChars = rowLabels ? Math.max(longest(rowLabels), String(Math.max(nr - 1, 0)).length) : String(Math.max(nr - 1, 0)).length;
    const rowHdrW = Math.max(44, Math.ceil((rowChars + 2) * charW) + 8);
    const rowText = (r) => (rowLabels && rowLabels[r] !== undefined ? String(rowLabels[r]) : String(r));
    const colText = (c) => (colLabels && colLabels[c] !== undefined ? String(colLabels[c]) : (a.ndim === 1 ? (a.valueLabel || 'value') : String(c)));
    function initialChars() {
      const dt = a.dtype;
      if (structCols) return 14;
      switch (dt.kind) {
        case 'b': return 5;
        case 'i': case 'u': return Math.ceil(dt.size * 2.5) + 1;
        case 'f': return S.precision !== null ? S.precision + 7 : (dt.size === 8 ? 12 : 10);
        case 'c': return dt.size === 16 ? 26 : 20;
        case 'S': return Math.min(dt.size, 24) + 1;
        case 'U': return Math.min(dt.size / 4, 24) + 1;
        case 'M': return 22;
        case 'm': return 10;
        default: return 16;
      }
    }
    let colChars = Math.max(initialChars(), String(Math.max(nc - 1, 0)).length + 1, structCols ? Math.min(MAX_COL_CHARS, Math.max(...fieldNames.map((s) => s.length)) + 1) : 4, colLabels ? longest(colLabels) + 1 : 0, a.ndim === 1 && a.valueLabel ? Math.min(MAX_COL_CHARS, a.valueLabel.length + 1) : 0);
    const colW = () => Math.ceil((colChars + 2) * charW);

    let win = null;            // {r0, c0, rows, cols, values}
    let inflight = null;       // {key}
    let focus = { r: 0, c: 0 }, anchor = { r: 0, c: 0 };
    let hasFocus = false;
    let raf = 0;
    let slice = S.epochSlice = (S.epochSlice || 0) + 1;
    const epoch = S.epoch;
    const stale = () => epoch !== S.epoch || slice !== S.epochSlice || S.grid !== api;

    const axisMap = (n, cell, pos, view, hdr) => {
      const total = n * cell;
      if (total <= MAX_PX) { const first = Math.floor(pos / cell); return { first, off: -(pos - first * cell) }; }
      const vis = Math.max(1, Math.floor((view - hdr) / cell));
      const maxScroll = MAX_PX + hdr - view;
      const frac = maxScroll > 0 ? Math.min(1, pos / maxScroll) : 0;
      return { first: Math.round(frac * Math.max(0, n - vis)), off: 0 };
    };
    const axisPos = (n, cell, first, view, hdr) => {
      const total = n * cell;
      if (total <= MAX_PX) return first * cell;
      const vis = Math.max(1, Math.floor((view - hdr) / cell));
      const maxScroll = MAX_PX + hdr - view;
      return Math.max(0, n - vis) > 0 ? (first / Math.max(0, n - vis)) * maxScroll : 0;
    };

    function layout() {
      const W = sc.clientWidth, H = sc.clientHeight;
      vp.style.width = W + 'px'; vp.style.height = H + 'px';
      spacer.style.width = Math.min(nc * colW(), MAX_PX) + rowHdrW + 'px';
      spacer.style.height = Math.min(nr * ROW_H, MAX_PX) + HDR_H + 'px';
      return { W, H };
    }

    function geometry() {
      const { W, H } = layout();
      const rm = axisMap(nr, ROW_H, sc.scrollTop, H, HDR_H);
      const cm = axisMap(nc, colW(), sc.scrollLeft, W, rowHdrW);
      const rowsVis = Math.max(1, Math.ceil((H - HDR_H) / ROW_H) + 1);
      const colsVis = Math.max(1, Math.ceil((W - rowHdrW) / colW()) + 1);
      return { W, H, rm, cm, rowsVis, colsVis };
    }

    function requestWindow(r0, r1, c0, c1) {
      const key = [slice, r0, r1, c0, c1].join(':');
      if (inflight && inflight.key === key) return;
      inflight = { key };
      const isz = Math.max(1, a.itemSize);
      const budget = Math.max(64, Math.floor((6 * 1024 * 1024) / isz));
      const rv = r1 - r0, cv = c1 - c0;
      let mr = Math.max(rv, 8), mc = Math.max(cv, 4);
      let rr0 = Math.max(0, r0 - mr), rr1 = Math.min(nr, r1 + mr);
      let cc0 = Math.max(0, c0 - mc), cc1 = Math.min(nc, c1 + mc);
      if ((rr1 - rr0) * (cc1 - cc0) > Math.min(budget, 60000)) { rr0 = r0; rr1 = r1; cc0 = c0; cc1 = c1; }
      if ((rr1 - rr0) * (cc1 - cc0) > budget) { rr1 = Math.max(r1, rr0 + 1, rr0 + Math.floor(budget / Math.max(1, cc1 - cc0))); }
      const req = { ...sliceReq(), rowStart: rr0, rowCount: rr1 - rr0, colStart: structCols ? 0 : cc0, colCount: structCols ? 1 : cc1 - cc0 };
      const myKey = key;
      request({ type: 'slice', req }, (m) => {
        if (stale()) return;
        if (inflight && inflight.key === myKey) inflight = null;
        if (m.type === 'error') { setStatus('Error: ' + m.message); return; }
        win = { r0: m.rowStart, c0: structCols ? 0 : m.colStart, rows: m.rows, cols: structCols ? nc : m.cols, values: m.values };
        render();
      });
    }

    function valueAt(r, c) {
      if (!win || r < win.r0 || r >= win.r0 + win.rows) return undefined;
      if (structCols) { const rec = win.values[r - win.r0][0]; return rec === undefined ? undefined : rec[c]; }
      if (c < win.c0 || c >= win.c0 + win.cols) return undefined;
      return win.values[r - win.r0][c - win.c0];
    }

    function render() {
      raf = 0;
      const g = geometry();
      const r0 = g.rm.first, c0 = g.cm.first;
      const r1 = Math.min(nr, r0 + g.rowsVis), c1 = Math.min(nc, c0 + g.colsVis);
      if (!win || r0 < win.r0 || r1 > win.r0 + win.rows || (!structCols && (c0 < win.c0 || c1 > win.c0 + win.cols))) requestWindow(r0, r1, c0, c1);
      const frag = document.createDocumentFragment();
      const cw = colW();
      const x0 = rowHdrW + g.cm.off, y0 = HDR_H + g.rm.off;
      const sel = selRange();
      let grew = false;
      const hdrRow = h('div', { class: 'row', role: 'row', 'aria-rowindex': '1' });
      const corner = h('div', { class: 'hdr corner', role: 'columnheader', 'aria-label': 'Row and column indices' });
      corner.style.left = '0px'; corner.style.top = '0px'; corner.style.width = rowHdrW + 'px';
      hdrRow.append(corner);
      frag.append(hdrRow);
      for (let c = c0; c < c1; c++) {
        const hd = h('div', { class: 'hdr' + (hasFocus && focus.c === c ? ' active' : ''), role: 'columnheader', 'aria-colindex': String(c + 2), text: structCols ? fieldNames[c] : colText(c), title: structCols ? fieldNames[c] + ' (' + a.dtype.fields[c].dtype + ')' : colText(c) });
        hd.style.left = x0 + (c - c0) * cw + 'px'; hd.style.top = '0px'; hd.style.width = cw + 'px';
        hdrRow.append(hd);
      }
      for (let r = r0; r < r1; r++) {
        const y = y0 + (r - r0) * ROW_H;
        const rowEl = h('div', { class: 'row', role: 'row', 'aria-rowindex': String(r + 2) });
        const rh = h('div', { class: 'hdr rowhead' + (hasFocus && focus.r === r ? ' active' : ''), role: 'rowheader', text: rowText(r), title: rowText(r) });
        rh.style.left = '0px'; rh.style.top = y + 'px'; rh.style.width = rowHdrW + 'px';
        rowEl.append(rh);
        frag.append(rowEl);
        for (let c = c0; c < c1; c++) {
          const v = valueAt(r, c);
          let text = '…', num = false;
          if (v !== undefined) {
            text = getFmt(c)(v);
            num = typeof v === 'number' || (typeof v === 'object' && !Array.isArray(v)) || (typeof v === 'string' && a.dtype.kind !== 'S' && a.dtype.kind !== 'U' && a.dtype.kind !== 'M' && a.dtype.kind !== 'O' && !a.dtype.fields);
            if (text.length > colChars && colChars < MAX_COL_CHARS) { colChars = Math.min(MAX_COL_CHARS, text.length); grew = true; }
          }
          const inSel = sel && r >= sel.r0 && r <= sel.r1 && c >= sel.c0 && c <= sel.c1;
          const isFocus = hasFocus && focus.r === r && focus.c === c;
          const cell = h('div', { class: 'cell' + (num ? ' num' : '') + (inSel ? ' sel' : '') + (isFocus ? ' focus' : '') + (v === undefined ? ' pending' : ''), role: 'gridcell', id: 'cell-' + r + '-' + c, 'aria-colindex': String(c + 2), 'aria-selected': inSel ? 'true' : 'false', text });
          cell.dataset.r = String(r); cell.dataset.c = String(c);
          if (v !== undefined && typeof v !== 'object') cell.title = String(v);
          cell.style.left = x0 + (c - c0) * cw + 'px'; cell.style.top = y + 'px'; cell.style.width = cw + 'px';
          rowEl.append(cell);
        }
      }
      vp.textContent = '';
      vp.append(frag);
      if (hasFocus) sc.setAttribute('aria-activedescendant', 'cell-' + focus.r + '-' + focus.c);
      if (grew) schedule();
    }
    function schedule() { if (!raf) raf = requestAnimationFrame(render); }

    function selRange() {
      if (!hasFocus) return null;
      return { r0: Math.min(anchor.r, focus.r), r1: Math.max(anchor.r, focus.r), c0: Math.min(anchor.c, focus.c), c1: Math.max(anchor.c, focus.c) };
    }

    function updateStatus() {
      if (!hasFocus) { setStatus(sliceLabel() + '  rows ' + nr.toLocaleString('en-US') + (a.ndim > 1 || structCols ? ', columns ' + nc.toLocaleString('en-US') : '')); return; }
      const v = valueAt(focus.r, focus.c);
      const sel = selRange();
      const n = (sel.r1 - sel.r0 + 1) * (sel.c1 - sel.c0 + 1);
      const pos = structCols ? '[' + focus.r + '].' + fieldNames[focus.c] : (a.ndim === 1 ? '[' + focus.r + ']' : '[' + focus.r + ', ' + focus.c + ']');
      setStatus(pos + ' = ' + (v === undefined ? 'loading…' : fullText(v)) + (n > 1 ? '   (' + n.toLocaleString('en-US') + ' cells selected)' : ''));
    }

    function scrollTo(r, c) {
      const g = geometry();
      const rowsFull = Math.max(1, Math.floor((g.H - HDR_H) / ROW_H));
      const colsFull = Math.max(1, Math.floor((g.W - rowHdrW) / colW()));
      let first = g.rm.first, cfirst = g.cm.first;
      if (r !== null) { if (r < first) first = r; else if (r >= first + rowsFull) first = r - rowsFull + 1; }
      if (c !== null) { if (c < cfirst) cfirst = c; else if (c >= cfirst + colsFull) cfirst = c - colsFull + 1; }
      sc.scrollTop = axisPos(nr, ROW_H, Math.max(0, first), g.H, HDR_H);
      sc.scrollLeft = axisPos(nc, colW(), Math.max(0, cfirst), g.W, rowHdrW);
    }

    function moveFocus(r, c, extend) {
      focus = { r: clamp(r, 0, nr - 1), c: clamp(c, 0, nc - 1) };
      if (!extend) anchor = { ...focus };
      hasFocus = true;
      scrollTo(focus.r, focus.c);
      render();
      updateStatus();
    }

    sc.addEventListener('scroll', schedule, { passive: true });
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(schedule).observe(sc);
    sc.addEventListener('focus', () => { if (!hasFocus) { hasFocus = true; focus = { r: 0, c: 0 }; anchor = { r: 0, c: 0 }; } render(); updateStatus(); });
    let dragging = false;
    const cellOf = (e) => { const t = e.target.closest && e.target.closest('.cell'); return t ? { r: Number(t.dataset.r), c: Number(t.dataset.c) } : null; };
    sc.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      const p = cellOf(e);
      if (!p) return;
      sc.focus();
      focus = p; if (!e.shiftKey) anchor = { ...p };
      hasFocus = true; dragging = true; render(); updateStatus();
    });
    sc.addEventListener('mousemove', (e) => {
      if (!dragging || !(e.buttons & 1)) { dragging = false; return; }
      const p = cellOf(e);
      if (p && (p.r !== focus.r || p.c !== focus.c)) { focus = p; render(); updateStatus(); }
    });
    window.addEventListener('mouseup', () => { dragging = false; });
    sc.addEventListener('keydown', (e) => {
      if (!hasFocus) { hasFocus = true; focus = { r: 0, c: 0 }; anchor = { r: 0, c: 0 }; }
      const g = geometry();
      const page = Math.max(1, Math.floor((g.H - HDR_H) / ROW_H) - 1);
      const mod = e.ctrlKey || e.metaKey;
      let handled = true;
      switch (e.key) {
        case 'ArrowDown': moveFocus(focus.r + (mod ? nr : 1), focus.c, e.shiftKey); break;
        case 'ArrowUp': moveFocus(focus.r - (mod ? nr : 1), focus.c, e.shiftKey); break;
        case 'ArrowRight': moveFocus(focus.r, focus.c + (mod ? nc : 1), e.shiftKey); break;
        case 'ArrowLeft': moveFocus(focus.r, focus.c - (mod ? nc : 1), e.shiftKey); break;
        case 'PageDown': moveFocus(focus.r + page, focus.c, e.shiftKey); break;
        case 'PageUp': moveFocus(focus.r - page, focus.c, e.shiftKey); break;
        case 'Home': moveFocus(mod ? 0 : focus.r, 0, e.shiftKey); break;
        case 'End': moveFocus(mod ? nr - 1 : focus.r, nc - 1, e.shiftKey); break;
        case 'a': case 'A':
          if (mod) { anchor = { r: 0, c: 0 }; moveFocus(nr - 1, nc - 1, true); } else handled = false;
          break;
        case 'c': case 'C':
          if (mod) copySelection('tsv'); else handled = false;
          break;
        default: handled = false;
      }
      if (handled) e.preventDefault();
    });

    const api = {
      reset() { win = null; inflight = null; slice = S.epochSlice; hasFocus = false; sc.removeAttribute('aria-activedescendant'); sc.setAttribute('aria-label', 'Array values, ' + sliceLabel()); sc.scrollTop = 0; sc.scrollLeft = 0; render(); updateStatus(); },
      refresh() { fmts.length = 0; render(); updateStatus(); },
      goTo(r, c) {
        if ((r !== null && (isNaN(r) || r < 0)) || (c !== null && (isNaN(c) || c < 0))) return;
        moveFocus(r === null ? (hasFocus ? focus.r : 0) : Math.floor(r), c === null ? (hasFocus ? focus.c : 0) : Math.floor(c), false);
        sc.focus();
      },
      selection() {
        const s = selRange();
        if (s) return { rowStart: s.r0, rowCount: s.r1 - s.r0 + 1, colStart: structCols ? 0 : s.c0, colCount: structCols ? 1 : s.c1 - s.c0 + 1 };
        const g = geometry();
        return { rowStart: g.rm.first, rowCount: Math.min(g.rowsVis - 1, nr - g.rm.first), colStart: structCols ? 0 : g.cm.first, colCount: structCols ? 1 : Math.min(g.colsVis - 1, nc - g.cm.first) };
      },
    };
    requestAnimationFrame(() => { render(); updateStatus(); });
    return api;
  }

  // ---------------------------------------------------------------- copy
  function copySelection(format) {
    if (S.heat || !S.grid) { setStatus('Switch to the grid to copy cells.'); return; }
    const sel = S.grid.selection();
    if (!(sel.rowCount > 0 && sel.colCount > 0)) return;
    setStatus('Copying…');
    request({ type: 'copy', format, req: { ...sliceReq(), ...sel } }, (m) => {
      if (m.type === 'error') setStatus('Copy failed: ' + m.message);
      // on success the host answers with type "copied" (handled in onCopied)
    });
    S.copyCells = sel.rowCount * sel.colCount;
  }
  function onCopied(m) {
    setStatus('Copied ' + (S.copyCells || '') + ' cell' + (S.copyCells === 1 ? '' : 's') + ' as ' + (m.format === 'python' ? 'a Python list' : 'tab-separated text') + '.');
  }

  // ---------------------------------------------------------------- heatmap
  function heatColor(t) { // single hue sequential scale: light to dark blue
    const L = 0.96 - 0.74 * t;                 // lightness 96% -> 22%
    const Sat = 0.7;
    const hue = 215;
    const C = (1 - Math.abs(2 * L - 1)) * Sat;
    const hp = hue / 60, X = C * (1 - Math.abs((hp % 2) - 1));
    let r = 0, g = 0, b = 0;
    if (hp < 1) { r = C; g = X; } else if (hp < 2) { r = X; g = C; } else if (hp < 3) { g = C; b = X; } else if (hp < 4) { g = X; b = C; } else if (hp < 5) { r = X; b = C; } else { r = C; b = X; }
    const m = L - C / 2;
    return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
  }

  function makeHeat(host) {
    const a = S.arr;
    const wrap = h('div', { class: 'heat-wrap' });
    const box = h('div', { class: 'heat-box' });
    const canvas = h('canvas', { tabindex: '0', role: 'img', 'aria-label': 'Heatmap of ' + sliceLabel() + ', loading' });
    const cursor = h('div', { class: 'heat-cursor' });
    cursor.hidden = true;
    box.append(canvas, cursor);
    const legend = h('div', { class: 'legend' });
    const note = h('div', { class: 'legend', role: 'status' }, 'Loading heatmap…');
    wrap.append(legend, note, box);   // legend first: it stays in view when the picture is taller than the pane
    host.append(wrap);
    const tip = h('div', { class: 'tip', role: 'tooltip' });
    tip.hidden = true;
    document.body.append(tip);
    const epoch = S.epoch; const slice = S.epochSlice;
    let data = null, scale = 1, cur = { r: 0, c: 0 };
    const api = { refreshText() { if (data) { buildLegend(); updateTip(); } }, destroy() { tip.remove(); } };
    const dead = () => epoch !== S.epoch || S.heatView !== api;

    const fmtVal = (v) => {
      if (v === null) return 'NaN / Inf / missing';
      if (a.dtype.kind === 'f' || a.dtype.kind === 'c') return fmtFloat(v, a.dtype.floatBits || 64);
      return Number.isInteger(v) ? String(v) : fmtStat(v);
    };

    function paint() {
      const { rows, cols, min, max } = data;
      canvas.width = cols; canvas.height = rows;
      const ctx = canvas.getContext('2d');
      const img = ctx.createImageData(cols, rows);
      const span = max - min;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = data.data[r * cols + c];
          const o = (r * cols + c) * 4;
          if (v === null) {
            const on = ((r + c) % 4) < 2;
            img.data[o] = 128; img.data[o + 1] = 128; img.data[o + 2] = 128; img.data[o + 3] = on ? 255 : 0;
          } else {
            const t = span > 0 ? (v - min) / span : 0.5;
            const [R, G, B] = heatColor(t);
            img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255;
          }
        }
      }
      ctx.putImageData(img, 0, 0);
      fit();
    }
    function fit() {
      if (!data) return;
      const availW = Math.max(100, wrap.clientWidth - 30), availH = Math.max(100, wrap.clientHeight - 90);
      scale = Math.max(1, Math.min(Math.floor(availW / data.cols), Math.floor(availH / data.rows), 24));
      canvas.style.width = data.cols * scale + 'px';
      canvas.style.height = data.rows * scale + 'px';
      placeCursor();
    }
    function buildLegend() {
      legend.textContent = '';
      const { min, max } = data;
      const bar = h('canvas', { width: 200, height: 14, 'aria-hidden': 'true' });
      const ctx = bar.getContext('2d');
      for (let x = 0; x < 200; x++) { const [R, G, B] = heatColor(x / 199); ctx.fillStyle = `rgb(${R},${G},${B})`; ctx.fillRect(x, 0, 1, 14); }
      const hatch = h('canvas', { width: 14, height: 14, 'aria-hidden': 'true' });
      const hc = hatch.getContext('2d'); hc.fillStyle = 'rgb(128,128,128)';
      for (let y = 0; y < 14; y++) for (let x = 0; x < 14; x++) if (((x + y) % 4) < 2) hc.fillRect(x, y, 1, 1);
      legend.append(h('span', { text: 'min ' + (min === null ? 'n/a' : fmtVal(min)) }), bar, h('span', { text: 'max ' + (max === null ? 'n/a' : fmtVal(max)) }), hatch, h('span', { text: 'hatched: NaN, Inf or missing' }));
      note.textContent = sliceLabel() + ': ' + data.nr.toLocaleString('en-US') + ' x ' + data.nc.toLocaleString('en-US') + (data.rowStep > 1 || data.colStep > 1 ? ', sampled every ' + data.rowStep + ' row(s) and ' + data.colStep + ' column(s) (at most 512 x 512 points)' : ', every value shown');
      canvas.setAttribute('aria-label', 'Heatmap of ' + sliceLabel() + ', minimum ' + (min === null ? 'n/a' : fmtVal(min)) + ', maximum ' + (max === null ? 'n/a' : fmtVal(max)) + '. Use the arrow keys to read values.');
    }
    function indexText(r, c) {
      const rr = r * data.rowStep, cc = c * data.colStep;
      return (a.ndim === 1 ? '[' + rr + ']' : '[' + rr + ', ' + cc + ']');
    }
    function valueText(r, c) { return indexText(r, c) + ' = ' + fmtVal(data.data[r * data.cols + c]); }
    let tipPos = null;
    function updateTip() {
      if (!tipPos || !data) { tip.hidden = true; return; }
      tip.textContent = valueText(tipPos.r, tipPos.c);
      tip.hidden = false;
      tip.style.left = Math.min(window.innerWidth - 20, tipPos.x + 14) + 'px';
      tip.style.top = tipPos.y + 14 + 'px';
    }
    canvas.addEventListener('pointermove', (e) => {
      if (!data) return;
      const rect = canvas.getBoundingClientRect();
      const c = clamp(Math.floor((e.clientX - rect.left) / scale), 0, data.cols - 1), r = clamp(Math.floor((e.clientY - rect.top) / scale), 0, data.rows - 1);
      tipPos = { r, c, x: e.clientX, y: e.clientY };
      updateTip();
    });
    canvas.addEventListener('pointerleave', () => { tipPos = null; tip.hidden = true; });
    function placeCursor() {
      if (!data || cursor.hidden) return;
      cursor.style.left = cur.c * scale - 1 + 'px'; cursor.style.top = cur.r * scale - 1 + 'px';
      cursor.style.width = scale + 2 + 'px'; cursor.style.height = scale + 2 + 'px';
    }
    canvas.addEventListener('keydown', (e) => {
      if (!data) return;
      const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
      if (!d) return;
      e.preventDefault();
      cur = { r: clamp(cur.r + d[0], 0, data.rows - 1), c: clamp(cur.c + d[1], 0, data.cols - 1) };
      cursor.hidden = false; placeCursor();
      setStatus(valueText(cur.r, cur.c));
    });
    canvas.addEventListener('focus', () => { cursor.hidden = false; placeCursor(); setStatus(data ? valueText(cur.r, cur.c) : ''); });
    canvas.addEventListener('blur', () => { cursor.hidden = true; });
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(fit).observe(wrap);

    setStatus('Loading heatmap…');
    request({ type: 'heatmap', req: sliceReq() }, (m) => {
      if (dead() || slice !== S.epochSlice) return;
      if (m.type === 'error') { note.textContent = 'Heatmap failed: ' + m.message; setStatus(''); return; }
      data = m;
      buildLegend(); paint();
      setStatus(sliceLabel() + ' heatmap, ' + m.rows + ' x ' + m.cols + ' points');
    });
    return api;
  }

  // ---------------------------------------------------------------- statistics
  function initStats() {
    S.stats = { state: 'idle' };
    const a = S.arr;
    if (a.numeric && a.autoStats && a.count > 0) startStats(); else renderStats();
  }
  function startStats() {
    const ep = S.epoch;
    S.stats = { state: 'running', fraction: 0, phase: 'statistics' };
    renderStats();
    const id = request({ type: 'stats' }, (m) => {
      if (ep !== S.epoch) return;
      if (m.type === 'statsProgress') { S.stats.fraction = m.fraction; S.stats.phase = m.phase; updateProgress(); }
      else if (m.type === 'stats') { S.stats = { state: 'done', stats: m.stats }; renderStats(); }
      else if (m.type === 'statsCancelled') { S.stats = { state: 'cancelled' }; renderStats(); }
      else if (m.type === 'error') { S.stats = { state: 'error', message: m.message }; renderStats(); }
    });
    S.stats.id = id;
  }
  function updateProgress() {
    const p = document.getElementById('stats-progress'), t = document.getElementById('stats-pct');
    if (!p) return;
    p.value = S.stats.fraction;
    t.textContent = Math.round(S.stats.fraction * 100) + '% (' + (S.stats.phase === 'histogram' ? 'histogram pass' : 'statistics pass') + ')';
  }
  function renderStats() {
    const box = document.getElementById('stats');
    if (!box) return;
    box.textContent = '';
    const a = S.arr, st = S.stats;
    const head = h('div', { class: 'head' }, h('h2', { text: 'Statistics' + (a.dtype.kind === 'c' ? ' (of magnitudes)' : '') }));
    box.append(head);
    if (a.count === 0) { head.append('Empty array.'); return; }
    if (!a.numeric) { head.append(a.dtype.fields ? 'Not available for structured arrays.' : 'Not available for ' + a.dtype.words.split(',')[0] + ' arrays.'); return; }
    if (st.state === 'idle' && a.statsPerColumn) { head.append(h('span', { text: 'Statistics are per column: pick a column in the Arrays list at the left.' })); return; }
    if (st.state === 'idle') {
      const b = h('button', { type: 'button', 'aria-label': 'Compute statistics for the whole array' }, 'Compute statistics');
      b.addEventListener('click', startStats);
      head.append(b, h('span', { text: 'Reads the whole array (' + formatBytes(a.dataBytes) + ') once or twice.' }));
    } else if (st.state === 'running') {
      const p = h('progress', { id: 'stats-progress', max: 1, value: st.fraction, 'aria-label': 'Statistics progress' });
      const t = h('span', { id: 'stats-pct', 'aria-live': 'off' });
      const c = h('button', { type: 'button', 'aria-label': 'Cancel statistics' }, 'Cancel');
      c.addEventListener('click', () => { vscode.postMessage({ type: 'cancel', target: st.id }); c.disabled = true; });
      head.append(p, t, c);
      updateProgress();
    } else if (st.state === 'cancelled') {
      const b = h('button', { type: 'button' }, 'Compute statistics');
      b.addEventListener('click', startStats);
      head.append('Cancelled. ', b);
    } else if (st.state === 'error') {
      head.append('Failed: ' + st.message);
    } else if (st.state === 'done') {
      const s = st.stats;
      const raw = a.dtype.kind === 'M' || a.dtype.kind === 'm';
      const dl = h('dl');
      const row = (k, v) => { dl.append(h('dt', { text: k }), h('dd', { text: v })); };
      row('Count', fmtStat(s.count));
      row('Min', fmtStat(s.min)); row('Max', fmtStat(s.max));
      row('Mean', fmtStat(s.mean)); row('Std dev', fmtStat(s.std));
      row('NaN', fmtStat(s.nan)); row('Inf (+/-)', fmtStat(s.inf) + ' (' + fmtStat(s.posInf) + ' / ' + fmtStat(s.negInf) + ')');
      row('Zeros', fmtStat(s.zeros));
      const grid = h('div', { class: 'stat-grid' }, dl);
      if (s.histogram) grid.append(buildHist(s));
      box.append(grid);
      const notes = [];
      notes.push('Min, max, mean and standard deviation cover the ' + fmtStat(s.finite) + ' finite values (population standard deviation).');
      if (raw) notes.push('Datetime and timedelta values are shown as raw integers in the array unit.');
      if (a.dtype.kind === 'i' || a.dtype.kind === 'u') if (a.dtype.size === 8) notes.push('64-bit integers are summarised as double-precision numbers, so values beyond 2^53 are approximate.');
      box.append(h('p', { text: notes.join(' ') }));
    }
  }
  function buildHist(s) {
    const hist = s.histogram;
    const W = 480, Hh = 110;
    const canvas = h('canvas', { width: W, height: Hh, role: 'img', tabindex: '0', 'aria-label': 'Histogram with 64 bins from ' + fmtStat(hist.lo) + ' to ' + fmtStat(hist.hi) + '; the data table below lists every bin.' });
    const hover = h('div', { class: 'hover', 'aria-live': 'polite' });
    const maxC = Math.max(...hist.counts);
    const bw = W / hist.counts.length;
    let active = -1;
    function draw() {
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, W, Hh);
      const fill = cssVar('--vscode-charts-blue', cssVar('--vscode-button-background', '#3794ff'));
      const fg = cssVar('--vscode-editor-foreground', '#888');
      hist.counts.forEach((c, i) => {
        const bh = maxC ? Math.round((c / maxC) * (Hh - 4)) : 0;
        ctx.fillStyle = fill;
        ctx.fillRect(i * bw + 0.5, Hh - bh, Math.max(1, bw - 1), bh);
        if (i === active) { ctx.strokeStyle = fg; ctx.lineWidth = 2; ctx.strokeRect(i * bw + 1, Hh - bh + 1, Math.max(1, bw - 2), Math.max(0, bh - 1)); }
      });
    }
    const describeBin = (i) => 'bin ' + (i + 1) + ': [' + fmtStat(hist.edges[i]) + ', ' + fmtStat(hist.edges[i + 1]) + (i === hist.counts.length - 1 ? ']' : ')') + ' count ' + hist.counts[i].toLocaleString('en-US');
    canvas.addEventListener('pointermove', (e) => {
      const rect = canvas.getBoundingClientRect();
      active = clamp(Math.floor(((e.clientX - rect.left) / rect.width) * hist.counts.length), 0, hist.counts.length - 1);
      hover.textContent = describeBin(active); draw();
    });
    canvas.addEventListener('pointerleave', () => { active = -1; hover.textContent = ''; draw(); });
    canvas.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      active = clamp((active < 0 ? 0 : active) + (e.key === 'ArrowRight' ? 1 : -1), 0, hist.counts.length - 1);
      hover.textContent = describeBin(active); draw();
    });
    canvas.addEventListener('blur', () => { active = -1; draw(); });
    draw();
    redrawHooks.push(draw);
    const table = h('table');
    table.append(h('thead', null, h('tr', null, h('th', { text: 'Bin', scope: 'col' }), h('th', { text: 'Range', scope: 'col' }), h('th', { text: 'Count', scope: 'col' }))));
    const body = h('tbody');
    hist.counts.forEach((c, i) => body.append(h('tr', null, h('td', { text: String(i + 1) }), h('td', { text: '[' + fmtStat(hist.edges[i]) + ', ' + fmtStat(hist.edges[i + 1]) + (i === hist.counts.length - 1 ? ']' : ')') }), h('td', { text: String(c) }))));
    table.append(body);
    return h('div', { class: 'hist' }, canvas,
      h('div', { class: 'ends' }, h('span', { text: fmtStat(hist.lo) }), h('span', { text: 'tallest bin: ' + maxC.toLocaleString('en-US') }), h('span', { text: fmtStat(hist.hi) })),
      hover, h('details', null, h('summary', { text: 'Histogram data (64 bins)' }), table));
  }
  const redrawHooks = [];
  new MutationObserver(() => { for (const f of redrawHooks.splice(0)) { try { f(); redrawHooks.push(f); } catch (e) { /* canvas gone */ } } })
    .observe(document.body, { attributes: true, attributeFilter: ['class'] });

  // ---------------------------------------------------------------- go
  window.addEventListener('error', (e) => { try { vscode.postMessage({ type: 'uiError', message: String(e.message) }); } catch (x) { /* nothing more to do */ } });
  vscode.postMessage({ type: 'init' });
})();
