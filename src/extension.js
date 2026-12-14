'use strict';
// VS Code entry point: a read-only custom editor for Python pickle files (.pkl, .pickle). Nothing in a file is ever run or imported.

const vscode = require('vscode');
const path = require('node:path');
const { createHost } = require('./host');
const { openFileReader, bufferReader } = require('./fileio');
const { buildHtml, makeNonce } = require('./html');

const VIEW_TYPE = 'safePickleViewer.viewer';

// Message types exchanged with the page, newest last (names only, capped). Lets an integration check
// confirm that the page loaded and talked to the host inside a real VS Code.
const trace = [];
const note = (dir, type) => { trace.push(dir + ':' + type); if (trace.length > 200) trace.shift(); };

class PickleDocument {
  constructor(uri) { this.uri = uri; }
  dispose() {}
}

async function openReader(uri) {
  if (uri.scheme === 'file') return openFileReader(uri.fsPath);
  // Other schemes (virtual file systems): the whole file has to be fetched through the workspace API.
  const data = await vscode.workspace.fs.readFile(uri);
  return bufferReader(Buffer.from(data.buffer, data.byteOffset, data.byteLength));
}

class PickleViewerProvider {
  constructor(context) { this.context = context; }

  openCustomDocument(uri) { return new PickleDocument(uri); }

  async resolveCustomEditor(document, panel) {
    const uri = document.uri;
    const mediaRoot = vscode.Uri.joinPath(this.context.extensionUri, 'media');
    const webview = panel.webview;
    webview.options = { enableScripts: true, localResourceRoots: [mediaRoot] };
    webview.html = buildHtml({
      cspSource: webview.cspSource,
      nonce: makeNonce(),
      cssUri: webview.asWebviewUri(vscode.Uri.joinPath(mediaRoot, 'main.css')).toString(),
      jsUri: webview.asWebviewUri(vscode.Uri.joinPath(mediaRoot, 'main.js')).toString(),
    });

    let disposed = false;
    let current = null; // {host, reader}
    let opening = null;
    const name = path.posix.basename(uri.path);

    const post = (m) => {
      if (disposed) return;
      note('out', m.type);
      if (m.type === 'meta') trace.push('meta:entries=' + (m.entries ? m.entries.length : 0) + (m.openAsText ? ':text' : ''));
      if (m.type === 'meta' && m.openAsText) {
        // A text file with a pickle extension (for example an Apple Pkl configuration file): use the normal text editor.
        disposed = true;
        Promise.resolve(vscode.commands.executeCommand('vscode.openWith', uri, 'default')).then(() => panel.dispose(), () => { disposed = false; webview.postMessage(m); });
        return;
      }
      if (m.type === 'clipboard') {
        vscode.env.clipboard.writeText(m.text).then(() => {
          if (!disposed) webview.postMessage({ type: 'copied', id: m.id, format: m.format });
        });
        return;
      }
      webview.postMessage(m);
    };

    const release = (c) => {
      if (!c) return;
      c.host.dispose();
      setTimeout(() => c.reader.close(), 2000); // let in-flight reads finish
    };

    const ensure = () => {
      if (current) return Promise.resolve(current);
      if (!opening) {
        opening = openReader(uri).then((reader) => {
          current = { reader, host: createHost({ read: reader.read, size: reader.size, name }) };
          opening = null;
          return current;
        }, (e) => { opening = null; throw e; });
      }
      return opening;
    };

    webview.onDidReceiveMessage(async (msg) => {
      note('in', msg && msg.type);
      try {
        const c = await ensure();
        await c.host.handle(msg, post);
      } catch (e) {
        if (msg && msg.type === 'init') post({ type: 'meta', fileName: name, fileSize: 0, kind: 'unknown', fatal: 'Could not open the file: ' + (e && e.message ? e.message : e) });
        else post({ type: 'error', id: msg && msg.id, requestType: msg && msg.type, message: String(e && e.message ? e.message : e) });
      }
    });

    // Reload when the file changes on disk (debounced).
    let timer = null;
    const reload = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        release(current);
        current = null;
        post({ type: 'reload' });
      }, 400);
    };
    let watcher = null;
    try {
      const dir = vscode.Uri.joinPath(uri, '..');
      watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(dir, path.posix.basename(uri.path).replace(/[[\]{}*?!]/g, '?')));
      watcher.onDidChange(reload);
      watcher.onDidCreate(reload);
      watcher.onDidDelete(reload);
    } catch (e) { /* watching is best effort */ }

    panel.onDidDispose(() => {
      disposed = true;
      clearTimeout(timer);
      if (watcher) watcher.dispose();
      release(current);
      current = null;
    });
  }
}

function activate(context) {
  context.subscriptions.push(
    vscode.window.registerCustomEditorProvider(VIEW_TYPE, new PickleViewerProvider(context), {
      supportsMultipleEditorsPerDocument: true,
      webviewOptions: { retainContextWhenHidden: false },
    }),
  );
  return { trace };
}

function deactivate() {}

module.exports = { activate, deactivate };
