'use strict';
// Integration check, run inside a real VS Code by scripts/vscode-check/run.sh.
// Opens the files named in PV_FILES and waits until the page has built (message 'ui') and, when the file holds arrays, shown values (a slice).
const vscode = require('vscode');
const fs = require('node:fs');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

exports.run = async function () {
  const out = { ok: false, files: [] };
  try {
    const ext = vscode.extensions.all.find((e) => e.packageJSON && e.packageJSON.name === 'safe-pickle-viewer');
    if (!ext) throw new Error('extension not found');
    out.vscode = vscode.version;
    for (const file of process.env.PV_FILES.split(':')) {
      const rec = { file: file.split('/').pop() };
      out.files.push(rec);
      await vscode.commands.executeCommand('vscode.open', vscode.Uri.file(file));
      const api = await ext.activate();
      const start = api.trace.length;
      let seen = [];
      for (let i = 0; i < 100; i++) {
        seen = api.trace.slice(start);
        const m = seen.find((t) => t.startsWith('meta:entries='));
        if (m && seen.includes('in:ui') && (m === 'meta:entries=0' || seen.includes('out:slice'))) break;
        await sleep(200);
      }
      const tab = vscode.window.tabGroups.activeTabGroup.activeTab;
      rec.viewType = tab && tab.input && tab.input.viewType;
      rec.customEditor = !!(tab && tab.input instanceof vscode.TabInputCustom);
      await sleep(1500);
      rec.trace = api.trace.slice(start);
    }
    out.ok = out.files.every((r) => r.customEditor && r.trace.includes('in:init') && r.trace.includes('out:meta') && r.trace.includes('in:ui') && !r.trace.includes('in:uiError') && !r.trace.includes('out:error') && (r.trace.includes('meta:entries=0') || r.trace.includes('out:slice')));
  } catch (e) {
    out.error = String(e && e.stack ? e.stack : e);
  }
  fs.writeFileSync(process.env.PV_OUT, JSON.stringify(out, null, 1));
  if (!out.ok) throw new Error('integration check failed');
};
