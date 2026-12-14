'use strict';
// Builds the webview HTML shared by the extension and the browser test harness.

const crypto = require('node:crypto');

function makeNonce() { return crypto.randomBytes(16).toString('base64').replace(/[^A-Za-z0-9]/g, 'a'); }

// extraScripts: [{src}] additional external scripts loaded before main.js (same nonce).
// connectSrc is for the browser test harness only (its mock talks to the host over fetch); the extension never sets it.
function buildHtml({ cspSource, nonce, cssUri, jsUri, preludeScript, connectSrc }) {
  const csp = [
    "default-src 'none'",
    `style-src ${cspSource}`,
    `script-src 'nonce-${nonce}'`,
    "img-src data:",
    "base-uri 'none'",
    "form-action 'none'",
  ].concat(connectSrc ? [`connect-src ${connectSrc}`] : []).join('; ');
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pickle file</title>
<link rel="stylesheet" href="${cssUri}">
</head>
<body>
<div id="app" class="app"><p class="loading">Loading…</p></div>
${preludeScript ? `<script nonce="${nonce}">${preludeScript}</script>\n` : ''}<script nonce="${nonce}" src="${jsUri}"></script>
</body>
</html>
`;
}

module.exports = { buildHtml, makeNonce };
