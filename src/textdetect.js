'use strict';
// Tells a text file with a pickle extension (Apple's Pkl configuration language uses .pkl) from a binary one.
// Pure: no vscode import.

const TEXT_PROBE_BYTES = 64 * 1024;

// head: the first bytes of the file (at most TEXT_PROBE_BYTES). more: true when the file continues past them,
// so a multi-byte character cut off at the end of the probe is not an error.
function looksLikeText(head, more = false) {
  if (head.includes(0)) return false;
  try {
    new TextDecoder('utf-8', { fatal: true }).decode(head, { stream: more });
    return true;
  } catch (e) {
    return false;
  }
}

module.exports = { looksLikeText, TEXT_PROBE_BYTES };
