'use strict';
// Random-access readers. No vscode import.

const fs = require('node:fs');

// Reader over a local file using a file handle: reads only the requested bytes.
async function openFileReader(path) {
  const fh = await fs.promises.open(path, 'r');
  const st = await fh.stat();
  return {
    size: st.size,
    read: async (offset, length) => {
      const buf = Buffer.allocUnsafe(length);
      let got = 0;
      while (got < length) {
        const { bytesRead } = await fh.read(buf, got, length - got, offset + got);
        if (bytesRead === 0) break;
        got += bytesRead;
      }
      return got === length ? buf : buf.subarray(0, got);
    },
    close: () => fh.close().catch(() => {}),
  };
}

// Reader over an in-memory buffer (used for non-file schemes and tests).
function bufferReader(buf) {
  return {
    size: buf.length,
    read: async (offset, length) => buf.subarray(offset, Math.min(offset + length, buf.length)),
    close: async () => {},
  };
}

module.exports = { openFileReader, bufferReader };
