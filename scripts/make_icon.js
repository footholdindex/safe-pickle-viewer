'use strict';
// Generates icon.png (256x256): a green pickle on a dark background. No dependencies.
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');

const N = 256;
// A pickle: a green capsule tilted 35 degrees with darker bumps, on the dark background the NumPy viewer's icon uses.
const px = Buffer.alloc(N * N * 4);
function set(x, y, r, g, b, a = 255) { const o = (y * N + x) * 4; px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = a; }
const bg = [24, 32, 48];
const th = (-35 * Math.PI) / 180, c = Math.cos(th), s = Math.sin(th);
const half = 78, rad = 46; // capsule: segment from -half to +half on the long axis, radius rad
const bumps = [[-60, -18], [-25, 22], [8, -24], [40, 16], [70, -8], [-80, 12], [-5, 2]];
for (let y = 0; y < N; y++) {
  for (let x = 0; x < N; x++) {
    let acc = [0, 0, 0];
    for (const [ox, oy] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) { // 4x supersampling
      const dx = x + ox - N / 2, dy = y + oy - N / 2;
      const u = dx * c - dy * s, v = dx * s + dy * c; // long axis u
      const cu = Math.max(-half, Math.min(half, u));
      const d = Math.hypot(u - cu, v);
      let col = bg;
      if (d <= rad) {
        const shade = 0.75 + 0.25 * (1 - (v + rad) / (2 * rad)); // lighter on top
        col = [Math.round(96 * shade), Math.round(170 * shade), Math.round(62 * shade)];
        for (const [bu, bv] of bumps) if (Math.hypot(u - bu, v - bv) < 6.5) col = [52, 104, 36];
        if (d > rad - 4) col = [44, 92, 30]; // rim
      }
      acc = acc.map((a, i) => a + col[i] / 4);
    }
    set(x, y, Math.round(acc[0]), Math.round(acc[1]), Math.round(acc[2]));
  }
}
const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc(buf) { let c = 0xffffffff; for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type), data]);
  const c = Buffer.alloc(4); c.writeUInt32BE(crc(body));
  return Buffer.concat([len, body, c]);
}
const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(N, 0); ihdr.writeUInt32BE(N, 4); ihdr[8] = 8; ihdr[9] = 6;
const raw = Buffer.alloc((N * 4 + 1) * N);
for (let y = 0; y < N; y++) px.copy(raw, y * (N * 4 + 1) + 1, y * N * 4, (y + 1) * N * 4);
const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
fs.writeFileSync(path.join(__dirname, '..', 'icon.png'), png);
console.log('icon.png', png.length, 'bytes');
