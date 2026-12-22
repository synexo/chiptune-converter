// MP3 encoding with lamejs (an unmodified LGPL-3.0 JavaScript port of LAME).
import { Mp3Encoder } from '@breezystack/lamejs';

export async function lameEncode([L, R], sampleRate = 44100, kbps = 192) {
  const enc = new Mp3Encoder(2, sampleRate, kbps);
  const block = 1152 * 20;
  const toI16 = (x, a, b) => {
    const o = new Int16Array(b - a);
    for (let i = a; i < b; i++) { const v = Math.max(-1, Math.min(1, x[i])); o[i - a] = v < 0 ? v * 32768 : v * 32767; }
    return o;
  };
  const chunks = [];
  for (let a = 0; a < L.length; a += block) {
    const b = Math.min(L.length, a + block);
    const buf = enc.encodeBuffer(toI16(L, a, b), toI16(R, a, b));
    if (buf.length) chunks.push(buf);
  }
  const end = enc.flush();
  if (end.length) chunks.push(end);
  const out = new Uint8Array(chunks.reduce((s, c) => s + c.length, 0));
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
