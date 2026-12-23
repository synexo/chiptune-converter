// WAV reading/writing (PCM 8/16/24/32-bit and float), no dependencies.

export function decodeWav(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const tag = (o) => String.fromCharCode(u8[o], u8[o + 1], u8[o + 2], u8[o + 3]);
  if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
  let o = 12, fmt = null, data = null;
  while (o + 8 <= u8.length) {
    const id = tag(o), size = dv.getUint32(o + 4, true);
    if (id === 'fmt ') {
      let format = dv.getUint16(o + 8, true);
      const channels = dv.getUint16(o + 10, true), sampleRate = dv.getUint32(o + 12, true), bits = dv.getUint16(o + 22, true);
      if (format === 0xfffe && size >= 40) format = dv.getUint16(o + 32, true);
      fmt = { format, channels, sampleRate, bits };
    } else if (id === 'data') data = [o + 8, Math.min(size, u8.length - o - 8)];
    o += 8 + size + (size & 1);
  }
  if (!fmt || !data) throw new Error('WAV file without fmt or data chunk');
  const { format, channels, sampleRate, bits } = fmt;
  const bps = bits / 8, frames = Math.floor(data[1] / (bps * channels));
  const ch = Array.from({ length: channels }, () => new Float32Array(frames));
  let p = data[0];
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++, p += bps) {
      let v;
      if (format === 3) v = bits === 64 ? dv.getFloat64(p, true) : dv.getFloat32(p, true);
      else if (bits === 8) v = (u8[p] - 128) / 128;
      else if (bits === 16) v = dv.getInt16(p, true) / 32768;
      else if (bits === 24) v = (((u8[p + 2] << 24) | (u8[p + 1] << 16) | (u8[p] << 8)) >> 8) / 8388608;
      else if (bits === 32) v = dv.getInt32(p, true) / 2147483648;
      else throw new Error(`unsupported WAV bit depth ${bits}`);
      ch[c][i] = v;
    }
  }
  return { sampleRate, channels: ch };
}

/** 16-bit PCM WAV from [L, R] Float32Arrays (or a single mono array). */
export function encodeWav(chans, sampleRate = 44100) {
  if (!Array.isArray(chans)) chans = [chans];
  const n = chans[0].length, nc = chans.length;
  const buf = new ArrayBuffer(44 + n * nc * 2);
  const dv = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); dv.setUint32(4, 36 + n * nc * 2, true); str(8, 'WAVE');
  str(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, nc, true);
  dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * nc * 2, true); dv.setUint16(32, nc * 2, true); dv.setUint16(34, 16, true);
  str(36, 'data'); dv.setUint32(40, n * nc * 2, true);
  let p = 44;
  for (let i = 0; i < n; i++) for (let c = 0; c < nc; c++, p += 2) {
    // soundfile/libsndfile convention: round(x * 32767)... it uses x * 0x7FFF with clipping
    const v = Math.max(-1, Math.min(1, chans[c][i]));
    dv.setInt16(p, Math.round(v * 32767), true);
  }
  return new Uint8Array(buf);
}
