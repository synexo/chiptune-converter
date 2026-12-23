// Decode audio files without ffmpeg: WAV natively, MP3/FLAC/Ogg Vorbis/Opus
// with WebAssembly decoders (@audio/decode-*, MIT; the MP3 one is built from
// mpg123, LGPL-2.1).  Returns {sampleRate, channels: Float32Array[]} or null
// when the format is not one of these.

import { decodeWav } from './wav.js';

function sniff(u8) {
  const s = (o, n) => String.fromCharCode(...u8.subarray(o, o + n));
  if (s(0, 4) === 'RIFF' && s(8, 4) === 'WAVE') return 'wav';
  if (s(0, 4) === 'fLaC') return 'flac';
  if (s(0, 4) === 'OggS') return s(28, 8) === 'OpusHead' ? 'opus' : 'vorbis';
  if (s(0, 3) === 'ID3') return 'mp3';
  if (u8[0] === 0xff && (u8[1] & 0xe0) === 0xe0) return 'mp3';
  return null;
}

export async function decodeAudio(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const kind = sniff(u8);
  if (kind === 'wav') {
    try { return decodeWav(u8); } catch { return null; }
  }
  const mod = { mp3: '@audio/decode-mp3', flac: '@audio/decode-flac', vorbis: '@audio/decode-vorbis', opus: '@audio/decode-opus' }[kind];
  if (!mod) return null;
  try {
    const { default: decode } = await import(mod);
    const { channelData, sampleRate } = await decode(u8);
    if (!channelData || !channelData.length || !channelData[0].length) return null;
    return { sampleRate, channels: channelData };
  } catch {
    return null;
  }
}
