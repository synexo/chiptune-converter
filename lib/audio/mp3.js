// MP3 encoding hook. The encoder library is plugged in by the host
// (setMp3Encoder); until one is set, MP3 output is unavailable here.

let impl = null;

/** encoder: async ([L, R], sampleRate, kbps) => Uint8Array */
export function setMp3Encoder(encoder) {
  impl = encoder;
}

export function mp3Available() {
  return !!impl;
}

export async function encodeMp3(audio, sampleRate = 44100, kbps = 192) {
  if (!impl) throw new Error('no MP3 encoder available');
  return impl(audio, sampleRate, kbps);
}
