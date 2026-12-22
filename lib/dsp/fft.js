// Radix-2 FFT (complex, in place) and a real-input FFT built on it.
// Plain JavaScript, no dependencies; used by every spectral feature.

const cache = new Map();

/** Complex FFT plan for a power-of-two size. */
export class FFT {
  constructor(n) {
    if (n < 1 || (n & (n - 1)) !== 0) throw new Error(`FFT size must be a power of two, got ${n}`);
    this.n = n;
    const rev = new Uint32Array(n);
    let bits = 0;
    while ((1 << bits) < n) bits++;
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r;
    }
    this.rev = rev;
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / n);
    }
  }

  static get(n) {
    let f = cache.get(n);
    if (!f) {
      f = new FFT(n);
      cache.set(n, f);
    }
    return f;
  }

  /** In-place forward transform (inverse=true: unnormalised inverse). */
  transform(re, im, inverse = false) {
    const n = this.n, rev = this.rev;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    const sgn = inverse ? -1 : 1;
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k++) {
          const wr = this.cos[k * step], wi = sgn * this.sin[k * step];
          const a = start + k, b = a + half;
          const xr = re[b] * wr - im[b] * wi;
          const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  }
}

/**
 * Real FFT of x (length n, power of two). Writes n/2+1 bins into outRe/outIm.
 * Uses the half-length complex trick.
 */
export class RealFFT {
  constructor(n) {
    this.n = n;
    this.half = new FFT(n / 2);
    this.re = new Float64Array(n / 2);
    this.im = new Float64Array(n / 2);
    this.wr = new Float64Array(n / 2);
    this.wi = new Float64Array(n / 2);
    for (let k = 0; k < n / 2; k++) {
      this.wr[k] = Math.cos((2 * Math.PI * k) / n);
      this.wi[k] = -Math.sin((2 * Math.PI * k) / n);
    }
  }

  static get(n) {
    const key = 'r' + n;
    let f = cache.get(key);
    if (!f) {
      f = new RealFFT(n);
      cache.set(key, f);
    }
    return f;
  }

  forward(x, outRe, outIm, offset = 0) {
    const m = this.n / 2, re = this.re, im = this.im;
    for (let i = 0; i < m; i++) {
      re[i] = x[offset + 2 * i];
      im[i] = x[offset + 2 * i + 1];
    }
    this.half.transform(re, im);
    outRe[0] = re[0] + im[0];
    outIm[0] = 0;
    outRe[m] = re[0] - im[0];
    outIm[m] = 0;
    for (let k = 1; k < m; k++) {
      const ar = re[k], ai = im[k], br = re[m - k], bi = -im[m - k];
      const er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
      const or_ = 0.5 * (ai - bi), oi = -0.5 * (ar - br);
      const wr = this.wr[k], wi = this.wi[k];
      outRe[k] = er + wr * or_ - wi * oi;
      outIm[k] = ei + wr * oi + wi * or_;
    }
  }

  /** Inverse of forward(): n/2+1 bins -> n real samples (normalised by 1/n). */
  inverse(inRe, inIm, out, offset = 0) {
    const m = this.n / 2, re = this.re, im = this.im;
    for (let k = 0; k < m; k++) {
      const ar = inRe[k], ai = inIm[k], br = inRe[m - k], bi = -inIm[m - k];
      const er = ar + br, ei = ai + bi;
      const dr = ar - br, di = ai - bi;
      // odd part times conj twiddle
      const wr = this.wr[k], wi = -this.wi[k];
      const or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
      re[k] = er - oi;
      im[k] = ei + or_;
    }
    this.half.transform(re, im, true);
    const s = 1 / this.n;
    for (let i = 0; i < m; i++) {
      out[offset + 2 * i] = re[i] * s;
      out[offset + 2 * i + 1] = im[i] * s;
    }
  }
}

export function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}
