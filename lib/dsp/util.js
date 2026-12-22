// Small numeric helpers that mirror NumPy/SciPy semantics where the port
// depends on them (rounding, medians, percentiles, peak finding).

/** NumPy/Python rounding: halves go to the even neighbour. */
export function roundHalfEven(x) {
  const r = Math.round(x);
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return r;
}

export function sum(a, lo = 0, hi = a.length) {
  let s = 0;
  for (let i = lo; i < hi; i++) s += a[i];
  return s;
}

export function mean(a, lo = 0, hi = a.length) {
  return hi > lo ? sum(a, lo, hi) / (hi - lo) : NaN;
}

export function max(a, lo = 0, hi = a.length) {
  let m = -Infinity;
  for (let i = lo; i < hi; i++) if (a[i] > m) m = a[i];
  return m;
}

export function min(a, lo = 0, hi = a.length) {
  let m = Infinity;
  for (let i = lo; i < hi; i++) if (a[i] < m) m = a[i];
  return m;
}

export function argmax(a, lo = 0, hi = a.length) {
  let m = -Infinity, k = lo;
  for (let i = lo; i < hi; i++) if (a[i] > m) { m = a[i]; k = i; }
  return k;
}

export function rms(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s / Math.max(1, a.length));
}

/** Sample standard deviation (ddof as in NumPy). */
export function std(a, ddof = 0) {
  const m = mean(a);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2;
  return Math.sqrt(s / (a.length - ddof));
}

function sortedCopy(a) {
  const s = Float64Array.from(a);
  s.sort();
  return s;
}

/** np.median (NaN-free input). */
export function median(a) {
  const n = a.length;
  if (n === 0) return NaN;
  const s = sortedCopy(a);
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/** np.nanmedian */
export function nanmedian(a) {
  const v = [];
  for (const x of a) if (!Number.isNaN(x)) v.push(x);
  return median(v);
}

/** np.percentile with the default 'linear' method. */
export function percentile(a, q) {
  const s = sortedCopy(a);
  const n = s.length;
  if (n === 0) return NaN;
  const pos = (q / 100) * (n - 1);
  const lo = Math.floor(pos), hi = Math.min(n - 1, lo + 1);
  const f = pos - lo;
  return s[lo] + (s[hi] - s[lo]) * f;
}

/** np.searchsorted(a, v, side) for a sorted array. */
export function searchsorted(a, v, side = 'left') {
  let lo = 0, hi = a.length;
  if (side === 'left') {
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (a[m] < v) lo = m + 1; else hi = m;
    }
  } else {
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (a[m] <= v) lo = m + 1; else hi = m;
    }
  }
  return lo;
}

export function clip(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/** scipy.ndimage.median_filter(x, size, mode='nearest') for 1-D input. */
export function medianFilterNearest(x, size) {
  const n = x.length, h = Math.floor(size / 2);
  const out = new Float64Array(n);
  const w = new Float64Array(size);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < size; k++) {
      // scipy centres the window at i with origin 0: offsets -h..(size-1-h)
      const j = clip(i + k - h, 0, n - 1);
      w[k] = x[j];
    }
    w.sort();
    out[i] = w[h];
  }
  return out;
}

/**
 * scipy.signal.find_peaks(x, height, distance) (only those two options).
 * Plateaus resolve to their middle sample (rounded down), like SciPy.
 */
export function findPeaks(x, { height = null, distance = null } = {}) {
  const n = x.length;
  let peaks = [];
  let i = 1;
  const iMax = n - 1;
  while (i < iMax) {
    if (x[i - 1] < x[i]) {
      let ahead = i + 1;
      while (ahead < iMax && x[ahead] === x[i]) ahead++;
      if (x[ahead] < x[i]) {
        const left = i, right = ahead - 1;
        peaks.push(Math.floor((left + right) / 2));
        i = ahead;
      }
    }
    i++;
  }
  if (height !== null) peaks = peaks.filter((p) => x[p] >= height);
  if (distance !== null && distance >= 1 && peaks.length > 1) {
    const d = Math.ceil(distance);
    const keep = new Uint8Array(peaks.length).fill(1);
    // priority: higher peaks first; ties keep SciPy's stable order (argsort of priority)
    const order = peaks.map((p, k) => k).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
    for (let oi = order.length - 1; oi >= 0; oi--) {
      const j = order[oi];
      if (!keep[j]) continue;
      let k = j - 1;
      while (k >= 0 && peaks[j] - peaks[k] < d) { keep[k] = 0; k--; }
      k = j + 1;
      while (k < peaks.length && peaks[k] - peaks[j] < d) { keep[k] = 0; k++; }
    }
    peaks = peaks.filter((_, k) => keep[k]);
  }
  return peaks;
}

/** Frames -> seconds (librosa.frames_to_time). */
export function framesToTime(frames, sr, hop) {
  return frames.map((f) => (f * hop) / sr);
}

/** librosa.time_to_frames: floor(t * sr / hop). */
export function timeToFrames(t, sr, hop) {
  return Math.floor((t * sr) / hop);
}

export function linspace(a, b, n) {
  const out = new Float64Array(n);
  if (n === 1) { out[0] = a; return out; }
  for (let i = 0; i < n; i++) out[i] = a + ((b - a) * i) / (n - 1);
  return out;
}

export function hzToMidi(f) {
  return 12 * (Math.log2(f) - Math.log2(440)) + 69;
}

export function midiToHz(m) {
  return 440 * 2 ** ((m - 69) / 12);
}
