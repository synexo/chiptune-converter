// Polyphase resampling identical to scipy.signal.resample_poly (Kaiser
// window, beta 5, zero padding).

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

/** Modified Bessel function of the first kind, order 0. */
export function besselI0(x) {
  let sum = 1, term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 500; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

/** Symmetric Kaiser window. */
export function kaiser(n, beta) {
  const w = new Float64Array(n);
  if (n === 1) { w[0] = 1; return w; }
  const d = besselI0(beta);
  for (let i = 0; i < n; i++) {
    const r = (2 * i) / (n - 1) - 1;
    w[i] = besselI0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / d;
  }
  return w;
}

const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

/** scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta)) low-pass, cutoff relative to Nyquist. */
export function firwinLowpass(numtaps, cutoff, beta = 5.0) {
  const alpha = 0.5 * (numtaps - 1);
  const h = new Float64Array(numtaps);
  const w = kaiser(numtaps, beta);
  let s = 0;
  for (let i = 0; i < numtaps; i++) {
    const m = i - alpha;
    h[i] = cutoff * sinc(cutoff * m) * w[i];
    s += h[i];
  }
  for (let i = 0; i < numtaps; i++) h[i] /= s;
  return h;
}

function outputLen(lenH, inLen, up, down) {
  const inLenCopy = inLen + Math.floor((lenH + ((-lenH % up) + up) % up) / up) - 1;
  const nt = inLenCopy * up;
  return Math.floor(nt / down) + (nt % down ? 1 : 0);
}

const filterCache = new Map();

function design(up, down) {
  const key = up + '/' + down;
  if (filterCache.has(key)) return filterCache.get(key);
  const maxRate = Math.max(up, down);
  const halfLen = 10 * maxRate;
  const h0 = firwinLowpass(2 * halfLen + 1, 1 / maxRate, 5.0);
  const nPre = down - (halfLen % down);
  const nPreRemove = Math.floor((halfLen + nPre) / down);
  const d = { h0, nPre, nPreRemove, halfLen };
  filterCache.set(key, d);
  return d;
}

/** scipy.signal.resample_poly(x, up, down) for 1-D input. Returns Float64Array. */
export function resamplePoly(x, up, down) {
  const g = gcd(up, down);
  up /= g; down /= g;
  if (up === 1 && down === 1) return Float64Array.from(x);
  const nIn = x.length;
  let nOut = nIn * up;
  nOut = Math.floor(nOut / down) + (nOut % down ? 1 : 0);
  const { h0, nPre, nPreRemove } = design(up, down);
  let nPost = 0;
  while (outputLen(h0.length + nPre + nPost, nIn, up, down) < nOut + nPreRemove) nPost++;
  const L = nPre + h0.length + nPost;
  const h = new Float64Array(L);
  for (let i = 0; i < h0.length; i++) h[nPre + i] = h0[i] * up;
  const y = new Float64Array(nOut);
  // upfirdn: out[o] = sum_j h[j] * xup[o*down - j], xup[m] = x[m/up] when m % up == 0
  for (let k = 0; k < nOut; k++) {
    const o = k + nPreRemove;
    const p = o * down;
    let j0 = p % up;
    let s = 0;
    // x index = (p - j) / up, must be in [0, nIn)
    let xi = (p - j0) / up;
    // skip taps that point beyond the input end
    if (xi >= nIn) {
      const skip = xi - (nIn - 1);
      j0 += skip * up;
      xi = nIn - 1;
    }
    for (let j = j0; j < L && xi >= 0; j += up, xi--) s += h[j] * x[xi];
    y[k] = s;
  }
  return y;
}

/** Resample between two integer rates (audio.resample in the Python version). */
export function resample(x, srIn, srOut) {
  if (srIn === srOut) return x;
  const g = gcd(srIn, srOut);
  return resamplePoly(x, srOut / g, srIn / g);
}
