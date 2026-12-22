// Butterworth low-pass in second-order sections and zero-phase filtering
// (scipy.signal.butter(..., output='sos') and sosfiltfilt).

/** Digital Butterworth low-pass, cutoff relative to Nyquist. Returns sections [b0,b1,b2,a0,a1,a2]. */
export function butterLowpassSos(order, wn) {
  const warped = 4 * Math.tan((Math.PI * wn) / 2);
  const poles = [];
  for (let k = 0; k < order; k++) {
    const th = (Math.PI * (2 * k + order + 1)) / (2 * order);
    poles.push([warped * Math.cos(th), warped * Math.sin(th)]);
  }
  // bilinear transform (fs = 2): z = (4 + p) / (4 - p)
  const zp = poles.map(([r, i]) => {
    const nr = 4 + r, ni = i, dr = 4 - r, di = -i;
    const d = dr * dr + di * di;
    return [(nr * dr + ni * di) / d, (ni * dr - nr * di) / d];
  });
  let gr = warped ** order, gi = 0;
  for (const [r, i] of poles) {
    const dr = 4 - r, di = -i, d = dr * dr + di * di;
    [gr, gi] = [(gr * dr + gi * di) / d, (gi * dr - gr * di) / d];
  }
  const sos = [];
  const upper = zp.filter(([, i]) => i > 1e-12).sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
  const real = zp.filter(([, i]) => Math.abs(i) <= 1e-12);
  for (const [r] of real) sos.push([1, 1, 0, 1, -r, 0]);
  for (const [r, i] of upper) sos.push([1, 2, 1, 1, -2 * r, r * r + i * i]);
  sos[0] = sos[0].map((v, k) => (k < 3 ? v * gr : v));
  return sos;
}

function lfilterZi2([b0, b1, b2, , a1, a2]) {
  // solve [[1 + a1, -1], [a2, 1]] zi = [b1 - a1 b0, b2 - a2 b0]
  const B0 = b1 - a1 * b0, B1 = b2 - a2 * b0;
  const det = (1 + a1) * 1 - -1 * a2;
  return [(B0 * 1 - -1 * B1) / det, ((1 + a1) * B1 - a2 * B0) / det];
}

function sosfiltZi(sos) {
  let scale = 1;
  return sos.map((s) => {
    const z = lfilterZi2(s).map((v) => v * scale);
    scale *= (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]);
    return z;
  });
}

function sosfilt(sos, x, zi) {
  const y = Float64Array.from(x);
  sos.forEach(([b0, b1, b2, , a1, a2], k) => {
    let z0 = zi[k][0], z1 = zi[k][1];
    for (let n = 0; n < y.length; n++) {
      const xn = y[n], yn = b0 * xn + z0;
      z0 = b1 * xn - a1 * yn + z1;
      z1 = b2 * xn - a2 * yn;
      y[n] = yn;
    }
  });
  return y;
}

export function sosfiltfilt(sos, x) {
  const nz = Math.min(sos.filter((s) => s[2] === 0).length, sos.filter((s) => s[5] === 0).length);
  const pad = Math.min(3 * (2 * sos.length + 1 - nz), x.length - 1);
  const n = x.length;
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) ext[i] = 2 * x[0] - x[pad - i];
  ext.set(x, pad);
  for (let i = 0; i < pad; i++) ext[pad + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  const zi = sosfiltZi(sos);
  let y = sosfilt(sos, ext, zi.map((z) => z.map((v) => v * ext[0])));
  y.reverse();
  y = sosfilt(sos, y, zi.map((z) => z.map((v) => v * y[0])));
  y.reverse();
  return y.subarray(pad, pad + n);
}
