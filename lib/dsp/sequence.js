// Viterbi decoding and transition matrices (librosa.sequence).

const TINY64 = 2.2250738585072014e-308;

export function transitionLoop(nStates, prob) {
  const T = [];
  for (let i = 0; i < nStates; i++) {
    const row = new Float64Array(nStates).fill((1 - prob) / (nStates - 1));
    row[i] = prob;
    T.push(row);
  }
  return T;
}

/**
 * librosa.sequence.viterbi(prob, transition, p_init, transition_min_prob)
 * prob: array of Float64Array, prob[t][state] (time-major).
 * transition: array of rows (Float64Array) or a sparse predecessor structure from sparseTransition().
 */
export function viterbi(prob, transition, { pInit = null, transitionMinProb = null, tiny = TINY64 } = {}) {
  const nSteps = prob.length;
  if (nSteps === 0) return new Int32Array(0);
  const nStates = prob[0].length;
  const logInit = new Float64Array(nStates);
  for (let j = 0; j < nStates; j++) logInit[j] = Math.log((pInit ? pInit[j] : 1 / nStates) + tiny);
  // predecessor lists with log transition weights
  const threshold = transitionMinProb ? Math.log(transitionMinProb + tiny) : -Infinity;
  const preds = [], plog = [];
  for (let j = 0; j < nStates; j++) {
    const ks = [], ls = [];
    for (let k = 0; k < nStates; k++) {
      const l = Math.log(transition[k][j] + tiny);
      if (l >= threshold) { ks.push(k); ls.push(l); }
    }
    preds.push(Int32Array.from(ks));
    plog.push(Float64Array.from(ls));
  }
  let value = new Float64Array(nStates), next = new Float64Array(nStates);
  const ptr = new Int32Array(nSteps * nStates);
  for (let j = 0; j < nStates; j++) value[j] = Math.log(prob[0][j] + tiny) + logInit[j];
  for (let t = 1; t < nSteps; t++) {
    const p = prob[t];
    for (let j = 0; j < nStates; j++) {
      const ks = preds[j], ls = plog[j];
      let best = -Infinity, arg = 0;
      for (let q = 0; q < ks.length; q++) {
        const c = value[ks[q]] + ls[q];
        if (c > best) { best = c; arg = ks[q]; }
      }
      ptr[t * nStates + j] = arg;
      next[j] = Math.log(p[j] + tiny) + best;
    }
    [value, next] = [next, value];
  }
  const state = new Int32Array(nSteps);
  let bi = 0, bv = -Infinity;
  for (let j = 0; j < nStates; j++) if (value[j] > bv) { bv = value[j]; bi = j; }
  state[nSteps - 1] = bi;
  for (let t = nSteps - 2; t >= 0; t--) state[t] = ptr[(t + 1) * nStates + state[t + 1]];
  return state;
}
