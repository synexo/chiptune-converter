import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

export const ref = JSON.parse(readFileSync(new URL('./fixtures/reference.json', import.meta.url)));

/** Max |a-b| relative to max |b| must stay below tol. */
export function close(a, b, tol, label = '') {
  assert.equal(a.length, b.length, `${label}: length ${a.length} vs ${b.length}`);
  let err = 0, scale = 1e-12;
  for (let i = 0; i < b.length; i++) { err = Math.max(err, Math.abs(a[i] - b[i])); scale = Math.max(scale, Math.abs(b[i])); }
  assert.ok(err / scale <= tol, `${label}: max error ${err} (relative ${(err / scale).toExponential(2)}) > ${tol}`);
  return err / scale;
}

/** Share of b's events matched by an event in a within tol (both sorted). */
export function overlap(a, b, tol = 0) {
  let hit = 0;
  for (const x of b) if (a.some((y) => Math.abs(y - x) <= tol)) hit++;
  return b.length ? hit / b.length : 1;
}
