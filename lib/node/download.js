// First-use download of a model that the demo site serves in parts
// (<name>.json lists the parts, the total size and the SHA-256 of the whole file).
import { createWriteStream, mkdirSync, renameSync, rmSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

export const DEFAULT_MODEL_URL = 'https://synexo.github.io/chiptune-converter/models/';

/** Download `name` from baseUrl into dir. onProgress(bytesSoFar, totalBytes). Returns the file path. */
export async function downloadModel(name, dir, { baseUrl = process.env.CHIPTUNE_MODEL_URL || DEFAULT_MODEL_URL, onProgress = null } = {}) {
  const base = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
  const res = await fetch(new URL(name + '.json', base));
  if (!res.ok) throw new Error(`could not get ${name}.json from ${base} (HTTP ${res.status})`);
  const manifest = await res.json();
  if (!Array.isArray(manifest.parts) || !manifest.parts.length) throw new Error(`${name}.json lists no parts`);
  mkdirSync(dir, { recursive: true });
  const dest = join(dir, name), tmp = dest + '.download';
  const out = createWriteStream(tmp);
  const hash = createHash('sha256');
  let got = 0;
  try {
    for (const part of manifest.parts) {
      if (typeof part !== 'string' || part.includes('/') || part.includes('\\')) throw new Error(`bad part name in ${name}.json`);
      const r = await fetch(new URL(part, base));
      if (!r.ok || !r.body) throw new Error(`could not get ${part} (HTTP ${r.status})`);
      for await (const chunk of r.body) {
        hash.update(chunk);
        got += chunk.length;
        if (!out.write(chunk)) await new Promise((ok) => out.once('drain', ok));
        onProgress?.(got, manifest.bytes || 0);
      }
    }
    await new Promise((ok, bad) => out.end((e) => (e ? bad(e) : ok())));
    if (manifest.bytes && got !== manifest.bytes) throw new Error(`downloaded ${got} bytes, expected ${manifest.bytes}`);
    if (manifest.sha256 && hash.digest('hex') !== manifest.sha256) throw new Error('the downloaded model does not match its checksum');
    renameSync(tmp, dest);
    return dest;
  } catch (e) {
    out.destroy();
    rmSync(tmp, { force: true });
    throw e;
  }
}
