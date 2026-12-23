// ONNX Runtime is injected so the same core runs on onnxruntime-node (CLI)
// and onnxruntime-web (browser).  Model bytes come from a loader the host
// provides (file system in Node, fetch + Cache API in the browser).

let ortImpl = null;
let loader = null;
const sessions = new Map();

/** host.ort: the onnxruntime module; host.loadModel(name) -> Promise<Uint8Array|ArrayBuffer>;
 *  host.sessionOptions: options object, or (modelName) -> options;
 *  host.onRunError(name, error) -> Promise<boolean>: called when a run fails; return true
 *  to rebuild the session (with whatever options sessionOptions now gives) and retry once,
 *  for example to move from the GPU to the CPU after the GPU was lost */
export function setRuntime(host) {
  ortImpl = host.ort;
  loader = host.loadModel;
  defaults = host.sessionOptions || {};
  onRunError = host.onRunError || null;
  sessions.clear();
}

let onRunError = null;

let defaults = {};

export function ort() {
  if (!ortImpl) throw new Error('ONNX Runtime not set up: call setRuntime() first');
  return ortImpl;
}

export async function getSession(name, options = {}) {
  if (!sessions.has(name)) {
    sessions.set(name, (async () => {
      const bytes = await loader(name);
      const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      const base = typeof defaults === 'function' ? defaults(name) : defaults;
      return ort().InferenceSession.create(buf, { ...base, ...options });
    })());
  }
  return sessions.get(name);
}

/** Run a model; on failure the host may rebuild the session and the run is tried once more. */
export async function runSession(name, feeds) {
  const sess = await getSession(name);
  try {
    return await sess.run(feeds);
  } catch (e) {
    if (!onRunError || !(await onRunError(name, e))) throw e;
    sessions.delete(name);
    try { await sess.release?.(); } catch { /* the lost device may refuse */ }
    return (await getSession(name)).run(feeds);
  }
}
