// ONNX Runtime is injected so the same core runs on onnxruntime-node (CLI)
// and onnxruntime-web (browser).  Model bytes come from a loader the host
// provides (file system in Node, fetch + Cache API in the browser).

let ortImpl = null;
let loader = null;
const sessions = new Map();

/** host.ort: the onnxruntime module; host.loadModel(name) -> Promise<Uint8Array|ArrayBuffer>; host.sessionOptions */
export function setRuntime(host) {
  ortImpl = host.ort;
  loader = host.loadModel;
  defaults = host.sessionOptions || {};
  sessions.clear();
}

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
      return ort().InferenceSession.create(buf, { ...defaults, ...options });
    })());
  }
  return sessions.get(name);
}
