import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

// onnxruntime-web uses threads (SharedArrayBuffer) only when the page is
// cross-origin isolated. The dev server sends the headers; on static hosts such
// as GitHub Pages, public/coi-serviceworker.js adds them.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
  root: 'web',
  base: './',
  server: { headers: isolation, fs: { allow: ['..'] } },
  preview: { headers: isolation },
  // ONNX Runtime without its WebAssembly glue bundled in: the glue is served
  // from public/ort (see tools/prepare_web.js), which its threads need.
  resolve: {
    alias: [{ find: /^onnxruntime-web\/webgpu$/, replacement: fileURLToPath(new URL('../node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs', import.meta.url)) }],
  },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { outDir: 'dist', emptyOutDir: true, target: 'es2022' },
});
