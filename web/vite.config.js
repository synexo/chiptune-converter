import { defineConfig } from 'vite';

// onnxruntime-web uses threads (SharedArrayBuffer) only when the page is
// cross-origin isolated. The dev server sends the headers; on static hosts such
// as GitHub Pages, public/coi-serviceworker.js adds them.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
  root: 'web',
  base: './',
  server: { headers: isolation, fs: { allow: ['..'] } },
  preview: { headers: isolation },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { outDir: 'dist', emptyOutDir: true, target: 'es2022' },
});
