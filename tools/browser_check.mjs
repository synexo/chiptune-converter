// Browser-vs-Node check, run in CI: converts the same file in the built web app
// (headless Chromium) and with the Node pipeline, and compares the notes.
//   npm run web:build && node tools/browser_check.mjs test.wav
import { readFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';
import { setupNode, loadAudio } from '../lib/node/index.js';
import { prepare, render } from '../lib/pipeline.js';

const file = process.argv[2];
await setupNode();
const prep = await prepare(await loadAudio(file), { separation: 'hpss' });
const node = render(prep, {}).arrangement;

const server = spawn('npx', ['vite', 'preview', '--config', 'web/vite.config.js', '--port', '4173', '--strictPort'], { stdio: 'inherit' });
await new Promise((r) => setTimeout(r, 3000));
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.on('console', (m) => console.log('[page]', m.text()));
  page.on('pageerror', (e) => console.log('[page error]', e.message));
  page.on('worker', (w) => { console.log('[worker started]', w.url()); w.on('console', (m) => console.log('[worker]', m.text())); });
  await page.goto('http://localhost:4173/?test=1');
  await page.waitForFunction(() => window.__chiptuneReady, null, { timeout: 120000 });
  console.log('page ready:', JSON.stringify(await page.evaluate(() => window.__chiptuneReady)));
  const ticker = setInterval(async () => { try { console.log('[status]', await page.textContent('#status')); } catch { /* closing */ } }, 20000);
  await page.check('#fast');
  await page.setInputFiles('#file', file);
  await page.waitForFunction(() => window.__chiptuneResult, null, { timeout: 600000 });
  clearInterval(ticker);
  const web = await page.evaluate(() => window.__chiptuneResult.arrangement);
  let worst = 1;
  for (const k of Object.keys(node.channels)) {
    const a = node.channels[k], b = web.channels[k];
    const used = new Set();
    let hit = 0;
    for (const n of a) {
      const i = b.findIndex((m, j) => !used.has(j) && Math.abs(m.start - n.start) < 0.05 && m.pitch === n.pitch);
      if (i >= 0) { used.add(i); hit++; }
    }
    const f = a.length + b.length ? (2 * hit) / (a.length + b.length) : 1;
    worst = Math.min(worst, f);
    console.log(`${k}: node ${a.length} notes, browser ${b.length}, agreement ${(100 * f).toFixed(1)} %`);
  }
  console.log(`tempo node ${node.analysis.tempo.toFixed(2)} browser ${web.analysis.tempo.toFixed(2)}`);
  if (worst < 0.9) { console.error('browser and Node results differ too much'); process.exitCode = 1; }
} finally {
  await browser.close();
  server.kill();
}
void readFileSync;
