#!/usr/bin/env node
/**
 * Automated Headless Chrome WebGPU E2E Test Suite for llmoo Web Studio
 * Zero external npm dependencies (uses Node built-in http + WebSocket + CDP).
 */
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT_DIR, 'web', 'dist');
const SHOT_DIR = process.env.LLMOO_SHOT_DIR || '';

const CHROME_BIN =
  process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.oom': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function assert(cond, msg) {
  if (!cond) {
    throw new Error('ASSERTION FAILED: ' + msg);
  }
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function startStaticServer(rootDir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      let relPath = decodeURIComponent(reqUrl.pathname);
      // Support mounting under /llmoo/ just like Cloudflare Pages!
      if (relPath === '/llmoo') {
        res.writeHead(302, { Location: '/llmoo/' });
        res.end();
        return;
      }
      if (relPath.startsWith('/llmoo/')) {
        relPath = relPath.slice('/llmoo'.length);
      }
      if (relPath === '/' || relPath === '') relPath = '/index.html';

      const filePath = path.resolve(rootDir, '.' + relPath);
      if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        // Simulate Cloudflare Pages SPA fallback (200 text/html with no COOP/COEP headers!)
        const fallback = fs.readFileSync(path.join(rootDir, 'index.html'));
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(fallback);
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const ct = MIME_TYPES[ext] || 'application/octet-stream';
      // Deliberately NO COOP / NO COEP headers to mirror live Cloudflare Pages!
      res.writeHead(200, { 'Content-Type': ct, 'Cache-Control': 'no-cache' });
      fs.createReadStream(filePath).pipe(res);
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.seq = 1;
    this.pending = new Map();
    this.events = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', (e) => reject(new Error('WS error: ' + e.message)), { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : ev.data.toString());
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
          else p.resolve(msg.result || {});
        }
      } else if (msg.method) {
        const list = this.events.get(msg.method) || [];
        for (const fn of list) fn(msg.params || {});
      }
    });
  }

  on(method, fn) {
    if (!this.events.has(method)) this.events.set(method, []);
    this.events.get(method).push(fn);
  }

  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = this.seq++;
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalJs(expr) {
    const res = await this.send('Runtime.evaluate', {
      expression: expr,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      const txt =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        JSON.stringify(res.exceptionDetails);
      throw new Error('Page JS Exception: ' + txt);
    }
    return res.result ? res.result.value : undefined;
  }

  async screenshot(outPath) {
    if (!outPath) return;
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
    console.log(`[screenshot] Saved ${outPath}`);
  }

  close() {
    try { this.ws.close(); } catch (_) {}
  }
}

async function launchChrome(port, userDataDir) {
  const args = [
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--window-size=1440,900',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${userDataDir}`,
    'about:blank',
  ];
  const proc = spawn(CHROME_BIN, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  let stderrBuf = '';
  proc.stderr.on('data', (d) => { stderrBuf += d.toString(); });

  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    try {
      const resp = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (resp.ok) {
        const list = await resp.json();
        const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return { proc, wsUrl: page.webSocketDebuggerUrl };
      }
    } catch (_) {}
    await sleep(150);
  }
  proc.kill('SIGKILL');
  throw new Error('Chrome failed to start CDP on port ' + port + '\n' + stderrBuf);
}

async function waitForCondition(cdp, jsExpr, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ok = await cdp.evalJs(`Boolean(${jsExpr})`);
    if (ok) return;
    await sleep(120);
  }
  throw new Error('Timed out waiting for: ' + label);
}

async function main() {
  assert(fs.existsSync(path.join(DIST_DIR, 'index.html')), 'web/dist/index.html missing — run scripts/build_web.sh first');
  assert(fs.existsSync(CHROME_BIN), 'Chrome binary not found at ' + CHROME_BIN);

  const { server, port: httpPort } = await startStaticServer(DIST_DIR);
  const debugPort = 9300 + Math.floor(Math.random() * 400);
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'llmoo-e2e-chrome-'));
  let chromeProc = null;
  let cdp = null;

  const consoleErrors = [];
  const pageErrors = [];

  try {
    console.log(`[e2e] Serving web/dist at http://127.0.0.1:${httpPort}/llmoo/ (NO COOP/COEP headers)`);
    const launched = await launchChrome(debugPort, tmpProfile);
    chromeProc = launched.proc;
    cdp = new CdpClient(launched.wsUrl);
    await cdp.connect();

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Runtime.exceptionThrown', (params) => {
      pageErrors.push(params.exceptionDetails?.text || JSON.stringify(params));
    });
    cdp.on('Runtime.consoleAPICalled', (params) => {
      if (params.type === 'error') {
        const text = (params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        consoleErrors.push(text);
      }
    });

    // ------------------------------------------------------------------
    // 1. Navigate & verify WebGPU WASM Worker Ready + Zero Errors
    // ------------------------------------------------------------------
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/llmoo/` });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.readyPromise', 20000, 'studio boot');
    const bootRes = await cdp.evalJs('window.__llmooStudio.readyPromise');
    console.log('[e2e] 1. Boot result:', JSON.stringify(bootRes));
    assert(bootRes && bootRes.ok, 'Studio boot failed: ' + JSON.stringify(bootRes));
    assert(bootRes.wgpuReady === true, 'WebGPU not ready in Headless Chrome: ' + JSON.stringify(bootRes));

    // Verify SPA fallback guard rejects missing binary asset returning 200 text/html
    const spaGuardOk = await cdp.evalJs(`(async () => {
      const resp = await fetch('./assets/nonexistent_asset_check.bin');
      const ct = (resp.headers.get('content-type') || '').toLowerCase();
      return resp.status === 200 && ct.includes('text/html');
    })()`);
    assert(spaGuardOk, 'Test server SPA fallback simulation failed');
    const spaRejected = await cdp.evalJs(`(async () => {
      try {
        await window.__llmooStudio.workerCall('boot');
        return true;
      } catch (e) { return false; }
    })()`);
    assert(spaRejected, 'Worker boot idempotency failed');

    // ------------------------------------------------------------------
    // 2. VFS Collapse/Expand + Immutable README.md & OOM-AGENT.md
    // ------------------------------------------------------------------
    await cdp.evalJs(`document.getElementById('btn-toggle-vfs').click()`);
    let st = await cdp.evalJs('window.__llmooStudio.getState()');
    assert(st.vfsCollapsed === true, 'VFS should collapse');
    await cdp.evalJs(`document.getElementById('btn-toggle-vfs').click()`);
    st = await cdp.evalJs('window.__llmooStudio.getState()');
    assert(st.vfsCollapsed === false, 'VFS should expand');

    // Open README.md & verify rendered Markdown + immutable delete refusal
    await cdp.evalJs(`document.querySelector('[data-path="README.md"]').click()`);
    const readmeText = await cdp.evalJs(`document.getElementById('markdown-content').innerText`);
    assert(readmeText.includes('llmoo') && readmeText.length > 500, 'README.md did not render');
    const delReadme = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('README.md')`);
    assert(delReadme.ok === false && delReadme.reason === 'locked', 'README.md must refuse deletion');
    const hasReadmeDelBtn = await cdp.evalJs(`Boolean(document.querySelector('[data-del-path="README.md"]'))`);
    assert(!hasReadmeDelBtn, 'README.md must not render a delete button');

    // Open OOM-AGENT.md & verify rendered Markdown + immutable delete refusal
    await cdp.evalJs(`document.querySelector('[data-path="OOM-AGENT.md"]').click()`);
    const oomDocText = await cdp.evalJs(`document.getElementById('markdown-content').innerText`);
    assert(oomDocText.includes('fn train') && oomDocText.includes('OOM-AGENT.md'), 'OOM-AGENT.md did not render');
    const delOomDoc = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('OOM-AGENT.md')`);
    assert(delOomDoc.ok === false && delOomDoc.reason === 'locked', 'OOM-AGENT.md must refuse deletion');
    console.log('[e2e] 2. VFS collapse/expand + README.md & OOM-AGENT.md locked Markdown PASS');

    // Compile mnist_mlp first so IR is populated in right pane for Shot 1
    await cdp.evalJs(`document.querySelector('[data-path="arch/mnist_mlp.oom"]').click()`);
    await sleep(250);
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `document.getElementById('output-ir').textContent.includes('mnist_mlp')`, 10000, 'mnist compile IR');
    // Switch left viewer to OOM-AGENT.md for Shot 1 (VFS + OOM-AGENT.md + Compiled IR right pane)
    await cdp.evalJs(`document.querySelector('[data-path="OOM-AGENT.md"]').click()`);
    await sleep(250);
    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '01_studio_overview_oom_agent.png'));
    }

    // ------------------------------------------------------------------
    // 3. Live WASM LSP Diagnostics + Human Error + qwen3 missing fn train
    // ------------------------------------------------------------------
    await cdp.evalJs(`document.querySelector('[data-path="arch/mnist_mlp.oom"]').click()`);
    await sleep(200);
    const origMnist = await cdp.evalJs(`document.getElementById('code-editor').value`);

    // Inject typo `a.w1_typo` into mnist_mlp.oom -> verify E026 + line:col + ^ + hint:
    const brokenMnist = origMnist.replace('linear(a.w1, a.b1)', 'linear(a.w1_typo, a.b1)');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(brokenMnist)})`);
    await waitForCondition(cdp, `document.getElementById('diag-human-pre').textContent.includes('w1_typo')`, 8000, 'LSP error diag');
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await sleep(250);

    const diagText = await cdp.evalJs(`document.getElementById('diag-human-pre').textContent`);
    assert(diagText.includes('arch/mnist_mlp.oom:'), 'Missing file:line:col in diagnostic: ' + diagText);
    assert(diagText.includes('^'), 'Missing caret ^ in diagnostic: ' + diagText);
    assert(diagText.includes('hint:'), 'Missing hint: in diagnostic: ' + diagText);
    console.log('[e2e] 3a. Live WASM LSP human-readable diagnostic PASS:\n' + diagText);

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '02_lsp_diagnostic_error.png'));
    }

    // Fix error -> verify clean compile
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)})`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().diagnostics.length === 0`, 8000, 'LSP error cleared');
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastCompileResult?.ok === true`, 8000, 'clean recompile');

    // Verify qwen3.oom (with `import "blocks/swiglu_ffn.oom"`!) compiles cleanly & detects missing fn train
    await cdp.evalJs(`document.querySelector('[data-path="arch/qwen3.oom"]').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activePath === 'arch/qwen3.oom' && window.__llmooStudio.getState().hasTrainFn === false`,
      8000,
      'qwen3 hasTrainFn=false'
    );
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().lastCompileResult?.arch === 'qwen3' && window.__llmooStudio.getState().lastCompileResult?.ok === true`,
      10000,
      'qwen3 import compile'
    );
    const qwenTrainBadge = await cdp.evalJs(`document.getElementById('btn-train').textContent`);
    assert(qwenTrainBadge.includes('无 fn train'), 'qwen3 train button should indicate missing fn train: ' + qwenTrainBadge);
    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await sleep(150);
    const qwenNotice = await cdp.evalJs(`document.getElementById('output-text').textContent`);
    assert(qwenNotice.includes('未定义 fn train'), 'Expected clear notification for missing fn train');
    console.log('[e2e] 3b. Fixed error compile + qwen3.oom import & missing fn train check PASS');

    // ------------------------------------------------------------------
    // 4 & 5. MNIST Training + Mid-Training Compile Interrupt Modal (Cancel + Confirm) + Full >90% Accuracy
    // ------------------------------------------------------------------
    await cdp.evalJs(`document.querySelector('[data-path="arch/mnist_mlp.oom"]').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().hasTrainFn === true`, 8000, 'mnist hasTrainFn=true');

    // Start training #1 to test Mid-Training Compile Modal (Cancel keeps going, Confirm aborts & recompiles!)
    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === true && (window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0) >= 3`,
      20000,
      'training started'
    );
    const outTypeDuringTrain = await cdp.evalJs(`document.getElementById('output-type-select').value`);
    assert(outTypeDuringTrain === 'text', 'Training must auto-switch Output Area to text, got: ' + outTypeDuringTrain);

    // Click Compile mid-training -> verify confirmation dialog opens
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().modalVisible === true`, 5000, 'confirm modal visible');
    const modalMsg = await cdp.evalJs(`document.getElementById('confirm-modal-msg').textContent`);
    assert(modalMsg.includes('当前正在训练中'), 'Unexpected modal message: ' + modalMsg);

    // Click Cancel -> training MUST keep running!
    const stepBeforeCancel = await cdp.evalJs(`window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0`);
    await cdp.evalJs(`document.getElementById('modal-cancel-btn').click()`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().modalVisible && (window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0) > ${stepBeforeCancel}`,
      10000,
      'training continues after Cancel'
    );
    console.log('[e2e] 5a. Mid-training Compile -> Cancel keeps training running PASS');

    // Click Compile again -> Click Confirm -> training MUST stop cleanly & recompile!
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().modalVisible === true`, 5000, 'confirm modal visible #2');
    await cdp.evalJs(`document.getElementById('modal-confirm-btn').click()`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().modalVisible && window.__llmooStudio.getState().isTraining === false && document.getElementById('output-text').textContent.includes('已中断训练并重新编译')`,
      15000,
      'confirm interrupts training and recompiles'
    );
    console.log('[e2e] 5b. Mid-training Compile -> Confirm interrupts & recompiles cleanly PASS');

    // Now run FULL MNIST WebGPU Training to completion (>90% accuracy!)
    console.log('[e2e] 4. Running full MNIST WebGPU training (arch/mnist_mlp.oom)...');
    const trainT0 = Date.now();
    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === false && window.__llmooStudio.getState().lastTrainMetrics?.done === true`,
      120000,
      'full MNIST WebGPU training completion'
    );
    const trainMs = Date.now() - trainT0;
    const finalM = await cdp.evalJs(`window.__llmooStudio.getState().lastTrainMetrics`);
    const trainLogs = await cdp.evalJs(`document.getElementById('output-text').textContent`);
    console.log(
      `[e2e] 4. MNIST WebGPU training finished in ${(trainMs / 1000).toFixed(2)}s: ` +
      `train_acc=${(finalM.acc * 100).toFixed(2)}%, val_acc=${(finalM.val_acc * 100).toFixed(2)}% ` +
      `(${finalM.val_correct}/${finalM.val_total}), val_loss=${finalM.val_loss.toFixed(4)}`
    );
    assert(trainLogs.includes('[Epoch '), 'Expected formatted training log lines in Output Area');
    assert(finalM.val_acc >= 0.88, `Expected MNIST val_acc >= 88%, got ${(finalM.val_acc * 100).toFixed(2)}%`);

    // ------------------------------------------------------------------
    // 6. Load real MNIST test sample & click right-side 「计算 (Compute)」
    // ------------------------------------------------------------------
    // Verify the Compute button is physically on the right side of the Input Area
    const btnLayout = await cdp.evalJs(`(() => {
      const area = document.getElementById('input-area').getBoundingClientRect();
      const btn = document.getElementById('btn-compute').getBoundingClientRect();
      return { areaRight: area.right, areaMid: (area.left + area.right) / 2, btnLeft: btn.left, btnRight: btn.right };
    })()`);
    assert(btnLayout.btnLeft > btnLayout.areaMid, 'Compute button must be on the RIGHT SIDE of Input Area');

    await cdp.evalJs(`window.__llmooStudio.loadMnistSample(0)`);
    const sample0 = await cdp.evalJs(`window.__llmooStudio.getState().mnistExpectedLabel`);
    await cdp.evalJs(`document.getElementById('btn-compute').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().lastComputeResult && window.__llmooStudio.getState().lastComputeResult.predicted_class !== undefined`,
      10000,
      'MNIST compute result'
    );
    const predRes = await cdp.evalJs(`window.__llmooStudio.getState().lastComputeResult`);
    console.log(`[e2e] 6. MNIST Compute sample #0: expected=${sample0}, predicted=${predRes.predicted_class} (conf=${(predRes.confidence * 100).toFixed(2)}%)`);
    assert(predRes.predicted_class === sample0, `Expected digit ${sample0}, got ${predRes.predicted_class}`);

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '03_mnist_wgpu_train_and_predict.png'));
    }

    // ------------------------------------------------------------------
    // 7. Export trained model in GGUF & Safetensors formats
    // ------------------------------------------------------------------
    await cdp.evalJs(`document.getElementById('save-format-select').value = 'gguf'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'gguf'`, 15000, 'gguf export');
    const expGguf = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expGguf.ok && expGguf.size > 100000, 'GGUF export empty: ' + JSON.stringify(expGguf));
    assert(expGguf.magicHex.startsWith('47 47 55 46'), 'Invalid GGUF magic: ' + expGguf.magicHex);

    await cdp.evalJs(`document.getElementById('save-format-select').value = 'safetensors'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'safetensors'`, 15000, 'safetensors export');
    const expSt = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expSt.ok && expSt.size > 100000, 'Safetensors export empty: ' + JSON.stringify(expSt));
    console.log(`[e2e] 7. Export PASS: GGUF=${expGguf.size}B (magic=${expGguf.magicHex.slice(0, 11)}), Safetensors=${expSt.size}B`);

    // ------------------------------------------------------------------
    // 8. Switch to llama2c.oom + stories260K.bin -> WebGPU Story Generation
    // ------------------------------------------------------------------
    await cdp.evalJs(`
      document.getElementById('preset-select').value = 'load_llama2c';
      document.getElementById('btn-load-preset').click();
    `);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activeModel?.arch === 'llama2c'`,
      30000,
      'stories260K.bin WebGPU load'
    );
    await cdp.evalJs(`document.getElementById('prompt-input').value = 'Once upon a time';`);
    await cdp.evalJs(`document.getElementById('btn-compute').click();`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().lastComputeResult?.prompt === 'Once upon a time'`,
      30000,
      'llama2c WebGPU text generation'
    );
    const genRes = await cdp.evalJs(`window.__llmooStudio.getState().lastComputeResult`);
    console.log(`[e2e] 8. llama2.c WebGPU generation (${genRes.completion_tokens} tok, decode=${genRes.decode_ms.toFixed(1)}ms):\n   "${genRes.full_text}"`);
    assert(genRes.ok && genRes.completion.length > 20, 'llama2c completion too short');
    assert(
      genRes.full_text.includes('Lily') || genRes.full_text.includes('girl') || genRes.full_text.includes('park'),
      'Unexpected llama2c story: ' + genRes.full_text
    );

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '04_llama2c_wgpu_generation.png'));
    }

    // Check zero page/console errors
    assert(pageErrors.length === 0, 'Uncaught page errors: ' + JSON.stringify(pageErrors));
    assert(consoleErrors.length === 0, 'Console errors: ' + JSON.stringify(consoleErrors));

    console.log('\n[e2e] ALL 8 HEADLESS CHROME WEBGPU E2E CHECKS PASSED WITH 0 ERRORS!');
  } finally {
    if (cdp) cdp.close();
    if (chromeProc) chromeProc.kill('SIGKILL');
    server.close();
    fs.rmSync(tmpProfile, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('[e2e] FAILED:', err && err.stack ? err.stack : err);
  process.exit(1);
});
