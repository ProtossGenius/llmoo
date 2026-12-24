#!/usr/bin/env node
/**
 * Comprehensive Automated Headless Chrome WebGPU E2E Test Suite for llmoo WebGPU Studio
 * Tests:
 * - Permanent ?v=<sha256_8> cache-busting on HTML/CSS/JS/Worker/WASM + unified arch/blocks/swiglu_ffn.oom
 * - ALL 10 Zero-ML-Background Curriculum Levels (Lv 1–6 Train + Lv 7 LLM + Lv 8 Whisper ASR + Lv 9 Codec-TTS + Lv 10 DiT)
 * - Left-Panel #btn-validate-dataset placement above #btn-level-verify + immediate per-sample validation logs + skip-retrain
 * - Manual level-switch user-edit preservation (localStorage) + ↺ 重置为本关起点
 * - 100% offline Temml MathML rendering across ALL 10 levels (#level-concept-doc & #level-op-cards)
 * - Editable VFS editor.json hot-reload (vim.enabled, insertExitKey, acceptKey) + bidirectional toolbar sync
 * - Full Vim keys (jj/jk insert exit, u undo, Ctrl-r redo WITHOUT page reload, yy, gd) + Copy/Cut/Paste
 * - Go-to-Definition (Ctrl+], Ctrl+Click, Vim gd) for same-file & cross-file imports + Jump-Back (Ctrl-o)
 * - CodeMirror 6 + WASM oom-lsp completions (a., init(, @use("), Tab/Enter accept, snippets, formatting)
 * - Hierarchical VFS (locked docs, New Folder, 3-fn .oom skeleton, JSZip .zip import, @use auto-expand)
 * - Mid-Training Compile Modal, MNIST Compute, and GGUF/Safetensors Export.
 *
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
  '.csv': 'text/csv; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.safetensors': 'application/octet-stream',
  '.wav': 'audio/wav',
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
      // Mirror Cloudflare Pages /llmoo/ subpath mounting!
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
        // Simulate Cloudflare Pages SPA fallback (200 text/html, NO COOP/COEP headers!)
        const fallback = fs.readFileSync(path.join(rootDir, 'index.html'));
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(fallback);
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const ct = MIME_TYPES[ext] || 'application/octet-stream';
      const stat = fs.statSync(filePath);
      // Deliberately NO COOP / NO COEP headers to mirror live Cloudflare Pages!
      res.writeHead(200, {
        'Content-Type': ct,
        'Content-Length': stat.size,
        'Cache-Control': 'no-cache',
      });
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

function verifyDistCacheBusting() {
  const distHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'), 'utf8');
  const distApp = fs.readFileSync(path.join(DIST_DIR, 'app.min.js'), 'utf8');
  const distWorker = fs.readFileSync(path.join(DIST_DIR, 'worker.min.js'), 'utf8');
  const distPreload = fs.readFileSync(path.join(DIST_DIR, 'vfs_text_preload.min.js'), 'utf8');

  const expectedHtmlRefs = [
    'style.css',
    'vfs_text_preload.min.js',
    'levels/curriculum.min.js',
    'vendor/jszip.min.js',
    'vendor/temml.min.js',
    'vendor/codemirror6.min.js',
    'app.min.js',
  ];
  for (const rel of expectedHtmlRefs) {
    const re = new RegExp(`["']\\./${rel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\?v=[0-9a-f]{8}["']`);
    assert(re.test(distHtml), `Missing ?v=<sha256_8> cache-buster in dist/index.html for ${rel}`);
  }
  assert(/new Worker\(['"]\.\/worker\.min\.js\?v=[0-9a-f]{8}['"]\)/.test(distApp),
    'Missing ?v=<sha256_8> cache-buster for worker.min.js in dist/app.min.js');
  assert(/importScripts\(['"]\.\/llmoo_web\.min\.js\?v=[0-9a-f]{8}['"]\)/.test(distWorker),
    'Missing ?v=<sha256_8> cache-buster for llmoo_web.min.js in dist/worker.min.js');
  assert(/['"]\.\/llmoo_web\.wasm\?v=[0-9a-f]{8}['"]/.test(distWorker),
    'Missing ?v=<sha256_8> cache-buster for llmoo_web.wasm in dist/worker.min.js');

  // Dynamically verify EVERY arch/*.oom and arch/blocks/*.oom on disk is preloaded in vfs_text_preload.min.js
  const archDir = path.join(ROOT_DIR, 'arch');
  const expectedArchFiles = [];
  function walkArch(dir) {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walkArch(full);
      else if (ent.isFile() && ent.name.endsWith('.oom')) {
        expectedArchFiles.push(path.relative(ROOT_DIR, full).replace(/\\/g, '/'));
      }
    }
  }
  walkArch(archDir);
  assert(expectedArchFiles.length >= 25, 'Expected at least 25 arch/*.oom + arch/blocks/*.oom files, found ' + expectedArchFiles.length);
  assert(!expectedArchFiles.includes('arch/blocks/custom_moe.oom'), 'arch/blocks/custom_moe.oom must NOT exist');
  assert(!distPreload.includes('"path":"arch/blocks/custom_moe.oom"'), 'vfs_text_preload must NOT contain arch/blocks/custom_moe.oom');
  for (const lockedDoc of ['README.md', 'README_ZH.md', 'OOM-AGENT.md']) {
    assert(
      distPreload.includes(`"path":"${lockedDoc}","kind":"doc","locked":true`),
      'vfs_text_preload missing locked doc: ' + lockedDoc
    );
  }
  for (const rel of expectedArchFiles) {
    assert(distPreload.includes(`"path":"${rel}"`), 'vfs_text_preload missing bundled arch file: ' + rel);
  }
  assert(!distPreload.includes('"path":"levels/blocks/gated_ffn.oom"') && !distPreload.includes('"path":"levels/blocks/tiny_swiglu_ffn.oom"'),
    'vfs_text_preload must NOT contain obsolete gated_ffn.oom or tiny_swiglu_ffn.oom entries');
  console.log(`[e2e] 0. Permanent ?v=<sha256_8> cache-busting + ALL ${expectedArchFiles.length} bundled arch/*.oom & arch/blocks/*.oom preload PASS`);
  return expectedArchFiles;
}

async function main() {
  assert(fs.existsSync(path.join(DIST_DIR, 'index.html')), 'web/dist/index.html missing — run scripts/build_web.sh first');
  assert(fs.existsSync(CHROME_BIN), 'Chrome binary not found at ' + CHROME_BIN);

  const expectedArchFiles = verifyDistCacheBusting();

  const { server, port: httpPort } = await startStaticServer(DIST_DIR);
  const debugPort = 9300 + Math.floor(Math.random() * 400);
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'llmoo-e2e-chrome-'));
  let chromeProc = null;
  let cdp = null;

  const consoleErrors = [];
  const pageErrors = [];
  const externalRequests = [];

  async function sendKey(key, code, text = '', windowsVirtualKeyCode = 0, modifiers = 0) {
    await cdp.send('Input.dispatchKeyEvent', {
      type: text ? 'keyDown' : 'rawKeyDown',
      key,
      code,
      text,
      unmodifiedText: text,
      windowsVirtualKeyCode,
      nativeVirtualKeyCode: windowsVirtualKeyCode,
      modifiers,
    });
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'keyUp',
      key,
      code,
      windowsVirtualKeyCode,
      nativeVirtualKeyCode: windowsVirtualKeyCode,
      modifiers,
    });
  }

  async function typeString(str) {
    for (const ch of str) {
      await cdp.send('Input.insertText', { text: ch });
      await sleep(10);
    }
  }

  async function dragElementByX(selector, deltaX, steps = 8) {
    const rect = await cdp.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    })()`);
    assert(rect && rect.width > 0 && rect.height > 0, `dragElementByX target not visible: ${selector} -> ${JSON.stringify(rect)}`);
    const startX = Math.round(rect.left + rect.width / 2);
    const startY = Math.round(rect.top + rect.height / 2);
    await cdp.send('Input.dispatchMouseEvent', {
      type: 'mouseMoved',
      x: startX,
      y: startY,
      button: 'none',
      buttons: 0,
    });
    await cdp.send('Input.dispatchMouseEvent', {
      type: 'mousePressed',
      x: startX,
      y: startY,
      button: 'left',
      buttons: 1,
      clickCount: 1,
    });
    const n = Math.max(1, steps);
    for (let i = 1; i <= n; i++) {
      const curX = Math.round(startX + (deltaX * i) / n);
      await cdp.send('Input.dispatchMouseEvent', {
        type: 'mouseMoved',
        x: curX,
        y: startY,
        button: 'left',
        buttons: 1,
      });
      await sleep(12);
    }
    const endX = Math.round(startX + deltaX);
    await cdp.send('Input.dispatchMouseEvent', {
      type: 'mouseReleased',
      x: endX,
      y: startY,
      button: 'left',
      buttons: 0,
      clickCount: 1,
    });
    await sleep(40);
  }

  async function dblClickElement(selector) {
    const rect = await cdp.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    })()`);
    assert(rect && rect.width > 0 && rect.height > 0, `dblClickElement target not visible: ${selector} -> ${JSON.stringify(rect)}`);
    const cx = Math.round(rect.left + rect.width / 2);
    const cy = Math.round(rect.top + rect.height / 2);
    for (const clickCount of [1, 2]) {
      await cdp.send('Input.dispatchMouseEvent', {
        type: 'mousePressed',
        x: cx,
        y: cy,
        button: 'left',
        buttons: 1,
        clickCount,
      });
      await cdp.send('Input.dispatchMouseEvent', {
        type: 'mouseReleased',
        x: cx,
        y: cy,
        button: 'left',
        buttons: 0,
        clickCount,
      });
      await sleep(25);
    }
    await sleep(40);
  }

  try {
    console.log(`[e2e] Serving web/dist at http://127.0.0.1:${httpPort}/llmoo/ (NO COOP/COEP headers)`);
    const launched = await launchChrome(debugPort, tmpProfile);
    chromeProc = launched.proc;
    cdp = new CdpClient(launched.wsUrl);
    await cdp.connect();

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Network.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Network.requestWillBeSent', (params) => {
      const url = params.request?.url || '';
      if (
        url &&
        !url.startsWith(`http://127.0.0.1:${httpPort}/`) &&
        !url.startsWith('blob:') &&
        !url.startsWith('data:') &&
        url !== 'about:blank'
      ) {
        externalRequests.push(url);
      }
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

    // =========================================================================
    // 1. Navigate with ?lang=en -> Verify Left-First Default `Levels & Ops` Tab,
    //    Full English Boot + 11 Levels + Zero Metaphor Audit + block Syntax + ?lang=zh Live Toggle + WebGPU Boot
    // =========================================================================
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/llmoo/?lang=en` });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't=0 VFS paint');

    const t0Snap = await cdp.evalJs(`(() => {
      const linkHref = document.querySelector('link[rel="stylesheet"]')?.getAttribute('href') || '';
      const scriptSrcs = Array.from(document.querySelectorAll('script[src]')).map(s => s.getAttribute('src') || '');
      const st = window.__llmooStudio.getState();
      const tabGame = document.getElementById('sidebar-tab-game');
      const tabVfs = document.getElementById('sidebar-tab-vfs');
      const tabsBar = document.getElementById('sidebar-tabs');
      const tabOrder = tabsBar ? Array.from(tabsBar.children).map((c) => c.id) : [];
      const rGame = tabGame?.getBoundingClientRect();
      const rVfs = tabVfs?.getBoundingClientRect();
      const panelGame = document.getElementById('sidebar-panel-game');
      const panelVfs = document.getElementById('sidebar-panel-vfs');
      return {
        lang: st.lang,
        htmlLang: document.documentElement.lang,
        compileText: document.getElementById('btn-compile')?.textContent?.trim(),
        formatText: document.getElementById('btn-format-oom')?.textContent?.trim(),
        tabGameText: tabGame?.textContent?.trim(),
        tabOrder,
        tabGameLeftOfVfs: Boolean(rGame && rVfs && rGame.left < rVfs.left),
        sidebarTabDefault: st.sidebarTab,
        tabGameActive: Boolean(tabGame && tabGame.classList.contains('active')),
        panelGameVisible: Boolean(panelGame && !panelGame.classList.contains('hidden')),
        panelVfsHidden: Boolean(panelVfs && panelVfs.classList.contains('hidden')),
        activePathDefault: st.activePath,
        t0Painted: st.t0Painted,
        hasReadme: Boolean(document.querySelector('[data-path="README.md"]')),
        hasReadmeZh: Boolean(document.querySelector('[data-path="README_ZH.md"]')),
        hasOomAgent: Boolean(document.querySelector('[data-path="OOM-AGENT.md"]')),
        hasEditorJson: Boolean(document.querySelector('[data-path="editor.json"]')),
        hasCm6: Boolean(document.querySelector('.cm-editor')),
        hasTemml: Boolean(window.temml && typeof window.temml.renderToString === 'function'),
        githubHref: document.getElementById('link-github-repo')?.getAttribute('href'),
        githubTarget: document.getElementById('link-github-repo')?.getAttribute('target'),
        githubHasSvg: Boolean(document.querySelector('#link-github-repo svg')),
        acceptKeyDefault: document.getElementById('select-accept-key')?.value,
        backendDefault: document.getElementById('backend-select')?.value,
        backendWgpuOptEn: document.querySelector('#backend-select option[value="wgpu"]')?.textContent?.trim(),
        backendCpuOptEn: document.querySelector('#backend-select option[value="cpu"]')?.textContent?.trim(),
        vimDefault: st.vimEnabled,
        validateInRunBar: Boolean(document.querySelector('#run-bar #btn-validate-dataset')),
        validateInGameDetail: Boolean(document.querySelector('#game-level-detail #btn-validate-dataset')),
        presetSelectGone: document.getElementById('preset-select') === null,
        btnLoadPresetGone: document.getElementById('btn-load-preset') === null,
        saveFormatInRunBar: Boolean(document.querySelector('#run-bar #save-format-select')),
        runControlBtnIds: Array.from(document.querySelectorAll('#run-bar .run-controls button')).map((b) => b.id),
        exportBtnText: document.getElementById('btn-export')?.textContent?.trim(),
        levelCount: window.LLMOO_CURRICULUM?.length || 0,
        lv1EnTitle: document.querySelector('#game-level-detail .lvl-title')?.textContent?.trim(),
        originalArchCount: (st.originalArchKeys || []).length,
        linkHref,
        scriptSrcs,
      };
    })()`);
    assert(
      t0Snap.tabOrder[0] === 'sidebar-tab-game' &&
        t0Snap.tabOrder[1] === 'sidebar-tab-vfs' &&
        t0Snap.tabGameLeftOfVfs &&
        t0Snap.sidebarTabDefault === 'game' &&
        t0Snap.tabGameActive &&
        t0Snap.panelGameVisible &&
        t0Snap.panelVfsHidden &&
        t0Snap.activePathDefault === 'levels/lv1_perceptron.oom',
      '#sidebar-tab-game must be left of #sidebar-tab-vfs and active by default loading active level: ' + JSON.stringify(t0Snap)
    );
    assert(t0Snap.lang === 'en' && t0Snap.htmlLang === 'en' && t0Snap.compileText.includes('Compile & Load') && t0Snap.exportBtnText.includes('Export Model') && t0Snap.formatText === 'Format' && t0Snap.lv1EnTitle === 'Linear Classifier',
      '?lang=en initial English UI & curriculum boot failed: ' + JSON.stringify(t0Snap));
    assert(
      t0Snap.presetSelectGone &&
        t0Snap.btnLoadPresetGone &&
        !t0Snap.saveFormatInRunBar &&
        JSON.stringify(t0Snap.runControlBtnIds) === JSON.stringify(['btn-compile', 'btn-train', 'btn-export']),
      'Simplified 3-button #run-bar assertion failed: ' + JSON.stringify({
        presetSelectGone: t0Snap.presetSelectGone,
        btnLoadPresetGone: t0Snap.btnLoadPresetGone,
        saveFormatInRunBar: t0Snap.saveFormatInRunBar,
        runControlBtnIds: t0Snap.runControlBtnIds,
      })
    );
    assert(t0Snap.t0Painted && t0Snap.hasReadme && t0Snap.hasReadmeZh && t0Snap.hasOomAgent && t0Snap.hasEditorJson && t0Snap.hasCm6 && t0Snap.hasTemml,
      'Instant t=0 VFS, editor.json, CodeMirror 6 & Temml paint failed: ' + JSON.stringify(t0Snap));
    assert(t0Snap.githubHref === 'https://github.com/ProtossGenius/llmoo' && t0Snap.githubTarget === '_blank' && t0Snap.githubHasSvg,
      'GitHub repo link invalid: ' + JSON.stringify(t0Snap));
    assert(t0Snap.acceptKeyDefault === 'tab', 'Default accept key must be tab, got: ' + t0Snap.acceptKeyDefault);
    assert(
      t0Snap.backendDefault === 'wgpu' &&
        t0Snap.backendWgpuOptEn === 'WebGPU (Default)' &&
        t0Snap.backendCpuOptEn === 'CPU (WASM)',
      'Default #backend-select must be wgpu with EN labels, got: ' + JSON.stringify({
        backendDefault: t0Snap.backendDefault,
        wgpuOpt: t0Snap.backendWgpuOptEn,
        cpuOpt: t0Snap.backendCpuOptEn,
      })
    );
    assert(t0Snap.vimDefault === true, 'Vim should default to enabled via editor.json');
    assert(!t0Snap.validateInRunBar, '#btn-validate-dataset MUST NOT be in Right Pane #run-bar!');
    assert(t0Snap.validateInGameDetail, '#btn-validate-dataset MUST be in Left Level Panel #game-level-detail on Lv 1!');
    assert(t0Snap.levelCount === 11, 'Expected 11 curriculum levels, got ' + t0Snap.levelCount);
    assert(t0Snap.originalArchCount === expectedArchFiles.length, `Expected ${expectedArchFiles.length} original arch keys, got ${t0Snap.originalArchCount}`);
    assert(/\?v=[0-9a-f]{8}$/.test(t0Snap.linkHref), 'Stylesheet href missing ?v=<hash>: ' + t0Snap.linkHref);
    assert(t0Snap.scriptSrcs.every((s) => /\?v=[0-9a-f]{8}$/.test(s)), 'Script src missing ?v=<hash>: ' + JSON.stringify(t0Snap.scriptSrcs));

    // Verify Lv 4, Lv 6, Lv 11 curriculum .oom scripts use `block` in `fn arch` (ZERO `import ... mapping`)
    const blockSyntaxAudit = await cdp.evalJs(`(() => {
      const lv4 = window.LLMOO_LEVEL_HELPERS.getLevelById('lv4');
      const lv6 = window.LLMOO_LEVEL_HELPERS.getLevelById('lv6');
      const lv11 = window.LLMOO_LEVEL_HELPERS.getLevelById('lv11');
      const lv11Src = window.LLMOO_LEVEL_HELPERS.buildLv11ComprehensiveOom();
      const allSrcs = [lv4.starterOom, lv4.referenceOom, lv6.starterOom, lv6.referenceOom, lv11.starterOom, lv11Src];
      const hasLegacyImportMapping = allSrcs.some((s) => /import\\s+"[^"]+"[^\\n]*\\bmapping\\b/.test(s));
      return {
        hasLegacyImportMapping,
        lv4RefHasBlock: lv4.referenceOom.includes('block ffn: swiglu_ffn mapping {') && lv4.referenceOom.includes('h = h >> a.ffn();'),
        lv6RefHasBlock: lv6.referenceOom.includes('block swiglu_ffn;') && lv6.referenceOom.includes('h = h >> b.swiglu_ffn();'),
        lv11HasBlock: lv11Src.includes('block swiglu_ffn;') && lv11Src.includes('x = x >> b.swiglu_ffn();') && lv11Src.includes('block attn_norm: rmsnorm_block mapping'),
      };
    })()`);
    assert(
      !blockSyntaxAudit.hasLegacyImportMapping &&
        blockSyntaxAudit.lv4RefHasBlock &&
        blockSyntaxAudit.lv6RefHasBlock &&
        blockSyntaxAudit.lv11HasBlock,
      'Curriculum Lv 4 / Lv 6 / Lv 11 block syntax migration failed: ' + JSON.stringify(blockSyntaxAudit)
    );

    // Audit 100% Temml MathML rendering + ZERO metaphors/exaggerated copy across ALL 11 levels in ENGLISH mode (?lang=en)!
    const FORBIDDEN_EN = ['RED BOSS', 'BOSS', 'Dirty Work', 'X-Ray', 'scorecard', 'assembly line', 'one-way valve', 'straight ruler', 'express highway', 'skip highway', 'smooth valve', 'volume leveler', 'Zero-Mean Ruler', 'Heart of Modern'];
    for (let n = 1; n <= 11; n++) {
      const lvId = 'lv' + n;
      await cdp.evalJs(`window.__llmooStudio.selectLevel('${lvId}', false)`);
      const enAudit = await cdp.evalJs(`(() => {
        const docBox = document.getElementById('level-concept-doc');
        const opBox = document.getElementById('level-op-cards');
        const detailTxt = document.getElementById('game-level-detail')?.textContent || '';
        const listTxt = document.getElementById('game-level-list')?.textContent || '';
        const docTxt = docBox ? docBox.textContent : '';
        const opTxt = opBox ? opBox.textContent : '';
        const opFormulas = Array.from(document.querySelectorAll('#level-op-cards .op-card-formula'));
        const allOpHaveMath = opFormulas.length > 0 && opFormulas.every((el) => el.querySelectorAll('math').length >= 1);
        const rawCheck = (t) => t.includes('$') || /\\\\(?:frac|sqrt|sum|leftarrow|sigma|odot|mathrm|text\\{)/.test(t);
        const forbidden = ${JSON.stringify(FORBIDDEN_EN)};
        const fullTxt = (listTxt + ' ' + detailTxt).toLowerCase();
        const foundForbidden = forbidden.filter((w) => fullTxt.includes(w.toLowerCase()));
        return {
          docMathCount: docBox ? docBox.querySelectorAll('math').length : 0,
          allOpHaveMath,
          docHasRaw: rawCheck(docTxt),
          opHasRaw: rawCheck(opTxt),
          foundForbidden,
          title: document.querySelector('#game-level-detail .lvl-title')?.textContent?.trim() || '',
        };
      })()`);
      assert(enAudit.docMathCount >= 1 && enAudit.allOpHaveMath && !enAudit.docHasRaw && !enAudit.opHasRaw,
        `100% EN MathML audit failed on ${lvId}: ` + JSON.stringify(enAudit));
      assert(enAudit.foundForbidden.length === 0,
        `Forbidden metaphor/rhetoric in EN ${lvId}: ` + JSON.stringify(enAudit.foundForbidden));
      if (n === 11) {
        assert(enAudit.title.includes('Comprehensive Usage Example'),
          'Lv 11 EN title must include "Comprehensive Usage Example", got: ' + enAudit.title);
      }
    }

    // Live toggle EN -> ZH via #btn-lang-toggle WITHOUT reloading page!
    await cdp.evalJs(`window.__llmooLangNoReload = 777; document.getElementById('btn-lang-toggle').click();`);
    await sleep(60);
    const afterLangToggle = await cdp.evalJs(`({
      sentinel: window.__llmooLangNoReload,
      lang: window.__llmooStudio.getState().lang,
      search: window.location.search,
      compileText: document.getElementById('btn-compile')?.textContent?.trim(),
      exportText: document.getElementById('btn-export')?.textContent?.trim(),
      formatText: document.getElementById('btn-format-oom')?.textContent?.trim(),
      backendWgpuOptZh: document.querySelector('#backend-select option[value="wgpu"]')?.textContent?.trim(),
    })`);
    assert(afterLangToggle.sentinel === 777 && afterLangToggle.lang === 'zh' &&
      afterLangToggle.search.includes('lang=zh') && afterLangToggle.compileText.includes('编译加载') &&
      afterLangToggle.exportText.includes('导出模型') &&
      afterLangToggle.formatText === '格式化' && afterLangToggle.backendWgpuOptZh === 'WebGPU (默认)',
      'Live #btn-lang-toggle EN -> ZH switch failed: ' + JSON.stringify(afterLangToggle));
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('vfs')`);

    const bootRes = await cdp.evalJs('window.__llmooStudio.readyPromise');
    await cdp.evalJs('window.__llmooStudio.assetsSyncPromise()');
    console.log('[e2e] 1. ?lang=en boot + simplified 3-button #run-bar + ALL 11 EN MathML + live ?lang=zh toggle + ?v=<sha256_8> + WebGPU Boot PASS:', JSON.stringify(bootRes));
    assert(bootRes && bootRes.ok && bootRes.wgpuReady === true, 'WebGPU boot failed: ' + JSON.stringify(bootRes));

    // Verify Global Progress Bar captured streaming WASM & asset phases
    const actCount = await cdp.evalJs('window.__llmooStudio.getState().activityHistoryCount');
    assert(actCount >= 5, 'Expected Global Progress Bar activity phases >= 5, got ' + actCount);

    // =========================================================================
    // 2. Hierarchical VFS: Locked README/OOM-AGENT, New Folder, New 3-fn .oom Skeleton, .zip JSZip Import
    // =========================================================================
    const delReadme = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('README.md')`);
    const delReadmeZh = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('README_ZH.md')`);
    const delAgent = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('OOM-AGENT.md')`);
    assert(delReadme.ok === false && delReadme.reason === 'locked', 'README.md must be locked');
    assert(delReadmeZh.ok === false && delReadmeZh.reason === 'locked', 'README_ZH.md must be locked');
    assert(delAgent.ok === false && delAgent.reason === 'locked', 'OOM-AGENT.md must be locked');
    assert(!(await cdp.evalJs(`Boolean(document.querySelector('[data-del-path="README.md"]'))`)), 'README.md must have no delete btn');
    assert(!(await cdp.evalJs(`Boolean(document.querySelector('[data-del-path="README_ZH.md"]'))`)), 'README_ZH.md must have no delete btn');

    await cdp.evalJs(`document.querySelector('[data-path="OOM-AGENT.md"]').click()`);
    const agentText = await cdp.evalJs(`document.getElementById('markdown-content').innerText`);
    assert(agentText.includes('fn train') && agentText.includes('@use'), 'OOM-AGENT.md markdown missing key sections');

    await cdp.evalJs(`
      document.getElementById('btn-new-folder').click();
      document.getElementById('new-folder-name-input').value = 'custom_lab/v1';
      document.getElementById('new-folder-create-btn').click();
    `);
    const folders = await cdp.evalJs('window.__llmooStudio.getState().folderList');
    assert(folders.includes('custom_lab') && folders.includes('custom_lab/v1'), 'Nested folder creation failed: ' + JSON.stringify(folders));

    await cdp.evalJs(`
      document.getElementById('btn-new-file').click();
      document.getElementById('new-file-name-input').value = 'custom_lab/v1/my_net.oom';
      document.getElementById('new-file-create-btn').click();
    `);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'custom_lab/v1/my_net.oom'`, 8000, 'new oom opened');
    const skelSrc = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(skelSrc.includes('@arch("my_net")') && skelSrc.includes('fn arch(') && skelSrc.includes('fn forward(') && skelSrc.includes('fn train('),
      'New .oom must contain 3-function skeleton: ' + skelSrc.slice(0, 200));
    await waitForCondition(cdp, `window.__llmooStudio.getState().diagnostics.length === 0`, 8000, 'skeleton 0 diagnostics');

    const zipImportRes = await cdp.evalJs(`(async () => {
      const z = new window.JSZip();
      z.file('zip_pack/tiny_block.oom', 'fn arch(cfg: Config) -> Arch { let d = cfg.int("d", 8); weight w("w"): f32[d, d] init(xavier_uniform); }\\nfn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] { return x >> linear(a.w); }\\n');
      z.file('zip_pack/notes.txt', 'hello from jszip');
      const u8 = await z.generateAsync({ type: 'uint8array' });
      return await window.__llmooStudio.importZipBytes('demo_bundle.zip', u8);
    })()`);
    assert(zipImportRes.ok && zipImportRes.files.includes('zip_pack/tiny_block.oom'), 'JSZip import failed: ' + JSON.stringify(zipImportRes));

    // 2b. Verify ALL bundled arch/*.oom & arch/blocks/*.oom are present in VFS, indeletable, editable + ↺ 恢复原样 works,
    //     with ZERO raw HuggingFace jump links!
    const archCheck = await cdp.evalJs(`(async () => {
      const expected = ${JSON.stringify(expectedArchFiles)};
      const fileList = window.__llmooStudio.getState().fileList;
      const missing = expected.filter((p) => !fileList.includes(p));
      const delBtnOnLlama = Boolean(document.querySelector('[data-del-path="arch/llama2c.oom"]'));
      const delTry = await window.__llmooStudio.tryDeleteFile('arch/llama2c.oom');
      const wasmDel = await window.__llmooStudio.workerCall('vfs_remove_file', { path: 'arch/llama2c.oom' });

      // Open arch/llama2c.oom, verify #arch-hub-bar has tri-state Green status icon & NO raw HF <a> link
      window.__llmooStudio.openFile('arch/llama2c.oom');
      const origText = window.__llmooStudio.getEditorSource();
      const hubVisible = window.__llmooStudio.getState().archHubBarVisible;
      const rawHfLinksCount = document.querySelectorAll('#arch-hub-bar a[href*="huggingface.co"], #vfs-tree a[href*="huggingface.co"]').length;
      const llamaHubStatus = document.querySelector('#arch-hub-bar [data-oom-model-status]')?.getAttribute('data-oom-model-status');
      const restoreBefore = window.__llmooStudio.getState().archRestoreVisible;

      window.__llmooStudio.setEditorSource('// TEMP_USER_EDIT_ON_ARCH\\n' + origText);
      const restoreAfterEdit = window.__llmooStudio.getState().archRestoreVisible;
      const restoreLabel = document.getElementById('btn-arch-restore')?.textContent?.trim();

      document.getElementById('btn-arch-restore').click();
      await new Promise((r) => setTimeout(r, 120));
      const restoreAfterClick = window.__llmooStudio.getState().archRestoreVisible;
      const restoredText = window.__llmooStudio.getEditorSource();

      return {
        missing,
        delBtnOnLlama,
        delTry,
        wasmDel,
        hubVisible,
        rawHfLinksCount,
        llamaHubStatus,
        restoreBefore,
        restoreAfterEdit,
        restoreLabel,
        restoreAfterClick,
        restoredExact: restoredText === origText,
      };
    })()`);
    assert(
      archCheck.missing.length === 0 &&
        !archCheck.delBtnOnLlama &&
        archCheck.delTry.ok === false &&
        archCheck.delTry.reason === 'protected_arch' &&
        archCheck.wasmDel.ok === false &&
        archCheck.hubVisible &&
        archCheck.rawHfLinksCount === 0 &&
        archCheck.llamaHubStatus === 'ready' &&
        !archCheck.restoreBefore &&
        archCheck.restoreAfterEdit &&
        archCheck.restoreLabel.includes('恢复原样') &&
        !archCheck.restoreAfterClick &&
        archCheck.restoredExact,
      'Bundled arch/ protection, tri-state hub bar, or ↺ Restore Original failed: ' + JSON.stringify(archCheck)
    );
    console.log(`[e2e] 2. Hierarchical VFS + ALL ${expectedArchFiles.length} indeletable arch/ files + 0 raw HF links + ↺ 恢复原样 PASS`);

    // =========================================================================
    // 2c. Executable arch/*.oom Tri-State Status Icons (Green/Yellow/Blue),
    //     Local Mapping Prompt Modal (Desktop + Android/iOS UA), & Download Secondary Confirmation
    // =========================================================================
    const iconInitSnap = await cdp.evalJs(`(() => {
      const getSt = (p) => document.querySelector('#vfs-tree [data-oom-path="' + p + '"]')?.getAttribute('data-oom-model-status') || null;
      return {
        llama2c: getSt('arch/llama2c.oom'),
        whisper: getSt('arch/whisper.oom'),
        codec_tts: getSt('arch/codec_tts.oom'),
        image_gen: getSt('arch/image_gen.oom'),
        qwen3: getSt('arch/qwen3.oom'),
        gemma3: getSt('arch/gemma3.oom'),
        blockHasNoStatus: !document.querySelector('#vfs-tree [data-oom-path="arch/blocks/swiglu_ffn.oom"]'),
        rawHfLinks: document.querySelectorAll('#vfs-tree a[href*="huggingface.co"], #arch-hub-bar a[href*="huggingface.co"]').length,
      };
    })()`);
    assert(
      iconInitSnap.llama2c === 'ready' &&
        iconInitSnap.whisper === 'ready' &&
        iconInitSnap.codec_tts === 'ready' &&
        iconInitSnap.image_gen === 'ready' &&
        iconInitSnap.qwen3 === 'missing' &&
        iconInitSnap.gemma3 === 'missing' &&
        iconInitSnap.blockHasNoStatus &&
        iconInitSnap.rawHfLinks === 0,
      'Tri-state status icon initial states failed: ' + JSON.stringify(iconInitSnap)
    );

    // Click Green arch/llama2c.oom icon -> opens file, does NOT open #model-map-modal
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/llama2c.oom"]').click()`);
    await sleep(50);
    const afterGreenClick = await cdp.evalJs(`({
      activePath: window.__llmooStudio.getState().activePath,
      mapModalVisible: window.__llmooStudio.getState().modelMapModalVisible,
    })`);
    assert(afterGreenClick.activePath === 'arch/llama2c.oom' && !afterGreenClick.mapModalVisible,
      'Green icon click should open arch/llama2c.oom without opening modal: ' + JSON.stringify(afterGreenClick));

    // Click Yellow arch/qwen3.oom icon on Desktop -> opens #model-map-modal with folder + file + download buttons
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]').click()`);
    await sleep(50);
    const desktopMapModal = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().modelMapModalVisible,
      usePath: document.getElementById('model-map-use-path')?.textContent?.trim(),
      dirVisible: !document.getElementById('btn-modal-map-dir')?.classList.contains('hidden'),
      fileVisible: !document.getElementById('btn-modal-map-file')?.classList.contains('hidden'),
      dlVisible: !document.getElementById('btn-modal-start-download')?.classList.contains('hidden'),
      noteHidden: document.getElementById('model-map-platform-note')?.classList.contains('hidden'),
    })`);
    assert(
      desktopMapModal.visible &&
        desktopMapModal.usePath === 'models/qwen3/qwen3.gguf' &&
        desktopMapModal.dirVisible &&
        desktopMapModal.fileVisible &&
        desktopMapModal.dlVisible &&
        desktopMapModal.noteHidden,
      'Desktop #model-map-modal check failed: ' + JSON.stringify(desktopMapModal)
    );
    await cdp.evalJs(`document.getElementById('btn-modal-map-cancel').click()`);

    // Android & iOS Mobile UA detection: hide whole-directory button, prominently show file mapping + platform note!
    for (const [label, ua] of [
      ['Android', 'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36'],
      ['iOS', 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1'],
    ]) {
      await cdp.send('Emulation.setUserAgentOverride', { userAgent: ua });
      await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]').click()`);
      await sleep(50);
      const mobileMapModal = await cdp.evalJs(`({
        visible: window.__llmooStudio.getState().modelMapModalVisible,
        dirHidden: document.getElementById('btn-modal-map-dir')?.classList.contains('hidden'),
        fileVisible: !document.getElementById('btn-modal-map-file')?.classList.contains('hidden'),
        dlVisible: !document.getElementById('btn-modal-start-download')?.classList.contains('hidden'),
        noteVisible: !document.getElementById('model-map-platform-note')?.classList.contains('hidden'),
        noteText: document.getElementById('model-map-platform-note')?.textContent?.trim() || '',
      })`);
      assert(
        mobileMapModal.visible &&
          mobileMapModal.dirHidden &&
          mobileMapModal.fileVisible &&
          mobileMapModal.dlVisible &&
          mobileMapModal.noteVisible &&
          mobileMapModal.noteText.includes('当前移动浏览器不支持整目录映射'),
        `${label} mobile #model-map-modal check failed: ` + JSON.stringify(mobileMapModal)
      );
      await cdp.evalJs(`document.getElementById('btn-modal-map-cancel').click()`);
    }
    await cdp.send('Emulation.setUserAgentOverride', { userAgent: '' });

    // Download Secondary Confirmation (#download-confirm-modal) + Yellow -> Blue (downloading %) -> Green (ready) transition
    await cdp.evalJs(`(() => {
      window.__origFetchForE2E = window.fetch.bind(window);
      window.__mockDownloadCalls = 0;
      window.__releaseMockChunk2 = null;
      window.fetch = function(url, opts) {
        if (String(url).includes('Qwen3-0.6B-Q8_0.gguf')) {
          window.__mockDownloadCalls++;
          const c1 = new Uint8Array([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
          const c2 = new Uint8Array(16);
          const stream = new ReadableStream({
            start(controller) {
              controller.enqueue(c1);
              window.__releaseMockChunk2 = () => {
                controller.enqueue(c2);
                controller.close();
              };
            }
          });
          return Promise.resolve(new Response(stream, {
            status: 200,
            headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': '32' },
          }));
        }
        return window.__origFetchForE2E(url, opts);
      };
    })()`);

    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]').click()`);
    await sleep(40);
    await cdp.evalJs(`document.getElementById('btn-modal-start-download').click()`);
    await sleep(40);
    const confirmSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
      name: document.getElementById('download-confirm-name')?.textContent?.trim(),
      vpath: document.getElementById('download-confirm-vpath')?.textContent?.trim(),
      size: document.getElementById('download-confirm-size')?.textContent?.trim(),
      url: document.getElementById('download-confirm-url')?.textContent?.trim(),
      fetchCallsBeforeConfirm: window.__mockDownloadCalls,
    })`);
    assert(
      confirmSnap.visible &&
        confirmSnap.vpath === 'models/qwen3/qwen3.gguf' &&
        confirmSnap.url.includes('Qwen3-0.6B-Q8_0.gguf') &&
        confirmSnap.fetchCallsBeforeConfirm === 0,
      '#download-confirm-modal secondary confirmation failed: ' + JSON.stringify(confirmSnap)
    );

    // Cancel first -> MUST NOT start fetch!
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);
    await sleep(40);
    assert((await cdp.evalJs(`window.__mockDownloadCalls`)) === 0, 'Cancel must NOT start download fetch!');

    // Confirm download -> Yellow -> Blue (downloading + spinner + %) -> Green (ready)
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]').click()`);
    await sleep(40);
    await cdp.evalJs(`document.getElementById('btn-modal-start-download').click()`);
    await sleep(40);
    await cdp.evalJs(`document.getElementById('btn-download-confirm-ok').click()`);
    await waitForCondition(
      cdp,
      `document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]')?.getAttribute('data-oom-model-status') === 'downloading' && Boolean(window.__releaseMockChunk2)`,
      5000,
      'qwen3 icon enters Blue downloading state'
    );
    const blueSnap = await cdp.evalJs(`(() => {
      const btn = document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]');
      return {
        status: btn?.getAttribute('data-oom-model-status'),
        hasSpinner: Boolean(btn?.querySelector('.oom-status-spinner')),
        pctText: btn?.querySelector('.oom-status-pct')?.textContent?.trim() || '',
      };
    })()`);
    assert(blueSnap.status === 'downloading' && blueSnap.hasSpinner && blueSnap.pctText.endsWith('%'),
      'Blue downloading icon state failed: ' + JSON.stringify(blueSnap));

    await cdp.evalJs(`window.__releaseMockChunk2()`);
    await waitForCondition(
      cdp,
      `document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]')?.getAttribute('data-oom-model-status') === 'ready'`,
      5000,
      'qwen3 icon transitions to Green ready after download completes'
    );
    const afterDownloadClean = await cdp.evalJs(`(async () => {
      window.fetch = window.__origFetchForE2E;
      const savedInVfs = window.__llmooStudio.getState().fileList.includes('models/qwen3/qwen3.gguf');
      await window.__llmooStudio.tryDeleteFile('models/qwen3/qwen3.gguf');
      const statusAfterDelete = document.querySelector('#vfs-tree [data-oom-path="arch/qwen3.oom"]')?.getAttribute('data-oom-model-status');
      return { savedInVfs, statusAfterDelete };
    })()`);
    assert(afterDownloadClean.savedInVfs && afterDownloadClean.statusAfterDelete === 'missing',
      'Downloaded model VFS save / cleanup failed: ' + JSON.stringify(afterDownloadClean));
    console.log('[e2e] 2c. Tri-state executable arch/*.oom icons + Desktop/Android/iOS #model-map-modal + #download-confirm-modal (Yellow->Blue->Green) PASS');

    // =========================================================================
    // 3. Editable VFS `editor.json` Live Hot-Reload + Full Vim Keys (jj, u, Ctrl-r without reload)
    //    + Go-to-Definition (Ctrl+], Ctrl+Click, Vim gd) + Jump-Back (Ctrl-o)
    // =========================================================================
    // 3a. Open editor.json and hot-reload vim.enabled, insertExitKey, acceptKey
    await cdp.evalJs(`document.querySelector('[data-path="editor.json"]').click()`);
    await sleep(60);
    const defaultCfgText = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    const parsedDefaultCfg = JSON.parse(defaultCfgText);
    assert(parsedDefaultCfg.vim.enabled === true && parsedDefaultCfg.vim.insertExitKey === 'jj' && parsedDefaultCfg.completion.acceptKey === 'Tab',
      'Unexpected default editor.json: ' + defaultCfgText);

    // Hot-reload: disable Vim, switch insertExitKey -> "jk", acceptKey -> "Enter"
    const customCfg = JSON.parse(defaultCfgText);
    customCfg.vim.enabled = false;
    customCfg.vim.insertExitKey = 'jk';
    customCfg.completion.acceptKey = 'Enter';
    customCfg.editor.fontSize = 14;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(JSON.stringify(customCfg, null, 2) + '\n')})`);
    await sleep(100);
    const hotReloadSnap1 = await cdp.evalJs(`({
      vimEnabled: window.__llmooStudio.getState().vimEnabled,
      acceptKey: window.__llmooStudio.getState().acceptKey,
      selectAcceptVal: document.getElementById('select-accept-key')?.value,
      vimBtnActive: document.getElementById('btn-toggle-vim')?.classList.contains('active'),
      cfg: window.__llmooStudio.getEditorConfig(),
    })`);
    assert(!hotReloadSnap1.vimEnabled && !hotReloadSnap1.vimBtnActive &&
      hotReloadSnap1.acceptKey === 'enter' && hotReloadSnap1.selectAcceptVal === 'enter' &&
      hotReloadSnap1.cfg.vim.insertExitKey === 'jk' && hotReloadSnap1.cfg.editor.fontSize === 14,
      'editor.json hot-reload #1 failed: ' + JSON.stringify(hotReloadSnap1));

    // Bidirectional toolbar sync: click Vim toggle button -> updates editor.json!
    await cdp.evalJs(`document.getElementById('btn-toggle-vim').click()`);
    await sleep(60);
    const syncedCfgAfterBtn = await cdp.evalJs(`JSON.parse(window.__llmooStudio.getEditorSource())`);
    assert(syncedCfgAfterBtn.vim.enabled === true, 'Toolbar Vim toggle must sync back to editor.json!');

    // Restore clean defaults (vim: true, insertExitKey: "jj", acceptKey: "Tab")
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(defaultCfgText)})`);
    await sleep(80);
    console.log('[e2e] 3a. VFS editor.json live hot-reload (vim.enabled, insertExitKey, acceptKey, fontSize) + bidirectional toolbar sync PASS');

    // 3b. Full Vim Default Keys: jj (Insert->Normal), u (Undo), Ctrl-r (Redo WITHOUT page reload!)
    await cdp.evalJs(`window.__llmooNoReloadSentinel = 987654321; window.__llmooStudio.openFile('arch/mnist_mlp.oom');`);
    await sleep(150);
    const origMnist = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)}); window.__llmooStudio.setEditorSelection(0, 0);`);
    await sleep(60);

    // Focus editor in Vim NORMAL mode -> press `i` -> type marker -> press `jj` -> verify NORMAL & text inserted
    await cdp.evalJs(`document.querySelector('.cm6-editor-host .cm-content').focus()`);
    await sendKey('i', 'KeyI', 'i', 73);
    await sleep(60);
    const vimInsBadge = await cdp.evalJs(`document.getElementById('vim-mode-badge').textContent`);
    assert(vimInsBadge === 'INSERT (jj→NORMAL)', 'Expected INSERT (jj→NORMAL), got: ' + vimInsBadge);
    await typeString('//VIM_UNDO_REDO ');
    await sleep(40);
    await sendKey('j', 'KeyJ', 'j', 74);
    await sleep(25);
    await sendKey('j', 'KeyJ', 'j', 74);
    await sleep(100);
    const afterInsertJJ = await cdp.evalJs(`({
      mode: window.__llmooStudio.getState().vimMode,
      src: window.__llmooStudio.getEditorSource(),
    })`);
    assert(afterInsertJJ.mode === 'NORMAL' && afterInsertJJ.src.startsWith('//VIM_UNDO_REDO ') && !afterInsertJJ.src.includes('//VIM_UNDO_REDO jj'),
      'Vim insert + jj exit failed: ' + JSON.stringify({ mode: afterInsertJJ.mode, head: afterInsertJJ.src.slice(0, 60) }));

    // Press `u` -> MUST undo `//VIM_UNDO_REDO `!
    await sendKey('u', 'KeyU', 'u', 85);
    await sleep(100);
    const afterUndo = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(!afterUndo.includes('//VIM_UNDO_REDO '), 'Vim `u` did NOT undo edit! Head: ' + afterUndo.slice(0, 60));

    // Press `Ctrl+r` (modifiers=2 -> Ctrl) -> MUST redo `//VIM_UNDO_REDO ` WITHOUT reloading the page!
    await sendKey('r', 'KeyR', '', 82, 2);
    await sleep(120);
    const afterRedo = await cdp.evalJs(`({
      sentinel: window.__llmooNoReloadSentinel,
      src: window.__llmooStudio.getEditorSource(),
    })`);
    assert(afterRedo.sentinel === 987654321, 'Ctrl+r caused a page reload!');
    assert(afterRedo.src.startsWith('//VIM_UNDO_REDO '), 'Vim `Ctrl+r` did NOT redo edit! Head: ' + afterRedo.src.slice(0, 60));

    // Restore clean mnist_mlp.oom
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)})`);
    console.log('[e2e] 3b. Full Vim keys (jj insert exit, u undo, Ctrl-r redo with 0 page reload) PASS');

    // 3c. Go-to-Definition (Ctrl+], Ctrl+Click, Vim gd) + Jump-Back (Ctrl-o)
    // (i) Same-file Go-to-Definition on `a.fc1` in arch/mnist_mlp.oom via real CDP Ctrl+] & Ctrl-o
    const w1RefPos = origMnist.indexOf('linear(a.fc1, a.fc1_bias)') + 'linear(a.'.length;
    const w1DefLine = origMnist.split('\n').findIndex((l) => l.includes('weight fc1('));
    const w1RefLine = origMnist.split('\n').findIndex((l) => l.includes('linear(a.fc1, a.fc1_bias)'));
    assert(w1DefLine >= 0 && w1RefLine >= 0, 'Failed to locate fc1 def/ref lines in arch/mnist_mlp.oom');
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${w1RefPos}, ${w1RefPos})`);
    await sleep(50);
    // Real CDP Ctrl+] (modifiers=2, BracketRight keyCode=221)
    await sendKey(']', 'BracketRight', '', 221, 2);
    await sleep(220);
    const afterCtrlBracket = await cdp.evalJs(`({
      path: window.__llmooStudio.getState().activePath,
      sel: window.__llmooStudio.getEditorSelection(),
      jumpStack: window.__llmooStudio.getJumpStack(),
    })`);
    assert(afterCtrlBracket.path === 'arch/mnist_mlp.oom' && afterCtrlBracket.sel.line === w1DefLine && afterCtrlBracket.jumpStack.length >= 1,
      `Ctrl+] same-file goto-def on a.fc1 failed (expected line ${w1DefLine}): ` + JSON.stringify(afterCtrlBracket));

    // Real CDP Ctrl-o (modifiers=2, KeyO keyCode=79) -> jump back to w1RefLine!
    await sendKey('o', 'KeyO', '', 79, 2);
    await sleep(140);
    const afterCtrlO = await cdp.evalJs(`({
      path: window.__llmooStudio.getState().activePath,
      sel: window.__llmooStudio.getEditorSelection(),
    })`);
    assert(afterCtrlO.path === 'arch/mnist_mlp.oom' && afterCtrlO.sel.line === w1RefLine,
      `Ctrl-o jump-back failed (expected line ${w1RefLine}): ` + JSON.stringify(afterCtrlO));

    // (ii) Cross-file Go-to-Definition: LV4_REF `block ffn: swiglu_ffn` -> `arch/blocks/swiglu_ffn.oom` + Ctrl-o back!
    await cdp.evalJs(`window.__llmooStudio.loadLevelScript('lv4', true)`);
    await sleep(160);
    const lv4Src = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    const blockAliasPos = lv4Src.indexOf('block ffn: swiglu_ffn') + 'block ffn: '.length + 2;
    assert(blockAliasPos > 15, 'Failed to locate `block ffn: swiglu_ffn` in LV4_REF');
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${blockAliasPos}, ${blockAliasPos})`);
    await sleep(60);
    // Test via real CDP Ctrl+]
    await sendKey(']', 'BracketRight', '', 221, 2);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'arch/blocks/swiglu_ffn.oom'`, 5000, 'cross-file goto-def to arch/blocks/swiglu_ffn.oom');
    // Jump back with real CDP Ctrl-o!
    await sendKey('o', 'KeyO', '', 79, 2);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'levels/lv4_residual_swiglu.oom'`, 5000, 'Ctrl-o jump back to lv4');

    // Also test Ctrl+Click mousedown on `swiglu_ffn` in `block ffn: swiglu_ffn`!
    const ctrlClickRes = await cdp.evalJs(`(async () => {
      const src = window.__llmooStudio.getEditorSource();
      const idx = src.indexOf('block ffn: swiglu_ffn') + 'block ffn: '.length + 2;
      window.__llmooStudio.setEditorSelection(idx, idx);
      const lines = document.querySelectorAll('.cm6-editor-host .cm-line');
      let targetEl = null;
      for (const el of lines) {
        if (el.textContent && el.textContent.includes('block ffn: swiglu_ffn')) { targetEl = el; break; }
      }
      if (!targetEl) return { ok: false, reason: 'line_not_found' };
      const range = document.createRange();
      const walk = document.createTreeWalker(targetEl, NodeFilter.SHOW_TEXT);
      let node;
      let rect = null;
      while ((node = walk.nextNode())) {
        const off = node.nodeValue.indexOf('swiglu_ffn');
        if (off >= 0) {
          range.setStart(node, off);
          range.setEnd(node, off + 6);
          rect = range.getBoundingClientRect();
          break;
        }
      }
      if (!rect) return { ok: false, reason: 'rect_not_found' };
      const host = document.getElementById('cm6-editor-host');
      host.dispatchEvent(new MouseEvent('mousedown', {
        button: 0,
        ctrlKey: true,
        clientX: rect.left + rect.width / 2,
        clientY: rect.top + rect.height / 2,
        bubbles: true,
        cancelable: true,
      }));
      return { ok: true };
    })()`);
    assert(ctrlClickRes.ok, 'Ctrl+Click dispatch failed: ' + JSON.stringify(ctrlClickRes));
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'arch/blocks/swiglu_ffn.oom'`, 5000, 'Ctrl+Click jumped to arch/blocks/swiglu_ffn.oom');
    await cdp.evalJs(`window.__llmooStudio.jumpBack()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'levels/lv4_residual_swiglu.oom'`, 5000, 'jumpBack restored lv4');
    console.log('[e2e] 3c. Go-to-Definition (same-file Ctrl+], cross-file Ctrl+] & Ctrl+Click on block alias -> arch/blocks/swiglu_ffn.oom) + Ctrl-o jump-back PASS');

    // =========================================================================
    // 3.5. WASM LSP Completions (`a.`, `init(`, `@use("`), Copy/Cut/Paste, Tab/Enter Snippets, Formatting
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/mnist_mlp.oom'); window.__llmooStudio.setVimEnabled(false);`);
    await sleep(120);

    // Completion on `a.` -> concrete types, ZERO Interface!
    const dotTestSrc = origMnist.replace('let h1 = x >> linear(a.fc1, a.fc1_bias) >> relu();', 'let h1 = x >> linear(a., a.fc1_bias) >> relu();');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(dotTestSrc)})`);
    const dotLine = dotTestSrc.split('\n').findIndex((l) => l.includes('linear(a.,'));
    const dotCol = dotTestSrc.split('\n')[dotLine].indexOf('a.') + 2;
    const dotItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${dotLine}, ${dotCol})`);
    assert(dotItems.length >= 6 && dotItems.some((x) => x.label === 'fc1' && x.badge.includes('Weight')) &&
      dotItems.every((x) => x.kind !== 8 && x.badge !== 'Interface'),
      'a. completion check failed: ' + JSON.stringify(dotItems.slice(0, 6)));

    // Completion on `init(` -> all 8 initializers
    const initTestSrc = origMnist.replace('f32[in_dim, hidden1];', 'f32[in_dim, hidden1] init(;');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(initTestSrc)})`);
    const initLine = initTestSrc.split('\n').findIndex((l) => l.includes('init('));
    const initCol = initTestSrc.split('\n')[initLine].indexOf('init(') + 5;
    const initItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${initLine}, ${initCol})`);
    for (const name of ['he_normal', 'he_uniform', 'xavier_uniform', 'xavier_normal', 'zeros', 'ones', 'normal', 'uniform']) {
      assert(initItems.some((x) => x.label === name && x.badge === 'Initializer'), 'Missing initializer: ' + name);
    }

    // Completion on `@use("` -> VFS model paths
    const useCompSrc = `@use("\n\nfn forward(a: Arch, x: f32[B, 64]) -> f32[B, 64] {\n    return x;\n}\n`;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(useCompSrc)})`);
    const useItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(0, 6)`);
    assert(useItems.some((x) => x.label.includes('stories260K.bin') || x.label === 'models/'),
      'Expected VFS model paths on @use(", got: ' + JSON.stringify(useItems));

    // Tab-accept snippet selects parameter `w` inside `linear(w)`
    const snipTestBase = origMnist.replace('let h1 = x >> linear(a.fc1, a.fc1_bias) >> relu();', 'let h1 = x >> lin');
    const snipLine = snipTestBase.split('\n').findIndex((l) => l.includes('let h1 = x >> lin'));
    const snipCol = snipTestBase.split('\n')[snipLine].indexOf('>> lin') + 6;
    await cdp.evalJs(`window.__llmooStudio.setAcceptKey('tab'); window.__llmooStudio.setEditorSource(${JSON.stringify(snipTestBase)});`);
    await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${snipLine}, ${snipCol})`);
    await sendKey('Tab', 'Tab', '', 9);
    await sleep(80);
    const afterTabAccept = await cdp.evalJs(`({ src: window.__llmooStudio.getEditorSource(), sel: window.__llmooStudio.getEditorSelection() })`);
    assert(afterTabAccept.src.includes('let h1 = x >> linear(w)') && afterTabAccept.sel.selectedText === 'w',
      'Tab snippet accept failed: ' + JSON.stringify(afterTabAccept));

    // WASM LSP Formatting
    const messyOom = origMnist.split('\n').map((l) => l.trim().replace(/\s*=\s*/g, '=')).join('\n');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(messyOom)}); document.getElementById('btn-format-oom').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getEditorSource().includes('        format="idx",')`, 8000, 'LSP format');

    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)});`);
    console.log('[e2e] 3.5. WASM LSP Completions (a., init(, @use("), Tab Snippet Selection, LSP Formatting PASS');

    // =========================================================================
    // 3.6. Cursor-Only Relational Color Highlighting for Arch Params, Weights & Blocks
    //      (0 .cm-oom-arch-dim always; 0 .cm-oom-arch-* when cursor is off arch symbols!)
    // =========================================================================
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().archHighlightsCount >= 10`,
      8000,
      'archHighlights metadata populated on arch/mnist_mlp.oom'
    );
    // Resting state: move caret to line 0 col 0 (outside any arch symbol) -> MUST render ZERO .cm-oom-arch-* elements!
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(0, 0);`);
    await sleep(60);
    const restArchSnap = await cdp.evalJs(`(() => {
      const syms = window.__llmooStudio.getState().archHighlights || [];
      const dimEls = Array.from(document.querySelectorAll('.cm6-editor-host .cm-oom-arch-dim'));
      const brightEls = Array.from(document.querySelectorAll('.cm6-editor-host .cm-oom-arch-bright'));
      const anyArchEls = Array.from(document.querySelectorAll('.cm6-editor-host [class*="cm-oom-arch-"]'));
      const uniqueBright = new Set(syms.map((s) => s.brightBg));
      return {
        symCount: syms.length,
        uniqueBrightCount: uniqueBright.size,
        dimElCount: dimEls.length,
        brightElCount: brightEls.length,
        anyArchElCount: anyArchEls.length,
      };
    })()`);
    assert(
      restArchSnap.symCount === 10 &&
        restArchSnap.uniqueBrightCount === 10 &&
        restArchSnap.dimElCount === 0 &&
        restArchSnap.brightElCount === 0 &&
        restArchSnap.anyArchElCount === 0,
      'Cursor-only resting arch highlight check failed (expected 0 .cm-oom-arch-*): ' + JSON.stringify(restArchSnap)
    );

    const readBrightSyms = async () =>
      await cdp.evalJs(`(() => {
        const els = Array.from(document.querySelectorAll('.cm6-editor-host .cm-oom-arch-bright'));
        const dimCount = document.querySelectorAll('.cm6-editor-host .cm-oom-arch-dim').length;
        const anyArchCount = document.querySelectorAll('.cm6-editor-host [class*="cm-oom-arch-"]').length;
        const ids = Array.from(new Set(els.map((el) => el.getAttribute('data-arch-sym')))).sort();
        const bgs = Array.from(new Set(els.map((el) => el.style.backgroundColor).filter(Boolean)));
        return { count: els.length, dimCount, anyArchCount, ids, uniqueBgCount: bgs.length };
      })()`);

    // Cursor on `in_dim` inside `f32[in_dim, hidden1]` -> brightens {fc1, hidden1, in_dim}, 0 dim!
    const inDimPos = origMnist.indexOf('f32[in_dim, hidden1]') + 5;
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${inDimPos}, ${inDimPos});`);
    await sleep(60);
    const brightInDim = await readBrightSyms();
    assert(
      brightInDim.dimCount === 0 &&
        brightInDim.ids.includes('in_dim') &&
        brightInDim.ids.includes('fc1') &&
        brightInDim.ids.includes('hidden1') &&
        !brightInDim.ids.includes('fc2') &&
        !brightInDim.ids.includes('out_dim') &&
        brightInDim.uniqueBgCount >= 3,
      'Cursor on in_dim bright highlight check failed: ' + JSON.stringify(brightInDim)
    );

    // Cursor on `hidden1` inside `f32[in_dim, hidden1]` -> brightens {fc1, fc1_bias, fc2, hidden1, hidden2, in_dim}, 0 dim!
    const hidden1Pos = origMnist.indexOf('f32[in_dim, hidden1]') + 13;
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${hidden1Pos}, ${hidden1Pos});`);
    await sleep(60);
    const brightHidden1 = await readBrightSyms();
    assert(
      brightHidden1.dimCount === 0 &&
        brightHidden1.ids.includes('hidden1') &&
        brightHidden1.ids.includes('fc1') &&
        brightHidden1.ids.includes('in_dim') &&
        brightHidden1.ids.includes('fc1_bias') &&
        brightHidden1.ids.includes('fc2') &&
        brightHidden1.ids.includes('hidden2') &&
        !brightHidden1.ids.includes('fc3') &&
        !brightHidden1.ids.includes('out_dim') &&
        brightHidden1.uniqueBgCount >= 6,
      'Cursor on hidden1 bright highlight check failed: ' + JSON.stringify(brightHidden1)
    );
    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_arch_highlight.png'));
    }

    // Cursor on `fc1` (and on `"fc1.weight"` trigger string!) -> brightens {fc1, hidden1, in_dim}
    const fc1Pos = origMnist.indexOf('weight fc1(') + 8;
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${fc1Pos}, ${fc1Pos});`);
    await sleep(60);
    const brightFc1 = await readBrightSyms();
    assert(
      brightFc1.dimCount === 0 &&
        brightFc1.ids.includes('fc1') &&
        brightFc1.ids.includes('in_dim') &&
        brightFc1.ids.includes('hidden1') &&
        !brightFc1.ids.includes('fc2') &&
        !brightFc1.ids.includes('fc1_bias') &&
        brightFc1.uniqueBgCount >= 3,
      'Cursor on fc1 bright highlight check failed: ' + JSON.stringify(brightFc1)
    );

    const fc1StrPos = origMnist.indexOf('"fc1.weight"') + 4;
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${fc1StrPos}, ${fc1StrPos});`);
    await sleep(60);
    const brightFc1Str = await readBrightSyms();
    assert(
      brightFc1Str.dimCount === 0 &&
        brightFc1Str.ids.includes('fc1') &&
        brightFc1Str.ids.includes('in_dim') &&
        brightFc1Str.ids.includes('hidden1'),
      'Cursor on "fc1.weight" trigger string failed: ' + JSON.stringify(brightFc1Str)
    );

    // Move away -> ALL .cm-oom-arch-* highlights clear to 0!
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(0, 0);`);
    await sleep(50);
    const clearedBright = await readBrightSyms();
    assert(clearedBright.count === 0 && clearedBright.dimCount === 0 && clearedBright.anyArchCount === 0,
      'Cursor-only arch highlights did not clear to 0 when cursor moved away: ' + JSON.stringify(clearedBright));
    console.log('[e2e] 3.6. Cursor-only relational arch highlights (0 .cm-oom-arch-dim always, 0 off-cursor, vivid .cm-oom-arch-bright on cursor) PASS');

    // =========================================================================
    // 4. Persistent `@use("...")` (NEVER deletes @use! Regenerates fn arch + English comment + E056 Conflict + 1-Click Apply)
    //    + Zero-Upload Local File Mapping via Worker FileReaderSync `pread` (0 bytes copied into g_vfs_bytes!)
    // =========================================================================
    await cdp.evalJs(`
      document.getElementById('btn-new-file').click();
      document.getElementById('new-file-name-input').value = 'experiments/test_use_persistent.oom';
      document.getElementById('new-file-create-btn').click();
    `);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'experiments/test_use_persistent.oom'`, 8000, 'test_use_persistent opened');
    const usePersistInput = `@use("models/llama2c/stories260K.bin")

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);
        let q = h >> linear(b.attn_q) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);
        let k = h >> linear(b.attn_k) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true);
        let v = h >> linear(b.attn_v);
        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_output) >> add(x);
        let fh = x >> rmsnorm(b.ffn_norm);
        let gate = fh >> linear(b.ffn_gate);
        let up = fh >> linear(b.ffn_up);
        x = up >> swiglu(gate) >> linear(b.ffn_down) >> add(x);
    }
    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}
`;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(usePersistInput)})`);
    const expCompRes = await cdp.evalJs(`window.__llmooStudio.compileCurrent()`);
    const syncedSrc = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(
      expCompRes &&
        expCompRes.ok &&
        syncedSrc.includes('@use("models/llama2c/stories260K.bin")') &&
        syncedSrc.includes('// The following code is generated from @use; please do not modify.') &&
        syncedSrc.includes('fn arch(cfg: Config) -> Arch'),
      'Persistent @use regeneration failed: ' + JSON.stringify({ ok: expCompRes?.ok, head: syncedSrc.slice(0, 320), err: expCompRes?.human_error })
    );

    // Edit fn arch (change n_layer default) -> Compile MUST trigger E056 conflict banner + 1-click Apply Latest @use!
    const conflictedSrc = syncedSrc.replace('cfg.int("n_layer", 5)', 'cfg.int("n_layer", 99)');
    assert(conflictedSrc !== syncedSrc, 'Failed to mutate n_layer in fn arch for E056 conflict test');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(conflictedSrc)})`);
    const conflictComp = await cdp.evalJs(`window.__llmooStudio.compileCurrent()`);
    const conflictUi = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().useConflictVisible,
      diffText: document.getElementById('use-conflict-diff')?.textContent || '',
      hasApplyBtn: Boolean(document.getElementById('btn-apply-use-conflict')),
    })`);
    assert(
      conflictComp && !conflictComp.ok && conflictComp.use_sync?.status === 'conflict' &&
        conflictUi.visible && conflictUi.hasApplyBtn && conflictUi.diffText.includes('99'),
      'E056 conflict UX failed: ' + JSON.stringify({ conflictComp, conflictUi })
    );

    // Click 1-click `#btn-apply-use-conflict` -> resolves conflict, KEEPS @use, compiles with 0 errors!
    await cdp.evalJs(`document.getElementById('btn-apply-use-conflict').click()`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().useConflictVisible && window.__llmooStudio.getState().lastCompileResult?.ok === true`,
      8000,
      '1-click Apply Latest @use resolves E056'
    );
    const resolvedSrc = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(
      resolvedSrc.includes('@use("models/llama2c/stories260K.bin")') &&
        resolvedSrc.includes('cfg.int("n_layer", 5)') &&
        !resolvedSrc.includes('cfg.int("n_layer", 99)'),
      '1-click Apply Latest @use did not restore fn arch while keeping @use!'
    );

    // Zero-Upload Local File Mapping via Worker FileReaderSync `pread` (0 bytes in g_vfs_bytes!)
    const preadCheck = await cdp.evalJs(`(async () => {
      const resp = await fetch('./assets/models/llama2c/stories260K.bin');
      const buf = await resp.arrayBuffer();
      const localFile = new File([buf], 'local_stories_pread.bin', { type: 'application/octet-stream' });
      const mapRes = await window.__llmooStudio.mapLocalFile(localFile, 'models/local/local_stories_pread.bin');
      const hasMappedBadge = Boolean(document.querySelector('[data-path="models/local/local_stories_pread.bin"] .vfs-mapped-badge'));
      const syncLocal = await window.__llmooStudio.syncOomUse(
        'experiments/local_pread_test.oom',
        '@use("models/local/local_stories_pread.bin")\\n\\nfn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {\\n    return tokens >> embedding(a.token_embd) >> linear(a.output);\\n}\\n',
        false
      );
      const stats = await window.__llmooStudio.workerCall('vfs_get_mapped_stats');
      return { mapRes, hasMappedBadge, syncLocal, stats };
    })()`);
    assert(
      preadCheck.mapRes.ok &&
        preadCheck.hasMappedBadge &&
        preadCheck.syncLocal.ok &&
        preadCheck.syncLocal.status === 'inserted' &&
        preadCheck.syncLocal.new_source.includes('@use("models/local/local_stories_pread.bin")') &&
        preadCheck.stats.ok &&
        preadCheck.stats.total_pread_calls > 0 &&
        preadCheck.stats.total_pread_bytes > 0 &&
        preadCheck.stats.total_pread_bytes < preadCheck.mapRes.size &&
        preadCheck.stats.vfs_bytes_contains_mapped === false,
      'Zero-upload Worker FileReaderSync pread local mapping failed: ' + JSON.stringify(preadCheck)
    );
    console.log(
      `[e2e] 4. Persistent @use (keep @use + English comment + E056 conflict + 1-click Apply) & Zero-Upload FileReaderSync pread (${preadCheck.stats.total_pread_bytes}B read of ${preadCheck.mapRes.size}B, 0B in g_vfs_bytes) PASS`
    );

    // =========================================================================
    // 5. 11-LEVEL BILINGUAL CURRICULUM + CLICK-TO-ZOOM FORMULA LIGHTBOX + LEVEL 11 RED BOSS IR X-RAY:
    //    - 100% MathML rendering across ALL 11 levels in ZH (#level-concept-doc & #level-op-cards)
    //    - Click-to-Zoom Formula Lightbox opens on clicking <math>, displays magnified <math> + LaTeX, closes on Escape
    //    - #btn-validate-dataset VISIBLE on Lv 1-6, HIDDEN/absent on Lv 7-11
    //    - Level 11 RED BOSS crimson styling + live 6-Pass IR X-Ray + WebGPU execution!
    //    - ALL 11 LEVELS PASS ON WEBGPU!
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('game')`);

    // 5a. Audit 100% MathML rendering + ZERO metaphors/rhetoric + #btn-validate-dataset visibility across ALL 11 levels in ZH!
    const FORBIDDEN_ZH = ['工业脏活', '脏活累活', 'RED BOSS', '终极红标', 'BOSS', '大魔王', '挑西瓜', '单向水阀', '单向阀门', '高速公路', '乐高积木', '加权打分表', '工厂流水线', '刷题', '闭卷期末考', '错题扣分表', '折弯开关', '黑科技', '手搓', '击穿', '榨干', '碾压', '神器', 'X-Ray'];
    for (let n = 1; n <= 11; n++) {
      const lvId = 'lv' + n;
      await cdp.evalJs(`window.__llmooStudio.selectLevel('${lvId}', false)`);
      const mathSnap = await cdp.evalJs(`(() => {
        const docBox = document.getElementById('level-concept-doc');
        const opBox = document.getElementById('level-op-cards');
        const detailTxt = document.getElementById('game-level-detail')?.textContent || '';
        const listTxt = document.getElementById('game-level-list')?.textContent || '';
        const docTxt = docBox ? docBox.textContent : '';
        const opTxt = opBox ? opBox.textContent : '';
        const opFormulas = Array.from(document.querySelectorAll('#level-op-cards .op-card-formula'));
        const allOpHaveMath = opFormulas.length > 0 && opFormulas.every((el) => el.querySelectorAll('math').length >= 1);
        const rawCheck = (t) => t.includes('$') || /\\\\(?:frac|sqrt|sum|leftarrow|sigma|odot|mathrm|text\\{)/.test(t);
        const valBtn = document.getElementById('btn-validate-dataset');
        const valVisible = Boolean(valBtn && !valBtn.classList.contains('hidden') && window.getComputedStyle(valBtn).display !== 'none');
        const forbidden = ${JSON.stringify(FORBIDDEN_ZH)};
        const fullTxt = listTxt + ' ' + detailTxt;
        const foundForbidden = forbidden.filter((w) => fullTxt.includes(w));
        return {
          docMathCount: docBox ? docBox.querySelectorAll('math').length : 0,
          allOpHaveMath,
          docHasRaw: rawCheck(docTxt),
          opHasRaw: rawCheck(opTxt),
          valVisible,
          foundForbidden,
        };
      })()`);
      assert(mathSnap.docMathCount >= 1 && mathSnap.allOpHaveMath && !mathSnap.docHasRaw && !mathSnap.opHasRaw,
        `100% ZH MathML audit failed on ${lvId}: ` + JSON.stringify(mathSnap));
      assert(mathSnap.foundForbidden.length === 0,
        `Forbidden metaphor/rhetoric in ZH ${lvId}: ` + JSON.stringify(mathSnap.foundForbidden));
      if (n <= 6) {
        assert(mathSnap.valVisible === true, `#btn-validate-dataset MUST be visible on ${lvId}`);
      } else {
        assert(mathSnap.valVisible === false, `#btn-validate-dataset MUST be hidden on challenge level ${lvId}`);
      }
    }

    // 5a-2. Click-to-Zoom Formula Lightbox: click a <math> formula -> opens modal with magnified <math> + LaTeX -> Escape closes!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv3', false)`);
    await sleep(60);
    await cdp.evalJs(`document.querySelector('#level-concept-doc .math-block[data-latex] math').dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))`);
    await sleep(80);
    const zoomOpenSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().formulaZoomVisible,
      hasMagnifiedMath: Boolean(document.querySelector('#formula-zoom-math math')),
      latexText: document.getElementById('formula-zoom-latex')?.textContent?.trim() || '',
    })`);
    assert(zoomOpenSnap.visible && zoomOpenSnap.hasMagnifiedMath && zoomOpenSnap.latexText.includes('RMSNorm'),
      'Formula Click-to-Zoom Lightbox failed to open: ' + JSON.stringify(zoomOpenSnap));
    await sendKey('Escape', 'Escape', '', 27);
    await sleep(80);
    const zoomClosed = await cdp.evalJs(`!window.__llmooStudio.getState().formulaZoomVisible`);
    assert(zoomClosed, 'Formula Click-to-Zoom Lightbox did not close on Escape!');
    console.log('[e2e] 5a. ALL 11 ZH MathML + #btn-validate-dataset visibility (Lv1-6 ON, Lv7-11 OFF) + Formula Click-to-Zoom Lightbox PASS');

    // 5b. Verify #btn-validate-dataset sits directly ABOVE #btn-level-verify in Left Level Panel!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv1', true)`);
    const btnPosCheck = await cdp.evalJs(`(() => {
      const valBtn = document.querySelector('#game-level-detail #btn-validate-dataset');
      const verBtn = document.querySelector('#game-level-detail #btn-level-verify');
      const runBarVal = document.querySelector('#run-bar #btn-validate-dataset');
      const rVal = valBtn?.getBoundingClientRect();
      const rVer = verBtn?.getBoundingClientRect();
      return {
        inRunBar: Boolean(runBarVal),
        inGamePanel: Boolean(valBtn && verBtn),
        valText: valBtn?.textContent?.trim(),
        aboveVerify: Boolean(rVal && rVer && rVal.bottom <= rVer.top + 4 && rVal.top < rVer.top),
      };
    })()`);
    assert(!btnPosCheck.inRunBar && btnPosCheck.inGamePanel && btnPosCheck.aboveVerify,
      '#btn-validate-dataset placement check failed: ' + JSON.stringify(btnPosCheck));
    console.log('[e2e] 5b. Left-Panel #btn-validate-dataset placement directly ABOVE #btn-level-verify PASS');

    // 5c. Manual Level Switch Preserves User Edits + `↺ 重置为本关起点` resets cleanly!
    await cdp.evalJs(`document.querySelector('[data-level-id="lv1"]').click()`);
    await sleep(120);
    const lv1Orig = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    const lv1Edited = '// USER_CUSTOM_DRAFT_LV1\n' + lv1Orig;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(lv1Edited)})`);
    // Manually click Lv 2, then manually click back to Lv 1!
    await cdp.evalJs(`document.querySelector('[data-level-id="lv2"]').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'levels/lv2_mlp_relu.oom'`, 5000, 'switched to lv2');
    await cdp.evalJs(`document.querySelector('[data-level-id="lv1"]').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'levels/lv1_perceptron.oom'`, 5000, 'switched back to lv1');
    const lv1AfterSwitchBack = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(lv1AfterSwitchBack.includes('// USER_CUSTOM_DRAFT_LV1'), 'Manual level switch LOST user edits on Lv 1!');
    // Now click `↺ 重置为本关起点` (`#btn-level-load-starter`)
    const resetBtnLabel = await cdp.evalJs(`document.getElementById('btn-level-load-starter')?.textContent?.trim()`);
    assert(resetBtnLabel === '↺ 重置为本关起点', 'Unexpected reset button label: ' + resetBtnLabel);
    await cdp.evalJs(`document.getElementById('btn-level-load-starter').click()`);
    await sleep(120);
    const lv1AfterReset = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(!lv1AfterReset.includes('// USER_CUSTOM_DRAFT_LV1'), '↺ 重置为本关起点 did not clear user edit!');
    console.log('[e2e] 5c. Manual level switch user-edit preservation + ↺ 重置为本关起点 PASS');

    // 5d. Negative check on Lv 4 starter (missing `import` & `swiglu`)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv4', false); window.__llmooStudio.loadLevelScript('lv4', false);`);
    const lv4StarterEval = await cdp.evalJs(`window.__llmooStudio.verifyLevel('lv4')`);
    assert(lv4StarterEval && lv4StarterEval.passed === false, 'Lv4 starter without import must NOT pass!');
    console.log('[e2e] 5d. Negative op/import guard on Lv 4 starter PASS:', lv4StarterEval.summary);

    // 5e. Left-Panel `🔍 验证数据集` (`#btn-validate-dataset`) runs LV2_STARTER WITHOUT op restriction
    //     and outputs immediate per-sample `[样例 #001]` logs + skips retraining on second click!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv2', false); window.__llmooStudio.loadLevelScript('lv2', false);`);
    await cdp.evalJs(`document.getElementById('btn-validate-dataset').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().lastDatasetValidation?.ok === true && window.__llmooStudio.getState().lastDatasetValidation?.path === 'levels/lv2_mlp_relu.oom'`,
      45000,
      'btn-validate-dataset finishes on LV2_STARTER'
    );
    const freeValOut = await cdp.evalJs(`({
      val: window.__llmooStudio.getState().lastDatasetValidation,
      outputType: window.__llmooStudio.getState().outputType,
      outputText: document.getElementById('output-text').textContent,
    })`);
    assert(
      freeValOut.outputType === 'text' &&
        freeValOut.outputText.includes('开始验证测试数据集') &&
        freeValOut.outputText.includes('[样例 #001] 预测:') &&
        (freeValOut.outputText.includes('✓ 成功') || freeValOut.outputText.includes('✗ 失败')) &&
        freeValOut.outputText.includes('✅ 验证完成：共成功') &&
        freeValOut.outputText.includes('验证集准确率') &&
        freeValOut.val.retrained === true &&
        freeValOut.val.totalSamples === 90,
      'Per-sample dataset validation failed: ' + JSON.stringify({ val: freeValOut.val, head: freeValOut.outputText.slice(0, 400) })
    );

    // Click #btn-validate-dataset a SECOND time without editing -> MUST skip retraining!
    const secondVal = await cdp.evalJs(`window.__llmooStudio.validateDataset()`);
    assert(secondVal && secondVal.ok && secondVal.retrained === false && secondVal.totalSamples === 90,
      'Second validateDataset click should skip retraining: ' + JSON.stringify(secondVal));
    console.log(`[e2e] 5e. Left-Panel 「🔍 验证数据集」 per-sample logs (90 samples, [样例 #001], skip-retrain on 2nd run) PASS`);

    // 5f. Run Training Levels 1..6 with Reference Answers on WebGPU & verify Auto-Advance on Lv 1 -> Lv 2!
    for (const lvId of ['lv1', 'lv2', 'lv3', 'lv4', 'lv5', 'lv6']) {
      const t0 = Date.now();
      await cdp.evalJs(`window.__llmooStudio.selectLevel('${lvId}', false)`);
      await cdp.evalJs(`window.__llmooStudio.loadLevelScript('${lvId}', true)`);
      const ev = await cdp.evalJs(`window.__llmooStudio.verifyLevel('${lvId}')`);
      const ms = Date.now() - t0;
      const lm = await cdp.evalJs('window.__llmooStudio.getState().lastTrainMetrics');
      assert(ev && ev.passed === true, `Level ${lvId} FAILED WebGPU verification: ` + JSON.stringify(ev));
      if (lvId === 'lv1') {
        const afterLv1 = await cdp.evalJs(`({
          activeLevelId: window.__llmooStudio.getState().gameProgress.activeLevelId,
          activePath: window.__llmooStudio.getState().activePath,
          autoAdvancedTo: ${JSON.stringify(ev.autoAdvancedTo || null)},
        })`);
        assert(afterLv1.activeLevelId === 'lv2' && afterLv1.activePath === 'levels/lv2_mlp_relu.oom' && afterLv1.autoAdvancedTo === 'lv2',
          'Lv 1 pass MUST auto-advance to lv2! Got: ' + JSON.stringify(afterLv1));
      }
      console.log(`[e2e] 5f. ${lvId.toUpperCase()} PASS in ${(ms / 1000).toFixed(2)}s ->`,
        JSON.stringify({ acc: lm ? +(lm.acc * 100).toFixed(2) : null, val_acc: lm && lm.val_acc !== null ? +(lm.val_acc * 100).toFixed(2) : null, loss: lm ? +lm.loss.toFixed(4) : null }));
    }

    // 5g. Lv 7 Challenge (llama2.c) + auto-advance to lv8!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv7', false); window.__llmooStudio.loadChallengeDemo('lv7');`);
    const lv7Gen = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv7Gen && lv7Gen.ok && lv7Gen.completion.length > 20, 'Lv7 llama2.c failed: ' + JSON.stringify(lv7Gen));
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv8', 'Lv7 must auto-advance to lv8');
    console.log(`[e2e] 5g. LV7 (llama2.c) PASS + auto-advanced to lv8`);

    // 5h. Lv 8 Challenge (Whisper ASR — dedicated separate level!) + auto-advance to lv9!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv8', false); window.__llmooStudio.loadChallengeDemo('lv8');`);
    const lv8Asr = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv8Asr && lv8Asr.ok && lv8Asr.ran_wgpu_model && lv8Asr.finite && lv8Asr.mel_frames >= 50 && lv8Asr.output_steps >= 20,
      'Lv8 Whisper ASR failed: ' + JSON.stringify(lv8Asr));
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv9', 'Lv8 must auto-advance to lv9');
    console.log(`[e2e] 5h. LV8 (Whisper ASR) PASS + auto-advanced to lv9`);

    // 5i. Lv 9 Challenge (Codec-TTS — dedicated separate level!) + auto-advance to lv10!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv9', false); window.__llmooStudio.loadChallengeDemo('lv9');`);
    const lv9Tts = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv9Tts && lv9Tts.ok && lv9Tts.ran_wgpu_model && lv9Tts.finite && lv9Tts.size > 4000,
      'Lv9 Codec-TTS failed: ' + JSON.stringify(lv9Tts));
    assert((await cdp.evalJs(`document.getElementById('output-audio-player').src`)).startsWith('blob:'), 'Audio player missing blob WAV src');
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv10', 'Lv9 must auto-advance to lv10');
    console.log(`[e2e] 5i. LV9 (Codec-TTS WAV) PASS + auto-advanced to lv10`);

    // 5j. Lv 10 Challenge (DiT Image Gen PNG!) + auto-advance to lv11!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv10', false); window.__llmooStudio.loadChallengeDemo('lv10');`);
    const lv10Img = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv10Img && lv10Img.ok && lv10Img.finite && lv10Img.width === 128 && lv10Img.height === 128 && lv10Img.size > 2000,
      'Lv10 DiT PNG failed: ' + JSON.stringify(lv10Img));
    await waitForCondition(cdp, `document.getElementById('output-image-preview').complete && document.getElementById('output-image-preview').naturalWidth === 128`, 8000, 'PNG naturalWidth === 128');
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv11', 'Lv10 must auto-advance to lv11');
    console.log(`[e2e] 5j. LV10 (DiT Image PNG) PASS + auto-advanced to lv11`);

    // 5k. Lv 11 Comprehensive Usage Example: Red Accent Styling Preserved + block Syntax + 6-Pass IR Inspector + Real WebGPU Execution!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv11', true)`);
    const lv11StyleSnap = await cdp.evalJs(`(() => {
      const row = document.querySelector('[data-level-id="lv11"]');
      const hdr = document.querySelector('#game-level-detail .lvl-header-card');
      const valBtn = document.getElementById('btn-validate-dataset');
      return {
        rowHasRedClass: Boolean(row && row.classList.contains('boss-red')),
        hdrHasRedClass: Boolean(hdr && hdr.classList.contains('boss-red')),
        rowBadge: row?.querySelector('.level-num-pill')?.textContent?.trim(),
        hdrTitle: hdr?.querySelector('.lvl-title')?.textContent?.trim() || '',
        hdrBorder: hdr ? window.getComputedStyle(hdr).borderColor : '',
        valBtnAbsent: !valBtn,
      };
    })()`);
    assert(
      lv11StyleSnap.rowHasRedClass &&
        lv11StyleSnap.hdrHasRedClass &&
        lv11StyleSnap.rowBadge === 'Lv 11' &&
        lv11StyleSnap.hdrTitle.includes('综合使用样例') &&
        lv11StyleSnap.valBtnAbsent,
      'Level 11 Comprehensive Usage Example styling/title check failed: ' + JSON.stringify(lv11StyleSnap)
    );
    const lv11SrcNow = await cdp.evalJs(`window.__llmooStudio.getEditorSource()`);
    assert(
      lv11SrcNow &&
        lv11SrcNow.includes('import "arch/blocks/rmsnorm_block.oom" as rmsnorm_block') &&
        lv11SrcNow.includes('block attn_norm: rmsnorm_block mapping') &&
        lv11SrcNow.includes('block swiglu_ffn;') &&
        !/import\s+"[^"]+"[^\n]*\bmapping\b/.test(lv11SrcNow),
      'Level 11 must import arch/blocks/rmsnorm_block.oom and instantiate via block in fn arch! Got head: ' + String(lv11SrcNow).slice(0, 320)
    );
    const lv11IrRes = await cdp.evalJs(`window.__llmooStudio.runLv11IrInspector()`);
    assert(
      lv11IrRes &&
        lv11IrRes.ok &&
        lv11IrRes.ir_xray &&
        Array.isArray(lv11IrRes.ir_xray.folded_custom_blocks) &&
        lv11IrRes.ir_xray.folded_custom_blocks.length === 5 &&
        lv11IrRes.ir_xray.fused_counts &&
        (lv11IrRes.ir_xray.fused_counts.FusedQKV > 0 || lv11IrRes.ir_xray.fused_counts.FusedGateUpSwiGLU > 0) &&
        lv11IrRes.ir_xray.virtual_slot_count > lv11IrRes.ir_xray.physical_buf_count,
      'Level 11 6-Pass IR Inspector check failed: ' + JSON.stringify(lv11IrRes?.ir_xray)
    );
    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv11')`);
    const lv11Gen = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv11Gen && lv11Gen.ok && lv11Gen.completion.length > 15, 'Lv11 WebGPU inference failed: ' + JSON.stringify(lv11Gen));
    console.log(
      `[e2e] 5k. LV11 COMPREHENSIVE EXAMPLE PASS (FoldedBlocks=${lv11IrRes.ir_xray.folded_custom_blocks.length}, FusedQKV=${lv11IrRes.ir_xray.fused_counts.FusedQKV}, FusedGateUpSwiGLU=${lv11IrRes.ir_xray.fused_counts.FusedGateUpSwiGLU}, FusedRopeCache=${lv11IrRes.ir_xray.fused_counts.FusedRopeCache}, FusedLinearResidual=${lv11IrRes.ir_xray.fused_counts.FusedLinearResidual}, Liveness ${lv11IrRes.ir_xray.virtual_slot_count}->${lv11IrRes.ir_xray.physical_buf_count} bufs)`
    );

    const clearedAll11 = await cdp.evalJs('window.__llmooStudio.getState().gameProgress');
    assert(clearedAll11.clearedCount === 11, 'Expected 11/11 levels passed, got: ' + JSON.stringify(clearedAll11));
    console.log('[e2e] 5l. ALL 11/11 LEVELS PASSED!');

    // =========================================================================
    // 6. Mid-Training Compile Confirmation Modal + MNIST Compute + GGUF/Safetensors Export
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('vfs'); window.__llmooStudio.openFile('arch/mnist_mlp.oom');`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().hasTrainFn === true`, 8000, 'mnist hasTrainFn=true');

    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === true && (window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0) >= 2`,
      20000,
      'mnist training started'
    );
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().modalVisible === true`, 5000, 'confirm modal visible');
    const stepBeforeCancel = await cdp.evalJs(`window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0`);
    await cdp.evalJs(`document.getElementById('modal-cancel-btn').click()`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().modalVisible && (window.__llmooStudio.getState().lastTrainMetrics?.global_step || 0) > ${stepBeforeCancel}`,
      10000,
      'training continues after Cancel'
    );
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().modalVisible === true`, 5000, 'confirm modal visible #2');
    await cdp.evalJs(`document.getElementById('modal-confirm-btn').click()`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().modalVisible && window.__llmooStudio.getState().isTraining === false && document.getElementById('output-text').textContent.includes('已中断训练并重新编译')`,
      15000,
      'confirm interrupts training and recompiles'
    );

    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === false && window.__llmooStudio.getState().lastTrainMetrics?.done === true`,
      90000,
      'mnist training done'
    );
    await cdp.evalJs(`window.__llmooStudio.loadMnistSample(0)`);
    const sample0 = await cdp.evalJs(`window.__llmooStudio.getState().mnistExpectedLabel`);
    await cdp.evalJs(`document.getElementById('btn-compute').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastComputeResult?.predicted_class !== undefined`, 10000, 'MNIST compute result');
    const predRes = await cdp.evalJs(`window.__llmooStudio.getState().lastComputeResult`);
    assert(predRes.predicted_class === sample0, `Expected digit ${sample0}, got ${predRes.predicted_class}`);

    // Format-only #export-model-modal (read-only #export-modal-arch, NO architecture <select>, GGUF & Safetensors export)
    await cdp.evalJs(`document.getElementById('btn-export').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().exportModelModalVisible === true`, 5000, 'export modal opens');
    const expModalSnap = await cdp.evalJs(`(() => {
      const modal = document.getElementById('export-model-modal');
      const selects = modal ? Array.from(modal.querySelectorAll('select')).map((s) => s.id) : [];
      return {
        visible: window.__llmooStudio.getState().exportModelModalVisible,
        archText: document.getElementById('export-modal-arch')?.textContent?.trim() || '',
        selectIds: selects,
        formatVal: document.getElementById('save-format-select')?.value || '',
      };
    })()`);
    assert(
      expModalSnap.visible &&
        expModalSnap.archText.includes('mnist_mlp') &&
        JSON.stringify(expModalSnap.selectIds) === JSON.stringify(['save-format-select']) &&
        expModalSnap.formatVal === 'gguf',
      'Format-only #export-model-modal validation failed: ' + JSON.stringify(expModalSnap)
    );
    // Test Escape closes modal cleanly, then reopen and export GGUF
    await sendKey('Escape', 'Escape', '', 27);
    await waitForCondition(cdp, `!window.__llmooStudio.getState().exportModelModalVisible`, 3000, 'export modal closes on Escape');
    await cdp.evalJs(`document.getElementById('btn-export').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().exportModelModalVisible === true`, 3000, 'export modal reopens');
    await cdp.evalJs(`document.getElementById('save-format-select').value = 'gguf'; document.getElementById('btn-export-modal-ok').click();`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().exportModelModalVisible && window.__llmooStudio.getState().lastExport?.requestedFormat === 'gguf'`,
      15000,
      'gguf export via modal'
    );
    const expGguf = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expGguf.ok && expGguf.size > 100000 && expGguf.magicHex.startsWith('47 47 55 46'), 'GGUF export invalid: ' + JSON.stringify(expGguf));

    await cdp.evalJs(`document.getElementById('btn-export').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().exportModelModalVisible === true`, 3000, 'export modal opens for safetensors');
    await cdp.evalJs(`document.getElementById('save-format-select').value = 'safetensors'; document.getElementById('btn-export-modal-ok').click();`);
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().exportModelModalVisible && window.__llmooStudio.getState().lastExport?.requestedFormat === 'safetensors'`,
      15000,
      'safetensors export via modal'
    );
    const expSt = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expSt.ok && expSt.size > 100000, 'Safetensors export invalid: ' + JSON.stringify(expSt));
    console.log(`[e2e] 6. Mid-training Modal + MNIST Compute + Format-Only Export Modal (GGUF=${expGguf.size}B, ST=${expSt.size}B) PASS`);

    // =========================================================================
    // 7. Multi-Backend Runtime Switch (WebGPU Default <-> CPU WASM)
    //    + User's Multi-Scale MNIST `.oom` (reshape + avg_pool2d + concat + rmsnorm + relu + linear + fn train)
    // =========================================================================
    const initialBackendSnap = await cdp.evalJs(`(async () => ({
      selectVal: document.getElementById('backend-select')?.value,
      stateKind: window.__llmooStudio.getState().backendKind,
      rpcBackend: await window.__llmooStudio.getBackend(),
    }))()`);
    assert(
      initialBackendSnap.selectVal === 'wgpu' &&
        initialBackendSnap.stateKind === 'wgpu' &&
        initialBackendSnap.rpcBackend?.ok === true &&
        initialBackendSnap.rpcBackend?.backend_kind === 'wgpu',
      'Expected default backend to be wgpu before switch test: ' + JSON.stringify(initialBackendSnap)
    );

    // 7a. Switch #backend-select -> "cpu" and verify #wgpu-badge + tooltips + RPC backend
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('backend-select');
      sel.value = 'cpu';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().backendKind === 'cpu' && document.getElementById('wgpu-badge-text').textContent.includes('CPU')`,
      10000,
      'backend switch to CPU (WASM)'
    );
    const cpuSwitchSnap = await cdp.evalJs(`(async () => ({
      selectVal: document.getElementById('backend-select')?.value,
      badgeClass: document.getElementById('wgpu-badge')?.className || '',
      badgeText: document.getElementById('wgpu-badge-text')?.textContent?.trim() || '',
      trainTitle: document.getElementById('btn-train')?.title || '',
      outputText: document.getElementById('output-text')?.textContent || '',
      rpcBackend: await window.__llmooStudio.getBackend(),
    }))()`);
    assert(
      cpuSwitchSnap.selectVal === 'cpu' &&
        cpuSwitchSnap.badgeClass.includes('cpu') &&
        cpuSwitchSnap.badgeText.includes('CPU') &&
        cpuSwitchSnap.trainTitle.includes('CPU') &&
        cpuSwitchSnap.rpcBackend?.ok === true &&
        cpuSwitchSnap.rpcBackend?.backend_kind === 'cpu',
      'Switching #backend-select to cpu failed: ' + JSON.stringify(cpuSwitchSnap)
    );

    // 7b. Create & compile user's exact `mnist_multiscale` .oom on CPU (WASM) with 0 errors & in_dim === 784
    const mnistMultiscaleOom = `@arch("mnist_multiscale")

fn arch(cfg: Config) -> Arch {
    let hidden  = cfg.int("hidden", 64);
    let out_dim = cfg.int("out_dim", 10);

    weight norm_w("norm.weight"): f32[1029] init(ones);
    weight fc1("fc1.weight"):     f32[1029, hidden] init(he_normal);
    weight fc1_bias("fc1.bias"):  f32[hidden] init(zeros);
    weight fc2("fc2.weight"):     f32[hidden, out_dim] init(xavier_uniform);
    weight fc2_bias("fc2.bias"):  f32[out_dim] init(zeros);
}

fn forward(a: Arch, x: f32[B, 784]) -> f32[B, a.out_dim] {
    let img28  = x >> reshape(1);
    let pool14 = img28 >> avg_pool2d(kernel=2, stride=2, in_h=28, in_w=28);
    let img14  = pool14 >> reshape(196);
    let pool7  = pool14 >> avg_pool2d(kernel=2, stride=2, in_h=14, in_w=14);
    let img7   = pool7 >> reshape(49);
    let fused  = x >> concat(img14, axis=-1) >> concat(img7, axis=-1);
    let h      = fused >> rmsnorm(a.norm_w) >> relu() >> linear(a.fc1, a.fc1_bias) >> relu();
    return h >> linear(a.fc2, a.fc2_bias);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(
        format="idx",
        images="data/mnist/train-images-idx3-ubyte",
        labels="data/mnist/train-labels-idx1-ubyte",
        val_images="data/mnist/t10k-images-idx3-ubyte",
        val_labels="data/mnist/t10k-labels-idx1-ubyte",
        normalize=255.0,
        num_classes=10
    );
    let opt = optimizer(type="adamw", lr=0.005, weight_decay=0.0001);
    let ckpt = checkpoint(path="mnist_multiscale.gguf", format="gguf", save_best=true);
    return train_spec(
        data=data,
        optimizer=opt,
        checkpoint=ckpt,
        loss="cross_entropy",
        epochs=1,
        batch_size=64,
        log_every=1,
        metrics=["loss", "accuracy"]
    );
}
`;
    await cdp.evalJs(`
      document.getElementById('btn-new-file').click();
      document.getElementById('new-file-name-input').value = 'experiments/mnist_multiscale.oom';
      document.getElementById('new-file-create-btn').click();
    `);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activePath === 'experiments/mnist_multiscale.oom'`,
      8000,
      'mnist_multiscale.oom created and opened'
    );
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(mnistMultiscaleOom)})`);
    const msCompileCpu = await cdp.evalJs(`window.__llmooStudio.compileCurrent()`);
    const msErrsCpu = (msCompileCpu?.diagnostics || []).filter((d) => d.severity === 1);
    assert(
      msCompileCpu &&
        msCompileCpu.ok === true &&
        msErrsCpu.length === 0 &&
        msCompileCpu.in_dim === 784 &&
        msCompileCpu.out_dim === 10 &&
        msCompileCpu.backend_kind === 'cpu' &&
        String(msCompileCpu.ir_text || '').includes('CPU(WASM)'),
      'mnist_multiscale CPU compile failed: ' + JSON.stringify({
        ok: msCompileCpu?.ok,
        in_dim: msCompileCpu?.in_dim,
        out_dim: msCompileCpu?.out_dim,
        backend_kind: msCompileCpu?.backend_kind,
        errs: msErrsCpu,
        human_error: msCompileCpu?.human_error,
      })
    );

    // Run training steps on CPU (WASM) and verify finite decreasing/valid loss!
    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === false && window.__llmooStudio.getState().lastTrainMetrics?.done === true && document.getElementById('output-text').textContent.includes('llmoo CPU (WASM) Training (mnist_multiscale)')`,
      90000,
      'mnist_multiscale CPU training done'
    );
    const msCpuTrainSnap = await cdp.evalJs(`({
      metrics: window.__llmooStudio.getState().lastTrainMetrics,
      outputText: document.getElementById('output-text')?.textContent || '',
    })`);
    const cpuLossMatches = Array.from(msCpuTrainSnap.outputText.matchAll(/(?:^|\s)loss=([0-9]+(?:\.[0-9]+)?)/g)).map((m) => parseFloat(m[1]));
    assert(
      msCpuTrainSnap.metrics &&
        msCpuTrainSnap.metrics.ok === true &&
        Number.isFinite(msCpuTrainSnap.metrics.loss) &&
        msCpuTrainSnap.metrics.loss > 0 &&
        cpuLossMatches.length >= 2 &&
        cpuLossMatches.every((v) => Number.isFinite(v)) &&
        cpuLossMatches[cpuLossMatches.length - 1] < cpuLossMatches[0] &&
        msCpuTrainSnap.outputText.includes('CPU (WASM)'),
      'mnist_multiscale CPU training failed or loss did not decrease: ' + JSON.stringify({
        metrics: msCpuTrainSnap.metrics,
        firstLoss: cpuLossMatches[0],
        lastLoss: cpuLossMatches[cpuLossMatches.length - 1],
        count: cpuLossMatches.length,
      })
    );
    console.log(
      `[e2e] 7a. CPU (WASM) backend switch + mnist_multiscale compile (in_dim=${msCompileCpu.in_dim}) + train PASS (loss ${cpuLossMatches[0].toFixed(4)} -> ${cpuLossMatches[cpuLossMatches.length - 1].toFixed(4)})`
    );
    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_web_cpu_wgpu.png'));
    }

    // 7c. Switch #backend-select back -> "wgpu" and verify compile & training on WebGPU cleanly as well!
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('backend-select');
      sel.value = 'wgpu';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().backendKind === 'wgpu' && !document.getElementById('wgpu-badge').classList.contains('cpu')`,
      10000,
      'backend switch back to WebGPU'
    );
    const wgpuSwitchSnap = await cdp.evalJs(`(async () => ({
      selectVal: document.getElementById('backend-select')?.value,
      badgeClass: document.getElementById('wgpu-badge')?.className || '',
      badgeText: document.getElementById('wgpu-badge-text')?.textContent?.trim() || '',
      trainTitle: document.getElementById('btn-train')?.title || '',
      wgpuReady: window.__llmooStudio.getState().wgpuReady,
      rpcBackend: await window.__llmooStudio.getBackend(),
    }))()`);
    assert(
      wgpuSwitchSnap.selectVal === 'wgpu' &&
        wgpuSwitchSnap.rpcBackend?.ok === true &&
        wgpuSwitchSnap.rpcBackend?.backend_kind === 'wgpu',
      'Switching #backend-select back to wgpu failed: ' + JSON.stringify(wgpuSwitchSnap)
    );

    if (wgpuSwitchSnap.wgpuReady) {
      assert(
        wgpuSwitchSnap.badgeClass.includes('ready') && wgpuSwitchSnap.trainTitle.includes('WebGPU'),
        'WebGPU badge/tooltip did not restore cleanly: ' + JSON.stringify(wgpuSwitchSnap)
      );
      const msCompileWgpu = await cdp.evalJs(`window.__llmooStudio.compileCurrent()`);
      assert(
        msCompileWgpu && msCompileWgpu.ok === true && msCompileWgpu.in_dim === 784 && msCompileWgpu.backend_kind === 'wgpu',
        'mnist_multiscale WebGPU compile failed: ' + JSON.stringify(msCompileWgpu)
      );
      await cdp.evalJs(`document.getElementById('btn-train').click()`);
      await waitForCondition(
        cdp,
        `window.__llmooStudio.getState().isTraining === false && window.__llmooStudio.getState().lastTrainMetrics?.done === true && document.getElementById('output-text').textContent.includes('llmoo WebGPU Training (mnist_multiscale)')`,
        90000,
        'mnist_multiscale WebGPU training done'
      );
      const msWgpuTrainSnap = await cdp.evalJs(`({
        metrics: window.__llmooStudio.getState().lastTrainMetrics,
        outputText: document.getElementById('output-text')?.textContent || '',
      })`);
      const wgpuLossMatches = Array.from(msWgpuTrainSnap.outputText.matchAll(/(?:^|\s)loss=([0-9]+(?:\.[0-9]+)?)/g)).map((m) => parseFloat(m[1]));
      assert(
        msWgpuTrainSnap.metrics &&
          msWgpuTrainSnap.metrics.ok === true &&
          Number.isFinite(msWgpuTrainSnap.metrics.loss) &&
          msWgpuTrainSnap.metrics.loss > 0 &&
          wgpuLossMatches.length >= 2 &&
          wgpuLossMatches.every((v) => Number.isFinite(v)) &&
          wgpuLossMatches[wgpuLossMatches.length - 1] < wgpuLossMatches[0] &&
          msWgpuTrainSnap.outputText.includes('WebGPU'),
        'mnist_multiscale WebGPU training failed: ' + JSON.stringify({
          metrics: msWgpuTrainSnap.metrics,
          firstLoss: wgpuLossMatches[0],
          lastLoss: wgpuLossMatches[wgpuLossMatches.length - 1],
        })
      );
      console.log(
        `[e2e] 7b. Switch back to WebGPU + mnist_multiscale compile (in_dim=${msCompileWgpu.in_dim}) + train PASS (loss ${wgpuLossMatches[0].toFixed(4)} -> ${wgpuLossMatches[wgpuLossMatches.length - 1].toFixed(4)})`
      );
    } else {
      console.log('[e2e] 7b. Switch back to WebGPU verified (Chromium WebGPU unavailable in this env; skipped GPU steps)');
    }

    // =========================================================================
    // 8. Mobile Bottom 4-Tab Navigation (闯关 / 文件 / 代码 / 运行) & Zero Overflow at 390x844 & 375x667
    // =========================================================================
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await cdp.evalJs(`window.__llmooStudio.setMobileTab('game')`);
    await sleep(80);
    const mobileInit = await cdp.evalJs(`(() => {
      const nav = document.getElementById('mobile-bottom-nav');
      const btns = nav ? Array.from(nav.querySelectorAll('.mobile-nav-btn')) : [];
      const labels = btns.map((b) => b.querySelector('.mobile-nav-label')?.textContent?.trim() || '');
      const desktopTabsDisplay = window.getComputedStyle(document.getElementById('sidebar-tabs')).display;
      const splitLeftDisplay = window.getComputedStyle(document.getElementById('splitter-left')).display;
      const splitRightDisplay = window.getComputedStyle(document.getElementById('splitter-right')).display;
      return {
        navDisplay: nav ? window.getComputedStyle(nav).display : 'none',
        labels,
        defaultView: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
        desktopTabsHidden: desktopTabsDisplay === 'none',
        splittersHidden: splitLeftDisplay === 'none' && splitRightDisplay === 'none',
        gameVisible: window.getComputedStyle(document.getElementById('sidebar-panel-game')).display !== 'none',
        editorHidden: window.getComputedStyle(document.getElementById('editor-stage')).display === 'none',
        rightHidden: window.getComputedStyle(document.getElementById('right-pane')).display === 'none',
        editBtnVisible: window.getComputedStyle(document.getElementById('btn-level-edit-code')).display !== 'none',
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    })()`);
    assert(
      mobileInit.navDisplay === 'grid' &&
        JSON.stringify(mobileInit.labels) === JSON.stringify(['闯关', '文件', '代码', '运行']) &&
        mobileInit.defaultView === 'game' &&
        mobileInit.desktopTabsHidden &&
        mobileInit.splittersHidden &&
        mobileInit.gameVisible &&
        mobileInit.editorHidden &&
        mobileInit.rightHidden &&
        mobileInit.editBtnVisible &&
        mobileInit.scrollWidth <= mobileInit.innerWidth,
      'Mobile 390x844 initial 4-tab layout failed: ' + JSON.stringify(mobileInit)
    );

    // Tap [编辑代码] from 闯关 -> auto-switches to 代码
    await cdp.evalJs(`document.getElementById('btn-level-edit-code').click()`);
    await sleep(80);
    assert(
      (await cdp.evalJs(`document.getElementById('studio-shell').getAttribute('data-mobile-view')`)) === 'code',
      'Clicking [编辑代码] on mobile must switch to code tab'
    );

    // Switch to 文件 and tap a file -> auto-switches to 代码
    await cdp.evalJs(`document.getElementById('mobile-tab-vfs').click()`);
    await sleep(60);
    assert(
      (await cdp.evalJs(`window.getComputedStyle(document.getElementById('sidebar-panel-vfs')).display !== 'none'`)),
      'Mobile 文件 tab did not display #sidebar-panel-vfs'
    );
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-path="arch/llama2c.oom"]').click()`);
    await sleep(60);
    assert(
      (await cdp.evalJs(`document.getElementById('studio-shell').getAttribute('data-mobile-view')`)) === 'code',
      'Tapping a file in mobile 文件 tab must auto-switch to 代码'
    );

    // Verify ALL 4 mobile tabs at both 390x844 and 375x667 have ZERO horizontal overflow
    // AND rigorously verify touch vertical scrolling on #vfs-tree (with visible .vfs-footer) and #game-level-detail!
    await cdp.send('Emulation.setTouchEmulationEnabled', {
      enabled: true,
      maxTouchPoints: 5,
    });
    for (const [w, h] of [[390, 844], [375, 667]]) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: w,
        height: h,
        deviceScaleFactor: 2,
        mobile: true,
      });
      for (const tab of ['game', 'vfs', 'code', 'run']) {
        await cdp.evalJs(`document.getElementById('mobile-tab-${tab}').click()`);
        await sleep(50);
        const ov = await cdp.evalJs(`({
          view: document.getElementById('studio-shell').getAttribute('data-mobile-view'),
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        })`);
        assert(
          ov.view === tab && ov.scrollWidth <= ov.innerWidth,
          `Mobile ${w}x${h} tab=${tab} horizontal overflow: ` + JSON.stringify(ov)
        );
      }

      // 8a. Mobile VFS (`文件`) vertical flex containment, footer visibility, touch-action, touch drag & scroll-to-bottom
      await cdp.evalJs(`document.getElementById('mobile-tab-vfs').click()`);
      await sleep(60);
      await cdp.evalJs(`(() => {
        const foldersToExpand = ['arch', 'arch/blocks', 'levels', 'models', 'data'];
        for (const folder of foldersToExpand) {
          const el = document.querySelector('#vfs-tree .vfs-folder[data-folder="' + folder + '"]');
          if (el && el.getAttribute('aria-expanded') !== 'true') {
            el.click();
          }
        }
        const tree = document.getElementById('vfs-tree');
        if (tree) tree.scrollTop = 0;
      })()`);
      await sleep(60);

      const vfsPre = await cdp.evalJs(`(() => {
        const tree = document.getElementById('vfs-tree');
        const footer = document.querySelector('#sidebar-panel-vfs .vfs-footer');
        const nav = document.getElementById('mobile-bottom-nav');
        const treeRect = tree?.getBoundingClientRect();
        const footerRect = footer?.getBoundingClientRect();
        const navRect = nav?.getBoundingClientRect();
        const items = tree ? Array.from(tree.querySelectorAll('.vfs-item')) : [];
        const folders = tree ? Array.from(tree.querySelectorAll('.vfs-folder')) : [];
        const firstFolder = folders[0] || null;
        const firstItem = items[0] || null;
        // Pick a visible .vfs-item near the vertical center of #vfs-tree to test touch-dragging directly on a file row
        let dragPoint = treeRect
          ? { x: Math.round(treeRect.left + treeRect.width * 0.45), y: Math.round(treeRect.top + treeRect.height * 0.55) }
          : null;
        if (treeRect) {
          const targetY = treeRect.top + treeRect.height * 0.55;
          let bestDist = Infinity;
          for (const it of items) {
            const r = it.getBoundingClientRect();
            if (r.height > 0 && r.top >= treeRect.top + 8 && r.bottom <= treeRect.bottom - 8) {
              const cy = r.top + r.height / 2;
              const d = Math.abs(cy - targetY);
              if (d < bestDist) {
                bestDist = d;
                dragPoint = { x: Math.round(r.left + Math.min(120, r.width * 0.45)), y: Math.round(cy) };
              }
            }
          }
        }
        return {
          view: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
          clientHeight: tree ? tree.clientHeight : 0,
          scrollHeight: tree ? tree.scrollHeight : 0,
          scrollTop: tree ? tree.scrollTop : 0,
          treeTop: treeRect ? treeRect.top : 0,
          treeBottom: treeRect ? treeRect.bottom : 0,
          footerTop: footerRect ? footerRect.top : 0,
          footerBottom: footerRect ? footerRect.bottom : 0,
          footerHeight: footerRect ? footerRect.height : 0,
          navTop: navRect ? navRect.top : 0,
          innerHeight: window.innerHeight,
          treeTouchAction: tree ? window.getComputedStyle(tree).touchAction : '',
          folderTouchAction: firstFolder ? window.getComputedStyle(firstFolder).touchAction : '',
          itemTouchAction: firstItem ? window.getComputedStyle(firstItem).touchAction : '',
          itemCount: items.length,
          folderCount: folders.length,
          dragPoint,
        };
      })()`);
      assert(
        vfsPre.view === 'vfs' &&
          vfsPre.clientHeight > 0 &&
          vfsPre.scrollHeight > vfsPre.clientHeight + 80 &&
          vfsPre.footerHeight > 0 &&
          vfsPre.footerBottom <= vfsPre.innerHeight - 54 &&
          vfsPre.footerBottom <= vfsPre.navTop + 1 &&
          vfsPre.treeTouchAction.includes('pan-y') &&
          vfsPre.folderTouchAction.includes('pan-y') &&
          vfsPre.itemTouchAction.includes('pan-y') &&
          vfsPre.dragPoint !== null,
        `Mobile ${w}x${h} #vfs-tree pre-scroll check failed: ` + JSON.stringify(vfsPre)
      );

      // Simulate native mobile touch vertical drag directly on a .vfs-item row inside #vfs-tree
      await cdp.send('Input.synthesizeScrollGesture', {
        x: vfsPre.dragPoint.x,
        y: vfsPre.dragPoint.y,
        yDistance: -300,
        gestureSourceType: 'touch',
        speed: 800,
      });
      await sleep(160);
      const vfsAfterTouch = await cdp.evalJs(`(() => {
        const tree = document.getElementById('vfs-tree');
        const footer = document.querySelector('#sidebar-panel-vfs .vfs-footer');
        const footerRect = footer?.getBoundingClientRect();
        return {
          view: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
          scrollTop: tree ? tree.scrollTop : 0,
          clientHeight: tree ? tree.clientHeight : 0,
          scrollHeight: tree ? tree.scrollHeight : 0,
          footerBottom: footerRect ? footerRect.bottom : 0,
          innerHeight: window.innerHeight,
        };
      })()`);
      assert(
        vfsAfterTouch.view === 'vfs' &&
          vfsAfterTouch.scrollTop > 100 &&
          vfsAfterTouch.footerBottom <= vfsAfterTouch.innerHeight - 54,
        `Mobile ${w}x${h} #vfs-tree touch vertical drag failed (must scroll >100px without leaving vfs tab): ` + JSON.stringify(vfsAfterTouch)
      );

      // Capture full-window 390x844 mobile screenshot showing 文件 tab scrolled down with .vfs-footer & bottom 4-tab bar visible
      if (SHOT_DIR && w === 390 && h === 844) {
        await cdp.evalJs(`(() => { const tc = document.getElementById('toast-container'); if (tc) tc.innerHTML = ''; })()`);
        await sleep(30);
        await cdp.screenshot(path.join(SHOT_DIR, 'shot_v7_mobile_vfs_scroll.png'));
      }

      // Scroll #vfs-tree all the way to the bottom and verify the last VFS item is inside #vfs-tree's visible viewport
      await cdp.evalJs(`(() => {
        const tree = document.getElementById('vfs-tree');
        if (tree) tree.scrollTop = tree.scrollHeight;
      })()`);
      await sleep(60);
      const vfsAtBottom = await cdp.evalJs(`(() => {
        const tree = document.getElementById('vfs-tree');
        const footer = document.querySelector('#sidebar-panel-vfs .vfs-footer');
        const items = tree ? Array.from(tree.querySelectorAll('.vfs-item')) : [];
        const lastItem = items[items.length - 1] || null;
        const treeRect = tree?.getBoundingClientRect();
        const lastRect = lastItem?.getBoundingClientRect();
        const footerRect = footer?.getBoundingClientRect();
        return {
          scrollTop: tree ? tree.scrollTop : 0,
          clientHeight: tree ? tree.clientHeight : 0,
          scrollHeight: tree ? tree.scrollHeight : 0,
          lastPath: lastItem?.getAttribute('data-path') || '',
          treeTop: treeRect ? treeRect.top : 0,
          treeBottom: treeRect ? treeRect.bottom : 0,
          lastTop: lastRect ? lastRect.top : 0,
          lastBottom: lastRect ? lastRect.bottom : 0,
          lastHeight: lastRect ? lastRect.height : 0,
          footerBottom: footerRect ? footerRect.bottom : 0,
          innerHeight: window.innerHeight,
        };
      })()`);
      assert(
        vfsAtBottom.scrollTop > 100 &&
          vfsAtBottom.scrollTop + vfsAtBottom.clientHeight >= vfsAtBottom.scrollHeight - 2 &&
          vfsAtBottom.lastHeight > 0 &&
          vfsAtBottom.lastTop >= vfsAtBottom.treeTop - 1 &&
          vfsAtBottom.lastBottom <= vfsAtBottom.treeBottom + 1 &&
          vfsAtBottom.footerBottom <= vfsAtBottom.innerHeight - 54,
        `Mobile ${w}x${h} #vfs-tree scroll-to-bottom check failed: ` + JSON.stringify(vfsAtBottom)
      );

      // 8b. Mobile 闯关 (`game`) tab: verify #game-level-detail scrolls vertically via touch drag
      await cdp.evalJs(`document.getElementById('mobile-tab-game').click()`);
      await sleep(60);
      const gamePre = await cdp.evalJs(`(() => {
        const list = document.getElementById('game-level-list');
        const detail = document.getElementById('game-level-detail');
        if (detail) detail.scrollTop = 0;
        const detailRect = detail?.getBoundingClientRect();
        return {
          view: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
          clientHeight: detail ? detail.clientHeight : 0,
          scrollHeight: detail ? detail.scrollHeight : 0,
          detailTouchAction: detail ? window.getComputedStyle(detail).touchAction : '',
          listTouchAction: list ? window.getComputedStyle(list).touchAction : '',
          dragPoint: detailRect
            ? { x: Math.round(detailRect.left + detailRect.width / 2), y: Math.round(detailRect.top + detailRect.height * 0.6) }
            : null,
        };
      })()`);
      assert(
        gamePre.view === 'game' &&
          gamePre.clientHeight > 0 &&
          gamePre.scrollHeight > gamePre.clientHeight &&
          gamePre.detailTouchAction.includes('pan-y') &&
          gamePre.listTouchAction.includes('pan-y') &&
          gamePre.dragPoint !== null,
        `Mobile ${w}x${h} #game-level-detail pre-scroll check failed: ` + JSON.stringify(gamePre)
      );

      await cdp.send('Input.synthesizeScrollGesture', {
        x: gamePre.dragPoint.x,
        y: gamePre.dragPoint.y,
        yDistance: -240,
        gestureSourceType: 'touch',
        speed: 800,
      });
      await sleep(160);
      const gameAfterTouch = await cdp.evalJs(`(() => {
        const detail = document.getElementById('game-level-detail');
        return {
          view: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
          scrollTop: detail ? detail.scrollTop : 0,
        };
      })()`);
      assert(
        gameAfterTouch.view === 'game' && gameAfterTouch.scrollTop > 80,
        `Mobile ${w}x${h} #game-level-detail touch scroll failed: ` + JSON.stringify(gameAfterTouch)
      );
    }
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: false });
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await sleep(80);
    console.log('[e2e] 8. Mobile 4-tab bottom navigation + touch vertical scroll (#vfs-tree with visible .vfs-footer & #game-level-detail) + 0 horizontal overflow @ 390x844 & 375x667 PASS');

    // =========================================================================
    // 9. Desktop Draggable Width Resizers (#splitter-left & #splitter-right),
    //    localStorage Persistence, Double-Click Reset, Bounds Clamping, Collapse Hide,
    //    Mobile Hide + @use(forward) & ComputeSchedule Awareness
    // =========================================================================
    const readPaneRects = async () =>
      await cdp.evalJs(`(() => {
        const sl = document.getElementById('splitter-left');
        const sr = document.getElementById('splitter-right');
        const sb = document.getElementById('vfs-sidebar');
        const ed = document.getElementById('editor-stage');
        const rp = document.getElementById('right-pane');
        return {
          slDisplay: sl ? window.getComputedStyle(sl).display : 'none',
          srDisplay: sr ? window.getComputedStyle(sr).display : 'none',
          slCursor: sl ? window.getComputedStyle(sl).cursor : '',
          srCursor: sr ? window.getComputedStyle(sr).cursor : '',
          slRole: sl?.getAttribute('role') || '',
          srRole: sr?.getAttribute('role') || '',
          slOrient: sl?.getAttribute('aria-orientation') || '',
          srOrient: sr?.getAttribute('aria-orientation') || '',
          slWidth: sl ? Math.round(sl.getBoundingClientRect().width) : 0,
          srWidth: sr ? Math.round(sr.getBoundingClientRect().width) : 0,
          leftW: sb ? Math.round(sb.getBoundingClientRect().width) : 0,
          editorW: ed ? Math.round(ed.getBoundingClientRect().width) : 0,
          rightW: rp ? Math.round(rp.getBoundingClientRect().width) : 0,
          stored: localStorage.getItem('llmoo_studio_pane_widths_v1'),
        };
      })()`);

    // 9a. Desktop (1440x900) splitter visibility & attributes
    const initRects = await readPaneRects();
    assert(
      initRects.slDisplay !== 'none' &&
        initRects.srDisplay !== 'none' &&
        initRects.slWidth >= 6 &&
        initRects.slWidth <= 8 &&
        initRects.srWidth >= 6 &&
        initRects.srWidth <= 8 &&
        initRects.slCursor === 'col-resize' &&
        initRects.srCursor === 'col-resize' &&
        initRects.slRole === 'separator' &&
        initRects.srRole === 'separator' &&
        initRects.slOrient === 'vertical' &&
        initRects.srOrient === 'vertical' &&
        initRects.leftW >= 220 &&
        initRects.rightW >= 280 &&
        initRects.editorW >= 300,
      'Desktop initial splitters/pane rects invalid: ' + JSON.stringify(initRects)
    );
    const defaultLeftW = initRects.leftW;
    const defaultRightW = initRects.rightW;

    // 9b. Drag #splitter-left: widen, narrow, over-drag right (editor >= 300), over-drag left (sidebar >= 220)
    await dragElementByX('#splitter-left', 90);
    const afterLeftWiden = await readPaneRects();
    assert(
      afterLeftWiden.leftW >= defaultLeftW + 70 && afterLeftWiden.editorW >= 300,
      `#splitter-left widen failed (start=${defaultLeftW}): ` + JSON.stringify(afterLeftWiden)
    );

    await dragElementByX('#splitter-left', -60);
    const afterLeftNarrow = await readPaneRects();
    assert(
      afterLeftNarrow.leftW <= afterLeftWiden.leftW - 45 && afterLeftNarrow.leftW >= 220,
      `#splitter-left narrow failed: ` + JSON.stringify({ before: afterLeftWiden.leftW, after: afterLeftNarrow })
    );

    await dragElementByX('#splitter-left', 900);
    const afterLeftMaxClamp = await readPaneRects();
    assert(
      afterLeftMaxClamp.editorW >= 300 && afterLeftMaxClamp.leftW > defaultLeftW,
      '#splitter-left max clamp violated #editor-stage >= 300px: ' + JSON.stringify(afterLeftMaxClamp)
    );

    await dragElementByX('#splitter-left', -900);
    const afterLeftMinClamp = await readPaneRects();
    assert(
      afterLeftMinClamp.leftW >= 220 && afterLeftMinClamp.leftW <= 222 && afterLeftMinClamp.editorW >= 300,
      '#splitter-left min clamp violated #vfs-sidebar >= 220px: ' + JSON.stringify(afterLeftMinClamp)
    );

    // Drag to ~360px and verify localStorage persistence across Page.reload!
    await dragElementByX('#splitter-left', 140);
    const beforeReloadLeft = await readPaneRects();
    assert(
      beforeReloadLeft.leftW >= 345 &&
        beforeReloadLeft.leftW <= 375 &&
        Boolean(beforeReloadLeft.stored) &&
        JSON.parse(beforeReloadLeft.stored).left === beforeReloadLeft.leftW,
      'Expected ~360px persisted in llmoo_studio_pane_widths_v1: ' + JSON.stringify(beforeReloadLeft)
    );

    await cdp.send('Page.reload', { ignoreCache: false });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't0Painted after splitter reload');
    await cdp.evalJs('window.__llmooStudio.readyPromise');
    await sleep(60);
    const afterReloadLeft = await readPaneRects();
    assert(
      Math.abs(afterReloadLeft.leftW - beforeReloadLeft.leftW) <= 2 && afterReloadLeft.editorW >= 300,
      `Left sidebar width did not persist across reload (expected ${beforeReloadLeft.leftW}): ` + JSON.stringify(afterReloadLeft)
    );

    // Double-click #splitter-left resets to default width
    await dblClickElement('#splitter-left');
    const afterLeftDblReset = await readPaneRects();
    assert(
      Math.abs(afterLeftDblReset.leftW - defaultLeftW) <= 2,
      `Double-click #splitter-left did not reset to default (${defaultLeftW}): ` + JSON.stringify(afterLeftDblReset)
    );

    // 9c. Drag #splitter-right: moving left widens #right-pane, moving right narrows, respects bounds, double-click resets!
    await dragElementByX('#splitter-right', -110);
    const afterRightWiden = await readPaneRects();
    assert(
      afterRightWiden.rightW >= defaultRightW + 90 && afterRightWiden.editorW >= 300,
      `#splitter-right drag-left widen failed (start=${defaultRightW}): ` + JSON.stringify(afterRightWiden)
    );

    await dragElementByX('#splitter-right', 180);
    const afterRightNarrow = await readPaneRects();
    assert(
      afterRightNarrow.rightW <= afterRightWiden.rightW - 150 && afterRightNarrow.rightW >= 280,
      '#splitter-right drag-right narrow failed: ' + JSON.stringify({ before: afterRightWiden.rightW, after: afterRightNarrow })
    );

    await dragElementByX('#splitter-right', -950);
    const afterRightMaxClamp = await readPaneRects();
    assert(
      afterRightMaxClamp.editorW >= 300 && afterRightMaxClamp.rightW > defaultRightW,
      '#splitter-right max clamp violated #editor-stage >= 300px: ' + JSON.stringify(afterRightMaxClamp)
    );

    await dragElementByX('#splitter-right', 950);
    const afterRightMinClamp = await readPaneRects();
    assert(
      afterRightMinClamp.rightW >= 280 && afterRightMinClamp.rightW <= 282 && afterRightMinClamp.editorW >= 300,
      '#splitter-right min clamp violated #right-pane >= 280px: ' + JSON.stringify(afterRightMinClamp)
    );

    await dblClickElement('#splitter-right');
    const afterRightDblReset = await readPaneRects();
    assert(
      Math.abs(afterRightDblReset.rightW - defaultRightW) <= 3 && afterRightDblReset.editorW >= 300,
      `Double-click #splitter-right did not reset to default (${defaultRightW}): ` + JSON.stringify(afterRightDblReset)
    );

    // 9d. Collapsing #vfs-sidebar hides #splitter-left cleanly; expanding restores it
    await cdp.evalJs(`document.getElementById('btn-toggle-vfs').click()`);
    await sleep(50);
    const collapsedRects = await readPaneRects();
    assert(
      collapsedRects.slDisplay === 'none' &&
        collapsedRects.srDisplay !== 'none' &&
        collapsedRects.leftW === 0 &&
        collapsedRects.editorW >= 300,
      'Collapsing left sidebar must hide #splitter-left: ' + JSON.stringify(collapsedRects)
    );
    await cdp.evalJs(`document.getElementById('btn-toggle-vfs').click()`);
    await sleep(50);
    const uncollapsedRects = await readPaneRects();
    assert(
      uncollapsedRects.slDisplay !== 'none' && uncollapsedRects.leftW >= 220 && uncollapsedRects.editorW >= 300,
      'Expanding left sidebar must restore #splitter-left: ' + JSON.stringify(uncollapsedRects)
    );

    // 9e. Dynamic re-clamping on window.resize + Mobile 390x844 hides BOTH splitters with 0 overflow even after custom desktop widths!
    await dragElementByX('#splitter-left', 120);
    await dragElementByX('#splitter-right', -120);
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 960,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await sleep(80);
    const narrowDesktopRects = await readPaneRects();
    assert(
      narrowDesktopRects.leftW >= 220 && narrowDesktopRects.rightW >= 280 && narrowDesktopRects.editorW >= 300,
      'window.resize 960x900 re-clamping failed: ' + JSON.stringify(narrowDesktopRects)
    );

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(80);
    const mobileAfterDrag = await cdp.evalJs(`({
      slDisplay: window.getComputedStyle(document.getElementById('splitter-left')).display,
      srDisplay: window.getComputedStyle(document.getElementById('splitter-right')).display,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    })`);
    assert(
      mobileAfterDrag.slDisplay === 'none' &&
        mobileAfterDrag.srDisplay === 'none' &&
        mobileAfterDrag.scrollWidth <= mobileAfterDrag.innerWidth,
      'Mobile 390x844 after custom desktop drag must hide splitters with 0 overflow: ' + JSON.stringify(mobileAfterDrag)
    );

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await sleep(80);
    await cdp.evalJs(`window.__llmooStudio.resetPaneWidth()`);
    console.log('[e2e] 9a-9e. Desktop splitters (#splitter-left & #splitter-right), drag bounds, reload persistence, dblclick reset, collapse hide, resize clamp & mobile hide PASS');

    // 9f. Web Studio Awareness of @use(forward) & ComputeSchedule
    await cdp.evalJs(`
      window.__llmooStudio.setSidebarTab('vfs');
      window.__llmooStudio.openFile('arch/qwen3.oom');
    `);
    await sleep(80);
    const useForwardSample = `@use(forward)

fn forward(a: Arch, x: f32[B, 16]) -> f32[B, 4] {
    return x >> linear(a.w1, a.b1) >> relu() >> linear(a.w2, a.b2);
}

@optimize(forward)
fn tune_local(s: ComputeSchedule, a: Arch) {
    s.kv_precision("f16");
    s.fuse_projections(true);
}
`;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(useForwardSample)})`);
    await sleep(120);
    const useFwdSnap = await cdp.evalJs(`(() => {
      const info = window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3.oom');
      const vfsRow = document.querySelector('#vfs-tree [data-path="arch/qwen3.oom"]');
      const vfsMissingBadge = vfsRow ? vfsRow.querySelector('[data-oom-model-status="missing"]') : null;
      const hubFormat = document.getElementById('arch-hub-format')?.textContent?.trim() || '';
      const hubStatusBtn = document.querySelector('#arch-hub-links [data-oom-model-status]');
      const hubStatus = hubStatusBtn?.getAttribute('data-oom-model-status') || '';
      const hubDownloadBtn = document.querySelector('#arch-hub-links [data-hub-download-oom]');
      const lines = Array.from(document.querySelectorAll('.cm6-editor-host .cm-line'));
      let computeScheduleSpanClass = '';
      let archTypeSpanClass = '';
      for (const ln of lines) {
        for (const sp of ln.querySelectorAll('span')) {
          const txt = sp.textContent?.trim();
          if (txt === 'ComputeSchedule') computeScheduleSpanClass = sp.className || '';
          if (txt === 'Arch') archTypeSpanClass = sp.className || '';
        }
      }
      return {
        info: { useFromForward: info.useFromForward, usePath: info.usePath, status: info.status },
        hasVfsMissingBadge: Boolean(vfsMissingBadge),
        hubFormat,
        hubStatus,
        hasHubDownloadBtn: Boolean(hubDownloadBtn),
        computeScheduleSpanClass,
        archTypeSpanClass,
      };
    })()`);
    assert(
      useFwdSnap.info.useFromForward === true &&
        useFwdSnap.info.usePath === '' &&
        useFwdSnap.info.status === 'forward' &&
        !useFwdSnap.hasVfsMissingBadge &&
        useFwdSnap.hubFormat.includes('@use(forward)') &&
        !useFwdSnap.hubFormat.includes('@use("forward")') &&
        !useFwdSnap.hubFormat.includes('@use("")') &&
        useFwdSnap.hubStatus === 'forward' &&
        !useFwdSnap.hasHubDownloadBtn &&
        Boolean(useFwdSnap.computeScheduleSpanClass) &&
        useFwdSnap.computeScheduleSpanClass === useFwdSnap.archTypeSpanClass,
      '@use(forward) & ComputeSchedule Web Studio check failed: ' + JSON.stringify(useFwdSnap)
    );
    // Restore arch/qwen3.oom back to original cleanly
    await cdp.evalJs(`document.getElementById('btn-arch-restore').click()`);
    await sleep(100);
    const restoredQwenStatus = await cdp.evalJs(`window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3.oom').status`);
    assert(restoredQwenStatus === 'missing', 'Restoring arch/qwen3.oom should restore missing status, got: ' + restoredQwenStatus);
    console.log('[e2e] 9f. Web Studio @use(forward) (no missing-model badge, clean #arch-hub-bar) & ComputeSchedule syntax highlighting PASS');

    // 9g. Fixed ARCH_MODEL_HUB URLs (qwen_vision mmproj, muse_glimmer local-only, multi-GB File.slice guard, llama SmolLM2 preset)
    //     + Larger Multimodal Download Presets & Secondary Confirmation Modal on whisper.oom, codec_tts.oom, outetts.oom, image_gen.oom
    const catalogAudit = await cdp.evalJs(`(() => {
      const qv = window.__llmooStudio.getExecutableOomModelInfo('arch/qwen_vision.oom');
      const mg = window.__llmooStudio.getExecutableOomModelInfo('arch/muse_glimmer.oom');
      const q35 = window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3_5.oom');
      const g4 = window.__llmooStudio.getExecutableOomModelInfo('arch/gemma4.oom');
      const ds = window.__llmooStudio.getExecutableOomModelInfo('arch/deepseek_mla.oom');
      const ll = window.__llmooStudio.getExecutableOomModelInfo('arch/llama.oom');
      const ot = window.__llmooStudio.getExecutableOomModelInfo('arch/outetts.oom');
      return {
        qvUrl: qv.downloadUrl,
        qvName: qv.displayName,
        qvSize: qv.approxSize,
        mgUrl: mg.downloadUrl,
        mgName: mg.displayName,
        mgHint: mg.localHint,
        q35Url: q35.downloadUrl,
        q35Hint: q35.localHint,
        g4Url: g4.downloadUrl,
        g4Hint: g4.localHint,
        dsUrl: ds.downloadUrl,
        dsHint: ds.localHint,
        llamaPresetUrls: (ll.downloadPresets || []).map((p) => p.downloadUrl),
        outettsUsePath: ot.usePath,
        outettsPresetIds: (ot.downloadPresets || []).map((p) => p.id),
      };
    })()`);
    assert(
      catalogAudit.qvUrl === 'https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf' &&
        catalogAudit.qvName.includes('Vision Encoder') &&
        catalogAudit.qvSize === '~685 MB' &&
        catalogAudit.mgUrl === null &&
        catalogAudit.mgName.includes('Muse-Glimmer') &&
        Boolean(catalogAudit.mgHint) &&
        catalogAudit.q35Url === null &&
        Boolean(catalogAudit.q35Hint) &&
        catalogAudit.g4Url === null &&
        Boolean(catalogAudit.g4Hint) &&
        catalogAudit.dsUrl === null &&
        Boolean(catalogAudit.dsHint) &&
        catalogAudit.llamaPresetUrls.some((u) => u.includes('Llama-3.2-1B-Instruct-Q4_K_M.gguf')) &&
        catalogAudit.llamaPresetUrls.some((u) => u.includes('smollm2-135m-instruct-q8_0.gguf')) &&
        catalogAudit.outettsUsePath === 'models/outetts/outetts.gguf' &&
        catalogAudit.outettsPresetIds.includes('outetts-0.2-500m') &&
        catalogAudit.outettsPresetIds.includes('llama-outetts-1.0-1b'),
      'ARCH_MODEL_HUB URL fixes / multi-GB guard / presets audit failed: ' + JSON.stringify(catalogAudit)
    );

    // Multi-GB guard modal UX on arch/gemma4.oom: hides online download button, shows #model-map-local-hint (File.slice guidance)
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/gemma4.oom"]').click()`);
    await sleep(50);
    const gemma4ModalSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().modelMapModalVisible,
      dlHidden: document.getElementById('btn-modal-start-download')?.classList.contains('hidden'),
      hintVisible: !document.getElementById('model-map-local-hint')?.classList.contains('hidden'),
      hintText: document.getElementById('model-map-local-hint')?.textContent?.trim() || '',
      modelVal: document.getElementById('model-map-model-val')?.textContent?.trim() || '',
    })`);
    assert(
      gemma4ModalSnap.visible &&
        gemma4ModalSnap.dlHidden &&
        gemma4ModalSnap.hintVisible &&
        gemma4ModalSnap.hintText.includes('File.slice') &&
        gemma4ModalSnap.modelVal.includes('2.5 GB'),
      'Multi-GB browser guard modal check on arch/gemma4.oom failed: ' + JSON.stringify(gemma4ModalSnap)
    );
    await cdp.evalJs(`document.getElementById('btn-modal-map-cancel').click()`);

    // qwen_vision.oom secondary confirmation modal displays fixed mmproj GGUF URL
    await cdp.evalJs(`document.querySelector('#vfs-tree [data-oom-path="arch/qwen_vision.oom"]').click()`);
    await sleep(40);
    await cdp.evalJs(`document.getElementById('btn-modal-start-download').click()`);
    await sleep(40);
    const qvConfirm = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
      name: document.getElementById('download-confirm-name')?.textContent?.trim() || '',
      size: document.getElementById('download-confirm-size')?.textContent?.trim() || '',
      url: document.getElementById('download-confirm-url')?.textContent?.trim() || '',
    })`);
    assert(
      qvConfirm.visible &&
        qvConfirm.name.includes('mmproj') &&
        qvConfirm.size === '~685 MB' &&
        qvConfirm.url.includes('mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf'),
      'qwen_vision.oom mmproj download confirm check failed: ' + JSON.stringify(qvConfirm)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);

    // Larger multimodal preset selector + Download Larger Model button (EVEN when tiny demo is Green!) on whisper.oom, codec_tts.oom, image_gen.oom
    // 1) arch/whisper.oom: verify 3 presets + mocked stream download Green -> Blue (%) -> Green + @use sync!
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/whisper.oom')`);
    await sleep(60);
    const whisperHubSnap = await cdp.evalJs(`(() => {
      const st = document.querySelector('#arch-hub-links [data-oom-model-status]')?.getAttribute('data-oom-model-status');
      const sel = document.getElementById('hub-preset-select');
      const btn = document.querySelector('#arch-hub-links [data-hub-download-oom="arch/whisper.oom"]');
      const opts = sel ? Array.from(sel.options).map((o) => ({ value: o.value, text: o.textContent })) : [];
      return { st, opts, btnText: btn?.textContent?.trim() || '' };
    })()`);
    assert(
      whisperHubSnap.st === 'ready' &&
        whisperHubSnap.opts.length === 3 &&
        whisperHubSnap.opts.some((o) => o.value === 'whisper-tiny') &&
        whisperHubSnap.opts.some((o) => o.value === 'whisper-base') &&
        whisperHubSnap.opts.some((o) => o.value === 'whisper-small') &&
        (whisperHubSnap.btnText.includes('下载较大模型') || whisperHubSnap.btnText.includes('Download Larger Model')),
      'arch/whisper.oom larger preset hub UI failed: ' + JSON.stringify(whisperHubSnap)
    );

    await cdp.evalJs(`(() => {
      window.__origFetchForPresetE2E = window.fetch.bind(window);
      window.__releaseWhisperBaseChunk2 = null;
      window.fetch = function(url, opts) {
        if (String(url).includes('openai/whisper-base/resolve/main/model.safetensors')) {
          const c1 = new Uint8Array([0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7b, 0x7d, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20]);
          const c2 = new Uint8Array(16);
          const stream = new ReadableStream({
            start(controller) {
              controller.enqueue(c1);
              window.__releaseWhisperBaseChunk2 = () => { controller.enqueue(c2); controller.close(); };
            }
          });
          return Promise.resolve(new Response(stream, {
            status: 200,
            headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': '32' },
          }));
        }
        return window.__origFetchForPresetE2E(url, opts);
      };
      const sel = document.getElementById('hub-preset-select');
      sel.value = 'whisper-base';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#arch-hub-links [data-hub-download-oom="arch/whisper.oom"]').click();
    })()`);
    await sleep(50);
    const whisperConfirmSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
      name: document.getElementById('download-confirm-name')?.textContent?.trim() || '',
      vpath: document.getElementById('download-confirm-vpath')?.textContent?.trim() || '',
      size: document.getElementById('download-confirm-size')?.textContent?.trim() || '',
      url: document.getElementById('download-confirm-url')?.textContent?.trim() || '',
    })`);
    assert(
      whisperConfirmSnap.visible &&
        whisperConfirmSnap.name.includes('Whisper-Base') &&
        whisperConfirmSnap.vpath === 'models/levels/whisper_base.safetensors' &&
        whisperConfirmSnap.size === '~290 MB' &&
        whisperConfirmSnap.url === 'https://huggingface.co/openai/whisper-base/resolve/main/model.safetensors',
      'whisper.oom larger preset secondary confirm failed: ' + JSON.stringify(whisperConfirmSnap)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-ok').click()`);
    await waitForCondition(
      cdp,
      `document.querySelector('#vfs-tree [data-oom-path="arch/whisper.oom"]')?.getAttribute('data-oom-model-status') === 'downloading' && Boolean(window.__releaseWhisperBaseChunk2)`,
      5000,
      'whisper.oom transitions Green -> Blue downloading'
    );
    await cdp.evalJs(`window.__releaseWhisperBaseChunk2()`);
    await waitForCondition(
      cdp,
      `document.querySelector('#vfs-tree [data-oom-path="arch/whisper.oom"]')?.getAttribute('data-oom-model-status') === 'ready' && window.__llmooStudio.getState().fileList.includes('models/levels/whisper_base.safetensors')`,
      5000,
      'whisper.oom completes larger preset download -> Green ready'
    );
    const whisperAfterDl = await cdp.evalJs(`(async () => {
      window.fetch = window.__origFetchForPresetE2E;
      const src = window.__llmooStudio.getEditorSource();
      await window.__llmooStudio.tryDeleteFile('models/levels/whisper_base.safetensors');
      document.getElementById('btn-arch-restore').click();
      return { hasSyncedUse: src.includes('@use("models/levels/whisper_base.safetensors")') };
    })()`);
    assert(whisperAfterDl.hasSyncedUse, 'whisper.oom did not sync @use to downloaded larger preset path');
    await sleep(80);

    // 2) arch/codec_tts.oom: verify OuteTTS larger presets + secondary confirm modal
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/codec_tts.oom')`);
    await sleep(60);
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('hub-preset-select');
      sel.value = 'llama-outetts-1.0-1b';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#arch-hub-links [data-hub-download-oom="arch/codec_tts.oom"]').click();
    })()`);
    await sleep(50);
    const ttsConfirmSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
      name: document.getElementById('download-confirm-name')?.textContent?.trim() || '',
      size: document.getElementById('download-confirm-size')?.textContent?.trim() || '',
      url: document.getElementById('download-confirm-url')?.textContent?.trim() || '',
    })`);
    assert(
      ttsConfirmSnap.visible &&
        ttsConfirmSnap.name.includes('Llama-OuteTTS-1.0-1B') &&
        ttsConfirmSnap.size === '~808 MB' &&
        ttsConfirmSnap.url === 'https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B-GGUF/resolve/main/Llama-OuteTTS-1.0-1B-Q4_K_M.gguf',
      'codec_tts.oom larger OuteTTS preset secondary confirm failed: ' + JSON.stringify(ttsConfirmSnap)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);

    // 3) arch/image_gen.oom: verify NVIDIA Sana-600M DiT larger preset + secondary confirm modal
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/image_gen.oom')`);
    await sleep(60);
    await cdp.evalJs(`document.querySelector('#arch-hub-links [data-hub-download-oom="arch/image_gen.oom"]').click()`);
    await sleep(50);
    const ditConfirmSnap = await cdp.evalJs(`({
      visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
      name: document.getElementById('download-confirm-name')?.textContent?.trim() || '',
      size: document.getElementById('download-confirm-size')?.textContent?.trim() || '',
      url: document.getElementById('download-confirm-url')?.textContent?.trim() || '',
    })`);
    assert(
      ditConfirmSnap.visible &&
        ditConfirmSnap.name.includes('Sana-600M-512px') &&
        ditConfirmSnap.size === '~1.18 GB' &&
        ditConfirmSnap.url === 'https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers/resolve/main/transformer/diffusion_pytorch_model.safetensors',
      'image_gen.oom Sana-600M larger preset secondary confirm failed: ' + JSON.stringify(ditConfirmSnap)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);
    console.log('[e2e] 9g. Fixed qwen_vision mmproj + multi-GB File.slice guard + larger multimodal download presets (whisper/codec_tts/outetts/image_gen) + secondary confirmation PASS');

    // =========================================================================
    // 9h. Dual-Choice Download Mode on BOTH Desktop & Mobile (Android UA):
    //     1) #download-confirm-modal shows BOTH #btn-download-confirm-local & #btn-download-confirm-ok
    //        with explicit memory-only notice (ZH + EN) and 0 horizontal overflow @ 1440x900, 390x844, 375x667
    //     2) #btn-download-confirm-local -> <a download> (0 fetch / 0 VFS) -> Step-2 File.slice map + @use sync (Desktop + Android)
    //     3) #btn-download-confirm-ok ("下载到网页 (仅内存)") works on Android UA too, shows ephemeral toast,
    //        turns status Green (ready), and disappears after Page.reload!
    // =========================================================================
    const localInputAccept = await cdp.evalJs(`(() => {
      const inp = document.getElementById('local-map-file-input');
      return { exists: Boolean(inp), hasAccept: Boolean(inp && inp.hasAttribute('accept')) };
    })()`);
    assert(
      localInputAccept.exists && !localInputAccept.hasAccept,
      '#local-map-file-input must NOT have a restrictive accept attribute: ' + JSON.stringify(localInputAccept)
    );

    // 9h-1. Desktop (1440x900): Challenge hf-guide-card has BOTH Download & Select Local buttons;
    //       #download-confirm-modal shows BOTH modes + explicit memory-only warning in ZH & EN!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv7', false)`);
    await sleep(50);
    const desktopGuideBtns = await cdp.evalJs(`({
      dlText: document.querySelector('#game-level-detail [data-guide-download-idx="0"]')?.textContent?.trim() || '',
      localText: document.querySelector('#game-level-detail [data-guide-select-local-idx="0"]')?.textContent?.trim() || '',
    })`);
    assert(
      desktopGuideBtns.dlText.includes('下载模型') && desktopGuideBtns.localText.includes('选择本地模型'),
      'Desktop Challenge hf-guide-card must show BOTH Download & Select Local buttons: ' + JSON.stringify(desktopGuideBtns)
    );

    await cdp.evalJs(`window.__llmooStudio.openFile('arch/qwen3.oom')`);
    await sleep(60);
    await cdp.evalJs(`document.querySelector('#arch-hub-links [data-hub-download-oom="arch/qwen3.oom"]').click()`);
    await sleep(50);
    const desktopDualZh = await cdp.evalJs(`(() => {
      const localBtn = document.getElementById('btn-download-confirm-local');
      const webBtn = document.getElementById('btn-download-confirm-ok');
      const note = document.getElementById('download-confirm-note')?.textContent || '';
      return {
        visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
        localVisible: Boolean(localBtn && !localBtn.classList.contains('hidden')),
        webVisible: Boolean(webBtn && !webBtn.classList.contains('hidden')),
        localText: localBtn?.textContent?.trim() || '',
        webText: webBtn?.textContent?.trim() || '',
        note,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    })()`);
    assert(
      desktopDualZh.visible &&
        desktopDualZh.localVisible &&
        desktopDualZh.webVisible &&
        desktopDualZh.localText.includes('下载到本地') &&
        desktopDualZh.webText.includes('下载到网页') &&
        desktopDualZh.note.includes('只存在于内存中') &&
        desktopDualZh.note.includes('不占用本地硬盘') &&
        desktopDualZh.note.includes('刷新页面后就会消失') &&
        desktopDualZh.scrollWidth <= desktopDualZh.innerWidth,
      'Desktop ZH dual-choice #download-confirm-modal failed: ' + JSON.stringify(desktopDualZh)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);

    // Check EN copy on #download-confirm-modal via live #btn-lang-toggle, then restore ZH
    await cdp.evalJs(`document.getElementById('btn-lang-toggle').click()`);
    await sleep(60);
    await cdp.evalJs(`document.querySelector('#arch-hub-links [data-hub-download-oom="arch/qwen3.oom"]').click()`);
    await sleep(50);
    const desktopDualEn = await cdp.evalJs(`({
      localText: document.getElementById('btn-download-confirm-local')?.textContent?.trim() || '',
      webText: document.getElementById('btn-download-confirm-ok')?.textContent?.trim() || '',
      note: document.getElementById('download-confirm-note')?.textContent || '',
    })`);
    assert(
      desktopDualEn.localText.includes('Download to Local') &&
        desktopDualEn.webText.includes('Download to Web') &&
        desktopDualEn.note.includes('Exists only in browser memory') &&
        desktopDualEn.note.includes('zero local disk space') &&
        desktopDualEn.note.includes('disappear when you refresh'),
      'Desktop EN dual-choice #download-confirm-modal failed: ' + JSON.stringify(desktopDualEn)
    );
    await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click(); document.getElementById('btn-lang-toggle').click();`);
    await sleep(60);

    // 9h-2. Desktop: #btn-download-confirm-local -> <a download> (0 fetch / 0 VFS) -> Step-2 map + preset @use sync!
    await cdp.evalJs(`(() => {
      window.__origFetchForDualE2E = window.fetch.bind(window);
      window.__origShowOpenFilePickerForDualE2E = window.showOpenFilePicker;
      window.__dualFetchCalls = 0;
      window.__dualLocalDlEvents = [];
      window.fetch = function(url, opts) {
        if (String(url).includes('huggingface.co')) window.__dualFetchCalls++;
        return window.__origFetchForDualE2E(url, opts);
      };
      window.__llmooLocalDownloadInterceptor = function(payload) {
        window.__dualLocalDlEvents.push(payload);
      };
    })()`);

    await cdp.evalJs(`window.__llmooStudio.openFile('arch/whisper.oom')`);
    await sleep(60);
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('hub-preset-select');
      sel.value = 'whisper-base';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#arch-hub-links [data-hub-download-oom="arch/whisper.oom"]').click();
    })()`);
    await sleep(50);
    await cdp.evalJs(`document.getElementById('btn-download-confirm-local').click()`);
    await sleep(60);
    const desktopLocalAfterClick = await cdp.evalJs(`({
      events: window.__dualLocalDlEvents,
      fetchCalls: window.__dualFetchCalls,
      vfsEntry: window.__llmooStudio.getFileEntry('models/levels/whisper_base.safetensors'),
      activeDownloads: window.__llmooStudio.getState().activeDownloads,
      lastLocalDl: window.__llmooStudio.getState().lastLocalBrowserDownload,
      step2ModalVisible: window.__llmooStudio.getState().modelMapModalVisible,
      step2DirVisible: !document.getElementById('btn-modal-map-dir')?.classList.contains('hidden'),
      step2FileVisible: !document.getElementById('btn-modal-map-file')?.classList.contains('hidden'),
      step2UsePath: document.getElementById('model-map-use-path')?.textContent?.trim() || '',
      step2Status: document.getElementById('model-map-local-status')?.textContent?.trim() || '',
    })`);
    assert(
      desktopLocalAfterClick.events.length === 1 &&
        desktopLocalAfterClick.events[0].url === 'https://huggingface.co/openai/whisper-base/resolve/main/model.safetensors' &&
        desktopLocalAfterClick.events[0].fileName === 'whisper_base.safetensors' &&
        desktopLocalAfterClick.events[0].anchor?.download === 'whisper_base.safetensors' &&
        desktopLocalAfterClick.events[0].anchor?.dataLocalDl === '1' &&
        desktopLocalAfterClick.fetchCalls === 0 &&
        desktopLocalAfterClick.vfsEntry === null &&
        desktopLocalAfterClick.activeDownloads.length === 0 &&
        desktopLocalAfterClick.lastLocalDl?.fileName === 'whisper_base.safetensors' &&
        desktopLocalAfterClick.step2ModalVisible &&
        desktopLocalAfterClick.step2DirVisible &&
        desktopLocalAfterClick.step2FileVisible &&
        desktopLocalAfterClick.step2UsePath === 'models/levels/whisper_base.safetensors' &&
        desktopLocalAfterClick.step2Status.includes('whisper_base.safetensors'),
      'Desktop #btn-download-confirm-local handoff failed: ' + JSON.stringify(desktopLocalAfterClick)
    );

    await cdp.evalJs(`(() => {
      window.showOpenFilePicker = undefined;
      document.getElementById('btn-modal-map-file').click();
      const inp = document.getElementById('local-map-file-input');
      const dt = new DataTransfer();
      dt.items.add(new File(
        [new Uint8Array([0x08, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20])],
        'model.safetensors',
        { type: 'application/octet-stream' }
      ));
      inp.files = dt.files;
      inp.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getEditorSource().includes('@use("models/levels/whisper_base.safetensors")') && window.__llmooStudio.getExecutableOomModelInfo('arch/whisper.oom').status === 'ready'`,
      5000,
      'Desktop Step-2 local map syncs @use on arch/whisper.oom'
    );
    const desktopLocalAfterMap = await cdp.evalJs(`(async () => {
      window.showOpenFilePicker = window.__origShowOpenFilePickerForDualE2E;
      const entry = window.__llmooStudio.getFileEntry('models/levels/whisper_base.safetensors');
      const hasSyncedUse = window.__llmooStudio.getEditorSource().includes('@use("models/levels/whisper_base.safetensors")');
      await window.__llmooStudio.tryDeleteFile('models/levels/whisper_base.safetensors');
      document.getElementById('btn-arch-restore').click();
      return { entry, hasSyncedUse };
    })()`);
    assert(
      desktopLocalAfterMap.entry &&
        desktopLocalAfterMap.entry.isLocalMapped === true &&
        desktopLocalAfterMap.entry.byteLength === 0 &&
        desktopLocalAfterMap.hasSyncedUse,
      'Desktop Step-2 zero-upload File.slice map + @use sync failed: ' + JSON.stringify(desktopLocalAfterMap)
    );
    await sleep(60);

    // 9h-3. Mobile / Android UA (390x844 & 375x667): BOTH #btn-download-confirm-local AND #btn-download-confirm-ok work!
    const androidUa =
      'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36';
    await cdp.send('Emulation.setUserAgentOverride', { userAgent: androidUa });

    for (const [w, h] of [[390, 844], [375, 667]]) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: w,
        height: h,
        deviceScaleFactor: 2,
        mobile: true,
      });
      await cdp.evalJs(`window.__llmooStudio.openFile('arch/qwen3.oom'); window.__llmooStudio.setMobileTab('code');`);
      await sleep(60);
      await cdp.evalJs(`document.querySelector('#arch-hub-links [data-hub-download-oom="arch/qwen3.oom"]').click()`);
      await sleep(50);
      const mobDualSnap = await cdp.evalJs(`(() => {
        const dlg = document.querySelector('#download-confirm-modal .modal-dialog');
        const localBtn = document.getElementById('btn-download-confirm-local');
        const webBtn = document.getElementById('btn-download-confirm-ok');
        const rDlg = dlg?.getBoundingClientRect();
        const rLocal = localBtn?.getBoundingClientRect();
        const rWeb = webBtn?.getBoundingClientRect();
        return {
          visible: window.__llmooStudio.getState().downloadConfirmModalVisible,
          localText: localBtn?.textContent?.trim() || '',
          webText: webBtn?.textContent?.trim() || '',
          note: document.getElementById('download-confirm-note')?.textContent || '',
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          dlgRightOk: Boolean(rDlg && rDlg.left >= 0 && rDlg.right <= window.innerWidth + 1),
          btnsInsideDlg: Boolean(rDlg && rLocal && rWeb && rLocal.right <= rDlg.right + 1 && rWeb.right <= rDlg.right + 1),
        };
      })()`);
      assert(
        mobDualSnap.visible &&
          mobDualSnap.localText.includes('下载到本地') &&
          mobDualSnap.webText.includes('下载到网页') &&
          mobDualSnap.note.includes('只存在于内存中') &&
          mobDualSnap.note.includes('不占用本地硬盘') &&
          mobDualSnap.note.includes('刷新页面后就会消失') &&
          mobDualSnap.scrollWidth <= mobDualSnap.innerWidth &&
          mobDualSnap.dlgRightOk &&
          mobDualSnap.btnsInsideDlg,
        `Android ${w}x${h} dual-choice #download-confirm-modal failed: ` + JSON.stringify(mobDualSnap)
      );
      if (SHOT_DIR && w === 390 && h === 844) {
        await cdp.evalJs(`(() => { const tc = document.getElementById('toast-container'); if (tc) tc.innerHTML = ''; })()`);
        await sleep(30);
        await cdp.screenshot(path.join(SHOT_DIR, 'shot_v8_dual_download_modal.png'));
      }
      await cdp.evalJs(`document.getElementById('btn-download-confirm-cancel').click()`);
      await sleep(40);
    }

    // Android Mode 1 (#btn-download-confirm-local) on 390x844 -> <a download> + Step-2 zero-upload local map + @use sync
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await cdp.evalJs(`(() => {
      window.__dualLocalDlEvents = [];
      window.__dualFetchCalls = 0;
      window.__llmooStudio.openFile('arch/whisper.oom');
      window.__llmooStudio.setMobileTab('code');
    })()`);
    await sleep(60);
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('hub-preset-select');
      sel.value = 'whisper-base';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      document.querySelector('#arch-hub-links [data-hub-download-oom="arch/whisper.oom"]').click();
    })()`);
    await sleep(50);
    await cdp.evalJs(`document.getElementById('btn-download-confirm-local').click()`);
    await sleep(60);
    const androidLocalRes = await cdp.evalJs(`({
      events: window.__dualLocalDlEvents,
      fetchCalls: window.__dualFetchCalls,
      vfsEntry: window.__llmooStudio.getFileEntry('models/levels/whisper_base.safetensors'),
      step2ModalVisible: window.__llmooStudio.getState().modelMapModalVisible,
      step2DirHidden: document.getElementById('btn-modal-map-dir')?.classList.contains('hidden'),
      step2FileVisible: !document.getElementById('btn-modal-map-file')?.classList.contains('hidden'),
    })`);
    assert(
      androidLocalRes.events.length === 1 &&
        androidLocalRes.events[0].fileName === 'whisper_base.safetensors' &&
        androidLocalRes.fetchCalls === 0 &&
        androidLocalRes.vfsEntry === null &&
        androidLocalRes.step2ModalVisible &&
        androidLocalRes.step2DirHidden &&
        androidLocalRes.step2FileVisible,
      'Android Mode 1 (#btn-download-confirm-local) handoff failed: ' + JSON.stringify(androidLocalRes)
    );
    await cdp.evalJs(`(() => {
      document.getElementById('btn-modal-map-file').click();
      const inp = document.getElementById('local-map-file-input');
      const dt = new DataTransfer();
      dt.items.add(new File(
        [new Uint8Array([0x08, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20])],
        'model.safetensors',
        { type: 'application/octet-stream' }
      ));
      inp.files = dt.files;
      inp.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getEditorSource().includes('@use("models/levels/whisper_base.safetensors")')`,
      5000,
      'Android Mode 1 local map syncs @use on arch/whisper.oom'
    );
    await cdp.evalJs(`(async () => {
      await window.__llmooStudio.tryDeleteFile('models/levels/whisper_base.safetensors');
      document.getElementById('btn-arch-restore').click();
    })()`);
    await sleep(60);

    // Android Mode 2 (#btn-download-confirm-ok -> "🌐 下载到网页 (仅内存)"):
    // Works on Android UA, saves to in-memory VFS, shows ephemeral memory-only toast, turns Green (ready),
    // and DISAPPEARS after Page.reload!
    await cdp.evalJs(`(() => {
      window.__androidWebFetchCalls = 0;
      window.fetch = function(url, opts) {
        if (String(url).includes('Qwen3-0.6B-Q8_0.gguf')) {
          window.__androidWebFetchCalls++;
          const ggufBytes = new Uint8Array([
            0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
          ]);
          return Promise.resolve(new Response(ggufBytes, {
            status: 200,
            headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': '32' },
          }));
        }
        return window.__origFetchForDualE2E(url, opts);
      };
      const tc = document.getElementById('toast-container');
      if (tc) tc.innerHTML = '';
      window.__llmooStudio.openFile('arch/qwen3.oom');
      window.__llmooStudio.setMobileTab('code');
    })()`);
    await sleep(60);
    await cdp.evalJs(`document.querySelector('#arch-hub-links [data-hub-download-oom="arch/qwen3.oom"]').click()`);
    await sleep(50);
    await cdp.evalJs(`document.getElementById('btn-download-confirm-ok').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3.oom').status === 'ready'`,
      5000,
      'Android Mode 2 web-memory download completes and turns arch/qwen3.oom green ready'
    );
    const androidWebDlSnap = await cdp.evalJs(`({
      fetchCalls: window.__androidWebFetchCalls,
      entry: window.__llmooStudio.getFileEntry('models/qwen3/qwen3.gguf'),
      status: window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3.oom').status,
      toastText: document.getElementById('toast-container')?.textContent || '',
    })`);
    assert(
      androidWebDlSnap.fetchCalls === 1 &&
        androidWebDlSnap.entry &&
        androidWebDlSnap.entry.isLocalMapped === false &&
        androidWebDlSnap.entry.byteLength === 32 &&
        androidWebDlSnap.status === 'ready' &&
        androidWebDlSnap.toastText.includes('只存在于内存中') &&
        androidWebDlSnap.toastText.includes('刷新页面后将消失'),
      'Android Mode 2 (#btn-download-confirm-ok web-memory download) failed: ' + JSON.stringify(androidWebDlSnap)
    );

    // Reload page -> verify in-memory web download disappears cleanly!
    await cdp.send('Page.reload', { ignoreCache: false });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't0Painted after web-memory reload check');
    await cdp.evalJs('window.__llmooStudio.readyPromise');
    await sleep(60);
    const afterReloadEphemeral = await cdp.evalJs(`({
      entry: window.__llmooStudio.getFileEntry('models/qwen3/qwen3.gguf'),
      status: window.__llmooStudio.getExecutableOomModelInfo('arch/qwen3.oom').status,
    })`);
    assert(
      afterReloadEphemeral.entry === null && afterReloadEphemeral.status === 'missing',
      'Web-memory downloaded model must disappear after page reload: ' + JSON.stringify(afterReloadEphemeral)
    );

    // Restore desktop UA & viewport cleanly
    await cdp.send('Emulation.setUserAgentOverride', { userAgent: '' });
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await sleep(60);
    console.log('[e2e] 9h. Dual-choice download modal (Local + Web Memory w/ ephemeral warning, 0 overflow @ 1440/390/375) + Desktop & Android local download + Android web-memory download & reload disappearance PASS');

    // =========================================================================
    // 9i. One-Click 「⚙ 编译加载」 + Zero False E056 on Untouched arch/*.oom + E056 on Mutated fn arch
    //     + Stale v2 localStorage Arch Snapshot Expiry + Resilient Fetch Retry & Non-Fatal Binary Preload
    //     + HF Mirror Fallback + Desktop 1440x900 Screenshot of Simplified Run Bar + Export Modal
    // =========================================================================
    await cdp.evalJs('window.__llmooStudio.assetsSyncPromise()');

    // 9i-1. One-click `#btn-compile` (`编译加载`) on @use weight models (`arch/llama2c.oom`, `arch/whisper.oom`)
    //       AND trainable script (`arch/mnist_mlp.oom`) compiles & loads `state.activeModel` in ONE click!
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('vfs'); window.__llmooStudio.openFile('arch/llama2c.oom');`);
    await sleep(60);
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activeModel?.arch === 'llama2c' && window.__llmooStudio.getState().activeModel?.modelPath === 'models/llama2c/stories260K.bin'`,
      15000,
      'one-click compile+load arch/llama2c.oom'
    );
    const compileLoadLlama = await cdp.evalJs(`({
      activePath: window.__llmooStudio.getState().activePath,
      activeModel: window.__llmooStudio.getState().activeModel,
      irTextLen: (document.getElementById('output-ir')?.textContent || '').length,
      useConflictVisible: window.__llmooStudio.getState().useConflictVisible,
    })`);
    assert(
      compileLoadLlama.activePath === 'arch/llama2c.oom' &&
        compileLoadLlama.activeModel.arch === 'llama2c' &&
        compileLoadLlama.irTextLen > 100 &&
        !compileLoadLlama.useConflictVisible,
      'One-click compile+load on arch/llama2c.oom failed: ' + JSON.stringify(compileLoadLlama)
    );

    await cdp.evalJs(`window.__llmooStudio.openFile('arch/whisper.oom');`);
    await sleep(60);
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activeModel?.arch === 'whisper' && window.__llmooStudio.getState().activeModel?.modelPath === 'models/levels/tiny_whisper.safetensors'`,
      15000,
      'one-click compile+load arch/whisper.oom'
    );

    await cdp.evalJs(`window.__llmooStudio.openFile('arch/mnist_mlp.oom');`);
    await sleep(60);
    await cdp.evalJs(`document.getElementById('btn-compile').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().activeModel?.arch === 'mnist_mlp'`,
      15000,
      'one-click compile+load arch/mnist_mlp.oom'
    );

    // Open `#export-model-modal` on 1440x900 desktop & capture verification screenshot when LLMOO_SHOT_DIR is set!
    await cdp.evalJs(`document.getElementById('btn-export').click()`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().exportModelModalVisible === true`, 5000, 'export modal visible for screenshot');
    await sleep(120);
    const runbarModalShotCheck = await cdp.evalJs(`(() => {
      const modal = document.getElementById('export-model-modal');
      return {
        presetGone: document.getElementById('preset-select') === null,
        loadPresetGone: document.getElementById('btn-load-preset') === null,
        saveFmtInRunBar: Boolean(document.querySelector('#run-bar #save-format-select')),
        runBtns: Array.from(document.querySelectorAll('#run-bar .run-controls button')).map((b) => ({ id: b.id, txt: b.textContent.trim() })),
        modalSelectIds: modal ? Array.from(modal.querySelectorAll('select')).map((s) => s.id) : [],
        modalArch: document.getElementById('export-modal-arch')?.textContent?.trim() || '',
      };
    })()`);
    assert(
      runbarModalShotCheck.presetGone &&
        runbarModalShotCheck.loadPresetGone &&
        !runbarModalShotCheck.saveFmtInRunBar &&
        runbarModalShotCheck.runBtns.length === 3 &&
        runbarModalShotCheck.runBtns[0].txt.includes('编译加载') &&
        JSON.stringify(runbarModalShotCheck.modalSelectIds) === JSON.stringify(['save-format-select']) &&
        runbarModalShotCheck.modalArch.includes('mnist_mlp'),
      'Simplified run bar + export modal check failed: ' + JSON.stringify(runbarModalShotCheck)
    );
    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_v9_runbar_export_modal.png'));
    }
    await cdp.evalJs(`document.getElementById('btn-export-modal-cancel').click()`);
    await waitForCondition(cdp, `!window.__llmooStudio.getState().exportModelModalVisible`, 3000, 'export modal closed via cancel');

    // 9i-2. Untouched built-in `arch/llama2c.oom` pointing to a DIFFERENT-SIZED @use model (2 layers, dim=32):
    //       auto-syncs fn arch with 0 false E056 AND loads in one click; while manually mutated fn arch STILL triggers E056 + Apply Latest!
    const archVariantSyncRes = await cdp.evalJs(`(async () => {
      // Build a real, valid 2-layer tiny llama2.c binary (dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=64, seq_len=32)
      const dim = 32, hidden = 64, nLayers = 2, nHeads = 4, nKvHeads = 2, vocab = 64, seqLen = 32;
      const headSize = dim / nHeads;
      const kvDim = nKvHeads * headSize;
      const nFloats =
        vocab * dim +
        nLayers * dim +
        nLayers * dim * dim +
        nLayers * dim * kvDim +
        nLayers * dim * kvDim +
        nLayers * dim * dim +
        nLayers * dim +
        nLayers * dim * hidden +
        nLayers * hidden * dim +
        nLayers * dim * hidden +
        dim +
        (seqLen * headSize) / 2 +
        (seqLen * headSize) / 2;
      const buf = new ArrayBuffer(28 + nFloats * 4);
      const dv = new DataView(buf);
      dv.setInt32(0, dim, true);
      dv.setInt32(4, hidden, true);
      dv.setInt32(8, nLayers, true);
      dv.setInt32(12, nHeads, true);
      dv.setInt32(16, nKvHeads, true);
      dv.setInt32(20, vocab, true);
      dv.setInt32(24, seqLen, true);
      const f32 = new Float32Array(buf, 28);
      for (let i = 0; i < f32.length; i++) f32[i] = ((i % 17) - 8) * 0.005;
      const miniBytes = new Uint8Array(buf);
      const miniFile = new File([miniBytes], 'mini2layer.bin', { type: 'application/octet-stream' });

      // Open built-in arch/llama2c.oom (restore original first to ensure untouched fn arch!)
      window.__llmooStudio.openFile('arch/llama2c.oom');
      await window.__llmooStudio.restoreActiveArchOriginal();
      await window.__llmooStudio.mapLocalFile(miniFile, 'models/llama2c/mini2layer.bin');
      const origSrc = window.__llmooStudio.getEditorSource();
      // Point @use to the 2-layer model while leaving fn arch untouched (still n_layer=5 from ORIGINAL_ARCH_CONTENT)
      const switchedUseSrc = origSrc.replace('@use("models/llama2c/stories260K.bin")', '@use("models/llama2c/mini2layer.bin")');
      window.__llmooStudio.setEditorSource(switchedUseSrc);

      const compAuto = await window.__llmooStudio.compileCurrent();
      const afterAutoSrc = window.__llmooStudio.getEditorSource();
      const afterAutoModel = window.__llmooStudio.getState().activeModel;
      const autoConflictVis = window.__llmooStudio.getState().useConflictVisible;

      // Now MANUALLY mutate fn arch away from ORIGINAL_ARCH_CONTENT (n_layer=2 -> n_layer=77) -> MUST trigger E056!
      const mutatedSrc = afterAutoSrc.replace('cfg.int("n_layer", 2)', 'cfg.int("n_layer", 77)');
      window.__llmooStudio.setEditorSource(mutatedSrc);
      const compMut = await window.__llmooStudio.compileCurrent();
      const mutConflictVis = window.__llmooStudio.getState().useConflictVisible;

      // Click #btn-apply-use-conflict -> resolves E056 AND loads the 2-layer model in one click!
      document.getElementById('btn-apply-use-conflict').click();
      return {
        compAutoOk: Boolean(compAuto && compAuto.ok),
        autoConflictVis,
        afterAutoHasNLayer2: afterAutoSrc.includes('cfg.int("n_layer", 2)') && afterAutoSrc.includes('cfg.int("n_embd", 32)'),
        afterAutoModelPath: afterAutoModel ? afterAutoModel.modelPath : '',
        compMutOk: Boolean(compMut && compMut.ok),
        compMutStatus: compMut && compMut.use_sync ? compMut.use_sync.status : '',
        mutConflictVis,
      };
    })()`);
    assert(
      archVariantSyncRes.compAutoOk &&
        !archVariantSyncRes.autoConflictVis &&
        archVariantSyncRes.afterAutoHasNLayer2 &&
        archVariantSyncRes.afterAutoModelPath === 'models/llama2c/mini2layer.bin' &&
        !archVariantSyncRes.compMutOk &&
        archVariantSyncRes.compMutStatus === 'conflict' &&
        archVariantSyncRes.mutConflictVis,
      'Untouched arch auto-sync vs mutated fn arch E056 guard failed: ' + JSON.stringify(archVariantSyncRes)
    );
    await waitForCondition(
      cdp,
      `!window.__llmooStudio.getState().useConflictVisible && window.__llmooStudio.getState().lastCompileResult?.ok === true && window.__llmooStudio.getState().activeModel?.modelPath === 'models/llama2c/mini2layer.bin'`,
      10000,
      'btn-apply-use-conflict resolves E056 and loads mini2layer.bin'
    );
    await cdp.evalJs(`(async () => {
      await window.__llmooStudio.tryDeleteFile('models/llama2c/mini2layer.bin');
      await window.__llmooStudio.restoreActiveArchOriginal();
    })()`);

    // 9i-3. Resilient fetch retry (`fetchAssetGuarded` retries transient network errors) +
    //       Non-fatal optional binary preload failure + lazy on-demand recovery + HF mirror fallback!
    const resilientNetRes = await cdp.evalJs(`(async () => {
      const origFetch = window.fetch;
      let retryCalls = 0;
      const seenCaches = [];
      try {
        window.fetch = function(url, opts) {
          if (String(url).includes('lv1_linear_blobs.csv')) {
            retryCalls++;
            seenCaches.push(opts && opts.cache);
            if (retryCalls <= 2) {
              return Promise.reject(new TypeError('network error'));
            }
          }
          return origFetch.call(this, url, opts);
        };
        const fetched = await window.__llmooStudio.fetchAssetGuarded('./assets/levels/lv1_linear_blobs.csv', false);

        // Now simulate an optional binary asset failing all 3 attempts during syncAllVfsAssetsToWorker
        await window.__llmooStudio.tryDeleteFile('data/levels/hello_sample.wav');
        let wavFailCalls = 0;
        window.fetch = function(url, opts) {
          if (String(url).includes('hello_sample.wav')) {
            wavFailCalls++;
            return Promise.reject(new TypeError('Failed to fetch'));
          }
          return origFetch.call(this, url, opts);
        };
        const syncRes = await window.__llmooStudio.syncAllVfsAssetsToWorker(false, { skipTextSync: true });
        const badgeAfterFail = document.getElementById('wgpu-badge-text')?.textContent || '';
        const failedListBefore = window.__llmooStudio.getState().failedPreloadAssets;

        // Restore fetch -> ensureVfsAssetLoaded lazily recovers the deferred asset!
        window.fetch = origFetch;
        const recovered = await window.__llmooStudio.ensureVfsAssetLoaded('data/levels/hello_sample.wav');
        const failedListAfter = window.__llmooStudio.getState().failedPreloadAssets;

        // Verify startModelDownload retries https://huggingface.co/... via https://hf-mirror.com/... on network error!
        const dlUrls = [];
        window.fetch = function(url, opts) {
          const s = String(url);
          if (s.startsWith('https://huggingface.co/')) {
            dlUrls.push(s);
            return Promise.reject(new TypeError('network error'));
          }
          if (s.startsWith('https://hf-mirror.com/')) {
            dlUrls.push(s);
            const ggufBytes = new Uint8Array([
              0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00,
              0, 0, 0, 0, 0, 0, 0, 0,
              0, 0, 0, 0, 0, 0, 0, 0,
              0, 0, 0, 0, 0, 0, 0, 0,
            ]);
            return Promise.resolve(new Response(ggufBytes, {
              status: 200,
              headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': '32' },
            }));
          }
          return origFetch.call(this, url, opts);
        };
        const mirrorRes = await window.__llmooStudio.startModelDownload({
          oomPath: 'arch/qwen3.oom',
          usePath: 'models/qwen3/qwen3_mirror_test.gguf',
          displayName: 'Qwen3 Mirror Test',
          approxSize: '32 B',
          downloadUrl: 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf',
          syncUseOnComplete: false,
        });
        await window.__llmooStudio.tryDeleteFile('models/qwen3/qwen3_mirror_test.gguf');

        return {
          retryCalls,
          seenCaches,
          csvLen: fetched && fetched.text ? fetched.text.length : 0,
          wavFailCalls,
          syncOk: Boolean(syncRes && syncRes.ok),
          badgeHasFatalInitErr: badgeAfterFail.includes('初始化失败'),
          failedListBefore,
          recovered,
          failedListAfter,
          dlUrls,
          mirrorOk: Boolean(mirrorRes && mirrorRes.ok && mirrorRes.size === 32),
        };
      } finally {
        window.fetch = origFetch;
      }
    })()`);
    assert(
      resilientNetRes.retryCalls === 3 &&
        resilientNetRes.seenCaches[0] === 'default' &&
        resilientNetRes.csvLen > 50 &&
        resilientNetRes.wavFailCalls === 3 &&
        resilientNetRes.syncOk &&
        !resilientNetRes.badgeHasFatalInitErr &&
        resilientNetRes.failedListBefore.includes('data/levels/hello_sample.wav') &&
        resilientNetRes.recovered === true &&
        !resilientNetRes.failedListAfter.includes('data/levels/hello_sample.wav') &&
        resilientNetRes.dlUrls.length === 2 &&
        resilientNetRes.dlUrls[0].startsWith('https://huggingface.co/') &&
        resilientNetRes.dlUrls[1].startsWith('https://hf-mirror.com/') &&
        resilientNetRes.mirrorOk,
      'Resilient retry / non-fatal preload / HF mirror fallback failed: ' + JSON.stringify(resilientNetRes)
    );

    // 9i-4. Stale v2 localStorage arch snapshot expiration (`llmoo_studio_arch_code_v2:` with mismatched origHash)
    await cdp.evalJs(`(() => {
      localStorage.setItem(
        'llmoo_studio_arch_code_v2:arch/qwen3.oom',
        JSON.stringify({ origHash: 'stale:0', text: '// STALE_PRE_FIX_SNAPSHOT' })
      );
    })()`);
    await cdp.send('Page.reload', { ignoreCache: false });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't0Painted after stale snapshot reload');
    await cdp.evalJs('window.__llmooStudio.readyPromise');
    await cdp.evalJs('window.__llmooStudio.assetsSyncPromise()');
    const staleExpiryRes = await cdp.evalJs(`(() => {
      window.__llmooStudio.openFile('arch/qwen3.oom');
      return {
        src: window.__llmooStudio.getEditorSource(),
        storedRaw: localStorage.getItem('llmoo_studio_arch_code_v2:arch/qwen3.oom'),
      };
    })()`);
    assert(
      !staleExpiryRes.src.includes('STALE_PRE_FIX_SNAPSHOT') &&
        staleExpiryRes.src.includes('@arch("qwen3")') &&
        staleExpiryRes.storedRaw === null,
      'Stale v2 localStorage arch snapshot did not auto-expire: ' + JSON.stringify({
        hasStale: staleExpiryRes.src.includes('STALE_PRE_FIX_SNAPSHOT'),
        storedRaw: staleExpiryRes.storedRaw,
      })
    );
    console.log('[e2e] 9i. One-click 「⚙ 编译加载」 + Zero False E056 Auto-Sync / Mutated E056 Guard + Resilient Retry / Non-Fatal Preload / HF Mirror Fallback + Stale v2 Snapshot Expiry PASS');

    // =========================================================================
    // 9j. Live Token-by-Token Streaming, Mid-Stream Stop (⏹ 停止), n_ctx=1024,
    //     & Optional Real Gemma3 Chrome WebGPU Streaming Check
    // =========================================================================
    const load9jRes = await cdp.evalJs(`(async () => {
      window.__llmooStudio.setLanguage('zh', { persist: false, updateUrl: false });
      window.__llmooStudio.setSidebarTab('vfs');
      window.__llmooStudio.openFile('arch/llama2c.oom');
      await window.__llmooStudio.restoreActiveArchOriginal();
      const compRes = await window.__llmooStudio.compileCurrent();
      return {
        activePath: window.__llmooStudio.getState().activePath,
        compOk: Boolean(compRes && compRes.ok),
        loadedModel: Boolean(compRes && compRes.loaded_model),
        compErr: compRes && (compRes.human_error || compRes.error || compRes.load_result?.error || ''),
        activeModel: window.__llmooStudio.getState().activeModel,
        outText: document.getElementById('output-text')?.textContent?.slice(0, 300) || '',
      };
    })()`);
    assert(
      load9jRes.compOk &&
        load9jRes.activeModel?.arch === 'llama2c' &&
        load9jRes.activeModel?.modelPath === 'models/llama2c/stories260K.bin',
      'llama2c compile+load failed before 9j live streaming test: ' + JSON.stringify(load9jRes)
    );

    // 9j-1. Live token-by-token streaming on llama2c (maxTokens=32)
    const streamRes = await cdp.evalJs(`(async () => {
      const promptInput = document.getElementById('prompt-input');
      const maxTokInput = document.getElementById('prompt-max-tokens');
      const tempInput = document.getElementById('prompt-temp');
      const outEl = document.getElementById('output-text');
      const btnEl = document.getElementById('btn-compute');
      const maxAttr = maxTokInput ? maxTokInput.getAttribute('max') : '';

      promptInput.value = 'Once upon a time';
      maxTokInput.value = '32';
      tempInput.value = '0.0';

      const snapshots = [];
      let computeDone = false;
      let sawStoppingBtn = false;
      let sawLiveProgress = false;
      let lastLen = 0;

      const obs = new MutationObserver(() => {
        if (computeDone) return;
        const txt = outEl.textContent || '';
        if (txt.includes('Generation Stats')) return;
        const len = txt.length;
        if (len > lastLen) {
          lastLen = len;
          const bTxt = btnEl ? btnEl.textContent.trim() : '';
          const phase = document.getElementById('activity-phase')?.textContent || '';
          const isGen = Boolean(window.__llmooStudio.getState().isGenerating);
          if (isGen && btnEl && !btnEl.disabled && btnEl.classList.contains('is-stopping') && bTxt.includes('停止')) {
            sawStoppingBtn = true;
          }
          if (/生成中:\\s*\\d+\\s*tokens/.test(phase)) {
            sawLiveProgress = true;
          }
          snapshots.push({ len, text: txt, phase, isGen });
        }
      });
      obs.observe(outEl, { childList: true, characterData: true, subtree: true });

      const res = await window.__llmooStudio.computeCurrent();
      computeDone = true;
      obs.disconnect();

      const finalText = outEl.textContent || '';
      const lastSnap = snapshots.length > 0 ? snapshots[snapshots.length - 1].text : '';
      let monotonicPrefix = snapshots.length >= 2;
      for (let i = 1; i < snapshots.length; i++) {
        if (!snapshots[i].text.startsWith(snapshots[i - 1].text) || snapshots[i].len <= snapshots[i - 1].len) {
          monotonicPrefix = false;
          break;
        }
      }

      return {
        maxAttr,
        ok: Boolean(res && res.ok),
        aborted: Boolean(res && res.aborted),
        completionTokens: res ? res.completion_tokens : 0,
        fullText: res ? res.full_text : '',
        prefillMs: res ? res.prefill_ms : 0,
        decodeMs: res ? res.decode_ms : 0,
        snapshotCount: snapshots.length,
        monotonicPrefix,
        sawStoppingBtn,
        sawLiveProgress,
        firstSnapStartsWithPrompt: snapshots.length > 0 && snapshots[0].text.startsWith('Once upon a time'),
        lastSnapMatchesFullText: lastSnap === (res ? res.full_text : ''),
        finalStartsWithStreamed: Boolean(lastSnap) && finalText.startsWith(lastSnap),
        finalHasStatsFooter: finalText.slice(lastSnap.length).includes('Generation Stats'),
        afterIsGenerating: Boolean(window.__llmooStudio.getState().isGenerating),
        afterBtnStopping: Boolean(btnEl && btnEl.classList.contains('is-stopping')),
        afterBtnDisabled: Boolean(btnEl && btnEl.disabled),
        afterBtnText: btnEl ? btnEl.textContent.trim() : '',
      };
    })()`);
    assert(
      streamRes.maxAttr === '1024' &&
        streamRes.ok &&
        !streamRes.aborted &&
        streamRes.snapshotCount >= 5 &&
        streamRes.monotonicPrefix &&
        streamRes.sawStoppingBtn &&
        streamRes.sawLiveProgress &&
        streamRes.firstSnapStartsWithPrompt &&
        streamRes.lastSnapMatchesFullText &&
        streamRes.finalStartsWithStreamed &&
        streamRes.finalHasStatsFooter &&
        !streamRes.afterIsGenerating &&
        !streamRes.afterBtnStopping &&
        !streamRes.afterBtnDisabled &&
        streamRes.afterBtnText.includes('计算'),
      'Live token-by-token streaming on llama2c failed: ' + JSON.stringify(streamRes)
    );

    if (SHOT_DIR) {
      await cdp.evalJs(`(() => { const tc = document.getElementById('toast-container'); if (tc) tc.innerHTML = ''; })()`);
      await sleep(60);
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_v9_live_streaming.png'));
    }

    // 9j-2. Mid-stream Stop (⏹ 停止): 128-token generation aborted immediately after >= 3 chunks
    const stopRes = await cdp.evalJs(`(async () => {
      const promptInput = document.getElementById('prompt-input');
      const maxTokInput = document.getElementById('prompt-max-tokens');
      const tempInput = document.getElementById('prompt-temp');
      const outEl = document.getElementById('output-text');
      const btnEl = document.getElementById('btn-compute');

      const stopPrompt = 'Once upon a time in a big green forest';
      promptInput.value = stopPrompt;
      maxTokInput.value = '128';
      tempInput.value = '0.0';

      const growthChunks = [];
      let computeDone = false;
      let stopClicked = false;
      let stopBtnSawStopLabel = false;
      let stopBtnWasEnabled = false;
      let stopSawIsGenerating = false;
      let lastLen = stopPrompt.length;

      const obs = new MutationObserver(() => {
        if (computeDone) return;
        const txt = outEl.textContent || '';
        if (txt.includes('Generation Stats')) return;
        if (txt.length > lastLen) {
          lastLen = txt.length;
          growthChunks.push(txt.length);
          if (!stopClicked && growthChunks.length >= 3) {
            stopClicked = true;
            stopBtnSawStopLabel = Boolean(btnEl && btnEl.textContent.includes('停止') && btnEl.classList.contains('is-stopping'));
            stopBtnWasEnabled = Boolean(btnEl && !btnEl.disabled);
            stopSawIsGenerating = Boolean(window.__llmooStudio.getState().isGenerating);
            btnEl.click();
          }
        }
      });
      obs.observe(outEl, { childList: true, characterData: true, subtree: true });

      const res = await window.__llmooStudio.computeCurrent();
      computeDone = true;
      obs.disconnect();

      const finalText = outEl.textContent || '';
      const afterIsGenerating = Boolean(window.__llmooStudio.getState().isGenerating);
      const afterBtnStopping = Boolean(btnEl && btnEl.classList.contains('is-stopping'));
      const afterBtnDisabled = Boolean(btnEl && btnEl.disabled);
      const afterBtnText = btnEl ? btnEl.textContent.trim() : '';

      // Follow-up short generation proves worker + KV cache recovered cleanly after mid-stream abort
      maxTokInput.value = '8';
      const followUp = await window.__llmooStudio.computeCurrent();

      return {
        ok: Boolean(res && res.ok),
        aborted: Boolean(res && res.aborted),
        finishReason: res ? res.finish_reason : '',
        completionTokens: res ? res.completion_tokens : 0,
        completionLen: res && res.completion ? res.completion.length : 0,
        stopClicked,
        growthChunkCount: growthChunks.length,
        stopBtnSawStopLabel,
        stopBtnWasEnabled,
        stopSawIsGenerating,
        partialPreserved: Boolean(res && res.full_text && finalText.startsWith(res.full_text) && res.full_text.length > stopPrompt.length),
        afterIsGenerating,
        afterBtnStopping,
        afterBtnDisabled,
        afterBtnText,
        followUpOk: Boolean(followUp && followUp.ok && !followUp.aborted && followUp.completion_tokens >= 1),
      };
    })()`);
    assert(
      stopRes.ok &&
        stopRes.aborted &&
        stopRes.stopClicked &&
        stopRes.growthChunkCount >= 3 &&
        stopRes.stopBtnSawStopLabel &&
        stopRes.stopBtnWasEnabled &&
        stopRes.stopSawIsGenerating &&
        stopRes.completionTokens >= 3 &&
        stopRes.completionTokens < 128 &&
        stopRes.partialPreserved &&
        !stopRes.afterIsGenerating &&
        !stopRes.afterBtnStopping &&
        !stopRes.afterBtnDisabled &&
        stopRes.afterBtnText.includes('计算') &&
        stopRes.followUpOk,
      'Mid-stream Stop (⏹ 停止) failed: ' + JSON.stringify(stopRes)
    );
    console.log(
      `[e2e] 9j. Live token-by-token streaming (${streamRes.snapshotCount} progressive chunks, ` +
      `prefill=${streamRes.prefillMs.toFixed(1)}ms, decode=${streamRes.decodeMs.toFixed(1)}ms) + ` +
      `Mid-stream Stop (stopped cleanly at ${stopRes.completionTokens}/128 tokens) + n_ctx=1024 PASS`
    );

    // 9j-3. Optional Real Gemma3 Chrome WebGPU Streaming Check
    const GEMMA3_PATH = '/Users/suremoon/Downloads/gemma-3-1b-it-Q4_K_M.gguf';
    if (process.env.LLMOO_TEST_GEMMA3 === '1' && fs.existsSync(GEMMA3_PATH)) {
      console.log(`[e2e] 9j-3. Running Real Gemma3 Chrome WebGPU check (${GEMMA3_PATH})...`);
      await cdp.send('DOM.enable');
      await cdp.evalJs(`(() => {
        window.__llmooStudio.openFile('arch/gemma3.oom');
        let inp = document.getElementById('__e2e_gemma3_file');
        if (!inp) {
          inp = document.createElement('input');
          inp.id = '__e2e_gemma3_file';
          inp.type = 'file';
          inp.style.display = 'none';
          document.body.appendChild(inp);
        }
      })()`);
      const { root } = await cdp.send('DOM.getDocument', { depth: 2 });
      const { nodeId } = await cdp.send('DOM.querySelector', {
        nodeId: root.nodeId,
        selector: '#__e2e_gemma3_file',
      });
      assert(nodeId > 0, 'Failed to locate #__e2e_gemma3_file node');
      await cdp.send('DOM.setFileInputFiles', { nodeId, files: [GEMMA3_PATH] });
      await sleep(80);

      const gemmaLoadRes = await cdp.evalJs(`(async () => {
        const inp = document.getElementById('__e2e_gemma3_file');
        const file = inp && inp.files && inp.files[0];
        if (!file) return { ok: false, error: 'Missing attached Gemma3 File object' };
        await window.__llmooStudio.mapLocalFile(file, 'models/gemma3/gemma3.gguf');
        const compRes = await window.__llmooStudio.compileCurrent();
        return {
          ok: Boolean(compRes && compRes.ok && window.__llmooStudio.getState().activeModel?.arch === 'gemma3'),
          activeModel: window.__llmooStudio.getState().activeModel,
          error: compRes && compRes.error ? compRes.error : '',
        };
      })()`);
      assert(gemmaLoadRes.ok, 'Failed to map/load Gemma3 GGUF in Chrome WebGPU: ' + JSON.stringify(gemmaLoadRes));

      const gemmaStreamRes = await cdp.evalJs(`(async () => {
        const promptInput = document.getElementById('prompt-input');
        const maxTokInput = document.getElementById('prompt-max-tokens');
        const tempInput = document.getElementById('prompt-temp');
        const outEl = document.getElementById('output-text');

        promptInput.value = '天空为什么是蓝色的';
        maxTokInput.value = '64';
        tempInput.value = '0.0';

        const snapshots = [];
        let computeDone = false;
        let lastLen = 0;
        const obs = new MutationObserver(() => {
          if (computeDone) return;
          const txt = outEl.textContent || '';
          if (txt.includes('Generation Stats')) return;
          if (txt.length > lastLen) {
            lastLen = txt.length;
            snapshots.push({ len: txt.length, text: txt });
          }
        });
        obs.observe(outEl, { childList: true, characterData: true, subtree: true });

        const res = await window.__llmooStudio.computeCurrent();
        computeDone = true;
        obs.disconnect();

        const comp = (res && res.completion) || '';
        const decodeTps = res && res.decode_ms > 0 ? (res.completion_tokens * 1000) / res.decode_ms : 0;
        const hasCoherentZh = /蓝色|散射|太阳/.test(comp);
        const hasReplacement = comp.includes('\\uFFFD');
        const hasGibberishScript = /[\\u0400-\\u04FF\\u0600-\\u06FF\\u0900-\\u097F\\u0E00-\\u0E7F\\uAC00-\\uD7AF]/.test(comp);

        return {
          ok: Boolean(res && res.ok),
          snapshotCount: snapshots.length,
          promptTokens: res ? res.prompt_tokens : 0,
          completionTokens: res ? res.completion_tokens : 0,
          prefillMs: res ? res.prefill_ms : 0,
          decodeMs: res ? res.decode_ms : 0,
          decodeTps,
          hasCoherentZh,
          hasReplacement,
          hasGibberishScript,
          completionPreview: comp.slice(0, 160),
        };
      })()`);
      console.log(
        `[e2e] 9j-3. Real Gemma3 Chrome WebGPU: snapshots=${gemmaStreamRes.snapshotCount}, ` +
        `prefill_ms=${gemmaStreamRes.prefillMs.toFixed(1)}ms, decode_ms=${gemmaStreamRes.decodeMs.toFixed(1)}ms, ` +
        `decode=${gemmaStreamRes.decodeTps.toFixed(2)} tok/s, output="${gemmaStreamRes.completionPreview.replace(/\n/g, '\\n')}"`
      );
      assert(
        gemmaStreamRes.ok &&
          gemmaStreamRes.snapshotCount >= 5 &&
          gemmaStreamRes.hasCoherentZh &&
          !gemmaStreamRes.hasReplacement &&
          !gemmaStreamRes.hasGibberishScript,
        'Real Gemma3 Chrome WebGPU check failed: ' + JSON.stringify(gemmaStreamRes)
      );
      if (SHOT_DIR) {
        await cdp.evalJs(`(() => { const tc = document.getElementById('toast-container'); if (tc) tc.innerHTML = ''; })()`);
        await sleep(60);
        await cdp.screenshot(path.join(SHOT_DIR, 'shot_v9_gemma3_live_streaming.png'));
      }
    }

    // =========================================================================
    // 9k. Code Page 「⚙ 编译加载」 Button (#btn-code-compile), Immediate Jump to Run Page,
    //     Gray Disabled + Spinning Circle (.is-compile-loading + .compile-spinner),
    //     Post-Compile 「准备加载权重...」 Animated 3 Dots (.animated-dots i) on Mobile & Desktop
    // =========================================================================
    // 9k-1. Mobile viewport (390x844 & 375x667) starting on data-mobile-view="code"
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await cdp.evalJs(`(() => {
      window.__llmooStudio.setLanguage('zh', { persist: false, updateUrl: false });
      window.__llmooStudio.openFile('arch/llama2c.oom');
      window.__llmooStudio.setMobileTab('code');
      const tc = document.getElementById('toast-container');
      if (tc) tc.innerHTML = '';
    })()`);
    await sleep(100);

    const mobileCodePre = await cdp.evalJs(`(() => {
      const btn = document.getElementById('btn-code-compile');
      const header = document.querySelector('#left-pane > header.pane-header.left-header');
      const r = btn ? btn.getBoundingClientRect() : null;
      const hr = header ? header.getBoundingClientRect() : null;
      return {
        view: document.getElementById('studio-shell')?.getAttribute('data-mobile-view'),
        exists: Boolean(btn),
        inRightGroup: Boolean(document.querySelector('#left-pane > header.pane-header.left-header > .header-right-group #btn-code-compile')),
        text: btn ? btn.textContent.trim() : '',
        disabled: btn ? btn.disabled : true,
        hasBusyClass: btn ? btn.classList.contains('is-compile-loading') : true,
        rect: r ? { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height } : null,
        headerRect: hr ? { left: hr.left, right: hr.right, height: hr.height } : null,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    })()`);
    assert(
      mobileCodePre.view === 'code' &&
        mobileCodePre.exists &&
        mobileCodePre.inRightGroup &&
        mobileCodePre.text.includes('编译加载') &&
        !mobileCodePre.disabled &&
        !mobileCodePre.hasBusyClass &&
        mobileCodePre.rect &&
        mobileCodePre.rect.width >= 55 &&
        mobileCodePre.rect.height >= 22 &&
        mobileCodePre.rect.left >= 0 &&
        mobileCodePre.rect.right <= mobileCodePre.innerWidth + 0.5 &&
        mobileCodePre.scrollWidth <= mobileCodePre.innerWidth,
      'Mobile 390x844 Code page #btn-code-compile layout failed: ' + JSON.stringify(mobileCodePre)
    );

    if (SHOT_DIR) {
      await sleep(60);
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_v10_mobile_code_compile_btn.png'));
    }

    // Verify 375x667 mobile Code header also has zero horizontal overflow & unclipped #btn-code-compile
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 375,
      height: 667,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(60);
    const mobile375Check = await cdp.evalJs(`(() => {
      const btn = document.getElementById('btn-code-compile');
      const r = btn ? btn.getBoundingClientRect() : null;
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        rect: r ? { left: r.left, right: r.right, width: r.width, height: r.height } : null,
      };
    })()`);
    assert(
      mobile375Check.scrollWidth <= mobile375Check.innerWidth &&
        mobile375Check.rect &&
        mobile375Check.rect.width >= 55 &&
        mobile375Check.rect.right <= mobile375Check.innerWidth + 0.5,
      'Mobile 375x667 Code page #btn-code-compile overflow/clipping detected: ' + JSON.stringify(mobile375Check)
    );

    // Switch back to 390x844 mobile & click #btn-code-compile -> observe REAL compiling -> preparing_weights -> idle transitions!
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(60);

    const mobileCompileLifecycle = await cdp.evalJs(`(async () => {
      const shell = document.getElementById('studio-shell');
      const btnCode = document.getElementById('btn-code-compile');
      const btnRun = document.getElementById('btn-compile');
      const actPhase = document.getElementById('activity-phase');
      const tabRun = document.getElementById('mobile-tab-run');

      function inspectButton(el) {
        if (!el) return null;
        const cs = window.getComputedStyle(el);
        const spinner = el.querySelector('.compile-spinner');
        const spinnerCs = spinner ? window.getComputedStyle(spinner) : null;
        const dots = Array.from(el.querySelectorAll('.animated-dots i'));
        const dotDelays = dots.map((d) => window.getComputedStyle(d).animationDelay);
        const dotNames = dots.map((d) => window.getComputedStyle(d).animationName);
        return {
          disabled: el.disabled,
          busyClass: el.classList.contains('is-compile-loading'),
          phaseAttr: el.dataset.compilePhase || '',
          text: el.textContent.trim(),
          cursor: cs.cursor,
          bgImage: cs.backgroundImage,
          bgColor: cs.backgroundColor,
          hasSpinner: Boolean(spinner),
          spinnerAnim: spinnerCs ? spinnerCs.animationName : '',
          dotCount: dots.length,
          dotChars: dots.map((d) => d.textContent),
          dotDelays,
          dotNames,
        };
      }

      const records = {
        immediateView: null,
        immediateRunTabActive: false,
        sawCompiling: null,
        sawPreparingWeights: null,
        sawActivityPreparing: null,
      };

      function capture() {
        const st = window.__llmooStudio.getState();
        const cInfo = inspectButton(btnCode);
        const rInfo = inspectButton(btnRun);
        const phaseTxt = actPhase ? actPhase.textContent.trim() : '';
        const phaseDots = actPhase ? actPhase.querySelectorAll('.animated-dots i').length : 0;

        if (!records.sawCompiling && st.compilePhase === 'compiling') {
          records.sawCompiling = {
            view: shell?.getAttribute('data-mobile-view'),
            busy: st.compileLoadingBusy,
            codeBtn: cInfo,
            runBtn: rInfo,
          };
        }
        if (!records.sawPreparingWeights && st.compilePhase === 'preparing_weights') {
          records.sawPreparingWeights = {
            view: shell?.getAttribute('data-mobile-view'),
            busy: st.compileLoadingBusy,
            scrollWidth: document.documentElement.scrollWidth,
            innerWidth: window.innerWidth,
            codeBtn: cInfo,
            runBtn: rInfo,
          };
        }
        if (!records.sawActivityPreparing && phaseTxt.includes('准备加载权重') && phaseDots === 3) {
          records.sawActivityPreparing = { phaseTxt, phaseDots };
        }
      }

      const obs = new MutationObserver(capture);
      obs.observe(btnRun, { attributes: true, childList: true, subtree: true });
      obs.observe(btnCode, { attributes: true, childList: true, subtree: true });
      if (actPhase) obs.observe(actPhase, { childList: true, subtree: true, characterData: true });

      btnCode.click();
      records.immediateView = shell?.getAttribute('data-mobile-view');
      records.immediateRunTabActive = Boolean(tabRun && tabRun.classList.contains('active'));
      capture();

      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        capture();
        const st = window.__llmooStudio.getState();
        if (!st.compileLoadingBusy && st.compilePhase === 'idle' && records.sawPreparingWeights) {
          break;
        }
        await new Promise((r) => setTimeout(r, 25));
      }
      obs.disconnect();

      const finalSt = window.__llmooStudio.getState();
      return {
        records,
        finalBusy: finalSt.compileLoadingBusy,
        finalPhase: finalSt.compilePhase,
        finalView: shell?.getAttribute('data-mobile-view'),
        finalActiveModel: finalSt.activeModel,
        finalCodeBtn: inspectButton(btnCode),
        finalRunBtn: inspectButton(btnRun),
      };
    })()`);

    const mComp = mobileCompileLifecycle.records.sawCompiling;
    const mPrep = mobileCompileLifecycle.records.sawPreparingWeights;
    const mAct = mobileCompileLifecycle.records.sawActivityPreparing;
    const isGrayBtn = (b) =>
      Boolean(
        b &&
          b.disabled &&
          b.busyClass &&
          b.cursor === 'not-allowed' &&
          b.hasSpinner &&
          b.spinnerAnim === 'llmoo-spin' &&
          (b.bgImage.includes('75, 85, 99') || b.bgColor.includes('75, 85, 99'))
      );

    assert(
      mobileCompileLifecycle.records.immediateView === 'run' &&
        mobileCompileLifecycle.records.immediateRunTabActive &&
        mComp &&
        mComp.busy &&
        isGrayBtn(mComp.codeBtn) &&
        isGrayBtn(mComp.runBtn) &&
        mComp.codeBtn.text.includes('编译中') &&
        mComp.runBtn.text.includes('编译中'),
      'Mobile #btn-code-compile jump-to-run or compiling state failed: ' + JSON.stringify(mobileCompileLifecycle)
    );
    assert(
      mPrep &&
        mPrep.view === 'run' &&
        mPrep.busy &&
        mPrep.scrollWidth <= mPrep.innerWidth &&
        isGrayBtn(mPrep.codeBtn) &&
        isGrayBtn(mPrep.runBtn) &&
        mPrep.codeBtn.text.includes('准备加载权重') &&
        mPrep.runBtn.text.includes('准备加载权重') &&
        mPrep.codeBtn.dotCount === 3 &&
        mPrep.runBtn.dotCount === 3 &&
        JSON.stringify(mPrep.runBtn.dotChars) === JSON.stringify(['.', '.', '.']) &&
        JSON.stringify(mPrep.runBtn.dotDelays) === JSON.stringify(['0s', '0.22s', '0.44s']) &&
        mPrep.runBtn.dotNames.every((n) => n === 'llmoo-dot-blink') &&
        mAct &&
        mAct.phaseTxt.includes('准备加载权重') &&
        mAct.phaseDots === 3,
      'Mobile preparing_weights gray spinning + animated 3 dots verification failed: ' + JSON.stringify(mobileCompileLifecycle)
    );
    assert(
      !mobileCompileLifecycle.finalBusy &&
        mobileCompileLifecycle.finalPhase === 'idle' &&
        mobileCompileLifecycle.finalActiveModel?.arch === 'llama2c' &&
        !mobileCompileLifecycle.finalCodeBtn.disabled &&
        !mobileCompileLifecycle.finalCodeBtn.busyClass &&
        !mobileCompileLifecycle.finalCodeBtn.hasSpinner &&
        mobileCompileLifecycle.finalCodeBtn.dotCount === 0 &&
        mobileCompileLifecycle.finalCodeBtn.text.includes('编译加载') &&
        !mobileCompileLifecycle.finalRunBtn.disabled &&
        !mobileCompileLifecycle.finalRunBtn.busyClass &&
        !mobileCompileLifecycle.finalRunBtn.hasSpinner &&
        mobileCompileLifecycle.finalRunBtn.dotCount === 0 &&
        mobileCompileLifecycle.finalRunBtn.text.includes('编译加载'),
      'Mobile post-compile button restoration to idle failed: ' + JSON.stringify(mobileCompileLifecycle)
    );

    // Capture Mobile 390x844 Run page screenshot showing gray spinning 「准备加载权重...」 button & activity bar
    if (SHOT_DIR) {
      await cdp.evalJs(`(() => {
        const tc = document.getElementById('toast-container');
        if (tc) tc.innerHTML = '';
        const rp = document.getElementById('right-pane');
        if (rp) rp.scrollTop = 0;
        window.__llmooStudio.setCompileButtonsState('preparing_weights', 'models/llama2c/stories260K.bin');
      })()`);
      await sleep(360);
      await cdp.screenshot(path.join(SHOT_DIR, 'shot_v10_mobile_preparing_weights.png'));
      await cdp.evalJs(`window.__llmooStudio.setCompileButtonsState('idle')`);
      await sleep(40);
    }

    // 9k-2. Desktop viewport (1440x900): both #btn-code-compile & #btn-compile visible simultaneously,
    //       EN lifecycle + live language toggle preservation + error/large-template non-stuck exit paths
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: false });
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await cdp.evalJs(`(() => {
      window.__llmooStudio.setLanguage('en', { persist: false, updateUrl: false });
      window.__llmooStudio.setSidebarTab('vfs');
      window.__llmooStudio.openFile('arch/whisper.oom');
    })()`);
    await sleep(80);

    const desktopLifecycle = await cdp.evalJs(`(async () => {
      const btnCode = document.getElementById('btn-code-compile');
      const btnRun = document.getElementById('btn-compile');
      const actPhase = document.getElementById('activity-phase');
      const cr = btnCode.getBoundingClientRect();
      const rr = btnRun.getBoundingClientRect();

      let sawEnCompiling = false;
      let sawEnPreparing = false;
      let sawEnActivityPrep = false;

      function snap() {
        const st = window.__llmooStudio.getState();
        if (
          st.compilePhase === 'compiling' &&
          btnCode.disabled &&
          btnRun.disabled &&
          btnCode.classList.contains('is-compile-loading') &&
          btnRun.classList.contains('is-compile-loading') &&
          btnCode.querySelector('.compile-spinner') &&
          btnRun.querySelector('.compile-spinner') &&
          btnCode.textContent.includes('Compiling') &&
          btnRun.textContent.includes('Compiling')
        ) {
          sawEnCompiling = true;
        }
        if (
          st.compilePhase === 'preparing_weights' &&
          btnCode.disabled &&
          btnRun.disabled &&
          btnCode.classList.contains('is-compile-loading') &&
          btnRun.classList.contains('is-compile-loading') &&
          btnCode.querySelector('.compile-spinner') &&
          btnRun.querySelector('.compile-spinner') &&
          btnCode.querySelectorAll('.animated-dots i').length === 3 &&
          btnRun.querySelectorAll('.animated-dots i').length === 3 &&
          btnCode.textContent.includes('Preparing weights') &&
          btnRun.textContent.includes('Preparing weights')
        ) {
          sawEnPreparing = true;
        }
        if (
          actPhase &&
          actPhase.textContent.includes('Preparing weights') &&
          actPhase.querySelectorAll('.animated-dots i').length === 3
        ) {
          sawEnActivityPrep = true;
        }
      }

      const obs = new MutationObserver(snap);
      obs.observe(btnCode, { attributes: true, childList: true, subtree: true });
      obs.observe(btnRun, { attributes: true, childList: true, subtree: true });
      if (actPhase) obs.observe(actPhase, { childList: true, subtree: true, characterData: true });

      btnCode.click();
      snap();

      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        snap();
        const st = window.__llmooStudio.getState();
        if (!st.compileLoadingBusy && st.compilePhase === 'idle' && sawEnPreparing) {
          break;
        }
        await new Promise((r) => setTimeout(r, 25));
      }
      obs.disconnect();

      // Verify language toggle preserves busy UI when compiling/preparing_weights
      window.__llmooStudio.setCompileButtonsState('preparing_weights', 'models/levels/tiny_whisper.safetensors');
      window.__llmooStudio.setLanguage('zh', { persist: false, updateUrl: false });
      const langSwitchPreserved = {
        busy: window.__llmooStudio.getState().compileLoadingBusy,
        phase: window.__llmooStudio.getState().compilePhase,
        codeDisabled: btnCode.disabled,
        runDisabled: btnRun.disabled,
        codeBusyCls: btnCode.classList.contains('is-compile-loading'),
        runBusyCls: btnRun.classList.contains('is-compile-loading'),
        codeText: btnCode.textContent.trim(),
        runText: btnRun.textContent.trim(),
        codeDots: btnCode.querySelectorAll('.animated-dots i').length,
        runDots: btnRun.querySelectorAll('.animated-dots i').length,
        actText: actPhase ? actPhase.textContent.trim() : '',
        actDots: actPhase ? actPhase.querySelectorAll('.animated-dots i').length : 0,
      };
      window.__llmooStudio.setCompileButtonsState('idle');

      // Verify error exit path never leaves buttons stuck disabled
      const brokenRes = await (async () => {
        window.__llmooStudio.openFile('custom_lab/v1/my_net.oom');
        const orig = window.__llmooStudio.getEditorSource();
        window.__llmooStudio.setEditorSource('fn broken( { invalid syntax');
        const r = await window.__llmooStudio.compileCurrent();
        window.__llmooStudio.setEditorSource(orig);
        return {
          ok: Boolean(r && r.ok),
          busy: window.__llmooStudio.getState().compileLoadingBusy,
          codeDisabled: btnCode.disabled,
          runDisabled: btnRun.disabled,
        };
      })();

      // Verify large unmapped model template exit path never leaves buttons stuck disabled
      const largeUnmappedRes = await (async () => {
        window.__llmooStudio.openFile('arch/qwen3.oom');
        const r = await window.__llmooStudio.compileCurrent();
        return {
          ok: Boolean(r && r.ok),
          busy: window.__llmooStudio.getState().compileLoadingBusy,
          codeDisabled: btnCode.disabled,
          runDisabled: btnRun.disabled,
        };
      })();

      return {
        bothVisible: cr.width > 50 && cr.height >= 22 && rr.width > 50 && rr.height >= 22,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        sawEnCompiling,
        sawEnPreparing,
        sawEnActivityPrep,
        activeModelArch: window.__llmooStudio.getState().activeModel?.arch,
        langSwitchPreserved,
        brokenRes,
        largeUnmappedRes,
      };
    })()`);
    assert(
      desktopLifecycle.bothVisible &&
        desktopLifecycle.scrollWidth <= desktopLifecycle.innerWidth &&
        desktopLifecycle.sawEnCompiling &&
        desktopLifecycle.sawEnPreparing &&
        desktopLifecycle.sawEnActivityPrep &&
        desktopLifecycle.activeModelArch === 'whisper' &&
        desktopLifecycle.langSwitchPreserved.busy &&
        desktopLifecycle.langSwitchPreserved.phase === 'preparing_weights' &&
        desktopLifecycle.langSwitchPreserved.codeDisabled &&
        desktopLifecycle.langSwitchPreserved.runDisabled &&
        desktopLifecycle.langSwitchPreserved.codeBusyCls &&
        desktopLifecycle.langSwitchPreserved.runBusyCls &&
        desktopLifecycle.langSwitchPreserved.codeText.includes('准备加载权重') &&
        desktopLifecycle.langSwitchPreserved.runText.includes('准备加载权重') &&
        desktopLifecycle.langSwitchPreserved.codeDots === 3 &&
        desktopLifecycle.langSwitchPreserved.runDots === 3 &&
        desktopLifecycle.langSwitchPreserved.actText.includes('准备加载权重') &&
        desktopLifecycle.langSwitchPreserved.actDots === 3 &&
        !desktopLifecycle.brokenRes.ok &&
        !desktopLifecycle.brokenRes.busy &&
        !desktopLifecycle.brokenRes.codeDisabled &&
        !desktopLifecycle.brokenRes.runDisabled &&
        desktopLifecycle.largeUnmappedRes.ok &&
        !desktopLifecycle.largeUnmappedRes.busy &&
        !desktopLifecycle.largeUnmappedRes.codeDisabled &&
        !desktopLifecycle.largeUnmappedRes.runDisabled,
      'Desktop #btn-code-compile EN lifecycle / i18n preservation / exit-path guards failed: ' + JSON.stringify(desktopLifecycle)
    );
    console.log('[e2e] 9k. Code page 「⚙ 编译加载」 button (#btn-code-compile) + Mobile jump-to-run + Gray spinning .is-compile-loading + 「准备加载权重...」 3 animated dots (Mobile 390/375 & Desktop 1440 ZH/EN + exit guards) PASS');

    assert(externalRequests.length === 0, 'Forbidden external network requests detected: ' + JSON.stringify(externalRequests));
    assert(pageErrors.length === 0, 'Uncaught page errors: ' + JSON.stringify(pageErrors));
    assert(consoleErrors.length === 0, 'Console errors: ' + JSON.stringify(consoleErrors));

    console.log('\n[e2e] ALL COMPREHENSIVE WEBGPU STUDIO E2E TESTS (ALL 11 LEVELS + CURSOR-ONLY HL + BLOCK SYNTAX + ZERO METAPHORS + TRI-STATE MODEL STATUS + MOBILE 4-TAB NAV + DESKTOP PANE SPLITTERS + @use(forward)/ComputeSchedule) PASSED WITH 0 ERRORS!');
  } finally {
    if (cdp) cdp.close();
    if (chromeProc) {
      chromeProc.stdout?.destroy();
      chromeProc.stderr?.destroy();
      chromeProc.kill('SIGKILL');
    }
    if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
    server.close();
    fs.rmSync(tmpProfile, { recursive: true, force: true });
  }
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error('[e2e] FAILED:', err && err.stack ? err.stack : err);
    process.exit(1);
  });
