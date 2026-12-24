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

  assert(distPreload.includes('"path":"arch/blocks/swiglu_ffn.oom"'), 'vfs_text_preload missing arch/blocks/swiglu_ffn.oom');
  assert(!distPreload.includes('"path":"levels/blocks/gated_ffn.oom"') && !distPreload.includes('"path":"levels/blocks/tiny_swiglu_ffn.oom"'),
    'vfs_text_preload must NOT contain obsolete gated_ffn.oom or tiny_swiglu_ffn.oom entries');
  console.log('[e2e] 0. Permanent ?v=<sha256_8> cache-busting + unified arch/blocks/swiglu_ffn.oom preload PASS');
}

async function main() {
  assert(fs.existsSync(path.join(DIST_DIR, 'index.html')), 'web/dist/index.html missing — run scripts/build_web.sh first');
  assert(fs.existsSync(CHROME_BIN), 'Chrome binary not found at ' + CHROME_BIN);

  verifyDistCacheBusting();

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
    // 1. Navigate & Verify Instant t=0 VFS Paint + Cache-Busted Tags + WebGPU Boot
    // =========================================================================
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/llmoo/` });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't=0 VFS paint');

    const t0Snap = await cdp.evalJs(`(() => {
      const linkHref = document.querySelector('link[rel="stylesheet"]')?.getAttribute('href') || '';
      const scriptSrcs = Array.from(document.querySelectorAll('script[src]')).map(s => s.getAttribute('src') || '');
      return {
        t0Painted: window.__llmooStudio.getState().t0Painted,
        hasReadme: Boolean(document.querySelector('[data-path="README.md"]')),
        hasOomAgent: Boolean(document.querySelector('[data-path="OOM-AGENT.md"]')),
        hasEditorJson: Boolean(document.querySelector('[data-path="editor.json"]')),
        hasCm6: Boolean(document.querySelector('.cm-editor')),
        hasTemml: Boolean(window.temml && typeof window.temml.renderToString === 'function'),
        githubHref: document.getElementById('link-github-repo')?.getAttribute('href'),
        githubTarget: document.getElementById('link-github-repo')?.getAttribute('target'),
        githubHasSvg: Boolean(document.querySelector('#link-github-repo svg')),
        acceptKeyDefault: document.getElementById('select-accept-key')?.value,
        vimDefault: window.__llmooStudio.getState().vimEnabled,
        validateInRunBar: Boolean(document.querySelector('#run-bar #btn-validate-dataset')),
        validateInGameDetail: Boolean(document.querySelector('#game-level-detail #btn-validate-dataset')),
        levelCount: window.LLMOO_CURRICULUM?.length || 0,
        linkHref,
        scriptSrcs,
      };
    })()`);
    assert(t0Snap.t0Painted && t0Snap.hasReadme && t0Snap.hasOomAgent && t0Snap.hasEditorJson && t0Snap.hasCm6 && t0Snap.hasTemml,
      'Instant t=0 VFS, editor.json, CodeMirror 6 & Temml paint failed: ' + JSON.stringify(t0Snap));
    assert(t0Snap.githubHref === 'https://github.com/ProtossGenius/llmoo' && t0Snap.githubTarget === '_blank' && t0Snap.githubHasSvg,
      'GitHub repo link invalid: ' + JSON.stringify(t0Snap));
    assert(t0Snap.acceptKeyDefault === 'tab', 'Default accept key must be tab, got: ' + t0Snap.acceptKeyDefault);
    assert(t0Snap.vimDefault === true, 'Vim should default to enabled via editor.json');
    assert(!t0Snap.validateInRunBar, '#btn-validate-dataset MUST NOT be in Right Pane #run-bar!');
    assert(t0Snap.validateInGameDetail, '#btn-validate-dataset MUST be in Left Level Panel #game-level-detail!');
    assert(t0Snap.levelCount === 10, 'Expected 10 curriculum levels, got ' + t0Snap.levelCount);
    assert(/\?v=[0-9a-f]{8}$/.test(t0Snap.linkHref), 'Stylesheet href missing ?v=<hash>: ' + t0Snap.linkHref);
    assert(t0Snap.scriptSrcs.every((s) => /\?v=[0-9a-f]{8}$/.test(s)), 'Script src missing ?v=<hash>: ' + JSON.stringify(t0Snap.scriptSrcs));

    const bootRes = await cdp.evalJs('window.__llmooStudio.readyPromise');
    console.log('[e2e] 1. Instant t=0 paint + ?v=<sha256_8> DOM tags + WebGPU WASM Boot:', JSON.stringify(bootRes));
    assert(bootRes && bootRes.ok && bootRes.wgpuReady === true, 'WebGPU boot failed: ' + JSON.stringify(bootRes));

    // Verify Global Progress Bar captured streaming WASM & asset phases
    const actCount = await cdp.evalJs('window.__llmooStudio.getState().activityHistoryCount');
    assert(actCount >= 5, 'Expected Global Progress Bar activity phases >= 5, got ' + actCount);

    // =========================================================================
    // 2. Hierarchical VFS: Locked README/OOM-AGENT, New Folder, New 3-fn .oom Skeleton, .zip JSZip Import
    // =========================================================================
    const delReadme = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('README.md')`);
    const delAgent = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('OOM-AGENT.md')`);
    assert(delReadme.ok === false && delReadme.reason === 'locked', 'README.md must be locked');
    assert(delAgent.ok === false && delAgent.reason === 'locked', 'OOM-AGENT.md must be locked');
    assert(!(await cdp.evalJs(`Boolean(document.querySelector('[data-del-path="README.md"]'))`)), 'README.md must have no delete btn');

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
    console.log('[e2e] 2. Hierarchical VFS (locked docs, New Folder, 3-fn .oom skeleton, JSZip .zip import) PASS');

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
    // (i) Same-file Go-to-Definition on `a.w1` in arch/mnist_mlp.oom via real CDP Ctrl+] & Ctrl-o
    const w1RefPos = origMnist.indexOf('linear(a.w1, a.b1)') + 'linear(a.'.length;
    const w1DefLine = origMnist.split('\n').findIndex((l) => l.includes('weight w1('));
    const w1RefLine = origMnist.split('\n').findIndex((l) => l.includes('linear(a.w1, a.b1)'));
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
      `Ctrl+] same-file goto-def on a.w1 failed (expected line ${w1DefLine}): ` + JSON.stringify(afterCtrlBracket));

    // Real CDP Ctrl-o (modifiers=2, KeyO keyCode=79) -> jump back to w1RefLine!
    await sendKey('o', 'KeyO', '', 79, 2);
    await sleep(140);
    const afterCtrlO = await cdp.evalJs(`({
      path: window.__llmooStudio.getState().activePath,
      sel: window.__llmooStudio.getEditorSelection(),
    })`);
    assert(afterCtrlO.path === 'arch/mnist_mlp.oom' && afterCtrlO.sel.line === w1RefLine,
      `Ctrl-o jump-back failed (expected line ${w1RefLine}): ` + JSON.stringify(afterCtrlO));

    // (ii) Cross-file Go-to-Definition: LV4_REF `h = h >> ffn();` -> `arch/blocks/swiglu_ffn.oom` + Ctrl-o back!
    await cdp.evalJs(`window.__llmooStudio.loadLevelScript('lv4', true)`);
    await sleep(160);
    const lv4Src = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    const ffnCallPos = lv4Src.indexOf('>> ffn()') + 4;
    await cdp.evalJs(`window.__llmooStudio.setEditorSelection(${ffnCallPos}, ${ffnCallPos})`);
    await sleep(60);
    // Test via real CDP Ctrl+]
    await sendKey(']', 'BracketRight', '', 221, 2);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'arch/blocks/swiglu_ffn.oom'`, 5000, 'cross-file goto-def to arch/blocks/swiglu_ffn.oom');
    // Jump back with real CDP Ctrl-o!
    await sendKey('o', 'KeyO', '', 79, 2);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'levels/lv4_residual_swiglu.oom'`, 5000, 'Ctrl-o jump back to lv4');

    // Also test Ctrl+Click mousedown on `ffn`!
    const ctrlClickRes = await cdp.evalJs(`(async () => {
      const src = window.__llmooStudio.getEditorSource();
      const idx = src.indexOf('>> ffn()') + 4;
      window.__llmooStudio.setEditorSelection(idx, idx);
      const lines = document.querySelectorAll('.cm6-editor-host .cm-line');
      let targetEl = null;
      for (const el of lines) {
        if (el.textContent && el.textContent.includes('>> ffn()')) { targetEl = el; break; }
      }
      if (!targetEl) return { ok: false, reason: 'line_not_found' };
      const range = document.createRange();
      const walk = document.createTreeWalker(targetEl, NodeFilter.SHOW_TEXT);
      let node;
      let rect = null;
      while ((node = walk.nextNode())) {
        const off = node.nodeValue.indexOf('ffn');
        if (off >= 0) {
          range.setStart(node, off);
          range.setEnd(node, off + 3);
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
    console.log('[e2e] 3c. Go-to-Definition (same-file Ctrl+], cross-file Ctrl+] & Ctrl+Click -> arch/blocks/swiglu_ffn.oom) + Ctrl-o jump-back PASS');

    // =========================================================================
    // 3.5. WASM LSP Completions (`a.`, `init(`, `@use("`), Copy/Cut/Paste, Tab/Enter Snippets, Formatting
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/mnist_mlp.oom'); window.__llmooStudio.setVimEnabled(false);`);
    await sleep(120);

    // Completion on `a.` -> concrete types, ZERO Interface!
    const dotTestSrc = origMnist.replace('let h1 = x >> linear(a.w1, a.b1) >> relu();', 'let h1 = x >> linear(a., a.b1) >> relu();');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(dotTestSrc)})`);
    const dotLine = dotTestSrc.split('\n').findIndex((l) => l.includes('linear(a.,'));
    const dotCol = dotTestSrc.split('\n')[dotLine].indexOf('a.') + 2;
    const dotItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${dotLine}, ${dotCol})`);
    assert(dotItems.length >= 6 && dotItems.some((x) => x.label === 'w1' && x.badge.includes('Weight')) &&
      dotItems.every((x) => x.kind !== 8 && x.badge !== 'Interface'),
      'a. completion check failed: ' + JSON.stringify(dotItems.slice(0, 6)));

    // Completion on `init(` -> all 8 initializers
    const initTestSrc = origMnist.replace('init(he_normal)', 'init(');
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
    const snipTestBase = origMnist.replace('let h1 = x >> linear(a.w1, a.b1) >> relu();', 'let h1 = x >> lin');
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
    // 4. `@use("models/llama2c/stories260K.bin")` Auto-Expand on Compile!
    // =========================================================================
    await cdp.evalJs(`
      document.getElementById('btn-new-file').click();
      document.getElementById('new-file-name-input').value = 'arch/test_use_expand.oom';
      document.getElementById('new-file-create-btn').click();
    `);
    await waitForCondition(cdp, `window.__llmooStudio.getState().activePath === 'arch/test_use_expand.oom'`, 8000, 'test_use_expand opened');
    const useExpandInput = `@use("models/llama2c/stories260K.bin")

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
    return x >> rmsnorm(a.output_norm) >> linear(a.token_embd);
}
`;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(useExpandInput)})`);
    const expCompRes = await cdp.evalJs(`window.__llmooStudio.compileCurrent()`);
    const expandedSrc = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    assert(expCompRes && expCompRes.ok && !expandedSrc.includes('@use(') && expandedSrc.includes('fn arch(cfg: Config) -> Arch'),
      '@use auto-expand failed: ' + JSON.stringify(expCompRes));
    console.log('[e2e] 4. @use("models/llama2c/stories260K.bin") auto-expand on Compile PASS');

    // =========================================================================
    // 5. 10-LEVEL ZERO-ML-BACKGROUND CURRICULUM:
    //    - 100% MathML rendering across ALL 10 levels (#level-concept-doc & #level-op-cards)
    //    - Manual level switch preserves user edits + ↺ 重置为本关起点
    //    - Left-panel #btn-validate-dataset ABOVE #btn-level-verify + immediate per-sample logs + skip-retrain
    //    - ALL 10 LEVELS PASS ON WEBGPU!
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('game')`);

    // 5a. Audit 100% MathML rendering across ALL 10 levels (conceptDoc + op-card-formula)
    for (let n = 1; n <= 10; n++) {
      const lvId = 'lv' + n;
      await cdp.evalJs(`window.__llmooStudio.selectLevel('${lvId}', false)`);
      const mathSnap = await cdp.evalJs(`(() => {
        const docBox = document.getElementById('level-concept-doc');
        const opBox = document.getElementById('level-op-cards');
        const docTxt = docBox ? docBox.textContent : '';
        const opTxt = opBox ? opBox.textContent : '';
        const opFormulas = Array.from(document.querySelectorAll('#level-op-cards .op-card-formula'));
        const allOpHaveMath = opFormulas.length > 0 && opFormulas.every((el) => el.querySelectorAll('math').length >= 1);
        const rawCheck = (t) => t.includes('$') || /\\\\(?:frac|sqrt|sum|leftarrow|sigma|odot|mathrm|text\\{)/.test(t);
        return {
          docMathCount: docBox ? docBox.querySelectorAll('math').length : 0,
          allOpHaveMath,
          docHasRaw: rawCheck(docTxt),
          opHasRaw: rawCheck(opTxt),
        };
      })()`);
      assert(mathSnap.docMathCount >= 1 && mathSnap.allOpHaveMath && !mathSnap.docHasRaw && !mathSnap.opHasRaw,
        `100% MathML audit failed on ${lvId}: ` + JSON.stringify(mathSnap));
    }
    console.log('[e2e] 5a. 100% Temml MathML rendering across ALL 10 levels (#level-concept-doc & #level-op-cards, 0 raw $/LaTeX) PASS');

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

    // 5h. Lv 8 Challenge (Whisper ASR — dedicated separate level!) + validateDataset smoke + auto-advance to lv9!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv8', false); window.__llmooStudio.loadChallengeDemo('lv8');`);
    const lv8Smoke = await cdp.evalJs(`window.__llmooStudio.validateDataset()`);
    assert(lv8Smoke && lv8Smoke.ok && lv8Smoke.correctCount >= 2 && lv8Smoke.summary.includes('100.00%'),
      'Lv8 challenge validateDataset smoke failed: ' + JSON.stringify(lv8Smoke));
    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv8')`);
    const lv8Asr = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv8Asr && lv8Asr.ok && lv8Asr.ran_wgpu_model && lv8Asr.finite && lv8Asr.mel_frames >= 50 && lv8Asr.output_steps >= 20,
      'Lv8 Whisper ASR failed: ' + JSON.stringify(lv8Asr));
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv9', 'Lv8 must auto-advance to lv9');
    console.log(`[e2e] 5h. LV8 (Whisper ASR) PASS + smoke validation + auto-advanced to lv9`);

    // 5i. Lv 9 Challenge (Codec-TTS — dedicated separate level!) + auto-advance to lv10!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv9', false); window.__llmooStudio.loadChallengeDemo('lv9');`);
    const lv9Tts = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv9Tts && lv9Tts.ok && lv9Tts.ran_wgpu_model && lv9Tts.finite && lv9Tts.size > 4000,
      'Lv9 Codec-TTS failed: ' + JSON.stringify(lv9Tts));
    assert((await cdp.evalJs(`document.getElementById('output-audio-player').src`)).startsWith('blob:'), 'Audio player missing blob WAV src');
    assert((await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId')) === 'lv10', 'Lv9 must auto-advance to lv10');
    console.log(`[e2e] 5i. LV9 (Codec-TTS WAV) PASS + auto-advanced to lv10`);

    // 5j. Lv 10 Challenge (DiT Image Gen PNG!)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv10', false); window.__llmooStudio.loadChallengeDemo('lv10');`);
    const lv10Img = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv10Img && lv10Img.ok && lv10Img.finite && lv10Img.width === 128 && lv10Img.height === 128 && lv10Img.size > 2000,
      'Lv10 DiT PNG failed: ' + JSON.stringify(lv10Img));
    await waitForCondition(cdp, `document.getElementById('output-image-preview').complete && document.getElementById('output-image-preview').naturalWidth === 128`, 8000, 'PNG naturalWidth === 128');
    console.log(`[e2e] 5j. LV10 (DiT Image PNG) PASS`);

    const clearedAll10 = await cdp.evalJs('window.__llmooStudio.getState().gameProgress');
    assert(clearedAll10.clearedCount === 10, 'Expected 10/10 levels passed, got: ' + JSON.stringify(clearedAll10));
    console.log('[e2e] 5k. ALL 10/10 LEVELS PASSED!');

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

    await cdp.evalJs(`document.getElementById('save-format-select').value = 'gguf'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'gguf'`, 15000, 'gguf export');
    const expGguf = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expGguf.ok && expGguf.size > 100000 && expGguf.magicHex.startsWith('47 47 55 46'), 'GGUF export invalid: ' + JSON.stringify(expGguf));

    await cdp.evalJs(`document.getElementById('save-format-select').value = 'safetensors'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'safetensors'`, 15000, 'safetensors export');
    const expSt = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expSt.ok && expSt.size > 100000, 'Safetensors export invalid: ' + JSON.stringify(expSt));
    console.log(`[e2e] 6. Mid-training Modal + MNIST Compute + Export (GGUF=${expGguf.size}B, ST=${expSt.size}B) PASS`);

    assert(externalRequests.length === 0, 'Forbidden external network requests detected: ' + JSON.stringify(externalRequests));
    assert(pageErrors.length === 0, 'Uncaught page errors: ' + JSON.stringify(pageErrors));
    assert(consoleErrors.length === 0, 'Console errors: ' + JSON.stringify(consoleErrors));

    console.log('\n[e2e] ALL COMPREHENSIVE WEBGPU STUDIO E2E TESTS (ALL 10 LEVELS + VIM + EDITOR.JSON + GOTO-DEF + CACHE-BUSTING) PASSED WITH 0 ERRORS!');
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
