#!/usr/bin/env node
/**
 * Comprehensive Automated Headless Chrome WebGPU E2E Test Suite for llmoo WebGPU Studio
 * Tests ALL 9 ML Progression Levels, CodeMirror 6 + Vim + WASM oom-lsp, @use(...) auto-expand,
 * Hierarchical VFS (New Folder / 3-fn .oom skeleton / .zip JSZip import / locked docs),
 * Multimodal Audio (Codec-TTS WAV + Whisper ASR) & Image (DiT PNG), Progress Bar,
 * Mid-Training Compile Modal, MNIST Compute, and GGUF/Safetensors Export.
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
    if (text && !code.startsWith('Key') && text.length === 1) {
      // already delivered via keyDown text
    }
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'keyUp',
      key,
      code,
      windowsVirtualKeyCode,
      nativeVirtualKeyCode: windowsVirtualKeyCode,
      modifiers,
    });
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
    // 1. Navigate & Verify Instant t=0 VFS Paint + WebGPU WASM Streaming Boot
    // =========================================================================
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${httpPort}/llmoo/` });
    await waitForCondition(cdp, 'window.__llmooStudio && window.__llmooStudio.getState().t0Painted', 10000, 't=0 VFS paint');

    const t0Snap = await cdp.evalJs(`(() => ({
      t0Painted: window.__llmooStudio.getState().t0Painted,
      hasReadme: Boolean(document.querySelector('[data-path="README.md"]')),
      hasOomAgent: Boolean(document.querySelector('[data-path="OOM-AGENT.md"]')),
      hasCm6: Boolean(document.querySelector('.cm-editor')),
      hasTemml: Boolean(window.temml && typeof window.temml.renderToString === 'function'),
      githubHref: document.getElementById('link-github-repo')?.getAttribute('href'),
      githubTarget: document.getElementById('link-github-repo')?.getAttribute('target'),
      githubHasSvg: Boolean(document.querySelector('#link-github-repo svg')),
      acceptKeyDefault: document.getElementById('select-accept-key')?.value,
      hasValidateDatasetBtn: Boolean(document.getElementById('btn-validate-dataset')),
    }))()`);
    assert(t0Snap.t0Painted && t0Snap.hasReadme && t0Snap.hasOomAgent && t0Snap.hasCm6 && t0Snap.hasTemml,
      'Instant t=0 VFS, CodeMirror 6 & Temml paint failed: ' + JSON.stringify(t0Snap));
    assert(t0Snap.githubHref === 'https://github.com/ProtossGenius/llmoo' && t0Snap.githubTarget === '_blank' && t0Snap.githubHasSvg,
      'GitHub repo link invalid: ' + JSON.stringify(t0Snap));
    assert(t0Snap.acceptKeyDefault === 'tab', 'Default accept key must be tab, got: ' + t0Snap.acceptKeyDefault);
    assert(t0Snap.hasValidateDatasetBtn, 'Missing #btn-validate-dataset button');

    const bootRes = await cdp.evalJs('window.__llmooStudio.readyPromise');
    console.log('[e2e] 1. Instant t=0 paint + WebGPU WASM Boot:', JSON.stringify(bootRes));
    assert(bootRes && bootRes.ok && bootRes.wgpuReady === true, 'WebGPU boot failed: ' + JSON.stringify(bootRes));

    // Verify Global Progress Bar captured streaming WASM & asset phases
    const actCount = await cdp.evalJs('window.__llmooStudio.getState().activityHistoryCount');
    assert(actCount >= 5, 'Expected Global Progress Bar activity phases >= 5, got ' + actCount);

    // =========================================================================
    // 2. Hierarchical VFS: Locked README/OOM-AGENT, New Folder, New 3-fn .oom Skeleton, .zip JSZip Import
    // =========================================================================
    // Locked docs cannot be deleted and render Markdown cleanly
    const delReadme = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('README.md')`);
    const delAgent = await cdp.evalJs(`window.__llmooStudio.tryDeleteFile('OOM-AGENT.md')`);
    assert(delReadme.ok === false && delReadme.reason === 'locked', 'README.md must be locked');
    assert(delAgent.ok === false && delAgent.reason === 'locked', 'OOM-AGENT.md must be locked');
    assert(!(await cdp.evalJs(`Boolean(document.querySelector('[data-del-path="README.md"]'))`)), 'README.md must have no delete btn');

    await cdp.evalJs(`document.querySelector('[data-path="OOM-AGENT.md"]').click()`);
    const agentText = await cdp.evalJs(`document.getElementById('markdown-content').innerText`);
    assert(agentText.includes('fn train') && agentText.includes('@use'), 'OOM-AGENT.md markdown missing key sections');

    // New Folder via modal
    await cdp.evalJs(`
      document.getElementById('btn-new-folder').click();
      document.getElementById('new-folder-name-input').value = 'custom_lab/v1';
      document.getElementById('new-folder-create-btn').click();
    `);
    const folders = await cdp.evalJs('window.__llmooStudio.getState().folderList');
    assert(folders.includes('custom_lab') && folders.includes('custom_lab/v1'), 'Nested folder creation failed: ' + JSON.stringify(folders));

    // New .oom File inside nested folder -> auto-fills 3-function .oom skeleton!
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

    // .zip import via JSZip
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
    // 3. CodeMirror 6 + Vim Toggle + Instant WASM LSP Completions (`a.`, `init(`, `@use("`)
    // =========================================================================
    await cdp.evalJs(`document.getElementById('btn-toggle-vim').click()`);
    let st = await cdp.evalJs('window.__llmooStudio.getState()');
    assert(st.vimEnabled === true, 'Vim mode did not enable');
    const vimBadgeText = await cdp.evalJs(`document.getElementById('vim-mode-badge').textContent`);
    assert(vimBadgeText === 'NORMAL', 'Expected NORMAL Vim badge, got ' + vimBadgeText);

    // 3a. Completion on `a.` -> concrete types (2D Weight / 1D Weight / Int), ZERO Interface!
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/mnist_mlp.oom')`);
    await sleep(200);
    const origMnist = await cdp.evalJs('window.__llmooStudio.getEditorSource()');
    const dotTestSrc = origMnist.replace('let h1 = x >> linear(a.w1, a.b1) >> relu();', 'let h1 = x >> linear(a., a.b1) >> relu();');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(dotTestSrc)})`);
    const dotLine = dotTestSrc.split('\n').findIndex((l) => l.includes('linear(a.,'));
    const dotCol = dotTestSrc.split('\n')[dotLine].indexOf('a.') + 2;
    const dotItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${dotLine}, ${dotCol})`);
    assert(dotItems.length >= 6, 'Expected >= 6 completions on a., got ' + dotItems.length);
    assert(dotItems.some((x) => x.label === 'w1' && x.badge.includes('Weight')), 'Expected w1 with concrete Weight badge: ' + JSON.stringify(dotItems.slice(0, 6)));
    assert(dotItems.every((x) => x.kind !== 8 && x.badge !== 'Interface'), 'Found forbidden Interface kind/badge in a. completion!');
    const hasCmTooltip = await cdp.evalJs(`Boolean(document.querySelector('.cm-tooltip-autocomplete .cm-oom-badge'))`);
    assert(hasCmTooltip, 'CodeMirror 6 autocomplete tooltip with .cm-oom-badge did not render in DOM');

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '01_studio_vfs_cm6_completion.png'));
    }

    // 3b. Completion on `init(` -> all 8 initializers with non-empty 1-line descriptions
    const initTestSrc = origMnist.replace('init(he_normal)', 'init(');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(initTestSrc)})`);
    const initLine = initTestSrc.split('\n').findIndex((l) => l.includes('init('));
    const initCol = initTestSrc.split('\n')[initLine].indexOf('init(') + 5;
    const initItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${initLine}, ${initCol})`);
    const expectedInits = ['he_normal', 'he_uniform', 'xavier_uniform', 'xavier_normal', 'zeros', 'ones', 'normal', 'uniform'];
    for (const name of expectedInits) {
      const found = initItems.find((x) => x.label === name);
      assert(found && found.badge === 'Initializer' && found.doc && found.doc.length > 8,
        `Missing or incomplete initializer '${name}': ` + JSON.stringify(found));
    }

    // 3c. Completion on `@use("` -> VFS model paths!
    const useCompSrc = `@use("\n\nfn forward(a: Arch, x: f32[B, 64]) -> f32[B, 64] {\n    return x;\n}\n`;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(useCompSrc)})`);
    const useItems = await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(0, 6)`);
    assert(useItems.some((x) => x.label.includes('stories260K.bin') || x.label === 'models/'),
      'Expected VFS model paths on @use(", got: ' + JSON.stringify(useItems));

    // Restore mnist_mlp.oom and disable Vim for clean remaining tests
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)})`);
    await cdp.evalJs(`window.__llmooStudio.setVimEnabled(false)`);
    console.log(`[e2e] 3. CodeMirror 6 + Vim + Instant WASM LSP (a.: ${dotItems.length} items, init(: ${initItems.length}/8 inits, @use(": ${useItems.length} VFS models) PASS`);

    // =========================================================================
    // 3.5. UX Polish Suite: Copy/Cut/Paste (Standard & Vim, 0 double-paste),
    //      Vim `jj` -> NORMAL, Tab/Enter Accept Key & Snippet Selection inside `(...)`,
    //      WASM oom-lsp Formatting Cursor Preservation, Offline MathML Formulas
    // =========================================================================
    // 3.5a. CSS user-select + Copy / Cut / Paste in Standard mode (ZERO double-paste!)
    const userSelectCheck = await cdp.evalJs(`(() => {
      const content = document.querySelector('.cm6-editor-host .cm-content');
      const line = document.querySelector('.cm6-editor-host .cm-line');
      return {
        contentSel: content ? getComputedStyle(content).userSelect : '',
        lineSel: line ? getComputedStyle(line).userSelect : '',
      };
    })()`);
    assert(userSelectCheck.contentSel === 'text' && userSelectCheck.lineSel === 'text',
      'CM6 user-select must be text: ' + JSON.stringify(userSelectCheck));

    const stdClipRes = await cdp.evalJs(`(() => {
      const src = window.__llmooStudio.getEditorSource();
      const idx = src.indexOf('he_normal');
      window.__llmooStudio.setEditorSelection(idx, idx + 'he_normal'.length);
      const contentDom = document.querySelector('.cm6-editor-host .cm-content');
      contentDom.focus();

      const dtCopy = new DataTransfer();
      const copyEv = new ClipboardEvent('copy', { clipboardData: dtCopy, bubbles: true, cancelable: true });
      contentDom.dispatchEvent(copyEv);
      const copied = dtCopy.getData('text/plain');

      // Paste at end of doc on contentDom in Standard mode -> MUST insert ONCE (zero double-paste!)
      const endPos = window.__llmooStudio.getEditorSource().length;
      window.__llmooStudio.setEditorSelection(endPos, endPos);
      const marker = '//STD_PASTE_ONCE';
      const dtPaste = new DataTransfer();
      dtPaste.setData('text/plain', marker);
      const pasteEv = new ClipboardEvent('paste', { clipboardData: dtPaste, bubbles: true, cancelable: true });
      contentDom.dispatchEvent(pasteEv);
      const afterPaste = window.__llmooStudio.getEditorSource();
      const pasteCount = afterPaste.split(marker).length - 1;

      // Cut the pasted marker
      const cutStart = afterPaste.indexOf(marker);
      window.__llmooStudio.setEditorSelection(cutStart, cutStart + marker.length);
      const dtCut = new DataTransfer();
      const cutEv = new ClipboardEvent('cut', { clipboardData: dtCut, bubbles: true, cancelable: true });
      contentDom.dispatchEvent(cutEv);
      const cutText = dtCut.getData('text/plain');
      const afterCut = window.__llmooStudio.getEditorSource();
      return { copied, pasteCount, cutText, removedAfterCut: !afterCut.includes(marker) };
    })()`);
    assert(stdClipRes.copied === 'he_normal' && stdClipRes.pasteCount === 1 &&
      stdClipRes.cutText === '//STD_PASTE_ONCE' && stdClipRes.removedAfterCut,
      'Standard mode Copy/Cut/Paste failed: ' + JSON.stringify(stdClipRes));

    // 3.5b. Vim mode: Copy/Paste in Normal mode + Insert mode badge & paste + `jj` -> NORMAL!
    await cdp.evalJs(`window.__llmooStudio.setVimEnabled(true)`);
    await sleep(60);
    const vimNormalClip = await cdp.evalJs(`(() => {
      const src = window.__llmooStudio.getEditorSource();
      const idx = src.indexOf('xavier_uniform');
      window.__llmooStudio.setEditorSelection(idx, idx + 'xavier_uniform'.length);
      const contentDom = document.querySelector('.cm6-editor-host .cm-content');
      contentDom.focus();

      const dtCopy = new DataTransfer();
      contentDom.dispatchEvent(new ClipboardEvent('copy', { clipboardData: dtCopy, bubbles: true, cancelable: true }));
      const copied = dtCopy.getData('text/plain');

      // Paste in Vim NORMAL mode (previously swallowed by codemirror-vim!)
      const endPos = window.__llmooStudio.getEditorSource().length;
      window.__llmooStudio.setEditorSelection(endPos, endPos);
      const marker = '//VIM_NORMAL_PASTE';
      const dtPaste = new DataTransfer();
      dtPaste.setData('text/plain', marker);
      contentDom.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dtPaste, bubbles: true, cancelable: true }));
      const afterPaste = window.__llmooStudio.getEditorSource();
      const pasteCount = afterPaste.split(marker).length - 1;
      const vimReg = window.CM6.Vim.getRegisterController().unnamedRegister.toString();
      return { copied, pasteCount, vimReg };
    })()`);
    assert(vimNormalClip.copied === 'xavier_uniform' && vimNormalClip.pasteCount === 1 &&
      vimNormalClip.vimReg === '//VIM_NORMAL_PASTE',
      'Vim Normal mode Copy/Paste failed: ' + JSON.stringify(vimNormalClip));

    // Enter Vim Insert mode via real CDP 'i' key -> check badge `INSERT (jj→NORMAL)` -> paste once -> exit via `jj`!
    await cdp.evalJs(`document.querySelector('.cm6-editor-host .cm-content').focus()`);
    await sendKey('i', 'KeyI', 'i', 73);
    await sleep(80);
    const vimInsSnap = await cdp.evalJs(`(() => {
      const badge = document.getElementById('vim-mode-badge').textContent;
      const mode = window.__llmooStudio.getState().vimMode;
      const contentDom = document.querySelector('.cm6-editor-host .cm-content');
      const marker = '/*VIM_INS*/';
      const dtPaste = new DataTransfer();
      dtPaste.setData('text/plain', marker);
      contentDom.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dtPaste, bubbles: true, cancelable: true }));
      const afterPaste = window.__llmooStudio.getEditorSource();
      return { badge, mode, pasteCount: afterPaste.split(marker).length - 1 };
    })()`);
    assert(vimInsSnap.mode === 'INSERT' && vimInsSnap.badge === 'INSERT (jj→NORMAL)' && vimInsSnap.pasteCount === 1,
      'Vim Insert mode badge or paste failed: ' + JSON.stringify(vimInsSnap));

    // Press `j` then `j` in Insert mode -> MUST exit to NORMAL mode with NO stray `jj`!
    await sendKey('j', 'KeyJ', 'j', 74);
    await sleep(30);
    await sendKey('j', 'KeyJ', 'j', 74);
    await sleep(100);
    const afterJJ = await cdp.evalJs(`({
      mode: window.__llmooStudio.getState().vimMode,
      badge: document.getElementById('vim-mode-badge').textContent,
      hasStrayJJ: window.__llmooStudio.getEditorSource().includes('/*VIM_INS*/jj'),
    })`);
    assert(afterJJ.mode === 'NORMAL' && afterJJ.badge === 'NORMAL' && !afterJJ.hasStrayJJ,
      'Vim jj -> NORMAL exit failed: ' + JSON.stringify(afterJJ));

    // Verify Vim `yy` yanks current line into RegisterController (hooked for clipboard sync)
    await sendKey('y', 'KeyY', 'y', 89);
    await sleep(30);
    await sendKey('y', 'KeyY', 'y', 89);
    await sleep(80);
    const yyReg = await cdp.evalJs(`window.CM6.Vim.getRegisterController().unnamedRegister.toString()`);
    assert(yyReg && yyReg.includes('/*VIM_INS*/'), 'Vim yy did not populate unnamed register: ' + JSON.stringify(yyReg));

    // Verify Ctrl+Shift+C / Ctrl+Shift+V keyboard fallback works cleanly
    const ctrlShiftClip = await cdp.evalJs(`(async () => {
      const host = document.getElementById('cm6-editor-host');
      const src = window.__llmooStudio.getEditorSource();
      const idx = src.indexOf('mnist_mlp');
      window.__llmooStudio.setEditorSelection(idx, idx + 'mnist_mlp'.length);
      host.dispatchEvent(new KeyboardEvent('keydown', { key: 'C', ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true }));
      const endPos = window.__llmooStudio.getEditorSource().length;
      window.__llmooStudio.setEditorSelection(endPos, endPos);
      host.dispatchEvent(new KeyboardEvent('keydown', { key: 'V', ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true }));
      await new Promise((r) => setTimeout(r, 80));
      const after = window.__llmooStudio.getEditorSource();
      return { endsWithCopied: after.endsWith('mnist_mlp') };
    })()`);
    assert(ctrlShiftClip.endsWithCopied, 'Ctrl+Shift+C / Ctrl+Shift+V fallback failed: ' + JSON.stringify(ctrlShiftClip));

    // Disable Vim & restore mnist_mlp.oom
    await cdp.evalJs(`window.__llmooStudio.setVimEnabled(false); window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)});`);

    // 3.5c. Completion Accept Key (`Tab` default vs `Enter`) & Snippet Parameter Selection inside `(...)`
    const snipTestBase = origMnist.replace(
      'let h1 = x >> linear(a.w1, a.b1) >> relu();',
      'let h1 = x >> lin'
    );
    const snipLine = snipTestBase.split('\n').findIndex((l) => l.includes('let h1 = x >> lin'));
    const snipCol = snipTestBase.split('\n')[snipLine].indexOf('>> lin') + 6;

    // (i) In default `tab` mode, pressing Enter MUST NOT accept completion (closes popup & inserts newline)
    await cdp.evalJs(`window.__llmooStudio.setAcceptKey('tab'); window.__llmooStudio.setEditorSource(${JSON.stringify(snipTestBase)});`);
    await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${snipLine}, ${snipCol})`);
    await sendKey('Enter', 'Enter', '\r', 13);
    await sleep(80);
    const afterEnterInTabMode = await cdp.evalJs(`({
      src: window.__llmooStudio.getEditorSource(),
      popupOpen: Boolean(document.querySelector('.cm-tooltip-autocomplete')),
    })`);
    assert(!afterEnterInTabMode.src.includes('>> linear(w)') && !afterEnterInTabMode.popupOpen,
      'Enter MUST NOT accept completion in Tab mode! Got: ' + afterEnterInTabMode.src.slice(0, 400));

    // (ii) In default `tab` mode, pressing Tab accepts `linear` -> inserts `linear(w)` with `w` SELECTED inside `(...)`!
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(snipTestBase)});`);
    await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${snipLine}, ${snipCol})`);
    await sendKey('Tab', 'Tab', '', 9);
    await sleep(80);
    const afterTabAccept = await cdp.evalJs(`({
      src: window.__llmooStudio.getEditorSource(),
      sel: window.__llmooStudio.getEditorSelection(),
    })`);
    assert(afterTabAccept.src.includes('let h1 = x >> linear(w)'),
      'Tab did not insert linear(w): ' + afterTabAccept.src);
    assert(afterTabAccept.sel.from < afterTabAccept.sel.to && afterTabAccept.sel.selectedText === 'w',
      'Snippet parameter `w` must be selected inside `(...)`: ' + JSON.stringify(afterTabAccept.sel));
    // Pressing Tab again jumps out of `)`!
    const posBeforeJump = afterTabAccept.sel.to;
    await sendKey('Tab', 'Tab', '', 9);
    await sleep(60);
    const afterTabJump = await cdp.evalJs('window.__llmooStudio.getEditorSelection()');
    assert(afterTabJump.head === posBeforeJump + 1 && afterTabJump.from === afterTabJump.to,
      'Second Tab should jump cursor right after `)`: ' + JSON.stringify({ posBeforeJump, afterTabJump }));

    // (iii) Multi-field snippet `layernorm(w, b)`: Tab accepts with `w` selected, next Tab selects `b`!
    const lnTestBase = origMnist.replace('let h1 = x >> linear(a.w1, a.b1) >> relu();', 'let h1 = x >> layernor');
    const lnLine = lnTestBase.split('\n').findIndex((l) => l.includes('>> layernor'));
    const lnCol = lnTestBase.split('\n')[lnLine].indexOf('>> layernor') + 11;
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(lnTestBase)});`);
    await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${lnLine}, ${lnCol})`);
    await sendKey('Tab', 'Tab', '', 9);
    await sleep(80);
    const lnSel1 = await cdp.evalJs('window.__llmooStudio.getEditorSelection()');
    await sendKey('Tab', 'Tab', '', 9);
    await sleep(80);
    const lnSel2 = await cdp.evalJs('window.__llmooStudio.getEditorSelection()');
    assert(lnSel1.selectedText === 'w' && lnSel2.selectedText === 'b',
      'Multi-field layernorm snippet Tab jump failed: ' + JSON.stringify({ lnSel1, lnSel2 }));

    // (iv) Switch dropdown `#select-accept-key` to `enter` -> persists in localStorage & Enter accepts completion!
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('select-accept-key');
      sel.value = 'enter';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    const savedAccept = await cdp.evalJs(`localStorage.getItem('llmoo_accept_key')`);
    assert(savedAccept === 'enter', 'localStorage llmoo_accept_key should be enter, got ' + savedAccept);

    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(snipTestBase)});`);
    await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${snipLine}, ${snipCol})`);
    await sendKey('Enter', 'Enter', '\r', 13);
    await sleep(80);
    const afterEnterAccept = await cdp.evalJs(`({
      src: window.__llmooStudio.getEditorSource(),
      sel: window.__llmooStudio.getEditorSelection(),
    })`);
    assert(afterEnterAccept.src.includes('let h1 = x >> linear(w)') && afterEnterAccept.sel.selectedText === 'w',
      'Enter mode completion accept failed: ' + JSON.stringify(afterEnterAccept));

    // Switch back to default `tab` mode
    await cdp.evalJs(`(() => {
      const sel = document.getElementById('select-accept-key');
      sel.value = 'tab';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);

    // 3.5d. Formatting via WASM oom-lsp (`#btn-format-oom`) handles messy unindented multi-line dataset(...)
    //       with 8-space inner indent, aligns weight/let columns, and preserves cursor line cleanly!
    const messyOom = origMnist
      .split('\n')
      .map((l) => l.trim().replace(/\s*=\s*/g, '=').replace(/\s+init\(/g, ' init('))
      .join('\n');
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(messyOom)});`);
    // Place cursor on line 6 (0-indexed 5) and click the real UI 「格式化」 button (`#btn-format-oom`)
    await cdp.evalJs(`(() => {
      const lines = window.__llmooStudio.getEditorSource().split('\\n');
      let off = 0;
      for (let i = 0; i < 5; i++) off += lines[i].length + 1;
      window.__llmooStudio.setEditorSelection(off + 4, off + 4);
      document.getElementById('btn-format-oom').click();
    })()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getEditorSource().includes('        format="idx",')`,
      8000,
      'btn-format-oom formats multi-line dataset with 8-space inner indent'
    );
    const fmtRes = await cdp.evalJs(`({
      src: window.__llmooStudio.getEditorSource(),
      sel: window.__llmooStudio.getEditorSelection(),
    })`);
    assert(
      fmtRes.src.includes('    let in_dim  = cfg.int("in_dim", 784);') &&
        fmtRes.src.includes('    weight w1("fc1.weight"): f32[in_dim, hidden1]  init(he_normal);') &&
        fmtRes.src.includes('    weight b1("fc1.bias"):   f32[hidden1]          init(zeros);') &&
        fmtRes.src.includes('        format="idx",') &&
        fmtRes.src.includes('        images="data/mnist/train-images-idx3-ubyte",') &&
        fmtRes.sel.line === 5,
      'WASM oom-lsp #btn-format-oom pretty formatting check failed: ' + JSON.stringify({ sel: fmtRes.sel, src: fmtRes.src.slice(0, 600) })
    );

    // Capture Shot 1 (when SHOT_DIR set): Pretty-formatted .oom + linear(w) w selected + 补全键: Tab + GitHub + Vim INSERT (jj→NORMAL)
    if (SHOT_DIR) {
      const shot1Src = fmtRes.src.replace(
        'let h1 = x >> linear(a.w1, a.b1) >> relu();',
        'let h1 = x >> lin'
      );
      const s1Line = shot1Src.split('\n').findIndex((l) => l.includes('let h1 = x >> lin'));
      const s1Col = shot1Src.split('\n')[s1Line].indexOf('>> lin') + 6;
      await cdp.evalJs(`(() => {
        window.__llmooStudio.setSidebarTab('vfs');
        window.__llmooStudio.setEditorSource(${JSON.stringify(shot1Src)});
        window.__llmooStudio.setVimEnabled(true);
      })()`);
      await sleep(80);
      await cdp.evalJs(`document.querySelector('.cm6-editor-host .cm-content').focus()`);
      await sendKey('i', 'KeyI', 'i', 73);
      await sleep(80);
      await cdp.evalJs(`window.__llmooStudio.triggerCompletionAt(${s1Line}, ${s1Col})`);
      await sendKey('Tab', 'Tab', '', 9);
      await sleep(100);
      await cdp.screenshot(path.join(SHOT_DIR, 'shot1_pretty_format_snippet_vim_header.png'));
      await cdp.evalJs(`window.__llmooStudio.setVimEnabled(false);`);
    }
    await cdp.evalJs(`window.__llmooStudio.setEditorSource(${JSON.stringify(origMnist)}); window.__llmooStudio.setEditorSelection(0, 0);`);

    // 3.5e. Offline MathML LaTeX formula rendering across ALL levels with math!
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('game')`);
    for (const lvId of ['lv1', 'lv2', 'lv3', 'lv4', 'lv5', 'lv7', 'lv9']) {
      await cdp.evalJs(`window.__llmooStudio.selectLevel('${lvId}', false)`);
      const mathSnap = await cdp.evalJs(`(() => {
        const box = document.querySelector('#game-level-detail .lvl-doc-box');
        const txt = box ? box.textContent : '';
        return {
          mathCount: box ? box.querySelectorAll('math').length : 0,
          hasRawDoubleDollar: txt.includes('$$'),
          hasRawFrac: txt.includes('\\\\frac'),
          hasRawMathrm: txt.includes('\\\\mathrm'),
          hasRawOdot: txt.includes('\\\\odot'),
          hasRawLeftarrow: txt.includes('\\\\leftarrow'),
        };
      })()`);
      assert(
        mathSnap.mathCount >= 1 &&
          !mathSnap.hasRawDoubleDollar &&
          !mathSnap.hasRawFrac &&
          !mathSnap.hasRawMathrm &&
          !mathSnap.hasRawOdot &&
          !mathSnap.hasRawLeftarrow,
        `MathML rendering failed on ${lvId}: ` + JSON.stringify(mathSnap)
      );
    }
    if (SHOT_DIR) {
      await cdp.evalJs(`(() => {
        window.__llmooStudio.selectLevel('lv3', false);
        const box = document.querySelector('#game-level-detail .lvl-doc-box');
        if (box) box.scrollIntoView({ block: 'center' });
      })()`);
      await sleep(80);
      await cdp.screenshot(path.join(SHOT_DIR, 'shot2_lv3_mathml_rmsnorm.png'));
    }
    console.log('[e2e] 3.5. UX Polish Suite (Copy/Cut/Paste Std+Vim, Vim yy+jj->NORMAL, Ctrl+Shift+C/V, Tab/Enter accept + snippet selection, LSP Format cursor, Offline MathML) PASS');

    // =========================================================================
    // 4. `@use("models/llama2c/stories260K.bin")` Auto-Expand on Compile!
    // =========================================================================
    await cdp.evalJs(`(async () => {
      const src = \`@use("models/llama2c/stories260K.bin")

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
\`;
      await window.__llmooStudio.workerCall('vfs_set_file', { path: 'arch/test_use_expand.oom', bytes: new TextEncoder().encode(src) });
      // Also create via new-file path so state.files has it
      document.getElementById('btn-new-file').click();
      document.getElementById('new-file-name-input').value = 'arch/test_use_expand.oom';
      document.getElementById('new-file-create-btn').click();
    })()`);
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
    assert(expCompRes && expCompRes.ok, '@use compile failed: ' + JSON.stringify(expCompRes));
    assert(!expandedSrc.includes('@use('), '@use directive was not stripped after compile!');
    assert(expandedSrc.includes('fn arch(cfg: Config) -> Arch') && expandedSrc.includes('layer blk['),
      'Expanded fn arch missing expected declarations: ' + expandedSrc.slice(0, 300));
    console.log('[e2e] 4. @use("models/llama2c/stories260K.bin") auto-expand on Compile PASS');

    // =========================================================================
    // 5. ALL 9 GUIDED ML PROGRESSION LEVELS ON WEBGPU!
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('game')`);

    // 5a. Negative check on Lv 4 starter (missing `import` & `swiglu`)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv4', false)`);
    await cdp.evalJs(`window.__llmooStudio.loadLevelScript('lv4', false)`);
    const lv4StarterEval = await cdp.evalJs(`window.__llmooStudio.verifyLevel('lv4')`);
    assert(lv4StarterEval && lv4StarterEval.passed === false, 'Lv4 starter without import must NOT pass!');
    console.log('[e2e] 5a. Negative op/import guard on Lv 4 starter PASS:', lv4StarterEval.summary);

    // 5a-2. Right-Pane 「✓ 验证数据集」 Button (`#btn-validate-dataset`) runs LV2_STARTER WITHOUT op restriction!
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv2', false)`);
    await cdp.evalJs(`window.__llmooStudio.loadLevelScript('lv2', false)`);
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
        freeValOut.outputText.includes('=== 数据集验证结果（自由代码模式 · 不限制特定算子） ===') &&
        freeValOut.outputText.includes('Train Loss:') &&
        freeValOut.outputText.includes('Val Acc:'),
      'Free-code dataset validation failed: ' + JSON.stringify(freeValOut)
    );
    console.log(`[e2e] 5a-2. Right-Pane 「✓ 验证数据集」 (LV2_STARTER free-code mode, no op guard) PASS: train_acc=${(freeValOut.val.trainAcc * 100).toFixed(1)}%`);

    // 5b. Run Training Levels 1..6 with Reference Answers on WebGPU & verify Auto-Advance on Lv 1 -> Lv 2!
    const trainLevelSummary = {};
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
        assert(
          afterLv1.activeLevelId === 'lv2' &&
            afterLv1.activePath === 'levels/lv2_mlp_relu.oom' &&
            afterLv1.autoAdvancedTo === 'lv2',
          'Lv 1 pass MUST auto-advance to lv2! Got: ' + JSON.stringify(afterLv1)
        );
        console.log('[e2e] 5b-auto. Lv 1 pass auto-advanced to lv2 (levels/lv2_mlp_relu.oom) PASS');
        if (SHOT_DIR) {
          // Run right-side 「✓ 验证数据集」 on the auto-advanced Lv 2 free starter code so both auto-advance & dataset report show cleanly!
          await cdp.evalJs(`document.getElementById('btn-validate-dataset').click()`);
          await waitForCondition(
            cdp,
            `window.__llmooStudio.getState().lastDatasetValidation?.ok === true && document.getElementById('output-text').textContent.includes('数据集验证结果')`,
            45000,
            'shot3 validate dataset report ready'
          );
          await sleep(100);
          await cdp.screenshot(path.join(SHOT_DIR, 'shot3_validate_dataset_autoadvance.png'));
        }
      }
      trainLevelSummary[lvId] = {
        ms,
        acc: lm ? Number((lm.acc * 100).toFixed(2)) : null,
        val_acc: lm && lm.val_acc !== null ? Number((lm.val_acc * 100).toFixed(2)) : null,
        loss: lm ? Number(lm.loss.toFixed(4)) : null,
        usedOps: ev.usedOps,
      };
      console.log(`[e2e] 5b. ${lvId.toUpperCase()} PASS in ${(ms / 1000).toFixed(2)}s ->`, JSON.stringify(trainLevelSummary[lvId]));
    }

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '02_guided_ml_game_level_pass.png'));
    }

    // 5c. Lv 7 Challenge (llama2.c stories260K.bin -> WebGPU Story Generation + auto-advance to lv8!)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv7', false)`);
    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv7')`);
    const lv7Gen = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv7Gen && lv7Gen.ok && lv7Gen.completion.length > 20, 'Lv7 llama2.c generation failed: ' + JSON.stringify(lv7Gen));
    assert(lv7Gen.full_text.includes('Lily') || lv7Gen.full_text.includes('girl') || lv7Gen.full_text.includes('park'),
      'Unexpected Lv7 story: ' + lv7Gen.full_text);
    const afterLv7 = await cdp.evalJs('window.__llmooStudio.getState().gameProgress.activeLevelId');
    assert(afterLv7 === 'lv8', 'Lv7 pass must auto-advance to lv8, got: ' + afterLv7);
    console.log(`[e2e] 5c. LV7 (llama2.c) PASS + auto-advanced to lv8 (${lv7Gen.completion_tokens} tok): "${lv7Gen.full_text.slice(0, 90)}..."`);

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '03_llama2c_use_expand_and_gen.png'));
    }

    // 5d. Lv 8 Challenge (Audio: BOTH Codec-TTS WAV & Whisper ASR with hello_sample.wav!)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv8', false)`);
    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv8', 'tts')`);
    const lv8Tts = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv8Tts && lv8Tts.ok && lv8Tts.ran_wgpu_model && lv8Tts.finite && lv8Tts.size > 4000,
      'Lv8 Codec-TTS WAV generation failed: ' + JSON.stringify(lv8Tts));
    const audioPlayerSrc = await cdp.evalJs(`document.getElementById('output-audio-player').src`);
    assert(audioPlayerSrc && audioPlayerSrc.startsWith('blob:'), 'Audio player missing blob WAV src');

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '04_audio_tts_whisper_wav.png'));
    }

    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv8', 'whisper')`);
    const lv8Asr = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv8Asr && lv8Asr.ok && lv8Asr.ran_wgpu_model && lv8Asr.finite && lv8Asr.mel_frames >= 50 && lv8Asr.output_steps >= 20,
      'Lv8 Whisper ASR failed: ' + JSON.stringify(lv8Asr));
    console.log(`[e2e] 5d. LV8 (Audio) PASS: TTS=${lv8Tts.size}B WAV (${lv8Tts.mel_frames} mel), Whisper=${lv8Asr.mel_frames} mel -> ${lv8Asr.output_steps} finite steps`);

    // 5e. Lv 9 Challenge (Image: DiT tiny_dit_art.safetensors + arch/image_gen.oom -> PNG!)
    await cdp.evalJs(`window.__llmooStudio.selectLevel('lv9', false)`);
    await cdp.evalJs(`window.__llmooStudio.loadChallengeDemo('lv9')`);
    const lv9Img = await cdp.evalJs(`window.__llmooStudio.computeCurrent()`);
    assert(lv9Img && lv9Img.ok && lv9Img.finite && lv9Img.width === 128 && lv9Img.height === 128 && lv9Img.size > 2000,
      'Lv9 DiT PNG generation failed: ' + JSON.stringify(lv9Img));
    await waitForCondition(
      cdp,
      `document.getElementById('output-image-preview').complete && document.getElementById('output-image-preview').naturalWidth === 128`,
      8000,
      'PNG <img> naturalWidth === 128'
    );
    console.log(`[e2e] 5e. LV9 (DiT Image PNG) PASS: ${lv9Img.width}x${lv9Img.height} PNG (${lv9Img.size}B, ${lv9Img.elapsed_ms.toFixed(1)}ms)`);

    if (SHOT_DIR) {
      await cdp.screenshot(path.join(SHOT_DIR, '05_dit_image_gen_png.png'));
    }

    // Verify all 9/9 levels are marked passed!
    const clearedAll9 = await cdp.evalJs('window.__llmooStudio.getState().gameProgress');
    assert(clearedAll9.clearedCount === 9, 'Expected 9/9 levels passed, got: ' + JSON.stringify(clearedAll9));

    // Verify Skip Challenge button works cleanly on Lv 7
    const skipOk = await cdp.evalJs(`window.__llmooStudio.skipChallengeLevel('lv7')`);
    assert(skipOk === true, 'Skip Challenge button failed');
    const afterSkip = await cdp.evalJs('window.__llmooStudio.getState().gameProgress');
    assert(afterSkip.skipped.lv7 === true && afterSkip.activeLevelId === 'lv8', 'Skip Challenge state mismatch: ' + JSON.stringify(afterSkip));
    console.log('[e2e] 5f. All 9/9 Levels Passed + Skip Challenge button PASS');

    // =========================================================================
    // 6. Mid-Training Compile Confirmation Modal (Cancel & Confirm) + MNIST Compute + GGUF/Safetensors Export
    // =========================================================================
    await cdp.evalJs(`window.__llmooStudio.setSidebarTab('vfs')`);
    await cdp.evalJs(`window.__llmooStudio.openFile('arch/mnist_mlp.oom')`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().hasTrainFn === true`, 8000, 'mnist hasTrainFn=true');

    // Start training -> trigger Compile modal -> Cancel -> Confirm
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

    // Run full MNIST training (lv3 already trained MNIST, now train arch/mnist_mlp.oom and predict via right-side Compute button)
    await cdp.evalJs(`document.getElementById('btn-train').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().isTraining === false && window.__llmooStudio.getState().lastTrainMetrics?.done === true`,
      90000,
      'mnist training done'
    );
    const btnLayout = await cdp.evalJs(`(() => {
      const area = document.getElementById('input-area').getBoundingClientRect();
      const btn = document.getElementById('btn-compute').getBoundingClientRect();
      return { areaMid: (area.left + area.right) / 2, btnLeft: btn.left };
    })()`);
    assert(btnLayout.btnLeft > btnLayout.areaMid, 'Compute button must be on the RIGHT SIDE of Input Area');

    await cdp.evalJs(`window.__llmooStudio.loadMnistSample(0)`);
    const sample0 = await cdp.evalJs(`window.__llmooStudio.getState().mnistExpectedLabel`);
    await cdp.evalJs(`document.getElementById('btn-compute').click()`);
    await waitForCondition(
      cdp,
      `window.__llmooStudio.getState().lastComputeResult?.predicted_class !== undefined`,
      10000,
      'MNIST compute result'
    );
    const predRes = await cdp.evalJs(`window.__llmooStudio.getState().lastComputeResult`);
    assert(predRes.predicted_class === sample0, `Expected digit ${sample0}, got ${predRes.predicted_class}`);

    // GGUF & Safetensors Export
    await cdp.evalJs(`document.getElementById('save-format-select').value = 'gguf'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'gguf'`, 15000, 'gguf export');
    const expGguf = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expGguf.ok && expGguf.size > 100000 && expGguf.magicHex.startsWith('47 47 55 46'), 'GGUF export invalid: ' + JSON.stringify(expGguf));

    await cdp.evalJs(`document.getElementById('save-format-select').value = 'safetensors'; document.getElementById('btn-export').click();`);
    await waitForCondition(cdp, `window.__llmooStudio.getState().lastExport?.requestedFormat === 'safetensors'`, 15000, 'safetensors export');
    const expSt = await cdp.evalJs(`window.__llmooStudio.getState().lastExport`);
    assert(expSt.ok && expSt.size > 100000, 'Safetensors export invalid: ' + JSON.stringify(expSt));
    console.log(`[e2e] 6. Mid-training Modal (Cancel+Confirm) + MNIST Compute (digit=${sample0}, conf=${(predRes.confidence * 100).toFixed(1)}%) + Export (GGUF=${expGguf.size}B, ST=${expSt.size}B) PASS`);

    // Assert zero console/page errors AND zero external CDN/font requests!
    assert(externalRequests.length === 0, 'Forbidden external network requests detected: ' + JSON.stringify(externalRequests));
    assert(pageErrors.length === 0, 'Uncaught page errors: ' + JSON.stringify(pageErrors));
    assert(consoleErrors.length === 0, 'Console errors: ' + JSON.stringify(consoleErrors));

    console.log('\n[e2e] ALL COMPREHENSIVE WEBGPU STUDIO E2E TESTS (INCLUDING ALL 9 LEVELS) PASSED WITH 0 ERRORS!');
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
