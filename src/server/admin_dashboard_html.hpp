#pragma once

namespace llmoo {

// Self-contained dark-theme HTML/CSS/JS Control Dashboard for llmoo_server (GET / and GET /admin).
// ZERO external CDN URLs; supports bilingual EN/ZH toggle, live 2s polling, TTL countdowns,
// Pin/Unpin, Reset TTL, Unload, Unload All Idle, Load Model (.oom preset picker), and Quick Test.
inline constexpr const char* kAdminDashboardHtml = R"LLMOO_DASH(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llmoo_server · Control Console</title>
<style>
:root {
  --bg: #0b0f17;
  --surface: #121826;
  --surface2: #192235;
  --border: #25324a;
  --text: #e6edf7;
  --muted: #8ea0bc;
  --accent: #4f9cf9;
  --accent-hover: #6eb0ff;
  --green: #22c55e;
  --amber: #f59e0b;
  --purple: #a855f7;
  --red: #ef4444;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
}
.wrap {
  max-width: 1280px;
  margin: 0 auto;
  padding: 20px 24px 48px;
}
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 20px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}
.logo {
  width: 36px;
  height: 36px;
  border-radius: 9px;
  background: linear-gradient(135deg, #2563eb, #06b6d4);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-family: var(--mono);
  font-size: 15px;
  color: #fff;
  box-shadow: 0 4px 16px rgba(37, 99, 235, 0.35);
}
.brand h1 {
  margin: 0;
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.brand small {
  color: var(--muted);
  font-size: 12px;
}
.hdr-controls {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.pill-live {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(34, 197, 94, 0.12);
  border: 1px solid rgba(34, 197, 94, 0.35);
  color: #86efac;
  font-size: 12px;
  font-weight: 600;
}
.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--green);
  animation: pulse 1.8s infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.35; }
}
button, select, input, textarea {
  font-family: inherit;
  font-size: 13px;
}
.btn {
  background: var(--surface2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 6px 12px;
  cursor: pointer;
  font-weight: 500;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover { background: #22304a; border-color: #3a4e73; }
.btn-primary {
  background: #2563eb;
  border-color: #3b82f6;
  color: #fff;
}
.btn-primary:hover { background: #1d4ed8; }
.btn-danger {
  background: rgba(239, 68, 68, 0.15);
  border-color: rgba(239, 68, 68, 0.45);
  color: #fca5a5;
}
.btn-danger:hover { background: rgba(239, 68, 68, 0.28); }
.btn-sm { padding: 4px 9px; font-size: 12px; }

.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.stat-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 13px 15px;
}
.stat-label {
  color: var(--muted);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 4px;
}
.stat-val {
  font-size: 20px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
}
.stat-sub {
  font-size: 11px;
  color: var(--muted);
  margin-top: 2px;
}

.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 20px;
}
.panel-hdr {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}
.panel-hdr h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.form-grid {
  display: grid;
  grid-template-columns: 2.2fr 1.4fr 0.7fr auto;
  gap: 10px;
  align-items: end;
}
@media (max-width: 860px) {
  .form-grid { grid-template-columns: 1fr; }
}
.field label {
  display: block;
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 4px;
}
.field input[type="text"],
.field input[type="number"],
.field select,
.field textarea {
  width: 100%;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 7px 10px;
  outline: none;
}
.field input:focus, .field select:focus, .field textarea:focus {
  border-color: var(--accent);
}
.check-row {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-right: 10px;
  color: var(--muted);
  font-size: 13px;
}

.table-wrap { overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  text-align: left;
  padding: 10px 10px;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
th {
  color: var(--muted);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  font-weight: 600;
}
tbody tr:hover { background: rgba(255, 255, 255, 0.02); }
.mono { font-family: var(--mono); }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}
.badge-active {
  background: rgba(34, 197, 94, 0.14);
  border: 1px solid rgba(34, 197, 94, 0.4);
  color: #86efac;
}
.badge-idle {
  background: rgba(245, 158, 11, 0.14);
  border: 1px solid rgba(245, 158, 11, 0.4);
  color: #fcd34d;
}
.badge-pinned {
  background: rgba(168, 85, 247, 0.16);
  border: 1px solid rgba(168, 85, 247, 0.45);
  color: #d8b4fe;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.empty-state {
  text-align: center;
  padding: 28px 12px;
  color: var(--muted);
}
.toast {
  position: fixed;
  right: 20px;
  bottom: 20px;
  background: var(--surface2);
  border: 1px solid var(--accent);
  color: var(--text);
  padding: 10px 16px;
  border-radius: 9px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s;
  z-index: 99;
}
.toast.show { opacity: 1; }

.test-drawer {
  display: none;
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}
.test-drawer.open { display: block; }
.test-output {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
  margin-top: 10px;
  font-family: var(--mono);
  font-size: 12.5px;
  white-space: pre-wrap;
  word-break: break-word;
  min-height: 70px;
  max-height: 280px;
  overflow-y: auto;
}
.ttl-bar {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.ttl-bar input {
  width: 74px;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 7px;
  font-family: var(--mono);
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">oom</div>
      <div>
        <h1>llmoo_server <span style="font-weight:400;color:var(--muted)" data-i18n="subtitle">Multi-Model Pool &amp; Control Console</span></h1>
        <small id="server-meta">Connecting...</small>
      </div>
    </div>
    <div class="hdr-controls">
      <span class="pill-live"><span class="dot"></span><span id="live-status" data-i18n="live">Live · 2s</span></span>
      <div class="ttl-bar">
        <span style="color:var(--muted);font-size:12px" data-i18n="default_ttl">Default TTL(s):</span>
        <input id="default-ttl-input" type="number" min="1" value="900">
        <button class="btn btn-sm" onclick="updateDefaultTtl()" data-i18n="apply">Apply</button>
      </div>
      <button class="btn btn-sm" onclick="refreshAll()" data-i18n="refresh">Refresh</button>
      <button class="btn btn-sm" id="lang-btn" onclick="toggleLang()">中文</button>
    </div>
  </header>

  <section class="stats-grid">
    <div class="stat-card">
      <div class="stat-label" data-i18n="stat_backend">Backend Device</div>
      <div class="stat-val" id="st-backend">—</div>
      <div class="stat-sub" id="st-pid-port">PID — · Port —</div>
    </div>
    <div class="stat-card">
      <div class="stat-label" data-i18n="stat_active">Active Models</div>
      <div class="stat-val" id="st-active" style="color:#86efac">0</div>
      <div class="stat-sub" id="st-total-loaded">0 loaded total</div>
    </div>
    <div class="stat-card">
      <div class="stat-label" data-i18n="stat_idle">Idle Cached</div>
      <div class="stat-val" id="st-idle" style="color:#fcd34d">0</div>
      <div class="stat-sub" id="st-pinned">0 pinned</div>
    </div>
    <div class="stat-card">
      <div class="stat-label" data-i18n="stat_vram">Resident VRAM</div>
      <div class="stat-val" id="st-vram">0 MB</div>
      <div class="stat-sub" id="st-vram-split">Weights 0 · Cache 0</div>
    </div>
    <div class="stat-card">
      <div class="stat-label" data-i18n="stat_ttl">Default Idle TTL</div>
      <div class="stat-val" id="st-ttl">15m 00s</div>
      <div class="stat-sub" id="st-uptime">Uptime 0s</div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-hdr">
      <h2 data-i18n="load_title">Load Model into Shared Pool</h2>
      <button class="btn btn-danger btn-sm" onclick="unloadAllIdle()" data-i18n="unload_all_idle">Unload All Idle</button>
    </div>
    <div class="form-grid">
      <div class="field">
        <label data-i18n="lbl_model_path">Model Path (GGUF / Safetensors dir / Llama2C .bin / .llmoo)</label>
        <input id="load-model-path" type="text" placeholder="/path/to/model.gguf or web/assets/llama2c/stories260K.bin">
      </div>
      <div class="field">
        <label data-i18n="lbl_oom_preset">Optional .oom Architecture Preset ($LLMOO_ARCH / local)</label>
        <select id="load-oom-preset">
          <option value="">(Auto-detect from model metadata)</option>
        </select>
      </div>
      <div class="field">
        <label data-i18n="lbl_max_ctx">Max Context</label>
        <input id="load-max-ctx" type="number" min="64" value="4096">
      </div>
      <div style="display:flex;align-items:center;gap:8px;padding-bottom:2px">
        <label class="check-row"><input id="load-pin" type="checkbox"><span data-i18n="pin">Pin</span></label>
        <button class="btn btn-primary" onclick="loadModel()" data-i18n="load_btn">Load</button>
      </div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-hdr">
      <h2 data-i18n="models_title">Resident &amp; Idle-Cached Models (Zero-Cost Cross-Process Reuse)</h2>
      <span style="color:var(--muted);font-size:12px" data-i18n="api_hint">OpenAI: /v1/chat/completions · /v1/responses · /v1/completions</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-i18n="col_model">Model</th>
            <th data-i18n="col_status">Status / TTL</th>
            <th data-i18n="col_clients">Client PIDs</th>
            <th data-i18n="col_vram">VRAM (Weights + Cache)</th>
            <th data-i18n="col_reqs">Requests</th>
            <th data-i18n="col_actions">Actions</th>
          </tr>
        </thead>
        <tbody id="models-tbody">
          <tr><td colspan="6" class="empty-state">Loading...</td></tr>
        </tbody>
      </table>
    </div>

    <div id="test-drawer" class="test-drawer">
      <div class="panel-hdr" style="margin-bottom:8px">
        <h2><span data-i18n="quick_test">Quick Test</span>: <span id="test-model-id" class="mono" style="color:var(--accent)"></span></h2>
        <button class="btn btn-sm" onclick="closeTestDrawer()" data-i18n="close">Close</button>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end">
        <div class="field" style="flex:1;min-width:260px">
          <label data-i18n="lbl_prompt">Prompt</label>
          <input id="test-prompt" type="text" value="Once upon a time">
        </div>
        <div class="field" style="width:120px">
          <label data-i18n="lbl_max_tokens">Max Tokens</label>
          <input id="test-max-tokens" type="number" min="1" max="2048" value="48">
        </div>
        <div class="field" style="width:140px">
          <label data-i18n="lbl_endpoint">Mode</label>
          <select id="test-mode">
            <option value="completions">Completions (Raw)</option>
            <option value="chat">Chat Completions</option>
          </select>
        </div>
        <button class="btn btn-primary" onclick="runQuickTest()" data-i18n="run_test">Run</button>
      </div>
      <div id="test-output" class="test-output"></div>
    </div>
  </section>
</div>
<div id="toast" class="toast"></div>

<script>
const I18N = {
  en: {
    subtitle: "Multi-Model Pool & Control Console",
    live: "Live · 2s",
    default_ttl: "Default TTL(s):",
    apply: "Apply",
    refresh: "Refresh",
    stat_backend: "Backend Device",
    stat_active: "Active Models",
    stat_idle: "Idle Cached",
    stat_vram: "Resident VRAM",
    stat_ttl: "Default Idle TTL",
    load_title: "Load Model into Shared Pool",
    unload_all_idle: "Unload All Idle",
    lbl_model_path: "Model Path (GGUF / Safetensors dir / Llama2C .bin / .llmoo)",
    lbl_oom_preset: "Optional .oom Architecture Preset ($LLMOO_ARCH / local)",
    lbl_max_ctx: "Max Context",
    pin: "Pin",
    load_btn: "Load",
    models_title: "Resident & Idle-Cached Models (Zero-Cost Cross-Process Reuse)",
    api_hint: "OpenAI: /v1/chat/completions · /v1/responses · /v1/completions",
    col_model: "Model",
    col_status: "Status / TTL",
    col_clients: "Client PIDs",
    col_vram: "VRAM (Weights + Cache)",
    col_reqs: "Requests",
    col_actions: "Actions",
    quick_test: "Quick Test",
    close: "Close",
    lbl_prompt: "Prompt",
    lbl_max_tokens: "Max Tokens",
    lbl_endpoint: "Mode",
    run_test: "Run",
    no_models: "No models loaded yet. Load a model above or launch any llmoo CLI process to auto-attach.",
    btn_pin: "Pin",
    btn_unpin: "Unpin",
    btn_reset_ttl: "Reset TTL",
    btn_unload: "Unload",
    btn_test: "Quick Test"
  },
  zh: {
    subtitle: "多模型零开销复用与显存控制台",
    live: "实时 · 2秒刷新",
    default_ttl: "默认空闲 TTL(秒):",
    apply: "应用",
    refresh: "刷新",
    stat_backend: "计算后端",
    stat_active: "活跃模型",
    stat_idle: "空闲缓存",
    stat_vram: "常驻显存",
    stat_ttl: "默认空闲 TTL",
    load_title: "加载模型到共享显存池",
    unload_all_idle: "卸载全部空闲模型",
    lbl_model_path: "模型路径（GGUF / Safetensors 目录 / Llama2C .bin / .llmoo）",
    lbl_oom_preset: "可选 .oom 架构预设（$LLMOO_ARCH / 本地 arch/）",
    lbl_max_ctx: "最大上下文",
    pin: "常驻固定",
    load_btn: "加载",
    models_title: "已加载 / 空闲缓存模型列表（跨进程零拷贝秒级复用）",
    api_hint: "OpenAI 接口: /v1/chat/completions · /v1/responses · /v1/completions",
    col_model: "模型",
    col_status: "状态 / 倒计时",
    col_clients: "客户端 PID",
    col_vram: "显存占用（权重 + 缓存）",
    col_reqs: "请求数",
    col_actions: "操作",
    quick_test: "快速测试",
    close: "关闭",
    lbl_prompt: "提示词",
    lbl_max_tokens: "最大 Token",
    lbl_endpoint: "模式",
    run_test: "运行",
    no_models: "当前尚无已加载模型。请在上方加载，或直接运行任意 llmoo 命令自动托管加载。",
    btn_pin: "固定",
    btn_unpin: "取消固定",
    btn_reset_ttl: "重置 TTL",
    btn_unload: "卸载",
    btn_test: "快速测试"
  }
};

let lang = localStorage.getItem('llmoo_dash_lang') || 'en';
let activeTestModel = '';

function t(k) { return (I18N[lang] && I18N[lang][k]) || I18N.en[k] || k; }

function applyLang() {
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.getAttribute('data-i18n');
    if (I18N[lang][k]) el.textContent = I18N[lang][k];
  });
  document.getElementById('lang-btn').textContent = (lang === 'en') ? '中文' : 'EN';
}

function toggleLang() {
  lang = (lang === 'en') ? 'zh' : 'en';
  localStorage.setItem('llmoo_dash_lang', lang);
  applyLang();
  refreshAll();
}

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}

function fmtBytes(b) {
  if (!b || b <= 0) return '0 B';
  if (b >= 1073741824) return (b / 1073741824).toFixed(2) + ' GiB';
  if (b >= 1048576) return (b / 1048576).toFixed(2) + ' MiB';
  if (b >= 1024) return (b / 1024).toFixed(1) + ' KiB';
  return b + ' B';
}

function fmtMMSS(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
}

function fmtDur(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return h + 'h ' + String(m).padStart(2, '0') + 'm';
  return m + 'm ' + String(s).padStart(2, '0') + 's';
}

function escHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  const txt = await res.text();
  let data = {};
  try { data = JSON.parse(txt); } catch (_) { data = { raw: txt }; }
  if (!res.ok) throw new Error((data.error && data.error.message) || data.error || ('HTTP ' + res.status));
  return data;
}

async function loadPresets() {
  try {
    const data = await apiJson('/api/v1/arch_presets');
    const sel = document.getElementById('load-oom-preset');
    const prev = sel.value;
    sel.innerHTML = '<option value="">(Auto-detect from model metadata)</option>';
    (data.files || []).forEach(f => {
      const opt = document.createElement('option');
      opt.value = f.path;
      opt.textContent = f.name + ' [' + f.source + ']';
      sel.appendChild(opt);
    });
    if (prev) sel.value = prev;
  } catch (_) {}
}

async function refreshAll() {
  try {
    const [health, mlist] = await Promise.all([
      apiJson('/api/v1/health'),
      apiJson('/api/v1/models')
    ]);
    document.getElementById('st-backend').textContent = health.backend || 'UNKNOWN';
    document.getElementById('st-pid-port').textContent = 'PID ' + health.pid + ' · ' + health.host + ':' + health.port;
    document.getElementById('server-meta').textContent =
      'http://' + health.host + ':' + health.port + ' · PID ' + health.pid + ' · ' + (health.backend || '');
    document.getElementById('st-active').textContent = health.active_models;
    document.getElementById('st-total-loaded').textContent = health.loaded_models + ' loaded total';
    document.getElementById('st-idle').textContent = health.idle_models;
    document.getElementById('st-pinned').textContent = health.pinned_models + ' pinned';
    document.getElementById('st-vram').textContent = fmtBytes(health.total_vram_bytes);
    document.getElementById('st-vram-split').textContent =
      'W ' + fmtBytes(health.total_weight_bytes) + ' · C ' + fmtBytes(health.total_cache_bytes);
    document.getElementById('st-ttl').textContent = fmtDur(health.default_ttl_seconds);
    document.getElementById('st-uptime').textContent = 'Uptime ' + fmtDur(health.uptime_sec);

    const ttlInput = document.getElementById('default-ttl-input');
    if (document.activeElement !== ttlInput) {
      ttlInput.value = health.default_ttl_seconds;
    }

    renderModels(mlist.models || []);
  } catch (err) {
    document.getElementById('server-meta').textContent = 'Disconnected: ' + err.message;
  }
}

function renderModels(models) {
  const tb = document.getElementById('models-tbody');
  if (!models.length) {
    tb.innerHTML = '<tr><td colspan="6" class="empty-state">' + escHtml(t('no_models')) + '</td></tr>';
    return;
  }
  tb.innerHTML = models.map(m => {
    let badge = '';
    if (m.status === 'active') {
      badge = '<span class="badge badge-active">Active · ' + m.active_leases + ' client' + (m.active_leases > 1 ? 's' : '') + '</span>';
    } else if (m.status === 'pinned') {
      badge = '<span class="badge badge-pinned">Pinned</span>';
    } else {
      badge = '<span class="badge badge-idle">Idle Cache · ' + fmtMMSS(m.remaining_ttl_sec) + '</span>';
    }
    const pids = (m.client_pids && m.client_pids.length)
      ? m.client_pids.map((p, i) => '<div class="mono">' + p + (m.client_cmds && m.client_cmds[i] ? ' <span style="color:var(--muted)">(' + escHtml(m.client_cmds[i]) + ')</span>' : '') + '</div>').join('')
      : '<span style="color:var(--muted)">—</span>';
    const midAttr = escHtml(m.model_id);
    const midJs = JSON.stringify(m.model_id);
    return '<tr>'
      + '<td><div style="font-weight:600">' + midAttr + '</div>'
      + '<div class="mono" style="font-size:11px;color:var(--muted)">' + escHtml(m.arch) + ' · ctx=' + m.n_ctx + (m.has_mtp ? ' · MTP' : '') + '</div>'
      + '<div class="mono" style="font-size:11px;color:var(--muted);max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="' + escHtml(m.model_path) + '">' + escHtml(m.model_path) + '</div></td>'
      + '<td>' + badge + '<div style="font-size:11px;color:var(--muted);margin-top:3px">TTL: ' + fmtDur(m.ttl_seconds) + '</div></td>'
      + '<td>' + pids + '</td>'
      + '<td class="mono">' + fmtBytes(m.vram_bytes) + '<div style="font-size:11px;color:var(--muted)">W ' + fmtBytes(m.weight_bytes) + ' + C ' + fmtBytes(m.cache_bytes) + '</div></td>'
      + '<td class="mono">' + (m.request_count || 0) + '</td>'
      + '<td><div class="actions">'
      + '<button class="btn btn-sm" onclick=\'togglePin(' + midJs + ',' + (!m.pinned) + ')\'>' + escHtml(m.pinned ? t('btn_unpin') : t('btn_pin')) + '</button>'
      + '<button class="btn btn-sm" onclick=\'resetTtl(' + midJs + ')\'>' + escHtml(t('btn_reset_ttl')) + '</button>'
      + '<button class="btn btn-sm" onclick=\'openTestDrawer(' + midJs + ')\'>' + escHtml(t('btn_test')) + '</button>'
      + '<button class="btn btn-danger btn-sm" onclick=\'unloadModel(' + midJs + ')\'>' + escHtml(t('btn_unload')) + '</button>'
      + '</div></td>'
      + '</tr>';
  }).join('');
}

async function loadModel() {
  const modelPath = document.getElementById('load-model-path').value.trim();
  const oomPath = document.getElementById('load-oom-preset').value.trim();
  const maxCtx = parseInt(document.getElementById('load-max-ctx').value, 10) || 4096;
  const pin = document.getElementById('load-pin').checked;
  if (!modelPath) { toast('Please enter a model path'); return; }
  toast('Loading model...');
  try {
    const res = await apiJson('/api/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_path: modelPath, oom_path: oomPath, max_ctx: maxCtx, pin: pin })
    });
    toast((res.reused ? 'Reused cached: ' : 'Loaded: ') + res.model_id);
    refreshAll();
  } catch (err) {
    toast('Load error: ' + err.message);
  }
}

async function togglePin(modelId, pinned) {
  try {
    await apiJson('/api/v1/models/pin', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId, pinned: pinned })
    });
    toast((pinned ? 'Pinned: ' : 'Unpinned: ') + modelId);
    refreshAll();
  } catch (err) { toast('Error: ' + err.message); }
}

async function resetTtl(modelId) {
  try {
    await apiJson('/api/v1/models/ttl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId, reset_timer: true })
    });
    toast('TTL timer reset: ' + modelId);
    refreshAll();
  } catch (err) { toast('Error: ' + err.message); }
}

async function updateDefaultTtl() {
  const sec = parseInt(document.getElementById('default-ttl-input').value, 10);
  if (!sec || sec < 1) return;
  try {
    await apiJson('/api/v1/models/ttl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ttl_seconds: sec })
    });
    toast('Default TTL updated to ' + sec + 's');
    refreshAll();
  } catch (err) { toast('Error: ' + err.message); }
}

async function unloadModel(modelId) {
  try {
    await apiJson('/api/v1/models/unload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId, force: true })
    });
    toast('Unloaded: ' + modelId);
    refreshAll();
  } catch (err) { toast('Error: ' + err.message); }
}

async function unloadAllIdle() {
  try {
    const res = await apiJson('/api/v1/models/unload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ all_idle: true })
    });
    toast('Unloaded ' + (res.unloaded_count || 0) + ' idle model(s)');
    refreshAll();
  } catch (err) { toast('Error: ' + err.message); }
}

function openTestDrawer(modelId) {
  activeTestModel = modelId;
  document.getElementById('test-model-id').textContent = modelId;
  document.getElementById('test-drawer').classList.add('open');
  document.getElementById('test-output').textContent = '';
}

function closeTestDrawer() {
  document.getElementById('test-drawer').classList.remove('open');
}

async function runQuickTest() {
  if (!activeTestModel) return;
  const prompt = document.getElementById('test-prompt').value;
  const maxTokens = parseInt(document.getElementById('test-max-tokens').value, 10) || 48;
  const mode = document.getElementById('test-mode').value;
  const outEl = document.getElementById('test-output');
  outEl.textContent = 'Running...';
  try {
    let data;
    if (mode === 'chat') {
      data = await apiJson('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: activeTestModel,
          messages: [{ role: 'user', content: prompt }],
          max_tokens: maxTokens,
          temperature: 0
        })
      });
      const txt = data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : '';
      const tm = data.timings || {};
      outEl.textContent = txt + '\n\n---\n[prefill: ' + (tm.prefill_ms || 0) + ' ms (' + (tm.prefill_tps || 0) + ' tok/s), decode: ' + (tm.decode_ms || 0) + ' ms (' + (tm.decode_tps || 0) + ' tok/s)]';
    } else {
      data = await apiJson('/v1/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: activeTestModel,
          prompt: prompt,
          max_tokens: maxTokens,
          temperature: 0
        })
      });
      const txt = data.choices && data.choices[0] ? data.choices[0].text : '';
      const tm = data.timings || {};
      outEl.textContent = txt + '\n\n---\n[prefill: ' + (tm.prefill_ms || 0) + ' ms (' + (tm.prefill_tps || 0) + ' tok/s), decode: ' + (tm.decode_ms || 0) + ' ms (' + (tm.decode_tps || 0) + ' tok/s)]';
    }
    refreshAll();
  } catch (err) {
    outEl.textContent = 'Error: ' + err.message;
  }
}

applyLang();
loadPresets();
refreshAll();
setInterval(refreshAll, 2000);
</script>
</body>
</html>
)LLMOO_DASH";

} // namespace llmoo
