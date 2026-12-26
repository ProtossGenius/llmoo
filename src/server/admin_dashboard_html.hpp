#pragma once

namespace llmoo {

// Self-contained zero-CDN dark-theme Admin Console for llmoo_server (GET /admin).
// Features:
// - Navigation switcher to AI 工作台 (/chat) & bilingual EN/ZH toggle
// - Prominent KV Cache status banner ("KV 缓存: 默认关闭 (OFF)") + live runtime toggle button
// - Live table of Currently Loaded Models (ID, Category, Arch, Backend, VRAM/Weight MiB,
//   Active Inflight, Client PIDs, Idle TTL countdown, Pin/Unpin, Reset TTL, Quick Test, Unload, Unload All Idle)
// - Local Model Catalog panel from --models-dir with 1-click "加载到显存" & "在工作台打开" buttons
// - Manual Load Model (.oom preset picker) + Quick Test drawer
inline constexpr const char* kAdminDashboardHtml = R"LLMOO_DASH(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llmoo_server · 模型管理后台 (Admin)</title>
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
  --cyan: #06b6d4;
  --red: #ef4444;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
a { color: inherit; text-decoration: none; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
}
.wrap {
  max-width: 1340px;
  margin: 0 auto;
  padding: 18px 22px 48px;
}
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 18px;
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
.brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
.brand small { color: var(--muted); font-size: 12px; }
.hdr-controls {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
}
.nav-pills {
  display: inline-flex;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 3px;
  gap: 4px;
}
.nav-pill {
  padding: 5px 11px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--muted);
  transition: background 0.15s, color 0.15s;
}
.nav-pill:hover { background: var(--surface2); color: var(--text); }
.nav-pill.active {
  background: linear-gradient(135deg, rgba(37,99,235,0.32), rgba(6,182,212,0.22));
  border: 1px solid rgba(59,130,246,0.45);
  color: #fff;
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
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
button, select, input, textarea { font-family: inherit; font-size: 13px; }
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  background: var(--surface2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 6px 12px;
  cursor: pointer;
  font-weight: 500;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover:not(:disabled) { background: #22304a; border-color: #3a4e73; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: #2563eb; border-color: #3b82f6; color: #fff; }
.btn-primary:hover:not(:disabled) { background: #1d4ed8; }
.btn-danger {
  background: rgba(239, 68, 68, 0.15);
  border-color: rgba(239, 68, 68, 0.45);
  color: #fca5a5;
}
.btn-danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.28); }
.btn-sm { padding: 4px 9px; font-size: 12px; }

/* KV Cache Status Banner */
.kv-banner {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 12px 16px;
  border-radius: 11px;
  background: var(--surface);
  border: 1px solid var(--border);
  margin-bottom: 16px;
}
.kv-banner.kv-on {
  border-color: rgba(34, 197, 94, 0.45);
  background: rgba(34, 197, 94, 0.07);
}
.kv-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.kv-title { font-weight: 700; font-size: 14px; }
.kv-sub { font-size: 12px; color: var(--muted); font-family: var(--mono); }

.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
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
.stat-val { font-size: 20px; font-weight: 700; font-family: var(--mono); color: var(--text); }
.stat-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 18px;
}
.panel-hdr {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}
.panel-hdr h2 { margin: 0; font-size: 15px; font-weight: 600; }

.filter-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
.ftab {
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--muted);
  cursor: pointer;
  font-size: 12px;
  font-weight: 600;
}
.ftab.active { background: rgba(59,130,246,0.2); border-color: var(--accent); color: #dbeafe; }

.form-grid {
  display: grid;
  grid-template-columns: 2.2fr 1.4fr 0.7fr auto;
  gap: 10px;
  align-items: end;
}
@media (max-width: 860px) { .form-grid { grid-template-columns: 1fr; } }
.field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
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
.field input:focus, .field select:focus, .field textarea:focus { border-color: var(--accent); }
.check-row {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-right: 10px;
  color: var(--muted);
  font-size: 13px;
}

.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td {
  text-align: left;
  padding: 10px 9px;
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
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
}
.badge-active { background: rgba(34, 197, 94, 0.14); border: 1px solid rgba(34, 197, 94, 0.4); color: #86efac; }
.badge-idle   { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.4); color: #fcd34d; }
.badge-pinned { background: rgba(168, 85, 247, 0.16); border: 1px solid rgba(168, 85, 247, 0.45); color: #d8b4fe; }
.badge-slate  { background: rgba(148, 163, 184, 0.14); border: 1px solid rgba(148, 163, 184, 0.35); color: #cbd5e1; }
.badge-llm    { background: rgba(59, 130, 246, 0.15); border: 1px solid rgba(59, 130, 246, 0.4); color: #93c5fd; }
.badge-image  { background: rgba(236, 72, 153, 0.15); border: 1px solid rgba(236, 72, 153, 0.4); color: #f9a8d4; }
.badge-video  { background: rgba(6, 182, 212, 0.15); border: 1px solid rgba(6, 182, 212, 0.4); color: #67e8f9; }
.badge-tts    { background: rgba(168, 85, 247, 0.15); border: 1px solid rgba(168, 85, 247, 0.4); color: #d8b4fe; }

.actions { display: flex; flex-wrap: wrap; gap: 6px; }
.empty-state { text-align: center; padding: 24px 12px; color: var(--muted); }
.helpers-strip {
  margin-top: 10px;
  padding: 9px 12px;
  border-radius: 8px;
  background: var(--bg);
  border: 1px solid var(--border);
  font-size: 12px;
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
.ttl-bar { display: inline-flex; align-items: center; gap: 6px; }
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
        <h1>llmoo_server <span style="font-weight:400;color:var(--muted)" data-i18n="subtitle">模型管理后台 (Admin)</span></h1>
        <small id="server-meta">Connecting...</small>
      </div>
    </div>
    <div class="hdr-controls">
      <nav class="nav-pills" aria-label="Portal Navigation">
        <a class="nav-pill" href="/chat">💬 AI 工作台 (Chat &amp; 多模态)</a>
        <a class="nav-pill active" href="/admin">🖥️ 模型管理后台 (Admin)</a>
      </nav>
      <span class="pill-live"><span class="dot"></span><span id="live-status" data-i18n="live">Live · 2s</span></span>
      <div class="ttl-bar">
        <span style="color:var(--muted);font-size:12px" data-i18n="default_ttl">Default TTL(s):</span>
        <input id="default-ttl-input" type="number" min="1" value="900">
        <button class="btn btn-sm" onclick="updateDefaultTtl()" data-i18n="apply">Apply</button>
      </div>
      <button class="btn btn-sm" onclick="refreshAll()" data-i18n="refresh">Refresh</button>
      <button class="btn btn-sm" id="lang-btn" onclick="toggleLang()">EN</button>
    </div>
  </header>

  <!-- Prominent KV Cache Status Indicator & Runtime Toggle -->
  <section id="kv-banner" class="kv-banner">
    <div class="kv-left">
      <span id="kv-pill" class="badge badge-slate">OFF</span>
      <div>
        <div id="kv-label" class="kv-title">KV 缓存: 默认关闭 (OFF)</div>
        <div id="kv-desc" class="kv-sub">每次请求自动 reset_caches()，零磁盘前缀读写 (Stateless Clean)</div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
      <div class="ttl-bar" title="Global Default Max Prompt Tokens">
        <span style="color:var(--muted);font-size:12px">默认 Prompt 上限:</span>
        <input id="default-prompt-limit-input" type="number" min="64" max="262144" value="4096" style="width:82px">
        <button class="btn btn-sm" onclick="updateDefaultPromptLimit()">保存</button>
      </div>
      <input id="kv-dir-input" type="text" value="/tmp/llmoo_kv_cache" style="width:210px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-family:var(--mono);font-size:12px" title="KV Cache Directory">
      <button id="kv-toggle-btn" class="btn btn-sm" onclick="toggleKvCache()">开启 KV 缓存 (ON)</button>
    </div>
  </section>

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

  <!-- Live Table of Currently Loaded Models -->
  <section class="panel">
    <div class="panel-hdr">
      <h2 data-i18n="models_title">当前已加载模型 (Resident &amp; Idle-Cached Models)</h2>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <a class="btn btn-primary btn-sm" href="/chat">💬 返回 AI 工作台 (/chat)</a>
        <button class="btn btn-danger btn-sm" onclick="unloadAllIdle()" data-i18n="unload_all_idle">Unload All Idle</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-i18n="col_model">Model ID</th>
            <th data-i18n="col_cat">Category</th>
            <th data-i18n="col_arch">Arch / Backend</th>
            <th data-i18n="col_vram">VRAM / Weight MiB</th>
            <th data-i18n="col_inflight">Active Inflight / PIDs</th>
            <th data-i18n="col_status">Status / Idle TTL</th>
            <th data-i18n="col_actions">Actions</th>
          </tr>
        </thead>
        <tbody id="models-tbody">
          <tr><td colspan="7" class="empty-state">Loading...</td></tr>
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
        <div class="field" style="width:130px">
          <label data-i18n="lbl_max_tokens">Max Tokens</label>
          <input id="test-max-tokens" type="number" min="1" max="32768" value="1024">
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

  <!-- Local Model Catalog Panel (--models-dir) -->
  <section class="panel">
    <div class="panel-hdr">
      <div>
        <h2 data-i18n="catalog_title">本地模型目录 (Local Model Catalog · --models-dir)</h2>
        <div id="catalog-dir-lbl" class="mono" style="font-size:11.5px;color:var(--muted);margin-top:2px">Scanning...</div>
      </div>
      <div class="filter-tabs">
        <button class="ftab active" data-f="all" onclick="setCatalogFilter('all')">全部</button>
        <button class="ftab" data-f="llm" onclick="setCatalogFilter('llm')">💬 LLM</button>
        <button class="ftab" data-f="image" onclick="setCatalogFilter('image')">🎨 Image</button>
        <button class="ftab" data-f="video" onclick="setCatalogFilter('video')">🎬 Video</button>
        <button class="ftab" data-f="tts" onclick="setCatalogFilter('tts')">🎙️ TTS</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型名称</th>
            <th>分类</th>
            <th>文件大小</th>
            <th>Prompt 上限 (Tokens)</th>
            <th>自动配对组件 (Companions)</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody id="catalog-tbody">
          <tr><td colspan="7" class="empty-state">Scanning --models-dir...</td></tr>
        </tbody>
      </table>
    </div>
    <div id="helpers-strip" class="helpers-strip" style="display:none"></div>
  </section>

  <!-- Manual Load Model Path Panel -->
  <section class="panel">
    <div class="panel-hdr">
      <h2 data-i18n="load_title">手动加载指定路径模型 (Load Custom Model Path)</h2>
      <span style="color:var(--muted);font-size:12px" data-i18n="api_hint">OpenAI: /v1/chat/completions · /v1/images/generations · /v1/videos/generations · /v1/audio/speech</span>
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
        <button class="btn btn-primary" onclick="loadModel()" data-i18n="load_btn">加载到显存</button>
      </div>
    </div>
  </section>
</div>
<div id="toast" class="toast"></div>

<script>
const I18N = {
  zh: {
    subtitle: "模型管理后台 (Admin)",
    live: "实时 · 2秒刷新",
    default_ttl: "默认空闲 TTL(秒):",
    apply: "应用",
    refresh: "刷新",
    stat_backend: "计算后端",
    stat_active: "活跃模型",
    stat_idle: "空闲缓存",
    stat_vram: "常驻显存",
    stat_ttl: "默认空闲 TTL",
    load_title: "手动加载指定路径模型",
    unload_all_idle: "Unload All Idle",
    lbl_model_path: "模型路径（GGUF / Safetensors 目录 / Llama2C .bin / .llmoo）",
    lbl_oom_preset: "可选 .oom 架构预设（$LLMOO_ARCH / 本地 arch/）",
    lbl_max_ctx: "最大上下文",
    pin: "常驻固定",
    load_btn: "加载到显存",
    models_title: "当前已加载模型 (Resident & Idle-Cached Models)",
    catalog_title: "本地模型目录 (Local Model Catalog · --models-dir)",
    api_hint: "OpenAI: /v1/chat/completions · /v1/images/generations · /v1/videos/generations · /v1/audio/speech",
    col_model: "模型 ID",
    col_cat: "类别",
    col_arch: "架构 / 后端",
    col_vram: "显存 / 权重 MiB",
    col_inflight: "并发请求 / 客户端 PID",
    col_status: "状态 / Idle TTL",
    col_actions: "操作",
    quick_test: "Quick Test",
    close: "关闭",
    lbl_prompt: "提示词",
    lbl_max_tokens: "最大 Token",
    lbl_endpoint: "模式",
    run_test: "运行",
    no_models: "当前尚无已加载模型。可在下方本地模型目录一键点击「加载到显存」，或在 /chat 对话时按需自动加载。",
    btn_pin: "Pin",
    btn_unpin: "Unpin",
    btn_reset_ttl: "Reset TTL",
    btn_unload: "Unload",
    btn_test: "Quick Test"
  },
  en: {
    subtitle: "Loaded-Models Admin Console",
    live: "Live · 2s",
    default_ttl: "Default TTL(s):",
    apply: "Apply",
    refresh: "Refresh",
    stat_backend: "Backend Device",
    stat_active: "Active Models",
    stat_idle: "Idle Cached",
    stat_vram: "Resident VRAM",
    stat_ttl: "Default Idle TTL",
    load_title: "Load Custom Model Path into Shared Pool",
    unload_all_idle: "Unload All Idle",
    lbl_model_path: "Model Path (GGUF / Safetensors dir / Llama2C .bin / .llmoo)",
    lbl_oom_preset: "Optional .oom Architecture Preset ($LLMOO_ARCH / local)",
    lbl_max_ctx: "Max Context",
    pin: "Pin",
    load_btn: "Load",
    models_title: "Currently Loaded Models (Zero-Cost Cross-Process Reuse)",
    catalog_title: "Local Model Catalog (--models-dir)",
    api_hint: "OpenAI: /v1/chat/completions · /v1/images/generations · /v1/videos/generations · /v1/audio/speech",
    col_model: "Model ID",
    col_cat: "Category",
    col_arch: "Arch / Backend",
    col_vram: "VRAM / Weight MiB",
    col_inflight: "Active Inflight / PIDs",
    col_status: "Status / Idle TTL",
    col_actions: "Actions",
    quick_test: "Quick Test",
    close: "Close",
    lbl_prompt: "Prompt",
    lbl_max_tokens: "Max Tokens",
    lbl_endpoint: "Mode",
    run_test: "Run",
    no_models: "No models loaded yet. Click '加载到显存' in the catalog below or select a model in /chat to auto-load.",
    btn_pin: "Pin",
    btn_unpin: "Unpin",
    btn_reset_ttl: "Reset TTL",
    btn_unload: "Unload",
    btn_test: "Quick Test"
  }
};

let lang = localStorage.getItem('llmoo_dash_lang') || 'zh';
let activeTestModel = '';
let catalogFilter = 'all';
let lastCatalog = { models_dir: '', models: [], helpers: [] };
let lastLoadedModels = [];
let lastPromptLimits = { default_max_prompt_tokens: 4096, per_model: {}, effective_models: [] };
let kvEnabled = false;

function t(k) { return (I18N[lang] && I18N[lang][k]) || I18N.zh[k] || k; }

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
  if (b >= 1048576) return (b / 1048576).toFixed(1) + ' MiB';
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

function catBadge(cat) {
  if (cat === 'image') return '<span class="badge badge-image">🎨 Image</span>';
  if (cat === 'video') return '<span class="badge badge-video">🎬 Video</span>';
  if (cat === 'tts')   return '<span class="badge badge-tts">🎙️ TTS</span>';
  return '<span class="badge badge-llm">💬 LLM</span>';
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

function renderKvStatus(kv) {
  kvEnabled = !!kv.enabled;
  const banner = document.getElementById('kv-banner');
  const pill = document.getElementById('kv-pill');
  const lbl = document.getElementById('kv-label');
  const desc = document.getElementById('kv-desc');
  const btn = document.getElementById('kv-toggle-btn');
  const inp = document.getElementById('kv-dir-input');

  banner.classList.toggle('kv-on', kvEnabled);
  if (document.activeElement !== inp && kv.configured_dir) {
    inp.value = kv.configured_dir;
  }
  if (kvEnabled) {
    pill.className = 'badge badge-active';
    pill.textContent = 'ON';
    lbl.textContent = 'KV 缓存: 已开启 (ON)';
    desc.textContent = 'Disk Prefix Cache Dir: ' + (kv.cache_dir || kv.configured_dir || '/tmp/llmoo_kv_cache');
    btn.textContent = '关闭 KV 缓存 (OFF)';
  } else {
    pill.className = 'badge badge-slate';
    pill.textContent = 'OFF';
    lbl.textContent = 'KV 缓存: 默认关闭 (OFF)';
    desc.textContent = '每次请求自动 reset_caches()，零磁盘前缀读写 (Zero Disk KV Reads/Writes)';
    btn.textContent = '开启 KV 缓存 (ON)';
  }
}

async function toggleKvCache() {
  const dir = document.getElementById('kv-dir-input').value.trim() || '/tmp/llmoo_kv_cache';
  try {
    const res = await apiJson('/api/v1/kv_cache/toggle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: !kvEnabled, cache_dir: dir })
    });
    renderKvStatus(res);
    toast(res.enabled ? ('KV 缓存已开启: ' + res.cache_dir) : 'KV 缓存已关闭 (OFF)');
  } catch (err) {
    toast('KV 切换失败: ' + err.message);
  }
}

async function updateDefaultPromptLimit() {
  const lim = parseInt(document.getElementById('default-prompt-limit-input').value, 10);
  if (!lim || lim < 64) { toast('Prompt 上限至少为 64'); return; }
  try {
    const res = await apiJson('/api/v1/prompt_limits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ default_max_prompt_tokens: lim })
    });
    lastPromptLimits = res;
    toast('全局默认 Prompt 上限已更新为 ' + res.default_max_prompt_tokens + ' tokens');
    renderCatalog();
  } catch (err) { toast('更新失败: ' + err.message); }
}

async function saveModelPromptLimit(modelId, inputId) {
  const inp = document.getElementById(inputId);
  if (!inp) return;
  const lim = parseInt(inp.value, 10);
  if (!lim || lim < 64) { toast('Prompt 上限至少为 64'); return; }
  try {
    const res = await apiJson('/api/v1/prompt_limits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelId, max_prompt_tokens: lim })
    });
    lastPromptLimits = res;
    toast(modelId + ' Prompt 上限已设为 ' + lim + ' tokens');
    refreshAll();
  } catch (err) { toast('保存失败: ' + err.message); }
}

function getEffectivePromptLimit(modelId) {
  const eff = (lastPromptLimits.effective_models || []).find(e => e.model === modelId);
  if (eff && eff.max_prompt_tokens) return eff.max_prompt_tokens;
  if (lastPromptLimits.per_model && lastPromptLimits.per_model[modelId]) return lastPromptLimits.per_model[modelId];
  return lastPromptLimits.default_max_prompt_tokens || 4096;
}

async function refreshAll() {
  try {
    const [health, mlist, kv, cat, pl] = await Promise.all([
      apiJson('/api/v1/health'),
      apiJson('/api/v1/models'),
      apiJson('/api/v1/kv_cache/status'),
      apiJson('/api/v1/catalog'),
      apiJson('/api/v1/prompt_limits')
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

    lastPromptLimits = pl || lastPromptLimits;
    const plInput = document.getElementById('default-prompt-limit-input');
    if (plInput && document.activeElement !== plInput) {
      plInput.value = lastPromptLimits.default_max_prompt_tokens || 4096;
    }

    renderKvStatus(kv);
    lastLoadedModels = mlist.models || [];
    renderModels(lastLoadedModels);
    lastCatalog = cat || { models_dir: '', models: [], helpers: [] };
    renderCatalog();
  } catch (err) {
    document.getElementById('server-meta').textContent = 'Disconnected: ' + err.message;
  }
}

function renderModels(models) {
  const tb = document.getElementById('models-tbody');
  if (!models.length) {
    tb.innerHTML = '<tr><td colspan="7" class="empty-state">' + escHtml(t('no_models')) + '</td></tr>';
    return;
  }
  tb.innerHTML = models.map(m => {
    let badge = '';
    if (m.status === 'active') {
      badge = '<span class="badge badge-active">Active · ' + m.active_leases + ' client' + (m.active_leases > 1 ? 's' : '') + '</span>';
    } else if (m.status === 'pinned') {
      badge = '<span class="badge badge-pinned">Pinned</span>';
    } else {
      badge = '<span class="badge badge-idle">Idle · ' + fmtMMSS(m.remaining_ttl_sec) + '</span>';
    }
    const inflight = m.active_inflight || 0;
    const pids = (m.client_pids && m.client_pids.length)
      ? m.client_pids.map((p, i) => '<div class="mono" style="font-size:11px">' + p + (m.client_cmds && m.client_cmds[i] ? ' <span style="color:var(--muted)">(' + escHtml(m.client_cmds[i]) + ')</span>' : '') + '</div>').join('')
      : '';
    const midAttr = escHtml(m.model_id);
    const midJs = JSON.stringify(m.model_id);
    const cat = m.category || 'llm';
    const chatHref = '/chat?category=' + encodeURIComponent(cat) + '&model=' + encodeURIComponent(m.model_id);
    return '<tr>'
      + '<td><div style="font-weight:600">' + midAttr + '</div>'
      + '<div class="mono" style="font-size:11px;color:var(--muted);max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="' + escHtml(m.model_path) + '">' + escHtml(m.model_path) + '</div></td>'
      + '<td>' + catBadge(cat) + '</td>'
      + '<td class="mono"><div style="font-weight:600">' + escHtml(m.arch || 'auto') + '</div>'
      + '<div style="font-size:11px;color:var(--muted)">' + escHtml(m.backend || '') + (m.n_ctx ? (' · ctx=' + m.n_ctx) : '') + (m.has_mtp ? ' · MTP' : '') + '</div></td>'
      + '<td class="mono">' + fmtBytes(m.vram_bytes) + '<div style="font-size:11px;color:var(--muted)">W ' + fmtBytes(m.weight_bytes) + ' + C ' + fmtBytes(m.cache_bytes) + '</div></td>'
      + '<td><div class="mono">' + inflight + ' inflight · ' + (m.request_count || 0) + ' reqs</div>' + pids + '</td>'
      + '<td>' + badge + '<div style="font-size:11px;color:var(--muted);margin-top:3px">TTL: ' + fmtDur(m.ttl_seconds) + '</div></td>'
      + '<td><div class="actions">'
      + '<a class="btn btn-sm" href="' + chatHref + '">💬 使用</a>'
      + (m.kind === 'media_pipeline' ? '' :
         '<button class="btn btn-sm" onclick=\'togglePin(' + midJs + ',' + (!m.pinned) + ')\'>' + escHtml(m.pinned ? t('btn_unpin') : t('btn_pin')) + '</button>'
         + '<button class="btn btn-sm" onclick=\'resetTtl(' + midJs + ')\'>' + escHtml(t('btn_reset_ttl')) + '</button>'
         + '<button class="btn btn-sm" onclick=\'openTestDrawer(' + midJs + ')\'>' + escHtml(t('btn_test')) + '</button>')
      + '<button class="btn btn-danger btn-sm" onclick=\'unloadModel(' + midJs + ')\'>' + escHtml(t('btn_unload')) + '</button>'
      + '</div></td>'
      + '</tr>';
  }).join('');
}

function setCatalogFilter(f) {
  catalogFilter = f;
  document.querySelectorAll('.ftab').forEach(b => b.classList.toggle('active', b.dataset.f === f));
  renderCatalog();
}

function renderCatalog() {
  const dirLbl = document.getElementById('catalog-dir-lbl');
  dirLbl.textContent = lastCatalog.models_dir
    ? ('目录: ' + lastCatalog.models_dir)
    : '未指定 --models-dir (启动时传 --models-dir <dir> 或设置 $LLMOO_MODELS_DIR)';

  const models = (lastCatalog.models || []).filter(m => catalogFilter === 'all' || m.category === catalogFilter);
  const tb = document.getElementById('catalog-tbody');
  // Avoid clobbering an active inline per-model prompt limit edit while 2s poll ticks
  if (document.activeElement && document.activeElement.id && document.activeElement.id.startsWith('cat-pl-')) {
    return;
  }
  if (!models.length) {
    tb.innerHTML = '<tr><td colspan="7" class="empty-state">当前分类下暂无本地模型文件 (.gguf / .safetensors / .llmooc)</td></tr>';
  } else {
    tb.innerHTML = models.map((m, idx) => {
      const comp = m.companions || {};
      const pairs = [];
      if (comp.t5_name) pairs.push('T5: ' + comp.t5_name);
      if (comp.vae_name) pairs.push('VAE: ' + comp.vae_name);
      if (comp.vocoder_name) pairs.push('Vocoder: ' + comp.vocoder_name);
      const compHtml = pairs.length
        ? '<span style="font-size:11.5px;color:#93c5fd">' + escHtml(pairs.join(' + ')) + '</span>'
        : '<span style="color:var(--muted)">—</span>';
      const statusHtml = m.loaded
        ? '<span class="badge badge-active">[已加载]</span>'
        : '<span class="badge badge-slate">未加载</span>';
      const pathJs = JSON.stringify(m.path || '');
      const idJs = JSON.stringify(m.id || '');
      const catJs = JSON.stringify(m.category || 'llm');
      const chatHref = '/chat?category=' + encodeURIComponent(m.category || 'llm') + '&model=' + encodeURIComponent(m.id || '');
      const actBtn = m.loaded
        ? '<a class="btn btn-primary btn-sm" href="' + chatHref + '">💬 在工作台打开</a>'
        : '<button class="btn btn-primary btn-sm" onclick=\'loadCatalogModel(' + pathJs + ',' + idJs + ',' + catJs + ')\'>⚡ 加载到显存</button>';
      const plVal = getEffectivePromptLimit(m.id);
      const inpId = 'cat-pl-' + idx;
      const inpIdJs = JSON.stringify(inpId);
      return '<tr>'
        + '<td><div style="font-weight:600">' + escHtml(m.name) + '</div>'
        + '<div class="mono" style="font-size:11px;color:var(--muted);max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="' + escHtml(m.path) + '">' + escHtml(m.path) + '</div></td>'
        + '<td>' + catBadge(m.category) + '</td>'
        + '<td class="mono">' + fmtBytes(m.size_bytes) + '</td>'
        + '<td><div class="ttl-bar"><input id="' + inpId + '" type="number" min="64" max="262144" value="' + plVal + '" style="width:78px">'
        + '<button class="btn btn-sm" onclick=\'saveModelPromptLimit(' + idJs + ',' + inpIdJs + ')\'>保存</button></div></td>'
        + '<td>' + compHtml + '</td>'
        + '<td>' + statusHtml + '</td>'
        + '<td><div class="actions">' + actBtn + '</div></td>'
        + '</tr>';
    }).join('');
  }

  const hStrip = document.getElementById('helpers-strip');
  const helpers = lastCatalog.helpers || [];
  if (helpers.length) {
    hStrip.style.display = 'block';
    hStrip.innerHTML = '<strong>已自动识别配套辅助权重 (已从独立 LLM 列表排除，自动用于文生图/文生视频/TTS):</strong> '
      + helpers.map(h => '<span class="mono" style="color:var(--text)">' + escHtml(h.name) + '</span> [' + escHtml(h.role) + ', ' + fmtBytes(h.size_bytes) + ']').join(' · ');
  } else {
    hStrip.style.display = 'none';
  }
}

async function loadCatalogModel(modelPath, modelId, category) {
  if (!modelPath) return;
  toast('正在加载 ' + modelId + ' 到显存...');
  try {
    const res = await apiJson('/api/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_path: modelPath, model_id: modelId, category: category })
    });
    toast((res.reused ? '已复用缓存: ' : '已加载到显存: ') + (res.model_id || modelId));
    refreshAll();
  } catch (err) {
    toast('加载失败: ' + err.message);
  }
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
  const m = lastLoadedModels.find(x => x.model_id === modelId);
  const mtInp = document.getElementById('test-max-tokens');
  if (mtInp) {
    const cap = (m && m.n_ctx > 0) ? Math.min(32768, m.n_ctx) : 32768;
    mtInp.max = cap;
    mtInp.value = Math.min(1024, Math.max(64, Math.floor(cap / 2)));
  }
  document.getElementById('test-drawer').classList.add('open');
  document.getElementById('test-output').textContent = '';
}

function closeTestDrawer() {
  document.getElementById('test-drawer').classList.remove('open');
}

async function runQuickTest() {
  if (!activeTestModel) return;
  const prompt = document.getElementById('test-prompt').value;
  const maxTokens = parseInt(document.getElementById('test-max-tokens').value, 10) || 1024;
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
