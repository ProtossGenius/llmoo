#pragma once

namespace llmoo {

// Self-contained zero-CDN dark-theme Unified Multimodal Chat & Generation Workspace
// Served at GET / and GET /chat on llmoo_server.
// Modeled after Open WebUI; desktop + mobile responsive; supports:
// - Navigation between AI 工作台 (/chat) and 模型管理后台 (/admin)
// - Category selector: LLM 对话 | 文生图 | 文生视频 | 语音合成 (TTS)
// - Model dropdown filtered by active category with file size, [已加载] badge & auto-load on demand
// - Multi-turn SSE streaming LLM chat + Image/Video/TTS generation with inline media players & download buttons
inline constexpr const char* kMultimodalChatHtml = R"LLMOO_CHAT(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>llmoo_server · AI 工作台 (Chat &amp; 多模态)</title>
<style>
:root {
  --bg: #0a0e17;
  --sidebar: #0f1522;
  --surface: #141c2c;
  --surface2: #1b263b;
  --surface3: #22304a;
  --border: #26344f;
  --text: #e8eef9;
  --muted: #8ea0be;
  --accent: #3b82f6;
  --accent2: #06b6d4;
  --accent-soft: rgba(59, 130, 246, 0.16);
  --green: #22c55e;
  --amber: #f59e0b;
  --purple: #a855f7;
  --red: #ef4444;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  height: 100%;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.55;
  overflow: hidden;
}
a { color: inherit; text-decoration: none; }
button, select, input, textarea { font-family: inherit; font-size: 13.5px; }

.app {
  display: flex;
  height: 100vh;
  width: 100vw;
  overflow: hidden;
}

/* Sidebar */
.sidebar {
  width: 296px;
  min-width: 296px;
  background: var(--sidebar);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 14px 12px;
  gap: 12px;
  overflow-y: auto;
  z-index: 40;
  transition: transform 0.22s ease;
}
.sidebar-backdrop {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.55);
  z-index: 35;
}
.brand {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 4px 4px 8px;
  border-bottom: 1px solid var(--border);
}
.brand-l { display: flex; align-items: center; gap: 10px; }
.logo {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: linear-gradient(135deg, #2563eb, #06b6d4);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-family: var(--mono);
  font-size: 14px;
  color: #fff;
  box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
}
.brand h1 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
.brand small { display: block; color: var(--muted); font-size: 11px; }

.nav-switch {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 4px;
}
.nav-link {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 7px 8px;
  border-radius: 7px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--muted);
  transition: background 0.15s, color 0.15s;
  text-align: center;
}
.nav-link:hover { background: var(--surface2); color: var(--text); }
.nav-link.active {
  background: linear-gradient(135deg, rgba(37,99,235,0.28), rgba(6,182,212,0.22));
  border: 1px solid rgba(59, 130, 246, 0.45);
  color: #fff;
}

.section-lbl {
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 5px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.cat-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.cat-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 8px 9px;
  border-radius: 9px;
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
  cursor: pointer;
  font-size: 12.5px;
  font-weight: 600;
  transition: all 0.15s;
}
.cat-btn:hover { background: var(--surface2); border-color: #3a517a; }
.cat-btn.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: #dbeafe;
  box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25) inset;
}
.cat-cnt {
  font-family: var(--mono);
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(255,255,255,0.06);
  color: var(--muted);
}
.cat-btn.active .cat-cnt { background: rgba(59, 130, 246, 0.35); color: #fff; }

.model-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
select, input[type="text"], input[type="number"], textarea {
  width: 100%;
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 10px;
  outline: none;
}
select:focus, input:focus, textarea:focus { border-color: var(--accent); }

.model-meta {
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}
.badge-green { background: rgba(34,197,94,0.14); border: 1px solid rgba(34,197,94,0.4); color: #86efac; }
.badge-amber { background: rgba(245,158,11,0.14); border: 1px solid rgba(245,158,11,0.4); color: #fcd34d; }
.badge-slate { background: rgba(148,163,184,0.14); border: 1px solid rgba(148,163,184,0.35); color: #cbd5e1; }
.badge-blue  { background: rgba(59,130,246,0.16); border: 1px solid rgba(59,130,246,0.42); color: #93c5fd; }

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  background: var(--surface2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 11px;
  cursor: pointer;
  font-weight: 500;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover:not(:disabled) { background: var(--surface3); border-color: #3d547e; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
.btn-primary:hover:not(:disabled) { background: #1d4ed8; }
.btn-danger { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
.btn-danger:hover:not(:disabled) { background: rgba(239,68,68,0.28); }
.btn-sm { padding: 4px 8px; font-size: 12px; }
.row-btns { display: flex; gap: 6px; flex-wrap: wrap; }

.sidebar-history {
  flex: 1;
  min-height: 80px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.hist-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 9px;
  font-size: 12px;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}
.hist-item:hover { background: var(--surface2); }
.hist-item .title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }

.sidebar-footer {
  border-top: 1px solid var(--border);
  padding-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 11.5px;
  color: var(--muted);
}

/* Main workspace */
.main {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  height: 100vh;
  background: var(--bg);
}
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 18px;
  border-bottom: 1px solid var(--border);
  background: rgba(15, 21, 34, 0.85);
  backdrop-filter: blur(8px);
  min-height: 54px;
}
.topbar-l { display: flex; align-items: center; gap: 10px; min-width: 0; }
.topbar-r { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.menu-btn { display: none; }
.active-title {
  font-weight: 700;
  font-size: 15px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.active-sub {
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 340px;
}

/* Panels */
.workspace-view {
  flex: 1;
  display: none;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
}
.workspace-view.active { display: flex; }

/* LLM Chat View */
.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px 18px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.chat-inner {
  width: 100%;
  max-width: 900px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.welcome-card {
  margin: 32px auto;
  max-width: 680px;
  text-align: center;
  padding: 28px 24px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
}
.welcome-card h2 { margin: 0 0 8px; font-size: 20px; }
.welcome-card p { margin: 0 0 16px; color: var(--muted); font-size: 13.5px; }
.quick-prompts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 8px;
}
.qp-btn {
  text-align: left;
  padding: 10px 12px;
  border-radius: 10px;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--text);
  cursor: pointer;
  font-size: 12.5px;
}
.qp-btn:hover { border-color: var(--accent); background: var(--surface2); }

.msg { display: flex; gap: 12px; align-items: flex-start; }
.msg.user { flex-direction: row-reverse; }
.avatar {
  width: 32px;
  height: 32px;
  min-width: 32px;
  border-radius: 9px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 700;
}
.msg.user .avatar { background: #2563eb; color: #fff; }
.msg.assistant .avatar { background: linear-gradient(135deg, #06b6d4, #6366f1); color: #fff; }
.bubble {
  max-width: 82%;
  padding: 11px 14px;
  border-radius: 13px;
  word-break: break-word;
  white-space: pre-wrap;
  font-size: 14px;
}
.msg.user .bubble {
  background: #1e3a8a;
  border: 1px solid rgba(59, 130, 246, 0.45);
  border-top-right-radius: 4px;
}
.msg.assistant .bubble {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top-left-radius: 4px;
}
.bubble pre {
  background: #070b12;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 12.5px;
  white-space: pre;
  margin: 8px 0;
}
.bubble code {
  font-family: var(--mono);
  background: rgba(255,255,255,0.08);
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 12.5px;
}
.bubble pre code { background: transparent; padding: 0; }
.msg-meta {
  margin-top: 5px;
  font-size: 11px;
  color: var(--muted);
  font-family: var(--mono);
  display: flex;
  gap: 10px;
  align-items: center;
}

.composer-wrap {
  border-top: 1px solid var(--border);
  background: var(--sidebar);
  padding: 12px 18px 14px;
}
.composer-inner {
  max-width: 900px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.param-strip {
  display: none;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 8px;
  padding: 10px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.param-strip.open { display: grid; }
.field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 3px; }
.composer-bar {
  display: flex;
  gap: 8px;
  align-items: flex-end;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 8px 10px;
}
.composer-bar:focus-within { border-color: var(--accent); }
.composer-bar textarea {
  border: none;
  background: transparent;
  padding: 4px 2px;
  resize: none;
  min-height: 36px;
  max-height: 180px;
  line-height: 1.45;
}

/* Media Studio Views (Image / Video / TTS) */
.studio-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 18px 20px 32px;
}
.studio-grid {
  max-width: 1120px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 380px 1fr;
  gap: 18px;
  align-items: start;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.card h2 { margin: 0; font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 7px; }
.form-2col { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.form-3col { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }

.media-stage {
  min-height: 360px;
  background: var(--bg);
  border: 1px dashed var(--border);
  border-radius: 12px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
}
.media-stage img, .media-stage video {
  max-width: 100%;
  max-height: 540px;
  border-radius: 10px;
  background: #000;
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5);
}
.media-stage audio { width: 100%; max-width: 520px; }
.media-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 12px;
  width: 100%;
}
.media-tile {
  background: var(--surface2);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.media-tile img { width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: #000; }
.media-tile-foot {
  padding: 8px 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--muted);
}

.ref-thumbs { display: flex; gap: 8px; flex-wrap: wrap; }
.ref-chip {
  position: relative;
  width: 60px;
  height: 60px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.ref-chip img { width: 100%; height: 100%; object-fit: cover; }
.ref-chip button {
  position: absolute;
  top: 2px;
  right: 2px;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  border: none;
  background: rgba(0,0,0,0.75);
  color: #fff;
  font-size: 11px;
  cursor: pointer;
  line-height: 1;
}

.toast {
  position: fixed;
  right: 18px;
  bottom: 18px;
  background: var(--surface2);
  border: 1px solid var(--accent);
  color: var(--text);
  padding: 10px 14px;
  border-radius: 9px;
  box-shadow: 0 8px 26px rgba(0,0,0,0.45);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s;
  z-index: 99;
  font-size: 13px;
}
.toast.show { opacity: 1; }

.spinner {
  width: 14px;
  height: 14px;
  border: 2px solid rgba(255,255,255,0.25);
  border-top-color: #fff;
  border-radius: 50%;
  animation: spin 0.7s linear infinite;
  display: inline-block;
}
@keyframes spin { to { transform: rotate(360deg); } }

@media (max-width: 960px) {
  .studio-grid { grid-template-columns: 1fr; }
}
@media (max-width: 780px) {
  .sidebar {
    position: fixed;
    left: 0;
    top: 0;
    bottom: 0;
    transform: translateX(-100%);
  }
  .sidebar.open { transform: translateX(0); }
  .sidebar-backdrop.open { display: block; }
  .menu-btn { display: inline-flex; }
  .bubble { max-width: 92%; }
}
</style>
</head>
<body>
<div class="app">
  <div id="sidebar-backdrop" class="sidebar-backdrop" onclick="toggleSidebar(false)"></div>

  <aside id="sidebar" class="sidebar">
    <div class="brand">
      <div class="brand-l">
        <div class="logo">oom</div>
        <div>
          <h1>llmoo_server</h1>
          <small id="sb-backend">AI 多模态工作台</small>
        </div>
      </div>
      <span id="sb-live" class="badge badge-green">在线</span>
    </div>

    <nav class="nav-switch" aria-label="Portal Navigation">
      <a class="nav-link active" href="/chat">💬 AI 工作台</a>
      <a class="nav-link" href="/admin">🖥️ 模型管理后台</a>
    </nav>

    <div>
      <div class="section-lbl"><span>功能模式 (Category)</span></div>
      <div class="cat-grid">
        <button class="cat-btn active" data-cat="llm" onclick="selectCategory('llm')">
          <span>💬 LLM 对话</span><span class="cat-cnt" id="cnt-llm">0</span>
        </button>
        <button class="cat-btn" data-cat="image" onclick="selectCategory('image')">
          <span>🎨 文生图</span><span class="cat-cnt" id="cnt-image">0</span>
        </button>
        <button class="cat-btn" data-cat="video" onclick="selectCategory('video')">
          <span>🎬 文生视频</span><span class="cat-cnt" id="cnt-video">0</span>
        </button>
        <button class="cat-btn" data-cat="tts" onclick="selectCategory('tts')">
          <span>🎙️ 语音合成</span><span class="cat-cnt" id="cnt-tts">0</span>
        </button>
      </div>
    </div>

    <div class="model-box">
      <div class="section-lbl" style="margin-bottom:0">
        <span>选择模型 (按需自动加载)</span>
        <button class="btn btn-sm" style="padding:2px 6px" onclick="refreshCatalog()" title="刷新模型目录">↻</button>
      </div>
      <select id="model-select" onchange="onModelChanged()">
        <option value="">正在扫描模型目录...</option>
      </select>
      <div id="model-meta" class="model-meta"></div>
      <div class="row-btns">
        <button class="btn btn-sm" id="preload-btn" onclick="preloadSelectedModel()" style="flex:1">⚡ 预加载到显存</button>
        <a class="btn btn-sm" href="/admin" title="前往模型管理后台">显存管理</a>
      </div>
    </div>

    <div id="sidebar-llm-actions" style="display:flex;gap:6px">
      <button class="btn btn-primary btn-sm" style="flex:1" onclick="newChat()">+ 新建对话</button>
      <button class="btn btn-sm" onclick="toggleChatParams()">⚙️ 参数</button>
    </div>

    <div style="flex:1;display:flex;flex-direction:column;min-height:0">
      <div class="section-lbl"><span id="hist-title">最近记录</span></div>
      <div id="sidebar-history" class="sidebar-history"></div>
    </div>

    <div class="sidebar-footer">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <a href="/admin" id="kv-badge" class="badge badge-slate">KV 缓存: 默认关闭 (OFF)</a>
        <span id="sb-loaded-cnt" style="font-family:var(--mono)">0 已加载</span>
      </div>
      <div id="sb-models-dir" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--mono);font-size:10.5px"></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-l">
        <button class="btn btn-sm menu-btn" onclick="toggleSidebar(true)">☰</button>
        <div style="min-width:0">
          <div id="top-title" class="active-title">💬 LLM 对话</div>
          <div id="top-model" class="active-sub">未选择模型</div>
        </div>
      </div>
      <div class="topbar-r">
        <span id="top-metrics" class="badge badge-blue" style="display:none"></span>
        <a class="btn btn-sm" href="/admin">🖥️ 模型管理后台 (Admin)</a>
      </div>
    </header>

    <!-- View 1: LLM Multi-turn Streaming Chat -->
    <section id="view-llm" class="workspace-view active">
      <div id="chat-messages" class="chat-messages">
        <div id="chat-inner" class="chat-inner"></div>
      </div>
      <div class="composer-wrap">
        <div class="composer-inner">
          <div id="chat-params" class="param-strip">
            <div class="field" style="grid-column: 1 / -1">
              <label>System Prompt (系统提示词)</label>
              <input id="llm-sys" type="text" value="You are a helpful, concise AI assistant." placeholder="可选系统角色设定...">
            </div>
            <div class="field">
              <label>Temperature</label>
              <input id="llm-temp" type="number" step="0.1" min="0" max="2" value="0.7">
            </div>
            <div class="field">
              <label>Top-P</label>
              <input id="llm-topp" type="number" step="0.05" min="0.05" max="1" value="0.9">
            </div>
            <div class="field">
              <label>Max Output Tokens</label>
              <input id="llm-maxtok" type="number" min="16" max="32768" value="1024">
            </div>
            <div class="field">
              <label>Prompt 上限 (Model Limit)</label>
              <div style="display:flex;gap:5px">
                <input id="llm-prompt-lim" type="number" min="64" max="262144" value="4096" style="flex:1">
                <button class="btn btn-sm" onclick="saveActivePromptLimit()">保存</button>
              </div>
            </div>
          </div>
          <div class="composer-bar">
            <textarea id="chat-input" rows="1" placeholder="输入消息... (Enter 发送，Shift+Enter 换行；未加载的模型会自动按需加载)"></textarea>
            <button id="chat-stop-btn" class="btn btn-danger" style="display:none" onclick="stopChat()">停止</button>
            <button id="chat-send-btn" class="btn btn-primary" onclick="sendChat()">发送</button>
          </div>
        </div>
      </div>
    </section>

    <!-- View 2: Text-to-Image -->
    <section id="view-image" class="workspace-view">
      <div class="studio-scroll">
        <div class="studio-grid">
          <div class="card">
            <h2>🎨 文生图参数</h2>
            <div class="field">
              <label>提示词 (Prompt)</label>
              <textarea id="img-prompt" rows="4" placeholder="例如: A serene alpine lake at golden hour reflecting snow-capped peaks, ultra detailed photography"></textarea>
            </div>
            <div class="form-2col">
              <div class="field">
                <label>分辨率 (Size)</label>
                <select id="img-size">
                  <option value="512x512" selected>512 × 512</option>
                  <option value="768x512">768 × 512 (横屏)</option>
                  <option value="512x768">512 × 768 (竖屏)</option>
                  <option value="256x256">256 × 256 (快速)</option>
                  <option value="64x64">64 × 64 (极速测试)</option>
                </select>
              </div>
              <div class="field">
                <label>生成张数 (N)</label>
                <select id="img-n">
                  <option value="1" selected>1 张</option>
                  <option value="2">2 张</option>
                  <option value="4">4 张</option>
                </select>
              </div>
            </div>
            <div class="field">
              <label>随机种子 (Seed, 0=随机)</label>
              <input id="img-seed" type="number" min="0" value="42">
            </div>
            <button id="img-gen-btn" class="btn btn-primary" onclick="generateImage()">🎨 开始生成图片</button>
            <div id="img-status" style="font-size:12px;color:var(--muted)"></div>
          </div>

          <div class="card">
            <h2>🖼️ 生成结果</h2>
            <div id="img-stage" class="media-stage">
              <div style="color:var(--muted);text-align:center">选择左侧模型并输入提示词，即可生成并下载 PNG 图像。</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- View 3: Text-to-Video -->
    <section id="view-video" class="workspace-view">
      <div class="studio-scroll">
        <div class="studio-grid">
          <div class="card">
            <h2>🎬 文生视频参数</h2>
            <div class="field">
              <label>正向提示词 (Prompt — 建议英文以匹配 T5-v1.1-XXL)</label>
              <textarea id="vid-prompt" rows="4" placeholder="A cinematic drone shot gliding over misty pine mountains at sunrise, golden volumetric rays, smooth motion"></textarea>
            </div>
            <div class="field">
              <label>负向提示词 (Negative Prompt)</label>
              <input id="vid-neg" type="text" value="blurry, low quality, distorted, watermark">
            </div>
            <div class="form-3col">
              <div class="field">
                <label>帧数 (Frames)</label>
                <input id="vid-frames" type="number" min="1" max="129" value="17">
              </div>
              <div class="field">
                <label>步数 (Steps)</label>
                <input id="vid-steps" type="number" min="1" max="100" value="8">
              </div>
              <div class="field">
                <label>FPS</label>
                <input id="vid-fps" type="number" min="1" max="60" value="24">
              </div>
            </div>
            <div class="form-3col">
              <div class="field">
                <label>宽 (Width)</label>
                <input id="vid-width" type="number" min="16" max="1280" step="16" value="512">
              </div>
              <div class="field">
                <label>高 (Height)</label>
                <input id="vid-height" type="number" min="16" max="1280" step="16" value="320">
              </div>
              <div class="field">
                <label>CFG Scale</label>
                <input id="vid-cfg" type="number" step="0.5" min="1" max="15" value="1.0">
              </div>
            </div>
            <div class="form-2col">
              <div class="field">
                <label>Seed</label>
                <input id="vid-seed" type="number" min="0" value="42">
              </div>
              <div class="field" style="display:flex;align-items:flex-end;padding-bottom:6px">
                <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;margin:0;color:var(--text)">
                  <input id="vid-distilled" type="checkbox" checked style="width:auto">
                  <span>LTX 8-step Distilled</span>
                </label>
              </div>
            </div>
            <div class="field">
              <label>多图参考锚点 (Reference Images，可选)</label>
              <input id="vid-ref-input" type="file" accept="image/*" multiple onchange="onVideoRefFiles(this)">
              <div id="vid-ref-thumbs" class="ref-thumbs" style="margin-top:6px"></div>
            </div>
            <button id="vid-gen-btn" class="btn btn-primary" onclick="generateVideo()">🎬 生成 MP4 视频</button>
            <div id="vid-status" style="font-size:12px;color:var(--muted)"></div>
          </div>

          <div class="card">
            <h2>🎞️ 视频播放器</h2>
            <div id="vid-stage" class="media-stage">
              <div style="color:var(--muted);text-align:center">选择 LTX-Video-2B 或 Wan2.1 模型后点击生成，支持在线 Range 播放与 MP4 下载。</div>
            </div>
            <div id="vid-metrics" style="font-family:var(--mono);font-size:12px;color:var(--muted)"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- View 4: Text-to-Speech (TTS) -->
    <section id="view-tts" class="workspace-view">
      <div class="studio-scroll">
        <div class="studio-grid">
          <div class="card">
            <h2>🎙️ 语音合成 (OuteTTS / WAV)</h2>
            <div class="field">
              <label>合成文本 (Input Text)</label>
              <textarea id="tts-text" rows="5" placeholder="请输入需要合成语音的中文或英文台词..."></textarea>
            </div>
            <div class="form-2col">
              <div class="field">
                <label>预置音色 (Voice Preset)</label>
                <select id="tts-voice">
                  <option value="linxuan">linxuan (默认)</option>
                  <option value="narrator">narrator</option>
                  <option value="nova">nova</option>
                </select>
              </div>
              <div class="field">
                <label>语速 (Speed)</label>
                <input id="tts-speed" type="number" step="0.1" min="0.5" max="2.0" value="1.0">
              </div>
            </div>
            <div class="form-2col">
              <div class="field">
                <label>Temperature</label>
                <input id="tts-temp" type="number" step="0.05" min="0.05" max="1.5" value="0.35">
              </div>
              <div class="field">
                <label>Seed</label>
                <input id="tts-seed" type="number" min="0" value="42">
              </div>
            </div>
            <div class="field">
              <label>自定义音色描述 (Voice Prompt，可选)</label>
              <input id="tts-vprompt" type="text" placeholder="例如: warm deep male narrator, calm tone">
            </div>
            <button id="tts-gen-btn" class="btn btn-primary" onclick="generateSpeech()">🎙️ 合成语音 (WAV)</button>
            <div id="tts-status" style="font-size:12px;color:var(--muted)"></div>
          </div>

          <div class="card">
            <h2>🔊 音频试听与下载</h2>
            <div id="tts-stage" class="media-stage">
              <div style="color:var(--muted);text-align:center">点击左侧合成语音，支持直接播放与 WAV 下载（自动匹配目录中的 WavTokenizer）。</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>
</div>

<div id="toast" class="toast"></div>

<script>
const CAT_LABELS = {
  llm: '💬 LLM 对话',
  image: '🎨 文生图',
  video: '🎬 文生视频',
  tts: '🎙️ 语音合成 (TTS)'
};

let state = {
  category: 'llm',
  catalog: { models_dir: '', models: [], helpers: [], counts: {} },
  promptLimits: { default_max_prompt_tokens: 4096, per_model: {}, effective_models: [] },
  selectedByCategory: { llm: '', image: '', video: '', tts: '' },
  messages: [],
  mediaHistory: [],
  refImages: [],
  abortCtrl: null,
  generating: false
};

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(window._t);
  window._t = setTimeout(() => el.classList.remove('show'), 2800);
}

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtSize(b) {
  if (!b || b <= 0) return '';
  if (b >= 1073741824) return (b / 1073741824).toFixed(2) + ' GB';
  if (b >= 1048576) return (b / 1048576).toFixed(1) + ' MB';
  if (b >= 1024) return (b / 1024).toFixed(0) + ' KB';
  return b + ' B';
}

function toggleSidebar(open) {
  document.getElementById('sidebar').classList.toggle('open', open);
  document.getElementById('sidebar-backdrop').classList.toggle('open', open);
}

function toggleChatParams() {
  document.getElementById('chat-params').classList.toggle('open');
}

async function apiJson(url, opts) {
  const r = await fetch(url, opts);
  const txt = await r.text();
  let j = {};
  try { j = JSON.parse(txt); } catch (_) { j = { raw: txt }; }
  if (!r.ok) throw new Error((j.error && j.error.message) || j.error || ('HTTP ' + r.status));
  return j;
}

function modelsForCategory(cat) {
  return (state.catalog.models || []).filter(m => m.category === cat);
}

function currentModelObj() {
  const id = state.selectedByCategory[state.category];
  return modelsForCategory(state.category).find(m => m.id === id) || null;
}

function selectCategory(cat) {
  if (!CAT_LABELS[cat]) cat = 'llm';
  state.category = cat;
  document.querySelectorAll('.cat-btn').forEach(b => b.classList.toggle('active', b.dataset.cat === cat));
  document.querySelectorAll('.workspace-view').forEach(v => v.classList.remove('active'));
  document.getElementById('view-' + cat).classList.add('active');
  document.getElementById('sidebar-llm-actions').style.display = (cat === 'llm') ? 'flex' : 'none';
  document.getElementById('top-title').textContent = CAT_LABELS[cat];
  populateModelDropdown();
  renderHistory();
  toggleSidebar(false);
}

function populateModelDropdown() {
  const sel = document.getElementById('model-select');
  const list = modelsForCategory(state.category);
  const prev = state.selectedByCategory[state.category];

  sel.innerHTML = '';
  if (!list.length) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = state.category === 'llm'
      ? '(目录中暂无 LLM 模型，可去管理后台加载)'
      : '(无本地权重，将使用内置轻量演示引擎)';
    sel.appendChild(opt);
    state.selectedByCategory[state.category] = '';
  } else {
    let chosen = list.find(m => m.id === prev) || list.find(m => m.loaded) || list[0];
    state.selectedByCategory[state.category] = chosen.id;
    list.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.id;
      const sz = fmtSize(m.size_bytes);
      opt.textContent = m.name + (sz ? ' (' + sz + ')' : '') + (m.loaded ? ' [已加载]' : '');
      sel.appendChild(opt);
    });
    sel.value = chosen.id;
  }
  updateModelMeta();
}

function onModelChanged() {
  state.selectedByCategory[state.category] = document.getElementById('model-select').value;
  const m = currentModelObj();
  if (state.category === 'video' && m) {
    const isWan = m.name.toLowerCase().includes('wan');
    document.getElementById('vid-distilled').checked = !isWan;
    document.getElementById('vid-steps').value = isWan ? 16 : 8;
    document.getElementById('vid-fps').value = isWan ? 16 : 24;
    document.getElementById('vid-cfg').value = isWan ? 5.0 : 1.0;
  }
  updateModelMeta();
}

function activeModelPromptLimit(modelId) {
  const pl = state.promptLimits || {};
  if (modelId) {
    const eff = (pl.effective_models || []).find(e => e.model === modelId);
    if (eff && eff.max_prompt_tokens) return eff.max_prompt_tokens;
    if (pl.per_model && pl.per_model[modelId]) return pl.per_model[modelId];
  }
  return pl.default_max_prompt_tokens || 4096;
}

async function saveActivePromptLimit() {
  const inp = document.getElementById('llm-prompt-lim');
  const lim = parseInt(inp.value, 10);
  if (!lim || lim < 64) { toast('Prompt 上限至少为 64'); return; }
  const m = currentModelObj();
  const payload = m ? { model: m.id, max_prompt_tokens: lim } : { default_max_prompt_tokens: lim };
  try {
    state.promptLimits = await apiJson('/api/v1/prompt_limits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    toast((m ? (m.name + ' ') : '默认 ') + 'Prompt 上限已保存为 ' + lim + ' tokens');
    updateModelMeta();
  } catch (err) {
    toast('保存 Prompt 上限失败: ' + err.message);
  }
}

function updateModelMeta() {
  const m = currentModelObj();
  const meta = document.getElementById('model-meta');
  const topModel = document.getElementById('top-model');
  const preBtn = document.getElementById('preload-btn');
  const plVal = activeModelPromptLimit(m ? m.id : '');
  const plInp = document.getElementById('llm-prompt-lim');
  if (plInp && document.activeElement !== plInp) plInp.value = plVal;
  const mtInp = document.getElementById('llm-maxtok');
  if (mtInp && document.activeElement !== mtInp && (!mtInp.dataset.userEdited)) {
    mtInp.value = Math.min(2048, Math.max(1024, Math.floor(plVal / 2)));
  }

  if (!m) {
    topModel.textContent = (state.category === 'llm' ? '未加载模型' : '内置默认引擎') + ' · Prompt上限 ' + plVal;
    meta.innerHTML = '<span class="badge badge-slate">按需运行 · Prompt ' + plVal + '</span>';
    preBtn.disabled = true;
    return;
  }
  topModel.textContent = m.name + (m.loaded ? ' · [已加载]' : ' · 按需自动加载') + ' · Prompt上限 ' + plVal;
  let html = '<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">';
  html += m.loaded
    ? '<span class="badge badge-green">● [已加载]</span>'
    : '<span class="badge badge-amber">○ 未加载 (首次调用自动加载)</span>';
  if (m.size_bytes) html += '<span style="font-family:var(--mono)">' + esc(fmtSize(m.size_bytes)) + '</span>';
  html += '<span class="badge badge-slate">Prompt ' + plVal + '</span>';
  html += '</div>';

  const comp = m.companions || {};
  const pairs = [];
  if (comp.t5_name) pairs.push('T5: ' + comp.t5_name);
  if (comp.vae_name) pairs.push('VAE: ' + comp.vae_name);
  if (comp.vocoder_name) pairs.push('Vocoder: ' + comp.vocoder_name);
  if (pairs.length) {
    html += '<div style="font-size:11px;color:#93c5fd">🔗 自动配对: ' + esc(pairs.join(' + ')) + '</div>';
  }
  meta.innerHTML = html;
  preBtn.disabled = m.loaded || !m.path;
  preBtn.textContent = m.loaded ? '✓ 已在显存中' : '⚡ 预加载到显存';
}

async function preloadSelectedModel() {
  const m = currentModelObj();
  if (!m || !m.path) return;
  const btn = document.getElementById('preload-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 加载中...';
  toast('正在加载 ' + m.name + ' 到显存...');
  try {
    const res = await apiJson('/api/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_path: m.path, model_id: m.id, category: m.category })
    });
    toast((res.reused ? '已复用缓存模型: ' : '加载成功: ') + (res.model_id || m.name));
    await refreshCatalog();
  } catch (err) {
    toast('加载失败: ' + err.message);
    updateModelMeta();
  }
}

async function refreshCatalog() {
  try {
    const [cat, health, kv, pl] = await Promise.all([
      apiJson('/api/v1/catalog'),
      apiJson('/api/v1/health'),
      apiJson('/api/v1/kv_cache/status'),
      apiJson('/api/v1/prompt_limits')
    ]);
    state.catalog = cat;
    state.promptLimits = pl || state.promptLimits;
    const c = cat.counts || {};
    document.getElementById('cnt-llm').textContent = c.llm || 0;
    document.getElementById('cnt-image').textContent = c.image || 0;
    document.getElementById('cnt-video').textContent = c.video || 0;
    document.getElementById('cnt-tts').textContent = c.tts || 0;
    document.getElementById('sb-backend').textContent = (health.backend || 'AUTO') + ' · Port ' + (health.port || '');
    document.getElementById('sb-loaded-cnt').textContent = (health.loaded_models || 0) + ' 已加载';
    document.getElementById('sb-models-dir').textContent = cat.models_dir ? ('目录: ' + cat.models_dir) : '未配置 --models-dir';

    const kvEl = document.getElementById('kv-badge');
    if (kv.enabled) {
      kvEl.className = 'badge badge-green';
      kvEl.textContent = 'KV 缓存: 已开启 (ON)';
    } else {
      kvEl.className = 'badge badge-slate';
      kvEl.textContent = 'KV 缓存: 默认关闭 (OFF)';
    }
    populateModelDropdown();
  } catch (err) {
    document.getElementById('sb-live').className = 'badge badge-amber';
    document.getElementById('sb-live').textContent = '重连中';
  }
}

async function loadVoicePresets() {
  try {
    const data = await apiJson('/v1/audio/speaker_profile');
    const sel = document.getElementById('tts-voice');
    if (data.presets && data.presets.length) {
      sel.innerHTML = '';
      data.presets.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p.profile_id || p.name || 'linxuan';
        opt.textContent = (p.name || p.profile_id) + (p.gender ? ' (' + p.gender + ')' : '');
        sel.appendChild(opt);
      });
    }
  } catch (_) {}
}

// ---------- Markdown-lite safe renderer ----------
function renderMdLite(text) {
  let s = esc(text || '');
  s = s.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => '<pre><code>' + code + '</code></pre>');
  s = s.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  return s;
}

// ---------- LLM Multi-Turn Streaming Chat ----------
function newChat() {
  if (state.generating) stopChat();
  state.messages = [];
  renderChat();
}

function useQuickPrompt(txt) {
  document.getElementById('chat-input').value = txt;
  sendChat();
}

function renderChat() {
  const inner = document.getElementById('chat-inner');
  if (!state.messages.length) {
    inner.innerHTML =
      '<div class="welcome-card">'
      + '<h2>👋 欢迎使用 llmoo AI 多模态工作台</h2>'
      + '<p>选择左侧模型即可开始流式多轮对话，或切换至 🎨 文生图、🎬 文生视频、🎙️ 语音合成。未加载的模型会在首次请求时自动加载到显存。</p>'
      + '<div class="quick-prompts">'
      + '<button class="qp-btn" onclick="useQuickPrompt(\'用简洁清晰的方式解释什么是 Transformer KV Cache？\')">💡 解释 Transformer KV Cache</button>'
      + '<button class="qp-btn" onclick="useQuickPrompt(\'写一个 Python 快速排序函数并附带时间复杂度分析。\')">🐍 编写 Python 快排与分析</button>'
      + '<button class="qp-btn" onclick="useQuickPrompt(\'帮我润色一段古风短剧开场白，突出苍凉与神秘感。\')">✍️ 古风短剧开场白润色</button>'
      + '</div></div>';
    return;
  }
  inner.innerHTML = state.messages.map((m, idx) => {
    const isUser = m.role === 'user';
    return '<div class="msg ' + (isUser ? 'user' : 'assistant') + '">'
      + '<div class="avatar">' + (isUser ? 'U' : 'AI') + '</div>'
      + '<div style="min-width:0;max-width:84%">'
      + '<div class="bubble" id="msg-bubble-' + idx + '">' + (isUser ? esc(m.content) : renderMdLite(m.content || (m.streaming ? '正在思考 / 按需加载模型...' : ''))) + '</div>'
      + (m.meta ? '<div class="msg-meta">' + esc(m.meta) + '</div>' : '')
      + '</div></div>';
  }).join('');
  const box = document.getElementById('chat-messages');
  box.scrollTop = box.scrollHeight;
}

function stopChat() {
  if (state.abortCtrl) {
    state.abortCtrl.abort();
    state.abortCtrl = null;
  }
}

async function sendChat() {
  if (state.generating) return;
  const input = document.getElementById('chat-input');
  const content = input.value.trim();
  if (!content) return;

  const modelObj = currentModelObj();
  const modelId = modelObj ? modelObj.id : '';

  input.value = '';
  input.style.height = 'auto';
  state.messages.push({ role: 'user', content });
  const assistantMsg = { role: 'assistant', content: '', streaming: true, meta: '' };
  state.messages.push(assistantMsg);
  const aIdx = state.messages.length - 1;
  renderChat();

  const sysPrompt = document.getElementById('llm-sys').value.trim();
  const apiMsgs = [];
  if (sysPrompt) apiMsgs.push({ role: 'system', content: sysPrompt });
  state.messages.slice(0, -1).forEach(m => apiMsgs.push({ role: m.role, content: m.content }));

  const temp = parseFloat(document.getElementById('llm-temp').value);
  const topP = parseFloat(document.getElementById('llm-topp').value);
  const maxTokens = parseInt(document.getElementById('llm-maxtok').value, 10) || 1024;

  state.generating = true;
  state.abortCtrl = new AbortController();
  document.getElementById('chat-send-btn').style.display = 'none';
  document.getElementById('chat-stop-btn').style.display = 'inline-flex';
  const t0 = performance.now();

  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: state.abortCtrl.signal,
      body: JSON.stringify({
        model: modelId,
        messages: apiMsgs,
        stream: true,
        temperature: isNaN(temp) ? 0.7 : temp,
        top_p: isNaN(topP) ? 0.9 : topP,
        max_tokens: maxTokens
      })
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      let msg = errTxt;
      try { const j = JSON.parse(errTxt); msg = (j.error && j.error.message) || errTxt; } catch (_) {}
      throw new Error(msg || ('HTTP ' + resp.status));
    }

    const reader = resp.body.getReader();
    const dec = new TextDecoder('utf-8');
    let buf = '';
    let lastTimings = null;
    let lastUsage = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          const delta = j.choices && j.choices[0] && j.choices[0].delta && j.choices[0].delta.content;
          if (delta) {
            assistantMsg.content += delta;
            const bEl = document.getElementById('msg-bubble-' + aIdx);
            if (bEl) bEl.innerHTML = renderMdLite(assistantMsg.content);
            const box = document.getElementById('chat-messages');
            box.scrollTop = box.scrollHeight;
          }
          if (j.timings) lastTimings = j.timings;
          if (j.usage) lastUsage = j.usage;
        } catch (_) {}
      }
    }

    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
    if (lastTimings) {
      assistantMsg.meta = (modelId || 'default')
        + ' · prefill ' + (lastTimings.prefill_ms || 0).toFixed(0) + 'ms'
        + ' · decode ' + (lastTimings.decode_tps || 0).toFixed(1) + ' tok/s'
        + (lastUsage ? (' · ' + lastUsage.completion_tokens + ' tok') : '');
      const tm = document.getElementById('top-metrics');
      tm.style.display = 'inline-flex';
      tm.textContent = (lastTimings.decode_tps || 0).toFixed(1) + ' tok/s';
    } else {
      assistantMsg.meta = (modelId || 'default') + ' · ' + elapsed + 's';
    }
    refreshCatalog();
  } catch (err) {
    if (err.name === 'AbortError') {
      assistantMsg.meta = '已手动停止';
    } else {
      assistantMsg.content = '❌ 错误: ' + err.message;
      toast('对话请求失败: ' + err.message);
    }
  } finally {
    assistantMsg.streaming = false;
    state.generating = false;
    state.abortCtrl = null;
    document.getElementById('chat-send-btn').style.display = 'inline-flex';
    document.getElementById('chat-stop-btn').style.display = 'none';
    renderChat();
  }
}

// ---------- Text-to-Image ----------
async function generateImage() {
  const prompt = document.getElementById('img-prompt').value.trim();
  if (!prompt) { toast('请输入生图提示词'); return; }
  const btn = document.getElementById('img-gen-btn');
  const st = document.getElementById('img-status');
  const stage = document.getElementById('img-stage');
  const m = currentModelObj();
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 生成中...';
  st.textContent = '正在调用 /v1/images/generations...';

  const t0 = performance.now();
  try {
    const res = await apiJson('/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: m ? m.id : '',
        prompt,
        size: document.getElementById('img-size').value,
        n: parseInt(document.getElementById('img-n').value, 10) || 1,
        seed: parseInt(document.getElementById('img-seed').value, 10) || 0
      })
    });
    const items = res.data || [];
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    st.textContent = '生成完成 (' + items.length + ' 张, ' + dt + 's)';
    stage.innerHTML = '<div class="media-gallery">' + items.map((it, idx) => {
      const src = it.url || ('data:image/png;base64,' + it.b64_json);
      const dl = it.download_url || src;
      return '<div class="media-tile">'
        + '<img src="' + esc(src) + '" alt="generated image">'
        + '<div class="media-tile-foot">'
        + '<span>#' + (idx + 1) + ' ' + esc(document.getElementById('img-size').value) + '</span>'
        + '<a class="btn btn-sm" href="' + esc(dl) + '" download="llmoo_image_' + (idx + 1) + '.png">⬇️ 下载 PNG</a>'
        + '</div></div>';
    }).join('') + '</div>';
    if (items[0]) {
      pushHistory('image', prompt.slice(0, 28), items[0].url || ('data:image/png;base64,' + items[0].b64_json));
    }
    refreshCatalog();
  } catch (err) {
    st.textContent = '错误: ' + err.message;
    toast('生图失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🎨 开始生成图片';
  }
}

// ---------- Text-to-Video ----------
function onVideoRefFiles(input) {
  const files = Array.from(input.files || []).slice(0, 4);
  state.refImages = [];
  const box = document.getElementById('vid-ref-thumbs');
  box.innerHTML = '';
  files.forEach(file => {
    const fr = new FileReader();
    fr.onload = () => {
      state.refImages.push({ name: file.name, dataUrl: fr.result });
      renderRefThumbs();
    };
    fr.readAsDataURL(file);
  });
}

function renderRefThumbs() {
  const box = document.getElementById('vid-ref-thumbs');
  box.innerHTML = state.refImages.map((rf, i) =>
    '<div class="ref-chip" title="' + esc(rf.name) + '">'
    + '<img src="' + esc(rf.dataUrl) + '">'
    + '<button onclick="removeRefImage(' + i + ')">×</button>'
    + '</div>'
  ).join('');
}

function removeRefImage(idx) {
  state.refImages.splice(idx, 1);
  renderRefThumbs();
}

async function generateVideo() {
  const prompt = document.getElementById('vid-prompt').value.trim();
  if (!prompt) { toast('请输入视频提示词'); return; }
  const btn = document.getElementById('vid-gen-btn');
  const st = document.getElementById('vid-status');
  const stage = document.getElementById('vid-stage');
  const metEl = document.getElementById('vid-metrics');
  const m = currentModelObj();

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 视频渲染中...';
  st.textContent = '正在调用 /v1/videos/generations (自动配对 T5 与 3D VAE)...';
  metEl.textContent = '';

  const t0 = performance.now();
  try {
    const frames = parseInt(document.getElementById('vid-frames').value, 10) || 17;
    const width = parseInt(document.getElementById('vid-width').value, 10) || 512;
    const height = parseInt(document.getElementById('vid-height').value, 10) || 320;
    const payload = {
      model: m ? m.id : '',
      prompt,
      negative_prompt: document.getElementById('vid-neg').value.trim(),
      frames,
      steps: parseInt(document.getElementById('vid-steps').value, 10) || 8,
      fps: parseInt(document.getElementById('vid-fps').value, 10) || 24,
      width,
      height,
      size: width + 'x' + height,
      cfg_scale: parseFloat(document.getElementById('vid-cfg').value) || 1.0,
      seed: parseInt(document.getElementById('vid-seed').value, 10) || 42,
      distilled: document.getElementById('vid-distilled').checked,
      format: frames === 1 ? 'png' : 'mp4',
      reference_images: state.refImages.map(r => r.dataUrl)
    };
    const res = await apiJson('/v1/videos/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const item = (res.data || [])[0];
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    st.textContent = '视频生成完成 (' + dt + 's)';
    if (item) {
      const url = item.url || ('data:' + (item.mime_type || 'video/mp4') + ';base64,' + item.b64_json);
      const dl = item.download_url || url;
      const ext = item.format || 'mp4';
      if (ext === 'png' || ext === 'gif') {
        stage.innerHTML =
          '<img src="' + esc(url) + '" alt="generated frame">'
          + '<div class="row-btns"><a class="btn btn-primary" href="' + esc(dl) + '" download="llmoo_video.' + esc(ext) + '">⬇️ 下载 ' + ext.toUpperCase() + '</a></div>';
      } else {
        stage.innerHTML =
          '<video controls autoplay loop playsinline src="' + esc(url) + '"></video>'
          + '<div class="row-btns">'
          + '<a class="btn btn-primary" href="' + esc(dl) + '" download="llmoo_video.' + esc(ext) + '">⬇️ 下载 ' + ext.toUpperCase() + '</a>'
          + '<span class="badge badge-slate">' + item.width + '×' + item.height + ' · ' + item.frames + ' frames @ ' + item.fps + ' fps</span>'
          + '</div>';
      }
      pushHistory('video', prompt.slice(0, 28), url);
    }
    if (res.metrics) {
      const mt = res.metrics;
      metEl.textContent = 'arch=' + mt.arch + ' · backend=' + mt.backend
        + ' · steps=' + mt.executed_steps + '/' + mt.total_steps
        + ' (TeaCache skipped=' + mt.teacache_skipped_steps + ')'
        + ' · DiT=' + (mt.dit_denoise_ms || 0).toFixed(0) + 'ms · VAE=' + (mt.vae_decode_ms || 0).toFixed(0) + 'ms';
    }
    refreshCatalog();
  } catch (err) {
    st.textContent = '错误: ' + err.message;
    toast('视频生成失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🎬 生成 MP4 视频';
  }
}

// ---------- Text-to-Speech (TTS) ----------
async function generateSpeech() {
  const text = document.getElementById('tts-text').value.trim();
  if (!text) { toast('请输入合成文本'); return; }
  const btn = document.getElementById('tts-gen-btn');
  const st = document.getElementById('tts-status');
  const stage = document.getElementById('tts-stage');
  const m = currentModelObj();

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 合成中...';
  st.textContent = '正在调用 /v1/audio/speech...';

  const t0 = performance.now();
  try {
    const res = await apiJson('/v1/audio/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: m ? m.id : 'tts',
        input: text,
        voice: document.getElementById('tts-voice').value,
        voice_prompt: document.getElementById('tts-vprompt').value.trim(),
        speed: parseFloat(document.getElementById('tts-speed').value) || 1.0,
        temperature: parseFloat(document.getElementById('tts-temp').value) || 0.35,
        seed: parseInt(document.getElementById('tts-seed').value, 10) || 42,
        response_format: 'json'
      })
    });
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    st.textContent = '合成完成 (' + dt + 's, ' + fmtSize(res.size_bytes) + ')';
    stage.innerHTML =
      '<div style="width:100%;max-width:520px;display:flex;flex-direction:column;gap:12px;align-items:center">'
      + '<audio controls autoplay src="' + esc(res.url) + '"></audio>'
      + '<div class="row-btns">'
      + '<a class="btn btn-primary" href="' + esc(res.download_url || res.url) + '" download="llmoo_speech.wav">⬇️ 下载 WAV</a>'
      + '<span class="badge badge-slate">音色: ' + esc(res.voice || '') + '</span>'
      + '</div></div>';
    pushHistory('tts', text.slice(0, 26), res.url);
    refreshCatalog();
  } catch (err) {
    st.textContent = '错误: ' + err.message;
    toast('语音合成失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🎙️ 合成语音 (WAV)';
  }
}

function pushHistory(cat, title, url) {
  state.mediaHistory.unshift({ cat, title, url, ts: new Date().toLocaleTimeString() });
  if (state.mediaHistory.length > 20) state.mediaHistory.pop();
  renderHistory();
}

function renderHistory() {
  const el = document.getElementById('sidebar-history');
  if (state.category === 'llm') {
    document.getElementById('hist-title').textContent = '当前对话轮次';
    const userTurns = state.messages.filter(m => m.role === 'user');
    if (!userTurns.length) {
      el.innerHTML = '<div style="font-size:12px;color:var(--muted);padding:4px">尚无对话消息</div>';
      return;
    }
    el.innerHTML = userTurns.slice(-8).reverse().map(m =>
      '<div class="hist-item"><span class="title">💬 ' + esc(m.content) + '</span></div>'
    ).join('');
    return;
  }
  document.getElementById('hist-title').textContent = '最近生成媒体';
  const items = state.mediaHistory.filter(h => h.cat === state.category);
  if (!items.length) {
    el.innerHTML = '<div style="font-size:12px;color:var(--muted);padding:4px">尚无生成记录</div>';
    return;
  }
  el.innerHTML = items.map(h =>
    '<a class="hist-item" href="' + esc(h.url) + '" target="_blank">'
    + '<span class="title">' + esc(h.title) + '</span>'
    + '<span style="font-size:10.5px;color:var(--muted);font-family:var(--mono)">' + esc(h.ts) + '</span>'
    + '</a>'
  ).join('');
}

// Textarea auto-resize & Enter to send
document.getElementById('llm-maxtok').addEventListener('change', e => { e.target.dataset.userEdited = '1'; });
const chatInput = document.getElementById('chat-input');
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(180, chatInput.scrollHeight) + 'px';
});
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendChat();
  }
});

// Boot: honor ?category=...&model=... query params from /admin
(async function init() {
  const sp = new URLSearchParams(window.location.search);
  const qCat = sp.get('category');
  const qModel = sp.get('model');
  if (qCat && CAT_LABELS[qCat]) {
    state.category = qCat;
    if (qModel) state.selectedByCategory[qCat] = qModel;
  }
  selectCategory(state.category);
  renderChat();
  await Promise.all([refreshCatalog(), loadVoicePresets()]);
  if (qModel && state.category) {
    state.selectedByCategory[state.category] = qModel;
    populateModelDropdown();
  }
  setInterval(refreshCatalog, 5000);
})();
</script>
</body>
</html>
)LLMOO_CHAT";

} // namespace llmoo
