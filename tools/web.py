#!/usr/bin/env python3
"""memo-mcp 的只读 HTTP 管理端口（标准库，零依赖）。

启动：
    python3 tools/web.py                       # 默认 0.0.0.0:8090，token 必填
    MEMO_WEB_TOKEN=xxx python3 tools/web.py --port 8090

端点（都要带 token：URL 参数 ?token= 或请求头 X-Memo-Token）：
    GET /api/status  服务自身状态（版本、DB 统计、工具列表）
    GET /api/catalog 工程记忆目录
    GET /api/open?rel=<路径>  读一篇工程记忆（rel 必须是 catalog 里的相对路径）
    GET /api/search?q=<关键词>  工程记忆检索（子串）
    GET /api/doctor  工程记忆体检（memo_doctor 同口径）
    GET /api/git     memo_status 的只读 git 状态

只读：不做任何写入/重建/备份；不读取 env 里的密钥以外的东西。
token 从 MEMO_WEB_TOKEN 环境变量读；没设就拒绝启动（避免裸奔）。
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import memory_core as mc  # noqa: E402
import gitsync  # noqa: E402
import doctor  # noqa: E402
import memo_write as mw  # noqa: E402
from version import __version__  # noqa: E402

TOOL_NAMES = [
    "memories_search", "memories_open", "memories_catalog", "memories_recall",
    "memories_read", "remember_conclusion", "append_log", "split_history",
    "memo_status", "memo_doctor",
]

TOKEN = ""
CODE_ROOT = ""


def _mcp_home() -> str:
    explicit = (os.environ.get("MEMO_MCP_HOME") or "").strip()
    if explicit:
        return explicit
    dsh = (os.environ.get("DSH_HOME") or "").strip() or os.path.join(
        os.path.expanduser("~"), ".dsh")
    return os.path.join(dsh, "memo-mcp")


def _db_path() -> str:
    return os.path.join(_mcp_home(), "memories.db")


def _store():
    return mc.MemoryStore(_db_path(), schema_path=os.path.join(_ROOT, "schema.sql"))


def _status_payload() -> dict:
    db = os.path.join(_mcp_home(), "memories.db")
    out = {"ok": True, "version": __version__, "tools": TOOL_NAMES, "db": db, "stats": {}}
    if not os.path.exists(db):
        out["note"] = "数据库尚未创建（MCP 首次写入或 md_index.py 重建后生成）"
        return out
    try:
        out["stats"] = _store().stats()
    except Exception as exc:
        out["error"] = f"DB 读不到：{type(exc).__name__}: {exc}"
    return out


def _catalog_payload(scope: str = "") -> dict:
    return mc.catalog_files(code_root=CODE_ROOT, scope=scope or None, include_all=True)


def _open_payload(rel: str) -> dict:
    rel = (rel or "").strip()
    if not rel:
        return {"ok": False, "error": "rel 不能为空"}
    return mc.open_file(rel, code_root=CODE_ROOT)


def _search_payload(query: str, limit: int = 20) -> dict:
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "q 不能为空"}
    hits = mc.search_files(query, code_root=CODE_ROOT, limit=max(1, min(limit, 100)))
    return {"ok": True, "query": query, "count": len(hits), "hits": hits}


def _git_payload() -> dict:
    repos = {}
    for name in (mw.engineering_dir(CODE_ROOT), mw.personal_dir(CODE_ROOT)):
        root = os.path.join(CODE_ROOT, name)
        if os.path.isdir(root):
            repos[name] = gitsync.status(root, proxy="")
    return {"ok": True, "repos": repos}


ROUTES = {
    "/api/status": lambda q: _status_payload(),
    "/api/catalog": lambda q: _catalog_payload(q.get("scope", [""])[0]),
    "/api/open": lambda q: _open_payload(q.get("rel", [""])[0]),
    "/api/search": lambda q: _search_payload(
        q.get("q", [""])[0],
        int(q.get("limit", ["20"])[0]) if q.get("limit", ["20"])[0].isdigit() else 20,
    ),
    "/api/doctor": lambda q: doctor.report(CODE_ROOT),
    "/api/git": lambda q: _git_payload(),
}

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>memo-mcp</title>
<style>
:root{
  --bg:#ffffff; --bg-subtle:#fafafa; --bg-muted:#f3f4f6;
  --text:#111827; --text2:#6b7280; --text3:#9ca3af;
  --border:rgba(0,0,0,.12); --border-subtle:rgba(0,0,0,.06);
  --accent:#2563eb; --accent-soft:rgba(37,99,235,.14);
  --ok:#059669; --ok-soft:rgba(5,150,105,.14);
  --warn:#b45309; --warn-soft:rgba(245,158,11,.16);
  --danger:#dc2626; --danger-soft:rgba(220,38,38,.14);
  --radius:12px; --radius-sm:8px; --radius-pill:999px;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#111827; --bg-subtle:#1f2937; --bg-muted:#374151;
    --text:#f3f4f6; --text2:#9ca3af; --text3:#6b7280;
    --border:rgba(255,255,255,.14); --border-subtle:rgba(255,255,255,.08);
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:13px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.app{max-width:980px;margin:0 auto;padding:0 0 40px}
header{display:flex;align-items:center;gap:10px;padding:14px 20px;border-bottom:1px solid var(--border-subtle)}
h1{font-size:16px;margin:0;font-weight:650;letter-spacing:-.01em}
.badge{font-size:11px;padding:1px 7px;border-radius:var(--radius-pill);font-weight:500;background:var(--bg-muted);color:var(--text2)}
.badge.blue{background:var(--accent-soft);color:var(--accent)}
.badge.ok{background:var(--ok-soft);color:var(--ok)}
.badge.warn{background:var(--warn-soft);color:var(--warn)}
.badge.danger{background:var(--danger-soft);color:var(--danger)}
.mono{font-family:var(--mono)}
.head-right{margin-left:auto;display:flex;gap:6px;align-items:center}
input{font:inherit;padding:7px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--bg);color:var(--text);outline:none}
button{font:inherit;padding:7px 14px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--bg);color:var(--text);cursor:pointer;transition:background .12s,border-color .12s,opacity .12s}
button:hover{background:var(--bg-subtle)}
button:active{transform:scale(.97)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:500}
button.ghost{border-color:transparent;background:transparent;color:var(--text2)}
button.sm{padding:5px 12px;font-size:12.5px}
button:disabled{opacity:.55;cursor:not-allowed}
nav{padding:8px 12px;border-bottom:1px solid var(--border-subtle);display:flex;flex-direction:column;gap:6px}
.navrow{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chip{display:inline-flex;gap:6px;align-items:center;padding:5px 11px;border-radius:var(--radius-pill);cursor:pointer;user-select:none;border:1px solid var(--border-subtle);background:transparent;color:var(--text2);font-size:13px;white-space:nowrap}
.chip.small{font-size:12px;padding:4px 9px}
.chip.on{background:var(--accent-soft);color:var(--accent);border-color:transparent;font-weight:600}
main{padding:18px 22px 24px}
h2{font-size:15px;font-weight:650;margin:0 0 4px;letter-spacing:-.01em}
.lead{font-size:12.5px;line-height:1.7;color:var(--text2);margin:0 0 18px}
.card{border:1px solid var(--border-subtle);border-radius:var(--radius);padding:14px 16px;margin-bottom:14px;background:var(--bg)}
.card-title{font-size:12px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--text3);margin-bottom:12px;display:flex;align-items:center;gap:8px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.stat{font-size:22px;font-weight:650;line-height:1.2;color:var(--text)}
.stat-label{font-size:12px;color:var(--text2)}
.stat-cell{flex:1;min-width:110px}
pre{margin:0;background:var(--bg-subtle);border-radius:var(--radius-sm);padding:12px;font-family:var(--mono);font-size:12px;line-height:1.6;overflow:auto;white-space:pre-wrap;word-break:break-word}
.item{padding:9px 11px;border:1px solid var(--border-subtle);border-radius:var(--radius-sm);margin-bottom:8px;cursor:pointer}
.item:hover{border-color:var(--border);background:var(--bg-subtle)}
.item .rel{font-family:var(--mono);font-size:12.5px;color:var(--accent)}
.item .desc{font-size:12px;color:var(--text2);margin-top:2px}
.item .snip{font-size:12px;color:var(--text);margin-top:4px;line-height:1.55}
.note{border-radius:var(--radius-sm);padding:9px 13px;font-size:12.5px;line-height:1.65;margin-bottom:14px;display:flex;gap:9px;align-items:flex-start}
.note.info{background:var(--accent-soft);color:var(--accent)}
.note.warn{background:var(--warn-soft);color:var(--warn)}
.note.ok{background:var(--ok-soft);color:var(--ok)}
.note.danger{background:var(--danger-soft);color:var(--danger)}
.foot{font-size:12px;color:var(--text3);padding:0 22px}
</style></head>
<body>
<div class="app">
  <header>
    <h1>memo-mcp</h1>
    <span class="badge blue" id="version">v—</span>
    <div class="head-right">
      <input id="token" type="password" placeholder="token" size="14" autocomplete="off">
      <button class="sm primary" id="connectBtn">连接</button>
    </div>
  </header>
  <nav>
    <div class="navrow" id="navrow"></div>
    <div class="navrow" id="navrow2"></div>
  </nav>
  <main id="pane"></main>
  <div class="foot">只读管理端口 · token 认证 · 不写入任何记忆</div>
</div>
<script>
var TOKEN = '';
var CUR = 'overview';
var DOC = null;

var PANES = [
  {id:'overview', title:'概览', glyph:'▦', small:false},
  {id:'docs', title:'工程记忆', glyph:'▤', small:false},
  {id:'search', title:'检索', glyph:'⌕', small:false},
  {id:'doctor', title:'体检', glyph:'✚', small:true},
  {id:'git', title:'Git 同步', glyph:'⑂', small:true}
];

function esc(s){
  return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
  });
}
function $(id){ return document.getElementById(id); }

function api(path, params){
  var q = params || {};
  q.token = TOKEN;
  var qs = Object.keys(q).filter(function(k){ return q[k] !== undefined && q[k] !== null && q[k] !== ''; })
    .map(function(k){ return encodeURIComponent(k) + '=' + encodeURIComponent(q[k]); }).join('&');
  return fetch(path + (qs ? '?' + qs : '')).then(function(r){
    return r.json().catch(function(){ return {ok:false, error:'HTTP ' + r.status}; }).then(function(d){
      if(!r.ok) throw new Error(d && d.error ? d.error : ('HTTP ' + r.status));
      return d;
    });
  });
}

function loadStatus(){
  return api('/api/status').then(function(d){
    $('version').textContent = 'v' + (d.version || '—');
    return d;
  });
}

function nav(){
  ['navrow', 'navrow2'].forEach(function(rowId, i){
    var el = $(rowId);
    el.innerHTML = '';
    PANES.filter(function(p){ return (i === 0) === !p.small; }).forEach(function(p){
      var b = document.createElement('div');
      b.className = 'chip' + (p.small ? ' small' : '') + (CUR === p.id ? ' on' : '');
      b.textContent = p.glyph + ' ' + p.title;
      b.onclick = function(){ CUR = p.id; DOC = null; nav(); render(); };
      el.appendChild(b);
    });
  });
}

function render(){
  var pane = $('pane');
  if(!TOKEN){ renderLogin(); return; }
  pane.innerHTML = '<div class="note info">加载中…</div>';
  var fn = RENDER[CUR] || RENDER.overview;
  fn().catch(function(e){
    pane.innerHTML = '<div class="note danger">请求失败：' + esc(e.message || e) + '</div>';
  });
}

function renderLogin(){
  $('pane').innerHTML =
    '<h2>连接</h2><p class="lead">这个管理端口需要 token（启动时由 MEMO_WEB_TOKEN 指定）。</p>' +
    '<div class="card"><div class="row"><input id="loginToken" type="password" placeholder="token" style="flex:1">' +
    '<button class="primary" id="loginBtn">连接</button></div><div id="loginMsg" style="margin-top:10px"></div></div>';
  $('loginBtn').onclick = function(){
    TOKEN = $('loginToken').value.trim();
    if(!TOKEN) return;
    sessionStorage.setItem('memo-token', TOKEN);
    $('token').value = TOKEN;
    loadStatus().then(function(){ nav(); render(); })
      .catch(function(e){ $('loginMsg').innerHTML = '<div class="note danger">' + esc(e.message || e) + '</div>'; });
  };
  $('loginToken').addEventListener('keydown', function(e){ if(e.key === 'Enter') $('loginBtn').click(); });
}

var RENDER = {};

RENDER.overview = function(){
  return api('/api/status').then(function(d){
    $('version').textContent = 'v' + (d.version || '—');
    var st = d.stats || {};
    var cells = [['记忆条数', st.memories], ['词项数', st.terms], ['带向量', st.with_vectors], ['平均文档长度', st.avg_doc_len]]
      .map(function(x){
        return '<div class="stat-cell"><div class="stat">' + esc(x[1] == null ? '—' : x[1]) + '</div><div class="stat-label">' + esc(x[0]) + '</div></div>';
      }).join('');
    var tools = (d.tools || []).map(function(t){ return '<span class="badge mono" style="margin-right:6px">' + esc(t) + '</span>'; }).join('');
    var note = '';
    if(d.note) note = '<div class="note info">' + esc(d.note) + '</div>';
    if(d.error) note += '<div class="note danger">' + esc(d.error) + '</div>';
    $('pane').innerHTML =
      '<h2>概览</h2><p class="lead">memo-mcp 服务自身状态（只读）。</p>' + note +
      '<div class="card"><div class="card-title">数据库</div><div class="row" style="gap:18px;align-items:flex-start">' + cells + '</div>' +
      '<div style="margin-top:10px;font-size:12px;color:var(--text2)" class="mono">' + esc(d.db || '') + '</div></div>' +
      '<div class="card"><div class="card-title">工具（' + (d.tools || []).length + '）</div><div class="row">' + tools + '</div></div>';
  });
};

RENDER.docs = function(){
  if(DOC) return renderDoc();
  return api('/api/catalog').then(function(d){
    var lines = String(d.text || '').split('\n').filter(function(x){ return x.trim(); });
    var html = lines.map(function(line){
      var i = line.indexOf(' — ');
      var rel = i >= 0 ? line.slice(0, i) : line;
      var desc = i >= 0 ? line.slice(i + 3) : '';
      return '<div class="item" data-rel="' + esc(rel) + '"><div class="rel">' + esc(rel) + '</div>' +
        (desc ? '<div class="desc">' + esc(desc) + '</div>' : '') + '</div>';
    }).join('');
    $('pane').innerHTML =
      '<h2>工程记忆</h2><p class="lead">写下来的工程记忆目录（Markdown 是唯一事实源）。点一份看全文。</p>' +
      '<div class="card"><div class="row" style="margin-bottom:10px"><input id="docFilter" placeholder="筛选路径或描述" style="flex:1"></div>' +
      '<div id="docList">' + html + '</div></div>';
    Array.prototype.forEach.call(document.querySelectorAll('#docList .item'), function(el){
      el.onclick = function(){ DOC = el.getAttribute('data-rel'); render(); };
    });
    $('docFilter').addEventListener('input', function(){
      var q = this.value.trim().toLowerCase();
      Array.prototype.forEach.call(document.querySelectorAll('#docList .item'), function(el){
        el.style.display = (!q || el.textContent.toLowerCase().indexOf(q) >= 0) ? '' : 'none';
      });
    });
  });
};

function renderDoc(){
  return api('/api/open', {rel: DOC}).then(function(d){
    if(!d.ok){ $('pane').innerHTML = '<div class="note danger">' + esc(d.error || '打不开') + '</div>'; return; }
    $('pane').innerHTML =
      '<div class="row" style="margin-bottom:12px"><button class="sm ghost" id="backBtn">← 返回</button></div>' +
      '<h2>' + esc(d.rel) + '</h2>' +
      '<p class="lead">' + esc(d.scope || '') + ' · ' + esc(d.kind || '') + ' · ' + esc(d.bytes || 0) + 'B' +
      (d.description ? ' · ' + esc(d.description) : '') + '</p>' +
      '<div class="card"><pre>' + esc(d.text || '') + '</pre>' +
      (d.truncated ? '<div class="note warn" style="margin-top:10px">内容超过 ' + esc(d.limit_bytes || 0) + 'B，已截断。</div>' : '') +
      '</div>';
    $('backBtn').onclick = function(){ DOC = null; render(); };
  });
}

RENDER.search = function(){
  return new Promise(function(resolve){
    $('pane').innerHTML =
      '<h2>检索</h2><p class="lead">在写下来的工程记忆里做子串检索。</p>' +
      '<div class="card"><div class="row"><input id="q" placeholder="关键词，如 doctor" style="flex:1"><button class="primary" id="searchBtn">检索</button></div></div>' +
      '<div id="searchOut"></div>';
    function run(){
      var q = $('q').value.trim();
      if(!q) return;
      $('searchOut').innerHTML = '<div class="note info">检索中…</div>';
      api('/api/search', {q: q, limit: 50}).then(function(d){
        var hits = d.hits || [];
        if(!hits.length){ $('searchOut').innerHTML = '<div class="note info">没找到「' + esc(q) + '」。</div>'; return; }
        var html = hits.map(function(h){
          return '<div class="item" data-rel="' + esc(h.rel) + '">' +
            '<div class="rel">' + esc(h.rel) + (h.line ? ':' + h.line : '') + '</div>' +
            (h.heading ? '<div class="desc">' + esc(h.heading) + '</div>' : '') +
            '<div class="snip">' + esc(h.text || '') + '</div></div>';
        }).join('');
        $('searchOut').innerHTML = '<div class="card"><div class="card-title">命中 ' + hits.length + ' 条</div>' + html + '</div>';
        Array.prototype.forEach.call(document.querySelectorAll('#searchOut .item'), function(el){
          el.onclick = function(){ DOC = el.getAttribute('data-rel'); CUR = 'docs'; nav(); render(); };
        });
      }).catch(function(e){ $('searchOut').innerHTML = '<div class="note danger">' + esc(e.message || e) + '</div>'; });
    }
    $('searchBtn').onclick = run;
    $('q').addEventListener('keydown', function(e){ if(e.key === 'Enter') run(); });
    resolve();
  });
};

RENDER.doctor = function(){
  return api('/api/doctor').then(function(d){
    var issues = d.issues || [], warnings = d.warnings || [];
    var notes = '';
    if(!issues.length && !warnings.length) notes = '<div class="note ok">✓ 体检通过</div>';
    issues.forEach(function(x){ notes += '<div class="note danger">✗ ' + esc(x) + '</div>'; });
    warnings.forEach(function(x){ notes += '<div class="note warn">⚠ ' + esc(x) + '</div>'; });
    $('pane').innerHTML =
      '<h2>体检</h2><p class="lead">工程记忆只读体检（与 memo_doctor 同口径）。</p>' +
      '<div class="row" style="gap:18px;margin-bottom:14px">' +
      '<div class="stat-cell"><div class="stat">' + esc(d.docs) + '</div><div class="stat-label">文档</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc(d.repos) + '</div><div class="stat-label">仓库记忆</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc(d.repoDirs) + '</div><div class="stat-label">代码仓</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc((d.scanRoots && d.scanRoots.total) || 0) + '</div><div class="stat-label">扫描根</div></div>' +
      '</div>' + notes;
  });
};

RENDER.git = function(){
  return api('/api/git').then(function(d){
    var repos = d.repos || {};
    var html = Object.keys(repos).map(function(name){
      var r = repos[name] || {};
      var changed = (r.changed || []).map(function(c){ return '<div class="mono" style="font-size:12px">' + esc((c.rel || '') + ' (' + (c.status || '') + ')') + '</div>'; }).join('');
      var unpushed = (r.unpushed || []).map(function(u){ return '<div class="mono" style="font-size:12px">' + esc((u.sha || '') + ' ' + (u.subject || '')) + '</div>'; }).join('');
      var badge = r.clean ? '<span class="badge ok">干净</span>' : '<span class="badge warn">有改动</span>';
      return '<div class="card"><div class="card-title">' + esc(name) + ' ' + badge + '</div>' +
        '<div class="row" style="font-size:12.5px;color:var(--text2)">分支 <span class="mono">' + esc(r.branch || '—') + '</span>' +
        (r.upstream ? ' · 上游 <span class="mono">' + esc(r.upstream) + '</span>' : '') +
        (r.behind ? ' · 落后 ' + esc(r.behind) : '') + '</div>' +
        (r.detail ? '<div class="note warn" style="margin-top:8px">' + esc(r.detail) + '</div>' : '') +
        (changed ? '<div style="margin-top:8px"><div class="stat-label">改动</div>' + changed + '</div>' : '') +
        (unpushed ? '<div style="margin-top:8px"><div class="stat-label">未推提交</div>' + unpushed + '</div>' : '') +
        '</div>';
    }).join('');
    $('pane').innerHTML = '<h2>Git 同步</h2><p class="lead">记忆仓库只读 git 状态（与 memo_status 同口径）。</p>' +
      (html || '<div class="note info">没有找到记忆仓库。</div>');
  });
};

(function(){
  TOKEN = sessionStorage.getItem('memo-token') || '';
  var m = new URLSearchParams(location.search).get('token');
  if(m){ TOKEN = m; sessionStorage.setItem('memo-token', TOKEN); }
  $('token').value = TOKEN;
  $('connectBtn').onclick = function(){
    TOKEN = $('token').value.trim();
    if(!TOKEN) return;
    sessionStorage.setItem('memo-token', TOKEN);
    loadStatus().then(function(){ nav(); render(); })
      .catch(function(e){ alert('连接失败：' + (e.message || e)); });
  };
  $('token').addEventListener('keydown', function(e){ if(e.key === 'Enter') $('connectBtn').click(); });
  nav();
  if(TOKEN){
    loadStatus().catch(function(){});
    render();
  } else {
    renderLogin();
  }
})();
</script>
</body></html>""".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # 只打到 stderr，不写文件
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, payload: dict, ctype: str = "application/json; charset=utf-8"):
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        token = q.get("token", [""])[0] or self.headers.get("X-Memo-Token", "")
        if not TOKEN or not hmac.compare_digest(token, TOKEN):
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        if parsed.path in ("/", "/index.html"):
            self._send_html(INDEX_HTML)
            return
        handler = ROUTES.get(parsed.path)
        if handler is None:
            self._send(404, {"ok": False, "error": "not found"})
            return
        try:
            self._send(200, handler(q))
        except Exception as exc:
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main(argv=None) -> int:
    global TOKEN, CODE_ROOT
    ap = argparse.ArgumentParser(description="memo-mcp 只读 HTTP 管理端口")
    ap.add_argument("--host", default=os.environ.get("MEMO_WEB_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MEMO_WEB_PORT", "8090")))
    args = ap.parse_args(argv)

    TOKEN = (os.environ.get("MEMO_WEB_TOKEN") or "").strip()
    if not TOKEN:
        print("✗ MEMO_WEB_TOKEN 未设置，拒绝启动（避免管理端口裸奔）", file=sys.stderr)
        return 2
    CODE_ROOT = (os.environ.get("CODE_ROOT") or "").strip() or os.path.join(
        os.path.expanduser("~"), "code")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"memo-mcp web 管理端口：http://{args.host}:{args.port}（只读，token 认证）",
          file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
