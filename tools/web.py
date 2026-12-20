#!/usr/bin/env python3
"""memo-mcp 的只读 HTTP 管理端口（标准库，零依赖）。

启动：
    python3 tools/web.py --port 8090
    MEMO_WEB_PIN=1234 python3 tools/web.py
    MEMO_WEB_PASSWORD='...' python3 tools/web.py

认证（密码/PIN，不再是 URL token）：
  · MEMO_WEB_PASSWORD 优先；否则 MEMO_WEB_PIN（4-6 位数字）。
  · 两个都没设时自动生成 6 位默认 PIN，打印到 stderr 并写入
    $MEMO_MCP_HOME/web-pin.txt（权限 600），不会静默启动失败。
  · POST /api/login {"secret": "..."} 登录，签发 HttpOnly 会话 cookie
    （默认 24h，MEMO_WEB_SESSION_TTL 可调）。PIN 连续失败 5 次锁 IP 15 分钟。
  · 可设 MEMO_WEB_ALLOW_IPS（逗号分隔）限制来源；默认限流 60 次/分钟/IP。
  · 可选 HTTPS：--cert/--key 或 MEMO_WEB_CERT/MEMO_WEB_KEY。

端点（除 /api/login /api/auth-info 外都要登录）：
    GET  /                      管理首页（未登录显示登录页）
    GET  /api/auth-info         认证模式、是否默认 PIN（不泄漏 PIN）
    POST /api/login             登录：{"secret": "..."}
    POST /api/logout            登出
    POST /api/pin               改 PIN：{"current": "...", "new": "..."}
    GET  /api/health            健康检查
    GET  /api/status            版本、DB 统计、工具列表、scope 分布
    GET  /api/catalog           工程记忆目录（?scope= &group_by=scope|kind）
    GET  /api/open?rel=<路径>   读一篇工程记忆
    GET  /api/search?q=<关键词> 工程记忆检索（子串）
    GET  /api/doctor            工程记忆体检（结构化 details）
    GET  /api/git               memo_status 的只读 git 状态

只读：除改 PIN 写 web-pin.txt 外，不做任何记忆写入/重建/备份。
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import ssl
import sys
import threading
import time
from http.cookies import SimpleCookie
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

CODE_ROOT = ""
AUTH_MODE = "pin"
SECRET = ""
PIN_FILE = ""
USING_DEFAULT_PIN = False
SECRET_FROM_FILE = False
SESSION_TTL = 86400
STARTED_AT = time.time()

_SESSIONS: dict[str, float] = {}
_SESSIONS_LOCK = threading.Lock()
_LOGIN_FAILS: dict[str, tuple[int, float]] = {}
_FAILS_LOCK = threading.Lock()
_RATE: dict[str, list[float]] = {}
_RATE_LOCK = threading.Lock()
RATE_LIMIT = 60
RATE_WINDOW = 60.0
ALLOW_IPS: set[str] | None = None

_MODEL_INFO: dict | None = None
_MODEL_LOCK = threading.Lock()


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


def _model_dir() -> str:
    explicit = (os.environ.get("MEMO_MCP_MODEL_DIR") or "").strip()
    if explicit:
        return explicit
    dsh = (os.environ.get("DSH_HOME") or "").strip() or os.path.join(
        os.path.expanduser("~"), ".dsh")
    return os.path.join(dsh, "models", "bge-small-zh-v1.5")


def _model_info() -> dict:
    global _MODEL_INFO
    with _MODEL_LOCK:
        if _MODEL_INFO is None:
            try:
                from embedding import LocalEmbedder
                emb = LocalEmbedder(_model_dir())
                h = emb.health()
                _MODEL_INFO = {"enabled": bool(h.get("enabled")), "model": h.get("model"),
                               "dim": h.get("dim"), "platform_warning": h.get("platform_warning")}
            except Exception as exc:
                _MODEL_INFO = {"enabled": False, "model": None, "dim": None,
                               "error": f"{type(exc).__name__}: {exc}"}
        return _MODEL_INFO


def _health_payload() -> dict:
    db = _db_path()
    out = {"ok": True, "version": __version__, "db_integrity": "missing",
           "model_enabled": False, "uptime_seconds": round(time.time() - STARTED_AT, 1),
           "schema_version": None}
    if os.path.exists(db):
        try:
            with _store() as st:
                h = st.health()
                out["db_integrity"] = h["integrity"]
                out["schema_version"] = h["schema_version"]
                out["ok"] = bool(h["ok"])
                out["wal_bytes"] = h.get("wal_bytes")
                out["memories"] = h.get("memories")
        except Exception as exc:
            out["ok"] = False
            out["error"] = f"{type(exc).__name__}: {exc}"
    mi = _model_info()
    out["model_enabled"] = bool(mi.get("enabled"))
    if mi.get("platform_warning"):
        out["model_warning"] = mi["platform_warning"]
    return out


def _status_payload() -> dict:
    db = _db_path()
    out = {"ok": True, "version": __version__, "tools": TOOL_NAMES, "db": db,
           "stats": {}, "health": {}, "docScopes": {}}
    out["health"] = _health_payload()
    if not os.path.exists(db):
        out["note"] = "数据库尚未创建（MCP 首次写入或 md_index.py 重建后生成）"
    else:
        try:
            with _store() as st:
                out["stats"] = st.stats()
        except Exception as exc:
            out["error"] = f"DB 读不到：{type(exc).__name__}: {exc}"
    out["model"] = _model_info()
    try:
        roots = mc.md_resolve_roots(CODE_ROOT)
        docs = mc.md_scan(roots)
        scopes = {"global": 0, "repo": 0, "personal": 0, "other": 0}
        for d in docs:
            sc = str(d.get("scope") or "")
            if sc == "personal":
                scopes["personal"] += 1
            elif sc == "global":
                scopes["global"] += 1
            elif sc.startswith("repo:"):
                scopes["repo"] += 1
            else:
                scopes["other"] += 1
        out["docScopes"] = scopes
        out["docsTotal"] = len(docs)
    except Exception:
        pass
    return out


def _catalog_docs(scope: str = "") -> list[dict]:
    roots = mc.md_resolve_roots(CODE_ROOT)
    docs = mc.md_scan(roots)
    out = []
    for d in docs:
        if scope and str(d.get("scope") or "") != scope:
            continue
        out.append({
            "rel": d.get("rel"), "scope": d.get("scope"), "kind": d.get("kind"),
            "description": d.get("description") or "",
            "bytes": int(d.get("bytes") or 0),
            "in_catalog": bool(d.get("in_catalog")),
        })
    out.sort(key=lambda x: (str(x.get("scope") or ""), str(x.get("rel") or "")))
    return out


def _catalog_payload(scope: str = "", group_by: str = "") -> dict:
    payload = mc.catalog_files(code_root=CODE_ROOT, scope=scope or None, include_all=True)
    docs = _catalog_docs(scope)
    payload["docs"] = docs
    if group_by in ("scope", "kind"):
        groups: dict[str, list[dict]] = {}
        for d in docs:
            key = str(d.get("scope") or "") if group_by == "scope" else str(d.get("kind") or "")
            groups.setdefault(key, []).append(d)
        payload["groups"] = {k: v for k, v in sorted(groups.items())}
    return payload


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
    "/api/catalog": lambda q: _catalog_payload(
        q.get("scope", [""])[0], q.get("group_by", [""])[0]),
    "/api/open": lambda q: _open_payload(q.get("rel", [""])[0]),
    "/api/search": lambda q: _search_payload(
        q.get("q", [""])[0],
        int(q.get("limit", ["20"])[0]) if q.get("limit", ["20"])[0].isdigit() else 20,
    ),
    "/api/doctor": lambda q: doctor.report(CODE_ROOT),
    "/api/git": lambda q: _git_payload(),
    "/api/health": lambda q: _health_payload(),
}

ROUTES_NOAUTH = {
    "/api/auth-info": lambda q: {
        "ok": True, "mode": AUTH_MODE, "default_pin": USING_DEFAULT_PIN,
        "pin_file": PIN_FILE if AUTH_MODE == "pin" else None,
        "session_ttl": SESSION_TTL,
    },
}


# ---------------------------------------------------------------------------
# 认证 / 会话 / 限流
# ---------------------------------------------------------------------------

def _resolve_auth() -> None:
    global AUTH_MODE, SECRET, PIN_FILE, USING_DEFAULT_PIN, SECRET_FROM_FILE
    pw = (os.environ.get("MEMO_WEB_PASSWORD") or "").strip()
    pin = (os.environ.get("MEMO_WEB_PIN") or "").strip()
    if pw:
        AUTH_MODE, SECRET = "password", pw
        PIN_FILE, USING_DEFAULT_PIN, SECRET_FROM_FILE = "", False, False
        return
    if pin:
        if not (pin.isdigit() and 4 <= len(pin) <= 6):
            raise ValueError("MEMO_WEB_PIN 必须是 4-6 位数字")
        AUTH_MODE, SECRET = "pin", pin
        PIN_FILE, USING_DEFAULT_PIN, SECRET_FROM_FILE = "", False, False
        return
    # 没设环境变量：生成/复用默认 PIN（不静默失败）
    PIN_FILE = os.path.join(_mcp_home(), "web-pin.txt")
    existing = ""
    try:
        if os.path.exists(PIN_FILE):
            existing = open(PIN_FILE, encoding="utf-8").read().strip()
    except OSError:
        existing = ""
    if existing and existing.isdigit() and 4 <= len(existing) <= 6:
        SECRET = existing
        SECRET_FROM_FILE = True
    else:
        SECRET = "".join(secrets.choice("0123456789") for _ in range(6))
        try:
            os.makedirs(os.path.dirname(PIN_FILE), exist_ok=True)
            with open(PIN_FILE, "w", encoding="utf-8") as f:
                f.write(SECRET + "\n")
            os.chmod(PIN_FILE, 0o600)
        except OSError as exc:
            print(f"⚠️ 写 {PIN_FILE} 失败：{exc}", file=sys.stderr)
        SECRET_FROM_FILE = False
    AUTH_MODE = "pin"
    USING_DEFAULT_PIN = True


def _new_session() -> str:
    token = secrets.token_urlsafe(32)
    with _SESSIONS_LOCK:
        now = time.time()
        for k, exp in list(_SESSIONS.items()):
            if exp <= now:
                _SESSIONS.pop(k, None)
        _SESSIONS[token] = now + SESSION_TTL
    return token


def _session_ok(token: str) -> bool:
    if not token:
        return False
    with _SESSIONS_LOCK:
        exp = _SESSIONS.get(token)
        if exp is None:
            return False
        if exp <= time.time():
            _SESSIONS.pop(token, None)
            return False
        return True


def _drop_session(token: str) -> None:
    with _SESSIONS_LOCK:
        _SESSIONS.pop(token, None)


def _rate_ok(ip: str) -> bool:
    now = time.time()
    with _RATE_LOCK:
        hits = _RATE.setdefault(ip, [])
        hits[:] = [t for t in hits if now - t < RATE_WINDOW]
        if len(hits) >= RATE_LIMIT:
            return False
        hits.append(now)
        return True


def _ip_allowed(ip: str) -> bool:
    return ALLOW_IPS is None or ip in ALLOW_IPS


def _check_lock(ip: str) -> tuple[bool, int]:
    now = time.time()
    with _FAILS_LOCK:
        item = _LOGIN_FAILS.get(ip)
        if not item:
            return True, 0
        count, locked_until = item
        if locked_until and locked_until > now:
            return False, int(locked_until - now)
        return True, 0


def _record_fail(ip: str) -> None:
    now = time.time()
    with _FAILS_LOCK:
        count = _LOGIN_FAILS.get(ip, (0, 0.0))[0] + 1
        locked_until = now + 900.0 if count >= 5 else 0.0
        if count >= 5:
            count = 0
        _LOGIN_FAILS[ip] = (count, locked_until)


def _clear_fail(ip: str) -> None:
    with _FAILS_LOCK:
        _LOGIN_FAILS.pop(ip, None)


def _verify_secret(candidate: str) -> bool:
    return bool(SECRET) and hmac.compare_digest(candidate, SECRET)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _log(event: str, **fields) -> None:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event}
    rec.update(fields)
    try:
        sys.stderr.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sys.stderr.flush()
    except Exception:
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = "memo-mcp-web/" + __version__
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # 请求日志在 _log_request 里结构化输出

    # -- 响应 -------------------------------------------------------------

    def _base_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")

    def _send(self, code: int, payload: dict, cookie: str | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self._base_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)
        self._status = code

    def _send_html(self, body: bytes, code: int = 200) -> None:
        self.send_response(code)
        self._base_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        self._status = code

    def _cookie_token(self) -> str:
        raw = self.headers.get("Cookie", "")
        if not raw:
            return ""
        try:
            c = SimpleCookie()
            c.load(raw)
            m = c.get("memo_session")
            return m.value if m else ""
        except Exception:
            return ""

    def _authed(self) -> bool:
        return _session_ok(self._cookie_token())

    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else ""

    def _read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > 16384:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def _begin(self, method: str) -> bool:
        self._start = time.time()
        self._status = 0
        self._method = method
        self._path = urlparse(self.path).path
        ip = self._client_ip()
        if not _ip_allowed(ip):
            self._send(403, {"ok": False, "error": "ip not allowed"})
            return False
        if not _rate_ok(ip):
            self._send(429, {"ok": False, "error": "rate limit exceeded"})
            return False
        return True

    def _end(self) -> None:
        _log("request", ip=self._client_ip(), method=getattr(self, "_method", ""),
             path=getattr(self, "_path", ""), status=getattr(self, "_status", 0),
             duration_ms=round((time.time() - getattr(self, "_start", time.time())) * 1000, 2))

    # -- 路由 -------------------------------------------------------------

    def do_GET(self):
        if not self._begin("GET"):
            return self._end()
        try:
            parsed = urlparse(self.path)
            q = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
                return
            if parsed.path in ROUTES_NOAUTH:
                self._send(200, ROUTES_NOAUTH[parsed.path](q))
                return
            if not self._authed():
                self._send(401, {"ok": False, "error": "unauthorized"})
                return
            handler = ROUTES.get(parsed.path)
            if handler is None:
                self._send(404, {"ok": False, "error": "not found"})
                return
            self._send(200, handler(q))
        except Exception as exc:
            _log("error", path=getattr(self, "_path", ""), error=f"{type(exc).__name__}: {exc}")
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            self._end()

    def do_POST(self):
        if not self._begin("POST"):
            return self._end()
        try:
            parsed = urlparse(self.path)
            ip = self._client_ip()
            if parsed.path == "/api/login":
                body = self._read_json()
                candidate = str(body.get("secret") or body.get("password") or "")
                locked, remain = _check_lock(ip)
                if not locked:
                    self._send(429, {"ok": False, "error": "locked",
                                     "retry_after": remain,
                                     "message": f"失败次数过多，{remain} 秒后再试"})
                    return
                if not _verify_secret(candidate):
                    _record_fail(ip)
                    _log("login_fail", ip=ip)
                    self._send(401, {"ok": False, "error": "invalid"})
                    return
                _clear_fail(ip)
                token = _new_session()
                cookie = (f"memo_session={token}; HttpOnly; SameSite=Strict; Path=/; "
                          f"Max-Age={SESSION_TTL}")
                _log("login_ok", ip=ip)
                self._send(200, {"ok": True, "mode": AUTH_MODE}, cookie=cookie)
                return
            if parsed.path == "/api/logout":
                token = self._cookie_token()
                _drop_session(token)
                cookie = "memo_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
                self._send(200, {"ok": True}, cookie=cookie)
                return
            if parsed.path == "/api/pin":
                if not self._authed():
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return
                if AUTH_MODE != "pin":
                    self._send(400, {"ok": False, "error": "密码由环境变量管理，不能在这里改"})
                    return
                body = self._read_json()
                cur = str(body.get("current") or "")
                new = str(body.get("new") or "")
                if not _verify_secret(cur):
                    self._send(401, {"ok": False, "error": "当前 PIN 不对"})
                    return
                if not (new.isdigit() and 4 <= len(new) <= 6):
                    self._send(400, {"ok": False, "error": "新 PIN 需要 4-6 位数字"})
                    return
                global SECRET, USING_DEFAULT_PIN
                SECRET = new
                USING_DEFAULT_PIN = False
                path = PIN_FILE or os.path.join(_mcp_home(), "web-pin.txt")
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(new + "\n")
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
                    PIN_FILE = path
                except OSError as exc:
                    self._send(500, {"ok": False, "error": f"写 PIN 文件失败：{exc}"})
                    return
                self._send(200, {"ok": True})
                return
            self._send(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            _log("error", path=getattr(self, "_path", ""), error=f"{type(exc).__name__}: {exc}")
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            self._end()


# ---------------------------------------------------------------------------
# 前端页面（单文件，零依赖）
# ---------------------------------------------------------------------------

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
header{display:flex;align-items:center;gap:10px;padding:14px 20px;border-bottom:1px solid var(--border-subtle);flex-wrap:wrap}
h1{font-size:16px;margin:0;font-weight:650;letter-spacing:-.01em}
.badge{font-size:11px;padding:1px 7px;border-radius:var(--radius-pill);font-weight:500;background:var(--bg-muted);color:var(--text2)}
.badge.blue{background:var(--accent-soft);color:var(--accent)}
.badge.ok{background:var(--ok-soft);color:var(--ok)}
.badge.warn{background:var(--warn-soft);color:var(--warn)}
.badge.danger{background:var(--danger-soft);color:var(--danger)}
.mono{font-family:var(--mono)}
.head-right{margin-left:auto;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
input{font:inherit;padding:7px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--bg);color:var(--text);outline:none;min-width:0}
input:focus{border-color:var(--accent)}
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
#menuBtn{display:none}
main{padding:18px 22px 24px}
h2{font-size:15px;font-weight:650;margin:0 0 4px;letter-spacing:-.01em}
.lead{font-size:12.5px;line-height:1.7;color:var(--text2);margin:0 0 18px}
.card{border:1px solid var(--border-subtle);border-radius:var(--radius);padding:14px 16px;margin-bottom:14px;background:var(--bg)}
.card-title{font-size:12px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--text3);margin-bottom:12px;display:flex;align-items:center;gap:8px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.stat{font-size:22px;font-weight:650;line-height:1.2;color:var(--text)}
.stat-label{font-size:12px;color:var(--text2)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.stat-cell{min-width:0}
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
.spinner{display:inline-block;width:12px;height:12px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .7s linear infinite;vertical-align:-1px}
@keyframes spin{to{transform:rotate(360deg)}}
details.group{border:1px solid var(--border-subtle);border-radius:var(--radius-sm);margin-bottom:10px;padding:6px 10px}
details.group>summary{cursor:pointer;font-weight:600;font-size:12.5px;padding:4px 0;user-select:none}
details.group[open]>summary{margin-bottom:6px}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:10px;font-size:12px;color:var(--text2)}
.bar-row{display:flex;align-items:center;gap:8px;margin:4px 0;font-size:12px}
.bar-label{width:72px;color:var(--text2)}
.bar-track{flex:1;height:10px;background:var(--bg-muted);border-radius:5px;overflow:hidden}
.bar-fill{height:100%;background:var(--accent);border-radius:5px}
.bar-num{width:36px;text-align:right;color:var(--text2)}
.login-wrap{max-width:360px;margin:40px auto}
.login-wrap .card{padding:20px}
@media (max-width:640px){
  header{padding:10px 12px}
  main{padding:14px 12px 20px}
  .app{padding-bottom:24px}
  .stats{grid-template-columns:repeat(2,1fr)}
  .card{padding:10px 12px}
  pre{font-size:11px}
  #menuBtn{display:inline-block}
  nav .navrow{display:none}
  nav.open .navrow{display:flex}
}
</style></head>
<body>
<div class="app">
  <header>
    <h1>memo-mcp</h1>
    <span class="badge blue" id="version">v—</span>
    <div class="head-right" id="authArea"></div>
  </header>
  <nav id="nav" style="display:none">
    <button class="ghost sm" id="menuBtn" type="button">☰ 菜单</button>
    <div class="navrow" id="navrow"></div>
    <div class="navrow" id="navrow2"></div>
  </nav>
  <main id="pane"></main>
  <div class="foot">只读管理端口 · 密码/PIN 认证 · 不写入记忆</div>
</div>
<script>
var CUR = 'overview';
var DOC = null;
var STATE = {docs: [], page: 1, q: '', hits: [], searchPage: 1, autoTimer: null, authed: false};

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

function api(path, opts){
  var o = Object.assign({credentials:'same-origin', headers:{}}, opts || {});
  if(o.body && !o.headers['Content-Type']) o.headers['Content-Type'] = 'application/json';
  return fetch(path, o).then(function(r){
    return r.json().catch(function(){ return {ok:false, error:'HTTP ' + r.status}; }).then(function(d){
      if(r.status === 401){ STATE.authed = false; showLogin(); throw new Error('未登录或会话已过期'); }
      if(!r.ok) throw new Error((d && d.error) || ('HTTP ' + r.status));
      return d;
    });
  });
}

function errView(e, retry){
  var msg = esc(e && e.message ? e.message : e);
  return '<div class="note danger"><div style="flex:1">请求失败：' + msg + '</div>' +
    (retry ? '<button class="sm ghost" id="retryBtn">重试</button>' : '') + '</div>';
}
function spin(){ return '<div class="note info"><span class="spinner"></span> 加载中…</div>'; }

function showLogin(msg){
  if(STATE.autoTimer){ clearInterval(STATE.autoTimer); STATE.autoTimer = null; }
  STATE.authed = false;
  $('nav').style.display = 'none';
  $('nav').classList.remove('open');
  $('authArea').innerHTML = '';
  $('version').textContent = 'v—';
  api('/api/auth-info').then(function(info){
    var mode = info.default_pin ? '请输入 PIN（默认 PIN 见服务启动日志或 web-pin.txt）' : (info.mode === 'pin' ? '请输入 PIN' : '请输入密码');
    $('pane').innerHTML =
      '<div class="login-wrap"><h2>登录</h2><p class="lead">这个管理端口需要密码/PIN 认证。</p>' +
      (msg ? '<div class="note danger">' + esc(msg) + '</div>' : '') +
      '<div class="card"><div class="row"><input id="secret" type="password" placeholder="' + esc(mode) + '" style="flex:1;width:100%" autocomplete="off">' +
      '<button class="primary" id="loginBtn">登录</button></div><div id="loginMsg" style="margin-top:10px"></div></div></div>';
    function doLogin(){
      var secret = $('secret').value.trim();
      if(!secret) return;
      $('loginBtn').disabled = true;
      fetch('/api/login', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({secret: secret})}).then(function(r){
          return r.json().catch(function(){ return {ok:false, error:'HTTP ' + r.status}; }).then(function(d){
            if(!r.ok){
              var extra = d && d.retry_after ? '（' + d.retry_after + ' 秒后重试）' : '';
              throw new Error((d && d.error === 'locked' ? '失败次数过多，锁定中' : (d && d.error === 'invalid' ? '密码/PIN 不对' : (d && d.error) || '登录失败')) + extra);
            }
            return d;
          });
        }).then(function(){
          boot();
        }).catch(function(e){
          $('loginMsg').innerHTML = '<div class="note danger">' + esc(e.message || e) + '</div>';
          $('loginBtn').disabled = false;
        });
    }
    $('loginBtn').onclick = doLogin;
    $('secret').addEventListener('keydown', function(e){ if(e.key === 'Enter') doLogin(); });
  }).catch(function(e){
    $('pane').innerHTML = errView(e, false);
  });
}

function boot(){
  api('/api/auth-info').then(function(info){
    var btn = '';
    if(info.mode === 'pin') btn = '<button class="sm ghost" id="pinBtn">改 PIN</button>';
    $('authArea').innerHTML = btn + '<button class="sm ghost" id="logoutBtn">登出</button>';
    if($('pinBtn')) $('pinBtn').onclick = showPinForm;
    $('logoutBtn').onclick = function(){
      fetch('/api/logout', {method:'POST', credentials:'same-origin'}).then(function(){ showLogin(''); });
    };
    return api('/api/status').then(function(d){ $('version').textContent = 'v' + (d.version || '—'); });
  }).then(function(){
    STATE.authed = true;
    $('nav').style.display = '';
    nav();
    render();
  }).catch(function(e){
    if(String(e.message || e).indexOf('未登录') < 0) errView(e, true);
  });
}

function showPinForm(){
  $('pane').innerHTML =
    '<h2>修改 PIN</h2><p class="lead">当前 PIN 用于登录此管理端口（4-6 位数字）。</p>' +
    '<div class="card"><div class="row" style="margin-bottom:8px"><input id="curPin" type="password" placeholder="当前 PIN" style="flex:1"></div>' +
    '<div class="row" style="margin-bottom:8px"><input id="newPin" type="password" placeholder="新 PIN（4-6 位数字）" style="flex:1"></div>' +
    '<div class="row"><button class="primary" id="savePinBtn">保存</button><button class="ghost" id="cancelPinBtn">取消</button></div>' +
    '<div id="pinMsg" style="margin-top:10px"></div></div>';
  $('cancelPinBtn').onclick = function(){ render(); };
  $('savePinBtn').onclick = function(){
    var cur = $('curPin').value.trim(), nw = $('newPin').value.trim();
    api('/api/pin', {method:'POST', body: JSON.stringify({current: cur, new: nw})}).then(function(){
      $('pinMsg').innerHTML = '<div class="note ok">已保存</div>';
      $('curPin').value = ''; $('newPin').value = '';
    }).catch(function(e){ $('pinMsg').innerHTML = '<div class="note danger">' + esc(e.message || e) + '</div>'; });
  };
}

function nav(){
  var menu = $('nav');
  $('menuBtn').onclick = function(){ menu.classList.toggle('open'); };
  ['navrow', 'navrow2'].forEach(function(rowId, i){
    var el = $(rowId);
    el.innerHTML = '';
    PANES.filter(function(p){ return (i === 0) === !p.small; }).forEach(function(p){
      var b = document.createElement('div');
      b.className = 'chip' + (p.small ? ' small' : '') + (CUR === p.id ? ' on' : '');
      b.textContent = p.glyph + ' ' + p.title;
      b.onclick = function(){ if(!STATE.authed){ showLogin(''); return; } CUR = p.id; DOC = null; menu.classList.remove('open'); nav(); render(); };
      el.appendChild(b);
    });
  });
}

function render(){
  if(!STATE.authed){ showLogin(''); return; }
  var pane = $('pane');
  if(STATE.autoTimer){ clearInterval(STATE.autoTimer); STATE.autoTimer = null; }
  pane.innerHTML = spin();
  var fn = RENDER[CUR] || RENDER.overview;
  fn().catch(function(e){
    pane.innerHTML = errView(e, true);
    var b = $('retryBtn');
    if(b) b.onclick = function(){ render(); };
  });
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
    var health = d.health || {};
    var scopeHtml = '';
    if(d.docScopes){
      var sc = d.docScopes;
      var labels = {global:'全局', repo:'仓库记忆', personal:'私人记忆', other:'其他'};
      var total = (sc.global||0)+(sc.repo||0)+(sc.personal||0)+(sc.other||0);
      scopeHtml = '<div class="card"><div class="card-title">记忆分布（' + total + ' 篇文档）</div>';
      Object.keys(labels).forEach(function(k){
        var n = sc[k] || 0; var pct = total ? Math.round(n*100/total) : 0;
        scopeHtml += '<div class="bar-row"><span class="bar-label">' + labels[k] + '</span>' +
          '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%"></div></div>' +
          '<span class="bar-num">' + n + '</span></div>';
      });
      scopeHtml += '</div>';
    }
    var modelNote = '';
    var m = d.model || {};
    if(m.platform_warning) modelNote = '<div class="note warn">' + esc(m.platform_warning) + '</div>';
    $('pane').innerHTML =
      '<h2>概览</h2><p class="lead">memo-mcp 服务自身状态（只读）。</p>' + note + modelNote +
      '<div class="card"><div class="card-title">数据库</div><div class="stats">' + cells + '</div>' +
      '<div style="margin-top:10px;font-size:12px;color:var(--text2)" class="mono">' + esc(d.db || '') + '</div>' +
      '<div style="margin-top:6px;font-size:12px;color:var(--text2)">健康：' +
      (health.ok ? '<span class="badge ok">ok</span>' : '<span class="badge danger">异常</span>') +
      ' · integrity=' + esc(health.db_integrity || '—') + ' · schema v' + esc(health.schema_version || '—') +
      ' · 向量模型 ' + (health.model_enabled ? '<span class="badge ok">已启用</span>' : '<span class="badge">未启用</span>') +
      '</div></div>' +
      scopeHtml +
      '<div class="card"><div class="card-title">工具（' + (d.tools || []).length + '）</div><div class="row">' + tools + '</div></div>' +
      '<div class="card"><div class="card-title">自动刷新</div><label style="font-size:12.5px"><input type="checkbox" id="autoRefresh"> 每 30 秒刷新概览</label></div>';
    $('autoRefresh').onchange = function(){
      if(STATE.autoTimer){ clearInterval(STATE.autoTimer); STATE.autoTimer = null; }
      if(this.checked){ STATE.autoTimer = setInterval(function(){ if(CUR === 'overview') RENDER.overview().catch(function(){}); }, 30000); }
    };
  });
};

function kindBadge(k){
  var tones = {status:'blue', log:'', history:'', rule:'warn', prose:'', journal:'', index:'blue'};
  return '<span class="badge ' + (tones[k] || '') + '" style="margin-left:6px">' + esc(k || '') + '</span>';
}

function groupKey(scope){
  if(scope === 'global') return '全局';
  if(scope === 'personal') return '私人';
  if(String(scope || '').indexOf('repo:') === 0) return '仓库记忆';
  return '其他';
}

RENDER.docs = function(){
  if(DOC) return renderDoc();
  return api('/api/catalog').then(function(d){
    STATE.docs = d.docs || [];
    STATE.page = 1; STATE.q = '';
    $('pane').innerHTML =
      '<h2>工程记忆</h2><p class="lead">写下来的工程记忆目录（Markdown 是唯一事实源）。按分组折叠、每页 20 条，点一份看全文。</p>' +
      '<div class="card"><div class="row" style="margin-bottom:10px"><input id="docFilter" placeholder="筛选路径或描述" style="flex:1"></div>' +
      '<div id="docGroups"></div><div id="docPager"></div></div>';
    $('docFilter').oninput = function(){ STATE.q = this.value.trim().toLowerCase(); STATE.page = 1; renderDocsList(); };
    renderDocsList();
  });
};

function renderDocsList(){
  var q = STATE.q;
  var filtered = STATE.docs.filter(function(x){
    return !q || (String(x.rel)+' '+String(x.description)).toLowerCase().indexOf(q) >= 0;
  });
  var PER = 20;
  var pages = Math.max(1, Math.ceil(filtered.length / PER));
  if(STATE.page > pages) STATE.page = pages;
  var slice = filtered.slice((STATE.page-1)*PER, STATE.page*PER);
  var groups = {};
  slice.forEach(function(x){
    var g = groupKey(x.scope);
    (groups[g] = groups[g] || []).push(x);
  });
  var html = '';
  Object.keys(groups).forEach(function(g){
    html += '<details class="group" open><summary>' + esc(g) + ' · ' + groups[g].length + ' 条</summary>';
    groups[g].forEach(function(x){
      html += '<div class="item doc-item" data-rel="' + esc(x.rel) + '"><div class="rel">' + esc(x.rel) + kindBadge(x.kind) + '</div>' +
        (x.description ? '<div class="desc">' + esc(x.description) + '</div>' : '') + '</div>';
    });
    html += '</details>';
  });
  if(!html) html = '<div class="note info">没有匹配的条目。</div>';
  $('docGroups').innerHTML = html;
  $('docPager').innerHTML = pages > 1 ? pagerHtml(STATE.page, pages, 'doc') : '';
  Array.prototype.forEach.call(document.querySelectorAll('.doc-item'), function(el){
    el.onclick = function(){ DOC = el.getAttribute('data-rel'); render(); };
  });
  bindPager('doc', function(p){ STATE.page = p; renderDocsList(); });
}

function pagerHtml(page, pages, kind){
  return '<div class="pager"><button class="sm ghost pager-btn" data-kind="' + kind + '" data-page="' + (page-1) + '" ' + (page<=1?'disabled':'') + '>上一页</button>' +
    '<span>第 ' + page + ' / ' + pages + ' 页</span>' +
    '<button class="sm ghost pager-btn" data-kind="' + kind + '" data-page="' + (page+1) + '" ' + (page>=pages?'disabled':'') + '>下一页</button></div>';
}
function bindPager(kind, go){
  Array.prototype.forEach.call(document.querySelectorAll('.pager-btn[data-kind="' + kind + '"]'), function(b){
    b.onclick = function(){ go(parseInt(b.getAttribute('data-page'), 10)); };
  });
}

function renderDoc(){
  return api('/api/open?rel=' + encodeURIComponent(DOC)).then(function(d){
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
  // 先鉴权再显示搜索框：未授权时会话过期时直接回登录页，不渲染表单
  return api('/api/health').then(function(){
    return new Promise(function(resolve){
      $('pane').innerHTML =
        '<h2>检索</h2><p class="lead">在写下来的工程记忆里做子串检索。</p>' +
        '<div class="card"><div class="row"><input id="q" placeholder="关键词，如 doctor" style="flex:1"><button class="primary" id="searchBtn">检索</button></div></div>' +
        '<div id="searchOut"></div>';
      function run(){
        var q = $('q').value.trim();
        if(!q) return;
        $('searchOut').innerHTML = spin();
        api('/api/search?q=' + encodeURIComponent(q) + '&limit=100').then(function(d){
          STATE.hits = d.hits || [];
          STATE.searchPage = 1;
          STATE.q = q;
          renderSearchList();
        }).catch(function(e){ $('searchOut').innerHTML = '<div class="note danger">' + esc(e.message || e) + '</div>'; });
      }
      $('searchBtn').onclick = run;
      $('q').addEventListener('keydown', function(e){ if(e.key === 'Enter') run(); });
      resolve();
    });
  });
};

function renderSearchList(){
  var PER = 20;
  var hits = STATE.hits;
  var pages = Math.max(1, Math.ceil(hits.length / PER));
  var page = Math.min(Math.max(1, STATE.searchPage), pages);
  var slice = hits.slice((page-1)*PER, page*PER);
  if(!hits.length){ $('searchOut').innerHTML = '<div class="note info">没找到「' + esc(STATE.q) + '」。</div>'; return; }
  var html = slice.map(function(h){
    return '<div class="item search-item" data-rel="' + esc(h.rel) + '">' +
      '<div class="rel">' + esc(h.rel) + (h.line ? ':' + h.line : '') + kindBadge(h.kind) + '</div>' +
      (h.heading ? '<div class="desc">' + esc(h.heading) + '</div>' : '') +
      '<div class="snip">' + esc(h.text || '') + '</div></div>';
  }).join('');
  $('searchOut').innerHTML = '<div class="card"><div class="card-title">命中 ' + hits.length + ' 条</div>' + html +
    (pages > 1 ? pagerHtml(page, pages, 'search') : '') + '</div>';
  Array.prototype.forEach.call(document.querySelectorAll('.search-item'), function(el){
    el.onclick = function(){ DOC = el.getAttribute('data-rel'); CUR = 'docs'; nav(); render(); };
  });
  bindPager('search', function(p){ STATE.searchPage = p; renderSearchList(); });
}

RENDER.doctor = function(){
  return api('/api/doctor').then(function(d){
    var details = d.details || [];
    var errors = details.filter(function(x){ return x.severity === 'error'; });
    var warns = details.filter(function(x){ return x.severity !== 'error'; });
    var TYPE = {missing_scan_root:'扫描根缺失', missing_description:'缺 description',
      too_large:'超体积', near_limit:'接近上限', description_too_long:'description 过长',
      no_memory_file:'缺记忆文件'};
    function list(arr, cls, ico){
      return arr.map(function(x){
        return '<div class="note ' + cls + '"><div style="flex:1">' +
          '<span class="badge" style="margin-right:6px">' + esc(TYPE[x.type] || x.type) + '</span>' +
          (x.rel ? '<span class="mono" style="cursor:pointer;text-decoration:underline" data-rel="' + esc(x.rel) + '">' + esc(x.rel) + '</span> ' : '') +
          '<div style="margin-top:2px">' + esc(x.message) + '</div>' +
          (x.suggestion ? '<div style="margin-top:2px;opacity:.9">建议：' + esc(x.suggestion) + '</div>' : '') +
          '</div></div>';
      }).join('');
    }
    var notes = '';
    if(!errors.length && !warns.length) notes = '<div class="note ok">✓ 体检通过</div>';
    else notes = (errors.length ? '<div class="card-title">错误（' + errors.length + '）</div>' + list(errors, 'danger', '✗') : '') +
                 (warns.length ? '<div class="card-title">提醒（' + warns.length + '）</div>' + list(warns, 'warn', '⚠') : '');
    $('pane').innerHTML =
      '<h2>体检</h2><p class="lead">工程记忆只读体检（与 memo_doctor 同口径）。 <button class="sm ghost" id="rerunDoctor">重新体检</button></p>' +
      (d.ok ? '<div class="note ok">✓ 体检通过</div>' : '') +
      '<div class="stats" style="margin-bottom:14px">' +
      '<div class="stat-cell"><div class="stat">' + esc(d.docs) + '</div><div class="stat-label">文档</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc(d.repos) + '</div><div class="stat-label">仓库记忆</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc(d.repoDirs) + '</div><div class="stat-label">代码仓</div></div>' +
      '<div class="stat-cell"><div class="stat">' + esc((d.scanRoots && d.scanRoots.total) || 0) + '</div><div class="stat-label">扫描根</div></div>' +
      '</div>' + notes;
    $('rerunDoctor').onclick = function(){ render(); };
    Array.prototype.forEach.call(document.querySelectorAll('#pane [data-rel]'), function(el){
      el.onclick = function(){ DOC = el.getAttribute('data-rel'); CUR = 'docs'; nav(); render(); };
    });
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
  nav();
  api('/api/auth-info').then(function(info){
    return api('/api/status').then(function(d){ $('version').textContent = 'v' + (d.version || '—'); });
  }).then(function(){ boot(); }).catch(function(e){
    if(String(e.message || e).indexOf('未登录') >= 0) return;
    showLogin('');
  });
})();
</script>
</body></html>""".encode("utf-8")


def main(argv=None) -> int:
    global CODE_ROOT, SESSION_TTL, RATE_LIMIT, ALLOW_IPS
    ap = argparse.ArgumentParser(description="memo-mcp 只读 HTTP 管理端口")
    ap.add_argument("--host", default=os.environ.get("MEMO_WEB_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MEMO_WEB_PORT", "8090")))
    ap.add_argument("--cert", default=os.environ.get("MEMO_WEB_CERT", ""))
    ap.add_argument("--key", default=os.environ.get("MEMO_WEB_KEY", ""))
    args = ap.parse_args(argv)

    try:
        _resolve_auth()
    except ValueError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 2
    try:
        SESSION_TTL = max(60, int(os.environ.get("MEMO_WEB_SESSION_TTL") or 86400))
    except ValueError:
        SESSION_TTL = 86400
    try:
        RATE_LIMIT = max(1, int(os.environ.get("MEMO_WEB_RATE_LIMIT") or 60))
    except ValueError:
        RATE_LIMIT = 60
    allow = (os.environ.get("MEMO_WEB_ALLOW_IPS") or "").strip()
    ALLOW_IPS = {x.strip() for x in allow.split(",") if x.strip()} or None
    CODE_ROOT = (os.environ.get("CODE_ROOT") or "").strip() or os.path.join(
        os.path.expanduser("~"), "code")

    scheme = "http"
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    if args.cert and args.key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    mode_desc = "密码" if AUTH_MODE == "password" else "PIN"
    msg = f"memo-mcp web 管理端口：{scheme}://{args.host}:{args.port}（只读，{mode_desc} 认证）"
    if USING_DEFAULT_PIN:
        msg += f"\n默认 PIN：{SECRET}（已写入 {PIN_FILE}，请尽快在页面里改 PIN）"
    print(msg, file=sys.stderr)
    __import__("sys").stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
