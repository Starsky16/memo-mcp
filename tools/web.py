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

    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        token = q.get("token", [""])[0] or self.headers.get("X-Memo-Token", "")
        if not TOKEN or not hmac.compare_digest(token, TOKEN):
            self._send(401, {"ok": False, "error": "unauthorized"})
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
