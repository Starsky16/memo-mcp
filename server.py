#!/usr/bin/env python3
"""memo-mcp —— 记忆 MCP 服务器（stdio / Streamable HTTP）。

一个独立的记忆 MCP 服务器：不挂钩子、不自动注入，模型想查就调。

  stdio：python server.py
  HTTP ：python server.py --http --host 0.0.0.0 --port 8091
         （streamable-http 端点 /mcp，Authorization: Bearer <PIN/密码>）

  MCP 工具
    memories_search    在写下来的工程记忆（Markdown）里检索
    memories_open      打开一份工程记忆全文
    memories_catalog   工程记忆目录
    memories_recall    检索对话记忆（SQLite：BM25 + 向量）
    memories_read      按 ref 读一条对话记忆原文
    remember_conclusion 把一条结论写进 Markdown 的指定节
    append_log         往 Markdown 日志追加一条日期叙事
    split_history      拆分超过体积上限的结论文件
    memo_status        查/提交/推送记忆仓库的 git 状态
    memo_doctor        工程记忆体检（只读）

数据：
  · SQLite  $DSH_HOME/memo-mcp/memories.db（只含记忆域的表）
  · Markdown 在 CODE_ROOT 的工程记忆仓 / 私人记忆仓（目录名自动探测，
    可用 MEMO_ENGINEERING_DIR / MEMO_PERSONAL_DIR 显式指定）
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import threading
import time
from typing import Annotated

from zeromcp import McpServer

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import memory_core as mc  # noqa: E402
import gitsync  # noqa: E402
import md_index  # noqa: E402
import doctor as mdoctor  # noqa: E402
from embedding import LocalEmbedder  # noqa: E402
import memo_write as mw  # noqa: E402
from version import __version__  # noqa: E402

TOOL_EXCERPT_CHARS = 200
TOOL_RECALL_MAX = 20
TOOL_READ_CHARS = 2000


# ---------------------------------------------------------------------------
# 路径 / 配置
# ---------------------------------------------------------------------------

def _dsh_home() -> str:
    return (os.environ.get("DSH_HOME") or "").strip() or os.path.join(os.path.expanduser("~"), ".dsh")


def _mcp_home() -> str:
    return (os.environ.get("MEMO_MCP_HOME") or "").strip() or os.path.join(_dsh_home(), "memo-mcp")


DB_PATH = os.path.join(_mcp_home(), "memories.db")
MODEL_DIR = (os.environ.get("MEMO_MCP_MODEL_DIR") or "").strip() or os.path.join(
    _dsh_home(), "models", "bge-small-zh-v1.5"
)


def _code_root() -> str:
    """代码根：CODE_ROOT → ~/code（取第一个含工程记忆仓的）。"""
    explicit = (os.environ.get("CODE_ROOT") or "").strip()
    if explicit:
        return explicit
    for c in (os.path.join(os.path.expanduser("~"), "code"),
              os.path.join(os.path.expanduser("~"), "projects", "code")):
        if os.path.isdir(os.path.join(c, mw.engineering_dir(c))):
            return c
    return os.path.join(os.path.expanduser("~"), "code")


CODE_ROOT = _code_root()


def _owner() -> str:
    doc = mc._read_owner_doc()
    return str(doc.get("owner") or "")


def _clip(text: str | None, limit: int) -> dict:
    t = str(text or "")
    if len(t) <= limit:
        return {"text": t, "truncated": False, "totalChars": len(t)}
    return {"text": t[:limit], "truncated": True, "totalChars": len(t)}


# ---------------------------------------------------------------------------
# store / embedder（懒加载）
# ---------------------------------------------------------------------------

# ⚠️ 必须是 RLock：_get_embedder 持锁时还会调 _get_store()，普通 Lock 会自锁
#     （实测：工具调用直接挂死，无任何输出）。
_lock = threading.RLock()
_store = None
_embedder = None


def _get_store():
    global _store
    with _lock:
        if _store is None:
            _store = mc.MemoryStore(DB_PATH, schema_path=os.path.join(_HERE, "schema.sql"))
        return _store


def _get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            emb = LocalEmbedder(MODEL_DIR)
            try:
                _get_store().set_vec_model(getattr(emb, "model", "") or "")
            except Exception:
                pass
            _embedder = emb
        return _embedder


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

server = McpServer("memo-mcp", version=__version__)
# 工具抛异常时 zeromcp 默认把完整 traceback 回给客户端；这里只回一行错误消息。
server.tools.redact_exceptions = True


# ---- 读：Markdown 工程记忆 ------------------------------------------------

@server.tool
def memories_search(
    query: Annotated[str, "关键词。中文两字词也能查"],
    scope: Annotated[str, "限定范围，如 repo:ClassIsland / personal / global"] = "",
    kind: Annotated[str, "限定类型：status / log / history / rule / prose / journal / index"] = "",
    since: Annotated[str, "只查这之后的小节（YYYY-MM-DD，仅对 log/history 生效）"] = "",
    limit: Annotated[int, "最多返回几条，默认 20"] = 20,
) -> str:
    """在写下来的工程记忆里检索（各仓的结论/日志/规则，以及个人记忆）。查的是文档里明确写下的结论，适合回答「当时是怎么定案的」「某件事的坑是什么」。可以按 scope（如 repo:ClassIsland、personal、global）和 kind（status/log/history/rule/prose/journal/index）收窄。"""
    q = str(query or "").strip()
    if not q:
        raise ValueError("memories_search: query 不能为空")
    limit_n = max(1, min(int(limit or 20), 100))
    hits = None
    if not since:
        try:
            store = _get_store()
            md_index.ensure_index(store, CODE_ROOT)
            qvec = None
            try:
                emb = _get_embedder()
                if emb.enabled:
                    qvec = emb.embed_one(q)
            except Exception:
                qvec = None
            hits = md_index.search(
                store, q, scope=scope or None, kind=kind or None,
                since=None, limit=limit_n, query_vec=qvec,
            )
        except Exception:
            hits = None
    if hits is None:
        hits = mc.search_files(
            q, code_root=CODE_ROOT, scope=scope or None, kind=kind or None,
            since=since or None, limit=limit_n,
        )
    clipped = [{**h, "text": _clip(h.get("text"), TOOL_EXCERPT_CHARS)["text"]} for h in hits]
    return json.dumps({"ok": True, "query": q, "count": len(clipped), "hits": clipped}, ensure_ascii=False)


@server.tool
def memories_open(rel: Annotated[str, "文件路径，如 memory/repos/ClassIsland.md"]) -> str:
    """打开一份工程记忆的全文（用 memories_search 拿到的 rel 路径）。"""
    r = str(rel or "").strip()
    if not r:
        raise ValueError("memories_open: rel 不能为空")
    return json.dumps(mc.open_file(r, code_root=CODE_ROOT), ensure_ascii=False)


@server.tool
def memories_catalog(
    scope: Annotated[str, "限定范围，如 repo:ClassIsland / personal / global"] = "",
    include_all: Annotated[bool, "是否列出所有 scope（含 personal）"] = False,
) -> str:
    """列出工程记忆文件的目录（一行一文件）。"""
    res = mc.catalog_files(code_root=CODE_ROOT, scope=scope or None, include_all=bool(include_all))
    return json.dumps(res, ensure_ascii=False)


# ---- 读：SQLite 对话记忆 --------------------------------------------------

@server.tool
def memories_recall(
    query: Annotated[str, "关键词或一句话。中文两字词也能查"],
    tier: Annotated[str, "限定层级：L0 原话 / L1 事实 / L3 事件；不传则全部"] = "",
    limit: Annotated[int, "最多返回几条，默认 8、最多 20"] = 8,
) -> str:
    """检索「对话记忆」——你和我聊过的话里存下来的原话、事实、事件。与 memories_search 不同：那个查写下来的工程文档，这个查聊天中沉淀的记忆库。每条只给摘录（约 200 字），要原文用返回的 ref 调 memories_read。"""
    q = str(query or "").strip()
    if not q:
        raise ValueError("memories_recall: query 不能为空")
    n = max(1, min(int(limit or 8), TOOL_RECALL_MAX))
    tier_u = str(tier or "").strip().upper()

    store = _get_store()
    emb = _get_embedder()
    qvec = emb.embed_one(q) if emb.enabled else None

    owner = _owner()
    scopes = [f"private:{owner}", "global"] if owner else ["global"]
    hits = store.search(
        query=q, query_vec=qvec, top_k=n, tiers=[tier_u] if tier_u else None,
        scopes=scopes, requester=owner,
    )
    items = []
    for h in hits[:n]:
        d = h.to_dict()
        items.append({
            "id": d["id"], **({"ref": d["ref"]} if d.get("ref") else {}),
            "tier": d["tier"], "text": _clip(d["text"], TOOL_EXCERPT_CHARS)["text"],
            "score": d["score"], "ts": d["ts"],
        })
    return json.dumps({"ok": True, "query": q, "tier": tier_u or "all", "count": len(items), "items": items},
                      ensure_ascii=False)


@server.tool
def memories_read(ref: Annotated[str, "memories_recall 返回的 ref（m1.…）"]) -> str:
    """按 ref 读一条「对话记忆」的原文（ref 来自 memories_recall）。原文被改过时会返回 sourceChanged 和一个新 ref。"""
    r = str(ref or "").strip()
    if not r:
        raise ValueError("memories_read: ref 不能为空")
    parsed = mc.decode_memory_ref(r)
    if parsed is None:
        return json.dumps({"ok": False, "code": "invalidRef", "error": "ref 无效：不是记忆 ref（m1.…）的格式"},
                          ensure_ascii=False)
    mem_id, _digest = parsed
    item = _get_store().get_memory(mem_id)
    if item is None:
        return json.dumps({"ok": False, "code": "notFound", "error": f"这条记忆不在了：id={mem_id}"},
                          ensure_ascii=False)
    if item["ref"] != r:
        return json.dumps({
            "ok": False, "code": "sourceChanged",
            "error": "这条记忆改过了，ref 指向的是旧内容",
            "ref": item["ref"], "item": item,
        }, ensure_ascii=False)
    clipped = _clip(item.get("text"), TOOL_READ_CHARS)
    return json.dumps({
        "ok": True, "ref": item["ref"], "id": item["id"], "tier": item["tier"],
        "text": clipped["text"],
        **({"truncated": True, "totalChars": clipped["totalChars"]} if clipped["truncated"] else {}),
    }, ensure_ascii=False)


# ---- 写：Markdown ---------------------------------------------------------

def _write_and_report(mutate, repo, kind, topic, date, message, tool_name) -> dict:
    """公共写路径：解析目标文件 → 读 → mutate → 写。不自动提交（T19）。"""
    root = CODE_ROOT
    try:
        target = mw.resolve_memo_path(root, repo, kind=kind, topic=topic, date=date)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    f = mw.read_memo(target["abs"])
    if not f["exists"]:
        return {
            "ok": False,
            "error": f"文件不存在：{target['rel']}",
            "hint": ("私人记忆的主题文件在私人记忆仓的 memory/ 下；先确认 topic（现有文件看 INDEX.md）"
                     if target["repoName"] == mw.personal_dir(CODE_ROOT)
                     else "先确认仓名对不对（用 memories_catalog 看现有文件）"),
        }
    res = mutate(f["body"])
    if not res or res.get("ok") is False:
        return {
            "ok": False, "wrote": target["rel"], "error": res.get("error") if res else "写入失败",
            **({"wouldBe": res["wouldBe"]} if res and res.get("wouldBe") else {}),
        }
    written = mw.write_memo(target["abs"], res["text"], meta=f["meta"])
    out = {
        "ok": True, "wrote": target["rel"], "repo": target["repoName"], "bytes": written["bytes"],
    }
    if res.get("warn"):
        out["warn"] = res.get("warnText") or "接近上限，该拆了"
    out["hint"] = ("已写入本地（未提交）。调 memo_status(action='commit', message='…', "
                   f"paths=['{target['rel']}']) 提交并推送")
    return out


@server.tool
def remember_conclusion(
    repo: Annotated[str, "仓名（如某个项目仓）、global，或 personal"],
    section: Annotated[str, "节名（如 关键坑 / 工程惯例 / 待办）；前缀匹配即可"],
    text: Annotated[str, "结论正文，一条 bullet 的内容，不要带开头的「- 」"],
    message: Annotated[str, "commit 信息。写清这次加了什么、为什么"],
    topic: Annotated[str, "只在 repo='personal' 时用：主题文件名（如 02-personality）"] = "",
) -> str:
    """把一条**结论**写进仓库记忆的指定节。结论 = 「以后该怎么做」，不是「今天做了什么」。跟 append_log 的分工：这个是结论（写进 <仓>.md，按需用 memories_open 读），那个是叙事（写进 .log.md）。它只负责插入，不会删改已有内容——要推翻旧结论用 Edit 手工改。⚠️ 返回 ok:false 不代表没写进去：文件可能已写入、只是没提交，看 wrote 字段。"""
    r = str(repo or "").strip()
    sec = str(section or "").strip()
    body = str(text or "").strip()
    msg = str(message or "").strip()
    top = str(topic or "").strip()
    if not r:
        raise ValueError("remember_conclusion: repo 不能为空")
    if not sec:
        raise ValueError("remember_conclusion: section 不能为空")
    if not body:
        raise ValueError("remember_conclusion: text 不能为空")
    if not msg:
        raise ValueError("remember_conclusion: message 不能为空（commit 信息要写清为什么改）")
    if r == mw.PERSONAL_REPO and not top:
        guessed = mw.resolve_personal_topic(CODE_ROOT, sec)
        if not guessed.get("ok"):
            return json.dumps({"ok": False, "error": guessed.get("error")}, ensure_ascii=False)
        top = guessed["topic"]
    out = _write_and_report(
        lambda b: mw.insert_bullet(b, sec, body), r, "status", top, "", msg, "remember_conclusion",
    )
    return json.dumps(out, ensure_ascii=False)


@server.tool
def append_log(
    repo: Annotated[str, "仓名（如某个项目仓）、global，或 personal"],
    text: Annotated[str, "这一条叙事，不要带开头的「- 」"],
    message: Annotated[str, "commit 信息，写清这次记了什么"],
    date: Annotated[str, "日期 YYYY-MM-DD，默认今天（本地时区）"] = "",
) -> str:
    """往仓库的事件日志（<仓>.log.md）追加一条日期叙事。什么时候用：干完一件事、收工的时候。写「今天做了什么」，不写结论。同日期的小节已存在就追加到它末尾，否则新建一个小节。"""
    r = str(repo or "").strip()
    body = str(text or "").strip()
    msg = str(message or "").strip()
    d = str(date or "").strip()
    if not r:
        raise ValueError("append_log: repo 不能为空")
    if not body:
        raise ValueError("append_log: text 不能为空")
    if not msg:
        raise ValueError("append_log: message 不能为空")
    if not d:
        import datetime
        d = datetime.date.today().isoformat()
    out = _write_and_report(
        lambda b: mw.append_log_entry(b, d, body), r, "log", "", d, msg, "append_log",
    )
    return json.dumps(out, ensure_ascii=False)


@server.tool
def split_history(
    repo: Annotated[str, "仓名（如某个项目仓）"],
    sections: Annotated[list[str], "要搬走的节名（前缀匹配）。只搬这些"],
    topic: Annotated[str, "主题，用于生成文件名，如「早期迭代」"],
    message: Annotated[str, "commit 信息，写清拆了什么、为什么"],
    summary: Annotated[str, "一句话摘要，写进主文件的归档表"] = "",
) -> str:
    """结论文件超过 18432B 时用：把点名的节搬到 history-NN-<主题>.md，主文件只留索引。会校验零丢失，不通过就一个文件都不写。只搬你在 sections 里点名的节。"""
    r = str(repo or "").strip()
    secs = [str(s) for s in (sections or []) if str(s or "").strip()]
    top = str(topic or "").strip()
    msg = str(message or "").strip()
    if not r:
        raise ValueError("split_history: repo 不能为空")
    if not secs:
        raise ValueError("split_history: sections 不能为空（必须点名要搬哪些节）")
    if not top:
        raise ValueError("split_history: topic 不能为空")
    if not msg:
        raise ValueError("split_history: message 不能为空")
    if r == mw.PERSONAL_REPO:
        return json.dumps({
            "ok": False,
            "error": "split_history 只用于工程结论文件；私人记忆不进体积闸，不需要拆分",
        }, ensure_ascii=False)
    try:
        target = mw.resolve_memo_path(CODE_ROOT, r, kind="status")
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    try:
        res = mw.apply_split(target["root"], target["rel"], move=secs, topic=top,
                             summary=str(summary or "").strip() or top)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    if not res.get("ok"):
        return json.dumps(res, ensure_ascii=False)
    paths = [target["rel"], *[p["rel"] for p in res["parts"]]]
    return json.dumps({
        "ok": True, "wrote": paths, "parts": res["parts"], "keptBytes": res.get("keptBytes", 0),
        "hint": f"已写入本地（未提交）。调 memo_status(action='commit', message='…', paths={paths}) 提交并推送",
    }, ensure_ascii=False)


# ---- git ------------------------------------------------------------------

def _repo_roots() -> list[tuple[str, str]]:
    out = []
    for name in (mw.engineering_dir(CODE_ROOT), mw.personal_dir(CODE_ROOT)):
        root = os.path.join(CODE_ROOT, name)
        if os.path.isdir(root):
            out.append((name, root))
    return out


def _git_proxy() -> str:
    return (os.environ.get("CMEM_GIT_PROXY") or "").strip()


@server.tool
def memo_status(
    action: Annotated[str, "省略 = 只查；'commit' / 'push' / 'sync' / 'pull'"] = "",
    message: Annotated[str, "action='commit'/'sync' 时必填"] = "",
    paths: Annotated[list[str] | None, "指定文件（相对所属仓根）"] = None,
) -> str:
    """查写了什么、有没有推上去；写完记忆用它提交推送、推失败时用它补救。返回 branch / upstream / clean / changed / unpushed / behind。action 省略 = 只查（纯本地，不联网）；'commit' = 校验 + 提交（不推，必须给 message）；'push' = 把已提交未推的推上去；'sync' = 校验 + 提交 + 推送；'pull' = 从远端拉最新。"""
    act = str(action or "").strip().lower()
    msg = str(message or "").strip()
    raw_paths = [str(p).strip() for p in (paths or []) if str(p or "").strip()]
    proxy = _git_proxy()

    def status_all(fetch: bool = False) -> dict:
        repos = {}
        changed, unpushed = [], []
        behind = 0
        ok = True
        details = []
        for name, root in _repo_roots():
            st = gitsync.status(root, fetch=fetch, proxy=proxy)
            repos[name] = st
            if not st.get("ok"):
                ok = False
                if st.get("detail"):
                    details.append(f"{name}: {st['detail']}")
                continue
            for c in st.get("changed") or []:
                changed.append({**c, "repo": name})
            for u in st.get("unpushed") or []:
                unpushed.append({**u, "repo": name})
            behind = max(behind, int(st.get("behind") or 0))
        return {"ok": ok, "clean": len(changed) == 0, "changed": changed, "unpushed": unpushed,
                "behind": behind, "repos": repos, "detail": "; ".join(details)}

    if not act:
        return json.dumps(status_all(False), ensure_ascii=False)

    if act == "pull":
        results = []
        for name, root in _repo_roots():
            res = gitsync.sync(root, fetch=True, pull=True, proxy=proxy)
            results.append({"repo": name, "result": res})
        return json.dumps({"ok": all(r["result"].get("ok") for r in results), "action": act,
                           "results": results}, ensure_ascii=False)

    if act == "push":
        st = status_all(False)
        eng = mw.engineering_dir(CODE_ROOT)
        repos = sorted({str(u.get("repo") or eng) for u in st.get("unpushed") or []})
        if not repos:
            return json.dumps({"ok": True, "pushed": "nothing_to_push",
                               "note": "两个仓都没有已提交未推的提交"}, ensure_ascii=False)
        results = []
        for name, root in _repo_roots():
            if name not in repos:
                continue
            res = gitsync.sync(root, push=True, proxy=proxy)
            results.append({"repo": name, "result": res})
        failed = [r for r in results if not r["result"].get("ok")]
        return json.dumps({"ok": len(failed) == 0, "action": act, "results": results}, ensure_ascii=False)

    if act in ("commit", "sync"):
        if not msg:
            return json.dumps({
                "ok": False, "error": f"action='{act}' 需要 message",
                "hint": "commit 信息要写清「改了什么、为什么」",
            }, ensure_ascii=False)

        groups: dict[str, list[str]] = {}
        if raw_paths:
            for rel in raw_paths:
                repo = mw.engineering_dir(CODE_ROOT)
                if not os.path.exists(os.path.join(CODE_ROOT, repo, rel)) and \
                        os.path.exists(os.path.join(CODE_ROOT, mw.personal_dir(CODE_ROOT), rel)):
                    repo = mw.personal_dir(CODE_ROOT)
                groups.setdefault(repo, []).append(rel)
        else:
            st = status_all(False)
            import re as _re
            pat = _re.compile(r"^(memory|journal|rules)/")
            for c in st.get("changed") or []:
                rel = str(c.get("rel") or "")
                if not rel or not pat.match(rel):
                    continue
                repo = str(c.get("repo") or mw.engineering_dir(CODE_ROOT))
                groups.setdefault(repo, []).append(rel)
        if not groups:
            return json.dumps({"ok": True, "commit": "nothing_to_commit",
                               "note": "两个仓的 memory/ journal/ rules/ 下都没有改动"}, ensure_ascii=False)
        results = []
        for name, root in _repo_roots():
            rels = groups.get(name)
            if not rels:
                continue
            res = gitsync.sync(root, commit=True, push=(act == "sync"), paths=rels,
                               message=msg, proxy=proxy)
            results.append({"repo": name, "paths": rels, "result": res})
        failed = [r for r in results if not r["result"].get("ok")]
        check_failed = [r for r in results if r["result"].get("commit") == "check_failed"]
        out = {"ok": len(failed) == 0, "action": act, "message": msg, "results": results}
        if check_failed:
            out["hint"] = ("记忆校验没过，已拒绝提交：按 results[].result.check.errors 修 —— "
                           "log/journal 不许改历史行、结论文件超 20480B 先 split_history、"
                           "结论文件要有 front matter description、软链别写成普通文件")
        elif failed:
            out["hint"] = "看 results 里的 detail / commit 字段"
        return json.dumps(out, ensure_ascii=False)

    return json.dumps({"ok": False, "error": f"不认识的 action：{act}",
                       "hint": "省略 / 'pull' / 'commit' / 'push' / 'sync'"}, ensure_ascii=False)


@server.tool
def memo_doctor() -> str:
    """工程记忆体检（只读）：扫描根缺失、目录内文件缺 description / description 过长、结论文件超 20480B、有 .git 无记忆文件。本机没 clone 某仓（有记忆无仓库）不算问题。"""
    return json.dumps(mdoctor.report(CODE_ROOT), ensure_ascii=False)


def _http_auth_token() -> tuple[str, bool, str]:
    """MCP HTTP 的 Bearer 口令。

    MEMO_MCP_AUTH_TOKEN > MEMO_WEB_PASSWORD > MEMO_WEB_PIN > $MEMO_MCP_HOME/mcp-token.txt（不存在则生成）。
    MCP 的 token 与 Web 管理页的 PIN 分开存，改 Web PIN 不影响 MCP 连接。
    返回 (token, generated_new, token_file)。
    """
    for key in ("MEMO_MCP_AUTH_TOKEN", "MEMO_WEB_PASSWORD", "MEMO_WEB_PIN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            if key == "MEMO_WEB_PIN" and not (val.isdigit() and 4 <= len(val) <= 6):
                raise SystemExit("MEMO_WEB_PIN 必须是 4-6 位数字")
            return val, False, ""
    token_file = os.path.join(_mcp_home(), "mcp-token.txt")
    existing = ""
    try:
        if os.path.exists(token_file):
            existing = open(token_file, encoding="utf-8").read().strip()
    except OSError:
        existing = ""
    if len(existing) >= 16:
        return existing, False, token_file
    token = secrets.token_urlsafe(24)
    try:
        os.makedirs(os.path.dirname(token_file), exist_ok=True)
        with open(token_file, "w", encoding="utf-8") as f:
            f.write(token + "\n")
        os.chmod(token_file, 0o600)
    except OSError:
        pass
    return token, True, token_file


def _run_http(host: str, port: int) -> int:
    from zeromcp import McpAuthInfo

    token, using_default, pin_file = _http_auth_token()

    @server.oauth(resource="memo-mcp",
                  authorization_servers=[f"http://{host}:{port}"],
                  scopes_supported=["mcp"])
    def _verify(token_header: str, resource: str):
        if hmac.compare_digest(str(token_header), token):
            return McpAuthInfo(subject="memo-mcp", scopes=frozenset({"mcp"}))
        return None

    server.serve(host, port, background=True, path_prefix="")
    print(f"memo-mcp MCP HTTP：http://{host}:{port}/mcp（Authorization: Bearer <PIN/密码>）",
          file=sys.stderr)
    if using_default:
        print(f"MCP 认证 token：{token}（已写入 {pin_file}，请配置到 MCP 客户端的 Authorization: Bearer）",
              file=sys.stderr)
    else:
        print(f"MCP 认证 token 来自 {pin_file or '环境变量'}", file=sys.stderr)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="memo-mcp 记忆 MCP 服务器")
    ap.add_argument("--http", action="store_true",
                    default=os.environ.get("MEMO_MCP_HTTP", "").lower() in ("1", "true", "yes"),
                    help="以 Streamable HTTP 方式运行（默认 stdio）")
    ap.add_argument("--host", default=os.environ.get("MEMO_MCP_HTTP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("MEMO_MCP_HTTP_PORT", "8091")))
    _args = ap.parse_args()
    if _args.http:
        sys.exit(_run_http(_args.host, _args.port))
    server.stdio()
