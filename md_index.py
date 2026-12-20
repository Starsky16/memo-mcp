"""工程记忆的 SQLite 派生索引。

**问题**：工程记忆（Markdown）完全没进 SQL 时，每次检索都是「遍历磁盘 → 整行子串匹配」；
自然语言查询命中率低。同一批语料按 `##` 切块跑 BM25，命中率明显更高。

**做法**：
1. 按 `##` 节切块，返回节内文本
2. 可选上向量（由 `embed_fn` 提供；缺依赖/缺模型时退化 BM25）
3. rules/结论=L1，log/history=L3，**全部不衰减**
4. md 仍是唯一事实源 —— 这里只是**派生索引**，可以随时重建

⚠️ **不新增表**：复用 `memory` 表 + 已有的 BM25 倒排 + 向量列。
   用 `tags` 里的 `md:<rel>` 标记来源，`scope` 直接复用 `md_classify()` 的结果。
   重建时先按 tag 删旧的，再写新的 —— 幂等。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

import memory_core as mc

# 节标题（`## ` 起）。`###` 不另起一节 —— 它属于上一节的内容。
_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$")

# 单个节最多留多少字。超长的节（最大实测 13458B）按段落切碎，
# 否则一条 13KB 的「文档」会让 BM25 的 len 归一化失衡。
MAX_SECTION_CHARS = 1200

# 来源标记前缀：用它认「这条是 md 派生的」，重建时按它清旧
MD_TAG_PREFIX = "md:"
# 节起始行号（1 基），只用于检索结果回填；不影响来源识别
LINE_TAG_PREFIX = "mdline:"

# 增量快照的格式版本。v1 是 `{rel: {mtime, bytes}}`，
# v2 是 `{v:2, files: {rel: {fileHash, bytes, sections:[{heading, hash}]}}}`。
# 版本不符直接退化全量 —— 拿旧快照做节级 diff 会把所有节判成「变了」。
SNAPSHOT_VERSION = 2

# 分块重建的块大小。
#
# ⚠️ 为什么必须分块：第一版是「全部节 embed 完再写库」，向量与文本全堆在内存里，
# 小内存环境会 OOM，而且**一条都没写进去**（全有或全无）。改成每块算完立刻落库，
# 内存峰值从「全部」降到「一块」，崩了也有进度，重跑能接着来。
DEFAULT_CHUNK = 32


def _md_tag(rel: str) -> str:
    return MD_TAG_PREFIX + rel


def _line_tag(line: int) -> str:
    return f"{LINE_TAG_PREFIX}{int(line) + 1}"


def _text_hash(text: str) -> str:
    """节内容的身份。**按入库后的文本算**，这样能和库里的行直接对账。

    ⚠️ 不用行号当身份：行号会随文件改动漂移（上面插一节，下面全部 +N），
    拿它做 diff 会把没改的节判成「变了」。
    """
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _file_hash(hashes) -> str:
    """文件指纹 = 各节内容 hash 拼接后的 hash。

    ⚠️ 不用 mtime + bytes（旧版做法）：`git pull` 之后 mtime 必变、内容一字没改，
    旧版会把整个文件重算。内容 hash 不会。
    """
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()[:16]


def split_sections(doc: dict) -> list[dict]:
    """把一份 md 文档切成节。

    返回 `[{rel, scope, kind, heading, text, line, bytes, hash}]`。
    `text` 是节正文（含标题行，便于 BM25 命中标题词）；
    超过 `MAX_SECTION_CHARS` 的节再按空行切成几块，避免单条过长。
    `hash` 是**入库文本**的摘要（见 `stored_text`），用于节级增量对账。
    """
    rel = doc["rel"]
    body = doc["body"]
    lines = body.split("\n")

    out: list[dict] = []
    cur_head = ""
    cur_start = 0
    cur: list[str] = []

    def flush(end_line: int) -> None:
        if not cur:
            return
        text = "\n".join(cur).strip()
        if not text:
            return
        for chunk, offset in _chunk(text):
            out.append({
                "rel": rel,
                "scope": doc["scope"],
                "kind": doc["kind"],
                "heading": cur_head,
                "text": chunk,
                "line": cur_start + offset,
                "bytes": len(chunk.encode("utf-8")),
                "hash": _text_hash(stored_text(cur_head, chunk)),
            })

    for i, line in enumerate(lines):
        m = _SECTION_RE.match(line)
        if m:
            flush(i)
            cur_head = m.group(1).strip()
            cur_start = i
            cur = [line]
        else:
            cur.append(line)
    flush(len(lines))
    return out


def stored_text(heading: str, text: str) -> str:
    """节**入库后**的文本。切节、重建、增量对账三处必须用同一个函数。

    ⚠️ 为什么单独抽出来：增量 diff 要拿「库里那行的 text」跟「现在磁盘上的节」
    比。如果一边带标题、一边不带，hash 永远对不上，每次重建都会把全部节重算。
    """
    if heading and not text.startswith("## "):
        return f"## {heading}\n{text}"
    return text


def _chunk(text: str) -> list[tuple[str, int]]:
    """超长节按空行切成多块，返回 `[(块文本, 相对行偏移)]`。"""
    if len(text) <= MAX_SECTION_CHARS:
        return [(text, 0)]
    out: list[tuple[str, int]] = []
    paras = text.split("\n\n")
    buf: list[str] = []
    offset = 0
    buf_start = 0
    for para in paras:
        if buf and sum(len(x) + 2 for x in buf) + len(para) > MAX_SECTION_CHARS:
            out.append(("\n\n".join(buf), buf_start))
            offset += sum(x.count("\n") + 1 for x in buf)
            buf = []
            buf_start = offset
        if not buf:
            buf_start = offset
        buf.append(para)
        offset += para.count("\n") + 1
    if buf:
        out.append(("\n\n".join(buf), buf_start))
    return out


def tier_of(kind: str) -> str:
    """`md_classify` 的 kind → 我们的 tier。

    - rules / status（结论）/ prose / index / digest → **L1**（原子事实，可引用）
    - log / history / journal（叙事）→ **L3**（事件线）
    """
    if kind in ("log", "history", "journal"):
        return "L3"
    return "L1"


def collect(code_root: str | None = None, scan_roots=None) -> list[dict]:
    """扫全部 md 并切节。这是唯一碰磁盘的地方。"""
    roots = mc.md_resolve_roots(code_root, scan_roots=scan_roots)
    docs = mc.md_scan(roots)
    out: list[dict] = []
    for doc in docs:
        out.extend(split_sections(doc))
    return out


def fingerprint(code_root: str | None = None, scan_roots=None) -> str:
    """全部 md 的内容指纹：文件数 + 最大 mtime_ns + 总字节。

    只覆盖 journal 的老指纹（`rebuild.md_fingerprint`）不够 —— 工程记忆
    分布在 memory/ 与 rules/ 下，改了那些文件老指纹不变，索引就不会更新。
    """
    roots = mc.md_resolve_roots(code_root, scan_roots=scan_roots)
    files = []
    for d in roots["dirs"]:
        files.extend(mc._md_walk(d))
    if not files:
        return "empty"
    newest = 0
    total = 0
    for full in files:
        try:
            st = os.stat(full)
        except OSError:
            continue
        newest = max(newest, int(st.st_mtime_ns))
        total += int(st.st_size)
    h = hashlib.sha256(f"{len(files)}:{newest}:{total}".encode()).hexdigest()[:16]
    return f"{len(files)}:{h}"


def _existing_md_ids(store) -> dict[str, int]:
    """已有 md 派生行的 `{tag: id}`（重建时用来复用 id，避免向量白算）。"""
    out: dict[str, int] = {}
    try:
        rows = store.conn.execute(
            "SELECT id, tags FROM memory WHERE tags LIKE ?", (f'%"{MD_TAG_PREFIX}%',)
        ).fetchall()
    except Exception:
        return out
    for r in rows:
        try:
            tags = json.loads(r["tags"] or "[]")
        except Exception:
            continue
        for t in tags:
            if isinstance(t, str) and t.startswith(MD_TAG_PREFIX):
                out[t] = int(r["id"])
    return out


def list_md_rows(store) -> list[dict]:
    """库里全部 md 派生行：`[{id, rel, text, scope, tier, kind, line, heading}]`。

    增量 diff 必须拿到 `text`（拿 `text` 才能算 hash 与磁盘节对账）——
    旧的 `_existing_md_ids` 只回 `{tag: id}`，同一文件多个节共用 `md:<rel>`
    tag 会互相覆盖，于是「哪些节该删」根本算不出来。
    """
    out: list[dict] = []
    try:
        rows = store.conn.execute(
            "SELECT id, text, tags, scope, tier, summary FROM memory WHERE tags LIKE ?",
            (f'%"{MD_TAG_PREFIX}%',),
        ).fetchall()
    except Exception:
        return out
    for r in rows:
        try:
            tags = json.loads(r["tags"] or "[]")
        except Exception:
            continue
        rel = ""
        kind = ""
        line = 0
        for t in tags:
            if not isinstance(t, str):
                continue
            if t.startswith(MD_TAG_PREFIX):
                if not rel:
                    rel = t[len(MD_TAG_PREFIX):]
            elif t.startswith(LINE_TAG_PREFIX):
                try:
                    line = int(t[len(LINE_TAG_PREFIX):])
                except ValueError:
                    pass
            elif t and t != "md" and not kind:
                kind = t
        if rel:
            out.append({
                "id": int(r["id"]), "rel": rel, "text": r["text"] or "",
                "scope": str(r["scope"] or ""), "tier": str(r["tier"] or ""),
                "kind": kind, "line": line, "heading": str(r["summary"] or ""),
            })
    return out


def rebuild(store, code_root: str | None = None, scan_roots=None, *,
            dry_run: bool = False, with_vectors: bool = True,
            embed_fn=None, chunk_size: int | None = None,
            progress=None) -> dict:
    """重建工程记忆索引（幂等）。

    步骤：
      1. 切节
      2. 删掉所有旧的 md 派生行（按 tag 认）
      3. 逐节写进 `memory` 表（tier/scope/tags 照派生索引口径）
      4. 可选：算向量（`embed_fn(texts) -> list[vec|None]`）

    ⚠️ 删除与写入在同一个事务里：中途失败不会留下「删了旧的、新的没进去」。
    """
    sections = collect(code_root, scan_roots)
    if dry_run:
        by_tier: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for s in sections:
            by_tier[tier_of(s["kind"])] = by_tier.get(tier_of(s["kind"]), 0) + 1
            by_kind[s["kind"]] = by_kind.get(s["kind"], 0) + 1
        return {"ok": True, "dry_run": True, "sections": len(sections),
                "by_tier": by_tier, "by_kind": by_kind}

    # ⚠️ **先写后删**（2026-12-02 实测修正）：第一版是先 forget 所有旧行再写，
    # 中途 OOM 就「旧的没了、新的没进去」。现在改成写完再删陈旧的：
    # `add()` 本身有去重（同 tier + 同 scope + 同文本复用旧行），所以
    # 同一份 md 重跑不会重复堆，写的时候自然复用已有行。
    # （`_existing_md_ids` 在收尾处已不用；存活判定改按节 hash，见下。）

    vec_model = getattr(embed_fn, "model_id", None) if embed_fn else None

    added = 0
    skipped = 0
    vec_ok = 0
    vec_fail = 0
    done = 0

    # 分块：每块 embed → 立刻写库 → 释放。内存峰值从「全部」降到「一块」。
    chunk = max(1, int(chunk_size or DEFAULT_CHUNK))
    for start in range(0, len(sections), chunk):
        batch = sections[start:start + chunk]
        texts: list[str] = []
        for s in batch:
            # text 带上节标题：这样搜「配置三层分工」能命中标题本身
            texts.append(stored_text(s["heading"], s["text"]))

        vecs: list = [None] * len(texts)
        if with_vectors and embed_fn and texts:
            try:
                got = embed_fn(texts) or []
                for i, v in enumerate(got[:len(vecs)]):
                    if v:
                        vecs[i] = v
                    else:
                        vec_fail += 1
                vec_fail += max(0, len(texts) - len(got))
            except Exception:
                vec_fail += len(texts)

        for s, text, vec in zip(batch, texts, vecs):
            try:
                mid = store.add(mc.MemoryInput(
                    text=text,
                    tier=tier_of(s["kind"]),
                    subject=s["rel"],           # 用文件路径当 subject：可按文档筛
                    ts=time.time(),
                    # 工程结论不会因为时间久就变错 ⇒ 全部不衰减。
                    # ⚠️ 必须用 no_decay 而不是 half_life_days=None ——
                    # 后者在 add() 里表示「没传，用 tier 默认值」。
                    no_decay=True,
                    summary=s.get("heading") or None,
                    tags=[_md_tag(s["rel"]), s["kind"], _line_tag(s["line"])],
                    scope=s["scope"],
                    # ⚠️ 别写死 "public"：`personal`（私人记忆仓的 md 派生档）
                    # 全是私人事实，写死 public 等于只靠 scope 过滤当隔离。
                    # 按 scope 推导 —— private:*/personal → owner_only，其余 → public。
                    visibility=mc.default_visibility_for_scope(s["scope"]),
                    vec=vec,
                    vec_model=vec_model,
                ))
                if mid:
                    added += 1
                    if vec:
                        vec_ok += 1
                        # 幂等复用旧行时 add() 不更新 vec（只复用 id），显式写入。
                        # 新行 INSERT 已带 vec，再 UPDATE 一次无害。
                        try:
                            store.update_vec(int(mid), vec, vec_model)
                        except Exception:
                            vec_fail += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1
        done += len(batch)
        if progress:
            try:
                progress(done, len(sections))
            except Exception:
                pass
        # 显式释放这一块的引用，别等 GC
        del texts, vecs, batch

    # 收尾：删掉「这一轮没再出现」的旧行（文件被删/改了导致节消失）。
    #
    # ⚠️ 必须按**节**判存活，不能按文件：旧版拿
    # `{tag: id}`（每文件一行）判，同一文件里被删掉的节会跟着整个文件的 tag
    # 一起「活着」，于是永远删不掉 —— 实测 800 节 vs 799 行时，库里躺着 2 条
    # 已经不存在的记忆。
    # 存活键 = (scope, tier, 文本 hash)。⚠️ 必须带 scope 与 tier：
    #   · 不带 scope：A 仓的「## 关键坑」会替 B 仓那一节活着，互相掩护
    #   · 不带 tier：同文本在 status(L1) 与 history(L3) 里各有一行时会被误删一行
    # `add()` 的去重 key 也是 tier + scope + 文本 ⇒ 两边口径一致。
    alive = {
        (str(s.get("scope") or ""), tier_of(s["kind"]), _text_hash(stored_text(s["heading"], s["text"])))
        for s in sections
    }
    # 同一存活键只保留**一行**：`add()` 的去重本该合并同键行，但库里实测
    # 躺着同一节的重复副本（同 tier+scope+文本）。只按「在不在 alive 里」判会让
    # 这些副本全部活着，
    # 于是 search 同一个坑能返回 2–4 条。这里第一行留下，后面同键的删掉。
    seen: set = set()
    removed = 0
    for row in list_md_rows(store):
        key = (str(row.get("scope") or ""), str(row.get("tier") or ""), _text_hash(row["text"]))
        if key in alive and key not in seen:
            seen.add(key)
            continue
        try:
            store.forget(row["id"])
            removed += 1
        except Exception:
            pass

    # 全量也要产出 v2 快照：
    # 原来只有增量返回 `snapshot`，于是手动全量重建后 marker 里没有快照，
    # 下一次增量只能退化全量 —— 等于白跑一次，还看不到「哪些节变了」。
    snap: dict[str, dict] = {}
    by_rel: dict[str, list] = {}
    for sec in sections:
        by_rel.setdefault(sec["rel"], []).append(sec)
    for rel, secs in by_rel.items():
        snap[rel] = {
            "fileHash": _file_hash([x["hash"] for x in secs]),
            # ⚠️ bytes 只用于人读快照；增量判定只看 fileHash
            "bytes": sum(int(x.get("bytes") or 0) for x in secs),
            "sections": [{"heading": x["heading"], "hash": x["hash"]} for x in secs],
        }

    return {
        "ok": True,
        "sections": len(sections),
        "added": added,
        "skipped": skipped,
        "removed": removed,
        "vectors": vec_ok,
        "vectorFailures": vec_fail,
        "chunkSize": chunk,
        "snapshot": {"v": SNAPSHOT_VERSION, "files": snap},
    }


def rebuild_incremental(store, code_root: str | None = None, scan_roots=None, *,
                        with_vectors: bool = True, embed_fn=None,
                        prev: dict | None = None, chunk_size: int | None = None) -> dict:
    """增量重建：**节级 diff**，只碰真正变了的节。

    旧版有两个问题，都在实测里抓到过：

    1. 比较用 `mtime + bytes` ⇒ `git pull` 后 mtime 必变、内容一字没改，整个文件
       被重算（含向量）。
    2. 删行只删到「每个文件一行」：`_existing_md_ids` 回 `{tag: id}`，同一文件多个
       节共用 `md:<rel>` tag 会互相覆盖 ⇒ 节被删/改后**旧行残留**，`search` 会命中
       已经不存在的记忆。实测 dry-run 800 节 vs 统计 799 行。

    **新口径**：快照记到节级 `{rel: {fileHash, bytes, sections:[{heading, hash}]}}`。

    - `fileHash` 相同 ⇒ 整文件跳过（不看 mtime）
    - 文件变了 ⇒ 按内容 hash 做节级 diff：
      未变的节**连行都不删**、新增的节插入 + embed、消失的节按库内 text 精确删
    - 无快照 / 版本不符 / 快照节数与库里 `md:` 行数对不上 ⇒ 退化全量 `rebuild`，
      防止清单与库脱节（对不上时删行会删错或漏删）

    ⚠️ **节身份用内容 hash，不用 heading**：库里只存 text，没存 heading；
      而 heading 也不唯一（同名节、空 heading 的正文段都有）。内容 hash 是
      唯一能从两边都算出来的东西。

    ⚠️ **同名节合并是既有行为，不是本函数的 bug**：`store.add()` 按
      tier + scope + 归一化文本去重，两份 history 里**完全相同的段落**只会留一行。
      所以「磁盘节数」可能比「库里行数」多 —— 这不是残留，是去重。
    """
    roots = mc.md_resolve_roots(code_root, scan_roots=scan_roots)
    docs = mc.md_scan(roots)

    # 快照两种形态都要能吃：v2 是 `{v, files}`，v1（旧版）是裸的 `{rel: {...}}`。
    # ⚠️ 只认 v2 的 `files`；v1 一律当「不可信」→ 退化全量（拿 mtime 快照做节级
    # diff 会把所有节判成变了，还不如直接全量一次，顺带把旧残留清干净）。
    prev_raw = prev if isinstance(prev, dict) else {}
    if prev_raw.get("v") == SNAPSHOT_VERSION:
        prev = prev_raw.get("files") if isinstance(prev_raw.get("files"), dict) else {}
    else:
        prev = {} if not prev_raw else {"__v1__": prev_raw}

    # ---- 1. 切节 + 算 hash（只算 hash，不算向量） ----
    cur: dict[str, dict] = {}
    secs_by_rel: dict[str, list[dict]] = {}
    for doc in docs:
        secs = split_sections(doc)
        secs_by_rel[doc["rel"]] = secs
        cur[doc["rel"]] = {
            "fileHash": _file_hash([s["hash"] for s in secs]),
            "bytes": int(doc.get("bytes") or 0),
            "sections": [{"heading": s["heading"], "hash": s["hash"]} for s in secs],
        }

    removed_rels = {rel for rel in prev if rel not in cur}
    changed_rels = {rel for rel, meta in cur.items()
                    if (prev.get(rel) or {}).get("fileHash") != meta["fileHash"]}

    # ---- 2. 兜底：快照不可信就退化全量 ----
    degraded = "旧版 v1 快照（mtime 口径）" if "__v1__" in prev else ""
    if not degraded and prev:
        # 快照与库脱节的判据：**库里出现的节 hash，必须都能在快照里找到**。
        #
        # ⚠️ 不能用「快照节数 == 库行数」：`store.add()` 按 tier+scope+归一化文本
        # 去重，两份文件里完全相同的段落只留一行，库行数天然 ≤ 节数
        # （实测 800 节 / 799 行，差的是各一对重复段）。按行数比会一直误判
        # 「脱节」而永远走全量。
        #
        # ⚠️ 必须在「没变化就早退」**之前**做：否则库里多出来的残留行永远
        # 触发不到检测，`search` 会一直命中已经不存在的记忆。
        snap_hashes: set[str] = set()
        for m in prev.values():
            if not isinstance(m, dict):
                continue
            for s in (m.get("sections") or []):
                if isinstance(s, dict) and s.get("hash"):
                    snap_hashes.add(str(s["hash"]))
        try:
            db_hashes = {_text_hash(r["text"]) for r in list_md_rows(store)}
        except Exception:
            db_hashes = set()
        orphan = db_hashes - snap_hashes
        if snap_hashes and orphan:
            degraded = f"库里有 {len(orphan)} 个节不在快照里（清单与库脱节）"

    if degraded:
        print(f"[memo-mcp] 增量清单不可信（{degraded}），退化全量重建",
              file=sys.stderr, flush=True)
        res = rebuild(store, code_root, scan_roots, with_vectors=with_vectors,
                      embed_fn=embed_fn, chunk_size=chunk_size)
        res["degraded"] = degraded
        res["snapshot"] = {"v": SNAPSHOT_VERSION, "files": cur}
        return res

    if prev and not changed_rels and not removed_rels:
        return {"ok": True, "changed": 0, "removed": 0, "added": 0, "dropped": 0,
                "skipped": 0, "vectors": 0, "files": len(cur),
                "snapshot": {"v": SNAPSHOT_VERSION, "files": cur}}

    # ---- 3. 节级 diff：库里现有行 vs 磁盘现在的节 ----
    # 按 (rel, text_hash) 建索引。同一文件内内容完全相同的两个节按 hash 会合并，
    # 但库里 `store.add()` 本来也只留一行（同 tier+scope+文本去重）—— 两边口径一致。
    have: dict[str, set[str]] = {}
    row_by_key: dict[tuple[str, str], int] = {}
    for row in list_md_rows(store):
        h = _text_hash(row["text"])
        have.setdefault(row["rel"], set()).add(h)
        row_by_key.setdefault((row["rel"], h), row["id"])

    dropped = 0
    for rel in sorted(changed_rels | removed_rels):
        want = set() if rel in removed_rels else {s["hash"] for s in secs_by_rel.get(rel, [])}
        stale = have.get(rel, set()) - want
        for h in stale:
            mid = row_by_key.get((rel, h))
            if mid is None:
                continue
            try:
                store.forget(mid)
                dropped += 1
            except Exception:
                pass

    # ---- 4. 只 embed 新增的节 ----
    fresh: list[dict] = []
    for rel in changed_rels:
        old_hashes = have.get(rel, set())
        for s in secs_by_rel.get(rel, []):
            if s["hash"] not in old_hashes:
                fresh.append(s)

    vec_model = getattr(embed_fn, "model_id", None) if embed_fn else None
    added = skipped = vec_ok = vec_fail = 0
    chunk = max(1, int(chunk_size or DEFAULT_CHUNK))
    for start in range(0, len(fresh), chunk):
        batch = fresh[start:start + chunk]
        texts = [stored_text(s["heading"], s["text"]) for s in batch]

        vecs: list = [None] * len(texts)
        if with_vectors and embed_fn and texts:
            try:
                got = embed_fn(texts) or []
                for i, v in enumerate(got[:len(vecs)]):
                    if v:
                        vecs[i] = v
                    else:
                        vec_fail += 1
                vec_fail += max(0, len(texts) - len(got))
            except Exception:
                vec_fail += len(texts)

        for s, text, vec in zip(batch, texts, vecs):
            try:
                mid = store.add(mc.MemoryInput(
                    text=text,
                    tier=tier_of(s["kind"]),
                    subject=s["rel"],
                    ts=time.time(),
                    no_decay=True,
                    summary=s.get("heading") or None,
                    tags=[_md_tag(s["rel"]), s["kind"], _line_tag(s["line"])],
                    scope=s["scope"],
                    # 同上：按 scope 推导，`personal` 必须是 owner_only
                    visibility=mc.default_visibility_for_scope(s["scope"]),
                    vec=vec,
                    vec_model=vec_model,
                ))
                if mid:
                    added += 1
                    if vec:
                        vec_ok += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1
        del texts, vecs, batch

    return {
        "ok": True,
        "changed": len(changed_rels),
        "removed": len(removed_rels),
        "dropped": dropped,
        "added": added,
        "skipped": skipped,
        "vectors": vec_ok,
        "vectorFailures": vec_fail,
        "files": len(cur),
        "snapshot": {"v": SNAPSHOT_VERSION, "files": cur},
    }


def stats(store) -> dict:
    """按 tier/kind 统计 md 派生行，供界面与排障用。"""
    out = {"total": 0, "byTier": {}, "byKind": {}, "files": 0}
    try:
        rows = store.conn.execute(
            "SELECT tier, tags FROM memory WHERE tags LIKE ?", (f'%"{MD_TAG_PREFIX}%',)
        ).fetchall()
    except Exception:
        return out
    files = set()
    for r in rows:
        out["total"] += 1
        out["byTier"][r["tier"]] = out["byTier"].get(r["tier"], 0) + 1
        try:
            tags = json.loads(r["tags"] or "[]")
        except Exception:
            tags = []
        for t in tags:
            if not isinstance(t, str):
                continue
            if t.startswith(MD_TAG_PREFIX):
                files.add(t[len(MD_TAG_PREFIX):])
            elif t.startswith(LINE_TAG_PREFIX):
                continue
            elif t != "md":
                out["byKind"][t] = out["byKind"].get(t, 0) + 1
    out["files"] = len(files)
    return out


def _heading_line(row: dict) -> str:
    heading = str(row.get("heading") or "").strip()
    if heading:
        return heading if heading.startswith("#") else "## " + heading
    for line in str(row.get("text") or "").splitlines():
        if line.startswith("## "):
            return line
    return ""


def search(store, query: str, *, scope: str | None = None, kind: str | None = None,
           since: str | None = None, limit: int = 20, query_vec=None) -> list[dict] | None:
    """用派生索引检索工程记忆。

    返回 `None` 表示「没有索引」（调用方回退子串检索）；返回 list（可能为空）
    表示索引存在。`since` 依赖逐行时间，交给子串检索处理，因此也返回 None。
    """
    if since:
        return None
    rows = list_md_rows(store)
    if not rows:
        return None
    wanted_scope = str(scope or "").strip()
    wanted_kind = str(kind or "").strip()
    meta: dict[int, dict] = {}
    for row in rows:
        if wanted_scope and row["scope"] != wanted_scope:
            continue
        if wanted_kind and row["kind"] != wanted_kind:
            continue
        meta[int(row["id"])] = row
    if not meta:
        return []
    top = max(1, int(limit))
    hits = store.search(
        query, query_vec=query_vec, top_k=top, scopes=None, requester="",
        only_ids=set(meta), ignore_visibility=True,
    )
    out: list[dict] = []
    for h in hits[:top]:
        row = meta.get(int(h.id))
        if row is None:
            continue
        out.append({
            "rel": row["rel"],
            "scope": row["scope"],
            "kind": row["kind"],
            "line": int(row.get("line") or 0),
            "heading": _heading_line(row),
            "text": h.text,
        })
    return out


# ---------------------------------------------------------------------------
# marker / 增量快照 / CLI
# ---------------------------------------------------------------------------

MARKER_NAME = ".md-index.json"


def _mcp_home() -> str:
    explicit = (os.environ.get("MEMO_MCP_HOME") or "").strip()
    if explicit:
        return explicit
    dsh = (os.environ.get("DSH_HOME") or "").strip() or os.path.join(
        os.path.expanduser("~"), ".dsh")
    return os.path.join(dsh, "memo-mcp")


def marker_path(mcp_home: str | None = None) -> str:
    return os.path.join(mcp_home or _mcp_home(), MARKER_NAME)


def read_marker(mcp_home: str | None = None) -> dict:
    try:
        with open(marker_path(mcp_home), encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_marker(mcp_home: str, fingerprint_value: str, result: dict) -> None:
    path = marker_path(mcp_home)
    doc = {
        "fingerprint": fingerprint_value,
        "at": time.time(),
        "result": {k: v for k, v in (result or {}).items() if k != "snapshot"},
    }
    snap = (result or {}).get("snapshot")
    if isinstance(snap, dict):
        doc["snapshot"] = snap
    tmp = path + ".tmp"
    try:
        os.makedirs(mcp_home, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass


def ensure_index(store, code_root: str | None = None, *, mcp_home: str | None = None,
                 embed_fn=None, chunk_size: int | None = None) -> dict:
    """让派生索引追上当前 md；指纹没变且库里真有 md 行就跳过。"""
    home = mcp_home or _mcp_home()
    marker = read_marker(home)
    fp = fingerprint(code_root)
    has_rows = bool(store.conn.execute(
        "SELECT 1 FROM memory WHERE tags LIKE ? LIMIT 1",
        (f'%"{MD_TAG_PREFIX}%',),
    ).fetchone())
    if has_rows and marker.get("fingerprint") == fp and isinstance(marker.get("snapshot"), dict):
        return {"ok": True, "up_to_date": True, "fingerprint": fp}
    prev = marker.get("snapshot") if isinstance(marker.get("snapshot"), dict) else None
    res = rebuild_incremental(store, code_root, with_vectors=bool(embed_fn),
                              embed_fn=embed_fn, prev=prev, chunk_size=chunk_size)
    _save_marker(home, fp, res)
    return res


def _load_embed_fn():
    try:
        from embedding import LocalEmbedder
        dsh = (os.environ.get("DSH_HOME") or "").strip() or os.path.join(
            os.path.expanduser("~"), ".dsh")
        model_dir = (os.environ.get("MEMO_MCP_MODEL_DIR") or "").strip() or os.path.join(
            dsh, "models", "bge-small-zh-v1.5")
        emb = LocalEmbedder(model_dir)
        if not emb.enabled:
            return None

        def fn(texts):
            return emb.embed(texts)

        fn.model_id = getattr(emb, "model", "") or ""
        return fn
    except Exception:
        return None


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="重建 memo-mcp 的工程记忆派生索引")
    ap.add_argument("--full", action="store_true", help="全量重建（默认按快照增量）")
    ap.add_argument("--dry-run", action="store_true", help="只统计切节，不写库")
    ap.add_argument("--with-vectors", action="store_true",
                    help="用本地向量模型计算向量（需要 onnxruntime/tokenizers）")
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--code-root", default=None)
    args = ap.parse_args(argv)
    code_root = args.code_root or (os.environ.get("CODE_ROOT") or "").strip() or None
    if args.dry_run:
        res = rebuild(None, code_root, dry_run=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    home = _mcp_home()
    os.makedirs(home, exist_ok=True)
    db = os.path.join(home, "memories.db")
    store = mc.MemoryStore(
        db, schema_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql"))
    # 自动应用未执行的 schema 迁移（tools/migrate.py）；失败不阻断索引重建
    try:
        _tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
        if _tools not in sys.path:
            sys.path.insert(0, _tools)
        import migrate as _migrate  # noqa: PLC0415
        _migrate.apply(store.conn)
    except Exception:
        pass
    embed_fn = _load_embed_fn() if args.with_vectors else None
    if args.full:
        res = rebuild(store, code_root, with_vectors=bool(embed_fn), embed_fn=embed_fn,
                      chunk_size=args.chunk_size)
    else:
        marker = read_marker(home)
        prev = marker.get("snapshot") if isinstance(marker.get("snapshot"), dict) else None
        res = rebuild_incremental(store, code_root, with_vectors=bool(embed_fn),
                                  embed_fn=embed_fn, prev=prev, chunk_size=args.chunk_size)
    _save_marker(home, fingerprint(code_root), res)
    print(json.dumps({k: v for k, v in res.items() if k != "snapshot"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
