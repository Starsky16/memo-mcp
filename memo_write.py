"""记忆写入的纯函数层。

分工不变：**agent 决定写什么、写哪**，这里只负责机械活 ——
找节、插 bullet、体积闸、拆分规划、零丢失校验、原子写盘。

⚠️ 阈值与旧仓一致：`MEMO_SOFT_BYTES = 18432` / `MEMO_LIMIT_BYTES = 20480`。
   改阈值时 `gitguard.py` 的 LIMIT/SOFT 也要一起改。
"""

from __future__ import annotations

import os
import re
import time

MEMO_SOFT_BYTES = 18432
MEMO_LIMIT_BYTES = 20480

_H2 = re.compile(r"^##\s+(?P<name>.+?)\s*$")
_BULLET = re.compile(r"^[-*+]\s+")
_BULLET_LINE = re.compile(r"^\s*[-*+]\s+")
_ARCHIVE_ROW = re.compile(r"^\s*\|")

PERSONAL_REPO = "personal"

# 记忆仓库的目录名（相对 CODE_ROOT）。不写死任何具体名字：
# 环境变量优先，其次在 CODE_ROOT 下按特征探测，最后才退到通用名。
_ENGINEERING_MARKER = "memory/repos"
_PERSONAL_MARKER = "journal"


def _scan_dirs(code_root: str) -> list[str]:
    try:
        return sorted(os.listdir(code_root))
    except OSError:
        return []


def _detect(code_root: str, marker: str) -> str:
    """在 CODE_ROOT 下找第一个含 marker 子路径的目录名。"""
    for name in _scan_dirs(code_root):
        if os.path.isdir(os.path.join(code_root, name, *marker.split("/"))):
            return name
    return ""


def engineering_dir(code_root: str = "") -> str:
    """工程记忆仓的目录名（相对 CODE_ROOT）。"""
    explicit = (os.environ.get("MEMO_ENGINEERING_DIR") or "").strip()
    if explicit:
        return explicit
    root = str(code_root or "").strip()
    if root:
        found = _detect(root, _ENGINEERING_MARKER)
        if found:
            return found
    return "memory"


def personal_dir(code_root: str = "") -> str:
    """私人记忆仓的目录名（相对 CODE_ROOT）。"""
    explicit = (os.environ.get("MEMO_PERSONAL_DIR") or "").strip()
    if explicit:
        return explicit
    root = str(code_root or "").strip()
    if root:
        found = _detect(root, _PERSONAL_MARKER)
        if found:
            return found
    return "personal-memory"


def _bytes(s: str) -> int:
    return len(str(s or "").encode("utf-8"))


# ---------------------------------------------------------------------------
# front matter
# ---------------------------------------------------------------------------

def parse_frontmatter(text: str) -> dict:
    """解析 front matter；无头或格式不完整时整体当正文。"""
    empty = {"description": None, "status": "active", "body": text}
    if not text.startswith("---\n"):
        return empty
    end = text.find("\n---\n", 4)
    if end == -1:
        return empty
    head = text[4:end]
    body = text[end + 5:]
    if body.startswith("\n"):
        body = body[1:]
    out = {"description": None, "status": "active", "body": body}
    for line in head.split("\n"):
        m = re.match(r"^(description|status):\s*(.*)$", line)
        if not m:
            continue
        value = m.group(2).strip().strip('"').strip("'")
        if m.group(1) == "description":
            out["description"] = value
        else:
            out["status"] = value or "active"
    return out


def render_frontmatter(meta: dict, body: str) -> str:
    lines = ["---"]
    if meta.get("description"):
        lines.append(f"description: {meta['description']}")
    if meta.get("status") and meta.get("status") != "active":
        lines.append(f"status: {meta['status']}")
    lines.extend(["---", "", ""])
    return "\n".join(lines) + body


# ---------------------------------------------------------------------------
# 节 / bullet
# ---------------------------------------------------------------------------

def _list_h2(text: str) -> list[str]:
    out = []
    for line in str(text or "").split("\n"):
        m = _H2.match(line)
        if m:
            out.append(m.group("name").strip())
    return out


def find_section(text: str, name: str):
    """找二级节。返回 {heading, start, end}（行下标，end 不含）或 None。

    匹配规则（按优先级）：
      1. 节名完全相等
      2. 节名前缀匹配（真实文件里常带后缀）
    ⚠️ 找不到返回 None，**绝不猜**。
    """
    want = str(name or "").strip()
    if not want:
        return None
    lines = str(text or "").split("\n")
    heads = []
    for i, line in enumerate(lines):
        m = _H2.match(line)
        if m:
            heads.append({"heading": m.group("name").strip(), "line": i})
    if not heads:
        return None
    hit = next((h for h in heads if h["heading"] == want), None)
    if hit is None:
        hit = next((h for h in heads if h["heading"].startswith(want)), None)
    if hit is None:
        return None
    idx = heads.index(hit)
    end = heads[idx + 1]["line"] if idx + 1 < len(heads) else len(lines)
    return {"heading": hit["heading"], "start": hit["line"], "end": end}


def _normalize_bullet(text: str) -> str:
    t = str(text or "").strip()
    if not t:
        return ""
    if _BULLET.match(t):
        return "- " + _BULLET.sub("", t, count=1)
    return "- " + t


def insert_bullet(text: str, section: str, bullet: str) -> dict:
    """往指定节的最后一个 bullet 之后插一条。

    返回 {ok, text, bytes, warn, warnText?, error?}
      - ok=False = 体积超硬上限，text 是**原文档**（没改）
    """
    doc = str(text or "")
    sec = find_section(doc, section)
    if not sec:
        available = _list_h2(doc)
        return {
            "ok": False, "text": doc, "bytes": _bytes(doc), "warn": False,
            "error": f"找不到节「{section}」。现有节：{' / '.join(available) or '（无）'}",
        }
    line = _normalize_bullet(bullet)
    if not line:
        return {"ok": False, "text": doc, "bytes": _bytes(doc), "warn": False, "error": "正文不能为空"}

    lines = doc.split("\n")
    insert_at = -1
    for i in range(sec["start"] + 1, sec["end"]):
        if _BULLET_LINE.match(lines[i]):
            insert_at = i
    if insert_at == -1:
        insert_at = sec["start"]
        while insert_at + 1 < sec["end"] and lines[insert_at + 1].strip() == "":
            insert_at += 1
    lines.insert(insert_at + 1, line)
    out = "\n".join(lines)

    size = _bytes(out)
    if size > MEMO_LIMIT_BYTES:
        return {
            "ok": False, "text": doc, "bytes": _bytes(doc), "wouldBe": size, "warn": False,
            "error": (f"写入后会到 {size}B，超过硬上限 {MEMO_LIMIT_BYTES}B。"
                      "先用 split_history 把过时的节搬走，再写这一条。"),
        }
    res = {"ok": True, "text": out, "bytes": size, "warn": size >= MEMO_SOFT_BYTES}
    if size >= MEMO_SOFT_BYTES:
        res["warnText"] = f"已到 {size}B，接近上限 {MEMO_LIMIT_BYTES}B，该用 split_history 了"
    return res


# ---------------------------------------------------------------------------
# 日志（只追加）
# ---------------------------------------------------------------------------

def append_entry(text: str, date: str, entry: str) -> str:
    """同日期小节存在则插到末尾，否则新建小节。只追加，永不删改。"""
    bullet = f"- {entry}"
    marker = f"## {date}"
    idx = text.find(marker)
    if idx == -1:
        sep = "\n" if text.endswith("\n") else "\n\n"
        return f"{text}{sep}{marker}\n\n{bullet}\n"
    next_h2 = text.find("\n## ", idx + len(marker))
    if next_h2 == -1:
        return text.rstrip() + f"\n{bullet}\n"
    return text[:next_h2].rstrip() + f"\n{bullet}\n" + text[next_h2:]


def append_log_entry(text: str, date: str, entry: str) -> dict:
    d = str(date or "").strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
        return {"ok": False, "text": str(text or ""), "error": f"日期格式要 YYYY-MM-DD，收到「{d}」"}
    line = _normalize_bullet(entry)
    if not line:
        return {"ok": False, "text": str(text or ""), "error": "正文不能为空"}
    out = append_entry(str(text or ""), d, line[2:] if line.startswith("- ") else line)
    return {"ok": True, "text": out, "bytes": _bytes(out)}


# ---------------------------------------------------------------------------
# 拆分
# ---------------------------------------------------------------------------

def _parse_sections(body: str) -> dict:
    lines = str(body or "").split("\n")
    head: list[str] = []
    sections: list[dict] = []
    cur = None
    for line in lines:
        if line.startswith("## "):
            cur = {"heading": line[3:].strip(), "lines": [line]}
            sections.append(cur)
        elif cur is not None:
            cur["lines"].append(line)
        else:
            head.append(line)
    return {"head": head, "sections": sections}


def list_sections(body: str) -> list[str]:
    return [s["heading"] for s in _parse_sections(body)["sections"]]


def plan_split(body: str, name: str = "", move=None) -> dict:
    """只把 `move` 点名（前缀匹配）的二级节切出去，其余原样留下。"""
    parsed = _parse_sections(body)
    moves = [str(m or "").strip() for m in (move or []) if str(m or "").strip()]
    is_moved = lambda s: any(s["heading"].startswith(m) for m in moves)
    moved = [s for s in parsed["sections"] if is_moved(s)]
    kept = [s for s in parsed["sections"] if not is_moved(s)]
    keep_body = "\n".join(parsed["head"] + [ln for s in kept for ln in s["lines"]])
    title = "\n".join(l for l in parsed["head"] if l.startswith("# "))
    parts = [{"heading": s["heading"], "text": f"{title}\n\n" + "\n".join(s["lines"])} for s in moved]
    return {"name": name, "keepBody": keep_body, "parts": parts}


def plan_split_history(text: str, name: str = "", move=None) -> dict:
    doc = str(text or "")
    moves = [str(m or "").strip() for m in (move or []) if str(m or "").strip()]
    if not moves:
        return plan_split(doc, name=name, move=[])
    missing = [m for m in moves if not find_section(doc, m)]
    if missing:
        raise ValueError(f"找不到要搬的节：{' / '.join(missing)}。现有节：{' / '.join(_list_h2(doc))}")
    return plan_split(doc, name=name, move=moves)


def verify_no_loss(original: str, plan: dict) -> dict:
    """拆前后非空行多重集必须相等。lost 必须为空。"""
    def multiset(text: str) -> dict:
        m: dict[str, int] = {}
        for line in text.split("\n"):
            t = line.rstrip()
            if not t.strip():
                continue
            m[t] = m.get(t, 0) + 1
        return m

    before = multiset(original)
    after = multiset("\n".join([plan["keepBody"]] + [p["text"] for p in plan["parts"]]))
    lost = []
    added = []
    for line, n in before.items():
        got = after.get(line, 0)
        if got < n:
            lost.append({"line": line, "missing": n - got})
    for line, n in after.items():
        had = before.get(line, 0)
        if n > had:
            added.append({"line": line, "extra": n - had})
    return {"ok": len(lost) == 0, "lost": lost, "added": added}


def _add_archive_row(text: str, index: int, file: str, summary: str, size: int) -> str:
    sec = find_section(text, "历史归档")
    if not sec:
        return text
    lines = text.split("\n")
    last_row = -1
    for i in range(sec["start"] + 1, sec["end"]):
        if _ARCHIVE_ROW.match(lines[i]):
            last_row = i
    if last_row == -1:
        return text
    safe_summary = str(summary).replace("|", "／")
    lines.insert(last_row + 1, f"| {index} | `{file}` | {safe_summary} | {size} |")
    return "\n".join(lines)


def _ensure_trailing_newline(s: str) -> str:
    return s if s.endswith("\n") else s + "\n"


def write_atomic(file: str, content: str) -> str:
    tmp = os.path.join(os.path.dirname(file), f".memo-mcp-{os.getpid()}-{int(time.time() * 1000)}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, file)
    return file


def apply_split(root: str, rel: str, move=None, topic: str = "", summary: str = "") -> dict:
    """真写盘：主文件删节 + 写 history 文件 + 更新归档表。任何一步失败都不留半截。"""
    abs_ = os.path.join(root, rel)
    with open(abs_, "r", encoding="utf-8") as f:
        original = f.read()
    plan = plan_split_history(original, name=os.path.basename(rel), move=move)
    if not plan["parts"]:
        return {"ok": False, "parts": [], "lost": [], "error": "没有节被搬走（move 为空或都没命中）"}

    check = verify_no_loss(original, plan)
    if not check["ok"]:
        return {"ok": False, "parts": [], "lost": check["lost"],
                "error": f"零丢失校验失败，丢了 {len(check['lost'])} 行"}

    d = os.path.dirname(abs_)
    base = os.path.basename(rel).replace(".md", "")
    safe_topic = re.sub(r'[/\\:*?"<>|]', "-", str(topic or "归档")).strip() or "归档"
    seq = 1
    try:
        existing = os.listdir(d)
    except OSError:
        existing = []
    pat = re.compile(r"^" + re.escape(base) + r"\.history-(\d+)-")
    for f in existing:
        m = pat.match(f)
        if m:
            seq = max(seq, int(m.group(1)) + 1)
    history_rel = os.path.join(os.path.dirname(rel), f"{base}.history-{seq:02d}-{safe_topic}.md")
    history_abs = os.path.join(root, history_rel)

    keep = _add_archive_row(
        plan["keepBody"], index=seq, file=os.path.basename(history_rel),
        summary=str(summary or "").strip() or safe_topic,
        size=_bytes("\n".join(p["text"] for p in plan["parts"])),
    )

    backup = abs_ + ".bak-" + str(int(time.time() * 1000))
    with open(backup, "w", encoding="utf-8") as f:
        f.write(original)
    try:
        # ⚠️ 多个节写进**同一个** history 文件：旧仓 JS 版是循环 writeAtomic 覆盖写，
        #    搬多个节时前几个会被后一个盖掉（零丢失校验在写之前，查不出来）。
        #    这里改成一次写完所有 part。
        write_atomic(history_abs, _ensure_trailing_newline("\n\n".join(p["text"] for p in plan["parts"])))
        write_atomic(abs_, keep)
    except Exception as exc:
        try:
            write_atomic(abs_, original)
        except Exception:
            pass
        return {"ok": False, "parts": [], "lost": [], "error": str(exc)}
    try:
        os.remove(backup)
    except OSError:
        pass

    return {
        "ok": True, "lost": [],
        "parts": [{"rel": history_rel, "heading": ", ".join(p["heading"] for p in plan["parts"])}],
        "keptBytes": _bytes(keep),
    }


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------

def _safe_topic_name(topic: str) -> str:
    raw = str(topic or "").strip()
    if raw.lower().endswith(".md"):
        raw = raw[:-3]
    if not raw:
        return ""
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"topic 不合法：「{raw}」（只能是私人记忆 memory/ 下的文件名，不能带路径）")
    return raw


def resolve_memo_path(code_root: str, repo: str, kind: str = "status",
                      topic: str = "", date: str = "") -> dict:
    name = str(repo or "").strip()
    if not name:
        raise ValueError("repo 不能为空（用仓名、global，或 personal）")
    if "/" in name or "\\" in name or name == "." or name == ".." or ".." in name:
        raise ValueError(f"repo 名不合法：「{name}」（只能是仓名、global 或 personal，不能带路径）")

    if name == PERSONAL_REPO:
        root = os.path.join(str(code_root or ""), personal_dir(code_root))
        if kind == "log":
            d = str(date or "").strip()
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
                raise ValueError(f"写私人日志要日期（YYYY-MM-DD），收到「{d or '空'}」")
            rel = f"journal/{d[:7]}.md"
            return {"root": root, "rel": rel, "abs": os.path.join(root, rel), "repoName": personal_dir(code_root)}
        t = _safe_topic_name(topic)
        if not t:
            raise ValueError("写私人结论要 topic（如 02-personality，对应私人记忆 memory/<topic>.md）")
        rel = f"memory/{t}.md"
        return {"root": root, "rel": rel, "abs": os.path.join(root, rel), "repoName": personal_dir(code_root)}

    root = os.path.join(str(code_root or ""), engineering_dir(code_root))
    if name == "global":
        rel = "memory/global/global.log.md" if kind == "log" else "memory/global/project_memory.md"
    else:
        rel = f"memory/repos/{name}.log.md" if kind == "log" else f"memory/repos/{name}.md"
    return {"root": root, "rel": rel, "abs": os.path.join(root, rel), "repoName": engineering_dir(code_root)}


def resolve_personal_topic(code_root: str, section: str) -> dict:
    """按节名猜私人记忆的主题文件。命中多处一律报错。"""
    d = os.path.join(str(code_root or ""), personal_dir(code_root), "memory")
    try:
        files = [f for f in os.listdir(d) if f.endswith(".md") and f != "INDEX.md"]
    except OSError:
        return {"ok": False, "error": f"读不到私人记忆目录：{d}", "candidates": []}
    if not files:
        return {"ok": False, "error": "私人记忆里还没有主题文件", "candidates": []}
    hits = []
    for f in files:
        try:
            with open(os.path.join(d, f), "r", encoding="utf-8") as fh:
                text = fh.read()
            if find_section(text, section):
                hits.append(f[:-3])
        except OSError:
            pass
    if len(hits) == 1:
        return {"ok": True, "topic": hits[0]}
    if not hits:
        return {"ok": False,
                "error": f"私人记忆里没有含节「{section}」的文件。现有主题：{' / '.join(f[:-3] for f in files)}",
                "candidates": [f[:-3] for f in files]}
    return {"ok": False,
            "error": f"节「{section}」在 {len(hits)} 个文件里都有（{' / '.join(hits)}），请用 topic 指定写哪一个",
            "candidates": hits}


def read_memo(abs_path: str) -> dict:
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return {"exists": False, "raw": "", "text": "",
                "meta": {"description": None, "status": "active"}, "body": ""}
    meta = parse_frontmatter(raw)
    return {"exists": True, "raw": raw, "text": raw, "meta": meta, "body": meta["body"]}


def write_memo(abs_path: str, new_text: str, meta=None) -> dict:
    body = str(new_text or "")
    meta = meta or {}
    head = ""
    if meta.get("description") or (meta.get("status") and meta.get("status") != "active"):
        head = render_frontmatter(meta, "")
    out = head + body if head else body
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    write_atomic(abs_path, out)
    return {"bytes": _bytes(out)}
