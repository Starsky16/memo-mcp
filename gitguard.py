"""提交前的记忆校验。

把「暂存区里即将入库的东西」按记忆规矩过一遍，不通过就**拒绝提交**
（`memo_status` 拿到失败项列表，agent 自己修）。

这里是唯一的完整校验实现：体积 20480/18432、log 只追加、目录内文件要
description 且不超过 80 字、软链被写成普通文件。

检查项（`staged` 口径，⛔ 不看工作区）：

1. log 只追加：`*.log.md` 与私人记忆 `journal/*.md` 的暂存 diff 里
   不得出现删除行（合并提交例外，否则冲突解决会被自己的闸门卡死）
2. 结论文件 ≤ 20480B（`memory/repos/*.md`、`memory/global/*.md`）
3. 目录内文件（status / digest / prose / index）front matter 要有
   `description`；任何 `description` 都不超过 80 字
4. 软链被写成普通文件：`git diff --cached --name-status` 里的 `T`
"""

from __future__ import annotations

import os
import re
import subprocess

LIMIT = 20480
SOFT = 18432

# 目录内文件必须带 description（旧 CLI 的 CATALOG_KINDS 口径）
_CATALOG_KINDS = frozenset({"status", "digest", "prose", "index"})
# 工程记忆的 history 文件，如 `<仓>.history.md` / `<仓>.history-01-主题.md`
_HISTORY_RE = re.compile(r"^memory/repos/.+?\.history(-\d+-.*)?\.md$")
# 只追加的文件：工程日志 + 私人 journal
_APPEND_ONLY_SUFFIX = ".log.md"
_APPEND_ONLY_PREFIX = "journal/"


def _git(root: str, args, timeout: int = 20) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"


def _staged_entries(root: str) -> list[dict]:
    """暂存区里的改动：`[{status, rel}]`（改名取新路径）。"""
    code, out, err = _git(root, ["diff", "--cached", "--name-status"])
    if code != 0:
        raise RuntimeError(f"git diff --cached 失败：{err}")
    entries = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0].strip()
        rel = parts[-1].strip()          # R100\told\tnew ⇒ 取 new
        if not rel:
            continue
        entries.append({"status": status, "rel": rel})
    return entries


def _staged_text(root: str, rel: str) -> str | None:
    code, out, _err = _git(root, ["show", f":{rel}"])
    return out if code == 0 else None


def _staged_diff(root: str, rel: str) -> str:
    code, out, _err = _git(root, ["diff", "--cached", "--unified=0", "--", rel])
    return out if code == 0 else ""


def _in_merge(root: str) -> bool:
    code, _out, _err = _git(root, ["rev-parse", "--verify", "MERGE_HEAD"])
    return code == 0


def _description(text: str) -> str | None:
    """Front matter 里的 description；没有返回 None。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("description:"):
            value = line[len("description:"):].strip()
            return value or None
    return None


def _kind_of(rel: str) -> str | None:
    """仓库相对路径 → 记忆文件 kind；无法推断返回 None。

    同时覆盖工程记忆仓与私人记忆仓（gitguard 只看仓库内相对路径）：
    `memory/repos/*`、`memory/global/*`、`rules/*`，以及私人仓的
    `memory/*.md`（prose / INDEX 是 index）与 `journal/*.md`。
    """
    if not rel.endswith(".md"):
        return None
    if rel.startswith("memory/repos/"):
        if rel.endswith(_APPEND_ONLY_SUFFIX):
            return "log"
        if _HISTORY_RE.match(rel):
            return "history"
        return "status"
    if rel == "memory/global/global.log.md":
        return "log"
    if rel == "memory/global/project_memory.md":
        return "status"
    if rel.startswith("rules/"):
        return "rule"
    if rel == "memory/INDEX.md":
        return "index"
    if rel.startswith("memory/"):
        return "prose"
    if rel.startswith("journal/"):
        return "journal"
    return None


def _is_append_only(rel: str) -> bool:
    return rel.endswith(_APPEND_ONLY_SUFFIX) or rel.startswith(_APPEND_ONLY_PREFIX)


def check(root: str, paths: list[str] | None = None) -> dict:
    """校验暂存内容。

    返回 `{ok, errors: [{rel, message}], warnings: [{rel, message}], checked: [...]}`。
    调用方（`memo_status`）在 `ok=False` 时拒绝提交并把失败项给 agent。
    """
    res = {"ok": True, "errors": [], "warnings": [], "checked": []}
    if not os.path.isdir(os.path.join(root, ".git")):
        return {**res, "ok": False, "errors": [{"rel": "", "message": f"{root} 不是 git 仓库"}]}

    try:
        entries = _staged_entries(root)
    except RuntimeError as exc:
        return {**res, "ok": False, "errors": [{"rel": "", "message": str(exc)}]}

    only = set(str(p) for p in (paths or []) if str(p).strip())
    if only:
        entries = [e for e in entries if e["rel"] in only]

    merging = _in_merge(root)
    for entry in entries:
        rel, status = entry["rel"], entry["status"]
        res["checked"].append(rel)

        # 4) 软链被写成普通文件（多机同步会静默失效）
        if "T" in status:
            res["errors"].append({
                "rel": rel,
                "message": "typechange：软链被写成普通文件（或反向），多机同步会静默失效；请恢复软链",
            })
            continue

        if status.startswith("D"):
            # 删文件不是记忆写入的常规动作，但也不该被这条闸门单独拦
            continue

        content = _staged_text(root, rel)
        if content is None:
            continue

        if merging:
            # 合并提交必然产生删除行；只做「别把文件清空」这一项
            if content.strip() == "":
                res["errors"].append({"rel": rel, "message": "暂存内容为空"})
            continue

        # 1) log / journal 只追加
        if _is_append_only(rel):
            removed = [
                line for line in _staged_diff(root, rel).splitlines()
                if line.startswith("-") and not line.startswith("---")
            ]
            if removed:
                res["errors"].append({
                    "rel": rel,
                    "message": f"只追加的文件检测到 {len(removed)} 行删除/修改（日志与 journal 不许改历史）",
                })

        # 2) 结论文件体积
        kind = _kind_of(rel)
        if kind == "status":
            size = len(content.encode("utf-8"))
            if size > LIMIT:
                res["errors"].append({
                    "rel": rel,
                    "message": f"暂存版本 {size}B 超过上限 {LIMIT}B，先用 split_history 拆",
                })
            elif size >= SOFT:
                res["warnings"].append({
                    "rel": rel,
                    "message": f"暂存版本 {size}B 接近上限 {SOFT}B，建议拆分",
                })

        # 3) 目录内文件 description 必填；任何 description 长度 ≤ 80 字
        description = _description(content)
        if kind in _CATALOG_KINDS and not description:
            res["errors"].append({"rel": rel, "message": "暂存版本缺少 front matter description"})
        if description and len(description) > 80:
            res["errors"].append({
                "rel": rel,
                "message": f"暂存版本 description 过长（{len(description)} 字，上限 80）",
            })

    res["ok"] = len(res["errors"]) == 0
    return res
