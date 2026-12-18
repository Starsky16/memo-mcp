"""提交前的记忆校验（T19，2026-12-06）。

`POST /git/check` 的实现：把「暂存区里即将入库的东西」按记忆规矩过一遍，
不通过就**拒绝提交**（`memo_status` 拿到失败项列表，agent 自己修）。

为什么服务端也做一套（`cli/lib/check.js` 已经有 `check --staged`）：
`memo_status` 是**唯一** git 工具，它不能要求调用方先手工跑 CLI；而 CLI 的
`check --staged` 会把 `personal` scope 整个过滤掉（私人记忆不参与
强制校验），私人记忆就没人管了。T20 之后私人记忆也走同一套写入工具，
提交前必须同样过闸。

⚠️ **规则必须与 `cli/lib/check.js` 一致**（体积 20480/18432、log 只追加、
目录内文件要 description、软链被写成普通文件）。改阈值时三处一起改：
`cli/lib/check.js`、`lib/memo-write.mjs`、这里。

检查项（`staged` 口径，⛔ 不看工作区）：

1. log 只追加：`*.log.md` 与私人记忆 `journal/*.md` 的暂存 diff 里
   不得出现删除行（合并提交例外，否则冲突解决会被自己的闸门卡死）
2. 结论文件 ≤ 20480B（`memory/repos/*.md`、`memory/global/*.md`）
3. 结论文件 front matter 要有 `description`
4. 软链被写成普通文件：`git diff --cached --name-status` 里的 `T`
"""

from __future__ import annotations

import os
import subprocess

LIMIT = 20480
SOFT = 18432

# 结论文件（受体积与 description 约束）。私人记忆的 `memory/0X-*.md` 是散文式、
# 不进注入预算，不在这个集合里 —— 与 CLI 的 `kind === 'status'` 口径一致。
_STATUS_RE = ("memory/repos/", "memory/global/")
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


def _is_status_file(rel: str) -> bool:
    """结论文件（受体积与 description 约束）。

    ⚠️ `.log.md` 与 `.history-NN-*.md` 虽然同目录，但 kind 是 log / history，
    **不受这两条约束**（CLI 侧的 `kind === 'status'` 口径相同）。漏了这个判断
    会让「正常追加 log」也被要求 description —— 本轮实测踩到。
    """
    if not rel.endswith(".md"):
        return False
    if rel.endswith(_APPEND_ONLY_SUFFIX) or ".history" in rel:
        return False
    return any(rel.startswith(p) for p in _STATUS_RE)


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
        if _is_status_file(rel):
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
            # 3) 结论文件 front matter 要有 description
            if not _description(content):
                res["errors"].append({"rel": rel, "message": "暂存版本缺少 front matter description"})

    res["ok"] = len(res["errors"]) == 0
    return res
