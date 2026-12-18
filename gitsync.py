"""git 同步（D14/D13，2026-11-29）。

三条实测约束：

1. `git pull --rebase` 单次 **1.4s**（走代理）⇒ 每轮只 `fetch`，比 ref 不同才 `pull`
2. push 失败**不许**抛：网络断了也不该把对话打断（只记日志 + 返回 ok=False）
3. 只提交点名的文件（`git commit -- <paths>`），⛔ 不用 `git add -A`：
   私人记忆仓里可能还有用户自己没整理完的改动

⚠️ 本机 push 必须显式带代理（`-c http.proxy=…`）。代理从 `CMEM_GIT_PROXY` 来，
⛔ 不硬编码到代码里。
"""

from __future__ import annotations

import os
import subprocess

import gitguard

TIMEOUT = 45


def _git_cmd(proxy: str = "") -> list[str]:
    """git 命令前缀。有代理时对**网络操作**生效 —— 本机实测直连 GitHub 会挂。"""
    base = ["git"]
    if proxy:
        base += ["-c", f"http.proxy={proxy}"]
    return base


def _git(root: str, args, *, proxy: str = "", timeout: int = TIMEOUT) -> tuple[int, str, str]:
    cmd = _git_cmd(proxy) + list(args)
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"


def _git_lines(root: str, args, *, proxy: str = "", timeout: int = TIMEOUT) -> tuple[int, list[str], str]:
    """同 `_git`，但**不 strip 每行**。

    为什么需要它（2026-12-01 实测踩到）：`git status --porcelain` 的格式是
    `XY<空格>路径`，**前导空格是有意义的** —— ` M a.md`（工作区改了）和
    `M  a.md`（已暂存）是两种不同状态。

    `_git()` 对整段 stdout 做 `.strip()`，会把首行的前导空格吃掉 ⇒
    ` M a.md` 变成 `M a.md`，再按 `line[3:]` 取路径就得到 `.md`（少了首字符）。
    实测就是这么把 `a.md` 解析成 `.md` 的。
    """
    cmd = _git_cmd(proxy) + list(args)
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.splitlines(), proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, [], f"{type(exc).__name__}: {exc}"


def is_repo(root: str) -> bool:
    return os.path.isdir(os.path.join(root, ".git"))


def status(root: str, *, proxy: str = "", fetch: bool = False) -> dict:
    """只读查询：当前分支、改动、未推提交、落后几个。

    返回结构是 `memo_status` 工具的直接输出形状（设计 §4.1）：

        {ok, branch, upstream, clean, changed: [{rel, status}],
         unpushed: [{sha, subject}], behind, detail}

    ⚠️ 这里**不碰网络**，除非显式 `fetch=True`。`memo_status` 只查时不该
    因为网络卡住 —— 查「我改了什么」是本地操作。
    `behind` 只有在 fetch 过之后才有意义，否则返回 0（不是「准确值」）。

    ⚠️ `lastAutoSyncError` **不在这里产出**：那是插件记住的上一次自动同步失败，
    和 git 的当前状态无关，由调用方拼进返回。
    """
    res = {"ok": True, "branch": "", "upstream": "", "clean": True,
           "changed": [], "unpushed": [], "behind": 0, "detail": ""}
    if not is_repo(root):
        return {**res, "ok": False, "detail": f"{root} 不是 git 仓库"}

    code, branch, err = _git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    if code != 0:
        return {**res, "ok": False, "detail": err}
    res["branch"] = branch

    # upstream 可能没设（新分支 / 本地仓），不是错误
    code, upstream, _err = _git(root, ["rev-parse", "--abbrev-ref", "@{u}"])
    if code == 0:
        res["upstream"] = upstream

    if fetch:
        fcode, _fo, ferr = _git(root, ["fetch", "--quiet", "origin"], proxy=proxy)
        if fcode != 0:
            # fetch 失败不算致命：下面的本地信息仍然有效
            res["detail"] = f"fetch 失败：{ferr}"

    code, lines, err = _git_lines(root, ["status", "--porcelain"])
    if code != 0:
        return {**res, "ok": False, "detail": err}
    changed = []
    for line in lines:
        if not line.strip():
            continue
        # porcelain v1 格式：`XY<空格>路径`，前导空格有意义（见 `_git_lines`）
        code_xy = line[:2].strip() or "?"
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        changed.append({"rel": rel, "status": code_xy})
    res["changed"] = changed
    res["clean"] = len(changed) == 0

    # 未推提交：只在有 upstream 时算得出来
    if res["upstream"]:
        code, out, _err = _git(root, ["log", "--oneline", f"{res['upstream']}..HEAD"])
        if code == 0 and out.strip():
            unpushed = []
            for line in out.splitlines():
                sha, _, subject = line.partition(" ")
                unpushed.append({"sha": sha, "subject": subject.strip()})
            res["unpushed"] = unpushed

        code, cnt, _err = _git(root, ["rev-list", "--count", f"HEAD..{res['upstream']}"])
        if code == 0 and cnt.strip().isdigit():
            res["behind"] = int(cnt)

    return res


def _dirty_paths(root: str, proxy: str = "") -> list[str]:
    """工作区里被跟踪文件的未提交改动（porcelain 行）。

    `pull --rebase` 遇到未提交改动会直接失败或留半截 rebase 状态（T19 实测风险），
    所以 pull 之前先看它，脏就明确跳过而不是硬拉。
    """
    _code, lines, _err = _git_lines(root, ["status", "--porcelain"])
    return [ln for ln in lines if ln.strip()]


def _unmerged(root: str) -> list[str]:
    """rebase 冲突时还在冲突状态的文件（abort 之前取，abort 之后就没了）。"""
    _code, out, _err = _git(root, ["diff", "--name-only", "--diff-filter=U"])
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def sync(root: str, *, fetch: bool = False, pull: bool = False, commit: bool = False,
         push: bool = False, paths=None, message: str | None = None,
         proxy: str = "") -> dict:
    """返回 {ok, fetch, pull, commit, push, detail, head, behind, dirty?, conflicts?}；
    任何一步失败都不抛。

    T19（2026-12-06）：`pull` 的语义改成「**确保成功或说清为什么没成功**」——
    - 工作区有未提交改动 ⇒ `pull="skipped_dirty"` + `dirty` 列表（不是失败，不 abort 任何东西）
    - 冲突 ⇒ 先收冲突文件、再 `rebase --abort` ⇒ `ok=False, pull="conflict"` + `conflicts`
    - 成功/已最新 ⇒ `pull="pulled" | "up_to_date"` + `head` + `behind`
    """
    res = {"ok": True, "fetch": "skipped", "pull": "skipped",
           "commit": "skipped", "push": "skipped", "detail": "", "head": "", "behind": 0}
    if not is_repo(root):
        return {**res, "ok": False, "detail": f"{root} 不是 git 仓库"}

    if fetch or pull:
        code, _out, err = _git(root, ["fetch", "--quiet", "origin"], proxy=proxy)
        if code != 0:
            return {**res, "ok": False, "fetch": "failed", "detail": err}
        res["fetch"] = "fetched"

        if pull:
            # 1) 脏工作区：rebase 拉不动，说清楚（自动同步拿到这个结果会静默跳过，
            #    agent 调 memo_status pull 时会看到 dirty 列表）
            dirty = _dirty_paths(root, proxy=proxy)
            if dirty:
                return {**res, "pull": "skipped_dirty", "dirty": dirty,
                        "detail": "工作区有未提交改动，已跳过 pull：先 memo_status({action:'commit',message}) 提交再拉"}

            _c, head, _e = _git(root, ["rev-parse", "HEAD"])
            res["head"] = head
            code2, upstream, err2 = _git(root, ["rev-parse", "@{u}"])
            if code2 != 0:
                return {**res, "ok": False, "pull": "no_upstream", "detail": err2}
            code, cnt, _e2 = _git(root, ["rev-list", "--count", f"HEAD..{upstream}"])
            if code == 0 and cnt.strip().isdigit():
                res["behind"] = int(cnt)
            if res["behind"] == 0:
                res["pull"] = "up_to_date"
            else:
                code3, _o3, err3 = _git(root, ["pull", "--rebase", "--quiet", "origin"], proxy=proxy)
                if code3 != 0:
                    # rebase 冲突：先记下冲突文件，再放弃这次 rebase（⛔ 不留半截状态）
                    conflicts = _unmerged(root)
                    _git(root, ["rebase", "--abort"])
                    return {**res, "ok": False, "pull": "conflict",
                            "conflicts": conflicts, "detail": err3}
                res["pull"] = "pulled"
                _c2, head2, _e3 = _git(root, ["rev-parse", "HEAD"])
                res["head"] = head2

    if commit:
        todo = [str(p) for p in (paths or []) if str(p).strip()]
        if not todo:
            res["commit"] = "no_paths"
        else:
            # §5.3 定案七（2026-12-01）：commit message **必须由调用方给**。
            # 原来默认 "memory: 自动同步"，于是私人记忆仓里堆出
            # `memory: 自动记录` 这种零信息量的提交 —— 机器不知道「为什么改」，
            # 只有 agent 知道。这里不给默认值，逼调用方显式传。
            if not str(message or "").strip():
                return {**res, "ok": False, "commit": "no_message",
                        "detail": "commit 需要 message：写清这次改了什么、为什么"}
            code, _out, err = _git(root, ["add", "--", *todo])
            if code != 0:
                return {**res, "ok": False, "commit": "add_failed", "detail": err}
            # T19（2026-12-06）：**暂存之后、提交之前**跑记忆校验。
            # 口径是 `check --staged`：校验即将入库的内容，不是工作区内容 ——
            # 否则「add 超限版本 → 改小但不再 add → 提交」能绕过闸门。
            guard = gitguard.check(root, paths=todo)
            if not guard.get("ok"):
                # 校验失败：拒绝提交，保留暂存区（agent 自己改），把失败项列给它
                return {**res, "ok": False, "commit": "check_failed",
                        "check": guard, "detail": "记忆校验未通过，已拒绝提交"}
            # 只有这些路径真有改动才提交，否则会产出一条空提交
            code, _out, _err = _git(root, ["diff", "--cached", "--quiet", "--", *todo])
            if code == 0:
                res["commit"] = "nothing_to_commit"
            else:
                code, _out, err = _git(root, ["commit", "-q", "-m", message, "--", *todo])
                if code != 0:
                    return {**res, "ok": False, "commit": "commit_failed", "detail": err}
                res["commit"] = "committed"
                if guard.get("warnings"):
                    res["check"] = guard

    if push:
        code, _out, err = _git(root, ["push", "--quiet", "origin", "HEAD"], proxy=proxy)
        if code != 0:
            code2, _o2, err2 = _git(root, ["push", "--quiet", "origin", "HEAD"], proxy=proxy)
            if code2 != 0:
                return {**res, "ok": False, "push": "failed", "detail": err2 or err}
        res["push"] = "pushed"

    return res
