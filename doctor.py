"""工程记忆体检（memo_doctor）。

口径来自旧 `dsh-memories doctor` 的 doctorReport（`main:lib/doctor.js`）：
- 扫描根缺失
- 目录内文件（in_catalog）缺 front matter description
- 结论文件（status）> 20480B
- 有 .git 无记忆文件，待补

不检查「有记忆无仓库」：记忆文件跨机同步，某台机器没 clone 某个仓属正常。

外加 description 过长（>80 字）与接近上限的提示（与 gitguard 的阈值一致）。
"""

from __future__ import annotations

import os

import memory_core as mc
import memo_write as mw

LIMIT = 20480
SOFT = 18432


def report(code_root: str | None = None) -> dict:
    roots = mc.md_resolve_roots(code_root)
    docs = mc.md_scan(roots)
    code_root = roots["code_root"]

    issues: list[str] = []
    warnings: list[str] = []
    details: list[dict] = []

    def add(severity: str, typ: str, message: str, rel: str = "", suggestion: str = "") -> None:
        details.append({"severity": severity, "type": typ, "message": message,
                        "rel": rel, "suggestion": suggestion})
        if severity == "error":
            issues.append(message)
        else:
            warnings.append(message)

    for miss in roots.get("missing") or []:
        add("error", "missing_scan_root", f"扫描根缺失：{miss}",
            suggestion="检查 CODE_ROOT 与 MEMO_ENGINEERING_DIR/MEMO_PERSONAL_DIR，或创建缺失目录")

    for d in docs:
        if d.get("scope") == "personal":
            continue  # self-memory 只读检索，不参与强制体检（旧 doctorReport 同口径）
        rel = d.get("rel") or ""
        if d.get("in_catalog") and not d.get("description"):
            add("error", "missing_description", f"{rel}: 缺 description", rel,
                "在 front matter 加 description: <一句话摘要>（≤80 字）")
        if d.get("kind") == "status":
            size = int(d.get("bytes") or 0)
            if size > LIMIT:
                add("error", "too_large", f"{rel}: {size}B 超上限 {LIMIT}B", rel,
                    "用 split_history 拆出历史节到 .history-NN-*.md")
            elif size >= SOFT:
                add("warning", "near_limit", f"{rel}: {size}B 接近上限 {SOFT}B，建议拆分", rel,
                    "用 split_history 提前拆历史节")
        desc = d.get("description") or ""
        if len(desc) > 80:
            add("error", "description_too_long",
                f"{rel}: description 过长（{len(desc)} 字，上限 80）", rel,
                "把 description 压到 80 字以内")

    repos = sorted({
        str(d.get("scope") or "")[len("repo:"):]
        for d in docs if str(d.get("scope") or "").startswith("repo:")
    })
    personal = mw.personal_dir(code_root)
    repo_dirs: list[str] = []
    try:
        for name in sorted(os.listdir(code_root)):
            if name == personal:
                continue
            if os.path.isdir(os.path.join(code_root, name, ".git")):
                repo_dirs.append(name)
    except OSError:
        pass
    have = set(repo_dirs)
    for d in repo_dirs:
        if d not in repos:
            add("error", "no_memory_file", f"{d}: 有 .git 无记忆文件，待补", d,
                "在 memory/repos/ 补一份该仓结论文件（含 front matter description）")

    return {
        "ok": len(issues) == 0,
        "codeRoot": code_root,
        "scanRoots": {
            "total": len(roots.get("dirs") or []) + len(roots.get("missing") or []),
            "missing": len(roots.get("missing") or []),
        },
        "docs": len(docs),
        "repos": len(repos),
        "repoDirs": len(repo_dirs),
        "issues": issues,
        "warnings": warnings,
        "details": details,
    }
