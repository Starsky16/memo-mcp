"""工程记忆体检（memo_doctor）。

口径来自旧 `dsh-memories doctor` 的 doctorReport（`main:lib/doctor.js`）：
- 扫描根缺失
- 目录内文件（in_catalog）缺 front matter description
- 结论文件（status）> 20480B
- 有记忆无仓库 / 有 .git 无记忆文件，待补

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

    for miss in roots.get("missing") or []:
        issues.append(f"扫描根缺失：{miss}")

    for d in docs:
        if d.get("scope") == "personal":
            continue  # self-memory 只读检索，不参与强制体检（旧 doctorReport 同口径）
        rel = d.get("rel") or ""
        if d.get("in_catalog") and not d.get("description"):
            issues.append(f"{rel}: 缺 description")
        if d.get("kind") == "status":
            size = int(d.get("bytes") or 0)
            if size > LIMIT:
                issues.append(f"{rel}: {size}B 超上限 {LIMIT}B")
            elif size >= SOFT:
                warnings.append(f"{rel}: {size}B 接近上限 {SOFT}B，建议拆分")
        desc = d.get("description") or ""
        if len(desc) > 80:
            issues.append(f"{rel}: description 过长（{len(desc)} 字，上限 80）")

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
    for r in repos:
        if r not in have:
            issues.append(f"{r}: 有记忆无仓库（可能是未 clone，或仓库已删需清理记忆）")
    for d in repo_dirs:
        if d not in repos:
            issues.append(f"{d}: 有 .git 无记忆文件，待补")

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
    }
