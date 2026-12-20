#!/usr/bin/env python3
"""memo-mcp 数据库 schema 迁移。

版本记在 `schema_version` 表（version, applied_at），并与 `meta.schema_version`
保持同步（现有代码读 meta）。每个迁移函数必须幂等。

用法：
    python3 tools/migrate.py --check   # 只查当前版本
    python3 tools/migrate.py --apply   # 应用所有未执行的迁移
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mcp_home() -> str:
    explicit = (os.environ.get("MEMO_MCP_HOME") or "").strip()
    if explicit:
        return explicit
    dsh = (os.environ.get("DSH_HOME") or "").strip() or os.path.join(
        os.path.expanduser("~"), ".dsh")
    return os.path.join(dsh, "memo-mcp")


def _db_path() -> str:
    return os.path.join(_mcp_home(), "memories.db")


def _migrations() -> list[tuple[int, str, object]]:
    """[(version, 名称, 函数(conn)->None)]，按版本升序。"""
    return [
        (1, "baseline", None),
    ]


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version ("
        "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")


def current_version(conn: sqlite3.Connection) -> int:
    _ensure_table(conn)
    row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
    if row and row[0] is not None:
        return int(row[0])
    # 老库没有 schema_version 记录：按 meta.schema_version 对齐
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
        ver = int(row[0]) if row and row[0] is not None else 1
    except Exception:
        ver = 1
    conn.execute(
        "INSERT OR IGNORE INTO schema_version(version, applied_at) VALUES (?, ?)",
        (ver, time.strftime("%Y-%m-%dT%H:%M:%S")))
    conn.commit()
    return ver


def apply(conn: sqlite3.Connection) -> dict:
    cur = current_version(conn)
    applied: list[int] = []
    for version, name, fn in _migrations():
        if version <= cur:
            continue
        if fn is not None:
            fn(conn)
        conn.execute(
            "INSERT OR REPLACE INTO schema_version(version, applied_at) VALUES (?, ?)",
            (version, time.strftime("%Y-%m-%dT%H:%M:%S")))
        conn.execute(
            "INSERT INTO meta(k, v) VALUES ('schema_version', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (str(version),))
        conn.commit()
        applied.append(version)
    return {"ok": True, "from": cur, "to": max([cur] + applied), "applied": applied}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="memo-mcp schema 迁移")
    ap.add_argument("--check", action="store_true", help="只查当前版本（默认）")
    ap.add_argument("--apply", action="store_true", help="应用未执行的迁移")
    ap.add_argument("--db", default=None, help="数据库路径（默认 $MEMO_MCP_HOME/memories.db）")
    args = ap.parse_args(argv)

    db = args.db or _db_path()
    if not os.path.exists(db):
        print(f"数据库不存在：{db}", file=sys.stderr)
        return 1
    conn = sqlite3.connect(db)
    try:
        if args.apply:
            # 先确保 schema.sql 里的基线表存在
            schema = os.path.join(ROOT, "schema.sql")
            if os.path.exists(schema):
                conn.executescript(open(schema, encoding="utf-8").read())
            res = apply(conn)
            print(f"schema 版本：{res['from']} -> {res['to']}（应用 {res['applied']}）")
        else:
            print(f"schema 版本：{current_version(conn)}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
