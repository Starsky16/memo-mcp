#!/bin/sh
# 打包 memo-mcp 的完整源码 tarball（发版用）。
#
#   bash tools/pack.sh [输出目录]
#
# 产物：memo-mcp-<version>.tar.gz，解压即可 `pip install -r requirements.txt` 运行。
# 只打运行时文件：*.py / schema.sql / requirements*.txt / README / LICENSE / tools/；
# 排除 .git / tests / __pycache__ / venv / data / 本地数据库 / .dsh 等。
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$REPO/dist}"
case "$OUT" in
  /*) ;;
  *) OUT="$REPO/$OUT" ;;
esac
mkdir -p "$OUT"

VERSION="$(python3 -c 'import sys; sys.path.insert(0, "'"$REPO"'"); from version import __version__; print(__version__)')"
NAME="memo-mcp-$VERSION"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
STAGE="$TMP/$NAME"
mkdir -p "$STAGE/tools"

# 运行时文件
for f in server.py memory_core.py embedding.py gitguard.py gitsync.py memo_write.py \
         md_index.py doctor.py version.py schema.sql requirements.txt \
         requirements-embed.txt README.md LICENSE; do
  cp "$REPO/$f" "$STAGE/$f"
done
# 可选工具脚本（备份 / 模型下载 / 打包脚本本身）
cp "$REPO/tools/backup.py" "$REPO/tools/fetch-embed-model.sh" \
   "$REPO/tools/embed-model.sha256" "$REPO/tools/web.py" \
   "$REPO/tools/migrate.py" "$STAGE/tools/"
# 权限规范化：源码 644，脚本 755
find "$STAGE" -type f -name '*.py' -exec chmod 644 {} +
find "$STAGE" -type f -name '*.sh' -exec chmod 755 {} +
chmod 644 "$STAGE"/README.md "$STAGE"/LICENSE "$STAGE"/schema.sql \
  "$STAGE"/requirements.txt "$STAGE"/requirements-embed.txt 2>/dev/null || true

# 纯标准库自检：包内文件齐、没有测试/缓存/数据库混入
cd "$STAGE"
for f in server.py memory_core.py version.py schema.sql requirements.txt README.md \
         tools/backup.py tools/fetch-embed-model.sh tools/web.py tools/migrate.py; do
  [ -f "$f" ] || { echo "包里缺 $f" >&2; exit 1; }
done
if find . -type d \( -name tests -o -name __pycache__ -o -name venv -o -name .git \) \
          -o -name '*.db' -o -name 'AGENTS.md' | grep -q .; then
  echo "包里混进了不该有的文件" >&2
  exit 1
fi

TGZ="$OUT/$NAME.tar.gz"
cd "$TMP"
tar -czf "$TGZ" "$NAME"
echo "打包完成：$TGZ ($(wc -c < "$TGZ") B)"
sha256sum "$TGZ"
