#!/bin/sh
# 下载本地向量模型（bge-small-zh-v1.5 int8 ONNX）到 $MEMO_MCP_MODEL_DIR（默认 $DSH_HOME/models/bge-small-zh-v1.5）。
#
#   bash tools/fetch-embed-model.sh            # 只下模型
#   bash tools/fetch-embed-model.sh --deps     # 顺手装可选依赖（onnxruntime/tokenizers）
#
# 为什么不用「启动时自动下载」：首启会卡、离线/被墙就起不来。这里做成一条可重复命令，
# 下完校验 sha256（tools/embed-model.sha256），模型目录可用 MEMO_MCP_MODEL_DIR 覆盖。
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DSH_HOME="${DSH_HOME:-$HOME/.dsh}"
MCP_HOME="${MEMO_MCP_HOME:-$DSH_HOME/memo-mcp}"
MODEL_DIR="${MEMO_MCP_MODEL_DIR:-$DSH_HOME/models/bge-small-zh-v1.5}"
SUMS="$REPO/tools/embed-model.sha256"
FILES=(model_int8.onnx tokenizer.json)
# 直连不一定通；按顺序试：直连 → 代理（若设置了）→ 镜像
URLS=(
  "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/main/onnx/model_int8.onnx"
  "https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main/onnx/model_int8.onnx"
)
TOK_URLS=(
  "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/main/tokenizer.json"
  "https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main/tokenizer.json"
)

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$MCP_HOME/venv/bin/python" ]; then PY="$MCP_HOME/venv/bin/python"; else PY=python3; fi
fi

if [ "${1:-}" = "--check" ]; then
  echo "== 检查向量依赖与模型文件"
  "$PY" - <<'PYEOF'
import os, sys
root = os.environ.get("REPO_FOR_CHECK") or os.getcwd()
ok = True
try:
    import onnxruntime, tokenizers  # noqa
    print(f"  ✓ onnxruntime {onnxruntime.__version__} / tokenizers {tokenizers.__version__}")
except Exception as exc:
    print(f"  ✗ 缺依赖：{exc}")
    ok = False
model_dir = os.environ.get("MEMO_MCP_MODEL_DIR") or os.path.expanduser(
    os.path.join(os.environ.get("DSH_HOME") or os.path.join(os.path.expanduser("~"), ".dsh"),
                 "models", "bge-small-zh-v1.5"))
for fn in ("model_int8.onnx", "tokenizer.json"):
    p = os.path.join(model_dir, fn)
    if os.path.exists(p):
        print(f"  ✓ {p}")
    else:
        print(f"  ✗ 缺模型文件：{p}")
        ok = False
sys.exit(0 if ok else 1)
PYEOF
  exit $?
fi

if [ "${1:-}" = "--deps" ]; then
  # Termux：官方 wheel 是 glibc manylinux，bionic Python 装不上；用 Termux 原生包。
  # embedding.py 会自动把系统 site-packages 加进 sys.path，不需要 symlink。
  if command -v pkg >/dev/null 2>&1 && [ -d /data/data/com.termux ]; then
    echo "== Termux：用 pkg 装 python-onnxruntime / python-tokenizers"
    pkg install -y python-onnxruntime python-tokenizers
  else
    echo "== 安装可选依赖（onnxruntime / tokenizers）"
    PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}" "$PY" -m pip install -r "$REPO/requirements-embed.txt"
  fi
fi

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

# fetch <url> <out> [--noproxy]
#   默认走环境里的代理；--noproxy 用于代理不通时直连
fetch() {
  local url="$1" out="$2" mode="${3:-}"
  if [ "$mode" = "--noproxy" ]; then
    curl -fSL --noproxy '*' --retry 1 --connect-timeout 15 -o "$out.part" "$url" || { rm -f "$out.part"; return 1; }
  else
    curl -fSL --retry 1 --connect-timeout 15 -o "$out.part" "$url" || { rm -f "$out.part"; return 1; }
  fi
  mv "$out.part" "$out"
}

verify_one() {  # verify_one <name>
  grep -v '^#' "$SUMS" | grep " $1\$" | sha256sum -c - >/dev/null 2>&1
}

for spec in "model_int8.onnx:${URLS[*]}" "tokenizer.json:${TOK_URLS[*]}"; do
  name="${spec%%:*}"; urls="${spec#*:}"
  if [ -f "$name" ] && verify_one "$name"; then
    echo "  ✓ $name 已存在且校验通过"
    continue
  fi
  ok=0
  for url in $urls; do
    for mode in "" "--noproxy"; do
      echo "  ← $url ${mode:-(代理)}"
      if fetch "$url" "$name" "$mode" && verify_one "$name"; then ok=1; break 2; fi
    done
  done
  [ "$ok" = 1 ] || { echo "✗ $name 下载失败（直连与镜像都不通，检查网络/代理）"; exit 1; }
done

echo "== 校验 sha256"
grep -v '^#' "$SUMS" | (cd "$MODEL_DIR" && sha256sum -c -)
echo "== 完成：$MODEL_DIR"
echo "   重启 memo-mcp 后生效；缺依赖或模型文件时会自动退化为纯词法检索。"
