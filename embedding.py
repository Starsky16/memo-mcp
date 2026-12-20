"""外部 embedding 客户端（OpenAI 兼容 /embeddings）。

设计原则：embedding 是「锦上添花」，不是生命线。
外部 API 挂掉、超时、限流时返回 None，调用方跳过向量、BM25 照常工作。
绝不让一次网络故障把整条记忆写入或检索拖死。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Sequence


class Embedder:
    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout: float = 20.0,
        batch_size: int = 16,
        cache_size: int = 4096,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = timeout
        self.batch_size = max(1, batch_size)
        self._cache: dict[str, list[float]] = {}
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self.last_error: str | None = None
        self.calls = 0
        self.failures = 0

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    # -- 对外 ---------------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> list[list[float] | None]:
        """返回与输入等长的列表；失败的条目是 None。"""
        if not self.enabled or not texts:
            return [None] * len(texts)

        out: list[list[float] | None] = [None] * len(texts)
        pending: list[tuple[int, str]] = []
        for i, text in enumerate(texts):
            key = self._key(text)
            with self._lock:
                hit = self._cache.get(key)
            if hit is not None:
                out[i] = hit
            else:
                pending.append((i, text))

        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start:start + self.batch_size]
            got = self._embed_chunk(chunk)
            for (idx, text), vec in zip(chunk, got):
                if vec is None:
                    continue
                out[idx] = vec
                self._remember(self._key(text), vec)
        return out

    def _embed_chunk(self, chunk: list[tuple[int, str]]) -> list[list[float] | None]:
        """一批失败就对半拆再试 —— DashScope 的 embedding 上限是 10 条/次，
        一次 400 不该让整批都白跑。拆到 1 条还失败才算真失败。"""
        try:
            return self._request([t for _, t in chunk])
        except Exception as exc:  # noqa: BLE001 - 任何异常都降级
            if len(chunk) > 1:
                mid = len(chunk) // 2
                left = self._embed_chunk(chunk[:mid])
                right = self._embed_chunk(chunk[mid:])
                return left + right
            self.failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return [None] * len(chunk)

    def embed_one(self, text: str) -> list[float] | None:
        return self.embed([text])[0]

    def health(self) -> dict:
        return {
            "enabled": self.enabled,
            "model": self.model or None,
            "calls": self.calls,
            "failures": self.failures,
            "last_error": self.last_error,
            "cached": len(self._cache),
        }

    # -- 内部 ---------------------------------------------------------------

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode("utf-8")).hexdigest()

    def _remember(self, key: str, vec: list[float]) -> None:
        with self._lock:
            if len(self._cache) >= self._cache_size:
                # 简单 FIFO 淘汰，够用；不做 LRU 是为了省依赖
                for old in list(self._cache)[: self._cache_size // 4]:
                    self._cache.pop(old, None)
            self._cache[key] = vec

    def _request(self, texts: list[str]) -> list[list[float] | None]:
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"model": self.model, "input": texts}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json; charset=utf-8")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        self.calls += 1
        started = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        _ = started
        data = body.get("data") or []
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError(f"unexpected embeddings payload: keys={list(body)} n={len(data)}")
        vecs: list[list[float] | None] = [None] * len(texts)
        for item in data:
            idx = int(item.get("index", 0))
            emb = item.get("embedding")
            if isinstance(emb, list) and emb and 0 <= idx < len(vecs):
                vecs[idx] = [float(x) for x in emb]
        return vecs


class LocalEmbedder:
    """本地 ONNX 向量模型（bge-small-zh-v1.5 int8）。

    设计原则与 `Embedder` 一致：**锦上添花**。`onnxruntime` / `tokenizers` 没装、
    模型文件不在、推理炸了，一律降级成 `enabled == False` 返回全 None，BM25 照常。
    绝不因为向量不可用把服务打死。

    模型目录里要两个文件：
      - `model_int8.onnx`（Xenova/bge-small-zh-v1.5 的 int8 量化版，23.9 MB）
      - `tokenizer.json`

    池化用 **CLS**（取 `h[:, 0]`）再 L2 归一化——这是 BGE 系列的标准做法。
    ⚠️ 2026-11-29 实测：本项目语料上 CLS 比 mean 池化好一档（三个对照 query 的目标
    文本排名 6/6/8 vs 34/59/17），所以不用 mean。

    ⚠️ **不加 query 指令前缀**（`为这个句子生成表示以用于检索相关文章：`）。官方推荐
    加，但 2026-11-29 在本库 284 条上实测：加前缀的目标排名 3/17/14，不加 6/6/8，
    不加更稳（短中文 query 上指令反而把表示拉偏）。故刻意不加，改在这里写清楚理由。
    """

    def __init__(self, model_dir: str, model_id: str = "", batch_size: int = 32,
                 max_length: int = 512, repo_root: str | None = None):
        self.model_dir = str(model_dir or "").rstrip("/")
        self.batch_size = max(1, batch_size)
        self.max_length = max(16, max_length)
        self.model = model_id or ""
        self.last_error: str | None = None
        self.calls = 0
        self.failures = 0
        self.dim: int | None = None
        # 权重内容指纹（D17-5）：空 = 没算过/没启用。组装进 model 标识，
        # 让「同名不同权重」的模型天然被 `_vec_matrix` 的模型过滤挡住。
        self.fingerprint: str = ""
        self._sess = None
        self._tok = None
        self._lock = threading.Lock()
        self._load()

    @property
    def enabled(self) -> bool:
        return self._sess is not None and self._tok is not None

    # -- 加载 ---------------------------------------------------------------

    def _load(self) -> None:
        import os
        if not self.model_dir:
            self.last_error = "没配模型目录（embed_local_path）"
            return
        onnx_path = os.path.join(self.model_dir, "model_int8.onnx")
        tok_path = os.path.join(self.model_dir, "tokenizer.json")
        if not os.path.exists(onnx_path):
            self.last_error = f"模型文件不在：{onnx_path}"
            return
        if not os.path.exists(tok_path):
            self.last_error = f"tokenizer.json 不在：{tok_path}"
            return
        try:
            ort, Tokenizer = self._import_deps()
        except Exception as exc:  # noqa: BLE001 - 缺依赖必须降级
            self.last_error = f"缺依赖（pip install -r service/requirements-embed.txt）：{exc}"
            return
        try:
            opts = ort.SessionOptions()
            # 单机小模型：限制线程数，别和主服务抢（8–12 GB 的机器上很关键）
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(onnx_path, sess_options=opts,
                                              providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(tok_path)
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self._tok = tok
            # 跑一句拿到维度：界面要显示「512 维」，切换模型时也靠它判断
            warm = self._run(["初始化"])
            if warm:
                self.dim = len(warm[0])
            name = os.path.basename(self.model_dir) or "local"
            if not self.model:
                # D17-5：标识里必须带**权重内容指纹**，不能只认目录名。
                # 原来 `local:<目录名>:<维度>` 只看名字：把 model_int8.onnx 换成
                # 另一个同维度模型（比如换量化版本、换成 bge-small 的另一套权重），
                # 目录名和维度都没变 ⇒ `vec_model` 不变 ⇒ 新旧向量被当成同一套
                # 混在一个矩阵里算，而且 /reembed 也不会认为有什么要补的。
                # 现在指纹一变，旧向量自动退出计算（`_vec_matrix` 按模型过滤），
                # `/reembed` 的待补计数也会跟着变。
                self.fingerprint = self._weight_fingerprint()
                self.model = f"local:{name}:{self.dim or '?'}:{self.fingerprint}"
        except Exception as exc:  # noqa: BLE001
            self._sess = None
            self._tok = None
            self.last_error = f"加载失败：{type(exc).__name__}: {exc}"

    def _import_deps(self):
        """import onnxruntime/tokenizers；venv 里没有时回落到系统 site-packages（Termux 常见）。"""
        try:
            import onnxruntime as ort  # noqa: PLC0415
            from tokenizers import Tokenizer  # noqa: PLC0415
            return ort, Tokenizer
        except ImportError:
            pass
        candidates = []
        if sys.platform == "android":
            base = getattr(sys, "base_prefix", sys.prefix)
            pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
            candidates.append(os.path.join(base, "lib", pyver, "site-packages"))
        try:
            import site
            candidates.extend(site.getsitepackages())
        except Exception:
            pass
        added = False
        for path in candidates:
            if path and os.path.isdir(path) and path not in sys.path:
                sys.path.append(path)
                added = True
        if added:
            import onnxruntime as ort  # noqa: PLC0415
            from tokenizers import Tokenizer  # noqa: PLC0415
            return ort, Tokenizer
        raise ImportError("onnxruntime / tokenizers 未安装")

    def _weight_fingerprint(self) -> str:
        """权重文件的内容指纹（12 位十六进制）。

        覆盖 `model_int8.onnx` 与 `tokenizer.json` 两个文件：换权重、换分词器
        都会改变向量语义，两者都要算进去。实测 22.8MB + 0.4MB 全量哈希 20ms，
        只在加载时算一次，可以接受；不取「只哈希前 1MB」那种省法 ——
        尾巴被换掉时它看不出来，而「看不出来」正是这条 bug 本身。
        """
        import os

        h = hashlib.sha256()
        for fn in ("model_int8.onnx", "tokenizer.json"):
            path = os.path.join(self.model_dir, fn)
            try:
                with open(path, "rb") as f:
                    h.update(fn.encode("utf-8"))
                    h.update(b"\x00")
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            except OSError:
                h.update(fn.encode("utf-8") + b"\x00missing\x00")
        return h.hexdigest()[:12]

    # -- 对外 ---------------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> list[list[float] | None]:
        if not self.enabled or not texts:
            return [None] * len(texts)
        out: list[list[float] | None] = [None] * len(texts)
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start:start + self.batch_size])
            try:
                got = self._run(chunk)
            except Exception as exc:  # noqa: BLE001 - 推理失败一律降级
                self.failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                got = None
            if not got:
                continue
            for i, vec in enumerate(got):
                out[start + i] = vec
        return out

    def embed_one(self, text: str) -> list[float] | None:
        return self.embed([text])[0]

    def health(self) -> dict:
        return {
            "enabled": self.enabled,
            "kind": "local",
            "model": self.model or None,
            "fingerprint": self.fingerprint or None,
            "dim": self.dim,
            "dir": self.model_dir or None,
            "calls": self.calls,
            "failures": self.failures,
            "last_error": self.last_error,
            "platform_warning": (
                "onnxruntime 不支持 Android 平台声明；Termux 原生包实测可推理"
                if sys.platform == "android" else None),
        }

    # -- 内部 ---------------------------------------------------------------

    def _run(self, texts: list[str]) -> list[list[float]] | None:
        import numpy as np

        with self._lock:
            enc = self._tok.encode_batch(list(texts))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {}
            for inp in self._sess.get_inputs():
                if inp.name == "input_ids":
                    feeds[inp.name] = ids
                elif inp.name == "attention_mask":
                    feeds[inp.name] = mask
                else:                      # token_type_ids：全是 0
                    feeds[inp.name] = np.zeros_like(ids)
            self.calls += 1
            hidden = self._sess.run(None, feeds)[0]
        # CLS 池化 + L2 归一化（BGE 的标准做法，见类注释）
        vecs = hidden[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vecs / norms
        return vecs.tolist()
