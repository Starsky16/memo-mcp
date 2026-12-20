"""companion-memory 核心：SQLite 三路索引（结构化 / BM25 / 向量）+ 融合 + 诚实出口。

设计要点（都有实测依据，见 README）：
1. 中文 BM25 用 bigram 自建分词，不用 SQLite FTS 默认分词（中文会整段当一个词）。
2. 向量只做补充召回。无相关内容时向量也会给出 0.6+ 的假分数，所以
   「只有向量命中」必须有更高的放行门槛，且没有关键词命中时宁可返回空。
3. 分层衰减：L4/L0 永不衰减，L3 90 天、L2 180 天、L1 30 天半衰期。
4. 最新输入加权（focus boost）：短句（"嗯"、"想你"）没有语义可检索，
   靠给最新用户输入提高权重把当前话题顶上来，不依赖 embedding。
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import memo_write as _mw

try:
    # D11（2026-11-29）：numpy 只在「向量」这条路上用。基础包不带它（D4）——
    # 顶部硬 import 会让「零依赖安装」根本没机会走到降级分支，服务直接 ImportError。
    import numpy as np
except ImportError:  # pragma: no cover —— tests/python/test_no_numpy.py 覆盖
    np = None

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

BM25_K1 = 1.2
BM25_B = 0.75

# 融合权重：精确查找占主导（情感场景里关键词命中的可信度高于向量）
W_BM25 = 0.55
W_VEC = 0.25
W_RECENCY = 0.20          # 默认档（保留给老调用方 / 未识别类型）

# §5.3 定案五（2026-12-01 用户要求「连 recency 一起调」）：
# 原来 W_RECENCY 固定 0.20，而实测 recency 在近期记忆上全是 0.9956 ——
# 等于给每条都白加 0.2 分，**完全不区分**。
# 改成按查询类型动态化（纯关键词表判断，不做模型判断，零成本）：
W_RECENCY_FACT = 0.05     # 事实型：问「是什么/怎么做/哪个」——几乎不看时间
W_RECENCY_EVENT = 0.35    # 事件型：问「上次/那天/后来」——时间很关键
W_RECENCY_DEFAULT = 0.15  # 其余

# 事件型判据：出现这些词说明在问「什么时候发生的」
_EVENT_CUES = (
    "上次", "上回", "那天", "当时", "后来", "之前", "以前", "去年", "昨天", "前天",
    "最近", "这几天", "上周", "上个月", "什么时候", "哪一天", "多久", "还记得",
)
# 事实型判据：出现这些说明在问「是什么/怎么做」
_FACT_CUES = (
    "是什么", "什么是", "怎么", "如何", "为什么", "哪个", "哪些", "多少", "几",
    "定义", "区别", "原理", "配置", "实现", "写法", "用法", "步骤",
)

# 诚实出口阈值
MIN_FUSED = 0.30          # 融合分低于此值不返回
MIN_BM25_ABS = 0.5        # BM25 绝对分低于此值视为「没有关键词命中」（滤掉单字噪声）
VEC_ONLY_MIN_COS = 0.55   # 没有任何关键词命中时，向量单独活命所需的余弦下限
CHAR_WEIGHT = 0.5         # 单字词相对 bigram 的权重
TAG_WEIGHT = 1.5          # 标签词在倒排里的权重（换个说法主要靠它）
FOCUS_BOOST = 4.0         # 最新用户输入的额外倍数（合计 5 倍）
BM25_SATURATION = 3.0     # BM25 绝对分 → [0,1) 的饱和常数，不依赖同批最大值

# 层级 tie-break 的分数容差（T2，2026-12-06）。分差在这个范围内视为「差不多好」，
# 这时 L1（结论）排在 L3（叙事）前面。**不改分数**，只调顺序。
#
# 为什么是 0.02：实测 10 条评测集，eps ≤ 0.02 对 top1/top5 零损伤，
# 而 eps ≥ 0.03 就开始误伤 top1（6/10 → 4/10）。别调大。
TIER_TIE_EPS = 0.02

# 层默认半衰期（天）。None = 永不衰减。
TIER_HALF_LIFE: dict[str, float | None] = {
    "L4": None,    # 人格 / 关系设定
    "L3": 90.0,    # 事件线
    "L2": 180.0,   # 人物画像
    "L1": 30.0,    # 原子事实
    "L0": None,    # 原话（不参与衰减，主表只做检索源）
}

STOP_CHARS = set("的了是在和就都也吗呢吧啊呀哦嗯么与及或把被给对从向这那我你他她它们个一二三四五")
STOP_WORDS = {"the", "a", "an", "and", "or", "is", "are", "was", "were", "to", "of", "in", "on"}

_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[a-z0-9_]+")
_TOKEN_SPLIT = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z0-9_]+")


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------

def tokenize(text: str, *, drop_single: bool = False) -> list[tuple[str, float]]:
    """返回 (term, weight) 列表。

    中文段 → bigram（权重 1.0）+ 单字（权重 0.5）；ASCII → 整词（权重 1.0）。
    bigram 的两端都是停用字时丢弃（避免「的了」「们的」这类噪声）。

    `drop_single=True`：**查询侧**不要单字（索引侧照旧保留）。

    为什么要这个开关（§5.3 定案五，2026-12-01 实测）：
    BM25 是 OR 语义 —— 任意一个词项命中就计分。查询「今天天气怎么样」会切出
    今天/天天/天气/气怎/怎么/么样 + 单字 今/天/气/怎/样，其中「天」在 288 条里
    命中 42 条 ⇒ 靠这几个高频单字把无关记忆全顶上来。

    实测效果（查询侧去单字）：
        量子纠缠退相干   27 条候选 → 0     ✅
        帮我写个快速排序 64 条候选 → 0     ✅
        睡觉时间几点    140 → 28，仍命中对的 ✅
        喜欢吃什么       14 → 7，仍命中对的  ✅

    试过但**不够**的两条路（都实测失败，别再走）：
      · ES 的 minimum_should_match：中文 bigram 会切出**重叠**词项
        （插件/件换/换装），「命中几个词项」判不准，阈值 0.3 时正例也被挡。
      · IDF 加权覆盖率：同样的毛病，阈值 0.35 时正例也被挡。
    """
    if not text:
        return []
    lowered = text.lower()
    out: list[tuple[str, float]] = []
    for match in _TOKEN_SPLIT.finditer(lowered):
        chunk = match.group(0)
        if _ASCII_WORD.fullmatch(chunk):
            if chunk not in STOP_WORDS:
                out.append((chunk, 1.0))
            continue
        # 中文段
        if len(chunk) == 1:
            if not drop_single and chunk not in STOP_CHARS:
                out.append((chunk, CHAR_WEIGHT))
            continue
        for i in range(len(chunk) - 1):
            a, b = chunk[i], chunk[i + 1]
            if a in STOP_CHARS and b in STOP_CHARS:
                continue
            out.append((a + b, 1.0))
        if not drop_single:
            for ch in chunk:
                if ch not in STOP_CHARS:
                    out.append((ch, CHAR_WEIGHT))
    return out


def _tf_map(tokens: Iterable[tuple[str, float]]) -> dict[str, float]:
    tf: dict[str, float] = {}
    for term, weight in tokens:
        tf[term] = tf.get(term, 0.0) + weight
    return tf


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

def _norm_for_dedupe(text) -> str:
    """去重用的归一化：去掉标点/空白/常见修饰，只比语义骨架。"""
    import re as _re
    s = str(text or "")
    s = _re.sub(r"<[^>]+>", "", s)
    s = _re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】…—\-]+", "", s)
    return s


# ============================================================================
# 记忆可见性（D7 / D8 / D9）
#
# 背景：上游只有 private:<qq> / group:<gid> / global 三档 scope，没有
# 「私有但到处可搜」这一档。私人记忆全灌 scope=global，而召回传
# scopes=[当前scope, "global"] ⇒ global 命中每个允许列表 ⇒ 私人记忆在任何
# 会话（含陌生群友、其他人私聊）都可被召回。
#
# 修法：加独立维度 visibility，与 scope 双重判定。
# ============================================================================

def _dsh_home() -> str:
    """DSH 数据根，与 server.py 的 `_dsh_home()` 同一口径。

    `DSH_HOME` 优先；否则 `~/.dsh`。手上有好几个函数各自 `expanduser("~/.dsh")`，
    第二套实例（DSH_HOME 指到别处）就会指错，所以统一收在这里。
    """
    explicit = (os.environ.get("DSH_HOME") or "").strip()
    return explicit or os.path.join(os.path.expanduser("~"), ".dsh")


def _read_owner_doc() -> dict:
    """读 `$DSH_HOME/memory-owner.json`（D6 唯一事实源）。读不到返回空配置。

    与插件侧 `lib/owner-config.mjs` 同一份文件、同一套结构。
    ⚠️ 放在 `owner_qq()` 之前定义：两者不能互相依赖（否则循环）。
    """
    explicit = (os.environ.get("CMEM_OWNER_FILE") or "").strip()
    if explicit:
        path = explicit
    else:
        home = (os.environ.get("DSH_HOME") or "").strip()
        if not home:
            home = os.path.join(os.path.expanduser("~"), ".dsh")
        path = os.path.join(home, "memory-owner.json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {}
    except Exception:  # noqa: BLE001 - 配置读不了不能把服务打死
        return {}


def owner_qq() -> str:
    """主人标识。**每次调用都现读**，不在模块导入时固化。

    固化后果实测过：服务进程启动时没配 owner ⇒ 连主人自己都查不到私人记忆
    （隔离变成失明）。运行时读取让配置可热改。

    来源优先级（D6/D7）：`memory-owner.json` 的 `owner`（用户名）
    > `CMEM_OWNER_QQ`（旧配置，QQ 号）。D7 后主键是用户名，但 env 兜底
    保留——迁移窗口里服务可能先起来、json 还没写。
    """
    name = str(_read_owner_doc().get("owner") or "").strip()
    if name:
        return name
    return (os.environ.get("CMEM_OWNER_QQ") or "").strip()


def owner_qq_number() -> int:
    """主人的 QQ **号**（数字）。取不到返回 0，调用方自行跳过。

    D6 的唯一事实源是 `memory-owner.json`，但那里的 `owner` 存的是**用户名**，
    不是号码（D7）。`aliases` 里 `"qq:<号>": "<用户名>"` 就是号码到名字的映射，
    这里做反查；也可用顶层显式 `qq` 字段（换号时只改一处最省事）。

    来源优先级：
      1. `memory-owner.json` 的顶层 `qq`
      2. `aliases` 里映射到本文件 `owner` 的 `qq:<号>`
      3. `CMEM_OWNER_QQ`（旧配置，迁移窗口保留）

    为什么要有这个函数：`scheduler._owner_qq()` 原来只读 env，删掉 env 后靠
    onebot 的 `adminUsers` 兜着才不倒——等于记忆插件的主人身份仍耦合在 QQ 插件
    配置里，正是要消灭的（实测发现）。
    """
    doc = _read_owner_doc()
    name = str(doc.get("owner") or "").strip()
    raw = doc.get("qq")
    if isinstance(raw, int) and raw >= 10000:
        return raw
    s = str(raw or "").strip()
    if s.isdigit() and len(s) >= 5:
        return int(s)
    aliases = doc.get("aliases")
    if name and isinstance(aliases, dict):
        for key, val in aliases.items():
            k = str(key).strip()
            if not k.lower().startswith("qq:"):
                continue
            num = k[3:].strip()
            if not num.isdigit() or len(num) < 5:
                continue
            if str(val).strip() != name:
                continue
            return int(num)
    env = (os.environ.get("CMEM_OWNER_QQ") or "").strip()
    if env.isdigit() and len(env) >= 5:
        return int(env)
    return 0


def visible_to(visibility: str, requester: str, scope: str = "",
               owner: str | None = None) -> bool:
    """一条记忆对某个请求者是否可见。

    visibility 三档：
      - ``public``    谁都能召回（默认）
      - ``group_ok``  群聊场景留下的档位，本服务按「仅主人」处理
      - ``owner_only`` 仅主人

    requester 为空视为陌生人（取不到就给 ""，宁松不误伤——只给 public）。
    """
    vis = (visibility or "public").strip()
    if vis == "public":
        return True
    owner_value = (owner_qq() if owner is None else owner).strip()
    # requester 进来先过别名映射：库里存的是用户名，调用方可能传号码 ——
    # 不映射的话主人自己会被判成陌生人。
    # 显式传了 owner 的调用方跳过映射，避免语义混淆。
    raw = (requester or "").strip()
    req = resolve_user(raw) if owner is None else raw
    is_owner = bool(owner_value) and req == owner_value
    if vis == "owner_only":
        # owner 未配置时不能一刀切拒：那会让主人自己失明。
        # 此时按「有 requester 即放行」，把「谁是主人」的判定交给上层。
        return is_owner or (not owner_value and bool(req))
    if vis == "group_ok":
        # 这个档位来自历史数据（群聊场景）。本服务不区分群，一律按「仅主人」处理：
        # 收紧而不是放宽，宁可少给也不误给。
        return is_owner
    # 未知档位一律按最严处理，避免拼错时静默放行
    return False


def default_visibility_for_scope(scope: str, owner: str | None = None) -> str:
    """按 scope 推导安全默认可见性。

    调用方没显式传 visibility 时用它兜底——宁可收紧，不可默认公开：
      - ``private:<qq>``：主人自己的 → ``owner_only``
      - ``personal``：私人记忆的 md 派生档 → ``owner_only``
      - ``group:<gid>``：白名单群 → ``group_ok``；其他群 → ``group_ok``
        （非白名单群在 visible_to 里本就会被拒，这里给 group_ok 语义最准）
      - ``global`` / 空：``public``（工程结论本来就该全机可读）

    ⚠️ ``personal`` 为什么必须 ``owner_only``（实测）：
    私人记忆的内容全是私人事实（住址、学校、家庭、情绪），原先经
    ``md_index`` 落库时被硬编码成 ``visibility="public"``。日常靠 **scope 过滤**
    兜着（工程会话传 ``repo:*``/``global``，碰不到 ``personal``），但那不是隔离：
    任何传了 ``scopes=["personal"]`` 却取不到 requester 的调用方（陌生 QQ、
    未配置 owner 的环境）都能拿到全文。**scope 是"在哪个抽屉"，visibility 才是
    "谁能开这个抽屉"**——私人档两样都得管。
    """
    sc = (scope or "").strip()
    if sc.startswith("private:") or sc == "personal":
        return "owner_only"
    if sc.startswith("group:"):
        return "group_ok"
    return "public"


@dataclass
class MemoryInput:
    text: str
    tier: str = "L1"
    subject: str = "self"
    summary: str | None = None
    source_ids: Sequence[int] | None = None
    tags: Sequence[str] | None = None
    ts: float | None = None
    half_life_days: float | None = field(default=None)
    # 显式「永不衰减」。为什么需要它：`half_life_days=None` 现在表示
    # 「没传，用 tier 默认值」（见 add() 里的 `if ... is not None else TIER_HALF_LIFE`），
    # 所以光传 None 表达不了「不衰减」。工程记忆（§5.3）全是结论，
    # 不会因为时间久就变错，必须有一个明确的说法。
    no_decay: bool = False
    vec: Sequence[float] | None = None
    vec_model: str | None = None
    user_id: str = ""       # 谁说的（QQ 号），空 = 主人/系统
    scope: str = "global"   # private:<qq> | group:<gid> | global
    # 可见性。public = 谁都能召回；group_ok = 仅主人；owner_only = 仅主人。
    # 默认 None 表示「按 scope 推导」（见 default_visibility_for_scope）——
    # 不能直接写 "public"：那样任何忘了传 visibility 的调用方都会把私人记忆写成本公开，
    # 实测 _ingest / extractor / episode 四处写入点全都没传，隔离形同虚设。
    visibility: str | None = None
    nickname: str = ""      # 这个来源的昵称（可选，写入方按需填）


# ---------------------------------------------------------------------------
# 引用（ref）：绑在内容上（2026-11-28，采纳 dsh-world 的做法）
# ---------------------------------------------------------------------------
# `m1.` + base64url(JSON [id, sha256(text)[:12]])。
# 为什么不是裸 id：id 是自增行号，条目被 update_text 改写后仍然指向「同一行」，
# 攥着旧引用的一方（界面、上一轮的回答、导出的笔记）读到的已经是别的内容，却
# 无从察觉。把内容摘要编进去，读的时候一对就知道该提醒「原文改过了」。
_REF_PREFIX = "m1."
_REF_HASH_LEN = 12


def memory_ref(mem_id: int, text: str) -> str:
    """把一条记忆编成引用。文本变了，ref 就变了。"""
    digest = hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:_REF_HASH_LEN]
    payload = json.dumps([int(mem_id), digest], separators=(",", ":"))
    return _REF_PREFIX + base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii").rstrip("=")


def decode_memory_ref(ref: Any) -> tuple[int, str] | None:
    """解引用。解不出来一律 None（调用方回 invalidRef），不抛异常。"""
    if not isinstance(ref, str) or not ref.startswith(_REF_PREFIX):
        return None
    body = ref[len(_REF_PREFIX):]
    if not body or len(body) > 512:
        return None
    try:
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        parts = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not (isinstance(parts, list) and len(parts) == 2):
        return None
    mem_id, digest = parts
    if not isinstance(mem_id, int) or isinstance(mem_id, bool):
        return None
    if not isinstance(digest, str) or len(digest) != _REF_HASH_LEN:
        return None
    return int(mem_id), digest


@dataclass
class Hit:
    id: int
    tier: str
    subject: str
    text: str
    summary: str | None
    ts: float
    score: float
    bm25: float
    vec: float
    recency: float
    tags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ref": memory_ref(self.id, self.text),
            "tier": self.tier,
            "subject": self.subject,
            "text": self.text,
            "summary": self.summary,
            "ts": self.ts,
            "score": round(self.score, 4),
            "components": {
                "bm25": round(self.bm25, 4),
                "vec": round(self.vec, 4),
                "recency": round(self.recency, 4),
            },
            "tags": self.tags,
        }


# ---------------------------------------------------------------------------
# 存储
# ---------------------------------------------------------------------------

# 注入事件 / 系统消息用的假昵称，一律不当作真人昵称入库。


class MemoryStore:
    def __init__(self, db_path: str | Path, schema_path: str | Path | None = None):
        self.path = str(db_path)
        self._schema_path = Path(schema_path) if schema_path else Path(__file__).with_name("schema.sql")
        # 每个线程一个连接。sqlite3 的连接对象不是线程安全的：共享一个连接、
        # 只在写操作加锁，实测读+写并发会炸出 308 次错误（TypeError /
        # InterfaceError / IntegrityError 各种都有）。WAL 模式本来就支持
        # 多读 + 单写，前提是每线程用自己的连接。
        self._local = threading.local()
        # 缓存跨线程共享，读写都过这把锁
        self._cache_lock = threading.RLock()
        # 撞锁被丢弃的检索日志条数（遥测可观测性，面板/日志能读到）
        self._search_log_dropped = 0
        self._vec_cache: tuple[np.ndarray, np.ndarray] | None = None
        # 当前活跃的向量模型标识（`local:...` / API 的 model 名）。
        # 非空时 `_vec_matrix()` 只取这个模型算出来的向量——同维度换模型
        # （512→512）不会把两套向量混在一起算（2026-11-29）。
        self.vec_model: str = ""
        self._light_cache: dict[int, tuple] | None = None
        # 缓存世代号：每次失效 +1。建缓存的一方在锁内记下开始时的世代，
        # 发布前再比一次；不一致说明中途有写入，这份快照可能漏掉新行 ⇒ 不发布。
        # 只靠「写后清缓存」不够：写事务提交前清的缓存，会被并发的读者用
        # 提交前的快照重新填满，之后再也不失效（实测 200/200 次写入后立刻检索不到）。
        self._cache_gen: int = 0

        conn = self._get_conn()

        # ---------- 迁移要跑两趟，顺序有讲究 ----------
        # 第一趟（schema 之前）：老库补 visibility。
        #   schema.sql 用 `CREATE TABLE IF NOT EXISTS`，对**已存在**的旧表不生效
        #   ⇒ 老库不会因此多出 visibility 列；但紧接着的
        #   `CREATE INDEX ... ON memory(visibility)` 会立刻报
        #   `no such column: visibility`，整个 executescript 中断，服务起不来。
        #   实测：从旧版库直接换装必踩。
        # 第二趟（schema 之后）：新库补 user_id / scope 等。
        #   schema.sql 的 memory 表**只声明了 visibility**，user_id 与 scope 从来
        #   只靠 ALTER 添加。全新库上第一趟时表还不存在（ALTER 抛异常被吞），
        #   所以必须再跑一次，否则 add() 会报 `table memory has no column named user_id`。
        # 两趟都是幂等的：列已在就跳过。
        self._migrate_multi_user()

        conn.executescript(self._schema_path.read_text(encoding="utf-8"))
        conn.commit()

        # ---------- 第二趟：补 schema.sql 里没声明的列（user_id / scope 等）----------
        self._migrate_multi_user()
    def _migrate_multi_user(self) -> None:
        """幂等地给老库补多用户隔离字段。"""
        def cols(table: str) -> set:
            try:
                return {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            except Exception:
                return set()

        mem_cols = cols("memory")
        if "user_id" not in mem_cols:
            try:
                self.conn.execute("ALTER TABLE memory ADD COLUMN user_id TEXT DEFAULT ''")
            except Exception:
                pass
        if "scope" not in mem_cols:
            try:
                self.conn.execute("ALTER TABLE memory ADD COLUMN scope TEXT DEFAULT 'global'")
            except Exception:
                pass
        # D7：可见性维度。上游只有 private:/group:/global 三档 scope，没有
        # 「私有但到处可搜」这一档；要同时满足「私聊能用 + 个人群能用 + 陌生人不泄漏」
        # 必须加独立维度。旧数据默认 public 等于没隔离 ⇒ 见 D13 的全量重灌。
        if "visibility" not in mem_cols:
            try:
                self.conn.execute("ALTER TABLE memory ADD COLUMN visibility TEXT DEFAULT 'public'")
            except Exception:
                pass

        # 索引：按 scope 查是最热的路径
        for idx, table, col in [
            ("idx_memory_scope", "memory", "scope"),
            ("idx_memory_user", "memory", "user_id"),
        ]:
            try:
                self.conn.execute(f"CREATE INDEX IF NOT EXISTS {idx} ON {table}({col})")
            except Exception:
                pass

        try:
            self.conn.commit()
        except Exception:
            pass

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10.0,
                                   factory=_RetryConnection)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            # 写冲突时等待而不是立刻抛 "database is locked"
            conn.execute("PRAGMA busy_timeout = 10000")
            conn.execute("PRAGMA journal_mode = WAL")
            self._local.conn = conn
        return conn

    def wal_checkpoint(self, truncate: bool = True) -> None:
        """把 WAL 并回主库；``truncate=True`` 再把 WAL 文件清空。

        为什么需要显式收：服务是**常驻长连接**，SQLite 的 auto checkpoint
        （默认 1000 页，约 4 MB）遇到活跃读事务就跳过；而重建索引这种一次写
        几万行的操作（``doc_term`` 25 万行）会让 WAL 一路涨 —— 2026-12-06
        实测主库 25 MB、WAL 18 MB。重建结束后收一次即可。
        """
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)" if truncate else "PRAGMA wal_checkpoint")
        except Exception:
            pass  # checkpoint 失败不影响数据安全，WAL 会在下次自动收

    @property
    def conn(self) -> sqlite3.Connection:
        """当前线程的连接。所有 `self.conn.execute(...)` 都自动走到这里。"""
        return self._get_conn()

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        """数据库健康快照：完整性检查、WAL 大小、行数、schema 版本。"""
        try:
            row = self.conn.execute("PRAGMA integrity_check").fetchone()
            integrity = str(row[0]) if row else "unknown"
        except Exception as exc:
            integrity = f"error: {type(exc).__name__}: {exc}"
        wal = self.path + "-wal"
        try:
            wal_bytes = os.path.getsize(wal) if os.path.exists(wal) else 0
        except OSError:
            wal_bytes = 0
        memories = None
        schema_version = None
        try:
            memories = self.conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        except Exception:
            pass
        try:
            row = self.conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
            schema_version = row[0] if row else None
        except Exception:
            pass
        return {
            "ok": integrity == "ok",
            "integrity": integrity,
            "wal_bytes": wal_bytes,
            "memories": memories,
            "schema_version": schema_version,
        }

    def set_vec_model(self, model: str) -> None:
        """切换活跃向量模型；变了就清缓存（下次检索重建矩阵）。"""
        model = str(model or "").strip()
        if model == self.vec_model:
            return
        self.vec_model = model
        self._invalidate_caches()

    def _invalidate_caches(self) -> None:
        """让所有派生缓存失效。**必须在写入 commit 之后调用**。

        在 commit 之前清缓存等于没清：清掉之后、提交之前，并发的读者会拿
        旧快照把缓存重新填满，写完之后缓存再也没机会失效（实测 200/200 次
        「写入后立刻检索不到」）。`_cache_gen` 是第二道保险——即使时序还是
        被抢在中间，建缓存的一方发现世代变了就丢弃自己那份。
        """
        with self._cache_lock:
            self._cache_gen += 1
            self._vec_cache = None
            self._light_cache = None

    # -- 写入 ---------------------------------------------------------------


    def list_memories(self, tier: str | None = None, q: str = "", limit: int = 100,
                      offset: int = 0, scopes: Sequence[str] | None = None) -> dict:
        """管理用：列出记忆（按时间倒序），带 tier / 关键词 / scope 过滤。

        `scopes`（2026-12-02 加）：只列这些 scope。伙伴小屋兼容层要用它
        精确取 `private:<owner>` 的条目 —— 原来没这个参数，只能列全部再筛，
        而列表接口又不返回 scope，等于筛不了（实测镜像候选恒为 0）。
        """
        sql = ("SELECT id, tier, subject, text, summary, tags, ts, half_life_days,"
               " COALESCE(scope,'global') AS scope, COALESCE(visibility,'public') AS visibility"
               " FROM memory")
        conds = []
        args: list = []
        _scopes = [str(x).strip() for x in (scopes or []) if str(x).strip()]
        if _scopes:
            conds.append("COALESCE(scope,'global') IN (" + ",".join("?" * len(_scopes)) + ")")
            args.extend(_scopes)
        if tier and tier != "all":
            # 支持 "L1,L2" 这种多值 —— 前端「事实」标签要同时看原子事实和画像
            _tiers = [t.strip().upper() for t in str(tier).split(",") if t.strip()]
            if len(_tiers) == 1:
                conds.append("tier = ?")
                args.append(_tiers[0])
            elif _tiers:
                conds.append("tier IN (" + ",".join("?" * len(_tiers)) + ")")
                args.extend(_tiers)
        if q:
            conds.append("(text LIKE ? OR summary LIKE ?)")
            args.extend([f"%{q}%", f"%{q}%"])
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        total = self.conn.execute(
            "SELECT COUNT(*) FROM memory" + ((" WHERE " + " AND ".join(conds)) if conds else ""),
            args,
        ).fetchone()[0]
        sql += " ORDER BY ts DESC LIMIT ? OFFSET ?"
        rows = self.conn.execute(sql, [*args, max(1, min(int(limit), 500)), max(0, int(offset))]).fetchall()
        items = []
        for r in rows:
            try:
                tags = json.loads(r["tags"] or "[]")
            except Exception:
                tags = []
            items.append({
                "id": int(r["id"]),
                # ref 绑内容：条目被 update_text 改过之后，攥着旧 ref 的一方读得到「变了」
                "ref": memory_ref(int(r["id"]), r["text"]),
                "tier": r["tier"],
                "subject": r["subject"],
                "text": r["text"],
                "summary": r["summary"],
                "tags": tags,
                "ts": float(r["ts"] or 0),
                "half_life_days": r["half_life_days"],
                # 2026-12-02：scope/visibility 也要回给调用方 —— 伙伴小屋兼容层
                # 靠 scope 判「这条该不该推」（只推 private:<owner>）
                "scope": r["scope"],
                "visibility": r["visibility"],
            })
        counts = {row["tier"]: int(row["n"]) for row in self.conn.execute(
            "SELECT tier, COUNT(*) AS n FROM memory GROUP BY tier").fetchall()}
        return {"total": int(total), "counts": counts, "items": items}

    def get_memory(self, mem_id: int) -> dict | None:
        """按 id 取一条（供 ref 读原文用）。没有就是 None。"""
        row = self.conn.execute(
            "SELECT id, tier, subject, text, summary, tags, ts, half_life_days FROM memory WHERE id=?",
            (int(mem_id),),
        ).fetchone()
        if row is None:
            return None
        try:
            tags = json.loads(row["tags"] or "[]")
        except Exception:
            tags = []
        return {
            "id": int(row["id"]),
            "ref": memory_ref(int(row["id"]), row["text"]),
            "tier": row["tier"],
            "subject": row["subject"],
            "text": row["text"],
            "summary": row["summary"],
            "tags": tags,
            "ts": float(row["ts"] or 0),
            "half_life_days": row["half_life_days"],
        }

    def add(self, item: MemoryInput) -> int:
        # 幂等：同 tier **且同 scope/可见性** 里已有同义文本（忽略标点/空白）就复用。
        #
        # 为什么必须带 scope（2026-11-29 实测的串档 bug）：原来只比 tier+文本，
        # 于是「全局已有一条 X」之后写「私密的 X」会直接复用那条全局的
        # ⇒ 私人请求拿到公开条；反过来先写私密再写全局，全局请求永远查不到。
        # 去重是「别重复存」，不是「跨可见性合并」——后者是权限提升。
        _norm = _norm_for_dedupe(item.text)
        _vis = item.visibility or default_visibility_for_scope(item.scope)
        _scope = str(item.scope or "global")
        if _norm:
            for _mid, _txt, _sc, _vis_db in self.conn.execute(
                "SELECT id, text, scope, visibility FROM memory"
                " WHERE tier=? AND COALESCE(scope,'global')=? AND COALESCE(visibility,'public')=?",
                (item.tier, _scope, _vis),
            ).fetchall():
                if _norm_for_dedupe(_txt) == _norm:
                    return int(_mid)
        now = time.time()
        ts = float(item.ts if item.ts is not None else now)
        if item.no_decay:
            half = None                     # 永不衰减（_recency 返回 1.0）
        else:
            half = item.half_life_days if item.half_life_days is not None else TIER_HALF_LIFE.get(item.tier, 30.0)
        vec_blob, vec_dim = _pack_vec(item.vec)

        def _write() -> int:
            try:
                cur = self.conn.execute(
                    """
                    INSERT INTO memory
                      (tier, subject, text, summary, source_ids, tags, ts, half_life_days,
                       vec, vec_dim, vec_model, created_at, updated_at, user_id, scope, visibility)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        item.tier,
                        item.subject,
                        item.text,
                        item.summary,
                        json.dumps(list(item.source_ids or []), ensure_ascii=False),
                        json.dumps(list(item.tags or []), ensure_ascii=False),
                        ts,
                        half,
                        vec_blob,
                        vec_dim,
                        item.vec_model,
                        now,
                        now,
                        item.user_id,
                        item.scope,
                        _vis,
                    ),
                )
                mid = int(cur.lastrowid)
                self._index_terms(mid, item.text, item.summary, item.tags)
                self.conn.commit()
                return mid
            except sqlite3.OperationalError:
                # 撞锁时事务还开着，不回滚就重试会写两条
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                raise

        mem_id = _retry_busy(_write)
        # ⚠️ 必须在 commit 之后：提交前清缓存会被并发读者用旧快照填回来，
        # 之后就再也不失效（D17-1，实测 200/200 复现）。
        self._invalidate_caches()

        # ---- 系统来源（唤醒/自我反省）的 user_id 是 0，不该占一个人的位置 ----
        if not self._normalize_user(item.user_id):
            item.user_id = ""
            item.scope = "global"

        return mem_id

    @staticmethod
    def _normalize_user(uid: str) -> str:
        """合法用户号才算「某个人」。其余一律当系统来源（空串 + global）。

        系统注入的提醒常用 user_id=0，之前被原样收下会长出一个假用户。
        真正的用户号至少 5 位数字。
        """
        u = str(uid or "").strip()
        if u.isdigit() and len(u) >= 5:
            return u
        return ""

    def update_vec(self, mem_id: int, vec: Sequence[float], model: str | None = None) -> None:
        blob, dim = _pack_vec(vec)
        self.conn.execute(
            "UPDATE memory SET vec=?, vec_dim=?, vec_model=?, updated_at=? WHERE id=?",
            (blob, dim, model, time.time(), mem_id),
        )
        self.conn.commit()
        self._invalidate_caches()      # commit 之后（D17-1）
    def reindex(self) -> dict:
        """重建全部倒排索引。

        改了分词规则、权重、或者给老库补上 tags 索引之后跑一次。
        只重建派生索引，不动 memory 表里的正文和向量。
        """
        self.conn.execute("DELETE FROM doc_term")
        self.conn.execute("DELETE FROM term_stat")
        self.conn.execute("DELETE FROM doc_len")
        rows = self.conn.execute("SELECT id, text, summary, tags FROM memory").fetchall()
        for r in rows:
            self._index_terms(int(r["id"]), r["text"], r["summary"], json.loads(r["tags"] or "[]"))
        self.conn.commit()
        self._invalidate_caches()      # commit 之后（D17-1）
        terms = self.conn.execute("SELECT COUNT(*) FROM term_stat").fetchone()[0]
        return {"reindexed": len(rows), "terms": terms}

    def forget(self, mem_id: int) -> bool:
        rows = self.conn.execute("SELECT term FROM doc_term WHERE mem_id=?", (mem_id,)).fetchall()
        self.conn.execute("DELETE FROM memory WHERE id=?", (mem_id,))
        self.conn.execute("DELETE FROM doc_term WHERE mem_id=?", (mem_id,))
        self.conn.execute("DELETE FROM doc_len WHERE mem_id=?", (mem_id,))
        for r in rows:  # 递减 df，删到 0 就清掉
            self.conn.execute("UPDATE term_stat SET df = df - 1 WHERE term=?", (r["term"],))
        self.conn.execute("DELETE FROM term_stat WHERE df <= 0")
        self.conn.commit()
        self._invalidate_caches()      # commit 之后（D17-1）
        return True

    def _index_terms(self, mem_id: int, text: str, summary: str | None,
                     tags: Sequence[str] | None = None) -> None:
        # 摘要命中按半权计入，避免摘要词压过原话
        tokens = tokenize(text) + [(t, w * 0.5) for t, w in tokenize(summary or "")]
        # 标签也进倒排。权重 1.5 而不是 0.8：实测「家里谁生病了」对一条
        # tag 含「生病」的记忆只拿到 bm25=0.49，差 0.01 过不了门槛。
        # 换个说法的检索主要靠这些 tag，「宁可让标签重一点」。
        if tags:
            tokens += [(t, w * TAG_WEIGHT) for t, w in tokenize(" ".join(str(x) for x in tags))]
        tf = _tf_map(tokens)
        length = sum(tf.values()) or 1.0
        self.conn.execute("DELETE FROM doc_term WHERE mem_id=?", (mem_id,))
        self.conn.executemany(
            "INSERT OR REPLACE INTO doc_term(mem_id, term, tf) VALUES (?,?,?)",
            [(mem_id, t, w) for t, w in tf.items()],
        )
        self.conn.execute("INSERT OR REPLACE INTO doc_len(mem_id, len) VALUES (?,?)", (mem_id, length))
        for t in tf:
            self.conn.execute(
                "INSERT INTO term_stat(term, df) VALUES (?,1) "
                "ON CONFLICT(term) DO UPDATE SET df = df + 1",
                (t,),
            )

    # -- 检索 ---------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(AVG(dl.len),0) AS avgdl FROM memory m "
            "LEFT JOIN doc_len dl ON dl.mem_id = m.id"
        ).fetchone()
        return {
            "memories": row["n"],
            "avg_doc_len": round(row["avgdl"], 2),
            "terms": self.conn.execute("SELECT COUNT(*) c FROM term_stat").fetchone()["c"],
            "with_vectors": self.conn.execute("SELECT COUNT(*) c FROM memory WHERE vec IS NOT NULL").fetchone()["c"],
        }

    def bm25_scores(self, query: str, *, drop_single: bool | None = None) -> dict[int, float]:
        """BM25 打分。

        `drop_single`（§5.3 定案五）：
          - `None`（默认）= **按查询长度自适应**，见 `should_drop_single()`
          - `True` / `False` = 强制（测试与排障用）
        """
        if drop_single is None:
            drop_single = should_drop_single(query)
        tf_q = _tf_map(tokenize(query, drop_single=drop_single))
        if not tf_q:
            return {}
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(AVG(len),0) AS avgdl FROM doc_len"
        ).fetchone()
        n_docs, avgdl = row["n"], row["avgdl"] or 1.0
        if n_docs == 0:
            return {}

        terms = list(tf_q)
        placeholders = ",".join("?" * len(terms))

        # 高频词过滤：中文 bigram 会产生大量公共前缀（「话题」「她说」这种
        # 前缀几乎出现在每条记忆里），它们的 idf 趋近 0，对排序没有贡献，
        # 却要扫描全部命中文档。实测 1.8 万条时，一个 df=18000 的词就能
        # 让一次查询从 20ms 涨到 180ms。
        # 阈值取 30% 文档数，并给一个下限保护小库（10 条以下不过滤）。
        max_df = max(10, int(n_docs * 0.3))
        df_rows = self.conn.execute(
            f"SELECT term, df FROM term_stat WHERE term IN ({placeholders}) AND df <= ?",
            (*terms, max_df),
        ).fetchall()
        df = {r["term"]: r["df"] for r in df_rows}
        if not df:
            return {}
        kept_terms = list(df)
        kept_placeholders = ",".join("?" * len(kept_terms))

        hits = self.conn.execute(
            f"""SELECT dt.mem_id, dt.term, dt.tf, dl.len
                FROM doc_term dt JOIN doc_len dl ON dl.mem_id = dt.mem_id
                WHERE dt.term IN ({kept_placeholders})""",
            kept_terms,
        ).fetchall()

        scores: dict[int, float] = {}
        for h in hits:
            term = h["term"]
            d = df.get(term, 0)
            if d <= 0:
                continue
            idf = math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))
            tf = h["tf"]
            dl = h["len"] or 1.0
            denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl)
            if denom <= 0:
                continue
            contrib = idf * (tf * (BM25_K1 + 1)) / denom
            scores[h["mem_id"]] = scores.get(h["mem_id"], 0.0) + contrib * tf_q.get(term, 1.0)
        return scores

    def _vec_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """常驻内存的 (ids, 单位化矩阵)。写操作会让缓存失效。

        换过 embedding 模型时库里会混着不同维度：只把出现次数最多的那一维
        建成矩阵，其它维度的旧向量跳过——比每轮查询都因为一条脏数据报错好。

        ⚠️ 世代号双检（D17-1，同 `_light_rows`）：建矩阵期间有写入就丢弃重建，
        否则会发布一份漏掉新向量的矩阵，而且它不会被任何后续写入清掉。
        """
        if np is None:
            return None       # 无 numpy：调用方走 _vec_search_py
        if self._vec_cache is not None:
            return self._vec_cache
        with self._cache_lock:
            if self._vec_cache is not None:      # 双检：别的线程可能刚建好
                return self._vec_cache
            gen = self._cache_gen
            # 同一个模型只认同一个模型的向量：换模型后旧向量自动退出计算，
            # 由 /reembed 补齐（不再靠「维度众数」静默挑一套，见 2026-11-29 交接）
            if self.vec_model:
                rows = self.conn.execute(
                    "SELECT id, vec, vec_dim FROM memory WHERE vec IS NOT NULL AND vec_dim > 0"
                    " AND vec_model = ?", (self.vec_model,)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT id, vec, vec_dim FROM memory WHERE vec IS NOT NULL AND vec_dim > 0"
                ).fetchall()
            empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
            if not rows:
                if gen == self._cache_gen:
                    self._vec_cache = empty
                return empty
            dims = np.fromiter((int(r["vec_dim"]) for r in rows), dtype=np.int64, count=len(rows))
            uniq, counts = np.unique(dims, return_counts=True)
            main_dim = int(uniq[counts.argmax()])
            picked = [(int(r["id"]), r["vec"]) for r, d in zip(rows, dims) if int(d) == main_dim]
            if not picked:
                if gen == self._cache_gen:
                    self._vec_cache = empty
                return empty
            ids = np.fromiter((p[0] for p in picked), dtype=np.int64, count=len(picked))
            mat = np.frombuffer(b"".join(p[1] for p in picked), dtype="<f4").reshape(len(picked), main_dim)
            norms = np.linalg.norm(mat, axis=1)
            norms[norms == 0] = 1.0
            mat = mat / norms[:, None]
            built = (ids, mat)
            if gen == self._cache_gen:
                self._vec_cache = built
            return built

    def vec_search(self, query_vec: Sequence[float], candidate_ids: set[int] | None = None) -> dict[int, float]:
        if np is None:
            return self._vec_search_py(query_vec)
        built = self._vec_matrix()
        if built is None:
            return {}
        ids, mat = built
        if ids.size == 0:
            return {}
        q = np.asarray(query_vec, dtype=np.float32)
        if q.size != mat.shape[1]:
            return {}
        qn = float(np.linalg.norm(q)) or 1.0
        sims = mat @ (q / qn)
        return dict(zip(ids.tolist(), sims.tolist()))

    def _vec_search_py(self, query_vec: Sequence[float]) -> dict[int, float]:
        """纯 Python 余弦（没装 numpy 时用）。284 条实测 4.37ms，够用。

        口径必须与 numpy 路径一致：单位化后点积，返回 [-1,1]。
        """
        q = [float(x) for x in query_vec]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        if self.vec_model:
            rows = self.conn.execute(
                "SELECT id, vec FROM memory WHERE vec IS NOT NULL AND vec_model = ?",
                (self.vec_model,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, vec FROM memory WHERE vec IS NOT NULL").fetchall()
        out: dict[int, float] = {}
        for row in rows:
            v = _unpack_vec(row["vec"])
            if len(v) != len(q):
                continue
            dot = 0.0
            for a, b in zip(v, q):
                dot += a * b
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            out[int(row["id"])] = dot / (vn * qn)
        return out

    def _light_rows(self) -> dict[int, tuple]:
        """id → (ts, half_life_days, tier, subject, scope, visibility)。

        算分只需要这几列；把 text/summary/tags 留到最后取，避免对几千个
        候选读大字段。实测这一步省下约 500ms。

        ⚠️ 世代号双检（D17-1）：读数据前记下 `_cache_gen`，发布前在锁内再比一次。
        中途有写入 ⇒ 这份快照可能缺新行 ⇒ 丢掉重建，绝不发布陈旧结果。
        只靠「写后清缓存」在并发下会漏：写事务提交前清的缓存被读者用旧快照填回。
        """
        with self._cache_lock:
            cached = self._light_cache
        if cached is not None:
            return cached
        with self._cache_lock:
            if self._light_cache is not None:     # 双检：别的线程可能刚建好
                return self._light_cache
            gen = self._cache_gen
            rows = self.conn.execute(
                "SELECT id, ts, half_life_days, tier, subject, scope, visibility FROM memory"
            ).fetchall()
            built = {
                int(r["id"]): (float(r["ts"]), r["half_life_days"], r["tier"], r["subject"],
                               (r["scope"] or "global"), (r["visibility"] or "public"))
                for r in rows
            }
            if gen == self._cache_gen:
                self._light_cache = built
            return built

    def search(
        self,
        query: str,
        query_vec: Sequence[float] | None = None,
        top_k: int = 6,
        tiers: Sequence[str] | None = None,
        subject: str | None = None,
        min_fused: float = MIN_FUSED,
        focus: str | None = None,
        now: float | None = None,
        log: bool = True,
        scopes: Sequence[str] | None = None,
        requester: str = "",
        only_ids: set[int] | None = None,
        ignore_visibility: bool = False,
    ) -> list[Hit]:
        now = float(now if now is not None else time.time())

        # §5.3 定案五：recency 权重按查询类型动态化（事实型几乎不看时间，
        # 事件型时间很关键）。判据是关键词表，零成本。
        kind = query_kind(query)
        w_recency = recency_weight(kind)

        bm25 = self.bm25_scores(query)
        if focus and focus.strip() and focus.strip() != query.strip():
            for mid, s in self.bm25_scores(focus).items():
                bm25[mid] = bm25.get(mid, 0.0) + s * FOCUS_BOOST

        vec = self.vec_search(query_vec) if query_vec is not None else {}

        candidates = set(bm25) | set(vec)
        if only_ids is not None:
            candidates &= only_ids
        if not candidates:
            if log:
                self._log_search(query, 0, None, None, None, "no_match")
            return []

        # ---- 第一阶段：只用轻量列算分 ----
        # 实测对 1.8 万条候选读 text/summary/tags 要 500ms+，而算分只需要
        # ts / half_life / tier / subject。所以先算分排序，再对入选者取完整行。
        light = self._light_rows()
        tier_set = set(tiers) if tiers else None
        bm25_max = max(bm25.values(), default=0.0)

        scored: list[tuple[float, int, float, float, float]] = []
        for mid in candidates:
            meta = light.get(mid)
            if meta is None:
                continue
            ts, half, tier, subj, sc = meta[0], meta[1], meta[2], meta[3], (meta[4] if len(meta) > 4 else "global")
            if tier_set is not None:
                if tier not in tier_set:
                    continue
            elif tier == "L4":
                # L4 是人格/关系设定块，不参与检索
                continue
            if subject and subj != subject:
                continue
            if scopes and sc not in scopes:
                continue
            vis = meta[5] if len(meta) > 5 else "public"
            if not ignore_visibility and not visible_to(vis, requester, sc):
                continue
            b_raw = bm25.get(mid, 0.0)
            v_raw = max(0.0, vec.get(mid, 0.0))
            rec = _recency(ts, half, now)
            # 饱和映射而不是「除以本批最大值」：后者会让只有一个候选的弱命中
            # 变成满分（实测「量子纠缠」曾以 0.709 命中无关记忆）。
            fused = W_BM25 * _norm_bm25(b_raw) + W_VEC * v_raw + w_recency * rec
            # 第 7 项 tier 只给 _tier_tiebreak 用（同分时结论优先），不参与算分
            scored.append((fused, mid, b_raw, v_raw, rec, tier))

        if not scored:
            if log:
                self._log_search(query, 0, None, None, None, "no_match")
            return []

        # ⚠️ 这里不再原地 sort：排序统一在下面 `_tier_tiebreak()` 里做，
        # 它会先按分数排、再在「分差 ≤ TIER_TIE_EPS」的桶内把结论提前。
        # 两处都排会互相覆盖，且诚实出口的 `max(s[3])` 不依赖顺序。

        # ---- 诚实出口 ----
        # 没有「有意义的」关键词命中时，向量必须自己达到高余弦才够格：
        # 实测这个 embedding 在无关内容上也能给到 0.65，低门槛等于放任她记错。
        if bm25_max < MIN_BM25_ABS:
            best_cos = max((s[3] for s in scored), default=0.0)
            if best_cos < VEC_ONLY_MIN_COS:
                if log:
                    # 根本没算向量（embedding 关闭或没给 query_vec）时，记 no_match 更准确
                    outcome = "vec_only_rejected" if vec else "no_match"
                    self._log_search(query, 0, None, None,
                                     round(best_cos, 4) if vec else None, outcome)
                return []

        # ---- 准入 vs 排序 ----
        # 准入看「有没有真证据」：明确的关键词命中，或者足够高的余弦。
        # 衰减只负责排序，不能把一条半年前的关键事实压到检索不出来。
        admitted = [
            s for s in scored
            if s[2] >= MIN_BM25_ABS or (s[3] >= VEC_ONLY_MIN_COS and s[0] >= min_fused)
        ]
        kept_pairs = _tier_tiebreak(admitted)[:top_k]
        if not kept_pairs:
            if log:
                self._log_search(query, 0, None, None, None, "no_match")
            return []

        # ---- 第二阶段：只对入选者取完整行 ----
        rows = self._load_rows({s[1] for s in kept_pairs}, tiers, subject, scopes)
        by_id = {int(r["id"]): r for r in rows}
        kept: list[Hit] = []
        for fused, mid, b_raw, v_raw, rec, _tier in kept_pairs:
            r = by_id.get(mid)
            if r is None:
                continue
            kept.append(Hit(
                id=mid,
                tier=r["tier"],
                subject=r["subject"],
                text=r["text"],
                summary=r["summary"],
                ts=r["ts"],
                score=fused,
                bm25=b_raw,
                vec=v_raw,
                recency=rec,
                tags=json.loads(r["tags"] or "[]"),
            ))

        if not kept and log:
            self._log_search(query, 0, None, None, None, "no_match")
        elif log:
            top = kept[0]
            self._log_search(query, len(kept), round(top.score, 4), round(top.bm25, 4),
                             round(top.vec, 4), "ok")
        return kept
    def export_records(self) -> list[dict]:
        out: list[dict] = []
        for r in self.conn.execute("SELECT * FROM memory ORDER BY id"):
            out.append({
                "type": "memory",
                "id": int(r["id"]),
                "tier": r["tier"],
                "subject": r["subject"],
                "text": r["text"],
                "summary": r["summary"],
                "source_ids": json.loads(r["source_ids"] or "[]"),
                "tags": json.loads(r["tags"] or "[]"),
                "ts": r["ts"],
                "half_life_days": r["half_life_days"],
                "vec_b64": base64.b64encode(r["vec"]).decode("ascii") if r["vec"] else None,
                "vec_dim": r["vec_dim"],
                "vec_model": r["vec_model"],
                # D17-2：这三个字段原来没导出 ⇒ 私密条搬过去变成公开条。
                # 缺了就等于「在另一台机器上悄悄放宽可见性」，比丢内容更危险。
                "scope": r["scope"] or "global",
                "visibility": r["visibility"] or "public",
                "user_id": r["user_id"] or "",
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            })
        return out

    def export_manifest(self) -> dict:
        """导出时附带的清单：条数 + 内容指纹，用来在另一台机器上核对。"""
        fp = self.fingerprint()
        return {
            "type": "manifest",
            "format": "memo-mcp-jsonl",
            "version": self.EXPORT_VERSION,
            "exported_at": time.time(),
            "count": fp["count"],
            "with_vectors": fp["with_vectors"],
            "content_sha256": fp["sha256"],
            "schema_version": self.conn.execute(
                "SELECT v FROM meta WHERE k='schema_version'"
            ).fetchone()[0],
        }

    def fingerprint(self) -> dict:
        """内容指纹：不含 id、不含时间戳的创建时间，只对有意义的字段算。

        转移前后指纹一致 = 记忆内容一字未变（id 在 merge 模式下会重排，
        所以不能进指纹）。
        """
        rows = self.conn.execute(
            "SELECT tier, subject, text, ts, vec_dim, summary, scope, visibility, user_id "
            "FROM memory ORDER BY tier, subject, text, ts"
        ).fetchall()
        h = hashlib.sha256()
        with_vec = 0
        for r in rows:
            # D17-2：scope/visibility/user_id 也算「内容」。不算的话，导出时
            # 悄悄丢掉可见性、导入后整库放宽成 public，清单校验依然报 ok
            # ——那正是这条 bug 当初没被发现的原因。
            h.update(
                f"{r['tier']}|{r['subject']}|{r['text']}|{float(r['ts']):.3f}"
                f"|{r['vec_dim']}|{r['summary'] or ''}"
                f"|{r['scope'] or 'global'}|{r['visibility'] or 'public'}|{r['user_id'] or ''}\n"
                .encode("utf-8")
            )
            if (r["vec_dim"] or 0) > 0:
                with_vec += 1
        return {"count": len(rows), "with_vectors": with_vec, "sha256": h.hexdigest()}

    def import_records(self, records: Iterable[dict], mode: str = "merge") -> dict:
        """导入导出记录。

        mode="replace"：清空后导入，保留原 id（整库搬家）
        mode="merge"  ：追加，分配新 id（合并另一台机器的记忆）
        """
        if mode not in {"replace", "merge"}:
            raise ValueError("mode must be 'replace' or 'merge'")

        if mode == "replace":
            self.conn.execute("DELETE FROM memory")
            self.conn.execute("DELETE FROM doc_term")
            self.conn.execute("DELETE FROM term_stat")
            self.conn.execute("DELETE FROM doc_len")
            self.conn.commit()
            self._invalidate_caches()

        imported = skipped = 0
        bad_vectors = 0        # 解不开 / 长度不对 / 含 NaN 的向量，已丢弃
        foreign_vectors = 0    # 向量属于别的模型，导入后本机用不上（等 /reembed）
        active_model = self.vec_model or ""
        now = time.time()
        for rec in records:
            if not isinstance(rec, dict):
                skipped += 1
                continue
            if rec.get("type") not in (None, "memory"):
                continue  # manifest 之类的元信息行，跳过
            text = str(rec.get("text") or "").strip()
            if not text:
                skipped += 1
                continue

            # ---- 向量：D17-4 --------------------------------------------------
            # BM25 倒排不导出、导入时按正文重建 ⇒ 导入后必然自洽。
            # 向量却是原样拷过来的，于是同一份「派生数据」两套行为：
            # 倒排永远准，向量可能截断、维度不符、甚至来自另一个模型，
            # 而且原来全部静默收下（`base64.b64decode` 默认连非法字符都忽略，
            # `len(raw)//4` 又会把半截数据静默截成一个「看起来合法」的维度）。
            # 现在一律校验，坏的丢掉并计数，绝不让脏向量进库。
            vec_blob, vec_dim = None, 0
            declared_model = str(rec.get("vec_model") or "") or None
            b64 = rec.get("vec_b64")
            if b64:
                raw = b""
                try:
                    raw = base64.b64decode(b64, validate=True)
                except Exception:  # noqa: BLE001 - 坏 base64 不算意外，是数据坏了
                    raw = b""
                declared_dim = rec.get("vec_dim")
                if not raw or len(raw) % 4 != 0:
                    bad_vectors += 1
                elif declared_dim is not None and int(declared_dim) != len(raw) // 4:
                    # 记录的维度和实际字节数对不上 ⇒ 文件在传输中被改过/截断
                    bad_vectors += 1
                else:
                    dim = len(raw) // 4
                    if np is None:
                        vals = _unpack_vec(raw)
                        finite = dim > 0 and all(math.isfinite(x) for x in vals)
                    else:
                        arr = np.frombuffer(raw, dtype="<f4")
                        finite = dim > 0 and bool(np.isfinite(arr).all())
                    if not finite:
                        bad_vectors += 1
                    else:
                        vec_blob, vec_dim = raw, dim
                        if active_model and declared_model and declared_model != active_model:
                            foreign_vectors += 1

            tags = rec.get("tags") or []
            source_ids = rec.get("source_ids") or []
            ts = float(rec.get("ts") or now)
            half = rec.get("half_life_days")
            half = float(half) if half is not None else None

            # D17-2：可见性三件套。v1 文件没有这些键 ⇒ 按 global + public 处理，
            # 与旧版导入行为一致（旧版本来就只有这两个值，不假装能还原）。
            scope = str(rec.get("scope") or "global")
            visibility = str(rec.get("visibility") or "") or default_visibility_for_scope(scope)
            user_id = str(rec.get("user_id") or "")

            explicit_id = int(rec["id"]) if (mode == "replace" and rec.get("id")) else None
            cols = ("tier, subject, text, summary, source_ids, tags, ts, half_life_days, "
                    "vec, vec_dim, vec_model, created_at, updated_at, user_id, scope, visibility")
            vals = (
                str(rec.get("tier") or "L1"),
                str(rec.get("subject") or "self"),
                text,
                rec.get("summary"),
                json.dumps(list(source_ids), ensure_ascii=False),
                json.dumps(list(tags), ensure_ascii=False),
                ts,
                half,
                vec_blob,
                vec_dim,
                rec.get("vec_model"),
                float(rec.get("created_at") or now),
                float(rec.get("updated_at") or now),
                user_id,
                scope,
                visibility,
            )
            if explicit_id is not None:
                cur = self.conn.execute(
                    f"INSERT OR REPLACE INTO memory(id, {cols}) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (explicit_id, *vals),
                )
                mem_id = explicit_id
            else:
                cur = self.conn.execute(
                    f"INSERT INTO memory({cols}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", vals
                )
                mem_id = int(cur.lastrowid)

            self._index_terms(mem_id, text, rec.get("summary"), tags)
            imported += 1

        self.conn.commit()
        self._invalidate_caches()
        return {
            "imported": imported,
            "skipped": skipped,
            "bad_vectors": bad_vectors,
            "foreign_vectors": foreign_vectors,
            "mode": mode,
            **self.fingerprint(),
        }


    def candidates(self, query: str, top_k: int = 5, subject: str | None = None) -> list[Hit]:
        """宽松召回，只给「判定器」用，不用于回答。

        和 search() 的区别：**不过诚实出口、不设准入阈值**。
        判定「这条新事实该 ADD 还是 UPDATE」时，宁可多看几条不相关的，
        也不能漏掉相关的——漏掉就会错误地 ADD，把矛盾记忆留在库里。

        ⚠️ 所以这里**不去单字**（`drop_single=False`，2026-12-02 实测踩到）：
        新事实「她养了一只猫叫豆豆」有 7 个 bigram，按自适应规则会丢单字；
        而旧记忆「她讨厌猫。」只有单字「猫」能匹配 ⇒ 丢了就找不到邻居，
        判定器直接给 ADD，矛盾的旧记忆留在库里（test_gating 的 DELETE 用例因此挂掉）。
        宽松召回宁可多看，不能漏。
        """
        bm25 = self.bm25_scores(query, drop_single=False)
        if not bm25:
            return []
        light = self._light_rows()
        scored: list[tuple[float, int]] = []
        for mid, b in bm25.items():
            meta = light.get(mid)
            if meta is None:
                continue
            ts, half, tier, subj = meta[0], meta[1], meta[2], meta[3]
            if tier == "L4":
                continue
            # L0 是「原话层」，每轮先于抽取入库存的就是这一轮的原话。它若参与候选，
            # 判定器会拿「新事实」和「同一句话的原文」比，结论永远是 NONE（实测：
            # '用 Anki 背单词' 被判 NONE，理由是「已有记忆 336 已包含该信息」——
            # 336 就是刚存的那条原话）。抽取要对比的是**已经沉淀过的结构记忆**
            # （L1/L2/L3），不是原话。
            if tier == "L0":
                continue
            if subject and subj != subject:
                continue
            scored.append((b, mid))
        if not scored:
            return []
        scored.sort(reverse=True)
        ids = {mid for _, mid in scored[:top_k]}
        rows = {int(r["id"]): r for r in self.conn.execute(
            f"SELECT * FROM memory WHERE id IN ({','.join('?' * len(ids))})", tuple(ids)
        ).fetchall()}
        out: list[Hit] = []
        for b, mid in scored[:top_k]:
            r = rows.get(mid)
            if r is None:
                continue
            out.append(Hit(
                id=mid, tier=r["tier"], subject=r["subject"], text=r["text"],
                summary=r["summary"], ts=r["ts"], score=b, bm25=b, vec=0.0,
                recency=_recency(r["ts"], r["half_life_days"], time.time()),
                tags=json.loads(r["tags"] or "[]"),
            ))
        return out

    def _load_rows(self, ids: set[int], tiers: Sequence[str] | None, subject: str | None,
                   scopes: Sequence[str] | None = None):
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        sql = f"SELECT * FROM memory WHERE id IN ({placeholders})"
        params: list[Any] = list(ids)
        if tiers:
            sql += f" AND tier IN ({','.join('?' * len(tiers))})"
            params.extend(tiers)
        else:
            # L4 是人格/关系设定块，放进检索会重复注入。
            sql += " AND tier != 'L4'"
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if scopes:
            sql += f" AND COALESCE(scope,'global') IN ({','.join('?' * len(scopes))})"
            params.extend(scopes)
        return self.conn.execute(sql, params).fetchall()

    def _log_search(self, query: str, hits: int, top: float | None, bm: float | None,
                    vec: float | None, outcome: str) -> None:
        # 检索日志是**遥测**：写不进去只丢这一条，绝不能让检索本身失败。
        # 实测（2026-11-29）并发写 + WAL checkpoint 时会拿到 SQLITE_BUSY，
        # 原来它会一路冒泡成 500 —— 一个日志写入换掉整次检索，不划算。
        try:
            self.conn.execute(
                "INSERT INTO search_log(ts, query, hits, top_score, top_bm25, top_vec, outcome) "
                "VALUES (?,?,?,?,?,?,?)",
                (time.time(), query[:500], hits, top, bm, vec, outcome),
            )
            self.conn.commit()
        except sqlite3.OperationalError as exc:
            if not _is_busy_error(exc):
                raise
            try:
                self.conn.rollback()
            except Exception:
                pass
            self._search_log_dropped += 1
            if self._search_log_dropped == 1:
                print(
                    f"[cmem] search_log 写入撞锁，已丢弃该条（{exc}）；只影响调阈值用的日志",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

# SQLITE_BUSY 的两种文案（"database is locked" / "database table is locked"）。
# 2026-11-29 实测：`test_cache_race` 的并发用例偶尔崩在 `_log_search` 和 `add()` 上
# —— `ThreadingHTTPServer` 每个请求线程各有一条连接，WAL checkpoint 与写语句交错时
# 撞锁。生产 QPS 低，撞的概率小，但撞上就是**检索 500**。
_BUSY_MARKERS = ("database is locked", "database table is locked")


class _RetryConnection(sqlite3.Connection):
    """撞锁自动重试的连接：execute/executemany 走 _retry_busy。

    只在 database is locked / table is locked 时重试（最多 3 次）；
    其它 OperationalError 原样抛。tests/test_memory_core.py 有并发压力用例。
    """

    def execute(self, sql, parameters=()):
        return _retry_busy(lambda: sqlite3.Connection.execute(self, sql, parameters))

    def executemany(self, sql, parameters):
        return _retry_busy(lambda: sqlite3.Connection.executemany(self, sql, parameters))


def _is_busy_error(exc: BaseException) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and any(
        m in str(exc) for m in _BUSY_MARKERS
    )


def _retry_busy(fn, attempts: int = 4, delays=(0.05, 0.15, 0.4)):
    """只在**撞锁**时重试，其余 OperationalError 原样抛（那是真 bug）。

    调用方负责在重试前回滚半截事务——否则重放会重复插入。
    """
    last = None
    for i in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_busy_error(exc):
                raise
            last = exc
            if i + 1 >= attempts:
                break
            time.sleep(delays[min(i, len(delays) - 1)])
    raise last  # type: ignore[misc]


def _pack_vec_py(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def _unpack_vec(blob: bytes) -> list[float]:
    """bytes → float 列表（无 numpy 时的纯 Python 路径）。

    长度不是 4 的倍数时返回 []（坏数据直接跳过，⛔ 不猜）。
    """
    if not blob or len(blob) % 4 != 0:
        return []
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _pack_vec(vec: Sequence[float] | None) -> tuple[bytes | None, int]:
    if not vec:
        return None, 0
    if np is None:
        arr = [float(x) for x in vec]
        return _pack_vec_py(arr), len(arr)
    packed = np.asarray(vec, dtype="<f4")
    return packed.tobytes(), int(packed.size)


def _tier_tiebreak(scored: list) -> list:
    """分差极小时让 L1（结论）排在 L3（叙事）前面。**不改分数，只调顺序**。

    为什么不是乘系数（T2，2026-12-06 实测推翻原方案）：
    原计划是 L3 乘 0.6。实测 10 条评测集，top5 从 **9/10 掉到 5/10** ——
    「memoScopes 失效」「post-execute 工具后召回」「召回重复注入」三条答案明确
    在 L3 的查询，真实答案全被无关 L1 挤出去了。根因是 BM25 饱和压缩后
    真实命中与噪声只差约 0.125 分（0.528 vs 0.403），乘 0.6 砍掉 0.21 分，
    远超差距 ⇒ 乘系数是**负优化**。

    而「L3 召回占比 87%」这个现象的真实原因是**语料结构**，不是层级偏好：
    一个大日志文件就有 184 节、另一个 79 节
    （log 390 + history 168 + journal 15 = 573 节，对 L1 的 226 节），
    大日志文件的节数优势让它们更容易撞上任何查询。这是「叙事按日期不断追加」
    的正常产物，压层级治不了它。

    ⇒ 只做 tie-break：分数差在 `TIER_TIE_EPS` 内视为「差不多好」，
      这时结论优先。实测对 top1/top5 **零损伤**，同时把 L1 的名次往前挪
      （插件换装 17→13、测试失败 9→6、sessionTypes 4→3）。

    ⚠️ eps 不能大：实测 >0.03 就开始误伤 top1（6/10 → 4/10）。
    ⚠️ 保持稳定排序：分桶内先按 tier，再按分数，同 tier 内不改相对顺序。
    """
    if not scored:
        return scored
    ordered = sorted(scored, key=lambda s: s[0], reverse=True)
    out: list = []
    bucket: list = []
    anchor = None
    for item in ordered:
        if anchor is None or abs(anchor - item[0]) <= TIER_TIE_EPS:
            if anchor is None:
                anchor = item[0]
            bucket.append(item)
            continue
        # 桶结束：L1/L2 优先，同层按分数
        bucket.sort(key=lambda s: (0 if s[5] in ("L1", "L2") else 1, -s[0]))
        out.extend(bucket)
        bucket = [item]
        anchor = item[0]
    if bucket:
        bucket.sort(key=lambda s: (0 if s[5] in ("L1", "L2") else 1, -s[0]))
        out.extend(bucket)
    return out


def _norm_bm25(score: float) -> float:
    """BM25 绝对分 → [0,1)。饱和映射。

    不能用「除以本批最大值」：只有一个弱候选时它会变成满分。实测中
    「量子纠缠退相干」曾以 0.709 命中一条完全不相关的记忆，就是这个原因。
    """
    if score <= 0:
        return 0.0
    return score / (score + BM25_SATURATION)


def should_drop_single(query: str, *, min_bigrams: int = 2) -> bool:
    """查询侧要不要丢单字 —— 看**去掉单字之后还剩几个 bigram**。

    ⚠️ **不能一刀切**（2026-12-02 实测踩到）：
      · 「今天天气怎么样」：单字「天」在 288 条里命中 42 条，靠它把无关记忆
        全顶上来 ⇒ 该丢。丢完还剩 今天/天气/怎么 等 6 个 bigram，够用。
      · 「牙医」：丢完只剩 1 个 bigram（牙医），BM25 从 0.525 掉到 0.288，
        过不了 MIN_BM25_ABS=0.5 ⇒ 本来该命中的反而查不到。
        （test_memory_ref / test_gating 实测因此挂掉）

    所以判据不是「查询多长」，而是「丢了之后还剩多少检索能力」：
    至少留 `min_bigrams` 个不同的中文 bigram 才丢。留不够就不丢。
    """
    q = str(query or "").strip()
    if not q:
        return False
    bigrams = {t for t, _w in tokenize(q, drop_single=True) if len(t) >= 2}
    return len(bigrams) >= min_bigrams


def query_kind(query: str) -> str:
    """判断查询类型：`event` / `fact` / `default`。

    判据是纯关键词表（`_EVENT_CUES` / `_FACT_CUES`），不做模型判断 ——
    这个函数每次检索都跑，必须零成本。判断错只是排序略有偏差，
    不影响「能不能命中」，所以不值得上更重的手段。
    """
    q = str(query or "").strip()
    if not q:
        return "default"
    # 事件型优先：问「上次那事」时，即使里面也有「怎么」也该看时间
    for cue in _EVENT_CUES:
        if cue in q:
            return "event"
    for cue in _FACT_CUES:
        if cue in q:
            return "fact"
    return "default"


def recency_weight(kind: str) -> float:
    return {
        "event": W_RECENCY_EVENT,
        "fact": W_RECENCY_FACT,
    }.get(kind, W_RECENCY_DEFAULT)


def _recency(ts: float, half_life_days: float | None, now: float) -> float:
    if half_life_days is None or half_life_days <= 0:
        return 1.0
    age_days = max(0.0, (now - float(ts)) / 86400.0)
    return float(2.0 ** (-age_days / half_life_days))


def cos_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if np is None:
        va = [float(x) for x in a]
        vb = [float(x) for x in b]
        na = math.sqrt(sum(x * x for x in va)) or 1.0
        nb = math.sqrt(sum(x * x for x in vb)) or 1.0
        return sum(x * y for x, y in zip(va, vb)) / (na * nb)
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = (float(np.linalg.norm(va)) or 1.0) * (float(np.linalg.norm(vb)) or 1.0)
    return float(np.dot(va, vb) / denom)


# ============================================================================
# Markdown 工程记忆检索（从 CLI 移植，见 D11 混合排序）
#
# 设计要点（与 CLI 版一致，勿分别改动）：
# - 无索引：每次遍历扫描根做子串匹配。中文两字词（「卡死」）必须能命中，
#   而 FTS5 的 trigram 要求 ≥3 字符、unicode61 对中文分词不利。
# - 路径推断 scope/kind；只有 description 需要写在 front matter 里。
# - history 正则必须兼容无编号（仓库里真实存在 HotspotService.history.md）。
# ============================================================================

# D18（2026-11-29）：journal **不进注入目录**。按设备分文件后文件数按
# 「设备数 × 月份数」增长，8 个月 24 个文件就会把 max_bytes=1500 的目录撑满，
# 被 DROPPED 的正好是 01-identity 这些主题文件（实测，而且不报错）。
# 语义上也更对：journal 是按时间线的叙事，目录里每个都是「（无摘要）」。
MD_CATALOG_KINDS = frozenset({"status", "prose", "index"})

# 顺序要紧：history 必须排在 status 之前，否则 HotspotService.history.md 会落到 status
_MD_REPO_RULES: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r"^memory/repos/(.+?)\.history(-\d+-.*)?\.md$"), "repo", "history"),
    (re.compile(r"^memory/repos/(.+?)\.log\.md$"), "repo", "log"),
    (re.compile(r"^memory/repos/(.+?)\.md$"), "repo", "status"),
    (re.compile(r"^memory/global/global\.log\.md$"), "global", "log"),
    (re.compile(r"^memory/global/project_memory\.md$"), "global", "status"),
    # M9（2026-11-29）：rules/ 独立成 rule scope，不再混进 global。
    # ⚠️ 召回侧必须同时把 "rule" 带上（plugins 的 recallMarkdown / catalog 默认集）。
    (re.compile(r"^rules/.*\.md$"), "rule", "rule"),
    # 私人记忆仓的三条在 md_classify 里按运行时探测的目录名判（见下）
]

_MD_HEADING = re.compile(r"^#{1,6}\s")
# 日志小节日期有三种真实写法：开头 / 括号内 / 区间，只认开头会漏
_MD_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def resolve_user(identity: str) -> str:
    """入口标识 → 用户名（D7 别名映射）。

    `resolve_user("<QQ 号>")` → `"<用户名>"`（若 aliases 里有映射）。
    ⚠️ 必须发生在 visible_to 之前：库里存 private:<用户名>，requester 若是裸号码
    且没映射，主人自己会被判成陌生人。
    """
    key = str(identity or "").strip()
    if not key:
        return ""
    doc = _read_owner_doc()
    aliases = doc.get("aliases") or {}
    if not isinstance(aliases, dict):
        return key
    for candidate in (key, f"qq:{key}"):
        mapped = str(aliases.get(candidate) or "").strip()
        if mapped:
            return mapped
    return key


def resolve_scope(candidate: str) -> str:
    """统一归类（N0）：给定候选 scope，返回它的组名；不在任何组就原样返回。

    与插件侧 `resolveScope()` 同一套语义、同一份 `groups` 配置。
    库里只存组名 ⇒ 读侧的精确匹配永远正确，不需要展开逻辑。
    """
    value = str(candidate or "").strip()
    if not value:
        return ""
    # 前缀校验（2026-11-28）：只有 `repo:` 开头或裸仓名才进组匹配，
    # 否则 groups 里误填的 `private:<用户名>` 会把私人条改写成 `repo:<组名>`。
    if ":" in value and not value.startswith("repo:"):
        return value
    groups = _read_owner_doc().get("groups") or {}
    if not isinstance(groups, dict):
        return value
    for name, members in groups.items():
        if not isinstance(members, list):
            continue
        normalized = [str(m).strip() for m in members]
        if value in normalized:
            return f"repo:{name}"
        if value.startswith("repo:"):
            bare = value[len("repo:"):]
            if bare in normalized or f"repo:{bare}" in normalized:
                return f"repo:{name}"
    return value


def _md_norm_rel(rel_path: str) -> str:
    """统一分隔符，并去掉**一个** ``./`` 前缀。

    ⛔ 别用 ``lstrip("./")``：它删的是**字符集合**，`../memory/repos/x.md`
    会被削成 `memory/repos/x.md` 而匹配上仓库规则。2026-12-06 实测：
    CLI 侧只去 `./` 前缀，服务侧用 lstrip ⇒ 同一条路径两边分类不同
    （CLI 判 null、服务判 status），靠 `tests/node/test_classify_parity.mjs` 抓到。
    """
    p = str(rel_path or "").replace("\\", "/")
    return p[2:] if p.startswith("./") else p


def md_classify(rel_path: str, personal_dir: str = "") -> dict | None:
    """路径（相对 CODE_ROOT）→ {scope, kind}；无法推断返回 None。

    repo 类的 scope 出口过 `resolve_scope()`（N0：三端统一归类）。
    私人记忆仓的目录名运行时探测（`personal_dir`），不写死。
    """
    p = _md_norm_rel(rel_path)
    for pat, scope_kind, kind in _MD_REPO_RULES:
        m = pat.match(p)
        if not m:
            continue
        if scope_kind == "repo":
            return {"scope": resolve_scope(f"repo:{m.group(1)}"), "kind": kind}
        return {"scope": scope_kind, "kind": kind}

    if personal_dir:
        base = re.escape(personal_dir)
        if re.match(rf"^{base}/journal/.*\.md$", p):
            return {"scope": "personal", "kind": "journal"}
        if re.match(rf"^{base}/memory/INDEX\.md$", p):
            return {"scope": "personal", "kind": "index"}
        if re.match(rf"^{base}/memory/.*\.md$", p):
            return {"scope": "personal", "kind": "prose"}
    return None


def md_parse_description(text: str) -> str | None:
    """从 front matter 取 description；没有返回 None。"""
    m = re.match(r"^---\n(.*?)\n---", text, re.S)
    if not m:
        return None
    for line in m.group(1).split("\n"):
        if line.startswith("description:"):
            v = line[len("description:"):].strip()
            return v or None
    return None


def md_split_frontmatter(text: str) -> str:
    """去掉 front matter，返回正文。"""
    m = re.match(r"^---\n.*?\n---\n?", text, re.S)
    return text[m.end():] if m else text


def md_resolve_roots(code_root: str | None = None, env: dict | None = None,
                     scan_roots=None) -> dict:
    """代码根回落链：CODE_ROOT → $HOME/code（取第一个存在的）。

    `scan_roots`（2026-11-29，Q5 补真实现）：界面上那个「扫描根」终于真的生效了 ——
    传了就按它扫（相对代码根），不传/空数组就用默认三根。
    ⛔ 只允许落在代码根内：`../` 之类的越界路径直接丢掉（避免把 /etc 扫进记忆）。
    """
    env = env if env is not None else os.environ
    if code_root:
        root = Path(code_root).resolve()
    elif env.get("CODE_ROOT"):
        root = Path(env["CODE_ROOT"]).resolve()
    else:
        candidates = [Path.home() / "code", Path.home() / "projects" / "code"]
        # 取第一个真的装着工程记忆仓的候选（用探测，不写死目录名）
        root = next(
            (c for c in candidates if _mw._detect(str(c), _mw._ENGINEERING_MARKER)),
            candidates[0],
        )
    workspace = root / _mw.engineering_dir(str(root))

    wanted = [str(x).strip() for x in (scan_roots or []) if str(x).strip()]
    if wanted:
        dirs = []
        for rel in wanted:
            candidate = Path(rel)
            if not candidate.is_absolute():
                candidate = root / rel
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            # 代码根之外一律不扫（软链解析后也按真实路径判）
            if resolved != root and root not in resolved.parents:
                continue
            dirs.append(resolved)
    else:
        dirs = [workspace / "memory", workspace / "rules", root / _mw.personal_dir(str(root))]

    # 去重但保持顺序
    seen = set()
    uniq = []
    for d in dirs:
        key = str(d)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(d)
    return {
        "code_root": str(root),
        "workspace": str(workspace),
        "dirs": [str(d) for d in uniq if d.exists()],
        "missing": [str(d) for d in uniq if not d.exists()],
    }


def _md_walk(dir_path: str) -> list[str]:
    out: list[str] = []
    for entry in os.scandir(dir_path):
        if entry.name.startswith("."):
            continue
        if entry.is_dir(follow_symlinks=False):
            out.extend(_md_walk(entry.path))
        elif entry.name.endswith(".md"):
            out.append(entry.path)
    return out


def md_scan(roots: dict | None = None) -> list[dict]:
    """遍历扫描根，返回文档记录数组。

    rel 必须剥掉工程记忆仓的目录名前缀：classify 规则以 memory/ rules/ 开头，
    不剥则整批落 None 被 skip。
    """
    roots = roots or md_resolve_roots()
    code_root = roots["code_root"]
    docs: list[dict] = []
    for d in roots["dirs"]:
        for full in _md_walk(d):
            rel = os.path.relpath(full, code_root).replace(os.sep, "/")
            prefix = _mw.engineering_dir(code_root) + "/"
            if rel.startswith(prefix):
                rel = rel[len(prefix):]
            cls = md_classify(rel, _mw.personal_dir(code_root))
            if cls is None:
                continue
            try:
                with open(full, encoding="utf-8") as f:
                    raw = f.read()
                mtime = os.path.getmtime(full)
            except OSError:
                continue
            docs.append({
                "full": full,
                "rel": rel,
                "scope": cls["scope"],
                "kind": cls["kind"],
                "description": md_parse_description(raw),
                "body": md_split_frontmatter(raw),
                "bytes": len(raw.encode("utf-8")),
                "mtime": mtime,
                "in_catalog": cls["kind"] in MD_CATALOG_KINDS,
            })
    return docs


def _md_scope_set(scopes, scope: str | None = None) -> set[str] | None:
    """归一化 scope 过滤条件：`scopes` 数组优先，`scope` 单值向后兼容。

    返回 None 表示「不过滤」（旧调用方不传任何 scope 时的行为）。
    """
    raw = scopes
    if isinstance(raw, str):
        raw = [raw]
    out = [str(x).strip() for x in (raw or []) if str(x).strip()]
    if not out and scope:
        out = [str(scope).strip()]
    return set(out) or None


def md_search(docs: list[dict], query: str, scopes=None, scope: str | None = None,
              kind: str | None = None, since: str | None = None,
              limit: int = 50) -> list[dict]:
    """子串检索，回填行号与所属节标题。

    since 只对 log/history 生效（按小节日期）：结论文件正文里的日期多是
    叙事残留（「2026-09-22 定案」），拿它过滤会把刚更新的结论滤掉。
    """
    if not query:
        return []
    wanted = _md_scope_set(scopes, scope)
    needle = query.lower()
    hits: list[dict] = []
    for doc in docs:
        if wanted and doc["scope"] not in wanted:
            continue
        if kind and doc["kind"] != kind:
            continue
        lines = doc["body"].split("\n")
        heading = ""
        heading_date = None
        for i, line in enumerate(lines):
            if _MD_HEADING.match(line):
                heading = line
                m = _MD_DATE.search(line)
                heading_date = m.group(1) if m else None
            if needle in line.lower():
                if since and not _md_within_since(doc, heading_date, since):
                    continue
                hits.append({
                    "rel": doc["rel"], "scope": doc["scope"], "kind": doc["kind"],
                    "line": i + 1, "heading": heading, "text": line.strip(),
                })
                if len(hits) >= limit:
                    return hits
    return hits


def _md_within_since(doc: dict, heading_date: str | None, since: str) -> bool:
    if doc["kind"] in ("log", "history"):
        if heading_date:
            return heading_date >= since
        return True  # 日志里没有日期小节的节（如「待办」）无法定位时间，保守放行
    return time.strftime("%Y-%m-%d", time.localtime(doc["mtime"])) >= since


def md_catalog(docs: list[dict], scopes=None, scope: str | None = None,
               include_all: bool = False, max_bytes: int = 1500) -> str:
    """生成注入用目录，一行一文件。

    默认只列「当前 repo + global」；personal 默认不列（它有自带 INDEX.md 当目录，
    且不要求 description，列出来只会是一堆「（无摘要）」）。
    """
    rows = [d for d in docs if d["in_catalog"]]
    wanted = _md_scope_set(scopes, scope)
    if not include_all and wanted:
        # global 是兜底档：点名 repo:<仓> 时也要能看到全局约束
        rows = [d for d in rows if d["scope"] in wanted or d["scope"] == "global"]
    rows.sort(key=lambda d: d["rel"])

    lines: list[str] = []
    used = 0
    dropped = 0
    for d in rows:
        line = f"{d['rel']} — {d['description'] or '（无摘要）'}"
        n = len(line.encode("utf-8")) + 1
        if used + n > max_bytes:
            dropped += 1
            continue
        lines.append(line)
        used += n
    if dropped:
        lines.append(f"… 已截断 {dropped} 条（用 memories_search 检索）")
    return "\n".join(lines)


def rrf_fuse(ranked_lists: Sequence[Sequence], k: int = 60) -> list[tuple]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    两套分数不可比（BM25 无上界、子串命中是二元），RRF 只用排名，
    不需要归一化，是搜索引擎融合异构结果的标准做法（D11）。
    """
    scores: dict = {}
    first_seen: dict = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            key = item if not isinstance(item, dict) else item.get("rel") or item.get("id")
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in first_seen:
                first_seen[key] = item
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(first_seen[key], score) for key, score in ordered]


def search_files(query: str, *, code_root: str | None = None, scopes=None,
                 scope: str | None = None, kind: str | None = None,
                 since: str | None = None, limit: int = 50, scan_roots=None) -> list[dict]:
    """Markdown 工程记忆检索入口（供 server.py 的 /search/files 调用）。

    `scopes` 数组优先；`scope` 单值保留给旧客户端（内部转成单元素数组）。
    """
    roots = md_resolve_roots(code_root, scan_roots=scan_roots)
    docs = md_scan(roots)
    return md_search(docs, query, scopes=scopes, scope=scope, kind=kind, since=since, limit=limit)


def search_files_many(queries: Sequence[str], *, code_root: str | None = None, scopes=None,
                      scope: str | None = None, kind: str | None = None,
                      since: str | None = None, limit: int = 50,
                      scan_roots=None) -> dict[str, list[dict]]:
    """多个关键词共用**一次** `md_scan()`。

    为什么需要它（R7，2026-11-29 实测）：插件自动召回会用 `memoKeywords()` 抽出最多
    6 个关键词，然后 `Promise.all` 逐个调 `/search/files` —— **每个词都完整扫一遍磁盘**。
    82 文件 / 538 KB 的热态实测：6 词 × 独立全扫 = **392 ms/轮**，
    一次扫描 + 6 次子串 = **45 ms/轮**（省 88%）。扫描是瓶颈，子串匹配几乎免费。

    ⚠️ `limit` 是**逐词独立**的，不是总和：不同关键词的结果不能互相挤占。
    实测踩过 —— 写成共享预算时「记忆」这个常用词会把别的词的名额吃光。
    """
    roots = md_resolve_roots(code_root, scan_roots=scan_roots)
    docs = md_scan(roots)
    out: dict[str, list[dict]] = {}
    for q in queries:
        # 去空白再去空：`"  "` 也是假词，别占一个键
        text = str(q or "").strip()
        if not text:
            continue
        out[text] = md_search(docs, text, scopes=scopes, scope=scope, kind=kind,
                              since=since, limit=limit)
    return out


def md_find_doc(docs: list[dict], rel: str) -> dict | None:
    """按 rel 精确找一篇文档；也接受唯一后缀（memories_open 允许省略前缀）。"""
    want = _md_norm_rel(rel)
    if not want:
        return None
    for doc in docs:
        if doc["rel"] == want:
            return doc
    tail = [doc for doc in docs if doc["rel"].endswith("/" + want) or doc["rel"].endswith(want)]
    return tail[0] if len(tail) == 1 else None


def open_file(rel: str, *, code_root: str | None = None, max_bytes: int = 8192) -> dict:
    """读一篇 Markdown 工程记忆（供 memories_open）。

    截断阈值 8KB 是设计文档 §11 第 9 条钉死的：超了只给前 8KB 并提示改用
    memories_search 定位节标题，别让一次 open 把上下文灌满。
    """
    roots = md_resolve_roots(code_root)
    doc = md_find_doc(md_scan(roots), rel)
    if doc is None:
        return {"ok": False, "error": f"not found: {rel}"}
    body = doc["body"]
    raw = body.encode("utf-8")
    truncated = len(raw) > max_bytes
    if truncated:
        # 按字节截断再回退到字符边界，避免切出半个汉字
        body = raw[:max_bytes].decode("utf-8", errors="ignore")
    return {
        "ok": True,
        "rel": doc["rel"],
        "scope": doc["scope"],
        "kind": doc["kind"],
        "description": doc["description"],
        "bytes": doc["bytes"],
        "truncated": truncated,
        "limit_bytes": max_bytes,
        "text": body,
    }


def catalog_files(*, code_root: str | None = None, scopes=None, scope: str | None = None,
                  include_all: bool = False, max_bytes: int = 1500, scan_roots=None) -> dict:
    """注入用目录（供 memories_catalog）。"""
    roots = md_resolve_roots(code_root, scan_roots=scan_roots)
    docs = md_scan(roots)
    return {
        "ok": True,
        "scope": scope,
        "scopes": sorted(_md_scope_set(scopes, scope) or []),
        "include_all": bool(include_all),
        "text": md_catalog(docs, scopes=scopes, scope=scope, include_all=include_all, max_bytes=max_bytes),
    }
