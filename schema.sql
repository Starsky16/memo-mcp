-- memo-mcp schema —— 只含记忆域的表。
--
-- 「按域拆库」之后，这里只保留记忆本身需要的东西：memory 主表 + BM25 倒排 +
-- 向量列 + 检索日志。人格、语料、社交那些表都不在这个库里。
--
-- ⚠️ 从旧版插件仓搬来的，表结构逐字段一致 ——
-- 后面迁移历史数据时要能直接 INSERT 塞进来。

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- 记忆主表
--   tier   L4 人格/关系设定  L3 事件线  L2 人物画像  L1 原子事实  L0 原话
--   subject 记忆主体（谁的事）：self / 人物名 / 宠物名 / 项目名
--   half_life_days NULL = 永不衰减（L4 / L0 用这个）
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  tier           TEXT    NOT NULL,
  subject        TEXT    NOT NULL DEFAULT 'self',
  text           TEXT    NOT NULL,
  summary        TEXT,
  source_ids     TEXT,                       -- JSON 数组，回溯到原话
  tags           TEXT,                       -- JSON 数组，精确筛选用
  ts             REAL    NOT NULL,           -- 事件发生时间（unix 秒）
  half_life_days REAL,                       -- NULL = 不衰减
  vec            BLOB,                       -- float32 小端，长度 = vec_dim*4
  vec_dim        INTEGER DEFAULT 0,
  vec_model      TEXT,
  created_at     REAL    NOT NULL,
  updated_at     REAL    NOT NULL,
  visibility     TEXT    NOT NULL DEFAULT 'public',
  -- 下面两列老 schema 靠 ALTER 补（这里直接声明）
  user_id        TEXT    DEFAULT '',
  scope          TEXT    DEFAULT 'global'
);
CREATE INDEX IF NOT EXISTS idx_memory_visibility ON memory(visibility);
CREATE INDEX IF NOT EXISTS idx_memory_tier    ON memory(tier);
CREATE INDEX IF NOT EXISTS idx_memory_subject ON memory(subject);
CREATE INDEX IF NOT EXISTS idx_memory_ts      ON memory(ts);
CREATE INDEX IF NOT EXISTS idx_memory_tier_ts ON memory(tier, ts);
CREATE INDEX IF NOT EXISTS idx_memory_scope   ON memory(scope);
CREATE INDEX IF NOT EXISTS idx_memory_user    ON memory(user_id);

-- ---------------------------------------------------------------------------
-- BM25 倒排（派生表，可以从 memory 重建 —— 迁移时直接 reindex）
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS doc_term (
  mem_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  term   TEXT    NOT NULL,
  tf     REAL    NOT NULL,
  PRIMARY KEY (mem_id, term)
);
CREATE INDEX IF NOT EXISTS idx_doc_term_term ON doc_term(term);

CREATE TABLE IF NOT EXISTS term_stat (
  term TEXT PRIMARY KEY,
  df   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS doc_len (
  mem_id INTEGER PRIMARY KEY REFERENCES memory(id) ON DELETE CASCADE,
  len    REAL NOT NULL
);

-- ---------------------------------------------------------------------------
-- 杂项：词表版本 / schema 版本
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT
);
INSERT OR IGNORE INTO meta(k, v) VALUES ('schema_version', '1');
INSERT OR IGNORE INTO meta(k, v) VALUES ('tokenizer_version', 'cjk-bigram-1');

-- ---------------------------------------------------------------------------
-- 检索日志：调阈值用（哪些 query 零结果、分数分布如何）
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS search_log (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  ts         REAL NOT NULL,
  query      TEXT NOT NULL,
  hits       INTEGER NOT NULL,
  top_score  REAL,
  top_bm25   REAL,
  top_vec    REAL,
  outcome    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_log_ts ON search_log(ts);
