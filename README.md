# memo-mcp

记忆 MCP 服务器（stdio）。把「记忆」做成一组 MCP 工具，不挂钩子、不自动注入 ——
模型想查就调。

两类记忆：

- **对话记忆** —— SQLite 里的原话、事实、事件，BM25 + 向量混合检索
- **工程记忆** —— 一堆 Markdown 文件，按路径推断 scope 与类型；优先走 SQLite 派生索引（BM25/向量），缺索引时回退子串匹配

## 为什么是 MCP

- **不追宿主版本**：MCP 是标准协议，工具层与宿主 API 解耦。
- **手动查更方便**：自动召回实测不划算 —— 344 次触发里 38% 零命中、32% 低分命中。
- **不用宿主钩子**：自动召回、捕获原话、人格注入全部拿掉。

## 工具

| 工具 | 作用 |
| --- | --- |
| `memories_search` | 在写下来的**工程记忆**（Markdown）里检索 |
| `memories_open` | 打开一份工程记忆全文 |
| `memories_catalog` | 工程记忆目录（一行一文件） |
| `memories_recall` | 检索**对话记忆**（SQLite：BM25 + 向量） |
| `memories_read` | 按 ref 读一条对话记忆原文 |
| `remember_conclusion` | 把一条结论写进 Markdown 的指定节 |
| `append_log` | 往 Markdown 日志追加一条日期叙事 |
| `split_history` | 拆超过体积上限的结论文件 |
| `memo_status` | 查 / 提交 / 推送记忆仓库的 git 状态 |
| `memo_doctor` | 工程记忆体检（只读）：扫描根缺失、缺 description / 过长、超 20480B、有 .git 无记忆文件 |

## 数据

| 位置 | 内容 |
| --- | --- |
| `$MEMO_MCP_HOME/memories.db` | SQLite：`memory` 主表 + BM25 倒排 + 向量列 |
| `$MEMO_MCP_HOME/.md-index.json` | 工程记忆派生索引的增量快照（可删，下次重建会重新生成） |
| `$MEMO_MCP_HOME/backups/` | `tools/backup.py` 的备份 |
| `$CODE_ROOT/<工程记忆仓>/memory/` | 工程记忆（Markdown，唯一事实源） |
| `$CODE_ROOT/<私人记忆仓>/` | 私人记忆 |
| `$MEMO_MCP_MODEL_DIR/` | 本地向量模型（可选） |

环境变量（都可不设）：

| 变量 | 默认 |
| --- | --- |
| `DSH_HOME` | `~/.dsh` |
| `CODE_ROOT` | `~/code` |
| `MEMO_MCP_HOME` | `$DSH_HOME/memo-mcp` |
| `MEMO_MCP_MODEL_DIR` | `$DSH_HOME/models/bge-small-zh-v1.5` |
| `MEMO_ENGINEERING_DIR` | 自动探测（`CODE_ROOT` 下第一个含 `memory/repos/` 的目录） |
| `MEMO_PERSONAL_DIR` | 自动探测（`CODE_ROOT` 下第一个含 `journal/` 的目录） |
| `CMEM_GIT_PROXY` | 空（git 网络操作走代理时设） |

工程记忆的目录结构（相对记忆仓根）：

```
memory/repos/<仓名>.md              结论
memory/repos/<仓名>.log.md          叙事（只追加）
memory/repos/<仓名>.history-NN-*.md 历史归档
memory/global/project_memory.md     全局结论
rules/                              规则
```

私人记忆仓则是 `memory/<主题>.md` 与 `journal/<YYYY-MM>.md`。

## 依赖

需要 Python 3.11+。`requirements.txt` 里的 `zeromcp` / `numpy` 是必需；本地向量模型依赖在
`requirements-embed.txt`（`onnxruntime` / `tokenizers`），可选 —— 装不上或模型文件不在就自动退化成纯词法检索，服务不报错。

**Termux**：官方 PyPI 的 `onnxruntime` 轮子是 glibc manylinux，Termux 的 bionic Python 不能直接装。
用 Termux 自己的包（`embedding.py` 会把系统 site-packages 自动加进 `sys.path`，不需要 symlink）：

```bash
pkg install python-onnxruntime python-tokenizers
bash tools/fetch-embed-model.sh           # 下载模型（~/.dsh/models/bge-small-zh-v1.5）
bash tools/fetch-embed-model.sh --check   # 检查依赖与模型文件是否就绪
```

装完后设 `MEMO_MCP_MODEL_DIR=~/.dsh/models/bge-small-zh-v1.5`，重启服务，跑
`python3 md_index.py --full --with-vectors` 重建索引。实测 Termux 上 onnxruntime 1.32
推理正常（会有 "Unsupported platform (android)" 警告，但 `health()` 的 `platform_warning` 会标出来，不影响）。

`tools/web.py` 的 `/api/status` 里 `stats.with_vectors` 会显示已生成的向量数。

MCP 传输层用纯 Python 的 `zeromcp`，不依赖官方 `mcp` SDK 及其 Rust 扩展（`pydantic-core` / `rpds-py`）。

```bash
python3 -m venv "$MEMO_MCP_HOME/venv"
"$MEMO_MCP_HOME/venv/bin/pip" install -r requirements.txt
# 需要本地向量时再装（Termux 等没有轮子的平台可跳过）
"$MEMO_MCP_HOME/venv/bin/pip" install -r requirements-embed.txt
```

## 接入宿主

两种传输都支持：

### stdio（本地子进程）

```yaml
- insert:
    - id: memo-mcp
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: mem
        transport: stdio
        command: /path/to/venv/bin/python
        args:
          - /path/to/memo-mcp/server.py
        env:
          DSH_HOME: /path/to/.dsh
          CODE_ROOT: /path/to/code
        cwd: /path/to/memo-mcp
```

### Streamable HTTP（填地址 + 认证信息）

```bash
# 启动 HTTP MCP 端点：/mcp；token 首次启动自动生成并写入 $MEMO_MCP_HOME/mcp-token.txt（权限 600）
python3 server.py --http --host 0.0.0.0 --port 8091
# 也可用 MEMO_MCP_AUTH_TOKEN / MEMO_WEB_PASSWORD / MEMO_WEB_PIN 覆盖 token
```

宿主配置只需填 URL 与请求头：

```yaml
- id: memo-mcp
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: mem
    transport: streamable-http
    url: http://127.0.0.1:8091/mcp
    headers:
      Authorization: 'Bearer <mcp-token.txt 里的 token>'
```

- HTTP MCP 的 token 与 Web 管理页的 PIN 分开存（`mcp-token.txt` vs `web-pin.txt`），改 Web PIN 不影响 MCP 连接。
- 未带/带错 `Authorization: Bearer` 返回 401；支持多客户端。
- 工具名同样变成 `mcp__mem__memories_search` 形式。

## 索引与维护

`memories_search` 优先查工程记忆的 SQLite 派生索引（按 `##` 切节，BM25；配了本地向量模型时也走向量）；
没有索引或出错时回退到原来的 Markdown 子串检索。md 仍是唯一事实源。

```bash
# 重建/更新工程记忆索引（默认按快照增量；--full 全量，--dry-run 只统计）
python3 md_index.py

# 备份 / 列表 / 恢复
python3 tools/backup.py backup --keep 7
python3 tools/backup.py list
python3 tools/backup.py restore memories-20261219-120000.db

# 可选：下载本地向量模型（--deps 顺便装可选依赖）
bash tools/fetch-embed-model.sh

# 跑最小测试
python3 -m unittest discover -s tests -v
```

`memo_doctor` 是工程记忆的只读体检（原 `dsh-memories doctor` 口径）：
扫「扫描根缺失 / 目录内文件缺 description / description 过长 / 结论文件超 20480B / 有 .git 无记忆文件」。
「有记忆无仓库」不检查——记忆文件跨机同步，本机没 clone 某个仓属正常。

## Web 管理端口（只读）

`tools/web.py` 提供一个标准库 HTTP 管理端口，**只读**（除改 PIN 写 `web-pin.txt` 外，不做任何记忆写入/重建/备份）：

```bash
python3 tools/web.py --host 0.0.0.0 --port 8090        # 没设密钥时自动生成 6 位默认 PIN 并打印/写入 web-pin.txt
MEMO_WEB_PIN=1234 python3 tools/web.py                 # 指定 PIN（4-6 位数字）
MEMO_WEB_PASSWORD='...' python3 tools/web.py           # 指定密码（优先于 PIN）
python3 tools/web.py --cert cert.pem --key key.pem     # 可选 HTTPS（或 MEMO_WEB_CERT/KEY）
```

认证是**密码/PIN + 会话 cookie**，不再用 URL token：

- 未设 `MEMO_WEB_PASSWORD` / `MEMO_WEB_PIN` 时自动生成 6 位默认 PIN，启动时打印到 stderr 并写入
  `$MEMO_MCP_HOME/web-pin.txt`（权限 600），**不会静默启动失败**；页面首次打开显示登录框。
- `POST /api/login {"secret": "..."}` 登录，签发 HttpOnly + SameSite=Strict 的 `memo_session` cookie
  （默认 24h，`MEMO_WEB_SESSION_TTL` 秒可调）。
- PIN 连续失败 5 次锁定该 IP 15 分钟（返回 429）。
- 限流：每 IP 60 次/分钟（`MEMO_WEB_RATE_LIMIT` 可调），超限 429；可选 `MEMO_WEB_ALLOW_IPS` 白名单。
- 所有响应带安全头（nosniff / DENY / CSP）；请求日志为 JSON 行（ts/ip/method/path/status/duration_ms）。
- 登录后可在页面改 PIN（`POST /api/pin`）；密码模式（环境变量）不允许在线改。

端点（除 `/api/login`、`/api/auth-info` 外都要登录）：

| 端点 | 作用 |
| --- | --- |
| `/` | 管理首页（未登录显示登录页） |
| `/api/auth-info` | 认证模式、是否默认 PIN（不泄漏 PIN 值） |
| `/api/login` · `/api/logout` · `/api/pin` | 登录 / 登出 / 改 PIN |
| `/api/health` | 健康检查：DB 完整性、schema 版本、向量模型、uptime |
| `/api/status` | 版本、DB 统计、工具列表、scope 分布（`docScopes`） |
| `/api/catalog?group_by=scope` | 工程记忆目录（`docs` 结构化 + `groups`） |
| `/api/open?rel=<路径>` | 读一篇工程记忆 |
| `/api/search?q=<关键词>` | 工程记忆子串检索 |
| `/api/doctor` | 工程记忆体检（结构化 `details`，含 type/severity/建议） |
| `/api/git` | `memo_status` 的只读 git 状态 |

首页是单文件、无外部依赖的管理界面：顶部标题 + 版本徽章，两行 chip 导航
（概览 / 工程记忆 / 检索 / 体检 / Git 同步），卡片式内容区、深浅色跟随系统，
加载中/错误重试、目录按分组折叠 + 每页 20 条、体检按 severity 分组并可点文件名，
移动端有折叠菜单，概览可开 30 秒自动刷新。布局与旧 `dsh-memories` 面板对齐。

⚠️ 默认监听 `0.0.0.0`，请务必设强密码/PIN 并用防火墙限制来源；不需要远程访问时改成 `--host 127.0.0.1`。
HTTPS 需要自签证书或反向代理（Termux 没有 certbot）。

## 数据库迁移

`schema_version` 表记录已应用的迁移（与 `meta.schema_version` 同步），迁移函数必须幂等：

```bash
python3 tools/migrate.py --check   # 查当前版本
python3 tools/migrate.py --apply   # 应用未执行的迁移
```

`md_index.py` 启动时会自动 `--apply`；新增 schema 变更时在 `tools/migrate.py` 的 `_migrations()`
里追加 `(version, 名称, 函数(conn))`。

## 设计要点

- **对话记忆的可见性**：`scope` 决定「在哪个抽屉」，`visibility` 决定「谁能开这个抽屉」，
  两样都得判。`owner_only` 只给主人，`public` 谁都能召回，`group_ok` 按仅主人处理。
- **BM25 自己实现**：中文两字词（「卡死」）必须能命中，而 FTS5 的 trigram 要求 ≥3 字符、
  unicode61 对中文分词不利。倒排表与 `term_stat` 都是显式维护的。
- **向量可选**：模型在就用，不在就纯词法，不报错。
- **写盘原子化**：Markdown 改动走 tmp + rename，不穿透明链。
- **写不自动提交**：`remember_conclusion` / `append_log` 只写文件，
  提交与推送要显式调 `memo_status`。

## 许可

MIT，见 [LICENSE](LICENSE)。

## 发版

版本号在 `version.py` 的 `__version__`，同时作为 MCP `serverInfo.version` 对外暴露。

- **本地打包**：`bash tools/pack.sh`（源码 644 / 脚本 755，含 `tools/web.py`、`tools/migrate.py`） → `dist/memo-mcp-<版本>.tar.gz`（含全部运行时文件，排除 `.git`/`tests`/缓存/数据库），并打印 sha256。
- **CI 发版**：GitHub Actions 手动触发 `release` workflow，输入版本号（如 `1.0.0`）。CI 依次校验版本格式与 tag 不冲突 → 全量测试 → 打包并自检 → 把版本号写回 `version.py` 提交 → 打 `v<版本>` tag → 建 GitHub Release 上传 tarball。
  测试在建 tag 之前，挂了就什么都没发生。

使用者下载 tarball 解压后：`cd memo-mcp-<版本> && pip install -r requirements.txt`，
再按上文「接入宿主」配置 MCP 客户端即可。
