# P1026 知识图谱语义向量库真实加载（`vs_ready` 语义可用）专项

> **溯源署名（规则U）**：作者=DeepSeek Harness AI 代理；生成模型=deepseek-flash（版本不可见——按诚实约束标注，不编造）；工具来源=DeepSeek Harness（DSH）；生成日期=2026-11-10；验证=同码 fresh 进程 Flask test_client 真实查询前后对比 + 重启后 live curl 复核；复核状态=见 §三。
> **编号核验（规则M）**：`allocate_p_number.py --next` = 1026，未占用。
> **承接**：P1023/P1024 遗留 P2——`/api/system/ping` 的 `vs_ready` 当时只表示"virtual_screen 已装配"，与"语义检索可用"无关。

---

## 一、根因：不是"没实现"，是"实现了但从未加载 + 索引从未落盘"

### 1.1 仓库现有检索能力盘点（证据 = 全库 grep）

| 现有实现 | 位置 | 能力 | 生产实例化证据 |
|---|---|---|---|
| `HybridRetriever` | `src/common/L4_1_models/cognitive/retrieval/hybrid_retriever.py` | 三路混合检索：dense 余弦 + sparse BM25 + FTS5 | ❌ 仅 2 处引用且都不是生产检索：`brain_region_visual_memory_mixin.py`（视觉记忆装配时 new）+ `local_knowledge_store.py`（该类自身全库零 `new`）+ `scripts/benchmark_native.py` |
| `LocalKnowledgeStore` | `src/common/L4_1_models/knowledge/local_store/local_knowledge_store.py` | 设计上"向量/全文混合检索（集成 HybridRetriever）" | ❌ `LocalKnowledgeStore(` 全库零调用（死实现） |
| `EmbeddingBridge` | `src/common/L4_0_engines/language/embedding/embedding_bridge.py` | embeddinggemma-300m Q4_0 GGUF（本地 265MB）真权重桥接 | ❌ 全库零实例化；且缺 `tokenizer.model` → `embed(text)` 恒降级零向量 |
| 持久化索引 | `data/indexes/` | — | ❌ 只有 `config_fts.db`（配置全文索引 20MB），**没有任何语义/向量索引文件** |

**结论**：向量检索的"零件"（HybridRetriever）在仓库里，但**没有任何启动/懒加载入口把它装配成可查询的索引**，也没有任何持久化向量索引 → 语义检索从未加载过。`vs_ready` 只能反映 virtual_screen 装配（P1024）。

### 1.2 为什么本轮不直接用 embeddinggemma 做神经稠密向量（实测后放弃，非未找到）

| 实测项 | 数值 |
|---|---|
| `EmbeddingBridge(keep_quantized=False)` 加载 | 30.3s / RSS 2065MB |
| 单条 8-token 前向 | 0.34s（keep_quantized=True 时 4.5s/条） |
| 7334 节点全量编码估算 | ≈42min（且要常驻 2GB） |
| 正确性 | `_forward` 是简化实现：**无 RoPE / 无 sliding-window / 逐层 RMSNorm 缺失 / 均值池化**，输出未与官方 EmbeddingGemma 对齐 |

→ CPU 成本不可接受 + 语义正确性未验证，本轮不采用（列入 §五 后续）。**不伪造"神经语义"**：本轮稠密向量改用 LSA（见 §二）。

---

## 二、修复

### 2.1 新增 `KnowledgeVectorStore`（P1026，复用现有能力，未新建检索器）

`src/common/L4_0_engines/knowledge/vector_store.py`（483 行）：

| 环节 | 做法 | 规范 |
|---|---|---|
| 向量库本体 | 复用 `HybridRetriever`（dense+sparse+FTS5 三路融合，`use_native=False` 走 Python 稳定路径） | P145：不新建检索器/训练器 |
| 真实语料 | `data/knowledge/knowledge_graph.json` 7334 节点 / 8316 triples；每节点文档 = 名称 + 属性 + 邻接三元组（"看到↔想起"文本化） | 复用 P1023 已确认真实数据 |
| 真实稠密向量 | **LSA**：jieba 分词 → TF-IDF → `TruncatedSVD(n_components=128)` → L2 归一化（共现统计学出的语义空间，非 hash/随机占位）；explained_variance=0.519 | 规则 Y：检索索引属"景观"，统计结构可重建/可回滚 |
| 稀疏/全文路 | `HybridRetriever` 内置 BM25 倒排 + SQLite FTS5（文档/查询均先 jieba 分词再入索引，中文可用） | — |
| 持久化 | `data/indexes/knowledge_vector_store/{lsa_model.npz,index.json}`（`path_canon` 规范化，`data/indexes/` 已被 .gitignore 忽略） | P382 |
| 真实加载 | 启动首次调用 → 磁盘索引存在则**直接加载**（`loaded_from_disk=true`）；文件缺失/版本不符/KG 节点·边数变化 → 自动重建 | 索引新鲜度自校验 |
| 配置 | `configs/model/knowledge/vector_store.yaml`，经 `config_router.load_yaml_config("model_knowledge_vector_store")`；路由不可用走缺省（L8 不崩） | P327/P363 三层结构第三层（模型级·知识） |
| 自检 | 加载后跑探针查询（默认"人工智能"），命中 ≥ `probe_min_hits` 才 `ready=True`；否则 ready=False + reason | 规则Q：活着 ≠ 有效 |
| 分词缓存 | jieba 词典缓存显式落 `data/cache/jieba/jieba.cache` | 规则L：jieba 默认会写仓库根目录 `jieba.cache`（9.2MB 未 ignore 脏文件，实测已产生，改为代码内显式指定） |

### 2.2 真实查询入口（可被外部消费者验证）

`src/common/L4_0_engines/knowledge/stream/server/routes/misc.py` 新增：

- `GET /api/knowledge/vector_search?q=<查询>&top_k=<n>` → `{status, ready, hits, results[{rank,id,name,type,score,snippet}], elapsed_ms, store}`
- `GET /api/knowledge/vector_status` → 向量库完整状态（文档数/维度/方法/磁盘加载标志/探针）

### 2.3 `vs_ready` 口径升级（P2 交付核心）

`src/common/L5_2_services/api/stream/server/dashboard_extended.py` 的 `system_ping()`：

| 字段 | 修复前 | 修复后 |
|---|---|---|
| `vs_ready` | `bool(vs is not None)`（virtual_screen 装配） | **`KnowledgeVectorStore.ready`**（索引真实加载 + 探针真实命中） |
| `virtual_screen_ready` | 无 | 新增=P1024 旧语义（向后兼容） |
| `vector_store` | 无 | 新增明细 `{ready,docs,dim,method,probe_hits,loaded_from_disk,reason}` |
| `model_ready` | `brain_ready and vs is not None` | 保持旧口径（改用 `virtual_screen_ready`，不改变既有契约） |

前端 `client/web/workstation.html` 状态栏：`sb-vs` 文案 虚拟屏→**向量检索**（绑 `vs_ready`），新增 `sb-vscreen` 虚拟屏点（绑 `virtual_screen_ready`）。

### 2.4 live 首轮复核暴露的真 bug 与修复（"+ 活着 ≠ 有效"）

重启后 `vs_ready:true` 生效，但 Lead 实测 `GET /api/knowledge/vector_search?q=人工智能` 返回 **500**：

```
"SQLite objects created in a thread can only be used in that same thread.
 The object was created in thread id 71576 and this is thread id 38432."
```

**根因（两个，都在被复用的现有组件 `HybridRetriever.FTS5Index` 里）**：

| # | 缺陷 | 证据 | 修复 |
|---|---|---|---|
| 1 | `sqlite3.connect()` 默认线程亲和：索引在"加载线程"建连，Flask 请求线程复用同一连接 → ProgrammingError | 上述 live 500；离线同线程 test_client 不复现（我的首版自检也只在本线程跑，未覆盖跨线程，属**自检覆盖不足**） | `check_same_thread=False` + `threading.RLock` 串行化所有读写（in-memory FTS5 不能按线程各建连接，否则每线程看到独立空库，会静默 0 命中） |
| 2 | FTS5 评分 SQL `rank * -1.0 / rank` 恒等于 -1.0 → 归一化后所有命中 score 恒 1.0（FTS5 信号退化） | 独立复现：`FTS5Index` 三文档查询输出 `[('b',1.0),('a',1.0)]` | 改 `SELECT doc_id, -rank AS score`（FTS5 rank 越负越优）+ 最大值归一化 |

同时把"跨线程可查"纳入**就绪判据**：`_self_check()` 现在本线程查一次 + `threading.Thread` 新线程再查一次，两者都 ≥ `probe_min_hits` 才 `ready=True`（避免"加载线程能查 = 有效"的假就绪）。持久化加载路径（`loaded_from_disk`）未改动。

---

## 三、验证（真实查询前后对比）

### 3.1 修复前（运行中的后端进程 = 旧码）

```json
GET /api/system/ping
{"brain_ready":true,"code_commit":"ff04efc3","git_head":"8c634327","loop_ready":true,
 "model_ready":true,"ok":true,"uptime":2106,"vs_ready":true,"ws_ready":true}
```

| 项 | 实测 |
|---|---|
| `vs_ready:true` 的含义 | 仅 virtual_screen 已装配（无 `vector_store` 字段、无真实检索） |
| `GET /api/knowledge/vector_search?q=人工智能` | **HTTP 404**（端点不存在） |
| `GET /api/knowledge/vector_status` | **HTTP 404** |
| `data/indexes/` 语义索引文件 | 无（只有 `config_fts.db`） |
| `HybridRetriever` 生产实例化 | 0 处 |

### 3.2 修复后（同码 fresh 进程 Flask test_client，避免热更新假象）

`GET /api/system/ping`：

```json
{"ok":true,"vs_ready":true,"virtual_screen_ready":true,
 "vector_store":{"ready":true,"docs":7334,"dim":128,
   "method":"tfidf-lsa128+bm25+fts5","probe_hits":3,
   "loaded_from_disk":true,"reason":"ok"}}
```

真实查询（`/api/knowledge/vector_search`，每次 38–97ms）：

| 查询 | hits | Top3（名称 / score） |
|---|---|---|
| 人工智能 | 3 | 人工智能（Artificial Intelligence），英文缩写为AI。0.901 / AI 0.891 / 雨果·德·加里斯的著作 0.862 |
| 机器学习 | 3 | 机器学习 0.970 / 强化学习[学习方法] 0.952 / 一种机器学习方法 0.949 |
| 量子计算 | 3 | 量子计算的理论基石 0.991 / 量子计算是一种遵循量子力学规律… 0.975 / 中国量子计算研究获重要进展… 0.969 |
| 天气（图谱未收录） | **0** | —（真实空结果，不伪造命中） |

索引构建与加载实测：无索引时 build 5.19s + HybridRetriever 装配 2.96s（首次 ping 一次性成本）；有磁盘索引时加载≈6.5s（含 jieba 词典）；查询 38–97ms。

### 3.3 live 首轮复核（重启后，Lead 实测）

| 项 | 实测 | 判定 |
|---|---|---|
| `GET /api/system/ping` | `vs_ready:true`、`virtual_screen_ready:true`、`vector_store:{ready:true,docs:7334,dim:128,method:"tfidf-lsa128+bm25+fts5",probe_hits:3,loaded_from_disk:true,reason:"ok"}` | ✅ P2 口径生效，索引从磁盘真实加载（非运行时构建占位） |
| `GET /api/knowledge/vector_search?q=人工智能&top_k=3` | **HTTP 500**：`SQLite objects created in a thread can only be used in that same thread` | ❌ 暴露 §2.4 缺陷 1（跨线程） |

### 3.4 修复后离线跨线程自证（fresh 进程，加载线程 ≠ 查询线程）

| 验证方式 | 结果 |
|---|---|
| 主线程加载 store → `threading.Thread` 直接 `store.query('机器学习')` | ✅ 命中 3 条（机器学习 / 强化学习[学习方法] / ownthink_强化学习…） |
| 主线程加载 store → 另一线程用 Flask `test_client` 调 `/api/knowledge/vector_search`（视图在请求线程执行） | ✅ 4/4 HTTP 200：人工智能 3 命中、机器学习 3、量子计算 3、天气 **0**（不伪造） |
| `/api/knowledge/vector_status`（另一线程） | ✅ HTTP 200 `ready:true` |
| 自检探针（含跨线程） | ✅ `{"query":"人工智能","hits":3,"cross_thread_ok":true,"cross_thread_hits":3}` |
| FTS5 评分退化复现/修复 | 修复前 `[('b',1.0),('a',1.0)]`（全 1.0）→ 修复后 `[('b',1.0),('a',0.927)]` |
| 索引从磁盘加载 | ✅ `loaded_from_disk:true`，7.7s（含 jieba 词典 ~0.7s） |

### 3.5 再次重启后 live 复核（最终口径，2026-11-10 15:5x）

> 修复后由 Lead 再次重启（新码在跑）；以下为真实 7860 端口 curl 结果。

`GET /api/system/ping`（0.10s）：

```json
{"ok":true,"vs_ready":true,"virtual_screen_ready":true,
 "vector_store":{"ready":true,"docs":7334,"dim":128,
   "method":"tfidf-lsa128+bm25+fts5","probe_hits":3,
   "loaded_from_disk":true,"reason":"ok"}}
```

`GET /api/knowledge/vector_status`：`ready:true / loaded_from_disk:true / docs 7334 / dim 128 /
explained_variance 0.519 / probe.hits 3 / probe.cross_thread_ok true / retriever_build_seconds 13.29 / search_calls 6`。

`GET /api/knowledge/vector_search`（**Flask 请求线程**，修复前此处 500）：

| 查询 | HTTP | 结果 | Top1 |
|---|---|---|---|
| 人工智能 | 200 | 3 命中 | 人工智能（Artificial Intelligence），英文缩写为AI。（0.901） |
| 机器学习 | 200 | 3 命中 | 机器学习（0.970） |
| 量子计算 | 200 | 3 命中 | 量子计算的理论基石（0.991） |
| 天气（OOV） | 200 | **0 命中** | —（真实空结果） |

**延迟实测（如实记录波动，不写"全部正常"）**：

| 时点 | 单次查询耗时 |
|---|---|
| 重启后 uptime≈5.5min（训练负载较轻） | 83–100ms（首轮 4 连查） |
| 重启后 uptime≈7.5min（训练循环已跑起来） | 0.88–2.09s（次轮 4 连查） |
| Lead 抽测（首调） | 2300.9ms |
| 重启后**第一次** `vector_search`（冷） | 11.7s（FTS5/dense 首预热 + 启动期 CPU 竞争，一次性） |

判断（规则Q，不猜）：**不是 LSA 计算慢**——查询 LSA 投影只有 1 次 `(128×6842)@(6842,)` ≈ 0.9M FLOP，可忽略；耗时主要来自 (a) 与全脑训练线程的 CPU/GIL 竞争，(b) dense 全量余弦 + BM25 + FTS5 三路扫描 7334 文档的纯 Python 循环。因此"缓存 query 向量"收益有限（编码本身 <1ms），未做；如需降延迟应把 dense 全量扫描交给 numpy 矩阵乘或分批索引（列入 §五）。

**结论**：`vs_ready` 从"virtual_screen 装配"升级为"语义向量库真实加载 + 真实可查 + 跨线程可用"；live 实测 4/4 HTTP 200（修复前 500）、OOV 真实 0 命中；延迟随后台训练负载在 0.08–2.3s（冷启首次 11.7s）波动，已如实登记。

---

## 四、诚实边界

| 项 | 状态 |
|---|---|
| 语义检索"真可用" | ✅ 真实索引 + 真实查询命中（LSA 共现语义）；但**不是神经预训练 embedding** |
| `vs_ready` 语义升级 | ✅ 代码口径已改（旧语义拆 `virtual_screen_ready`）；**live 生效需重启** |
| 中文分词 | ✅ jieba（外部依赖已装）；缺失时降级字符二元（L8） |
| OOV 词查询 | ✅ 真实返回 0 命中（如"天气"）；不做伪造/兜底假命中 |
| 查询延迟 | ℹ️ **随后台训练负载波动**：轻载 83–100ms / 训练负载下 0.88–2.09s / Lead 抽测 2300.9ms / 冷启首次 11.7s；主要成本=CPU-GIL 竞争 + dense 全量扫描，非 LSA 计算（见 §3.5） |
| 自检覆盖 | ✅ 已从"本线程"扩到"本线程 + 新线程"（live 500 教训：同线程自检 ≠ 跨线程有效）；但**未做并发压测**（多请求同时查同一 FTS5 连接靠 RLock 串行，未测吞吐上限） |
| 首次 ping 成本 | ⚠️ 无索引时 ~8s 构建 + ~6.5s 加载（懒加载，非后台预热）；有磁盘索引则 ~6.5s；live 首次实测 30.4s（后端启动期 CPU 竞争 + 索引装配 13.29s，一次性），之后 0.10s |
| KG 更新 | ⚠️ 下次启动（或 `force_rebuild=True`）才重建索引，无运行期热更新 watcher |
| 神经稠密向量（embeddinggemma） | ❌ 本轮未启用（性能 42min/2GB + 桥接前向正确性未对齐），见 §1.2 |
| 消费层接线 | ⚠️ 本轮只交付"加载+可查+状态口径"；chat 回答/agent 工具链路尚未改用它（下一步） |
| 测试进程现象 | ℹ️ fresh 进程首次 ping 会连带初始化 WholeBrainTrainer（182s）；线上进程 trainer 已初始化，不受影响 |

---

## 五、后续

| 优先级 | 事项 |
|---|---|
| P1 | 把 `get_knowledge_vector_store()` 接进 chat 回答/agent `search_knowledge` 链路（消费层：算出来 ≠ 用上了） |
| P2 | 神经稠密向量：给 `EmbeddingBridge` 补 RoPE/逐层 RMSNorm + 从 GGUF 元数据重建 tokenizer，离线批量编码后持久化（与 LSA 向量做 AB） |
| P3 | KG 运行期热更新索引（watch mtime → 后台重建），避免重启依赖 |
| P2 | 查询延迟优化：dense 全量余弦改 numpy 矩阵乘（7334×128 一次 `@`）或分批索引，避免训练负载下 1–2s/次 |

---

## 附：规则核对

- **规则M**：`allocate_p_number.py --next` = 1026；统一索引已登记。
- **规则Q（诚实）**：区分"LSA 共现语义"与"神经 embedding"；OOV 真实 0 命中；live 未生效前明确标注"需重启"；embeddinggemma 弃用给了实测数据而非猜测。
- **规则Y（机械/景观）**：检索索引=景观（统计结构，可训练/可重建/可回滚），配置化维度与权重。
- **规则E/P363**：配置走 config_router，数据路径走 path_canon，无硬编码。
- **规则P145**：复用 HybridRetriever（未新建检索器/训练器）；无独立验证脚本（tmp 探针脚本用后即删）。
- **规则G**：代码新文件 483 行（≤500），单行 ≤100 字符；本文档 <500 行。
- **规则U**：本文件头部已署名。
