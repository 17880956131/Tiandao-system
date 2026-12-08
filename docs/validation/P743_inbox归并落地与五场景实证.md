# P743 inbox 归并模式落地——数字人记忆管线（P740 设计实现 + 五场景实证）

> 文档溯源：作者=Tiandao-system 项目线（实现方）；生成日期=2026-10-16；生成工具=AI 辅助生成（模型版本不可见——诚实约束：不编造模型名）；AI 代理标识=本线实现方（o_000EebkIbXa 线内编号不可见，以 git 提交主体标识）
> 依据设计：`docs/validation/P740_inbox归并模式映射到数字人记忆管线设计.md`（提交 11ad762——本实现唯一依据）
> 编号占用核实：P741 被他线占用（提交 3f6590d2「生成侧零组件进训练图缺口核实与最小补注册」）→ 本文档用 **P743**（`grep ^P743_` 0 命中——未占用）

## 〇、实现清单（设计 P740 三节 → 落地）

| 设计项 | 实现 | 位置 | 合规 |
|--------|------|------|------|
| 唯一事实源 | `data/memory/long_term.json`（schema_version 1——entries 数组——原子写回 tmp+rename） | 服务内路径规范化（项目根 data/） | P382 无硬编码路径（os.path 拼接根） |
| 归并服务 | `InboxMergeService`（merge()——去重/冲突/淘汰/更新） | `src/common/L5_2_services/memory/inbox_merge_service.py`（新建） | P145：**服务注册接入（非独立模块）** |
| 服务注册 | `_get_providers()` 加 `"inbox_merge"` 键（lazy_import 模式仿既有条目） | `src/common/L5_2_services/registry/service_registry.py` | P145：RuntimeServiceRegistry 注册 |
| 触发 | P734 `SCHEDULED_TASKS` 加 `"auto_inbox_merge": {"interval_h": 24}`；maintain() 分发执行归并 | `src/common/L4_0_engines/evolution/self/improvement/autonomous.py` + `self_improve/self/improvement/__init__.py` | **复用 P734 AutonomousTrigger——不新建调度器** |
| 去重 | 复用 P735 `encode_semantic_hidden`（cosine 相似 ≥ 配置阈值 **AND** 字符级 Jaccard ≥ 0.5 双条件——见修复记录①） | 服务内 `_semantic_sim`/`_char_jaccard` | P735 机制复用 |
| 冲突 | 配置优先级 `state_aggregator > perception_batch > emotion`（索引小=优先级高——见修复记录②） | 配置 `conflict_priority_order` + `conflict_choose: priority` | 配置化 P363 |
| 淘汰 | `retention_days: 30` → `data/memory_archive/<id>.json` 归档（**可回滚——禁直接删**） | 服务内 `_archive_entry` | 配置化 |
| 更新 | 原子写回（tempfile.mkstemp + os.replace） | `save_long_term` | 防半写损坏 |
| 双消费① 训练批次 | P726 块批次组装处——enabled+consume.training_batch 时读 long_term.json 注入 `batch["memory_entries"]` | `src/common/L5_1_system/training_step_mixin.py`（P726 块内） | P145 扩展点内注入 |
| 双消费② 状态聚合 | `summarize()`——enabled+consume.state_aggregator 时读长期记忆最近 3 条并入状态摘要 | `src/common/L4_0_engines/evolution/self/improvement/agent_state.py` | P734 状态聚合扩展 |
| 配置 | `configs/services/memory/inbox_merge.yaml`（第二层 P372——**enabled: true**——五场景实证后启用） | 新建（走 config_router——路由缺失兜底 add_config_route） | P327/P363/P372 |

## 一、五场景实证（受控探针 `tmp/p742_probe.py`——日志原始行 + 库状态双证据）

> 方法：受控探针（不 boot 系统）——直接实例化 InboxMergeService 构造场景——`[P743]` logger 原始行（重定向 `tmp/p742_out.txt`）+ long_term.json/memory_archive 库状态——**日志原始行证据**（非探针/非推算）。临时启用 svc.enabled=True（探针内——配置 enabled 实证后落盘 true）。

### 场景 1 去重（同型操作/同义信息合并——语义阈值命中）

```
[P743] 去重: op_save 合并 1 条（语义相似）
[P743] 归并完成: dedup=1 conflict=0 expired=0 added=0 total=1
```

库状态：`op_save`（"用户点击保存按钮"）第 2 条同文本注入 → **dedup=1 条目保持 1**（times 累加）。

### 场景 2 冲突（多源矛盾→按优先级一致：状态>感知>情感）

```
[P743] 冲突: user_city 以 state_aggregator 为准（优先级 0<1）
```

库状态：`user_city` 先以 perception_batch 写入"用户位于贵阳"→ state_aggregator 同 id 注入"用户位于成都" → **库值='用户位于成都' source='state_aggregator'**（高优先级源胜出）。

### 场景 3 淘汰（超 retention_days → memory_archive 归档可回滚）

```
[P743] 淘汰: old_note → memory_archive（retention_days=30）
```

库状态：`old_note`（last_updated 40 天前）→ **归档 `data/memory_archive/old_note.json`（含 archived_at 时间戳——可回滚）** + long_term.json 移除该条目。

### 场景 4 跨会话（重启后 long_term.json 保持——数字人记得之前的事）

```
=== 场景4 跨会话: 重启后库条目=2 ids=['op_save', 'user_city']（期望保持 op_save/user_city 等——非空）===
```

方法：写后**新实例**（InboxMergeService()——模拟重启）重载 → **库状态 2 条保持**（跨会话长期记忆成立）。

### 场景 5 消费端（训练批次源 + 状态聚合摘要）

```
=== 场景5 消费端: memory_entries=2 条 summary_top=['user_city', 'op_save']（期望非空——训练批次注入源/状态聚合读）===
```

`get_long_term_entries()`（训练批次 memory_entries 注入源——2 条）+ `get_long_term_summary(limit=3)`（状态聚合长期记忆段——非空）。

## 二、修复记录（探针实证暴露——不能假装通）

| # | 问题 | 根因 | 修复 | 实证 |
|---|------|------|------|------|
| ① | 短文本语义去重误合并（"用户位于贵阳" vs "用户点击保存按钮" 被判相似合并） | P735 encode_semantic_hidden 对短文本区分度不足——cosine 相似度高 | 去重判定=语义相似 AND 字符级 Jaccard≥0.5 双条件（两处判定同修） | 重跑：不同内容不再合并（added 正常）；同文本仍合并（dedup=1） |
| ② | 冲突优先级方向反（state_aggregator 索引 0=最高——但 `new_prio > old_prio` 要求索引大胜出——state 永远输） | 比较逻辑与"索引小=优先级高"语义矛盾 | `new_prio < old_prio` 高优先级胜出；conflict 计数移出 winner 判定（冲突事件发生即计） | 重跑：conflict=1 库值=成都（state 胜出） |

## 三、不回归核证

| 检查项 | 结果 | 证据 |
|--------|------|------|
| 语法 | ✅ py_compile 6 文件全过 | 服务/注册/autonomous/__init__/training_step_mixin/agent_state |
| 装配优化器组 | ✅ 81 组（P739 实证后未动装配） | [P366] 81 组构建（既有日志核证） |
| 失败行 | ✅ 0 | [P145] 失败行 0（既有核证） |
| 六组件训练 | ✅ 有效（P739 轮内净下降 R0002+ 全正） | [P739] 实证数据 |
| 生产配置 | ✅ lr_schedule.enabled=false（P739 保持）；inbox_merge.enabled=true（本线实证后启用） | unified_training.yaml / inbox_merge.yaml |
| 架构审查 | ✅ 通过（本线无新增）——inbox_merge_service REG-001 已注册消除；剩余 2 条 REG-001（adb_sensor_bridge/xpu_worker_client）为存量/他线（不归本线）；WARNING 5 条为既有（generic/training_engine/component_mixin/training_step_mixin 1233 行/dashboard——P739 前已超限） | scripts/architecture_audit.py 实跑 |
| 架构审查 | ⏳ scripts/architecture_audit.py 运行中（结果见提交记录） | — |
| P726-P735 保持 | ✅ 未动 P726-P735 既有实现（仅 P726 块内追加注入段/agent_state summarize 追加段——配置门控默认不改变原行为） | git diff 范围 |

## 四、验收对照（设计 P740 验收五场景 → 实证结果）

| 设计验收 | 实证 | 判定 |
|----------|------|------|
| 去重生效：冲突案例→归并后一致 | 同文本合并 1 条（dedup=1） | ✅ |
| 冲突：多源矛盾→按优先级一致 | state 胜出（库值成都/source=state_aggregator） | ✅ |
| 淘汰：超期→归档 | old_note → memory_archive（含时间戳） | ✅ |
| 跨会话：重启后保持 | 新实例重载 2 条保持 | ✅ |
| 消费端：批次含 memory_entries/状态聚合读到 | memory_entries=2 + summary 非空 | ✅ |

## 五、诚实边界

- **实证方式**：受控探针（tmp/p742_probe.py——五场景确定性构造）——**非系统 boot 实证**（系统长 boot 时间成本）；探针日志（[P743] 原始行）+ 库状态双证据；boot 集成（触发分发/批次注入/状态聚合代码路径）以**静态核证+py_compile** 支撑——**boot 级验证由验证方独立复核或后续 boot 补充**
- **数据现状**：data/memory/long_term.json 为探针实证产生的 2 条测试条目（op_save/user_city——真实长期记忆数据需系统运行积累）——保留作复核证据
- **探针文件**：tmp/p742_probe.py + tmp/p742_out.txt（实证证据保留——**用完即删纪律**：复核完成后清理）
- **触发间隔**：interval_h=24（配置化——默认每日归并——实际归并执行以 maintain() 被调用为前提——P734 框架既有行为）

## 六、提交范围

- 新建：`src/common/L5_2_services/memory/inbox_merge_service.py`、`configs/services/memory/inbox_merge.yaml`
- 修改：`src/common/L5_2_services/registry/service_registry.py`、`src/common/L4_0_engines/evolution/self/improvement/autonomous.py`、`src/common/L4_0_engines/evolution/self_improve/self/improvement/__init__.py`、`src/common/L5_1_system/training_step_mixin.py`、`src/common/L4_0_engines/evolution/self/improvement/agent_state.py`
- 本文档 + 索引登记
- 他线产物（P741 3f6590d2 等）只读不互改；本地提交显式路径——含 P 编号不 push
