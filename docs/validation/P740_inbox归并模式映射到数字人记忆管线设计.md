# P740 inbox 归并模式映射到数字人记忆管线——设计

- 作者：天道系统项目组（AI 代理：OrganizeAgent o_000EebkIbXa）
- 生成日期：2026-10-16
- 生成工具：本地 AI 代理（模型版本不可见——诚实约束：禁止编造模型名）
- 关联：P726-P735（感知/状态/情感能力链）、P646（数据门）、P728（操作非侵入）、P734（状态聚合）、P735（情感/语义）、P145（禁止独立模块）、P363（配置化优先）、P372（配置三层）、P431（P 编号闸门——本文档 P740 已查未占用）

## 一、目标与来源

把抖音"老A玩AI"的 inbox 归并模式（Obsidian 单一事实源 + 每日复盘：去重/解冲突/淘汰过期/更新长期记忆）映射到 Tiandao-system 数字人记忆管线——产出**可落地的设计方案**（设计文档，非实现）。

- **Obsidian inbox 模式本质**：所有信息先进收集箱（inbox）→ 定期复盘 → 归并（去重/冲突解决/淘汰过期）→ 更新为唯一事实源（长期记忆）→ 后续消费只读事实源
- **数字人映射目标**：感知数据（屏幕/操作/装配/情感）是不断涌入的"信息"——当前只进训练批次（会话内）——缺"归并→长期记忆→跨会话"环节

## 二、现状盘点（数字人记忆现状——实证）

### 2.1 已有能力链（P726-P735）

| 环节 | 能力 | 位置 | 数据形态 | 生命周期 |
|------|------|------|----------|----------|
| 感知采集 | 屏幕帧/操作文本/装配统计三模态 | training_step_mixin P726 块（L344+） | 训练批次（vision/images/text/assembly 键） | 会话内（buffer→训练） |
| 操作轨迹 | 模拟操作（非侵入坐标限定） | simulated.py（L0_0_adapters/hardware/backend/variants） | 批次 `_op_text` 标记（L346） | 会话内（不持久） |
| 数据门 | auto_data_gate 缓冲触发训练 | P646（train_inference_loop_engine） | buf_writes 计数→run 触发 | 会话内缓冲 |
| 状态聚合 | AgentStateAggregator 四维（离屏/操作/情感/前台） | agent_state.py（P734） | 状态摘要文本+状态卡片（离屏渲染） | 会话内（渲染可见——非持久） |
| 情感/语义 | amygdala 情感值（vad）+语义级文本编码 | amygdala.py / encode_semantic_hidden（P735） | 情感向量+语义特征 | 组件内存（非持久） |
| 训练记忆 | trunk_memories.json（loss 历史） | data/memory/trunk_memories.json（TiandaoTrunkPipeline） | schema_meta/loss_history（训练状态） | 持久（训练产物） |

### 2.2 现状判定

- **事实源候选**：①感知批次（最新感知——实时事实源）；②trunk_memories.json（训练历史——训练状态事实源）；③P734 状态聚合（会话内状态摘要）
- **临时缓存**：感知 buffer（P646 数据门缓冲）、操作文本（批次内 `_op_text`）、状态卡片（离屏渲染帧）
- **跨会话长期记忆**：**无语义长期记忆库**——现有持久化仅训练权重（generation 体系 P680-P682）+训练 loss 历史（trunk）——**数字人不具备"跨会话记住操作/状态/情感语义"能力**（每会话感知从零开始——buffer 清零）——**这正是 inbox 归并映射的动机缺口**

## 三、映射设计

### 3.1 事实源层（唯一事实源选什么——依据）

**选择：归并后的长期记忆库 `data/memory/long_term.json`（新建——inbox 归并产出——跨会话唯一权威）**。

依据：
1. Obsidian 单一事实源=归并后的唯一权威（所有消费只读它）——数字人对应=**跨会话唯一权威**（训练/状态/情感消费从它读）
2. 现有候选不可直接充当：感知批次=实时输入（等价 inbox——**待归并**）；trunk_memories=训练 loss 历史（**训练状态**——非语义记忆）；状态聚合=会话内（**瞬时摘要**——非持久）
3. data/memory 目录已存在（白名单内）——long_term.json 与 trunk_memories.json 并列（训练记忆 vs 语义记忆——**职责分离**——互不污染）

**数据模型（设计）**：
```json
{
  "_schema_meta": {"schema_version": 1, "source": "inbox_merge", "created_at": ...},
  "entries": [
    {
      "id": "mem_0001",
      "type": "operation | state | emotion | environment",
      "content": {"text": "操作摘要", "semantic_vec": [...], "emotion_vad": [...]},
      "first_seen": "ts", "last_updated": "ts",
      "source": "perception_batch | state_aggregator",
      "confidence": 0.0-1.0,
      "conflict_resolved": true
    }
  ]
}
```

### 3.2 inbox 归并机制（数字人版每日复盘）

| Obsidian 复盘动作 | 数字人映射 | 规则（设计——进配置） |
|------------------|-----------|----------------------|
| 去重 | 感知批次/状态事件重复项合并 | 语义相似度阈值（encode_semantic_hidden 特征距离 < 阈值→合并为一条——更新 last_updated/次数）——操作同型重复（同 source+同内容）直接去重 |
| 解冲突 | 多源矛盾（感知 vs 状态 vs 情感不一致） | **冲突解决优先级（配置）**：状态聚合 > 感知批次 > 情感（状态是加工后权威）——或以时间戳新者为准（配置 choose: newest | priority）——记录 conflict_resolved=true |
| 淘汰过期 | 超保留窗口的条目清理 | 保留窗口（配置 retention_days，默认 30）——last_updated 超窗口→移入 data/memory_archive/（可回滚——非删除）——清理后重算长期记忆汇总 |
| 更新长期记忆 | 归并结果写回 long_term.json | 每次归并原子写（临时文件+rename）——entries 增删改后写回——长期记忆汇总（高频操作/稳定状态/情感基线）作为派生段 |

**触发（配置化）**：每日复盘（interval_seconds 配置——默认 86400）或感知量达阈值（感知条目数>batch_size 阈值触发即时归并）——**挂现有定时/触发机制**（P734 AutonomousTrigger——interval 触发已有——state_condition_trigger 状态条件触发——**归并触发复用**）。

### 3.3 接入点（P145 核心扩展点——给依据）

**选择：挂 IntegrationOrchestrator（服务注册）+ 训练管线/状态聚合消费——三处协作**。

| 接入点 | 方式 | 依据 |
|--------|------|------|
| 归并服务 | IntegrationOrchestrator.register_service() 注册（P145 服务扩展点——合规——非独立模块） | 归并是独立数据处理服务（定时/触发运行——写长期记忆库）——服务注册是 P145 允许的核心扩展点 |
| 归并触发 | 复用 P734 AutonomousTrigger（interval_seconds 已有——归并周期配置化） | 不新建触发机制——复用现有（P363 复用优先） |
| 消费端①训练管线 | training_step_mixin P726 块批次组装处——长期记忆条目注入批次（memory_entries 键——作为额外感知来源） | 训练消费长期记忆（跨会话知识进训练）——P726 块是感知批次组装点（扩展点内） |
| 消费端②状态聚合 | AgentStateAggregator 四维聚合处——读 long_term.json 汇总段（长期操作模式/情感基线）进状态摘要 | 状态聚合消费长期记忆（跨会话状态感知）——P734 状态摘要扩展 |
| 事实源写入 | data/memory/long_term.json（原子写） | 唯一事实源（3.1） |

**不新建**：独立模块/独立训练器/独立验证脚本（P145 红线——归并器作为服务组件挂 Orchestrator——逻辑在服务注册回调内——不单独成模块目录）。

### 3.4 配置化（P363——三层结构 P372）

- **位置**：`configs/services/memory/inbox_merge.yaml`（第二层——系统↔模型级——数据处理服务配置——非模型内部）
- **配置项**（设计）：`merge_interval_seconds`（默认 86400）/`dedup_semantic_threshold`（语义去重阈值）/`conflict_resolve`（choose: newest|priority + priority_order）/`retention_days`（默认 30）/`archive_enabled`（淘汰进归档）/`enabled`（默认 false——零回归——先设计后启用）
- **不硬编码**：规则全部进配置（P363 红线）

## 四、硬约束对照

| 约束 | 对照 | 判定 |
|------|------|------|
| P145 禁独立模块 | 归并器挂 IntegrationOrchestrator 服务注册——逻辑在注册回调——不建独立模块目录 | ✅ 合规 |
| P145 禁独立训练器 | 归并不训练——无训练器 | ✅ 合规 |
| P145 禁独立验证脚本 | 验收走现有测试框架（不建 P*_verify 脚本） | ✅ 合规 |
| P326 复用检查 | quick_reference 已查：memory 脑区（memory.yaml）/MemoryCompressor（memory_compression.py）/timeline_mindmap 已注册——**归并的去重语义特征复用 encode_semantic_hidden（P735——已注册）——不新建编码器**；归并的压缩/汇总可用 MemoryCompressor（若启用压缩段） | ✅ 复用 |
| P363 配置化 | 归并规则全进 configs/services/memory/inbox_merge.yaml | ✅ 合规 |
| P372 三层 | 归并=数据处理服务（第二层 configs/services/）——模型内部组件接线不受影响 | ✅ 合规 |
| P431 编号闸门 | P740 已查未占用（grep ^P740_ 0 命中） | ✅ 合规 |
| 根目录白名单 | data/memory（已存在）/data/memory_archive（data 下子目录——白名单内） | ✅ 合规 |

## 五、可验证设计（验收标准——"不能假装通"）

| 验收项 | 场景 | 验证方法 | 通过标准 |
|--------|------|----------|----------|
| 去重生效 | 两轮感知产生同型操作事件（同 source+同内容） | 触发归并后读 long_term.json | 合并为一条（last_updated 更新——条目数不增）——日志 `[P740] 去重: mem_XXXX 合并 N 条` |
| 冲突解决 | 感知批次操作"打开文件A" vs 状态聚合"操作完成——关闭文件A"（同主题矛盾） | 配置 conflict_resolve=priority（状态>感知） | 归并后条目=状态聚合版本——conflict_resolved=true——日志 `[P740] 冲突: 以 状态聚合 为准` |
| 淘汰过期 | 条目 last_updated 超 retention_days | 模拟改旧条目时间戳→触发归并 | 条目移入 memory_archive（原库消失）——日志 `[P740] 淘汰: mem_XXXX → memory_archive` |
| 跨会话更新 | 会话 1 写入操作记忆→会话 2 启动归并 | 两会话（重启系统——buffer 清零） | 会话 2 归并读到会话 1 条目（last_updated 更新/新条目追加）——长期记忆跨会话保持——日志 `[P740] 更新: mem_XXXX` |
| 消费端生效 | 训练批次含 memory_entries 键/状态摘要含长期模式 | 批次键检查+状态摘要文本 | 训练批次出现 memory_entries（非空）——状态摘要含"长期操作模式"段 |
| 零回归 | 配置 enabled=false（默认） | 系统启动+训练正常 | 无归并运行（无 [P740] 日志）——训练/状态/情感行为不变 |

## 六、结论

**✅ P740 inbox 归并映射设计交付（可落地——非实现）**：
1. **现状盘点**：感知/状态/情感=会话内（批次/内存）——**跨会话无语义长期记忆**（仅训练权重+trunk loss 历史）——缺口明确
2. **事实源**：新建 `data/memory/long_term.json`（归并后唯一权威——训练/状态消费）——感知批次=inbox（待归并）
3. **归并机制**：去重（语义特征阈值——复用 P735 encode_semantic_hidden）/冲突（配置优先级——状态>感知>情感）/淘汰（retention_days→memory_archive 归档）/更新（原子写回）——触发复用 P734 AutonomousTrigger
4. **接入点**：IntegrationOrchestrator 服务注册（P145 合规）+ 训练管线/状态聚合双消费——复用现有机制（P326）
5. **配置化**：configs/services/memory/inbox_merge.yaml（第二层 P372）——enabled 默认 false（零回归）
6. **可验证**：五类验收场景（去重/冲突/淘汰/跨会话/消费端）——日志原始行+库状态双证据——不假装通

**下一步（实施条件）**：按设计实现归并服务（挂 Orchestrator）——启用配置——实证验收五场景——文档续 P 编号。
