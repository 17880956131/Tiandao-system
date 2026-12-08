# configs/ 配置盘点与归类清单

> 生成日期: 2026-07-06
> 盘点范围: configs/ 全目录
> 方法: 文件普查 + 代码引用交叉验证 + 逐文件来源调查

---

## 一、总览

| 区域 | 文件数 | 说明 |
|------|:---:|------|
| configs/ 根活跃配置 | 54 | 被代码真实读取的配置 |
| configs/layers/ | 88 | 分层装配配置（活跃） |
| configs/wiring/ | 27 | 接线图/迁移映射（活跃） |
| configs/systems + resources + 其他子目录 | ~45 | 各子系统配置（活跃） |
| **configs/_generated/** | **5** | **报告产物（脚本再生成，本轮迁入）** |
| configs/archive/ | 84 + 6 | 历史归档（modules_old 75 + migration_old 9 + 本轮 6） |

---

## 二、本轮归档明细（2026-07-06）

### 2.1 报告产物 → configs/_generated/（5 个，可再生）

这些不是配置，是扫描脚本的**输出产物**，原先写死在 configs/ 根目录污染配置区。已迁入 `_generated/` 并同步修正生成脚本的读写路径。

| 文件 | 生成脚本 | 用途 |
|------|---------|------|
| connection_graph.json | scan_connections.py | 全仓连接/接线图 |
| import_health.json | check_import_health.py | import 健康扫描结果 |
| l4_systems_wiring.json | extract_l4_wiring.py | L4/systems 接线抽取 |
| project_dashboard.json | 扫描器聚合 | 项目仪表盘快照 |
| runtime_topology.json | trace_runtime_imports.py | 运行时 import 拓扑 |

**再生成命令**（路径已更新到 `_generated/`）：
```bash
python scripts/scan_connections.py        # → configs/_generated/connection_graph.json
python scripts/check_import_health.py      # → configs/_generated/import_health.json
python scripts/extract_l4_wiring.py        # → configs/_generated/l4_systems_wiring.json
python scripts/trace_runtime_imports.py    # → configs/_generated/runtime_topology.json
```

### 2.2 死配置 → archive/dead_orphan_20260706/（2 个）

| 文件 | 类型 | 判定依据 |
|------|------|---------|
| model_capability_map.yaml | 完全孤儿 | 无索引、无代码消费、头注宣称的消费者(ModelArchitectureBuilder/DistillationTrainer/OllamaTeacherAdapter)不存在 |
| research_integrations.yaml | 过期存档 | 自述 `status: dead_code_removed`，记录已删死代码的接线意图，仅被 wiring 存档互引 |

### 2.3 仅索引未消费 → archive/indexed_unconsumed_20260706/（4 个）

这些是**手写设计意图配置**，登记在 tiandao_system.json 的 imports 且被 preflight 存在性校验，但**内容零代码消费**（无任何 .py 读取）。已归档并从 imports 移除（同步避免 preflight FAIL）。

| 文件 | 用途 | 未来处置 |
|------|------|---------|
| model_storage.yaml | 模型存储路径/Ollama/权重格式 | 若接线模型存储管理器则恢复 |
| orchestrator_registry.json | 统一训练编制器组件注册 | create_unified_orchestrator 有 config_path 形参可加载，未接线 |
| web_ui.yaml | Web 控制台 UI 配置 | 若启用 web 服务则恢复 |
| jepa_world_model_config.yaml | JEPA 世界模型超参 | 若接线 JEPA 世界模型则恢复 |

---

## 三、还原方法

**报告产物**：重跑对应脚本即可再生成（见 2.1）。

**死配置/仅索引未消费**：
```bash
# 从归档区移回
Move-Item configs/archive/indexed_unconsumed_20260706/<文件> configs/
# 若是 imports 索引类，需在 configs/tiandao_system.json 的 imports 段恢复对应条目
```

---

## 四、判定原则

| 分类 | 特征 | 处置 |
|------|------|------|
| 活跃配置 | 被 .py 代码读取内容 | 保留在 configs/ |
| 报告产物 | 脚本生成、可再生、无运行时依赖 | 迁 _generated/ + 改脚本路径 |
| 完全孤儿 | 无索引、无消费、无引用 | 归档 dead_orphan |
| 过期存档 | 自述已废弃/记录死代码 | 归档 dead_orphan |
| 仅索引未消费 | 仅 imports 索引 + preflight 存在校验，内容零消费 | 归档 indexed_unconsumed + 清 imports |

---

## 五、子目录深度盘点（wiring/ 与 layers/）

### 5.1 configs/wiring/（27 个）— 接线分析产物区

逐文件核实生成来源后确认：**26 个是分析脚本的产物，仅 1 个是运行时手写配置**。

| 文件 | 性质 | 生成/消费 |
|------|------|-----------|
| **wiring_groups.yaml** | ✅ 运行时手写配置 | tool_integration.py + group_loader.py 读取（tool_integrations 接线） |
| wiring_index.yaml | 报告产物 | extract_all_connections.py 生成，多脚本读回 |
| wiring_L0~L5.yaml / wiring_unknown.yaml | 报告产物 | extract_all_connections.py 生成（分层接线快照） |
| wiring_breakpoints.yaml | 报告产物 | _scan_wiring_breakpoints.py 生成 |
| ab_classification.json | 报告产物 | classify_wiring_ab.py 生成 |
| diffraction_report.json | 报告产物 | diffraction_analysis.py 生成 |
| deletion_impact.json | 报告产物 | deletion_impact_check.py 生成 |
| logic_inventory.json | 报告产物 | extract_logic_inventory.py 生成 |
| name_migration_map.json | 报告产物 | build_name_migration.py 等生成 |
| second_recovery.json / second_verified.json | 报告产物 | second_recovery.py / apply_second_recovery.py 生成 |
| concepts/（10 个） | 报告产物 | _extract_concept_wiring.py / _scan_deposit_needs.py 生成 |

**判定**：wiring/ 本质是"接线治理工具链的产物区"，与 `_generated/` 同类。但**命名清晰、脚本路径互依紧密**（10+ 脚本读写 `configs/wiring/*`），整体保留不动，仅标注性质。唯一的运行时配置 `wiring_groups.yaml` 混在其中——它是接线数据化的中央配置，功能正常，保留原位。

**若未来整理**：可将报告产物统一到 `wiring/_reports/`，`wiring_groups.yaml` 提到 wiring/ 顶层，但需同步改 10+ 脚本路径，风险较高，暂不动。

### 5.2 configs/layers/（88 个）— 分层装配配置（全活跃）

顶层 7 个索引（layer1~6 + layers.yaml）全部被 .py 读取；子目录 81 个是被顶层索引**间接加载**的组件定义。

**运行时消费者**（多处）：
- `pipelines/infra/scheduler.py` → `layer5_engines.yaml`
- `infra/architecture/evolver.py` → `layer5_engines.yaml`
- `cognitive/orchestrators/rsi_orchestrator.py` → `layer5_engines.yaml`
- `L5_1_system/tiandao_system.py` → `layer6_runtime/_system_mount.yaml`
- `unified/pipeline/loader.py` → `layer5_engines.yaml`

**判定**：全活跃，不动。子目录文件虽单独看"无直接 .py 引用"，但通过顶层索引 yaml 被装配系统加载，属正常的两级配置结构（索引 + 组件）。

---

## 六、configs/ 最终分区地图

```
configs/
├── <54 个根活跃配置>        运行时直接读取（system.yaml/path_registry.yaml/...）
├── layers/      (88)        分层装配配置（索引+组件，全活跃）
├── wiring/      (27)        接线治理产物区（26产物 + 1活跃 wiring_groups.yaml）
├── systems/     (12)        各子系统配置
├── resources/   (8)         资源配置
├── _generated/  (5)   ★本轮 报告产物（脚本再生成，不污染配置区）
├── archive/               历史归档
│   ├── modules_old/         (75) 旧模块配置
│   ├── migration_old/       (9)  旧迁移配置
│   ├── dead_orphan_20260706/       (2) ★本轮 完全孤儿+过期存档
│   └── indexed_unconsumed_20260706/(4) ★本轮 仅索引未消费
└── <其他单文件配置>
```

---

## 七、验证

```
tiandao_system.json 有效 JSON，imports 剩余 28 键
4 个仅索引未消费配置已从 imports 移除
verify_integration → ALL CHECKS PASSED
```
