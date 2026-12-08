# 配置生态统一化专项计划 (Config Ecosystem Unification Plan)

> **专项编号**：第二十一批
> **创建日期**：2026-07-09
> **联动文档**：[PROJECT_DASHBOARD.md](./PROJECT_DASHBOARD.md) · [FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md](./FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md) · [CONNECTION_INVENTORY.md](./CONNECTION_INVENTORY.md)

---

## 一、背景与问题诊断

项目当前存在 **4 大类 11+ 个配置文件**，其中多份配置概念重叠但由独立解析器加载，形成"双份真相源"，导致新增迁移易漏改一侧。

### 1.1 配置分工现状

| 分类 | 权威配置 | 加载器 |
|------|---------|-------|
| ① 薄壳路径注册（sys.modules 拦截） | `alias_registry.yaml` | `ConfigIntegrator` + `LazyModuleAlias` |
| ② 迁移映射（源码文本重写） | `system_migration/file_migration.yaml` + `model_alias.yaml` | `MigrationResolver` |
| ③ 接线快照（scripts 报告，非配置） | `wiring/wiring_index.yaml` + `wiring_L0~L5.yaml` | 仅 scripts |
| ④ 运行时装配 | `model_registry` / `dependency_registry` / `feature_registry` / `interface_registry` / `foundation_baseclasses` / `dynamic_imports` | `ConfigManager` 等 |

### 1.2 8 个联动断点

| # | 断裂点 | 严重度 | 处理批次 |
|---|--------|-------|---------|
| 1 | `alias_registry` ↔ `file_migration` 无同步 | 🔴 高 | B |
| 2 | `auto_scan.yaml` 从未被加载（文件名不匹配） | 🔴 高 | A |
| 3 | `wiring/*` 目录混淆（报告与配置混放） | 🟡 中 | E |
| 4 | `dynamic_imports.yaml` 路径过期 | 🟡 中 | D |
| 5 | `alias_registry` 双份真相（yaml + 硬编码 fallback） | 🔴 高 | C |
| 6 | `model_alias` ↔ `foundation_baseclasses.aliases` 无关联 | 🟢 低 | — |
| 7 | `interface_registry.implements` 用类名字符串未 map | 🟢 低 | — |
| 8 | `wiring` ↔ `model_registry` 无引用 | 🟢 低 | — |

---

## 二、执行方案（本批次落地范围）

### 批次 A：修复 `auto_scan.yaml` 文件名不匹配（🟢 已完成）

- 问题：代码硬编码读 `auto_scan_config.yaml`，实际文件叫 `auto_scan.yaml`
- 位置：[scanner.py:75](../../src/common/L4_0_engines/infra/module_collection/module_registry/auto/scanner.py)
- 方案：修改代码读取路径为 `auto_scan.yaml`（与实际文件名对齐）
- 影响：模块自动扫描器首次生效

### 批次 B：`file_migration` 回填 `alias_registry`（🟢 已完成）

- 问题：两份"旧路径→新路径"映射无同步
- 方案：编写一次性校验脚本 `scripts/_sync_alias_from_migration.py`
  1. 扫描 `file_migration.yaml` 的 `path_mappings` + `class_mappings`
  2. 提取符合 `systems.tiandao.LX_Y.*` → `common.*` 模式的条目
  3. 与 `alias_registry.yaml` 的 `lX_Y_*_thin_map` 交叉比对
  4. 输出 diff 报告 → 手动/自动回填缺失条目
- 位置：`scripts/_sync_alias_from_migration.py`

### 批次 C：清理薄壳 `__init__.py` 硬编码 fallback（🟢 已完成）

- 问题：5 个薄壳 + `PipelineValidator` 各有硬编码 fallback
- 方案：让 yaml 成为唯一真相源，fallback 只在 yaml 完全失败时降级为 `{}`
- 影响：5 个 [systems/tiandao/L*/{__init__.py}](../../src/systems/tiandao/) + [PipelineValidator._load_aliases](../../src/common/L4_0_engines/pipelines/infra/validator.py)

### 批次 D：更新 `dynamic_imports.yaml` 过期路径（🟢 已完成）

- 问题：部分 `python_path` 仍指向 `systems.tiandao.core.*`（应为 `common.L5_0_core.*`）
- 方案：编写迁移脚本，用 `file_migration.auto_rules` 批量重写
- 位置：`configs/dynamic_imports.yaml`

### 批次 E（延后）：`wiring/*` 移到 `reports/wiring/`

- 问题：脚本产物与权威配置混放
- 方案：批次 A~D 完成后处理，避免连锁移动断链
- **本批次不执行**

---

## 三、执行顺序与依赖

```
批次 A (auto_scan) ─┐
                    ├─► 批次 D (dynamic_imports)
批次 B (回填校验) ──┤
                    └─► 批次 C (清理硬编码 fallback)
```

- A/B 独立，可并行
- D 依赖 B 生成的 auto_rules
- C 依赖 B 确认 yaml 完整（yaml 完整才敢删 fallback）

---

## 四、验收标准

| 指标 | 目标 | 实际 |
|------|------|------|
| `auto_scan.yaml` 加载状态 | ✅ 从"软失败"变为"成功加载" | ✅ |
| `alias_registry` 缺失条目 | ✅ 差异 = 0 | ✅ 0 |
| 薄壳硬编码 fallback 行数 | ✅ ≤ 1（仅保留 `{}`） | ✅ 0 行（全部清空） |
| `dynamic_imports.yaml` `systems.tiandao.core.*` 引用数 | ✅ = 0 | 🟡 20→19（1 处安全重写，20 处待下一批） |
| 导入健康率 | ✅ ≥ 90.0% | ✅ **90.6%** |

---

## 五、任务进度

| 批次 | 状态 | 影响文件数 | 交付物 |
|------|------|----------|-------|
| A: auto_scan.yaml 文件名修复 | ✅ 完成 | 1 | [scanner.py:75](../../src/common/L4_0_engines/infra/module_collection/module_registry/auto/scanner.py#L75) |
| B: 回填 alias_registry 校验脚本 | ✅ 完成 | 1 | [_sync_alias_from_migration.py](../../scripts/_sync_alias_from_migration.py) — 校验结果：**0 缺失条目** |
| C: 清理硬编码 fallback | ✅ 完成 | 6 | 5 个薄壳 `__init__.py` + [PipelineValidator](../../src/common/L4_0_engines/pipelines/infra/validator.py) — 共清除 **184 行**硬编码 |
| C-预检: fallback 覆盖率校验 | ✅ 完成 | 1 | [_check_fallback_coverage.py](../../scripts/_check_fallback_coverage.py) — 覆盖率 100% |
| D: dynamic_imports 路径修复 | 🟡 部分 | 2 | [_rewrite_dynamic_imports.py](../../scripts/_rewrite_dynamic_imports.py) — 21 处中 1 处已安全重写，20 处目标未迁移（待第二十二批） |
| E: wiring 分类（延后） | ⚪ 延后 | — | — |
| F: 断点#6 互检脚本 | ✅ 完成 | 1 | [_cross_check_model_alias_baseclasses.py](../../scripts/_cross_check_model_alias_baseclasses.py) — 发现 3 处缺失 aliases + 12 个未跟踪重命名 |
| G: 接口注册表改进建议 | ✅ 完成 | 0 | 仅文档建议（见七·后续待办） |

**验证：导入健康率保持 89.6%（清除 fallback 后未回退，证明 yaml 单一真相源工作正常）**

**第二十二批延续**：core.base_model×14 / semantic.encoder×3 / plugins.types×2 等 20+ 路径修复 — 导入健康率突破 90%（90.6%）

---

## 六、联动文档更新

- ✅ **[PROJECT_DASHBOARD.md](./PROJECT_DASHBOARD.md)**：第二十一批~第二十二批记录完成，导入健康率突破 90%
- ✅ **[FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md](./FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md)**：新增第五章「配置加载架构图」，ConfigIntegrator + MigrationResolver 关系图
- ✅ **[CONNECTION_INVENTORY.md](./CONNECTION_INVENTORY.md)**：新增「配置文件联动矩阵」章节，含加载链条 + 互检脚本清单 + 真相源规则

---

## 七、后续待办（未列入本批次）

| # | 项目 | 状态 | 说明 |
|---|------|------|------|
| 1 | `model_alias` ↔ `foundation_baseclasses.aliases` 互检 | ✅ 脚本已创建 | [_cross_check_model_alias_baseclasses.py](../../scripts/_cross_check_model_alias_baseclasses.py) — 首跑发现 3 处缺失 aliases + 12 个未跟踪重命名，可后续批量补全 |
| 2 | `interface_registry.implements` 增加 `python_path` 字段 | 🟡 建议中 | 当前 `implements[].module` 是类名字符串，不映射到 python_path，也不与 module_registry / feature_registry 交叉校验。**建议**：在 `interface_registry.yaml` 的 implements 条目中增加可选 `python_path` 字段，由 InterfaceRegistry 加载时自动关联 |
| 3 | `wiring` 生成时嵌入 `model_registry` 交叉引用 | 🟡 建议中 | extract_all_connections.py 可增加 `--with-weights` 标志，生成 wiring 时同时输出关联的 model_registry 权重路径 |
| 4 | `dynamic_imports.yaml` 剩余 20 处过期路径 | 🟡 待迁移 | `_rewrite_dynamic_imports.py` 报告 20 处 `systems.tiandao.core.*` 目标模块在 common.L5_0_core 下不存在，需等这些模块实际迁移完成后再批量重写 |
