# P516 src 目录金字塔沉积违规诊断专项（目录混乱根因 + 量化清单 + 治理成本）

> 积木编号：P516 ｜ 状态：Phase 1+2 存量治理完成（R5 零引用空壳删除 14 处 + 低引用薄壳治理 11 处，基线 138→124）｜ 日期：2026-10-04（诊断）/ 2026-10-08（门禁落地 + Phase 1+2 治理）
> 关联：规则7（金字塔沉积原则）、规则36（目录分类法冻结）、规则F（功能查重）、P168（代码长度治理）
> 来源：用户"根据相关规范，为什么源代码文件夹里面的文件夹目录变得这么混乱"

## 一、背景

用户质疑 src/ 目录结构混乱，要求对照项目规范（金字塔沉积原则 + 目录命名三法则）诊断根因。本文档给出量化违规清单 + 根因因果链 + 治理成本评估。

## 二、量化违规清单（脚本扫描，绝对路径 `src/`）

### 规模

- **src 目录总数 2214 个**
- **深层嵌套 63 个**（超规范「源码 ≤6 层」硬约束）

### 第一类：深层嵌套（63 个，最深 10 层）

| 深度 | 代表目录 | 问题 |
|------|---------|------|
| 10 | `L4_1_models\world_model\component_set\physics\freq\pinn\world\physics\freq` | `physics\freq` 出现两次 |
| 9 | `L4_1_models\components\physics\freq\pinn\world\physics\freq` | 同上 |
| 8 | `L4_1_models\multimodal\concept\graph\fusion\cross\modal` | 6 词概念拆成 6 层 |
| 7 | `L4_0_engines\cognitive\language\consciousness\language\consciousness` | `language\consciousness` 重复两层 |
| 7 | `L4_0_engines\language\chinese\glyph\chinese\glyph` | `chinese\glyph` 重复两层 |
| 7 | `L4_0_engines\cognitive\pe_field\pe\field\cognitive` | `pe_field` 的下划线也被拆 |

### 第二类：位置词/层级词目录名（约 26 个真正违规）

| 类型 | 目录 | 问题 |
|------|------|------|
| 冗余后缀 | `L2_0_tools\tools_core`、`tools_top`、`L3_0_base\vision_core`、`L4_0_engines\api\core_modules` | `core`/`top`/`modules` 是层级词不是功能词 |
| 位置词 | `L2_0_tools\simple`、`training\extraction\other`、`cognitive\simple` | 位置/策略描述，非功能概念 |
| `\core` 泛滥 | `cognitive\core`、`hardware\core`、`vision\core`、`components\*\core`、`world_model\*\core`（约 20 个） | 同层级 `core/` 冲突，不知归属 |

> 注：`common`、`L5_0_core`、`L3_0_base\base` 是分层分类法/金字塔沉积的规范命名，不属违规。

### 第三类：重复嵌套（隔层重复，含在第一类中）

`language\consciousness\language\consciousness`、`physics\freq\...\physics\freq`、`chinese\glyph\chinese\glyph` —— 是「下划线压扁的目录路径」被机械拆目录后**去重失败**的产物。

### 第四类：同概念多目录重复（功能查重缺失）

`knowledge` vs `knowledge_graph`（同层两个）、`L2_0_tools\engines\knowledge` vs `L2_0_tools\knowledge`（跨层重复）、`L2_0_tools\infra\storage\unified\storage`（storage 重复）。

## 三、根因因果链（4 条）

1. **规范迟到**：金字塔沉积（规则7）+ 目录命名三法则是治理专项（P168/P326）时期才固化的；固化前大量目录按「文件名越长越详细」旧习惯建，把概念全塞进 `language_consciousness_alignment.py` 长文件名。
2. **机械拆分无去重无上限**：规则 7.3「文件名 ≥3 词拆目录」落地成「每个下划线拆一级」，且不做「拆分后父级是否已存在」去重——`language_consciousness` 拆成 `language\consciousness` 后又嵌套一遍变 4 层重复；「继续向下沉积」无层数上限，产出 10 层。
3. **存量冻结豁免**：规则 36「历史存量违规仅告警不阻断」给历史混乱发豁免牌，不再回溯治理。
4. **门禁漏检**：`check_directory_redundancy.py` 报告 0 违规，但实际 63 个超 6 层 + 26 个位置词目录——脚本只查「父目录名==子目录名」一种紧邻冗余，漏掉深层嵌套、隔层重复、位置词命名、同概念重复。

## 四、治理成本评估

| 类别 | 数量 | 治理动作 | 成本 | 风险 |
|------|------|---------|------|------|
| 深层嵌套 63 个 | 63 | 移动文件 + 改全部 import + 改配置 python_path | **高** | import 链断裂、循环依赖、module_registry 失效，需逐模块迁移 + 全量回归 |
| 位置词目录 26 个 | ~26 | 改名 + 全局 import 更新 + 配置同步 | **中** | 中（改名影响面大但可控） |
| 同概念重复 | 数处 | 合并目录 + 功能查重裁决 | **高** | 需先确认两个目录的功能是否真重复，避免误合并 |
| 门禁增强 | 1 个脚本 | 扩展 `check_directory_redundancy.py` 覆盖四类 + 基线冻结 | **低** | 几乎无（防止新增，最优先） |

## 五、结论与建议

1. **最优先（低成本）**：增强 `check_directory_redundancy.py` 门禁，覆盖「深层嵌套(>6)/位置词目录名/隔层重复嵌套/同概念重复」四类，接入基线冻结（对齐规则36/37/39 的防复发门禁模式）——先堵住新增，避免混乱继续扩大。
2. **存量治理（高成本，分批）**：63 个深层嵌套 + 26 个位置词目录，按脑区/模块分批重构，每批迁移后跑 `architecture_audit.py` + 全量 import 验证；不可一次性批量改（import 链断裂风险极高）。
3. **诚实边界**：存量 2214 目录里，深层嵌套/位置词/重复概念多为历史包袱，重构收益是"结构清晰 + 规则合规"，但**不改变运行时功能**；需用户判断是否值得投入治理成本，还是先冻结门禁只防新增。

## 六、方法论沉淀

- **规范迟到 + 机械执行 + 冻结豁免 + 门禁漏检** 四因素叠加，是"目录/文件结构混乱"这类历史包袱的通用形成路径。
- **门禁脚本必须覆盖与规范同构的检测维度**：规则 7 有 6+ 条禁止项，但检测脚本只查 1 条，必然漏检——门禁覆盖率要与规范条款一一对应。
- **"下划线→目录"的拆分必须带去重**：拆 `a_b_c` 前先判断 `a/b` 是否已存在，避免 `a\b\a\b` 重复嵌套。

## 七、存量治理进度（分批执行记录）

### Phase 1：R5 零引用空壳删除（2026-10-08）

**治理策略**：基于"refcnt × init_type"画像矩阵，优先处理零引用空壳——风险最低、收益最大。

**画像矩阵**（32 处 R5 违规按引用数×init 类型分布）：

| refcnt | 数量 | 处理策略 |
|--------|------|---------|
| 0（零引用空壳） | 14 | 可安全删除（本 Phase 处理） |
| 1-8（低引用薄壳） | 12 | 改名/合并（Phase 2 处理） |
| 22-65（高引用核心） | 4 | 需架构判断（Phase 3 处理） |
| 2（whole_brain/core 架构薄壳） | 1 | 应豁免（误判） |
| 不存在（stale 基线项） | 1 | 待基线清理 |

**严格验证**（4 道防线均通过才删）：
1. 完整 dotted path 全文搜索 = 0
2. 子模块路径搜索（`X.Y.core.something`）= 0
3. 属性访问搜索（`X.Y.core.`）= 0
4. 父 `__init__.py` 内相对 import（`from .core`）= 0

**已删除 14 处**（R5: 32→18；连带 R4: 17→16，因嵌套深度减少）：

| 序号 | 路径 | init_type | 附带操作 |
|------|------|-----------|---------|
| 1 | `L2_0_tools/simple` | empty | 清理 `L2_0_tools/__init__.py` 死引用 `from .simple.resource.simple_resource_loader`（指向不存在模块） |
| 2 | `L4_0_engines/cognitive/core` | reexport | — |
| 3 | `L4_0_engines/hardware/core` | docstring-only | — |
| 4 | `L4_0_engines/modeling/weights/module` | empty | — |
| 5 | `L4_1_models/cognitive/simple` | no-init | — |
| 6-12 | `L4_1_models/world_model/component_set/{alignment,alignment/multi,cognitive,cognitive/self,perception,physics,physics/freq/pinn}/core` | reexport | 镜像目录 `components/` 持权威实现，`component_set/` 是历史复制 |
| 13-14 | `L4_1_models/world_model/models/{closed/loop,lecun}/core` | empty/reexport | — |

**验证结果**：
- `architecture_audit.py`：CRITICAL=0, ERROR=0（唯一 WARNING 是与本任务无关的 `whole_brain_system_init.py` 长度问题）
- 18 个父级模块 import 测试：PASS 18/18, FAIL 0/18
- 门禁 `--check`：新增违规 0，已修复 15（R5 14 + R4 1）

**方法论沉淀**：
- **画像矩阵优先**：32 处违规按 refcnt×init_type 分桶后，零引用空壳（44%）是最优首批治理对象——风险最低、收益最大、可一次性完成。
- **多维度验证**：直接引用 + 子模块 + 属性访问 + 父 init 相对引用 四道防线，避免 Win 路径分隔符 bug 漏检。
- **架构薄壳误判**：`whole_brain/core/` 这种"魂层重导出聚合点"被 R5 误判为位置词违规——后续应把"__init__.py 仅含 from import 重导出且父目录是品牌层"加入 R5 豁免白名单。

### Phase 2：R5 低引用薄壳治理（2026-10-08）

**治理策略**：12 处低引用薄壳按引用数×init 类型分批治理，每批后必跑 `architecture_audit.py` + 关键 import 测试。不可一次性批量改（import 链断裂风险）。

**治理清单**（11 处真违规 + 1 处豁免）：

| 序号 | 路径 | refcnt | init_type | 处理 |
|------|------|--------|-----------|------|
| 0 | `whole_brain/core` | 2 | reexport | **豁免**（魂层重导出聚合点，加入 R5 白名单） |
| 1 | `L2_0_tools/training/extraction/other` | 1 | empty | 改名 `model_formats/` |
| 2 | `L4_0_engines/agents/strategy/core` | 1 | empty | 双扁平 `core_strategy_engine.py`（同时消 R5+R6） |
| 2' | `L4_0_engines/agents/init/strategy` | 1 | empty | 双扁平 `init_strategy_engine.py`（同上） |
| 3 | `L4_0_engines/vision/core` | 8 | empty | 改名 `algorithms/` |
| 4-1 | `L4_1_models/components/alignment/core` | 2 | reexport | 上移 `alignment/base_model.py` |
| 4-2 | `L4_1_models/components/alignment/multi/core` | 2 | reexport | 上移 `alignment/multi/base_model.py` |
| 4-3 | `L4_1_models/components/cognitive/core` | 2 | reexport | 上移 `cognitive/base_model.py` |
| 4-4 | `L4_1_models/components/cognitive/self/core` | 2 | reexport | 上移 `cognitive/self/base_model.py` |
| 4-5 | `L4_1_models/components/perception/core` | 2 | reexport | 上移 `perception/base_model.py` |
| 4-6 | `L4_1_models/components/physics/core` | 2 | reexport | 上移 `physics/base_model.py` |
| 5 | `L4_1_models/components/physics/freq/pinn/core` | 2 | docstring-only | 上移 `pinn/base_model.py` |
| 6 | `L5_1_system/core` | 2 | docstring-only | 改名 `runtime/` |

**R5 规则增强**（防复发门禁）：
- 新增 `R5_SOUL_REEXPORT_PARENTS = {"whole_brain", "systems"}` 豁免父目录集合
- 新增 `is_soul_reexport_shell(init_path)` AST 解析函数，判定 `__init__.py` 是否仅含重导出（ImportFrom/Import/Expr(docstring)/Assign(__all__)），无 class/def/控制流等业务实现
- `scan_r4_deep_nesting` + `scan_r6_cross_level_duplicate` 同步加入 `__pycache__` 过滤（治理过程中临时缓存目录误报）

**批次治理详情**：

| 批次 | 操作 | 引用方修改 |
|------|------|-----------|
| 1 | `other/` → `model_formats/` | `infra/extraction/factory.py` 1 处 |
| 2 | `core/strategy/engine.py` → `core_strategy_engine.py`<br>`init/strategy/engine.py` → `init_strategy_engine.py` | `L5_2_services/core/strategy/engine/evaluator.py` + `whole_brain_system_init.py` line 355 + `module_registry/097_*.yaml` + `wiring_sinking.yaml` |
| 3 | `vision/core/` → `vision/algorithms/` | `L5_2_services/strip/rcnn/detector_adapter.py` 3 处 + `L5_2_services/block/guided/optical/flow.py` 4 处（删 `BlockSegmenter as _BlockSegmenter` 死引用）+ `color_block/_types.py` 注释 + 7 个 wiring/registry/logic 文档 |
| 4 | 6 个 `base_model.py` 上移到父目录 | 15 个子模块相对 import `..core.base_model` → `..base_model`（pde/newtonian/mujoco/supervised/vision/hierarchical/energy/optical/causal/attention/jepa/state/depth/multi/model/feature）+ `alignment_ensemble.py` line 9 |
| 5 | `pinn/core/base_model.py` → `pinn/base_model.py` | `pinn/world/model.py` line 31 相对 import `..core.base_model` → `..base_model` |
| 6 | `L5_1_system/core/` → `L5_1_system/runtime/` | 7 个配置/文档：`wiring_index.yaml`（2 处）+ `alias_registry.yaml` + `module_registry/_index.yaml` + `138_common_L5_1_system_core.yaml`（8 处）+ `brain_regions/decision.yaml` + `LOGIC_L5.md` + `P145_独立模块与训练孤岛根治方案.md` |

**module_registry 同步登记**（补 P516 之前历史遗漏，3 处）：
- `common.L4_0_engines.vision.algorithms.yolo.visual.encoder` → `099_common_L4_0_engines_vision.yaml` 追加 `yolo_visual_encoder`
- `common.L4_1_models.components.alignment.multi.base_model` → `222_common_L4_1_models_whole_brain_components.yaml` 追加 `alignment_multi_base_model`（桩类占位，enabled=false）
- `common.L4_1_models.components.cognitive.self.base_model` → 同上文件追加 `cognitive_self_base_model`（死壳，enabled=false）

**验证三连结果**：
- `architecture_audit.py`：CRITICAL=0, ERROR=0（治理前 3 个 REG-001 已全部修复）
- 门禁 `check_directory_redundancy.py --check`：基线 124 = 当前 124，**新增违规 0 处**
- 15 个改名后模块 import 测试：PASS 15/15, FAIL 0/15（覆盖 6 批次全部改名路径）

**方法论沉淀**：
- **AST 解析优于正则**：R5 魂层重导出薄壳豁免最初用正则误判多行 docstring，改用 `ast.parse` + 顶层节点类型判定（仅允许 ImportFrom/Import/Expr(docstring)/Assign(__all__)），准确识别"无业务实现"的纯重导出薄壳。
- **临时目录过滤**：批量改名过程中产生的 `__pycache__` 被 R4/R6 误报新增违规，治理脚本必须在 `os.walk` 时通过 `dirs[:] = []` 剪枝，不能只跳过当前层。
- **批次隔离验证**：每批次治理后必跑 audit + 关键 import 测试，发现死引用（如 `BlockSegmenter as _BlockSegmenter`）立即清理，避免积压到最后难以定位。
- **双重违规一次性消**：`agents/strategy/core/strategy/engine.py` 同时是 R5（位置词 `core/`）+ R6（`strategy/core/strategy/` 隔层重复），扁平化为 `core_engine.py` 一并消除。
- **桩类 enabled=false 登记**：历史遗留的 `class BaseXxxModel: pass` 桩类，audit 因含 class 定义而报 REG-001；补登记时显式标注 `auto_registered: false` + `enabled: false` + `priority: 0` + description 注明"桩类占位"，不参与运行时装配。

**规则修正记录**（2026-10-08，对齐 AGENT_RULES v5.0）：
- 批次 2 原方案 `core_strategy_engine.py`（3 词）+ `init_strategy_engine.py`（3 词）违反「文件名 ≤2 词」禁令。
- 修正为 `core_engine.py` + `init_engine.py`（父目录 `strategy/` 已表达语义，去冗余词）。
- 影响文件：evaluator.py 注释+import、whole_brain_system_init.py line 355、method.py 注释、097 yaml（4 处）、wiring_sinking.yaml。
- 验证三连复跑：audit CRITICAL=0/ERROR=0，门禁 124=124 无新增，py_compile + import 全通。
- **教训**：扁平化时不能只看 R5/R6 位置词与隔层重复，必须同步检查「文件名 ≤2 词」规则——治理不能引入新违规。

### Phase 3-7 待治理清单

| Phase | 范围 | 数量 | 风险 |
|-------|------|------|------|
| 3 | R5 高引用核心（22-65 ref） | 4 | 高（需架构判断，部分可能豁免） |
| 4 | R6 隔层重复嵌套 | 77 | 高（需逐个扁平化） |
| 5 | R4 深层嵌套 | 15 | 高（移动文件+改 import） |
| 6 | R3 多词压扁 | 5 | 中 |
| 7 | R7 同概念重复 | 21 | 高（需功能查重裁决） |
