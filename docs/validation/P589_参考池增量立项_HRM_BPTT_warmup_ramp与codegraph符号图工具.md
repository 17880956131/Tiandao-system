# P589 参考池增量立项：HRM-Text BPTT warmup ramp + codegraph 符号图工具

> 任务4（四连批最后一项）整合收口专项。编号 P589（allocate --next 已确认）。
> 两个并行子包交付后，由整合者做：HRM 引擎接线评估 + 汇总验证 V1-V5 + 本文档 + git 统一提交。
> 真源规则：`PROJECT_RULES.md`；P145 禁止独立模块/训练器/验证脚本；P363 配置化优先；P168 Mixin 扩展。

---

## 一、背景

P584 保留清单中两条增量点，P211 仅作设计思想参考、不抄源码：

1. **HRM-Text（仅补增量 BPTT warmup ramp）**：循环/递归深度早期只反传最后 N 步，随训练步数线性拉长到全深度，缓解 16GB Intel Arc 上 recurrent_wrapper 反传显存压力。PrefixLM / multipack / H-L 双层嵌套一概不借。
2. **codegraph（保留深读符号图）**：扫描 `src/` 构建符号级调用图落 SQLite，提供 blast-radius（改某符号前先查谁依赖它），给 P561 活性链 L3 接线层 / L5 消费层"谁消费了谁"补静态代码侧实证。

P211 第三方参考池：只参考设计思想，不集成源码。

---

## 二、子包一：HRM-Text BPTT Warmup Ramp

### 2.1 实现

`RecurrentTransformerWrapper`（`src/common/L4_1_models/transformer/recurrent_wrapper.py`）新增：

- `__init__` 新增 `bptt_warmup: Optional[Dict]`（默认 None → disabled，行为与原逐位一致）；
- `set_global_step(step)`：训练引擎注入当前全局步数；
- `_compute_bptt_retained_depth(current_num_loops)`：按 global_step 计算保留反传深度；
- `get_bptt_warmup_config()`：调试/监控接口；
- `forward()` 循环体在保留边界处插入 `x = x.detach()` 切断此前循环步计算图；
- 工厂 `create_recurrent_transformer` 同步加 `bptt_warmup` 参数。

核心公式：

```
retained = start_steps + global_step // step_increment
retained = min(retained, max_steps(=None→num_loops), current_num_loops)
retained = max(1, retained)
retain_boundary = current_num_loops - retained
# forward 循环中：loop_idx == retain_boundary 且 retained < current_num_loops 时 x.detach()
```

- disabled / eval 模式：`retained = current_num_loops`（不截断，走原逻辑）。
- enabled + 训练模式：从 `start_steps` 开始，每 `step_increment` 步 +1，直到 `max_steps`。

### 2.2 配置项（配置化优先 P363，走 config_router）

`configs/model/transformer/recurrent_bptt_warmup.yaml`，短名 `recurrent_bptt_warmup`：

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `enabled` | bool | `false` | 总开关，默认 disabled |
| `start_steps` | int | `1` | 起始只反传最后 N 个循环步 |
| `step_increment` | int | `100` | 每多少训练步，反传深度拉长 1 步 |
| `max_steps` | int\|null | `null` | 反传深度上限；null=num_loops（全深度） |

### 2.3 验证（详见第五节 V1-V4）

### 2.4 剩余缺口

1. **训练引擎接线未做**（见第四节决策）；`set_global_step()` 需外部调用方主动注入，活动训练路径暂无调用点。
2. **显存节省未实测**：`TIANDAO_NO_GPU=1` 环境无法实测 16GB Arc 上的显存下降幅度；逻辑层已验证 detach 截断正确。
3. registry 状态：`recurrent_transformer_wrapper` 在 module_registry 标记 `deprecated`，本次未改其状态（历史标记，与增量点无关）。

---

## 三、子包二：codegraph 符号级调用工具

### 3.1 脚本架构

唯一提交物 `scripts/build_symbol_graph.py`（scripts/ 白名单治理工具，非独立模块/训练器）。

- **qualified_name schema**：`src/` 下模块点号路径 + `::` 分隔。模块 `common.L3_0_base...trainable_component`；类 `<模块>::ClassName`；方法 `<模块>::ClassName::method`；模块级函数 `<模块>::func`。
- **双后端（环境自适应）**：
  - `ts`：探测到 `tree_sitter` + `tree_sitter_python`（用户级 `C:\Users\17880\tools\analysis_env\`，v0.26.0）→ 精确 CST，容错 BOM/语法毛刺；
  - `ast`：项目 `.venv`（3.10）无 tree-sitter，或 `--backend ast` → 内置 ast（同为精确 AST，非正则），启动打印显式降级告警；
  - `--backend auto`（默认）自动选。
- **自动跳过**：`__pycache__ / _generated / _legacy / _archive / .git / .mypy_cache / .pytest_cache / node_modules`（os.walk 原地过滤）。

### 3.2 表结构（SQLite，默认 `data/audit/symbol_graph.db`）

- `nodes(id PK, qualified_name UNIQUE, kind[module/class/method/function], file, line)`
- `edges(id PK, caller_id, callee_id, call_site_file, call_site_line, source[project/external])`
- 索引：`edges.callee_id / edges.caller_id / nodes.qualified_name`；重建即 DROP 重建两表。

### 3.3 调用边解析（粗粒度，如实）

- import：`import a.b.c` / `from a.b import X` / 相对导入；
- 调用：`self.m()` / `cls.m()` → 当前类方法；`import名.attr()` → 模块内类/函数；本文件内 `Class.method()`；
- 接收器为运行时变量（`obj.method()`、`component.train_step()` 多态分发）→ 记 `source=external`，**不建 project 边**。

### 3.4 验证（详见第五节 V1-V5）

### 3.5 静态图局限（诚实边界）

- **YAML invoke 契约 vs Python 静态调用互证关系**：P585"消费 53"是 YAML invoke 契约 + 运行时反射（stage/input_key/output_key/method）接线进统一计算图，不是 Python 静态 import 调用。跨组件对（`liquid_synapse→liquid_multitau`、`motor_cortex→action_executor`）在静态调用图中本就不存在——由 WholeBrainTrainingEngine 读配置后 `getattr(component, method)(...)` 触发。本工具只实证组件**文件内部**方法调用链 + 基类/接口被直接静态调用的位置；配置反射型消费链需与 P585 的 yaml invoke 清单**互证**，而非指望静态图捕获。

---

## 四、统一接线（HRM 引擎接线决策）

**决策：引擎接线未做 + 原因。**

定位过程：全仓搜索 `RecurrentTransformerWrapper / create_recurrent_transformer / recurrent_wrapper`，命中仅 2 个文件：

1. `src/common/L4_1_models/transformer/recurrent_wrapper.py`（自身）；
2. `src/common/L4_1_models/matrix/adaptive_wave_mixin.py`——仅在 docstring/注释中引用 `recurrent_wrapper._compute_adaptive_loops` 概念（P492 自适应波传播复用该思路），**未实例化** RecurrentTransformerWrapper。

module_registry `auto_generated_components.yaml` 中 `recurrent_transformer_wrapper` 条目 `status: deprecated`。

结论：**活动 WholeBrainTrainingEngine 路径中无 RecurrentTransformerWrapper 的实例化点**。且工作区 3 个历史未提交 `trainer.py`（`snn/learning/trainer.py`、`transformer/main/lm/trainer.py`、`multi/module_registry/training/orchestrator/trainer.py`）为历史改动，按任务约束**严禁改动**。

故不存在干净的注入点，不强行接线。warmup 以**组件 API 形式交付**：`set_global_step(step)` 已就绪，供未来 wrapper 真正接入训练路径时由调用方在每步 forward 前注入。disabled 状态下该调用无行为变化（`_bptt_enabled=False` 时 `_compute_bptt_retained_depth` 直接返回 `current_num_loops`）。

---

## 五、验证（V1-V5 逐条，证据落盘 tmp/）

### V1 架构审查 —— PASS

证据：`tmp/p589_v1_audit.txt`

```
总问题数 2078 | CRITICAL=0 | ERROR=0 | WARNING=0 | INFO=2078(全部代码长度基线)
训练孤岛=0 | 注册模块=1890 | Python文件=4883
```

WARNING=0：`build_symbol_graph.py` 是 scripts/ 白名单治理工具，`recurrent_wrapper.py` 改动未触发新增 WARNING。2078 条 INFO 为既有代码长度基线（非本次引入）。

### V2 yaml 合法 + 配置路由可用 —— PASS

证据：`tmp/p589_v2_yaml.txt`

- `safe_load` 直接读 `recurrent_bptt_warmup.yaml`：keys=[enabled, start_steps, step_increment, max_steps]，values={enabled:False, start_steps:1, step_increment:100, max_steps:None}；
- `load_yaml_config("recurrent_bptt_warmup")` 短名路由返回同一 dict（router 的 layers/attention 等短名冲突提示为既有 stderr 噪音，不影响）。

### V3 HRM 回归复验 —— PASS

证据：`tmp/p589_v3_hrm_rerun.txt`（复用 `tmp/p589_hrm_verify.py` 口径重跑）

- disabled 曲线：global_step 0→500 全程 retained=4（全深度）；
- enabled 曲线（start=1, increment=100, max=4）：[(0,1),(50,1),(100,2),(150,2),(200,3),(300,4),(500,4)] 与预期完全匹配；
- eval 模式即使 enabled 也 retained=4；
- **disabled 零破坏**：loss(no_cfg)=4.095601 vs loss(disabled)=4.095601，diff=0.0000000000；grad max diff=0.0000000000（逐位一致）；
- enabled 200 步：全部 loss 带 grad_fn、backward 成功、无 NaN，loss0=5.1334 / loss_last=5.5612。

因未做引擎接线，不存在"接线后 disabled 复验"项；disabled 零行为变化已由组件层 V3 逐位验证。

### V4 codegraph 冒烟 —— PASS

证据：`tmp/p589_v4_help.txt`、`tmp/p589_v4_build.txt`、`tmp/p589_v4_blast.txt`

- `--help` exit=0，输出 5 个参数（root/db/backend/blast-radius/stats）；
- 项目 `.venv`（ast 降级路径）建库：解析模块 4883，nodes=39444，edges=19684；
- blast-radius `common.L2_0_tools.path.canon::PathCanon::resolve_path` → 第 1 层 **13 个下游调用者**（非空）。

### V5 P586/P587 链快照（抽查零破坏）—— PASS

证据：`tmp/p589_v5_liquid.txt`、`tmp/p589_v5_s2_run.txt`

- P586 液态链：PASS=9 / FAIL=0；`liquid_output` abs_sum=5.355e+01（非零）；真实装配 multitau buffer `fast_norm=0.979`（真写入）；train_step loss 带 grad_fn、backward 有梯度；
- P587 S2 两修复组件：`amygdala_vad=(3,)`、`moe_routed_state=(512,)` 输出落盘；关键回归张量 `liquid_output=(1,128)`、`matrix_state=(64,)`、`fused=(64,)` 均有真实 shape。

任务4改动面（recurrent_wrapper.py + 新 yaml + build_symbol_graph.py）对液态链/S2 组件零破坏。

---

## 六、诚实边界

1. **HRM 显存节省未实测**：TIANDAO_NO_GPU=1 下只能逻辑验证 detach 截断正确，无 16GB Arc 实测显存收益数字。
2. **set_global_step 注入状态**：当前无活动调用点，warmup 默认 disabled，即便未来接入也需调用方在每步 forward 前主动注入；引擎未接线（见第四节）。
3. **codegraph 多态/反射盲区**：运行时变量接收器（`obj.method()`、`component.train_step()`）不建边；`BaseTrainableComponent.train_step` 的 blast-radius 静态查不出下游实现者（运行时多态分发）。
4. **blast-radius 查 train_step 实现者需配 module_registry**：无 MRO/继承分析，子类 override 父类不建继承边；查基类 blast-radius 不会自动列子类，需配合 module_registry 配置清单做实现者枚举。
5. **TS vs ast 计数差异**：ts 后端 nodes=37162/edges=16041，ast 后端 nodes=39444/edges=19684。ast 原生更全（ts 对个别装饰器/嵌套函数仍可能漏采），**权威统计建议用 ast 后端**。
6. **P585 消费 53 与符号图互证口径**：消费 53 是 YAML invoke + 运行时反射接线，跨组件对不在静态图；二者互补互证，静态图不替代 wire_report。

---

## 七、改动文件清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `src/common/L4_1_models/transformer/recurrent_wrapper.py` | 修改 | 新增 bptt_warmup 参数 / set_global_step / _compute_bptt_retained_depth / forward 边界 detach / 工厂同步 |
| `configs/model/transformer/recurrent_bptt_warmup.yaml` | 新建 | BPTT warmup 4 配置项，默认 disabled |
| `scripts/build_symbol_graph.py` | 新建 | 符号图构建 + blast-radius 查询（双后端） |
| `data/audit/symbol_graph.db` | 新建(参考快照) | 工具产物 SQLite（14.6MB，仓库有 .db 跟踪先例；可经脚本秒级重建） |
| `docs/validation/P589_*.md` | 新建 | 本文档 |

未做引擎接线，故无训练文件改动。历史未提交改动（3 个 trainer.py、ci_health_check.py、data/audit/* 既有 csv、P573/P565 文档、docs/research/* 等）一律不纳入本次提交。

---

## 八、后续建议

1. **引擎接线完成后的真实验证**：待 RecurrentTransformerWrapper 真正接入 WholeBrainTrainingEngine 路径时，在训练步开始前注入 `set_global_step(global_step)`，并在 GPU 环境实测显存下降幅度。
2. **tree-sitter 纳入项目依赖的可选性**：当前依赖用户级 analysis_env；若符号图要进 CI/治理定时任务，可评估把 tree-sitter 纳入项目依赖（非必须，ast 降级路径已可用）。
3. **符号图接入治理 agent 的定时重建**：全量重建约秒级，可由治理 agent 定时重建 symbol_graph.db，使 blast-radius 始终反映最新代码；当前无增量更新（每次全量 DROP 重建），量级可接受。
