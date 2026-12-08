# P904 边缘自我改进机制盘点与冻结——RSI/模因两套框架配置级冻结专项

> **状态**：已完成（静态盘点 + 配置级冻结落盘；冻结后运行时效果由训练验证线在 ≥6GB 内存窗口复测，本线不跑 main.py）
> **侧别**：模型侧（module_registry 配置治理，零业务代码改动）
> **类型**：问题发现 + 方案规划（边缘机制收敛）
> **作者**：豆包 Doubao · 组织器子智能体 s_000p2rEkMwJ
> **生成方式**：AI 生成（Grep/Read 静态盘点 module_registry + src 消费点 + P 文档证据；未 import torch、未启动实例）
> **生成模型**：豆包（版本不可见，诚实约束：不编造模型名/版本号）
> **复核**：未独立人工复核（AI 子代理静态盘点自核）；5 个被改 YAML 已 safe_load 解析通过；架构审查对比基线待跑
> **生成日期**：2026-10-28
> **工具来源**：豆包（Grep/Read/PowerShell 只读命令 + Edit 改配置 + git 只读/提交命令）
> **关联**：规则V（P750 组件下线闸门——唯一合法理由=被更优算法替代，禁止以"无调用/孤儿"为由下线；本线"冻结"=配置级标记+停止消费，不删任何代码/文档）、P881（统一优化器白名单，实际训练组=[model, consciousness_bridge]）、P463/P895（active_carrier=self_evolving→serve_train，提交 65c98f54）、规则M（P 编号闸门）、规则U（文档溯源）、规则S（并发流 pathspec 限定提交）。

---

## 〇、P 编号登记（规则M / P431 闸门）

- 官方分配器 `.venv\Scripts\python.exe scripts\allocate_p_number.py --next`（2026-10-28）实时返回 **904**。
- 撞号核查：`docs/validation/` 无 `P904*` 文件；P902 已被"内存批量 mmap 卸载 A 方案"他线占用、P903 为另一子任务占用，故本线取 904。代码内 `[P904]` 为本次配置注释语义标签（规则M：代码注释语义标签不受编号闸门约束）。

---

## 一、背景与任务边界

用户历史提问"为什么有三套自我改进框架"。本专项在不动任何 Python 代码、不删任何文档的前提下（硬约束），盘点三套竞争"自我改进/自演化"角色的边缘机制，依据活性链第七层「活着≠有效」与消费证据，保留一套消费最真实的 active，其余两套配置级标记 deprecated + 停止消费。

**边界（明确不做）：**
- ❌ 不删任何 .py 代码文件、不删任何文档（规则V：冻结≠下线，代码/权重保留可回退）。
- ❌ 不改任何业务 .py；只改 module_registry 4 个分片里的 `status` 字段 + 本新文档。
- ❌ 不碰他线在途文件（weight_hot_switch.yaml / mcp_hub_governance_mixin.py / serve_train_coordinator_orchestrator_mixin.py / bootstrap_core.py / serve_train_coordinator.py / trainer.py / 内存相关配置）。
- ❌ 不跑 main.py（训练验证由另一子任务执行）。
- ✅ 实际生产训练主载体 = serve_train/UnifiedTrainingOrchestrator（P881 白名单 trainable_groups=[model, consciousness_bridge]），**不在本冻结范围、不动它**。

---

## 二、盘点表（机制名 / 注册ID / 配置文件路径 / 消费点 / 验证状态）

### 2.1 三套自我改进框架

| # | 框架 | 注册ID（module_id） | class | 注册分片（配置路径） | 原 status | 消费点（代码证据） | 验证/活性状态 |
|---|------|--------------------|-------|---------------------|-----------|--------------------|----------------|
| **A（保留 active）** | **自演化 SelfEvolvingOrchestrator** | self_evolving_orchestrator（主类）+ checkpoint_mixin | SelfEvolvingOrchestrator | `module_registry/common/170_common_L5_2_services_self.yaml`（checkpoint_mixin=infra_sink）；主类源码 `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/__init__.py` | mixin=infra_sink | `post_init_mixin.py:294` 启动时真实 `SelfEvolvingOrchestrator(load_existing=False)` + `.bootstrap(from_seed=...)`，建 Hilbert/Bridge/Vision/Godel 实对象；`brain_soul.py:42` 与 SystemOrchestrator 共享同一魂 | **唯一在启动链真实 bootstrap 的自演化编排器**；但训练 tick 已按 P463/65c98f54 移交 serve_train（active_carrier=serve_train），自身退为认知壳。消费最真实→保留 |
| **B（冻结）** | **RSI 递归自我改进** | rsi_orchestrator | RSIOrchestrator | `module_registry/common/058_common_L4_0_engines_cognitive_p2.yaml:76` | infra_sink | `closed/loop/orchestrator.py:365` 懒加载 `RSIOrchestrator()`；ClosedLoop 由 `learn/orchestrator/core.py:174` UnifiedLearnOrchestrator bootstrap；研究层沙盒+配置+模块组合演化 | 研究层，infra_sink，无生产训练消费；AGI 差距评估（2026-10-28）标 RSI"delta_norm 平台期、14 天未推进、自我不能有效学习时空转" |
| **B（冻结）** | **RSI 递归自我改进** | recursive_self_improver | RecursiveSelfImproverImprove | `module_registry/common/006_common_L4_1_models_cognitive_p2.yaml:750` | pending_owner | 被 rsi_orchestrator.py:52 import；`evolution/self_improve/self/_utils.py:77` 本地 demo 实例化 | pending_owner，无装配、无训练消费 |
| **B（冻结）** | **RSI 递归自我改进** | recursive_self_improver_l497 | RecursiveSelfImproverL497 | `module_registry/common/006_common_L4_1_models_cognitive_p2.yaml:761` | pending_owner | rsi_orchestrator.py:276/311/374 实例化 | pending_owner，随 RSI 编排器一并冻结 |
| **C（冻结）** | **模因 memetics** | meme_engine | MemeEngine | `module_registry/common/107_common_L4_0_engines_research_p1.yaml:302` | pending_owner | `research/memetics/integration.py:36` `get_meme_engine()`；`memetics/engine.py:221` 单例 | pending_owner；meme_bridge.py docstring 自述旧设计"输出 ToolSpec→无人调用" |
| **C（冻结）** | **模因 memetics** | consciousness_meme_orchestrator | ConsciousnessMemeOrchestrator | `module_registry/common/148_common_L5_2_services_consciousness.yaml:30` | infra_sink | `get_consciousness_meme_orch()` 仅在 meme_bridge.py 内部（:159/:256）自引用，**无任何外部调用方** | infra_sink + 零外部消费 = 接线层孤儿；冻结 |

### 2.2 相关第 4 簇（不计入"三套"，本线不冻）

| 框架 | 注册ID | 注册分片 | status | 消费/判定 |
|------|--------|----------|--------|-----------|
| 全脑自我改进 self_improve / TiandaoSelfImprovement | whole_brain_self_improvement | `101_common_L4_0_engines_evolution.yaml:627` | pending_assembly | 实为工具-记忆集成（FourLayerMemory + register_self_improvement_tools → ToolRegistry，经 wiring_groups.yaml `tool_integrations.self_improvement` 由 ToolIntegrationLoader 接线），有明确工具消费方，非训练孤岛；本线不动，留待工具集成线治理 |
| 世代/基因进化引擎群（evolution_engine=active、genetic_system 等） | evolution_engine 等 | `101_common_L4_0_engines_evolution.yaml` | evolution_engine=active，余 pending_owner | 基因/表型进化引擎群，与本线三套自我改进编排器不重叠；保留 evolution_engine active，其余 pending 不属本线冻结范围 |

### 2.3 边缘机制：液态突触 / 因果推理

| 机制 | 注册位置 | 消费/验证状态 | 本线处置 |
|------|----------|----------------|----------|
| **液态突触 liquid_synapse**（P573/P574 配置化组合样板） | 组合组件 `module_registry/composed/liquid_composed.yaml`（enabled:true）；可训条目 `trainable_components.yaml:252 liquid_synapse_temporal_integrator`（enabled:true, config_section=liquid_synapse_train） | 已注册可训，但**不在** unified_training 训练白名单（`trainable_components.yaml:487` 白名单无 liquid_synapse；P881 实际 trainable_groups=[model, consciousness_bridge]）→ 注册 enabled 但未进有效训练图 | **本线不越界翻转**——训练白名单/装配属 P881/P899 训练线所有权；如实登记"注册 enabled 但未在有效训练白名单，建议训练白所有线评估冻结" |
| **因果推理 causal_reasoning_network** | `217_brain_regions_p174.yaml:100`；可训条目 `trainable_components.yaml:402` | **已消费**：在训练白名单（`trainable_components.yaml:487` causal_reasoning_network）内，且 unified_training.yaml:301/313 有 0.3/1.2 损失权重调度 | **不冻结**（已消费，符合活性链消费层）。其下 CausalGraph/CausalDiscovery/CounterfactualReasoner（128 reasoning.yaml, pending_owner）为未装配子件，不在本线范围 |

---

## 三、冻结决策与理由（引用规则V / P750）

### 3.1 决策

- **保留 active（1 套）**：**自演化 SelfEvolvingOrchestrator**（框架 A）。
- **配置级冻结 deprecated（2 套）**：
  - RSI 簇：`rsi_orchestrator`、`recursive_self_improver`、`recursive_self_improver_l497` → `status: deprecated`
  - 模因簇：`meme_engine`、`consciousness_meme_orchestrator` → `status: deprecated`

### 3.2 为什么保留 A（依据，不拍脑袋）

1. **真实装配证据最强**：A 是三套中唯一在启动链被 `post_init_mixin.py:294` 真实实例化 + bootstrap、产出 Hilbert/Bridge/Vision/Godel 实对象的；B 为懒加载研究层、C 的意识桥零外部调用。
2. **替代关系成立（规则V 合法理由）**：三套竞争"自我改进"角色，而真正承担运行时训练的已收敛到 serve_train/UnifiedTrainingOrchestrator 统一训练图（P881 白名单收敛到 model+consciousness_bridge，active_carrier=serve_train，提交 65c98f54）。B/C 是"另一套独立自我改进编排"，被统一训练图这一更优/唯一训练路径替代——符合规则V"下线唯一合法理由=被更优算法/路径替代"。
3. **不是以"孤儿"为由删 A**：A 保留 active，仅冻结无真实训练消费的 B/C；B/C 即便找调用方也与当前"统一训练图收敛"架构方向不符（规则V 第4款：不为消灭孤儿硬凑语义不符调用方）。

### 3.3 冻结方式（配置级，零代码）

仅改 4 个 module_registry 分片的 `status` 字段（infra_sink/pending_owner → deprecated），并加 `[P904]` 注释说明替代关系。**不改任何 .py、不删任何文件**——B/C 的类源码、权重、单例工厂全部保留，未来若要重启 RSI/模因实验，把 status 改回即可回退（规则V：代码保留可回退）。

| 文件 | 改动 |
|------|------|
| `module_registry/common/058_common_L4_0_engines_cognitive_p2.yaml` | rsi_orchestrator status: infra_sink → deprecated |
| `module_registry/common/006_common_L4_1_models_cognitive_p2.yaml` | recursive_self_improver / _l497 status: pending_owner → deprecated |
| `module_registry/common/107_common_L4_0_engines_research_p1.yaml` | meme_engine status: pending_owner → deprecated |
| `module_registry/common/148_common_L5_2_services_consciousness.yaml` | consciousness_meme_orchestrator status: infra_sink → deprecated |

---

## 四、冻结后影响面说明

- **运行时训练**：B/C 本就不在 P881 统一训练白名单（trainable_groups=[model, consciousness_bridge]），其参数本就不进统一 AdamW；本次 status: deprecated 是把"事实上未消费"显式登记为配置级冻结，**不改变训练图行为**，零回归。
- **装配/启动**：B 的 RSIOrchestrator 仅在 ClosedLoop 懒加载路径内、C 的意识桥无外部调用，标记 deprecated 不触发新 import、不影响 post_init 的自演化 bootstrap（A 保留）。
- **可回退**：撤销任一 deprecated 标记即恢复注册语义；源码/权重未动。
- **诚实边界**：本线为静态盘点 + 配置标记，未在生产实例复测"冻结前后 loss/组件数"对比（训练验证由另一子任务在 ≥6GB 内存窗口执行）；按活性链第七层，本冻结属于"显式登记未消费机制"，不冒充"效果改善"。

---

## 五、自检

- [x] 被改 4 个 YAML 文件 `yaml.safe_load` 全部解析通过（058=67/006=99/107=108/148=3 modules）。
- [x] 未删任何 .py / 文档；只改 status 字段 + 本新文档。
- [x] 未碰他线在途文件清单内任何文件。
- [x] 文档溯源署名齐全（规则U §11.1：作者/生成方式/生成模型/复核/日期/工具来源）。
- [ ] 架构对比 architecture_audit 无新增 WARNING（随提交前跑，结论回填）。
