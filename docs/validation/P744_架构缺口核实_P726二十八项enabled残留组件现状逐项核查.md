# P744 架构缺口③核实：P726 §12.3 二十八项 enabled 残留组件现状逐项核查与移交

> **规则 U 文档溯源块（强制）**
> - 作者：子代理 SubAgent（父代理 o_000EQmqtBL0 派发，天道系统架构缺口③核实线）
> - 生成日期：2026-10-16
> - 工具来源：Doubao agent_mode，PowerShell 5.1 / 项目 .venv python / Select-String 日志检索 / 离线探针 tmp/p744_residual_probe.py
> - 模型版本：不可见（按规则 U 如实标注，禁止编造模型名）
> - 关联前序：P726 §12.3（28 清单移交）、P741（生成侧 5 组件补注册）、P742（MoE 根因）、P721/P722（装配治理他线域）
> - 撞号核查：新建前 `Get-ChildItem docs/validation/P74[3-9]*.md` 仅 P743（他线 inbox 归并落地，untracked），P744 未占用，无撞号。

---

## 一、任务定位与结论（先说结论）

本缺口为"**核实现状后如实报告**"型缺口，非"补代码"型。核实结论：

1. **28 清单中 4 项（生成侧簇）已由本线前序 P741 补注册代码就绪**（imagination_drawing / differentiable_brush_renderer / pet_avatar_brush / generative_vision_encoder），待下次自然重启生效（预期回补 1→5 个、优化器组 81→85）。**本线不重复动。**
2. **world_model 为脑区引用（trainable_components.yaml 中无 file/class），P741 已明确裁决不纳入**（与在训 jepa 三变体冗余）。本线不重复动。
3. **laya_decision_bridge 是他线 P722（提交 2c08e5fe）已裁决"补实例化配置式接入"的项，但生产运行时仍被 P608 原生门拦截**（禁入 onnxruntime），**实际仍未进训练图**——这是本次核实的新发现，属 P722/P608 域，本线不擅修，如实上报。
4. **其余 22 项（15 项 proto 就绪 + 7 项 proto 不达标）仍 enabled:true、未进训练图，他线 P722 未逐项处置。**
5. **本线不批量补注册的依据**：①P741 提交注释已明确"其余 24 个 enabled 声明残留组件仍移交装配线（P722）裁决，不在本范围"；②laya 实证"离线探针 inst=OK ≠ 生产可用"（离线探针实例化成功，生产却被 P608 门拦截）——批量补注册 15 个组件（81→约 96 组、引入 15 条新训练 loss）属装配域大改且生产风险不可由离线探针覆盖，本线克制不擅断。

**最终处置：本线零代码改动，交付逐项现状表 + 接口就绪度分级 + 移交 P722 的技术依据。**

---

## 二、核实证据链

### 2.1 运行时基线（进程与日志）

| 证据 | 值 |
|---|---|
| 当前训练进程 | PID 31520（父 PID 472），`main.py start`，启动 2026-10-16 17:37:20 |
| 本进程启动时点 | **早于 P741 提交（3f6590d，18:07:55）** → 本轮回补仅 causal 1 个，P741 4 个生成组件待下次重启生效 |
| 最新 P366 优化器组 | 17:43:02 `[P366] 已注册 81 个优化器组` |
| 本轮回补日志 | 17:38/17:40/17:44/17:47 多次 `[P726] 配置补注册: causal_reasoning_network …… 完成: 1 个组件`（仅 causal，符合"本进程早于 P741"） |
| P148 全量注册基线 | 17:39:52 CognitiveComponentRegistry 2734 个组件 → 17:40:03 发现可训练 80 个 → 自动注册 80 个；+causal 回补 = 81 组 |
| laya 运行时证据 | 17:40:26 `[P363] 实例化组件 laya_decision_bridge 失败: [P608-native-gate] 禁入原生模块 'onnxruntime' (enable_native=false；名单见 component_registry.layering.native_…)` |

### 2.2 补注册机制现状（whole_brain_component_mixin.py）

- `_P741_BACKFILL_TARGETS = {causal_reasoning_network, imagination_drawing, differentiable_brush_renderer, pet_avatar_brush, generative_vision_encoder}`（L23-29）。
- `_backfill_trainable_components(_disabled_ids, _target_ids)`（L120）：遍历 trainable_components.yaml，对 `enabled:true ∧ id∈_target_ids ∧ 未在 _trainable_components ∧ 有 file+class` 的项做 import+实例化（config_section 读 unified_training）+ `hasattr(train_step)` 校验后 `register_component(_inst, _cid)`。**注意：该机制不校验 is_trainable_component 协议、不校验 P608 原生门——故 laya 类运行时风险离线不可见。**
- P722 时序同步（L59-74）：registry<30 时强制 `auto_register_all_trainable(max_instances=300)`，已消除"装配时序竞争"，但这是**通用机制**，并未针对 28 清单逐项落地。

### 2.3 离线探针（tmp/p744_residual_probe.py，只读，验证后删）

对 28 项逐项：从 trainable_components.yaml 读 file/class/config_section → import → 实例化 → 检测 train_step / get_component_name / BaseTrainableComponent / is_trainable_component 协议。结果见下表。

---

## 三、28 清单逐项现状表（核心交付）

图例：进图=是否在当前 81 优化器组内；接口列 `btc`=isinstance BaseTrainableComponent，`proto`=is_trainable_component 协议检测；处置 A=已处理如实记录 / C=留 P722。

| # | 组件 id | §12.3 登记理由 | 当前 enabled | 是否进图(81组) | 他线 P722 处理 | 接口就绪（探针） | 处置 |
|---|---|---|---|---|---|---|---|
| 1 | adversarial_red_team | P430 A13 对抗红队自监督 | true | 否 | 无 | inst=OK, **proto=False**, btc=False, train_step=有 | C |
| 2 | audio_encoder | 听觉编码器 | true | 否 | 无（生产有 `audio` 组，但 id 不同） | inst=OK, **proto=True**, btc=False, train_step=有 | C |
| 3 | cognitive_world_feedback_bridge | P443 世界模型↔认知矩阵反馈桥 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 4 | concept_classification_tree | P441 概念分类树 | true | 否 | 无 | inst=OK, **proto=True**, btc=False | C |
| 5 | confidence_marker | P430 A16 认知边界标注 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 6 | cross_modal_tokenizer | P430 A3 跨模态 token 投影 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 7 | differentiable_brush_renderer | 可微分笔触渲染 | true | 否(待重启) | **P741 已补注册** | inst=OK, proto=True, btc=True | **A** |
| 8 | domain_drift_checker | P430 A15 域漂移检测 | true | 否 | 无 | inst=OK, **proto=False**, btc=False | C |
| 9 | emergence_predictor | P430 A5 群体涌现预测 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 10 | generative_vision_encoder | 生成式视觉编码器 | true | 否(待重启) | **P741 已补注册** | inst=OK, **proto=True**, btc=False | **A** |
| 11 | hypothesis_reasoner | 假设推理 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 12 | imagination_drawing | 想象绘画 | true | 否(待重启) | **P741 已补注册** | inst=OK, **proto=True**, btc=True | **A** |
| 13 | kv_merge_learn | P559 学习式 KV 合并 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 14 | laya_decision_bridge | laya 决策桥 | true | **否（运行时失败）** | **P722 2c08e5fe 补实例化，但被 P608 门拦** | 离线 inst=OK/proto=True/btc=True；**生产 P608 onnxruntime 禁入** | **A(有缺陷上报)** |
| 15 | liquid_multitau | P430 A14 液态多 tau 变体 | true | 否 | 无 | inst=OK, **proto=False**, btc=False | C |
| 16 | liquid_synapse_temporal_integrator | 液态突触时间积分 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 17 | mcgm_cognitive_bridge | P443 MCGM 认知桥 | true | 否 | 无 | inst=OK, **proto=True**, btc=False | C |
| 18 | pet_avatar_brush | 桌宠笔触 | true | 否(待重启) | **P741 已补注册** | inst=OK, **proto=True**, btc=True | **A** |
| 19 | safety_constraint_head | P430 A10 安全约束层 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 20 | self_demand_perception | P441 自需求感知 | true | 否 | 无 | inst=OK, **proto=False**, btc=False | C |
| 21 | self_distillation_head | P430 A12 自我蒸馏 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 22 | shared_vision_backbone | 共享视觉骨干 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 23 | tactile_encoder | 触觉编码器 | true | 否（生产有 `touch_encoder` 组，id 不同） | 无 | inst=OK, **proto=False**, btc=False | C |
| 24 | test_self_supervised | 自监督测试组件 | true | 否 | 无 | inst=OK, **proto=True**, btc=False | C |
| 25 | timeline_mindmap | P441 时间戳思维导图 | true | 否（生产有 `mind_map_enhanced_fusion` 组，id 不同） | 无 | inst=OK, **proto=False**, btc=False | C |
| 26 | vision_encoder | 视觉编码器 | true | 否（生产有 `vision_region`/`real_time_vision_encoder` 组，id 不同） | 无 | inst=OK, **proto=False**, btc=False | C |
| 27 | visual_constraint_checker | P441 细粒度视觉约束校验 | true | 否 | 无 | inst=OK, **proto=True**, btc=True | C |
| 28 | world_model | 世界模型基类 | true | 否 | **P741 裁决不纳入**（脑区引用，无 file/class；与 jepa 三变体冗余） | **NO-FILE/CLASS**（脑区引用） | **A(裁决排除)** |

统计：A（已处理/裁决）= #7/#10/#12/#18（P741 补注册）+ #28（P741 裁决排除）+ #14（P722 已处置但有运行时缺陷）= 6 项；C（留 P722）= 22 项。
接口分级（22 项 C 中）：**proto=True 就绪 15 项**（#2,3,4,5,6,9,11,13,16,17,19,21,22,24,27）；**proto=False 不达标 7 项**（#1,8,15,20,23,25,26）。

---

## 四、处置决策与理由

### 4.1 本线零代码改动的理由（诚实边界）

1. **范围纪律**：P741（3f6590d）提交注释白纸黑字——"其余 24 个 enabled 声明残留组件（感知/情感/记忆/lr 线域等）仍移交装配线（P722）裁决，不在本范围"。本缺口③的本线已确认部分（生成侧簇）已由 P741 闭合，不重复。
2. **离线≠生产的实证**：laya_decision_bridge 离线探针 inst=OK / proto=True / btc=True，但生产 17:40:26 被 `[P608-native-gate] 禁入原生模块 'onnxruntime'` 拦截。补注册机制 `_backfill_trainable_components` 只校验 `hasattr(train_step)`，不校验 P608 原生门与协议——**批量把 15 个 proto=True 组件加入 `_P741_BACKFILL_TARGETS`，可能在生产暴露同类原生门/批次输入缺失问题**，离线探针无法覆盖。
3. **装配域大改风险**：15 个组件同时进图 = 81 → 约 96 优化器组、15 条新训练 loss 同时生效，对正在运行的系统（收敛仍处噪声边缘，见 P737/P739）是不可控行为变更，属 P722 装配治理域的决策，非本线核实缺口该拍板。
4. **7 个 proto=False 组件**：is_trainable_component 协议检测不通过，即使补注册也会被 P148/引擎的协议层拒收，需他线先补接口或裁决 disabled，本线不越俎代庖。

### 4.2 逐项结论

- **A（如实记录，本线不动）**：#7/#10/#12/#18（P741 补注册，待重启→预期回补 5 个、81→85 组）；#28（world_model 脑区引用，P741 已裁决排除）。
- **A（他线已处置但有缺陷，上报不擅修）**：#14 laya_decision_bridge——P722 2c08e5fe 补实例化，但生产 P608 原生门禁入 onnxruntime，**实际仍未进图**。移交 P722/P608 域裁决：①是否把 onnxruntime 加入 component_registry.layering.native 白名单（enable_native）；或 ②若 onnxruntime 非目标运行时（CPU 环境）则该组件应 enabled:false 收敛。
- **C（留 P722）**：其余 22 项。附技术依据：
  - proto=True 就绪 15 项：接口齐备、离线实例化成功，但批量启用的生产风险（原生门/批次输入/收敛影响）需 P722 统一裁决；可按 `_backfill_trainable_components` 参数化机制（传 None 即全量，或分批扩展 `_P741_BACKFILL_TARGETS`）落实，但**必须先解决离线≠生产的探针盲区**（建议补 P608 门与 batch-key 输入可用性的离线模拟）。
  - proto=False 不达标 7 项（adversarial_red_team / domain_drift_checker / liquid_multitau / self_demand_perception / tactile_encoder / timeline_mindmap / vision_encoder）：协议层不通过，P148 全量注册（2734→80）本就不含它们；需他线裁决"补接口进图"还是"enabled:false 收敛"。注意其中 audio/tactile/vision 生产已有同义异 id 组（audio/touch_encoder/vision_region 等），可能是**id 漂移重复登记**，建议 P722 优先核对去重。

---

## 五、未决事项 / 移交 P722 的具体清单

| 移交项 | 技术事实 | 建议裁决 |
|---|---|---|
| laya_decision_bridge 运行时失败 | 离线 OK / 生产 P608 禁入 onnxruntime | onnxruntime 白名单 or enabled:false |
| 15 个 proto=True 就绪组件 | 离线实例化成功，未进 81 组 | 分批补注册 or 全量；先补离线生产一致性探针 |
| 7 个 proto=False 组件 | 协议不通过，P148 不含 | 补接口 or enabled:false |
| audio_encoder/tactile_encoder/vision_encoder id 漂移 | 生产已有 audio/touch_encoder/vision_region 同义组 | 核对是否重复登记，去重 |
| world_model | 脑区引用无 file/class | P741 已裁决排除，P722 确认即可 |

**本线诚实边界**：①本进程 PID 31520 早于 P741 提交，故"待重启生效"的 4 个生成组件尚未在生产观察到 85 组——这是时点原因非机制缺陷，下次自然重启后应复核 P366=85、回补=5；②离线探针未模拟 P608 原生门与真实 batch key，故 proto=True 仅代表"可实例化+有 train_step"，不代表"生产训练无异常"；③本线未改任何代码/配置，architecture_audit/py_compile/yaml 校验为零改动基线确认。

---

## 六、验证记录（零改动基线）

- 改动文件：**无**（仅本新增文档 + tmp/ 探针，探针验证后删除）。
- 因零代码改动：py_compile / yaml 校验对象为既有文件，未触发新错误；architecture_audit 无新增 WARNING（本线不产生 WARNING）。
- 进程观察：PID 31520（17:37:20 启动）持续运行，未 kill、未重启，符合"不随意 kill"纪律。
- 后续自然重启后复核点：P366 应=85 组、`[P726] 配置补注册完成: 5 个组件`、P361 出现 imagination_drawing/differentiable_brush_renderer/pet_avatar_brush/generative_vision_encoder 训练成功行。
