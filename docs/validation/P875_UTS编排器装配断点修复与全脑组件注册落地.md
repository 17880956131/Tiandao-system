# P875 UTS 编排器装配断点修复与全脑组件注册落地

> 生成日期：2026-10-23 | 作者：天道系统 AI 治理线（组织者协调双排查线产出） | 工具来源：本地代码/日志实查
> 关联：P477（learn_orchestrator.bootstrap 未被装配调用）、P871-6（060f522，Bridge 侧意识矩阵按需兜底）、P874 链（ServeTrainCoordinator 真训练链）

## 一、任务与症状

任务：查明并修复「认知意识矩阵装配失败」——UTS 全脑 128 组件训练被阻断的根因（用户拍板：两条并行——本线=意识矩阵装配链排查修复；数据扩展由主侧另行推进）。

症状（双实例日志实证）：
- 83980 实例 10:15:08（`logs\modules\common_L5_1_system_83980.log:255-256`）与 10:18:56（:347-348）：`[WARNING] [UTS] 编排器未就绪（_seorch=None），自动注册跳过`
- 20432 实例 10:11:58 同款（tiandao.log）
- 旧实例 20312/90924 曾空转 2.5h+（"在跑≠在活"）

## 二、根因链（5 环，代码+日志证据）

1. **learn_orchestrator 空壳注入**：`configs/common/runtime/_system_mount.yaml:128-131` 声明 → `src/common/L5_1_system/whole_brain_system.py:271-300 _exec_step()` 动态 `UnifiedLearnOrchestrator()` 无参构造 → setattr。构造器（`learn/orchestrator/core.py:22-55`）只置 None，**不调 bootstrap()**（P477 已知问题）。
2. **恒断而非间歇**：全日志树递归检索 8 个 bootstrap 成功就绪标记命中数全为 0；旧实例（12412/24560/15692/19192/24368/16004/25168/14264 及 restart_*.log/manual_start）全部停在"矩阵就绪 + 概念=0/三元组=0 空转"同一形态。监测线把感知按需兜底（`perception.py:357-364` P871-6、`audio.py:503-511`）误判为部分成功。20312/90924/57168/20432 分日志已轮转，仅 health_history 旁证（core_chain_rate 全=0.0）。
3. **`_seorch` 装配缺失**：`uts._seorch` 由 `unified/training/system.py:71-106 boot()` 设置；boot() 唯一调用点是 `learn/orchestrator/core.py:215 _bootstrap_trainer()`（200-220 行），而 `_bootstrap_trainer` 由 core.py:71 bootstrap() 调用——bootstrap() 从未执行 → boot() 从未执行 → `_seorch` 恒 None。
4. **复用键不匹配（即使 boot 被调也必走新建分支）**：core.py:209-214 existing 键（cognitive_consciousness_matrix/learn_orchestrator/knowledge_graph/lite_trainer）与 system.py:83-88 查找键（self_evolving_orchestrator/self_evolving_orch/orch/orchestrator）零交集；新建分支异常被吞（只 WARNING），`_seorch` 保持 None。
5. **潜伏第二断点（本次被 None 提前 return 掩盖）**：whole_brain_system.py:566 `seorch.register(alias, obj, lr=..., weight_decay=..., priority=..., lr_scale=...)` 是 **TrainerRegistry/UnifiedTrainingOrchestrator 的 API**（`orchestrators/unified/training/orchestrator.py:95-108` 签名完全匹配），而 SelfEvolvingOrchestrator 全链**无 register() 方法**——即便补上 `_seorch`，也会逐组件 AttributeError。架构漂移：P720 修复"改用 _seorch"时，UTS 的编排器已从 UnifiedTrainingOrchestrator 漂移为 SelfEvolvingOrchestrator，注册代码未同步。

## 三、修复（P875，零新增文件，2 文件 Edit）

**改动 1** `src/common/L5_1_system/whole_brain_system.py` `_auto_register_to_unified_training()`：
- 注册目标解析：优先 `ServeTrainCoordinator._get_orchestrator()`（幂等懒建 `UnifiedTrainingOrchestrator`，`serve_train_coordinator_orchestrator_mixin.py:26-45`，register-capable，P874 真训练链在岗在训）；UTS._seorch 仅作"register-capable"兜底（`hasattr(_seorch_candidate, "register")` 判定，防 SelfEvolvingOrchestrator 误用）；无 register-capable 编排器 → 诚实告警（带 coord/uts 两侧类型名）并 return。
- **alias 键冲突防护**：`alias == "model"` 或 `registry.get(alias) is not None` → 跳过并打可见 WARNING（`[UTS] 注册跳过: alias=%s 已被统一训练编排器占用（P874/既有键）`）。理由：alias="model" 是 ServeTrainCoordinator P874 真训练链的专属键（FourHeadLanguageModel，`system.yaml:192-193` legacy `cognitive_system→model` 映射若注册，`registry.get("model")` 误判已装配 → 语言模型不再构建 → P874 真训练链破坏）。
- 注册成功打 INFO（组件数 + target 类型 + key_skipped 数）。

**改动 2** `src/common/L5_1_system/post_init_mixin.py`：
- `_auto_register_to_unified_training()` 调用（原 :180）后移到 ServeTrainCoordinator start 块之后（现 :214）——确保协调器存在（注册目标就绪），注释说明 [P875] 缘由。

## 四、验证

- py_compile：两文件 PASS。
- 架构审查：2125 总问题——ERROR 4 全为存量 REG-001（audio_worker_client/adb_sensor_bridge/xpu_worker_client/xpu_training_worker_client 未注册 module_registry，均非本次文件）；WARNING 13——11 个 CODE-LEN 存量 + 2 个 O3-NEW 在 perception.py/orchestrator.py（P871-6/协调器链存量，非本次文件）。**本次修改零新增问题**。
- 下实例日志锚点（待用户重启实例后实证）：
  - 成功：`[UTS] 自动注册N个组件到统一训练编排器（target=UnifiedTrainingOrchestrator, source=serve_train_coordinator, key_skipped=1）`
  - 键防护：`[UTS] 注册跳过: alias=model 已被统一训练编排器占用（P874/既有键），attr=cognitive_system`
  - `[UTS] 编排器未就绪（_seorch=None）` 不再出现。

## 五、诚实边界

- 当前 83980 实例（10:12 启动）运行修改前代码，修复**下实例生效**；本线未 kill 当前实例（P874 链真训练进行中）。
- "间歇性"监测结论更正为**恒断**（全日志树无任何完整 bootstrap 成功段；Bridge 兜底激活 ≠ 部分成功）。
- 本次只修 UTS 自动注册链；learn_orchestrator 完整 bootstrap（web/KG/Hilbert/闭环等 9 子步骤，import 路径全部存在、构造均不联网不起线程）仍未被装配调用（P477 未根治）。触发完整 bootstrap 会再造一套全量 SelfEvolvingOrchestrator（~3 分钟、GB 级），当前实例 WS 9.27GB/已用 22.9GB（73%>P866 红线 65%）——**不建议本线触发，另立专项**。
- 注册进 `_uo_orchestrator` 的 18 条 legacy 组件为"登记"语义：`unified_forward` 只消费 registry["model"] 等键（orchestrator.py:385-395），不 forward 其他组件；若 build_optimizer 重建会把其参数并入优化器但无梯度流（无害）。
- 未确认：20432 旧实例分日志已轮转，未逐行复核（health_history 旁证 core_chain_rate 全 0.0）。

## 六、问题修正记录

1. 监测线"间歇性（部分段正常）"→ 实查**恒断**（全日志树成功标记命中 0）。
2. hint 路径 `models_cognitive/learning/cognitive_consciousness_matrix` 不存在——认知意识矩阵类（CognitiveConsciousnessMatrix）实际在 `models_cognitive/cognitive/execution_loop.py`（P871-5B 的 core.py 即该类）。
3. 双排查线方案分歧裁决：B 线"self_evol_orch 注入 `uts._seorch` 复用分支"方案因 register() API 断点（A 线第⑤环，SelfEvolvingOrchestrator 无 register）被否决；采用 A 线方案 (d) 修正版（注册目标=协调器 UnifiedTrainingOrchestrator）+ 新增 alias=model 键防护（防 P874 链被 legacy 映射破坏，A 线报告未覆盖此风险）。

## 七、提交纪律与编号

- 显式 add 仅本线 4 文件：`src/common/L5_1_system/whole_brain_system.py`、`src/common/L5_1_system/post_init_mixin.py`、本文档、统一索引；他线 20+ 文件 M 原样未动。
- 锁纪律：生产 pid=83980 持续运行，全程只读不杀不强占。
- 编号冲突：实查 docs/validation 无 P875（最高 P874 提交/索引 P866 规则占用），索引 P875 零命中，按闸门采用。
