# P960 learn_orchestrator legacy 核 + P903 项1/2 闭环

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P958 待定项（learn_orchestrator 18 legacy）+ P959 遗留（P903 项1/2）。

## 一、learn_orchestrator 18 条 legacy 核

### 实查
- src/configs 全库检索：`learn_orchestrator` 代码引用仅 1 处——`src/common/L4_0_engines/cognitive/integrations/bridges/hilbert/realtime.py` 注释"通过 learn_orchestrator._hilbert_bridge 属性访问"。
- **未发现可枚举的"18 条 legacy 组件登记"清单文件/配置**——P958"18 条登记不 forward"系盘点转述，无一手登记位置可逐条核。

### 判定（诚实）
- 无真替代实查证据：unified orchestrator 是否接管其职责，在缺失清单的前提下无法逐条证伪。
- 结论：**不可下线（保持 registered）**；18 条清单待用户提供登记位置/原清单后再逐条核。本项不虚构替代关系。

## 二、P903 项1/2 闭环（只读）

### 进程现状
- `Get-Process python*` / Win32_Process 查询：**当前无任何 python/pythonw 进程在跑**；无 main.py / audio_worker / learn_orch 相关进程。
- 故无 `[audio-real]` 泵线程日志、无 worker 握手日志可 grep。

### 结论
- 不擅自启动生产进程（用户未另行授权本项启动）。
- **P903 保持 B**（待下次计划内系统启动后 grep `[audio-real]` + `ping.ok=true` 闭环升 A）。

## 诚实边界
- learn_orchestrator 18 条清单缺失，不凭"疑似被 unified 取代"虚构替代者；标不可下线待清单。
- 全程只读，零代码改动、零删注册、未启动进程。

---

## 三、P960 修正轮（术语纠错后逐条核）

### 术语纠正记录
- 原转述"learn_orchestrator 18 条 legacy"为**术语错误**。实物出处：
  - 唯一来源 = `P875_UTS编排器装配断点修复与全脑组件注册落地.md` §五（20 fallback − model 键冲突 − complete_trainer 缺失 = 18 实测）。
  - 实物 = `src/common/L5_1_system/whole_brain_system.py:960-989` `_load_unified_training_components()` fallback 硬编码 **20 条**，注册目标 = **UnifiedTrainingOrchestrator（_uo_orchestrator）.registry**，非 learn_orchestrator。
- 真 `learn_orchestrator.py`（UnifiedLearnOrchestrator 传感器级联 daemon）是另一物：P875 L46 记其"完整 bootstrap 仍未被装配调用（P477 未根治）"= 独立死资产点。

### 20 条 fallback 逐条判定（规则 V）
运行时 P874 真训练链 step_20.pt 实占 12 组件：model/knowledge_graph/world_model/jepa_encoder/ssm/moe/spiking_cnn/spiking_rnn/freq_decoder/concept_graph/brain_fluid/complete_trainer。

| # | attr→alias | P874 占用？ | 结论 |
|---|---|---|---|
| 1 | cognitive_system→model | ✓ | 训练接线活（被真训练覆盖，非死） |
| 2 | knowledge_graph | ✓ | 活 |
| 3 | hierarchical_jepa→world_model | ✓ | 活 |
| 4 | jepa_encoder | ✓ | 活 |
| 5 | meta_modulator | ✗ | fallback 登记，无真训练接管→不可下线 |
| 6 | ssm | ✓ | 活 |
| 7 | moe | ✓ | 活 |
| 8 | spiking_cnn | ✓ | 活 |
| 9 | spiking_rnn | ✓ | 活 |
| 10 | reflection_engine→reflection | ✗ | 不可下线（无替代） |
| 11 | freq_decoder | ✓ | 活 |
| 12 | causal_inference | ✗ | 不可下线（无替代） |
| 13 | delta_updater | ✗ | 不可下线（无替代） |
| 14 | mind_map | ✗ | 不可下线（无替代） |
| 15 | concept_graph | ✓ | 活 |
| 16 | brain_fluid_orchestrator→brain_fluid | ✓ | 活 |
| 17 | iit_system | ✗ | 不可下线（无替代） |
| 18 | bp_learner | ✗ | 不可下线（无替代） |
| 19 | vc_bridge | ✗ | 不可下线（无替代） |
| 20 | complete_trainer | ✓（运行时曾缺失） | 活（配置缺时 fallback 兜底） |

### 结论
- **被更优训练路径覆盖（活接线）：12 条**（#1/2/3/4/6/7/8/9/11/15/16/20）。
- **无替代、不可下线：8 条**（#5/10/12/13/14/17/18/19：meta_modulator/reflection/causal_inference/delta_updater/mind_map/iit_system/bp_learner/vc_bridge）。
- **可下线候选：0**——本 fallback 清单是 UTS 训练接线本体，非"legacy 死资产"；P958"18 条登记不 forward"系误读，已纠正。

### 真 learn_orchestrator.py 独立死资产点
- P477 未根治：完整 bootstrap 未被装配调用。规则 V：无替代者→**不可下线保持登记**，标注 P477 遗留待装配。
