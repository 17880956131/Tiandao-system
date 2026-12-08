# P879-12 意识桥接装配打通编排器 consciousness_loss 分量专项

> 建立时间：2026-10-25 ｜ 作者：天道系统 AI 治理线（意识矩阵装配链子代理）｜ 工具来源：本地代码/日志实查 + 隔离探针（tmp，验证后删除，不提交）
> 生成模型：AI 助手（模型版本不可见诚实约束：不编造模型名）
> 关联：P879-8（分支放行，本专项补装配）、P875（UTS 注册链）、P477（learn_orchestrator 注入）、P874（协调器真训练链）

## 一、症状与目标

生产训练 tick 帧 `[c=0.0000 aux=0.0000 ewc=0.0000 brain=0/1]`：编排器
`consciousness_loss`（c）分量恒 0。目标：c 分量来自真实装配链（真实 bridge + 真实
loss 数学 + 可训练参数回传），禁止 randn/占位/模拟/启发式冒充；最小 diff；不新增
架构 WARNING；不 kill/重启任何生产进程。

## 二、缺口实锤（file:line 证据链）

### 链 A：编排器 c_loss 链（本专项修复，生产 tick c 的来源）

1. **管道步骤已声明且 enabled**：`configs/services/training/features/training_features.yaml:15-18`
   `consciousness_loss`（priority 20, method `_compute_consciousness_loss`）。
2. **分支已可达（P879-8 放行）但前置条件不满足**：
   `src/common/L5_2_services/orchestrators/unified/training/orchestrator.py:596-604`
   ```python
   elif method_name == "_compute_consciousness_loss":
       bridge_comp = self.registry.get("consciousness_bridge")   # L597 生产 = None
       if bridge_comp and bridge_comp.enabled:                    # L598 静默退出
           c_loss = bridge_comp.module.wave_delta_loss(coherence, entropy, purity)
   ```
   生产 registry 无 `consciousness_bridge` 键 → `bridge_comp=None` → 跳过；
   `ctx["c_loss_val"]` 保持初值 0.0（orchestrator.py:531）。
3. **生产装配只注册 model**：`src/systems/whole_brain_system/L5_1_system/
   serve_train_coordinator_orchestrator_mixin.py` `_get_orchestrator()`（L26-45）
   懒建 `UnifiedTrainingOrchestrator`；`_ensure_language_model()`（L47-81）仅
   `orch.register("model", model)`（L74），无任何 consciousness_bridge 注册点。
4. **结果回流 0**：orchestrator.py:768 `"consciousness_loss": ctx.get("c_loss_val", 0.0)`；
   协调器 tick 打点 `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator.py:493-498`
   读 `_loss_history[-1]["consciousness_loss"]` → 打印 `c=0.0000`。
5. **兜底工厂仅注册 None，且生产不走**：orchestrator.py:1009
   `orch.register("consciousness_bridge", None, ...)` 在 `create_unified_orchestrator`
   工厂内；生产 `_get_orchestrator` 直接构造，从不调用该工厂。

### 链 B：learn_orchestrator numpy 矩阵链（本专项不修复，诚实边界见第五节）

1. `UnifiedLearnOrchestrator.bootstrap()`（`src/common/L2_0_tools/training/learn/orchestrator/core.py:57-75`）
   编排 9 个子装配，生产挂载链零调用（P477/P871-5/P875 已证）。
2. `_bootstrap_consciousness`（core.py:109-131）构造的是 DEPRECATED numpy 版
   `CognitiveConsciousnessMatrix`（`src/common/L3_0_base/models_cognitive/cognitive/
   execution_loop.py:24`，文件头 L1-6 标注 DEPRECATED，新核应为 L4_1_models.matrix）。
3. 感知按需兜底（`src/common/L4_0_engines/cognitive/integrations/variants/perception.py:360-364`）
   仅调 `_bootstrap_consciousness` 补装矩阵本体，Hilbert/频率记忆/涌现/天书/训练器
   均不装配，`_ready` 不置 True。

## 三、维度/接线匹配判断

- 分支调用签名 `wave_delta_loss(coherence, entropy, purity)`（标量入→标量 tensor 出），
  与 `TrainableConsciousnessBridge.wave_delta_loss`
  （`src/common/L4_0_engines/cognitive/integrations/bridges/trainable/consciousness.py:423-444`）
  **精确匹配**：`c_loss = MSE(coherence·scale, target_coherence) + 0.3·MSE(entropy·scale,
  target_entropy) + L2 正则`，返回 requires_grad 标量；无跨组件张量，无维度错配面。
- c_loss 加权 0.1（orchestrator.py:601 `c_loss * 0.1`；`loss_weights.consciousness=0.1`
  training_features.yaml:211）。
- auxiliary_loss 跳过表已含 `consciousness_bridge`（`_features.py:112-115`；
  training_features.yaml:162-169）→ 不会被 `_compute_auxiliary_losses` 重复计费。
- 脑区训练 `_train_brain_components`（orchestrator.py:896-905）仅收 priority≥60 且有
  `train_step` 的组件；bridge priority=40、无 `train_step` → 不被误调。

## 四、修复（P879-12，2 文件，零新增模块/训练器/验证脚本/补丁脚本）

### 改动 1：配置声明（P363 配置优先）
`configs/services/training/features/training_features.yaml` 新增
`training_features.consciousness_bridge` 段：enabled/module_path/class_name/init_kwargs
（d_model=128, hilbert_dim=64）/lr/priority。

### 改动 2：装配方法 + 接线
`serve_train_coordinator_orchestrator_mixin.py` 新增 `_ensure_consciousness_bridge(orch)`：
- 幂等：registry 已有带 `wave_delta_loss` 的 bridge → 直接返回；
- 经 config_router `load_yaml_config("services_training_features_training_features")`
  读规格（不硬编码配置路径），importlib 实例化真实 `TrainableConsciousnessBridge`；
- `bridge.to(orch.device)` 设备对齐；`orch.register("consciousness_bridge", ...)`；
- 优化器时序：首次装配（optimizer=None）先于 `_ensure_language_model` 的
  `build_optimizer` 注册 → 参数自动入组；续训（optimizer 已构建）`add_param_group`
  补挂，不重置模型 AdamW 状态；
- 全量 try/except：失败仅 WARNING，c 保持 0，不阻断主训练链（禁假：不伪造非零）。
调用点：`_train_via_orchestrator` 在 `_ensure_language_model` 之前调用
`_ensure_consciousness_bridge(orch)`。

## 五、验证

| 项 | 结果 |
|----|------|
| py_compile mixin | PASS；training_features.yaml yaml.safe_load PASS |
| 隔离探针（tmp，已删） | ensure 首次 True/二次幂等 True；registered=TrainableConsciousnessBridge/enabled=True；c_loss=0.0034>0；target_coherence/target_entropy 梯度非空；build_optimizer 收录 `consciousness_bridge` 参数组；133,392 可训练参数（约 0.5MB，P866 内存红线内） |
| 架构审查 scripts/architecture_audit.py | 总 2133 / ERROR 4（存量 REG-001 audio_worker/adb_sensor_bridge/xpu_worker/xpu_training_worker，非本次）/ WARNING 13（全为存量 CODE-LEN，本次两文件零命中）→ **零新增** |
| 生产进程 | main 54652 / xpu worker 37092 / audio worker 52376 全程只读，未 kill/重启 |

### 独立全链探针验证（独立探针子代理，探针 `tmp\p879_12_probe.py`，真实
`_get_orchestrator→_ensure_consciousness_bridge→_ensure_language_model→真实 train_step`
管道 4 步）

- **内存（P866）**：启动前 free 8439.5MB，全程最小 free 8070.7MB，远高于 3GB 红线；
  生产 main 54652/xpu 37092/audio 52376 全程 ALIVE，未写 `data\weights`、未写 logs、
  未改代码。
- **装配**：`registry['consciousness_bridge']=TrainableConsciousnessBridge`
  （config_router 读 `services_training_features_training_features`，d_model=128/
  hilbert_dim=64），enabled=True，33 张量/133,392 可训练参数，
  optimizer param_groups=`['consciousness_bridge','model']`。
- **每步记录**：step0 total=18.09663582 c=0.00340000 grad_norm=0.25001430
  grad_params=86/144；step1 total=17.00804329 c=0.00338533 grad_norm=0.25000650；
  step2 total=14.99246788 c=0.00337176 grad_norm=0.25000469；
  step3 total=13.21034050 c=0.00335909 grad_norm=0.25000360；aux/ewc 均为 0
  （预热/Fisher 空/禁随机输入，符合现状）；每步 bridge 4 个可学习张量
  （target_coherence/target_entropy/_coherence_scale/_entropy_scale）收梯度，
  bridge_grad_norm>0；参数位移 target_coherence 0.500000→0.496020、
  target_entropy 0.300000→0.296016、scales 1.0→0.997536/0.997604。
- **真实性互证**：total−lm≈0.1×c（如 step0 18.09663582−18.09629631=0.00033951
  ≈0.1×0.0034，与 orchestrator.py:601 一致）；c 随步单调下降；手工复算
  MSE-to-target 与管道值错位一致（step i 复算=step i+1 的 c）。
- **基线对照（不装 bridge，复现修复前生产态）**：registry=['model']，
  total=18.00778198，consciousness_loss=0.00000000。
- **四闸门**：G1 c>0 ✅（4/4 步全>0）、G2 loss 有限 ✅、G3 grad 流动 ✅
  （grad_params=86>0、grad_norm≈0.25 有限非零）、G4 bridge 参数收梯度 ✅。
- **诚实边界**：跳过 `_resume_latest_orchestrator_ckpt`（避免读生产 step_N.pt）与
  `_maybe_save_checkpoint`（避免写 data\weights）；未装 HilbertConsciousnessSpace/
  Foundation（规格内无），coherence/entropy 用生产默认 0.5/0.3/1.0，_foundation=None
  无 Lyapunov 项；controller/EWC/replay/感知编码器未装，aux 恒 0——c 损失链本身完全
  真实（真实分支调用+真实 MSE 数学+真实梯度+优化器更新）。

## 六、诚实边界（未做什么、为什么）

1. **链 B（learn_orchestrator numpy 矩阵完整 bootstrap）本专项不触发**：P875 第五节
   已裁定——完整 bootstrap 造全套 SelfEvolvingOrchestrator（约 3 分钟、GB 级），
   当时 WS 73% > P866 65% 红线；且该链不向生产 tick 的 orchestrator c 分量供数。
   新核 L4_1_models.matrix 替换 DEPRECATED numpy 矩阵属另立专项。
2. **coherence/entropy 观测值**：生产 `_train_via_orchestrator` 未覆盖 train_step
   默认值（0.5/0.3/1.0），与仓库存量用法一致（ensemble.py:360
   `tcb.wave_delta_loss(0.5, 0.3, 1.0)`）；非 randn/占位，loss 本身是对可学习
   target_coherence/target_entropy/scale 的真实 MSE+L2 优化。由 bridge 自带 Hilbert
   空间从真实感官推导观测值，需另装配 HilbertConsciousnessSpace，留后续专项。
3. 修复已提交（本专项 commit，4 文件，pre-commit 八钩子全 Passed）；未重启：
   生产进程维持原态，是否重启生效由上层决策。

## 七、提交纪律与编号

- P 编号闸门：索引/ docs 实查 P879-12 零命中（P879-11 为注释标签占用，P879-10 已提交
  ac25cb4b），按闸门采用 P879-12。
- 规则S：显式 add 仅本线文件（mixin + yaml + 本文档 + 索引 1 行）；他线 60+ M 原样未动。
- 改前已 `git diff` 确认两目标文件工作区干净，未覆盖任何并行在途改动。
