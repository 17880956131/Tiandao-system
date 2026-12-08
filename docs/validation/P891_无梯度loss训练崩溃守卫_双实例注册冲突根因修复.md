# P891 无梯度 loss 训练崩溃守卫（双实例注册冲突根因修复）

> **状态**：已完成（只读根因核查 + 两处引擎守卫修复 + 语法验证 + 文档落盘；未启动训练/进程）
> **侧别**：生产侧（修复线）
> **类型**：根因修复 / 防崩溃兜底
> **作者**：本执行代理（MainAgent）
> **生成方式**：AI 生成
> **生成模型**：版本不可见（禁止编造模型名）
> **复核**：未复核
> **生成日期**：2026-10-26
> **工具来源**：PowerShell 本机实测（Get-CimInstance/Select-String）+ Read/Grep 静态核查 + `.venv\Scripts\python.exe -m py_compile` + 探针脚本（tmp/probe_loss_grad_fn.py、tmp/probe_components_loss_v2.py）
> **任务来源**：用户指令「根据建议执行」——实施三线问题（recursive_consciousness_core / hippocampus_memory 无 grad_fn 报错、grad_norm_spike、诚实缺口）核查后的修复建议；硬约束：不启动 main.py/训练实例/生产进程，watchdog 已禁用

## 一、任务边界（本线只做根因核查 + 最小守卫）

- ✅ 已做：只读核查三线问题并锁定根因；实施两处引擎守卫修复；py_compile 语法验证通过；P891 文档落盘；git 提交（本线 hunk，他线 hunk 原样留工作区）。
- ❌ 未做（硬约束）：未启动/停止任何进程；未修改组件静态代码（cognition.py / hippocampus_trainable_mixin.py 等组件本体不动）；未触碰他线在途改动（whole_brain_component_mixin.py 内 P879-15 步内回收 +44 hunk 原样保留）；未做装配层根治（名称归一化，登记待恢复训练后实施）。
- 适用规则：规则 M（P 编号分配闸门，P890 已占用 → 取 P891）、规则 U（文档溯源标注）、P0-2（train_step loss 必须有 grad_fn）、规则 Q（诚实独立判断）。

## 二、根因证据链（三线之一：无 grad_fn 报错）

### 2.1 日志实锤（logs/tiandao.log，实例 PID 34164，12:35-13:00）

| 时间 | 事件 | 含义 |
|---|---|---|
| 12:42:29 | `[UnifiedOpt] 组 hippocampus_memory 没有可训练参数，跳过` | 优化器装配：该实例 get_trainable_params() 过滤 requires_grad 后为空 |
| 12:42:35 | `[UnifiedOpt] 组 recursive_consciousness_core 没有可训练参数，跳过` | 同上 |
| 12:43:12 | `[UnifiedOpt] 注册组 hippocampus: 11 参数` | **另一实例**参数正常 → 同名组件多实例 |
| 12:46:55 | hippocampus_memory `element 0 of tensors does not require grad` | 训练循环仍调 train_step → backward 崩 |
| 12:47:03 | recursive_consciousness_core 同上 | 同根因 |
| 13:00:06 | 重复报错 | 持续 |
| 12:50:03 | `[P711] 梯度诊断: comp=hippocampus grads=11/11` | id=hippocampus 实例正常回传梯度 |
| 12:53:05 | `组件 hippocampus 训练成功 loss=0.0006` | 正常实例训练成功 |

### 2.2 探针精确复现（tmp/probe_loss_grad_fn.py，六场景）

- 场景 1-4：`torch.tensor(0.0, requires_grad=True)` 叶子在正常 / no_grad / 聚合后 backward **全部 OK**（grad=tensor(1.)）→ 组件 no_input 分支的写法本身不触发报错。
- 场景 5-6：loss `requires_grad=False 且 grad_fn=None` 时 backward → 报错文案与生产日志**逐字一致**。
- 结论：真凶是 total_loss 到达引擎 L893 前已丢 requires_grad，非组件静态代码缺陷。

### 2.3 干净实例探针（tmp/probe_components_loss_v2.py）

- 直接实例化两组件跑遍 no_input / state / cognitive_input 各分支，**backward 全 OK**（hippocampus 11 参数 / recursive 6 参数，requires_grad=True）。
- 结论：静态代码路径不丢梯度 → 必是**运行时装配/状态差异**。

### 2.4 根因判定（证据闭环）

**双实例注册冲突**：同一组件概念被配置以多个 id 实例化（日志 12:39:37：`memory (HippocampusModule)`、`hippocampus (HippocampusModule)`、`cognitive (RecursiveConsciousnessCore)`），而 `get_component_name()` 返回 `hippocampus_memory` / `recursive_consciousness_core`——配置 id 与组件名不一致。冲突实例的参数 requires_grad=False（未进优化器组，12:42:29/12:42:35 跳过），但引擎 `train_all_components_step` 遍历 `_trainable_components` 仍对其调 `train_component_step` → 正常分支（有 batch 输入）产出无 grad_fn loss → L893 `(total_loss / grad_accum_steps).backward()` 崩溃。

## 三、修复实施（最小守卫，对称于 P867 NaN 护栏）

文件：`src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py`（本线 +40，他线 +44 原样）

### 修复 1：可训练参数前置校验（L756-782，is_trainable 之后）

组件进训练循环前，过滤 `get_trainable_params()` 中 requires_grad=True 的参数；若为空 → 记 warning、返回 skipped 指标、不产 loss 不进 backward。与优化器装配（unified_optimizer_mixin L84-98 按 p.requires_grad 过滤）**对称**——优化器没它的组，训练循环也不该跑它。

### 修复 2：backward 前 loss 梯度守卫（L903-918，P867 之后、L893 之前）

`total_loss` 无 requires_grad/grad_fn 时 → 记 warning、跳过 backward 防整步崩溃。双保险兜底（修复 1 漏网场景也能拦住）。

**设计要点**：
- 零回归：正常组件（有可训练参数、loss 有梯度）路径完全不变；异常组件被跳过而非报错。
- 防炸：单组件异常不再打穿整步训练。
- 诚实：命中即打 warning 留痕（[P891] 标签），不静默吞异常。

## 四、验证命令与通过标准

| 项 | 结果 |
|---|---|
| `& ".venv\Scripts\python.exe" -m py_compile src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py` | ✅ 语法 OK |
| 探针复现路径确认（报错文案 = requires_grad=False 且 grad_fn=None） | ✅ 场景5/6 逐字一致 |
| diff 范围确认（+84 = 他线 +44 + 本线 +40，本线仅 L756-782 / L903-918） | ✅ |
| 架构审查（scripts/architecture_audit.py） | 待恢复训练窗口执行（停机中无新增风险） |
| **恢复训练后验证（待用户明确同意）** | 实例存活 ≥20 分钟；无 `[P891]` 跳过警告刷屏（冲突实例被跳过属预期）；无 "does not require grad" 报错；训练步推进；LR 调度正常 |

## 五、未决 / 挂账

1. **装配层根治（名称归一化）未实施**：本次为守卫兜底（冲突实例被跳过，训练步可推进），但组件未真正训练。恢复训练后应在装配层统一 `配置 id ↔ get_component_name` 映射（改造 `_backfill_trainable_components` / 注册逻辑），使冲突实例参数进优化器组真正参与训练——登记为恢复训练后的第一阶段任务。
2. **grad_norm_spike**：WeightSafety P430 A9 连续告警（12:57:59 起 8 条）——判定为告警非自动回滚；与①时间部分重叠，恢复训练后观察是否随①消失。
3. **诚实缺口（v3.7 禁假生效）**：无真实摄像头（mss 未安装、YOLO 0 框、禁假累计拒绝 14100+ 帧）；无真实音频（data/audio/raw 空）；视觉/听觉脑区仍无真实数据可学——独立于本修复，待硬件/数据源就绪。
4. **矛盾未定案**：13:00:00 日志「[audio-real] worker 音频泵已推池 1000 次 len=4800（真实）」与「无真实音频文件」表面冲突——疑似缓冲/合成源，未定案。
5. **step_120.pt（4GB）**：删除失败残留（非 python 持锁），待重启后删（P888 遗留项）。

## 六、纪律确认

- 只提交本线文件/hunk：`whole_brain_component_mixin.py` 本线 +40 + P891 文档；他线 P879-15 +44 hunk 原样留工作区未提交。
- 未启动/停止任何进程（用户禁令：不启动 main.py/训练实例；watchdog 已禁用）。
- 未修改组件静态代码、配置文件。
- 索引登记行（P891）追加但留工作区不提交（P881 惯例）。
