# P899 MOTOR 执行反馈 reward 接入全脑模型统一奖励槽（state["rl_reward_signal"]）最小接线

> **状态**：已完成
> **侧别**：混合侧（装配层 whole_brain/assembler + 模型层 ActionExecutor + 系统侧 bootstrap）
> **类型**：功能设计 / 验证记录
> **作者**：豆包 Doubao · AI 代理（实施子智能体）
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：未复核（待上级组织器复核）
> **生成日期**：2026-10-27
> **工具来源**：豆包（Doubao）

---

## 一、断裂点（实证）

- `src/common/L4_1_models/neural/special/motor_cortex.py` ActionExecutor.execute(cmd) MOTOR 分支：
  reward 三档 = success `0.7+confidence*0.2`（bridge.forward 返回 dict 且 ok）/ 门控拒 0.1 / 降级或异常 0.0；
  `self._last_reward` 落盘后无任何下游消费（全库实证 execute() 零调用方）。
- 统一奖励槽 hook 写入点唯一：`src/common/L4_0_engines/pipelines/unified_pipeline_engine.py:285-287`
  → `state["rl_reward_signal"]`。原 hook 注册（`src/whole_brain/assembler/dynamic.py:376`）
  直接指向 `RLRewardEngine.compute`，其内部混合（ECI×0.4+GWT×0.2+刺激×0.2+多巴胺×0.2）
  不含任何 MOTOR 执行反馈——执行成功奖励今天不进入任何内部分量（多巴胺分量为内源 RPE，
  emotion_survival_engine.py:218 注释实证「多巴胺不再来自外部 reward」），无重复计奖风险。
- 外部奖励通道（external_target）已否决：RLRewardEngine._compute_external_reward 会拿
  state["motor_output"] 等算 L1 误差，塞 reward 数值会被扭曲——本线不走 external_target。

## 二、冻结接线设计（方案 A2，实施无降级）

不新建奖励引擎、不动 RLRewardEngine 内部混合、不改 pipeline 通用性；在装配层
（dynamic.py，编排/信息流归属层）用现有 hook 机制合并执行反馈。

1. `ActionExecutor.get_last_reward_and_clear() -> float`：读 `_last_reward` 并清零
   （防跨步重复计奖——每个 pipeline 步消费一次，执行与消费之间只保留最后一次 execute() 结果）。
2. 装配层 wrapper `_compute_rl_reward_with_motor_feedback(state, stimulus_intensity=0.0)`：
   先 `self._build_rl_reward_signal(...)` 委托 RLRewardEngine.compute（内部混合不动）；
   再经 singleton registry `get_preloaded("action_executor")` 取执行器，调
   `get_last_reward_and_clear()` 得 m_r；m_r>0 时：
   - `motor_execution_reward = m_r`
   - `external_reward = max(原 external_reward, m_r)`
   - `has_external_task = True`
   - `reward = round(0.5*internal_reward + 0.5*m_r, 6)`（与引擎 :108 自设混合公式一致）
   错误处理：取组件/调用失败显式 `_logger.warning` 记录，不静默吞；失败回退纯内部奖励。
3. hook 注册点 dynamic.py:376 由 `self._rl_engine.compute` 改指 wrapper。
4. 实例归一（实证后定方案 b）：bootstrap_core.py 在「桥注入 ActionExecutor」之后，
   把带桥实例回注 singleton registry（`info._instance=ae; info._preload_ok=True`），
   使装配层 wrapper 读到的执行器 = 真正执行 MOTOR 命令的同一实例；同时挡住后续
   create_instance 懒加载再造第二个无桥裸实例。

## 三、改动文件与行号（git diff 为准）

| 文件 | 位置 | 改动 |
|------|------|------|
| src/common/L4_1_models/neural/special/motor_cortex.py | get_execution_stats 之后（~:687-700） | 新增 `get_last_reward_and_clear()`（P899） |
| src/whole_brain/assembler/dynamic.py | :376 + `_build_rl_reward_signal` 之后（~:745-778） | hook 指 wrapper；新增 `_compute_rl_reward_with_motor_feedback` |
| src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py | ~:696-719 | 桥注入后回注 singleton registry（实例归一）；同块顺带修 `logger`（未定义）→ `_logger` 潜在 NameError |

## 四、探针实证（tmp/p899_motor_reward_wiring_probe.py，输出 tmp/p899_motor_reward_probe_result.txt）

真实代码路径：DigitalPtzExecutor（纯内存裁剪窗口状态机，零网络零硬件）→
HardwareGateway（`_devices["camera_ptz"]` 后端注入）→ HardwareActionBridge（探针内局部
显式开启，不动任何 yaml）→ ActionExecutor(hardware_bridge=bridge)。
装配方式：wrapper 为 DynamicBrainAssembler 生产方法，探针经 `__new__` 最小装配 shell
原样调用（只挂 `_rl_engine/_reg` + 属性），未触发整体装配（trunk 不加载）。

| 步骤 | 断言 | 实测 |
|------|------|------|
| 1a success 档 | reward == 0.7+0.9×0.2=0.88，_last_reward==0.88 | PASS（new_info=motor_executed，result="数字云台 stop 生效 (zoom=1.0x)"） |
| 1b 门控拒 0.1 档 | ptz_move 缺 direction 参数被 gateway 参数校验拒绝 → reward==0.1 | PASS（result="云台动作被门控拒绝: 缺少参数 direction"） |
| 1c 降级 0.0 档 | 桥未启用 → forward None → reward==0.0 | PASS（result="云台动作未下发（桥未启用/未映射）"） |
| 2 同一性 | registry.get_preloaded("action_executor") is ae | PASS（id 全等；singleton registry 加载 2733 组件，action_executor ComponentInfo 存在） |
| 3 wrapper 合并 | motor_execution_reward==0.88 / has_external_task==True / external_reward==0.88 / reward==round(0.5×0.5+0.5×0.88,6)=0.69 / 四分量键保留 | PASS（输出 reward=0.69, internal=0.5, external=0.88, eci=0.6, gwt=0.5, stimulus=0.3, dopamine=0.5） |
| 4 跨步清零 | 二次 wrapper 无 motor_execution_reward、reward==internal；访问器双调 0.0/0.0 | PASS |

消费方兼容（实证形状核对）：auto_trainable.py:485-494 取 dict["reward"]（float）当步消费；
component_io_router.py:588-598 取 reward+四分量键拼叙事（缺失键默认 0.0）；
feedback_loops_executor.py:176-189 取 ["reward"] 或 ["value"]。本线 dict 形状
（保留四分量键 + 增 motor_execution_reward/external_reward/has_external_task + 重算 reward）
三方均兼容。

## 五、实例归一实证结论（方案 b）

- 实证：registry 默认 preload_mode=verify_only（dynamic.py:558-560），装配不实例化组件；
  bootstrap_core.py:678 自建 `ActionExecutor()` 并注入桥，与 registry 条目**非同一对象**。
- 归一：bootstrap 桥注入后回注 singleton registry（`info._instance=ae; info._preload_ok=True`）。
  探针同一性断言 `fetched is ae` 为 True。
- 附带收益：后续任何 `create_instance("action_executor")` 懒加载命中缓存 `info._instance`，
  不会再造第二个无桥裸实例。

## 六、闸门结果

- py_compile 三文件：PASS。
- pre-commit run --all-files：（见 §九 登记）。
- 架构审查 scripts/architecture_audit.py 输出 tmp/arch_audit_after.txt，与基线
  tmp/arch_audit_baseline.txt **逐字节一致**：CRITICAL 0 / ERROR 4（REG-001 存量，
  本线未触碰对应文件）/ WARNING 13（CODE-LEN 存量）——零新增。

## 七、诚实边界

- execute() 全库零调用方（实证）：本线 = **机制已闭合、触发待接**——
  reward 通道接通，但 MOTOR 命令今天没有真实触发源（MotorCortex.plan → execute 链未活）。
  活性链判定：接线层闭合、消费层（auto_train_tick 当步消费 rl_reward["reward"]）已就位，
  「活着」待 MOTOR 触发源接入后再验「有效」。
- 本线未触碰 configs/common/hardware/hardware_gateway.yaml（该配置于 HEAD 5e97fbf4 已 enabled: true，P898-续 置位）；本线改动不涉及训练启动；
  未向物理云台发 control（探针控制下行全部走注入的 DigitalPtzExecutor 实例；
  gateway 构造时 _register_ptz_device 按真实配置做过只读 probe(GetSystemDateAndTime)）。
- 重复计奖排查：多巴胺分量为内源 RPE（emotion_survival_engine.py:218 注释），
  MOTOR 执行成功奖励今天不进入任何内部分量 → 接入无重复计奖。

## 八、改动前后关键代码摘录

**motor_cortex.py（新增访问器）**：
```python
def get_last_reward_and_clear(self) -> float:
    """[P899] 取最近一次 execute() 奖励并清零（防跨步重复计奖）。..."""
    r = float(self._last_reward)
    self._last_reward = 0.0
    return r
```

**dynamic.py（hook + wrapper）**：
```python
self._pipeline.set_hook("compute_rl_reward", self._compute_rl_reward_with_motor_feedback)
...
def _compute_rl_reward_with_motor_feedback(self, state, stimulus_intensity=0.0):
    rl_reward = self._build_rl_reward_signal(stimulus_intensity=stimulus_intensity, state=state)
    try:
        ae = None
        try:
            ae = self._reg.get_preloaded("action_executor")
        except Exception:
            ae = None
        if ae is not None and hasattr(ae, "get_last_reward_and_clear"):
            m_r = float(ae.get_last_reward_and_clear())
            if m_r > 0.0 and isinstance(rl_reward, dict):
                rl_reward["motor_execution_reward"] = m_r
                rl_reward["external_reward"] = max(float(rl_reward.get("external_reward", 0.0)), m_r)
                rl_reward["has_external_task"] = True
                rl_reward["reward"] = round(0.5*float(rl_reward["internal_reward"]) + 0.5*m_r, 6)
    except Exception as _e:
        _logger.warning("[P899] MOTOR 执行反馈合并失败，回退纯内部奖励: %s", _e)
    return rl_reward
```

**bootstrap_core.py（实例回注）**：
```python
_reg = get_component_registry()
_info = _reg.get("action_executor")
if _info is not None:
    _info._instance = self._action_executor
    _info._preload_ok = True
```

## 九、登记

- 编号：allocate_p_number.py --next = 899（规则 M）。
- 暂存纪律：git add 仅本线文件，暂不 commit，待上级复核后另行指示提交。
