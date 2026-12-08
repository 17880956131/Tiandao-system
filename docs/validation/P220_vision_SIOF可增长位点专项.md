# P220_vision_SIOF可增长位点专项.md

> **状态**：已完成
> **侧别**：模型侧
> **类型**：验证记录

## 一、区域定义

**区域**：vision（视觉脉冲编码区域）
**脑区规格**：`whole_brain_auto_scaling.VisualSpikeTrain (LIF 神经元)`（REGISTRY 9 区之一）
**职责**：编码皮层（encoding_cortex）组件，已实测 256→320 隐藏维度增长，输入输出接口不变

## 二、可增长参数（REGISTRY tunable）

```
dim / steps
```

来源：`src/common/L4_0_engines/hardware/whole_brain_auto_scaling.py` REGISTRY 定义，
SIOF 进化搜索的搜索空间（min/max/step/current）。

## 三、yaml 组件映射（P213-R3）

**映射组件**：spiking_rnn (SpikingRNN)

[P213-R3] 本区域在 yaml 中无同名组件注册，经 `REGION_COMPONENT_MAP` 映射到真实可训练组件。
此前 SIOF 接受本区后 `apply_growth` 全部 skipped（no_instance），映射建立后组件实例可定位。

## 四、grow 支持核查（2026-09-10）

| 能力 | 状态 |
|------|------|
| 组件实例化 | ✅ 可实例化（经 yaml 元信息） |
| grow 方法 | grow_hidden_size ✅ / get_param_version ✅ |
| 参数版本号 | ✅ get_param_version() 存在 |

## 五、验证结果

- 映射后 `_load_component_meta('vision')` → 组件元信息读取成功（class_path/class_name 有效）
- `apply_growth({'vision': {...}})` → grown（grow_hidden_size 实际应用，256→320）
- 无 grow 方法时优雅跳过（no_grow_method），不崩溃、不误改

## 六、优化实施

- [P213-R3] `growth_runtime.py`：REGION_COMPONENT_MAP + PARAM_SYNONYMS（参数名同义词归一化）+ noop 不计入 changed
- ✅ grow_hidden_size 已实现（w_ih/w_hh/w_ho 维度扩展，旧权重逐元素保留）

## 七、待办

- grow_dim（输入/输出维度）/ grow_steps（时间步）：影响输入输出接口，需与视觉编码管线联动

---

关联文档：[P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md](./P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md)
