# P221_auditory_SIOF可增长位点专项.md

> **状态**：已完成
> **侧别**：模型侧
> **类型**：验证记录

## 一、区域定义

**区域**：auditory（听觉脉冲编码区域）
**脑区规格**：`whole_brain_auto_scaling.AuditorySpikeTrain`（REGISTRY 9 区之一）
**职责**：听觉区与语言区存在 prosody_intent_head / speaker_embedding_extractor 旁路，增长需注意一致性

## 二、可增长参数（REGISTRY tunable）

```
dim / steps
```

来源：`src/common/L4_0_engines/hardware/whole_brain_auto_scaling.py` REGISTRY 定义，
SIOF 进化搜索的搜索空间（min/max/step/current）。

## 三、yaml 组件映射（P213-R3）

**映射组件**：audio_encoder (AudioEncoder)

[P213-R3] 本区域在 yaml 中无同名组件注册，经 `REGION_COMPONENT_MAP` 映射到真实可训练组件。
此前 SIOF 接受本区后 `apply_growth` 全部 skipped（no_instance），映射建立后组件实例可定位。

## 四、grow 支持核查（2026-09-10）

| 能力 | 状态 |
|------|------|
| 组件实例化 | ✅ 可实例化（经 yaml 元信息） |
| grow 方法 | grow_output_dim ✅ / get_param_version ✅ |
| 参数版本号 | ✅ get_param_version() 存在 |

## 五、验证结果

- 映射后 `_load_component_meta('auditory')` → 组件元信息读取成功（class_path/class_name 有效）
- `apply_growth({'auditory': {...}})` → no_grow_method（优雅跳过）
- 无 grow 方法时优雅跳过（no_grow_method），不崩溃、不误改

## 六、优化实施

- [P213-R3] `growth_runtime.py`：REGION_COMPONENT_MAP + PARAM_SYNONYMS（参数名同义词归一化）+ noop 不计入 changed
- ✅ REGION_COMPONENT_MAP 映射已建立


---

关联文档：[P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md](./P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md)

## 七、更新记录（P213-R4）

- grow_output_dim 已实现并验证（旧权重保留/新维度零初始化/参数版本自增/增长钩子可触发）
