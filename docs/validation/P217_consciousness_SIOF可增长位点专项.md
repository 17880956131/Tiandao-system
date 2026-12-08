# P217_consciousness_SIOF可增长位点专项.md

> **状态**：已完成
> **侧别**：模型侧
> **类型**：验证记录

## 一、区域定义

**区域**：consciousness（意识计算区域）
**脑区规格**：`whole_brain_auto_scaling.consciousness_decoder + predictor`（REGISTRY 9 区之一）
**职责**：意识区与波演化区共享组件，增长需同时评估两区约束

## 二、可增长参数（REGISTRY tunable）

```
num_layers / hidden_dim
```

来源：`src/common/L4_0_engines/hardware/whole_brain_auto_scaling.py` REGISTRY 定义，
SIOF 进化搜索的搜索空间（min/max/step/current）。

## 三、yaml 组件映射（P213-R3）

**映射组件**：hilbert_consciousness (HilbertConsciousnessSpace)

[P213-R3] 本区域在 yaml 中无同名组件注册，经 `REGION_COMPONENT_MAP` 映射到真实可训练组件。
此前 SIOF 接受本区后 `apply_growth` 全部 skipped（no_instance），映射建立后组件实例可定位。

## 四、grow 支持核查（2026-09-10）

| 能力 | 状态 |
|------|------|
| 组件实例化 | ✅ 可实例化（经 yaml 元信息） |
| grow 方法 | grow_dim ✅ / grow_hidden_dim ✅ / grow_num_layers(诚实noop) / get_param_version ✅ |
| 参数版本号 | ✅ get_param_version() 存在（grow 后自增） |

## 五、验证结果

- 映射后 `_load_component_meta('consciousness')` → 组件元信息读取成功（class_path/class_name 有效）
- `apply_growth({'consciousness': {...}})` → no_grow_method（优雅跳过）
- 无 grow 方法时优雅跳过（no_grow_method），不崩溃、不误改

## 六、优化实施

- [P213-R3] `growth_runtime.py`：REGION_COMPONENT_MAP + PARAM_SYNONYMS（参数名同义词归一化）+ noop 不计入 changed
- ✅ REGION_COMPONENT_MAP 映射已建立


---

关联文档：[P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md](./P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md)

## 八、更新记录

- [P213-R4] grow 评估：同 P216（共享 hilbert_consciousness），grow_dim/hidden_dim 需量子态维度迁移
- [P217-SIOF] 专项实施完成：grow_dim（64→128/192 验证通过）——态矢/哈密顿量/密度矩阵左上块保留、Tr(ρ)=1、_input_proj 与 _consciousness_proj 权重迁移、稳定性控制器重建；grow_hidden_dim 为 grow_dim 别名（hidden_dim 是 dim 的规格载体）；概念注册索引在增长后保持有效
