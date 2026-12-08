# P216_wave_evolver_SIOF可增长位点专项.md

> **状态**：已完成
> **侧别**：模型侧
> **类型**：验证记录

## 一、区域定义

**区域**：wave_evolver（波演化器区域）
**脑区规格**：`whole_brain_auto_scaling._wave_evolver`（REGISTRY 9 区之一）
**职责**：波演化器与希尔伯特意识同组件（量子态演化），结构复杂

## 二、可增长参数（REGISTRY tunable）

```
num_conv_layers / channels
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
| grow 方法 | grow_num_layers ✅ / grow_conv_layers ✅ / grow_channels(诚实noop) / get_param_version ✅ |
| 参数版本号 | ✅ get_param_version() 存在（grow 后自增） |

## 五、验证结果

- 映射后 `_load_component_meta('wave_evolver')` → 组件元信息读取成功（class_path/class_name 有效）
- `apply_growth({'wave_evolver': {...}})` → no_grow_method（优雅跳过）
- 无 grow 方法时优雅跳过（no_grow_method），不崩溃、不误改

## 六、优化实施

- [P213-R3] `growth_runtime.py`：REGION_COMPONENT_MAP + PARAM_SYNONYMS（参数名同义词归一化）+ noop 不计入 changed
- ✅ REGION_COMPONENT_MAP 映射已建立


---

关联文档：[P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md](./P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md)


## 八、更新记录（P216/P217-R4，2026-09-11）

- **映射修正**：REGION_COMPONENT_MAP wave_evolver: hilbert_consciousness → cognitive_matrix_core（真实载体 CognitiveMatrixCore._wave_evolver，3D 卷积波演化器）
- **类 fallback**：growth_runtime 新增 REGION_COMPONENT_CLASSES（yaml 未注册组件经类路径实例化；CognitiveMatrixCore 为 BaseSingleton，cls() 幂等返回单例且保留权重，增长作用在训练实例之上）
- **真实 grow**：CognitiveMatrixCore 经新 Mixin（matrix/grow_mixin.py）实现 grow_num_layers/grow_conv_layers——在 _wave_evolver 末尾追加恒等初始化 Conv3d（3×3×3 中心=1 其余=0，bias=0），前向数学等价；_param_version 自增
- **死代码清理**：hilbert/grow_mixin.py 的 grow_channels/grow_conv_layers 删除（wave_evolver 不再映射 hilbert；consciousness 区 num_layers 仍走 grow_layers noop）
- **验证**：20 项断言全过（映射/fallback/层数增长/前向等价/noop/降维/SIOF 链路两区）

## 九、结论（P216-SIOF）

- wave_evolver 区真实载体为 CognitiveMatrixCore._wave_evolver，num_conv_layers 现可**真实增长**（恒等层追加，前向等价）
- channels 语义=全局 state_dim（ArchitectureDims 对齐），无独立卷积通道载体——grow_channels 诚实 noop；如需独立通道架构属架构变更，另行专项
