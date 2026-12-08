> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 系统启动隐藏问题专项修复文档

> **日期**: 2026-07-18
> **测试范围**: 主系统启动深度诊断、知识图谱数据链路、接线初始化、对话生成链路
> **诊断脚本**: 动态诊断（full_system_test.py + 专项探针）
> **修复状态**: 进行中

---

## 一、问题总览

| # | 严重度 | 问题 | 影响范围 | 状态 |
|---|:----:|------|----------|:----:|
| 1 | P0 | KG 查询接口不匹配 — 知识图谱数据形同虚设 | 对话生成、知识检索 | 待修复 |
| 2 | P0 | 3/54 接线组件初始化失败 | WorkingMemory 语义种子、wiring 规则完整性 | 待修复 |
| 3 | P1 | 对话生成全部走 fallback — CognitiveLanguageGenerator 不生效 | 用户体验、对话质量 | 待修复 |
| 4 | P1 | 环境传感器状态检测属性名不匹配 | 测试脚本、传感器状态显示 | 待修复 |
| 5 | P1 | 自组织系统管道频率显示为 ?Hz | 测试脚本、自组织监控 | 待修复 |
| 6 | P1 | 总参数量显示为 ? | 启动日志、运维监控 | 待修复 |
| 7 | P2 | train_step 返回值缺少 lm_loss 字段 | 训练监控、损失分析 | 待修复 |
| 8 | P2 | 20+ 条"使用默认层配置"警告刷屏 | 日志可读性 | 待修复 |

---

## 二、问题根因分析与修复方案

### 问题 1: KG 查询接口不匹配 [P0]

**现象**:
- 启动日志显示 `📚 知识图谱: 8314 三元组, 7251 实体` ✅
- 但对话回答全部走 `fallback_generator`
- KG 查询永远返回空: `{'status': 'success', 'results': [], 'count': 0}`

**根因**:

调用方 [response.py:141](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py#L141-L149):
```python
kg_result = kg.process(user_input)  # user_input 是字符串
```

实现方 [graph.py:85](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/kg/graph.py#L85-L103):
```python
def process(self, input_data: Any) -> Any:
    if isinstance(input_data, dict):
        if 'query' in input_data:
            return self.query(input_data['query'])
    # 字符串输入不命中任何分支 → 返回 {"status": "success"}
    return {"status": "success"}
```

字符串输入直接走到最后一行的 `return {"status": "success"}`，不命中查询逻辑。

**修复方案**:
- 方案A（推荐）：修改 `response.py` 中调用方式，传入 `{'query': user_input}`
- 方案B：扩展 `KnowledgeGraph.process` 支持字符串输入（自动判定为查询）
- 同时：`respond()` 中 `kg_facts` 的提取逻辑需要适配 `query()` 返回的 dict 格式（`{results, count, status}`），当前期望 `list` 或 `dict['facts']`

**修复位置**:
- `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py`

---

### 问题 2: 3/54 接线组件初始化失败 [P0]

**现象**:
```
📡 接线编排: 51/54 组件已通过配置驱动初始化
```

**失败项详情**:

| 规则 ID | 错误信息 | 根因分类 |
|---------|---------|---------|
| `auto_register_startup` | 无 component 配置 | 非 bootstrap 规则被误匹配 |
| `bootstrap_working_memory` | `'str' object has no attribute 'write_semantic'` | `extra_classes` 获取错误 |
| `self_evolving_bootstrap_flow` | 无 component 配置 | 非 bootstrap 规则被误匹配 |

**根因**:

1. **auto_register_startup / self_evolving_bootstrap_flow**：
   - 这两条规则 `source: bootstrap_initiator` 但 `via: invoke_chain`，是流程编排规则，不是组件实例化规则
   - `BootstrapWiringAdapter.wire_all()` 过滤条件只看 `source == "bootstrap_initiator"`，没排除非实例化规则
   - 这两条规则没有 `component` 段 → `_get_component_config` 返回 None → 报"无 component 配置"

2. **bootstrap_working_memory**：
   - `class_name_extra` 定义了 `gaba`, `dual_memory` 等额外类
   - `_wire_one` 中 `extra_classes` 是 dict，但 `_seed_dual_memory_post_init` 期望 `extra_classes.get("dual_memory")` 返回类对象
   - 实际 `class_name_extra` 存的是类名字符串（`"DualHilbertMemory"`），不是类本身

**修复方案**:
1. `BootstrapWiringAdapter.wire_all()` 过滤条件增加 `via == "invoke"`，排除非实例化规则
2. `bootstrap_adapter.py` 中 `class_name_extra` 处理逻辑：从模块中获取实际类对象，再传入 post_init

**修复位置**:
- `src/common/L2_0_tools/connectors/bootstrap_adapter.py`

---

### 问题 3: 对话生成全部走 fallback [P1]

**现象**:
```
source: fallback_generator
```

**根因**（多层级）:
1. 第一层：KG 查询返回空（问题1导致）→ `kg_facts = []`
2. 第二层：`CognitiveLanguageGenerator.generate()` 返回的 `main_text` 是 "关于「xxx」，我没有找到相关信息。"
3. 第三层：`response.py:163` 判定 `"没有找到相关信息" in answer` → 走 fallback

**与问题 1 的关系**:
KG 数据是生成器的重要输入。修复问题 1 后生成质量应有所改善，但生成器本身的模板化回答也需要优化。

**修复方案**:
- 先修复问题 1（KG 查询链路）
- 观察修复后的生成质量，若仍走 fallback 再深入调查生成器逻辑

**修复位置**:
- 依赖问题 1 的修复

---

### 问题 4: 环境传感器状态检测属性名不匹配 [P1]

**现象**:
- 启动时显示：`摄像头: ✅  麦克风: ✅`
- 测试脚本显示：`摄像头=❌ 麦克风=❌`

**根因**:
测试脚本 [full_system_test.py:125](file:///c:/Users/17880/Desktop/Tiandao-system/full_system_test.py#L125-L126):
```python
has_camera = getattr(sensor, '_camera', None) is not None
has_mic = getattr(sensor, '_mic', None) is not None
```

EnvironmentSensor 实际属性:
- 摄像头: `_cap` (cv2.VideoCapture 对象)
- 麦克风: 无单独 `_mic` 属性，用 `_audio_stream`
- 状态标志: `camera_available`, `mic_available`

**修复方案**:
修改 `full_system_test.py` 中检测逻辑，使用 `camera_available` / `mic_available` 属性。

**修复位置**:
- `full_system_test.py`

---

### 问题 5: 自组织系统管道频率显示为 ?Hz [P1]

**现象**:
```
consciousness_loop: @ ?Hz
```

**根因**:
测试脚本 [full_system_test.py:179](file:///c:/Users/17880/Desktop/Tiandao-system/full_system_test.py#L179):
```python
freq = p.get('frequency', '?')
```

实际数据结构:
```python
{'name': 'consciousness_loop', 'hz': 2, 'priority': 100, 'born_cond': {}}
```

字段名是 `hz` 不是 `frequency`。

**修复方案**:
修改 `full_system_test.py` 中字段名从 `frequency` 改为 `hz`。

**修复位置**:
- `full_system_test.py`

---

### 问题 6: 总参数量显示为 ? [P1]

**现象**:
```
总参数量: ?
```

**根因**:
测试脚本读取 `orch._total_params`，但该属性不存在。

实际参数分布:
- `orch.model`: 34,929,846
- `_extension_modules` 中可训练模块: 41,855,662
- 总计约 **76,785,508** 参数

**修复方案**:
- 在 bootstrap 完成后计算总参数量，赋值到 `orch._total_params`
- 或修改测试脚本手动计算

**修复位置**:
- `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py`

---

### 问题 7: train_step 返回值缺少 lm_loss [P2]

**现象**:
```
lm_loss=?
```

**根因**:
`train_step()` 返回 dict 中无独立 `lm_loss` 字段。实际返回键:
```
loss, self_p, entropy, bridge_entropy, bridge_coherence,
vision_score, step, n_concepts, sub_losses
```

语言模型损失被合并到总 `loss` 中。

**修复方案**:
从 `sub_losses` 中提取 `lm_loss` 并提升到顶层返回，或在测试脚本中从 `sub_losses` 提取。

**修复位置**:
- 训练器相关代码（需定位）+ full_system_test.py

---

### 问题 8: "使用默认层配置"警告刷屏 [P2]

**现象**:
启动日志中有 20+ 条:
```
WARNING:RealTimeVisionEncoder:使用默认层配置，建议通过 layer_config 参数注入配置
WARNING:AmygdalaEmotionModule:使用默认层配置，建议通过 layer_config 参数注入
...
```

**涉及模块**:
PulseEncoder、HorizontalLiquidNeurons、VerticalLiquidNeurons、LiquidCoordinationEngine、
LiquidCognitiveBridge、BrainFluidOrchestrator、VisionEncoder、RealTimeVisionEncoder、
ActionExecutor、AmygdalaEmotionModule、CerebellumCMACController、SleepConsolidationSystem 等

**根因**:
这些模块的基类/装饰器在缺少 `layer_config` 参数时输出 WARNING 级别日志。
对于 L4 算法模块，默认配置是正常预期行为，不应警告。

**修复方案**:
- 将日志级别从 WARNING 降级为 DEBUG
- 或仅在生产模式下输出默认配置提示

**修复位置**:
- 需定位日志输出源（可能在基类或 mixin 中）

---

## 三、修复优先级

### 第一轮（立即修复）
1. ✅ 知识图谱 bootstrap 实例化（已修复）
2. 🔄 问题 1: KG 查询接口不匹配
3. 🔄 问题 2: 接线组件初始化失败

### 第二轮（修复后验证）
4. 问题 3: 对话生成 fallback（依赖问题 1 的修复效果）

### 第三轮（体验优化）
5. 问题 4: 环境传感器属性名
6. 问题 5: 自组织频率字段名
7. 问题 6: 总参数量
8. 问题 7: lm_loss 字段
9. 问题 8: 警告刷屏降级

---

## 四、验证标准

所有修复完成后，重新运行 `full_system_test.py`，应满足:

| 指标 | 目标 |
|------|------|
| 接线组件初始化成功率 | 54/54 (100%) |
| 知识图谱数据加载 | 8314 三元组, 7251 实体 |
| 对话生成来源 | ≥1 个问题走 cognitive_bridge+kg |
| 环境传感器显示 | 摄像头/麦克风状态与启动日志一致 |
| 自组织管道频率 | 显示具体数值（非 ?Hz） |
| 总参数量 | 显示具体数值（非 ?） |
| train_step lm_loss | 显示具体数值（非 ?） |
| WARNING 日志数 | 减少 80% 以上 |

---

## 五、关联文档

- [SYSTEM_TEST_ISSUES.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/SYSTEM_TEST_ISSUES.md) — 第一轮测试问题
- [RUNTIME_CALL_ORCHESTRATOR.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/RUNTIME_CALL_ORCHESTRATOR.md) — 运行时调用编排
- [ALIAS_DIFFRACTION.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ALIAS_DIFFRACTION.md) — 别名衍射机制
- [AUDIO_PATHWAY_FIX.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/AUDIO_PATHWAY_FIX.md) — 音频路径修复
