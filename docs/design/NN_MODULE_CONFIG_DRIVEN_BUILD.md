# 专项文档：nn.Module 组件配置驱动构建方案

## 1. 问题记录

### 1.1 当前改造中的硬编码问题

在将非训练组件改造为 `torch.nn.Module` 时，出现了新的硬编码构建模式：

**典型硬编码示例（反模式）**:
```python
class VisionEncoder(nn.Module, BaseModule):
    def __init__(self, ...):
        nn.Module.__init__(self)
        # ❌ 硬编码构建：类型、维度、激活函数全部写死在源代码中
        self.feature_projection = nn.Linear(self.feature_dim, self.feature_dim)
        self.feature_norm = nn.LayerNorm(self.feature_dim)
        self.feature_gate = nn.Linear(feature_dim, feature_dim)  # RealTimeVisionEncoder
```

**问题分析**:
| 硬编码项 | 影响 | 违背原则 |
|---------|------|---------|
| `nn.Linear` 硬编码 | 无法在不改代码的情况下调整层类型 | 硬编码构建 |
| 维度参数硬编码 (`feature_dim`) | 无法通过配置灵活调整 | 硬编码连接 |
| 激活函数缺失/硬编码 | 无法配置不同的非线性变换 | 硬编码编排 |
| 层结构顺序硬编码 | 无法调整网络拓扑 | 硬编码编排 |

### 1.2 PyTorch 的底层约束

PyTorch `nn.Module` 有一个**不可回避的约束**：
- 所有可学习参数必须在 `__init__` 中通过 `self.xxx = nn.SomeLayer(...)` 注册
- 只有注册后，`parameters()` 和 `state_dict()` 才能正确追踪
- 这是 PyTorch 框架的强制要求，不是设计选择

### 1.3 核心矛盾

| 约束 | 要求 |
|-----|------|
| 禁止硬编码构建 | 层结构应从配置动态创建 |
| PyTorch 注册约束 | 层必须在 `__init__` 中显式赋值到 `self` |
| 解决方案 | **配置驱动的动态注册** |

## 2. 配置驱动构建方案

### 2.1 设计原则

1. **YAML 配置定义层结构**：层类型、维度、激活函数等全部可配置
2. **动态注册到 Module**：通过统一的构建工具函数，根据配置动态创建层并注册到 `self`
3. **向后兼容**：无配置时降级为默认结构（但打印警告）
4. **四分离兼容**：可学习参数的配置也应从配置文件加载

### 2.2 配置格式示例

```yaml
# configs/layers/vision_encoder.yaml
vision_encoder:
  trainable_layers:
    - name: feature_projection
      type: Linear
      args:
        in_features: ${feature_dim}
        out_features: ${feature_dim}
      
    - name: feature_norm
      type: LayerNorm
      args:
        normalized_shape: ${feature_dim}
      
    - name: feature_gate
      type: Linear
      args:
        in_features: ${feature_dim}
        out_features: ${feature_dim}
```

### 2.3 动态构建工具

```python
# src\common\L3_0_base\models_neural\module_builder.py
class ModuleBuilder:
    """配置驱动的 nn.Module 构建工具"""
    
    @staticmethod
    def build_layers(container: nn.Module, layer_configs: list, context: dict = None):
        """
        根据配置动态构建层并注册到 container
        
        Args:
            container: 目标 nn.Module（层将注册为 container.xxx）
            layer_configs: 层配置列表
            context: 上下文变量，用于替换 ${xxx} 占位符
        """
        layers = {}
        for spec in layer_configs:
            layer = ModuleBuilder._create_layer(spec, context)
            layers[spec['name']] = layer
            # 注册到 container，满足 PyTorch 要求
            container.add_module(spec['name'], layer)
        return layers
    
    @staticmethod
    def _create_layer(spec: dict, context: dict = None):
        layer_type = spec['type']
        args = spec.get('args', {})
        
        # 解析 ${xxx} 占位符
        if context:
            args = ModuleBuilder._resolve_placeholders(args, context)
        
        # 获取对应的 nn 层类
        layer_class = getattr(nn, layer_type)
        return layer_class(**args)
```

### 2.4 组件改造后的结构

```python
class VisionEncoder(nn.Module, BaseModule):
    def __init__(self, 
                 model_type: str = 'lightweight', 
                 device: str = 'cpu',
                 layer_config: dict = None):  # 配置注入点
        nn.Module.__init__(self)
        
        # 如果没有配置，使用默认配置（但打印警告）
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.warning("使用默认层配置，建议通过 layer_config 参数注入")
        
        # 配置驱动的动态构建
        ModuleBuilder.build_layers(
            self, 
            layer_config['trainable_layers'],
            context={'feature_dim': self.feature_dim}
        )
```

## 3. 执行计划

### 3.1 步骤

1. **创建 `ModuleBuilder` 工具类** — 统一配置驱动的构建基础设施
2. **定义默认配置** — 为每个组件创建默认的 `get_default_layer_config()`
3. **修正已有组件** — 将硬编码构建替换为配置驱动构建
4. **验证** — 确保所有组件仍然可训练、可保存、可加载

### 3.2 四分离兼容性

配置驱动的构建方案与四分离机制完全兼容：
- **权重分离**：`state_dict()` 正常追踪所有动态注册的参数
- **参数分离**：层配置可以存储在 `data/params/*.yaml` 中
- **数据分离**：训练数据使用 `data/datasets/`
- **记忆分离**：运行时记忆使用 `data/memory/`

## 4. 记录案例

### 案例 1：VisionEncoder
- **改造前**：非 nn.Module，不可训练
- **改造后**：nn.Module，但硬编码 `nn.Linear` 和 `nn.LayerNorm`
- **修正后**：配置驱动动态构建，类型和维度均可配置

### 案例 2：RealTimeVisionEncoder
- **改造前**：纯 NumPy 特征提取
- **改造后**：nn.Module，但硬编码门控网络
- **修正后**：门控结构通过配置定义，可更换为注意力等其他机制

## 5. 执行记录

### 5.1 已完成的组件修正

| 组件 | 文件路径 | 状态 | 可学习参数 |
|------|---------|------|-----------|
| VisionEncoder | `sensory/vision_encoder.py` | ✅ 配置驱动 | 4 |
| RealTimeVisionEncoder | `matrix/variants/multimodal.py` | ✅ 配置驱动 | 6 |
| CognitiveLanguageGenerator | `cognitive/language/generator.py` | ✅ 配置驱动 | 4 |
| GraphEngine | `cognitive/engine/graph.py` | ✅ 配置驱动 | 4 |
| MultimodalFusion | `matrix/variants/multimodal.py` | ✅ 配置驱动 | 8 |
| HilbertConsciousnessSpace | `hilbert/consciousness_space.py` | ✅ 支持配置注入 | 1 |
| SNNProcessor | `snn/processor.py` | ✅ 原生 ModuleDict | 16 |

### 5.2 验证结果

```
所有组件验证通过:
- VisionEncoder: nn.Module=True, params=4
- RealTimeVisionEncoder: nn.Module=True, params=6
- CognitiveLanguageGenerator: nn.Module=True, params=4
- GraphEngine: nn.Module=True, params=4
- MultimodalFusion: nn.Module=True, params=8
- HilbertConsciousnessSpace: nn.Module=True, params=1
- SNNProcessor: nn.Module=True, params=16

自定义配置注入测试:
- RealTimeVisionEncoder(自定义配置): params=4
  - custom_proj.weight: torch.Size([64, 128])
  - custom_proj.bias: torch.Size([64])
  - custom_norm.weight: torch.Size([64])
  - custom_norm.bias: torch.Size([64])
```

### 5.3 关键代码变更

**改造前（硬编码）**:
```python
class VisionEncoder(nn.Module, BaseModule):
    def __init__(self, ...):
        nn.Module.__init__(self)
        # 硬编码构建
        self.feature_projection = nn.Linear(self.feature_dim, self.feature_dim)
        self.feature_norm = nn.LayerNorm(self.feature_dim)
```

**改造后（配置驱动）**:
```python
class VisionEncoder(nn.Module, BaseModule):
    def __init__(self, ..., layer_config: Optional[List[Dict]] = None):
        nn.Module.__init__(self)
        # 配置驱动构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
        ModuleBuilder.build_layers(self, layer_config, context={'feature_dim': self.feature_dim})
    
    @staticmethod
    def _get_default_layer_config():
        return [
            {'name': 'feature_projection', 'type': 'Linear', 'args': {'in_features': '${feature_dim}', ...}},
            {'name': 'feature_norm', 'type': 'LayerNorm', 'args': {'normalized_shape': '${feature_dim}'}}
        ]
```

## 6. 结论

将组件改造为 `nn.Module` 是**必须的**（否则无法实现端到端训练），但：
- ❌ 直接在 `__init__` 中硬编码 `nn.Linear(...)` 是**硬编码构建**
- ✅ 通过 `ModuleBuilder` 根据配置动态注册是**配置驱动构建**

两者都满足 PyTorch 的注册约束，但后者消除了硬编码，符合天道系统的架构原则。

### 回答用户的问题

**Q: 这种改造是硬编码吗，还是必须的？**

**A**: 
- 改造为 `nn.Module` 是**必须的** — PyTorch 要求可学习参数必须通过 `self.xxx = nn.Layer(...)` 注册
- 但**硬编码层的类型和结构不是必须的** — 通过 `ModuleBuilder` 配置驱动构建，既满足 PyTorch 约束，又消除硬编码
- 核心区别：`nn.Module.__init__()` 调用是必须的，`nn.Linear(...)` 硬编码是可以避免的

## 7. 执行记录（更新至 2026-07-13）

### 7.1 改造统计

| 指标 | 数据 |
|------|------|
| 总可训练组件 | 66 |
| nn.Module 组件 | 63 |
| torch.nn 内置模块 | 4 |
| 非学习组件 | 3（TripleLineVerification / KnowledgeGraph / BrainstormEngine） |
| 可训练率 | **95.5%** |
| 层配置注册表 | 27 组件 / 62 层 |

### 7.2 本轮新增改造

| 日期 | 组件 | 文件 | 说明 |
|------|------|------|------|
| 2026-07-13 | TinyEncoder | `common/L4_0_engines/cognitive/encoding/tiny_encoder.py` | 纯 numpy → nn.Module + 配置驱动，保留向后兼容接口 |
| 2026-07-13 | HilbertConsciousnessSpace | 修正 unified_training.yaml 中类名（CognitiveHilbertBridge → HilbertConsciousnessSpace，原本就是 nn.Module） |
| 2026-07-13 | lite_encoder / lite_predictor | 路径修正到新 TinyEncoder |
| 2026-07-13 | foundation. 前缀路径 | train_topology.yaml 中 foundation → common |

### 7.3 配置体系改造

| 文件 | 内容 |
|------|------|
| `unified_training.yaml` | 添加 assembly_ref 联动 + layer_config_ref 引用 + import_mode 模式切换 |
| `config_loader.py` | 新增 `_merge_assembly_components()` / `_load_layer_configs()` / `get_layer_config()` |
| `train_topology.yaml` | 修复 4 处失效引用 + foundation. 路径 |
| `training_core.json` | 添加 `_deprecated` 标记指向 unified_training.yaml |
| `pretrained.yaml` | 添加统一训练联动说明 |
| `continuous_learning.json` | 从空壳扩充为完整配置（7 大模块） |

### 7.4 四分离集成

| 文件 | 内容 |
|------|------|
| `four_separation_manager.py` | numpy ↔ state_dict 双向转换 + 双格式保存/加载 + 格式迁移 |
| `checkpoint.py` | save_checkpoint 自动同步权重到 `data/weights/separated/` |
| `bootstrap.py` | checkpoint 加载时同步注册到四分离管理器 |

### 7.5 非学习组件（无需改造）

| 组件 | 类 | 原因 |
|------|-----|------|
| `triple_verification` | TripleLineVerification | 三线验证编排器，无学习参数 |
| `knowledge_graph` | KnowledgeGraph | 知识图谱存储/查询，非神经网络 |
| `brainstorm_engine` | BrainstormEngine | 头脑风暴引擎，调度协调 |