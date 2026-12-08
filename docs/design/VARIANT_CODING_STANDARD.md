# 变体编码规范 — 根治硬编码接线

> 版本: v2.0
> 目标: 禁止通过 `from .variants.xxx import` 硬编码选择变体，全部改为配置驱动
> 状态: ✅ 全量改造完成（4099 个文件清零）

---

## 1. 问题定义

### 1.1 旧模式（禁止）

```python
# ❌ 禁止: 硬编码变体选择，新增/替换变体必须改代码
from common.L4_1_models.transformer.variants.hermes import HermesTransformer
from common.L4_1_models.transformer.variants.sana_blocks import SanaBlock
from common.L4_1_models.attention.variants.fourhead import FourHeadAttention
```

问题:
- 变体选择固化在代码中，无法通过配置切换
- 新增变体需要修改所有引用点
- 导致变体文件膨胀，难以治理

### 1.2 新模式（强制）

```python
# ✅ 正确: 配置驱动，零代码修改即可切换变体
from common.L4_1_models.transformer import create_transformer
model = create_transformer("hermes_transformer", dim=512, num_heads=8)

# ✅ 正确: 获取变体类（不实例化）
from common.L4_1_models.transformer import get_transformer_class
cls = get_transformer_class("sana_block")
```

收益:
- 新增变体只需: 写文件 → 注册配置 → 完成
- 调用方零代码修改
- 配置联动闭环: assembly → wiring → 工厂 → 实例

---

## 2. 架构规范

### 2.1 分层职责

```
L3 基类层 (common.L3_0_base.base.variant_factory)
    └── VariantFactoryBase          ← 统一工厂基类
        ├── register(name, cls/path/name)  ← 注册变体
        ├── create(name, **kwargs)         ← 创建实例
        └── load_from_assembly(tag)        ← 从配置加载

L4 模块层 (common.L4_1_models.<module>)
    ├── factory.py                  ← 模块级工厂实例
    │   ├── get_xxx_factory()       ← 获取工厂单例
    │   ├── create_xxx()            ← 便捷创建函数
    │   └── list_xxx_variants()     ← 列出可用变体
    ├── variants/                   ← 变体实现（仅被工厂引用）
    │   ├── hermes.py
    │   └── sana.py
    └── __init__.py                 ← 暴露工厂，不直接暴露变体

L5 应用层 (调用方)
    └── from common.L4_1_models.transformer import create_transformer
```

### 2.2 模块工厂实现模板

每个含 `variants/` 子目录的 L4 模块，必须提供 `factory.py`:

```python
# common/L4_1_models/<module>/factory.py
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None

def get_xxx_factory():
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.<module>",
            variants_package="variants",
        )
        _factory.load_from_assembly("<module>_variants")
    return _factory

def create_xxx(variant_name: str, **kwargs):
    return get_xxx_factory().create(variant_name, **kwargs)
```

### 2.3 配置文件注册规范

在 `configs/model/cognitive/cognitive_matrix_assembly.yaml` 中注册变体时，必须添加 `tags`:

```yaml
cognitive_regions:
  encoding_cortex:
    components:
      - name: hermes_transformer
        class_path: common.L4_1_models.transformer.variants.hermes
        class_name: HermesTransformer
        tags: [transformer_variants]    # ← 必须，供工厂加载
        default_config:
          dim: 768
          n_heads: 12
```

---

## 3. 调用规范

### 3.1 创建实例

```python
# ✅ 推荐: 使用便捷函数
from common.L4_1_models.transformer import create_transformer
model = create_transformer("hermes_transformer", dim=512)

# ✅ 备选: 使用工厂实例
from common.L4_1_models.transformer import get_transformer_factory
factory = get_transformer_factory()
model = factory.create("hermes_transformer", dim=512)
```

### 3.2 获取类（用于继承/类型检查）

```python
from common.L4_1_models.transformer import get_transformer_class
cls = get_transformer_class("sana_block")
assert issubclass(cls, BaseTransformer)
```

### 3.3 列出可用变体

```python
from common.L4_1_models.transformer import list_transformer_variants
variants = list_transformer_variants()
# {'hermes_transformer': {...}, 'sana_block': {...}, ...}
```

---

## 4. 禁止清单

以下代码模式 **严格禁止**:

| 禁止模式 | 原因 | 替代方案 |
|---------|------|---------|
| `from .variants.xxx import SomeClass` | 硬编码变体选择 | `create_xxx("some_class", ...)` |
| `from .variants import *` | 批量硬编码导入 | `list_xxx_variants()` |
| `importlib.import_module(f".variants.{name}")` | 动态硬编码路径 | `factory.create(name)` |
| 在 `__init__.py` 中 `from .variants.xxx import ...` | 包级硬编码 | 仅暴露工厂函数 |
| 条件分支选择变体: `if use_sana: from .sana import ...` | 代码层决策 | 配置层决策 |

---

## 5. 新增变体流程

```
Step 1: 创建变体文件
    src/common/L4_1_models/<module>/variants/my_variant.py

Step 2: 注册到配置
    编辑 configs/cognitive_matrix_assembly.yaml
    添加组件条目，tags 包含 "<module>_variants"

Step 3: 完成
    零代码修改，工厂自动发现新变体
```

---

## 6. 存量改造路线

### 阶段1: 建立工厂基类与模块工厂（已完成）
- [x] L3 基类层: `VariantFactoryBase` / `AutoDiscoverVariantFactory`
- [x] L4 模块工厂: transformer, matrix, attention, sensory, consciousness, evolution, integrations, predictor, dream
- [x] 示范改造: `dynamic.py`, `bridge.py`, `base.py`, `core.py`, `intent.py`, `system.py`, `codec.py`

### 阶段2: 外部文件批量改造（已完成）
覆盖范围:
- **integrations**: FlowCognitiveBridge, VisualToCognitiveBridge, PERCEPTION_BRIDGE, video_perception
- **consciousness**: ConsciousnessDaemon, ConsciousnessConvergenceMonitor, EmergentConsciousnessAdapter
- **evolution**: OffspringHatchery
- **transformer/attention**: DeepTransformerStack, ModularAttention, OptimizedFourHeadAttention, EnhancedCognitiveAttentionLightweight, SlidingWindowFourHeadAttention
- **matrix**: CognitiveMatrixUnified, get_multimodal_system, MultimodalFusion
- **sensory**: AudioEncoder, AudioDecoder, AudioLMModel, VoiceEmbeddingManager, OVDDetector, MultimodalSensorHub
- **liquid**: LiquidNeuronSystem, LiquidCognitiveBridge
- **distillation**: EmergentConsciousnessAdapter

### 阶段3: variants 内部解耦（已完成）
- [x] consciousness variants: `_types`↔`_utils`, `continuity`, `sync_engine`, `sync_metrics`
- [x] matrix variants: `multimodal`↔`_types`
- [x] attention variants: `unified`↔`fourhead`/`transformer`
- [x] transformer variants: `ensemble`↔`sparse_attention`
- [x] memetics variants: `propagator`, `scheduler`, `solidifier`↔`pool`

### 阶段4: 建立检查机制（已完成）
- [x] CI 脚本: `scripts/lint_variant_wiring.py`
- [x] 规则: ERROR 拦截 `from.*variants.*import`，WARN 拦截 `import.*variants`
- [x] 允许列表: 工厂文件、`__init__.py`、re-export 入口

---

## 7. 检查工具

```bash
# 检测硬编码变体 import（全量扫描 4099 个文件）
python scripts/lint_variant_wiring.py --scan-all

# 验证配置联动
python scripts/validate_config_linkage.py
```

---

## 8. 改造统计

| 指标 | 改造前 | 改造后 |
|------|--------|--------|
| 问题文件数 | 40 | 0 |
| 硬编码导入 (ERROR) | 51 | 0 |
| 模块工厂覆盖 | 3 | 9 |
| 全量文件扫描 | 4099 | 4099 |

**关键原则**: 新增变体只需 `写文件 → 注册配置 → 完成`，零代码修改即可使用。
