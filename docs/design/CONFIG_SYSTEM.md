# 天道系统配置系统文档

**文档版本**: 1.0  
**创建日期**: 2026-06-30  
**适用版本**: Tiandao v2026.05+

---

## 1. 配置系统概述

天道系统的配置系统采用 **分层配置架构**，支持模块化配置、热重载、配置验证等特性。

### 1.1 配置层级

```
configs/
├── module_integration.yaml          # 主配置入口
├── modules/                         # 模块配置目录
│   ├── subsystems/                   # 子系统配置（天字辈系统）
│   │   ├── tianyan.yaml            # 天眼系统配置
│   │   ├── tiandun.yaml            # 天盾系统配置
│   │   └── ...                     # 其他天字辈系统
│   ├── cognitive.yaml               # 认知模块配置
│   ├── core_attention.yaml          # 注意力模块配置
│   └── ...                         # 其他模块配置
├── hardware_registry.yaml           # 硬件注册表
├── model_registry.yaml              # 模型注册表
└── dependency_registry.yaml         # 依赖注册表
```

---

## 2. 配置加载机制

### 2.1 BaseConfigLoader

**位置**: `src/common/L3_0_base/base/config_loader.py`

**功能**: 通用 YAML 配置加载器基类

**特性**:
- 自动缓存（基于文件修改时间）
- 错误处理（配置文件不存在时使用默认值）
- 支持热重载

**用法**:
```python
from common.L3_0_base.base_config_loader import BaseConfigLoader

class MyConfig(BaseConfigLoader):
    pass

config = MyConfig("configs/my_config.yaml")
value = config["key"]  # 访问配置
config.reload()       # 重载配置
```

---

### 2.2 ConfigManager

**位置**: `src/common/L1_0_definitions/config/manager.py`

**功能**: 统一配置管理器

**特性**:
- 批量加载配置文件
- 配置缓存
- 配置查询（支持点分隔符路径）
- 热重载支持

**用法**:
```python
from common.L1_0_definitions.config.manager import ConfigManager

mgr = ConfigManager(project_root=".")
mgr.load_all()
value = mgr.get_value("module_integration.yaml", "version")
```

---

## 3. 子系统配置文件格式

### 3.1 文件结构

每个天字辈系统都有一个对应的 YAML 配置文件，位于 `configs/modules/subsystems/` 目录下。

**文件命名**: `{system_name}.yaml`（例如：`tianyan.yaml`）

### 3.2 配置格式

```yaml
# 子系统元数据
subsystem:
  name: tianyan                    # 系统名称
  version: '1.0'                   # 配置版本
  description: 描述文本             # 系统描述
  background: 背景说明             # 系统背景
  layer: business                  # 所属层级
  total_modules: 2                 # 模块总数
  init_order: managed_by_parent    # 初始化顺序

# 模块定义
modules:
  neuro_guard:                     # 模块名称
    module_id: tianyan.neuro_guard # 模块ID
    python_path: tianyan           # Python模块路径
    layer: business                # 模块层级
    description: 模块描述           # 模块描述
    exports:                       # 导出类列表
      - NeuroGuard
      - FlowTrajectoryPoint
      - GuardResult
    imports:                       # 依赖模块（可选）
      - other_module
    source_file: neuro_guard.py    # 源文件
    enabled: true                  # 是否启用
```

---

## 4. 核心配置文件说明

### 4.1 module_integration.yaml

**功能**: 模块集成配置主入口

**关键配置**:
- `version`: 配置版本
- `_import_dir`: 子文件目录
- `_import`: 显式导入文件
- `resolved_pipelines`: 管道定义列表

### 4.2 hardware_registry.yaml

**功能**: 硬件注册表

**内容**: 硬件设备配置、设备能力定义

### 4.3 model_registry.yaml

**功能**: 模型注册表

**内容**: 模型定义、模型能力、模型路径

### 4.4 dependency_registry.yaml

**功能**: 依赖注册表

**内容**: 模块依赖关系、依赖版本

---

## 5. 配置最佳实践

### 5.1 配置文件组织

1. **按层级组织**:  subsystem 配置放在 `subsystems/` 目录下
2. **按功能组织**: 相关配置放在同一个文件中
3. **使用描述性名称**: 配置文件名应清晰表达其内容

### 5.2 配置内容规范

1. **版本控制**: 每个配置文件应有版本号
2. **描述清晰**: 每个配置项应有明确描述
3. **默认值**: 为可选配置项提供默认值
4. **注释充分**: 复杂配置应有详细注释

### 5.3 配置验证

1. **YAML 语法验证**: 确保配置文件语法正确
2. **路径验证**: 确保 `python_path` 和 `source_file` 指向存在的文件
3. **依赖验证**: 确保 `imports` 中声明的依赖模块存在

---

## 6. 配置故障排查

### 6.1 配置文件未加载

**症状**: 配置文件中定义的模块未生效

**排查步骤**:
1. 检查配置文件是否在正确目录
2. 检查配置文件名是否正确
3. 检查 YAML 语法是否正确
4. 检查 `enabled` 字段是否为 `true`

### 6.2 模块路径错误

**症状**: 系统启动时报模块导入错误

**排查步骤**:
1. 检查 `python_path` 是否正确
2. 检查 `source_file` 是否存在
3. 检查模块是否在 Python 路径中

### 6.3 配置热重载失败

**症状**: 修改配置文件后，系统未应用新配置

**排查步骤**:
1. 检查文件修改时间是否更新
2. 检查是否调用了 `reload()` 方法
3. 检查是否有缓存问题

---

## 7. 参考文档

- 配置加载器实现: `src/common/L3_0_base/base/config_loader.py`
- 配置管理器实现: `src/common/L1_0_definitions/config/manager.py`
- 子系统配置示例: `configs/modules/subsystems/tianyan.yaml`
- 主配置入口: `configs/systems/integration/module_integration.yaml`

---

## 8. 更新历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2026-06-30 | 初始版本，描述配置系统架构和使用方法 |
