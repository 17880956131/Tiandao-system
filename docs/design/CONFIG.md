# 天道系统 — 配置文件管理规范

> **全局主配置入口**: `configs/tiandao_system.json` — 引用全部子配置文件，一键加载驱动系统
> **配置驱动规范**: 详见 [docs/CONFIG_DRIVEN_ARCHITECTURE.md](docs/CONFIG_DRIVEN_ARCHITECTURE.md)
> **开发强制规则**: 详见 [.trae/rules/project_rules.md](.trae/rules/project_rules.md)

## 1. 配置架构

```
configs/
├── tiandao_system.json              ← 全局主配置 (v2.0, 唯一入口)
│   imports: 引用38个子配置文件
│   components: 45个组件按Tier分组
│   optimizer / scheduler / training / bridges
│
├── module_integration.yaml          ← 模块集成主入口 (≤1000行)
│   _import_dir: "modules/"          ← 指向子文件目录
│   version / description / ...      ← 元数据 + 覆盖
│
├── orchestrator_registry.json       ← 训练编制器组件注册表
├── weight_registry.yaml             ← 权重/参数/数据注册表
├── training_core.json               ← 训练参数配置
├── attention_config.yaml            ← 注意力多头配置
├── system_config.yaml               ← 系统运行时配置
│
└── modules/                         ← 子配置文件目录 (43个)
    ├── _meta.yaml                   ← 元数据 (版本/描述/拓扑/调度)
    ├── _init_order.yaml             ← 初始化顺序 (780条目)
    ├── _pipelines.yaml              ← 管道配置
    ├── _system_mount.yaml           ← 系统挂载点
    ├── _hardware_profiles.yaml      ← 硬件配置
    ├── core.yaml ~ core_part14.yaml ← core层模块 (14个文件)
    ├── models.yaml ~ models_part13.yaml ← models层模块 (13个文件)
    ├── alias_part1.yaml             ← 别名 (前半)
    ├── alias_part2.yaml             ← 别名 (后半)
    ├── cognitive.yaml               ← 认知层
    ├── execution.yaml               ← 执行层
    ├── model.yaml / service.yaml / services.yaml
    ├── system.yaml / utils.yaml / visual.yaml
    └── _module_config_loader.yaml   ← 加载器自身注册
```

## 2. 配置叠加规则 (ConfigStack)

### 2.1 加载顺序 (优先级从低到高)

```
子文件目录 (configs/modules/*.yaml)    ← 低优先级
  ↓ 按 _priority + 文件名排序
  ↓ modules → 深度合并
  ↓ alias_map → 深度合并
  ↓ 顶层键 → 浅覆盖

主文件 (configs/module_integration.yaml) ← 高优先级
  ↓ 覆盖子文件中同名的顶层键
  ↓ 新增 `training_data_pipeline` 等主文件专属配置
```

### 2.2 合并语义

| 键类型 | 合并方式 | 说明 |
|--------|----------|------|
| `modules` | 深度合并 | 同名模块检查 `module_id` 一致性，冲突报错 |
| `alias_map` | 深度合并 | 同名别名检查值一致性，冲突报错 |
| 其他顶层键 | 浅覆盖 | 高优先级文件的同名键直接覆盖低优先级 |

### 2.3 `_priority` 字段

子文件中的 `_priority: N` 控制加载顺序，N 越大优先级越高：

```yaml
# core_high_priority.yaml
_priority: 100
modules:
  critical_module:
    module_id: "tiandao.L5_0_core.critical"
    enabled: true

# core_normal.yaml
_priority: 0   # 默认值
modules:
  normal_module:
    module_id: "tiandao.L5_0_core.normal"
```

## 3. 维护规范

### 3.1 文件大小限制

| 文件级别 | 最大行数 | 说明 |
|----------|:--:|------|
| 主配置文件 | ≤1000 | 只存放 `_import` 指令 + 元数据 + 少量覆盖 |
| 子配置文件 | ≤1000 | 按层 (layer) 拆分模块和别名 |

### 3.2 新增模块

在对应的层文件中添加模块条目：

```yaml
# configs/modules/core.yaml (或 core_partN.yaml)
modules:
  my_new_module:
    module_id: "tiandao.L5_0_core.my_new_module"
    python_path: "tiandao.L5_0_core.my_new_module"
    description: "新模块描述"
    layer: core
    dependencies: ["core"]
    exports: ["MyNewClass"]
    enabled: true
```

### 3.3 覆盖已有模块

在主配置文件中覆盖 (高优先级)：

```yaml
# configs/module_integration.yaml
modules:
  some_existing_module:
    enabled: false          # 禁用子文件中的模块
    # 或修改其他字段
```

### 3.4 新增别名

在对应的子文件中添加：

```yaml
# configs/modules/alias_part1.yaml (或 alias_part2.yaml)
alias_map:
  "中文名": "module_key"
  "英文别名": "module_key"
```

### 3.5 子文件拆分

当子文件接近 1000 行时，按序号拆分：

```
core.yaml           → core.yaml + core_part2.yaml
models.yaml         → models.yaml + models_part2.yaml
```

或按功能拆分：

```
core_training.yaml  ← 训练相关
core_inference.yaml ← 推断相关
core_utils.yaml     ← 工具类
```

## 4. 代码加载方式

### 4.1 推荐方式

```python
from tiandao.L5_0_core.module_config_loader import load_config, reload_config

config = load_config()                # 缓存加载
config = load_config(force_reload=True)  # 强制重载
```

### 4.2 向后兼容

旧代码中的以下导入仍然有效：

```python
from tiandao.L5_0_core.module_config_loader import load_module_config
config = load_module_config()  # → load_config() 的别名
```

### 4.3 调试工具

```python
from tiandao.L5_0_core.module_config_loader import (
    print_config_summary,
    validate_config,
    get_config_path,
    get_loaded_files,
)

print_config_summary()      # 打印加载摘要
report = validate_config()  # 返回完整性报告
n = get_loaded_files()      # 已加载的文件数
path = get_config_path()    # 实际加载路径
```

## 5. 配置加载流程图

```
启动
  │
  ├─→ 读取 configs/module_integration.yaml (主入口)
  │     │
  │     ├─→ 解析 _import_dir: "modules/"
  │     │     │
  │     │     └─→ 扫描 configs/modules/*.yaml (43个子文件)
  │     │           │
  │     │           ├─→ 按 _priority + 文件名排序
  │     │           ├─→ 逐文件加载
  │     │           └─→ 收集到 layers[]
  │     │
  │     ├─→ 解析 _import: ["file1.yaml", "file2.yaml"]
  │     │     └─→ 追加到 layers[]
  │     │
  │     └─→ 主文件自身键 → layers[] (最高优先级)
  │
  ├─→ 合并 layers[]
  │     │
  │     ├─→ modules: 深度合并 (检查冲突)
  │     ├─→ alias_map: 深度合并 (检查冲突)
  │     └─→ 其他键: 浅覆盖 (后覆盖前)
  │
  └─→ 返回完整配置 dict
        ├─ modules: {780个模块}
        ├─ alias_map: {687个别名}
        ├─ init_order: [780条目]
        ├─ system_mount / hardware_profiles / ...
        └─ _meta / version / description
```

## 6. 变更历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v4.0 | 2026-06 | ConfigStack 叠加加载器 + 主文件精简至43行 |
| v3.0 | 2026-06 | 拆分子文件目录 (42个文件, 每个≤1000行) |
| v2.0 | 2026-04 | 单文件 YAML (10026行) |

## 7. 附录

### 7.1 当前统计

```
主文件:     43 行 ✅
子文件数:   43 个 ✅
最大子文件: 781 行 (_init_order.yaml) ✅
总模块:    781 (780 启用)
总别名:    687
文件总数:  44 (1主 + 43子)
```

### 7.2 相关文件

| 文件 | 作用 |
|------|------|
| [config_loader.py](../src/common/L1_0_definitions/config/module_registry/config_loader.py) | ConfigStack 配置叠加加载器 |
| [module_integration.yaml](../configs/module_integration.yaml) | 主配置入口 |
| [modules/](../configs/modules/) | 子配置文件目录 |
| [verify_integration.py](../scripts/verify_integration.py) | 配置完整性验证脚本 |
