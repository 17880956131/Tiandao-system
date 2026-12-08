# 全脑模型版本化与 API 统一专项方案

> 联动文档：
> - [全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md)
> - [脑区工作流动态扩展专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区工作流动态扩展专项方案.md)（工作流注册表参考）
> - [预训练种子三版本迭代叠加专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/预训练种子三版本迭代叠加专项方案.md)（种子版本参考）
> - [全脑模型孤立架构整合专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全脑模型孤立架构整合专项方案.md)（BrainSoul 主入口）
>
> 日期：2026-08-01
> 状态：✅ 端到端验证通过（9/9）

---

## 一、问题诊断

### 1.1 用户核心关切

1. **全脑模型能否被其他人通过 API 调用** —— 当前不能（无独立端点）
2. **模型品牌不换版本** —— 后端已实现 brand_config.yaml 的 canonical/display 分离，但前端硬编码"天道"
3. **版本衍射** —— 当前版本衍射机制只覆盖"类名/路径"，完全缺失"模型版本"维度
4. **API 一次性搞定** —— 当前 Flask 双 app 架构，无统一入口，请求体无 model/version 字段
5. **前端选版本** —— Web 工作间有下拉选择器但模型列表硬编码，桌面/MCP/命令全缺

### 1.2 现状审计（证据聚焦）

| 维度 | 现状 | 证据 |
|---|---|---|
| 版本衍射机制 | ❌ 无 `VERSION_DIFFRACTION` 类型 | [name_migration_map.json](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/name_migration_map.json) 全文 grep 0 命中 |
| 模型注册表 | ❌ 按单一 name 作 key，后注册覆盖前者 | [model_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/model_registry.yaml) 13 个模型无 version 字段 |
| WeightRegistry 版本 | 🟡 仅 generation 世代堆栈，非版本切换 | [weight_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/weight_registry.py) API 有 version 参数，YAML 无对应字段 |
| 全脑模型 API 端点 | ❌ 无独立端点，仅通过 `/api/chat` 间接调用 | [chat.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/servers/chat.py) `route_nl → _try_internal_model` |
| API 统一入口 | 🟡 Flask 双 app，无单一入口 | [chat.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/servers/chat.py) + [dashboard.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/stream/server/dashboard.py) |
| api_registry.yaml | 🟡 5 组端点，全脑模型未列入 | [api_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/api_registry.yaml) core/perception/learning/admin/bridge |
| 品牌配置 | ✅ 后端已实现 canonical/display 分离 | [brand_config.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/brand_config.yaml) |
| 前端品牌展示 | ❌ 硬编码"天道" | [index.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/index.html) `<span class="brand">天道</span>` |
| Web 版本选择 | 🟡 下拉选择器已实现，模型列表硬编码 | [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html) 第 357-378 行 |
| 桌面/MCP/命令 | ❌ 全缺 | [bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/mcp/bridge.py) 工具参数无 model/version |
| BrainSoul 版本身份 | ❌ 仅有包级 `__version__="1.2.0"` | [whole_brain/__init__.py:22](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/__init__.py#L22) |

### 1.3 两个根因缺口

1. **版本维度从未被建模** —— 所有衍射/迁移/注册机制都围绕"类名/路径"展开，"模型版本"作为独立维度在整个系统中不存在
2. **全脑模型无独立 API 身份** —— 仅作为 `/api/chat` 的内部组件被间接调用，无标准化推理端点，请求/响应无 model/version 字段

---

## 二、设计目标

### 2.1 核心目标

| 编号 | 目标 | 验收标准 |
|---|---|---|
| G1 | **版本衍射机制** | 新增 `VERSION_DIFFRACTION` 类型 + `VERSION_ALIAS_REDIRECT` 兼容模式，与现有 CLASS_RENAME/PATH_ALIAS_DIFFRACTION 并列 |
| G2 | **多版本共存注册表** | ModelVersionRegistry 支持 `(model_id, version)` 二元组作 key，多版本共存不覆盖 |
| G3 | **统一 API 端点** | 新增 `/api/brain/think` 端点，请求体含 `model`/`version` 字段，响应标准化 |
| G4 | **品牌不换版本** | 前端从 `/api/brand/config` 动态拉取品牌信息，brand_config.yaml 的 canonical 不变 |
| G5 | **前端动态模型列表** | 前端从 `/api/brain/models` 动态拉取可用模型版本列表，不再硬编码 |
| G6 | **api_registry.yaml 扩展** | 新增 `brain` 端点组，注册 `/api/brain/think`、`/api/brain/models`、`/api/brand/config` |

### 2.2 设计原则

1. **品牌与版本正交**：品牌是 display 层概念（display_name 可切换），版本是 model 层概念（version 字段独立）。切换品牌不影响版本，切换版本不影响品牌。
2. **向后兼容**：现有 `/api/chat` 不改动，新增 `/api/brain/think` 作为统一推理端点。BrainSoul 单例模式保留。
3. **配置驱动**：所有模型版本、品牌信息通过 YAML 配置，不硬编码。
4. **动态激活+优雅降级**：模型版本不可用时降级到默认版本并 log warning，不崩溃（符合用户偏好 L8/L13）。

---

## 三、架构设计

### 3.1 版本衍射机制扩展

在 [name_migration_map.json](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/name_migration_map.json) 的 `migration_ambiguous` 段中新增第三类条目：

```json
{
  "model_id": "whole_brain",
  "old_version": "1.0",
  "new_version": "1.2",
  "type": "VERSION_DIFFRACTION",
  "reason": "全脑模型版本迭代 1.0→1.2，旧版本请求重定向到新版本",
  "deprecated_since": "2026-08-01",
  "compat_mode": "VERSION_ALIAS_REDIRECT"
}
```

**三种衍射类型并列**：

| 类型 | compat_mode | 覆盖维度 | 已有/新增 |
|---|---|---|---|
| `CLASS_RENAME` | `NAME_LOOKUP_REDIRECT` | 类名 | ✅ 已有 ~113 条 |
| `PATH_ALIAS_DIFFRACTION` | `PATH_REEXPORT` | 路径 | ✅ 已有 ~380 条 |
| `VERSION_DIFFRACTION` | `VERSION_ALIAS_REDIRECT` | 模型版本 | 🆕 本次新增 |

### 3.2 ModelVersionRegistry 多版本共存注册表

新增 [src/common/L4_1_models/base/registry/model_version_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/registry/model_version_registry.py)：

```python
class ModelVersionRegistry:
    """多版本共存模型注册表 — (model_id, version) 二元组作 key

    与现有 ModelRegistry 的区别：
    - ModelRegistry: 单一 model_id 作 key，后注册覆盖前者
    - ModelVersionRegistry: (model_id, version) 二元组作 key，多版本共存

    查找规则：
    1. 精确匹配 (model_id, version)
    2. 版本别名重定向（VERSION_DIFFRACTION）
    3. 降级到 (model_id, "latest")
    """
    def register(self, model_id, version, model_instance, metadata=None): ...
    def get(self, model_id, version="latest"): ...
    def list_versions(self, model_id): ...
    def list_models(self): ...
```

### 3.3 全脑模型统一 API 端点

新增 [src/common/L5_2_services/api/servers/brain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/servers/brain.py)：

**端点设计**：

| 端点 | 方法 | 功能 | 请求体 | 响应 |
|---|---|---|---|---|
| `/api/brain/think` | POST | 统一推理 | `{"input": "...", "model": "whole_brain", "version": "1.2", "stream": false}` | `{"text": "...", "model": "...", "version": "...", "consciousness": {...}}` |
| `/api/brain/models` | GET | 可用模型版本列表 | — | `[{"model_id": "whole_brain", "version": "1.2", "label": "天道 v1.2", "default": true}, ...]` |
| `/api/brand/config` | GET | 品牌配置 | — | `{"display_name": "天道", "canonical_name": "WholeBrainSystem", "cli_prompt": "tiandao> "}` |

**请求 schema**（标准化）：

```python
@dataclass
class BrainThinkRequest:
    input: str                    # 用户输入文本
    model: str = "whole_brain"    # 模型 ID
    version: str = "latest"       # 模型版本（"latest" 表示最新）
    stream: bool = False          # 是否流式返回
    context: dict = None          # 可选上下文
```

**响应 schema**（标准化）：

```python
@dataclass
class BrainThinkResponse:
    text: str                     # 主文本输出
    model: str                    # 实际使用的模型 ID
    version: str                  # 实际使用的版本
    consciousness: dict           # 意识状态（eci/phi/gwt 等）
    emotion: dict                 # 情感状态
    latency_ms: float             # 推理耗时
    degraded: bool                # 是否降级
```

### 3.4 配置文件扩展

#### 3.4.1 新增 configs/model_versions.yaml

```yaml
# 全脑模型版本注册表 — 配置驱动的多版本管理
version: "1.0"
description: "全脑模型版本注册表 — 与 model_registry.yaml 互补"

models:
  - model_id: "whole_brain"
    versions:
      - version: "1.2"
        label: "天道 v1.2"
        brain_soul_class: "BrainSoul"
        brain_soul_path: "whole_brain.interfaces.brain_soul.BrainSoul"
        weight_key: "self_assembling_model"
        default: true
        status: active
        description: "全脑认知意识模型 v1.2 — 当前主版本"
      - version: "1.0"
        label: "天道 v1.0"
        brain_soul_path: "whole_brain.interfaces.brain_soul.BrainSoul"
        weight_key: "seed_models"
        default: false
        status: deprecated
        deprecated_since: "2026-08-01"
        replaced_by: "1.2"
        description: "全脑认知意识模型 v1.0 — 旧版本，重定向到 1.2"
      - version: "1.5-preview"
        label: "天道 v1.5 预览"
        brain_soul_path: "whole_brain.interfaces.brain_soul.BrainSoul"
        weight_key: "self_assembling_model"
        default: false
        status: experimental
        description: "全脑认知意识模型 v1.5 预览版 — 实验性"

  - model_id: "tiandao-mini"
    versions:
      - version: "1.0"
        label: "天道 Mini"
        brain_soul_path: "whole_brain.interfaces.brain_soul.BrainSoul"
        weight_key: "trunk_brain"
        default: true
        status: active
```

#### 3.4.2 扩展 api_registry.yaml

新增 `brain` 端点组：

```yaml
  # ── 全脑模型组（新增） ──
  - name: brain
    description: "全脑模型端点 — 统一推理 + 模型列表 + 品牌配置"
    enabled: true
    endpoints:
      - path: "/api/brain/think"
        methods: ["POST"]
        handler: "handle_brain_think"
        description: "全脑模型统一推理 — 支持模型/版本选择"
        auth: false
        rate_limit: true
        rate_limit_rps: 5
        enabled: true

      - path: "/api/brain/models"
        methods: ["GET"]
        handler: "handle_brain_models"
        description: "可用模型版本列表 — 前端动态拉取"
        auth: false
        rate_limit: false
        enabled: true

      - path: "/api/brand/config"
        methods: ["GET"]
        handler: "handle_brand_config"
        description: "品牌配置 — 前端动态拉取品牌信息"
        auth: false
        rate_limit: false
        enabled: true
```

### 3.5 前端动态化

#### 3.5.1 品牌动态拉取

修改 [index.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/index.html) 和 [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html)：

- 启动时 `fetch('/api/brand/config')` 拉取品牌信息
- 用返回的 `display_name` 替换硬编码的"天道"
- 用返回的 `cli_prompt` 设置输入框 placeholder

#### 3.5.2 模型列表动态拉取

修改 [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html) 的 `_buildToolbar()`：

- 启动时 `fetch('/api/brain/models')` 拉取可用模型版本列表
- 用返回的列表动态填充 `<select id="modelSel">`，不再依赖 workstation_components.yaml 的硬编码 `models` 列表
- 选中值通过 `/api/stream/chat` 或 `/api/brain/think` 传递

---

## 四、任务分解

### Phase 1：版本衍射机制（L1 + configs）

| 任务 | 文件 | 状态 |
|---|---|---|
| 1.1 新增 VERSION_DIFFRACTION 类型定义 | [src/common/L1_0_definitions/types/version_diffraction_types.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/types/version_diffraction_types.py)（新建） | ✅ done |
| 1.2 扩展 name_migration_map.json | [configs/wiring/name_migration_map.json](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/name_migration_map.json) | ✅ done |
| 1.3 新增 model_versions.yaml | [configs/model_versions.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/model_versions.yaml)（新建） | ✅ done |

### Phase 2：多版本共存注册表（L4_1）

| 任务 | 文件 | 状态 |
|---|---|---|
| 2.1 实现 ModelVersionRegistry | [src/common/L4_1_models/base/registry/model_version_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/registry/model_version_registry.py)（新建） | ✅ done |
| 2.2 注册全脑模型多版本 | 同上 + BrainSoul 集成 | ✅ done |
| 2.3 版本查找+降级逻辑 | 精确匹配→别名重定向→latest 降级 | ✅ done |

### Phase 3：统一 API 端点（L5_2）

| 任务 | 文件 | 状态 |
|---|---|---|
| 3.1 实现 brain.py 端点 | [src/common/L5_2_services/api/servers/brain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/servers/brain.py)（新建） | ✅ done |
| 3.2 扩展 api_registry.yaml | [configs/api_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/api_registry.yaml) | ✅ done |
| 3.3 请求/响应 schema | brain.py 内 dataclass | ✅ done |
| 3.4 集成 BrainSoul.think() | brain.py → ModelVersionRegistry → BrainSoul | ✅ done |

### Phase 4：前端动态化

| 任务 | 文件 | 状态 |
|---|---|---|
| 4.1 品牌动态拉取 | [index.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/index.html) + [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html) | ✅ done |
| 4.2 模型列表动态拉取 | [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html) `_buildToolbar()` | ✅ done |

### Phase 5：验证与文档

| 任务 | 文件 | 状态 |
|---|---|---|
| 5.1 端到端验证脚本 | [scripts/_tmp_verify_brain_api.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_verify_brain_api.py)（新建） | ✅ done |
| 5.2 更新全文档联动索引 | [docs/design/全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md) | ✅ done |
| 5.3 更新本专项方案状态 | 本文档 | ✅ done |

---

## 五、联动关系

### 5.1 上游依赖

- [全脑模型孤立架构整合专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全脑模型孤立架构整合专项方案.md) —— BrainSoul 主入口已收敛为 awaken/think/learn 三方法
- [预训练种子三版本迭代叠加专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/预训练种子三版本迭代叠加专项方案.md) —— 种子版本（Qwen2.5-0.5B/Qwen3-0.6B/Qwen3.5-0.8B）为版本衍射提供数据源

### 5.2 下游影响

- [脑区工作流动态扩展专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区工作流动态扩展专项方案.md) —— WorkflowRegistry 可参考 ModelVersionRegistry 的多版本共存模式
- [权重生命周期与演化产物管理专项方案.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/权重生命周期与演化产物管理专项方案.md) —— WeightRegistry 的 generation 机制可与 version 字段对齐

### 5.3 任务周期联动

- **Phase N-1**：全脑模型孤立架构整合（已完成）—— BrainSoul 收敛为统一入口
- **Phase N**（本方案）：版本化与 API 统一 —— 让全脑模型可被外部通过 API 调用，支持版本选择
- **Phase N+1**（方向）：分布式意识架构 —— 多实例全脑模型通过 API 网关水平扩展

---

## 六、风险与缓解

| 风险 | 缓解措施 |
|---|---|
| BrainSoul 单例模式与多版本冲突 | ModelVersionRegistry 注册的是"版本元数据+工厂函数"，不是多个 BrainSoul 实例。实际推理仍走单例 BrainSoul.think()，版本差异通过 weight_key 切换权重实现 |
| 前端硬编码改动影响现有用户 | 品牌动态拉取失败时降级到硬编码"天道"（优雅降级） |
| api_registry.yaml 扩展破坏现有路由 | 新增 brain 组独立于现有 5 组，不修改现有端点 |
| VERSION_DIFFRACTION 与现有衍射机制混淆 | 新类型独立于 CLASS_RENAME/PATH_ALIAS_DIFFRACTION，compat_mode 为新的 VERSION_ALIAS_REDIRECT，不混用 |

---

## 七、执行记录

### 2026-08-01 执行（端到端验证 9/9 通过）

| Phase | 任务 | 结果 | 证据 |
|---|---|---|---|
| 1 | 版本衍射机制 | ✅ | [version_diffraction_types.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/types/version_diffraction_types.py)（3 枚举+3 dataclass）+ name_migration_map.json §version_diffraction（3 条规则）+ [model_versions.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/model_versions.yaml)（4 模型 7 版本） |
| 2 | 多版本共存注册表 | ✅ | [model_version_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/registry/model_version_registry.py)（(model_id,version) 二元组 + 三级降级查找 + 健壮的 configs 目录上溯探测） |
| 3 | 统一 API 端点 | ✅ | [brain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api/servers/brain.py)（/api/brain/think + /api/brain/models + /api/brand/config + BrainThinkRequest/Response schema）+ [api_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/api_registry.yaml) §brain |
| 4 | 前端动态化 | ✅ | [index.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/index.html)（品牌动态拉取+降级）+ [workstation.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/workstation.html)（模型列表动态拉取+降级） |
| 5 | 验证与文档 | ✅ | [_tmp_verify_brain_api.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_verify_brain_api.py) 9/9 通过 + 全文档联动索引已注册 |

#### 附带修复的 3 处导入错误（阻塞验证的预存 bug）

| 问题 | 根因 | 修复 | 遵守约束 |
|---|---|---|---|
| `cannot import name 'ModelRegistry' from model_factory` | L4_1 [model_factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/base/model_factory.py) 历史类重命名后未保留旧名别名，仅剩 `ModelRegistryBM` | 新增 `ModelRegistry = L3BaseModelRegistry` 别名（与 L3 model_factory.py 第 387-390 行一致） | 硬约束 L37 |
| `cannot import name 'URLChecker' (circular import)` | [api_registry/utils/__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/api_registry/utils/__init__.py) eagerly import pipeline→checker→URLChecker，而 api.integration.api_registry 尚未定义 URLChecker | 改为 PEP 562 延迟加载（与父包 api_registry/__init__.py 模式对齐） | 通用方法论 |
| 版本衍射未触发（1.0 直接返回而非重定向到 1.2） | `get()` 精确匹配命中 deprecated 记录后直接返回，未先尝试衍射 | deprecated 记录优先应用 VERSION_ALIAS_REDIRECT 衍射规则，无规则时才返回 deprecated | 设计语义 |

#### 验证脚本输出（9/9）

```
[1] L1 版本衍射类型定义:           ✅
[2] name_migration_map.json:       ✅
[3] model_versions.yaml:           ✅
[4] ModelVersionRegistry 加载:     ✅
[5] 三级降级查找:                   ✅ (精确/latest/衍射/降级 全通过)
[6] brain.py 模块导入与 schema:    ✅
[7] api_registry.yaml brain 组:    ✅
[8] index.html 品牌动态拉取:       ✅
[9] workstation.html 模型列表:     ✅
汇总: OK 9/9, FAIL 0/9
```

> 注：任务 1.1 设计稿原列 `migration_types.py`，实际落地文件名为 `version_diffraction_types.py`（语义更精准，专用于版本衍射类型，不与现有 migration_types 混淆）。
