# 天道系统目录规范

## 核心原则

**目录结构本身就是命名空间。** 文件名只表达"是什么"，目录表达"属于谁"和"在哪一层"。禁止把层级、功能域、子模块信息塞进文件名。

## 为什么需要这份规范 —— 重复实现的根因

原始八层架构（Layer 0-7，91 模块，2133 文件）只定义了每层"应该放什么"，没有定义"不能依赖什么"和"模块应该放在哪个目录"。AI 在扩展功能时没有骨架约束，看到多个目录下有类似模块就各自复制一份，导致同一算法散落在 core/、models/、pipelines/、modules/ 四个目录各有一份。

**典型案例：视觉感知模块。** vision/ 做底层算法（图像配准、亚像素对齐、特征提取），visual/ 做上层捕获与认知管道（屏幕/摄像头捕获、管道编排、认知输出）。两个目录之间没有明确的依赖方向约束，各自独立发展。AI 扩展时看到两边都有特征提取，不知道该用哪个、该放哪个目录，就两边各复制一份。本质上就是依赖方向没定——目录规范没写 vision 是底层、visual 是上层、visual 只能单向依赖 vision。

**结论：重复实现不是算法扩展的错，是扩展时没有骨架约束。** 目录规范就是那个约束——告诉 AI "这个算法属于哪一层、放在哪个目录、只能依赖哪些模块"。有了这个，扩展算法就是往正确的位置加一个文件，而不是到处复制。

## 目录树（五层金字塔，单向依赖）

```
src/common/
├── adapters/              # 外部依赖封装与硬件适配（PyTorch, numpy, opencv 等）
│   └── 只能被上层引用，自身不依赖项目内任何模块
├── definitions/           # 纯数据定义、常量、类型、权限配置
│   └── 只能依赖 adapters，禁止 import toolkit/foundation/engines/runtime
├── toolkit/               # 无状态工具函数、通用算法、路径管理、校验器
│   └── 只能依赖 adapters/definitions，禁止 import foundation/engines/runtime
├── foundation/            # 基类、抽象类、接口定义、mixins
│   └── 只能依赖 adapters/definitions/toolkit，禁止 import engines/runtime
├── engines/               # 具体模块实现（认知、感知、记忆、推理、训练等）
│   └── 只能依赖 adapters/definitions/toolkit/foundation，禁止 import runtime
└── runtime/               # 应用层：启动入口、API、编排、系统管理
    └── 可依赖所有下层
```

## 目录深度硬约束：不超过 5 层

五层金字塔（adapters → definitions → toolkit → foundation → engines → runtime）是固定的架构深度，不会再超过。目录树深度也控制在 4-5 层——最深的路径如 `src/common/engines/cognitive/memory/retrieval/vector_store.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->，五层目录到头。

原始八层架构时目录深度无上限，路径能到七八层甚至更深，import 解析自然就慢。现在五层金字塔把层数锁死，不会再出现以前那种路径深到解析不过来的情况，也不会出现把层级、功能域、子模块全塞进一个文件名的膨胀。

## 单向依赖规则（硬约束）

| 层级 | 可依赖 | 禁止依赖 |
|------|--------|----------|
| adapters | 无（仅外部库） | definitions/toolkit/foundation/engines/runtime |
| definitions | adapters | toolkit/foundation/engines/runtime |
| toolkit | adapters, definitions | foundation/engines/runtime |
| foundation | adapters, definitions, toolkit | engines/runtime |
| engines | adapters, definitions, toolkit, foundation | runtime |
| runtime | 所有下层 | 无 |

**核心教训：分层必须同时定义正向归属和负向依赖禁止。** 原始八层架构只定义每层"应该放什么"，未定义"不能依赖什么"，导致网状循环依赖。单向依赖规则就是负向约束——每层明确知道自己不能依赖谁。

## 主模块调度子模块 = 依赖方向

主模块调度子模块的合作关系本质是依赖方向问题。方向对（主模块在高层、子模块在低层、单向 import），调度就是简单调用，不会触发级联重载或静默失败。方向乱（互相 import），合作就互相绊脚。

算法插件区同理：插件是子模块，主调度器是主模块，插件永不回头依赖调度器，动态加载才安全。

## 子目录命名规范

- 子目录用功能域命名，不用层级前缀：`memory/` 而不是 `engines_memory/`
- 一个功能域如果包含多个子模块，用子目录拆分：
  ```
  engines/cognitive/
  ├── __init__.py
  ├── wave_monitor/
  │   ├── __init__.py
  │   ├── analyzer.py
  │   ├── core.py
  │   ├── types.py
  │   └── visualizer.py
  └── attention/
      ├── __init__.py
      └── ...
  ```
- 文件名短小，只表达"是什么"：`analyzer.py` 而不是 `cognitive_wave_monitor_analyzer.py`

## 每个目录的 __init__.py 规则

- 每个目录必须有 `__init__.py`
- `__init__.py` 只暴露该目录想对外提供的接口，内部实现细节不暴露
- 外部代码 import 目录，不 import 内部文件路径：
  ```python
  # 正确
  from tiandao.engines.cognitive.wave_monitor import WaveMonitor

  # 错误
  from tiandao.engines.cognitive.wave_monitor.core import WaveMonitorCore
  ```

## 门禁机制

1. **import 检查脚本** `scripts/check_import_health.py`：扫描所有 import，验证是否违反单向依赖规则
2. **pre-commit hook**：每次提交前自动运行检查脚本，违规则拒绝提交
3. **layer_map.yaml**：记录每个模块归属的层级，检查脚本以此为准

## 迁移原则

- 从叶子节点（被依赖最多、依赖别人最少）开始往上逐层归位
- 先标记分层，确认无循环依赖后再改 import 路径
- 禁止边分析边改——分析完、确认完、一次性搬

---

## 根目录非 src 目录标准化（2026-06-26 执行）

以下目录不属于 src/tiandao 五层金字塔，但同样遵守"文件名只表达是什么，目录表达归属"的核心原则。

### deployments — 部署层

标准化后结构：
```
deployments/
├── __init__.py
├── api.py              # 原 api_service.py，去 _service 后缀
├── config.py           # 原 config_manager.py，去 _manager 后缀
├── knowledge.py        # 原 knowledge_ai_security.py，去 _ai_security 后缀
├── monitor.py          # 原 monitor_ai_security.py
├── start.py            # 原 start_ai_security.py
├── unified.py          # 原 unified_deployment.py，去 _deployment 后缀
├── update.py           # 原 update_ai_security.py
├── configs/            # 部署配置（含 ecosystem.config.js、production.json）
└── slurm/              # 集群调度配置（含 tiandao.slurm，原 tiandao_tiandao.slurm）
```

规则：`_service`、`_manager`、`_ai_security`、`_deployment` 均为冗余后缀——目录 `deployments` 已表达归属，文件名只需表达"是什么"。`ecosystem.config.js` 从根层移入 `configs/`。空目录 `docker` 已删除。

### configs — 配置层

标准化规则：
- 去 `_config` 后缀：`continuous_learning_config.json` → `continuous_learning.json`，`launcher_config.json` → `launcher.json`，`model_storage_config.yaml` → `model_storage.yaml`，`auto_scan_config.yaml` → `auto_scan.yaml`，`attention_config.yaml` → `attention.yaml`，`dimension_config.yaml` → `dimension.yaml`，`pretrained_config.yaml` → `pretrained.yaml`，`storage_config.yaml` → `storage.yaml`，`system_config.yaml` → `system.yaml`
- 例外：`jepa_world_model_config.yaml` 保留——`world_model_config` 是"世界模型配置"的整体语义，`_config` 不是冗余后缀
- 清理：空目录 `module_config.yaml`、`path_mappings.json` 已删除；示例文件 `tiandao_config.example.json` 移入 `_legacy/`
- 格式混用（`.yaml` 与 `.json` 并存）暂未统一——需逐个确认引用方后再改

### client — 客户端层

标准化后结构：
```
client/
├── android/            # Android 客户端（build.gradle, settings.gradle, build_apk.bat）
├── desktop/            # Electron 桌面客户端（package.json, main.js, index.html）
├── mobile/             # Flutter 移动端（pubspec.yaml, lib/, test/）
├── terminal/           # 终端客户端（tiandao_terminal.py, tiandao_ws_server.py, screen_terminal_bridge.py）
└── web/                # Web 前端（纯 HTML/CSS/JS，无服务端代码）
```

规则：`client/web` 中原混入的 4 个 Python 服务端脚本（`chat_server.py`、`sync_server.py`、`sensor_server.py`、`user_auth.py`）已移入 `services/`；`users.db` 已移入 `data/`。客户端目录只放客户端代码。

### services — 服务层 + 第三方参考区

```
services/
├── chat_server.py      # 从 client/web 归位
├── sync_server.py      # 从 client/web 归位
├── sensor_server.py    # 从 client/web 归位
├── user_auth.py        # 从 client/web 归位
├── implementations/
├── references/
└── third_party/
```

**第三方参考区声明（2026-08-21 用户确认）**：`implementations/` / `references/` / `third_party/` 三个子目录存放**第三方参考项目**——用途=用户下载第三方参考项目 + 未来系统学习资源。**不是系统数据**：
- **禁止移入 `data/`**（data/ 只放系统运行时产物，见下）；
- 保留在 services/（非数据区）不动，不参与 src/ 金字塔、不接线、不进训练数据管道；
- 是"学习资源/参照物"，不是"系统组成部分"——登记为已知非标准但合理保留。

### data — 数据层

```
data/
├── users.db            # 从 client/web 归位
├── ...                 # 80+ 子目录（运行时产物：logs, checkpoints, weights, snapshots 等）
```

规则：`data/` 放所有运行时产物，禁止任何数据文件出现在 `src/` 或 `client/` 中。


---

## 2026-07-01 补充：tiandao_system.json 配置路径对齐

标准化去 _config 后缀后，configs/tiandao_system.json 的 imports 段引用路径未同步更新，导致配置加载器找不到文件。

### 修复内容

**configs/resources/ 子目录标准化（5个文件）：**
- ision_config.yaml → ision.yaml
- sensor_config.yaml → sensor.yaml
- model_config.yaml → model.yaml
- world_model_config.yaml → world_model.yaml
- model_architecture_config.yaml → model_architecture.yaml

**tiandao_system.json imports 引用路径同步（12处）：**

根层8处：
- ttention_config → ttention.yaml
- dimension_config → dimension.yaml
- pretrained_config → pretrained.yaml
- model_storage → model_storage.yaml
- uto_scan → uto_scan.yaml
- launcher → launcher.json
- storage_config → storage.yaml
- continuous_learning → continuous_learning.json

resources 子层4处：
- 
esources.vision → ision.yaml
- 
esources.sensor → sensor.yaml
- 
esources.model → model.yaml
- 
esources.world_model → world_model.yaml

验证结果：全部37个引用路径解析通过，0缺失。
