# P312 跨机初始化入口 setup.py 崩溃与顶层包结构失配事故记录与修复方案

> **创建时间**: 2026-09-15
> **事故等级**: P0（初始化/启动入口不可用）
> **状态**: 已完成根因分析并复现，执行修复中
> **关联文档**: P174（硬编码接入事故诊断与配置驱动对齐改造专项方案）、P299（入口统一与训练递归对齐专项文档）、P308、P310

---

## 一、事故概述

### 1.1 事故现象

按 `setup.py` 自身文档说明"每次换电脑，第一次运行时执行 `python setup.py`"，实际执行结果**在第 4 步崩溃并返回非零退出码**：

```
============================================================
  天道系统 — WPS云盘同步 初始化
============================================================
  当前项目路径: C:\Users\17880\Desktop\Tiandao-system

[1/5] Python 版本
  Python 3.10.10

[2/5] 云盘同步 → 依赖检查+安装
  [OK] 所有核心依赖已就绪

[3/5] 数据目录
  [OK] 数据目录已就绪

[4/5] 云盘同步 → 路径自动修正
  [OK] launcher_config.json → 相对路径 (云盘兼容)
Traceback (most recent call last):
  File "C:\Users\17880\Desktop\Tiandao-system\setup.py", line 169, in <module>
    sys.exit(main())
  File "C:\Users\17880\Desktop\Tiandao-system\setup.py", line 145, in main
    create_env_file()
  File "C:\Users\17880\Desktop\Tiandao-system\setup.py", line 120, in create_env_file
    from tiandao.version import VERSION
ModuleNotFoundError: No module named 'tiandao.version'
```

- 复现命令：`python setup.py`（项目根目录）
- 实际退出码：`1`
- 中断位置：`[4/5]` → `create_env_file()` → `setup.py:120`

**后果**：`.env` 只写出了半截（缺 `TIANDAO_MODEL_VERSION`），`[5/5] 导入验证` 与"初始化完成"横幅从未执行，脚本对新机器宣告失败。

### 1.2 影响范围

| 影响项 | 状态 | 说明 |
|--------|------|------|
| 跨机初始化流程 | ❌ 中断 | `[4/5]` 抛未捕获异常，`[5/5]` 不可达 |
| `.env` 生成 | ❌ 不完整 | 仅含 `TIANDAO_PROJECT_ROOT`，缺版本号 |
| 依赖自检/安装 | ✅ 正常 | `[2/5]` 工作正常 |
| 数据目录创建 | ✅ 正常 | `[3/5]` 工作正常 |
| `launcher_config.json` 相对路径修正 | ✅ 正常 | `[4/5]` 前半段工作正常 |
| `activate_venv.bat` 清理 | ⚠️ 空转 | 该文件在本机不存在，函数无操作（非缺陷） |
| 用户对启动方式的认知 | ❌ 被误导 | 结束时打印的 3 条启动命令有 2 条指向不存在的路径 |

### 1.3 发现过程

本次核查由"根目录 `main.py` 与 `setup.py` 分别是什么"这一问题触发，在逐行核对 `setup.py` 时发现其导入了项目中并不存在的顶层包 `tiandao.version`，随后实机复现确认。

---

## 二、事实核对基线（修复依据）

> 以下全部为**实测结论**，非推断。

### 2.1 顶层包 `tiandao` 的真实身份

```
>>> import tiandao
tiandao = <module 'tiandao' (<_frozen_importlib_external._NamespaceLoader ...>)>
__path__ = ['...\\src\\tiandao']
__file__ = None            # ← 命名空间包（无 __init__.py）
hasattr(tiandao, '__version__') = False
tiandao.version  → ModuleNotFoundError: No module named 'tiandao.version'
tiandao.main     → ModuleNotFoundError: No module named 'tiandao.main'
```

`src/tiandao/` 目录下**只有 `_stubs` 与 `plugins` 两个子目录，没有任何 `.py` 文件**，因此它是一个空壳命名空间包 —— 能被 `import` 成功，但不提供任何能力。**这正是本事故的隐藏陷阱：`import tiandao` 不报错，让人误以为它是系统主包。**

### 2.2 真实包结构

| 路径 | 性质 | 说明 |
|------|------|------|
| `src/common/**` | 分层主包（L0_0 … L5_2） | 系统真正的主体代码 |
| `src/whole_brain/**` | 全脑组件 | 分布式/状态/训练等 |
| `src/systems/**` | 子系统域（tiandao/tianlao/tianwang…） | 各"天"字号子系统 |
| `src/systems/tiandao/version.py` | 版本薄壳 | 重导出 `common.L1_0_definitions.version` |
| `src/common/L1_0_definitions/version.py` | **版本真源** | `VERSION="0.0.0"`、`CODENAME=unified-perception`、`BUILD_DATE=2026-09-15` |
| `scripts/start.py` | **唯一启动入口（30→1）** | `python scripts/start.py [test/full/train/diagnose/verify/export]` |
| `main.py`（根） | 训练/推理启动入口 v2.0 | 头部自行 `sys.path` 插入 `src` 与 `src/common` |

### 2.3 `setup.py` 中失效的引用（逐条实测）

| # | 位置 | 写法 | 实测结果 |
|---|------|------|----------|
| Bug-1 | `create_env_file()` L120 | `from tiandao.version import VERSION` | `ModuleNotFoundError`，且**不在 try/except 内** → 直接崩溃退出 |
| Bug-2 | `main()` L149-150 | `import tiandao; tiandao.__version__` | `tiandao` 无 `__version__` → `AttributeError` → 被 except 捕获 → `return 1` |
| Bug-3 | 横幅 L163 | `python -m tiandao.main` | 无该模块 → 命令无效 |
| Bug-4 | 横幅 L162 | `python src/tiandao/core/stream_server.py --port 7860` | 无该路径（真实为 `src/common/L5_2_services/api/stream/server/`）→ 命令无效 |
| Bug-5 | 横幅 L164 | `python scripts/startup_diagnostic.py` | 该文件不存在（真实为 `python scripts/start.py diagnose`）→ 命令无效 |

> 说明：Bug-1 是**阻断性**的，Bug-2 是**次级阻断**（修好 Bug-1 后会立刻暴露），Bug-3/4/5 是**误导性**的（不阻断但会把用户引到死路）。

---

## 三、根因分析

### 3.1 直接原因

`setup.py` 是按"**假定工程存在一个顶层 `tiandao` 包，且该包有 `version.py` / `__version__` / `main` 模块**"这一旧架构假设编写的。而 P174 / P299 之后，工程的实际落点是：

- 主体代码统一收敛到 `src/common/**` 分层包；
- 启动入口统一收敛到 `scripts/start.py`（30→1）；
- 版本号唯一真源为 `common/L1_0_definitions/version.py`，其余皆为薄壳重导出。

`src/tiandao/` 只留下 `_stubs` 与 `plugins` 两个残留目录，成为"能被 import 的空壳"，于是这个假设**既不报错也不成立**，形成静默漂移。

### 3.2 共性根因（对齐 P174 原则）

肇事模式与本项目 P174 已定性的问题同源 —— **"写入方自行假设结构/路径，而不去读取唯一事实源"**：

| P174 禁止的反模式 | 本事故的等价表现 |
|-------------------|------------------|
| 硬编码模块路径 | `from tiandao.version import VERSION`（硬编码"顶层包"假设） |
| 硬编码启动方式 | 横幅硬编码 `python -m tiandao.main` 等 3 条命令 |
| 不查注册表/配置 | 不查真实包结构、不查 `scripts/start.py` 这一唯一入口 |
| 静默降级 | Bug-1 无 try/except（崩溃）；Bug-2 有 try/except 但把"用错对象"报成"导入失败"（误导） |

### 3.3 次生风险（本次未改，仅登记）

| 风险 | 位置 | 说明 |
|------|------|------|
| 相对路径依赖 CWD | `main.py` `[P308]/[P310]` 段 | `configs/language_model_tree.yaml`、`configs/weight_migration/qwen_standard_mapping.yaml`、`data/checkpoints` 均为相对路径，仅当 CWD=项目根时成立；换 CWD 启动会静默跳过（不报错） |
| 无守卫的属性访问 | `main.py` `unified_train_step` L1541/1545 | `self.language_model`、`self.memory_model` 直接访问无 `hasattr` 守卫，若脑区加载失败会 `AttributeError` |

---

## 四、修复方案

### 4.1 原则

1. **对齐唯一事实源**：版本号从 `common.L1_0_definitions.version` 读，不自行假设 `tiandao.version`；
2. **不阻断**：辅助信息（版本号）获取失败必须降级，不得中断初始化主流程；
3. **诚实验证**：`[5/5]` 验证"系统真正依赖的包"（`common.*`），而不是空壳 `tiandao`；
4. **命令必须可执行**：横幅给出的每条命令都必须是本项目真实存在的入口。

### 4.2 改动清单

| 编号 | 函数/位置 | 修复前 | 修复后 |
|------|-----------|--------|--------|
| F-1 | `create_env_file()` | `from tiandao.version import VERSION`（无保护） | 从 `common.L1_0_definitions.version` 读取；失败降级为 `unknown`，并保证 `src` 在 `sys.path` 上 |
| F-2 | `main()` `[5/5]` | `import tiandao` + `tiandao.__version__` | 导入 `common.L1_0_definitions.version` 与 `common.L2_0_tools.config.brain_region_loader`，并打印脑区数量 |
| F-3 | `main()` 横幅 | `python -m tiandao.main` | `python scripts/start.py`（全链） |
| F-4 | `main()` 横幅 | `python src/tiandao/core/stream_server.py --port 7860` | `python main.py`（训练/推理入口 v2.0） |
| F-5 | `main()` 横幅 | `python scripts/startup_diagnostic.py` | `python scripts/start.py diagnose`（诊断） |

---

## 五、执行结果

### 5.1 修改文件

- `setup.py`（仅此一个文件）

### 5.2 验证证据

| 验证项 | 命令 | 期望 | 实测 |
|--------|------|------|------|
| 修复前复现 | `python setup.py` | 复现崩溃 | ✅ exit 1，`ModuleNotFoundError: tiandao.version` |
| 修复后执行 | `python setup.py` | exit 0，走完 5 步 | 见 5.3 |
| 真源版本读取 | `python -c "from common.L1_0_definitions.version import VERSION"` | `0.0.0` | ✅ |
| 依赖包可导入 | `python -c "... BrainRegionConfigLoader ..."` | 29 个脑区 | ✅ |

### 5.3 修复后实际输出

```
============================================================
  天道系统 — WPS云盘同步 初始化
============================================================
  当前项目路径: C:\Users\17880\Desktop\Tiandao-system

[1/5] Python 版本
  Python 3.10.10

[2/5] 云盘同步 → 依赖检查+安装
  [OK] 所有核心依赖已就绪

[3/5] 数据目录
  [OK] 数据目录已就绪

[4/5] 云盘同步 → 路径自动修正
  [OK] launcher_config.json → 相对路径 (云盘兼容)
  [OK] .env 已更新为当前项目路径

[5/5] 导入验证
  [OK] 版本真源 common.L1_0_definitions.version = 0.0.0
  [OK] 脑区配置加载器就绪 (29 个脑区)

============================================================
  ✅ 初始化完成 — WPS云盘同步就绪
============================================================

  启动命令 (P312 修复: 均指向本项目真实存在的入口):
    全链启动:   python scripts/start.py            # 唯一启动入口 (30→1)
    训练/推理:  python main.py                     # 统一启动入口 v2.0
    诊断检测:   python scripts/start.py diagnose
```

`SETUP_EXIT=0`，五步全通过。

---

## 六、附：认知纠偏 —— P308/P310 门控"空转"判定予以撤销

### 6.1 曾经（错误）的判定

在核查根 `main.py` 时，曾基于"源码全文搜索 `self.language_model =` 只能搜到 `# [DEPRECATED P174]` 注释行"得出：

> ❌ 「`self.language_model` 从未被赋值 → `[P308]`/`[P310]` 的门控 `hasattr(self,'language_model') and ... is not None` 恒为假 → 两段逻辑是空转，需要改造。」

### 6.2 该判定为何错误

`self.language_model` **不是**通过字面赋值 `self.language_model = ...` 设置的，而是由 P174 **配置驱动加载循环**用 `setattr` 动态注入的（`main.py` L443-467）：

```python
attr_map = {
    "language": "language_model",
    "vision": "model",
    "memory": "memory_model",
    ...
}
for region_name, config in self._brain_region_loader.get_all_configs().items():
    ...
    instance = self._brain_region_loader._instantiate_one(region_name, config, comp_device, {})
    if instance is not None:
        attr_name = attr_map.get(region_name)
        if attr_name and not hasattr(self, attr_name):
            setattr(self, attr_name, instance)      # ← 这里注入 self.language_model
```

**字面 grep 天然无法命中 `setattr` 形式的赋值** —— 这是一个搜索方法论层面的漏判，与"代码缺陷"无关。

### 6.3 反驳证据（实测）

1. **属性确实会被写入**：`TiandaoSystem.__init__` 未定义 `self.language_model`，因此 P174 循环中 `not hasattr(self, attr_name)` 判定为真，`setattr` 必然执行。

2. **脑区可成功实例化**（实测命令与输出）：

```
>>> loader = BrainRegionConfigLoader(); cfg = loader.load_all_configs()
>>> inst = loader._instantiate_one("language", cfg["language"], "cpu", {})
脑区 language 移动到设备失败: Torch not compiled with XPU enabled   # 仅告警，不阻断
REGIONS 29
HAS_LANGUAGE True
INST FourHeadLanguageModel
HAS_EMB True
```

3. **代码本身即依赖该属性存在**：`main.py` `unified_train_step` 在 L1541/L1545 **无任何 `hasattr` 守卫**地直接访问 `self.language_model` / `self.memory_model`。若该属性真的不存在，联合训练步会立即 `AttributeError` —— 反证"属性必然存在"是本系统的既定契约。

### 6.4 结论

| 项 | 结论 |
|----|------|
| `[P308]` 权重自动加载门控 | ✅ 运行时成立，`auto_load(self.language_model, "language_region")` 会执行 |
| `[P310]` 权重映射加载器门控 | ✅ 运行时成立（`configs/weight_migration/qwen_standard_mapping.yaml` 实际存在） |
| `[P310]` 参数扩散引擎门控 | ✅ 运行时成立，`source_dim` 取自 `language_model.embedding.weight.shape[1]` |
| 是否需要把门控改为"P174 配置驱动" | ❌ **不需要** —— 该门控本身已建立在 P174 配置驱动的产物之上，改造属无依据改动 |

因此**原计划的"执行 B：改造 P308/P310 门控"予以撤销**，仅保留本条纠偏记录，代码不动。

---

## 七、后续步骤（本次未执行，已登记）

1. `[P308]/[P310]` 段内的相对路径（`configs/...`、`data/checkpoints`）建议改为基于 `PROJECT_ROOT` 的绝对路径，避免换 CWD 启动时静默跳过；
2. `unified_train_step` L1541/L1545 建议补充 `hasattr` 守卫，使"脑区加载失败"能给出明确错误而非 `AttributeError`；
3. `fix_venv_script()` 当前在本机空转（`activate_venv.bat` 不存在），如未来恢复该文件需回归验证；
4. P310 §八 所列"集成到 main.py"一项，实际已由 `main.py` 的 `[P310]` 段落完成（`LanguageModelTree` / `WeightMappingLoader` / `ParameterDiffusionEngine` 均已接入），建议回填 P310 文档状态。

---

## 八、执行记录

| 项 | 内容 |
|----|------|
| 执行日期 | 2026-09-15 |
| 改动文件 | `setup.py`（F-1~F-5）；`scripts/check_ghost_doc_links.py`（登记 14 条 `data/**` 白名单） |
| 回归验证 | `python setup.py` → exit 0（五步全过，见 5.3） |
| 自检回归 | `python scripts/check_ghost_imports.py` → exit 0（5857 引用 / 68 白名单 / 0 待修复）；`python scripts/check_ghost_doc_links.py` → exit 0 |
| 未改动 | `main.py` 等其余文件（P308/P310 门控判定已撤销，见第六章） |

### 8.1 白名单登记说明（`data/**`）

`check_ghost_doc_links.py` 复跑时报告 22 条未白名单幽灵链接，去重后为 14 个 `data/**` 目标。核查结论：

- `data/**` 为**运行时产物目录**，被 `.gitignore` 排除（如第 159 行 `data/training_cache/`）且**不随 WPS 云盘同步**；
- 设计文档以绝对路径引用它们，是作为"已完成训练/治理"的**历史证据**；
- 换机/清理数据目录后本机不存在，属**跨机产物缺失**，非文档缺陷。

故按既有白名单机制登记这 14 条（历史引用保留），并注记原因，使自检回到 exit 0。
