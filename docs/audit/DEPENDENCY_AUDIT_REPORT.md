# Tiandao System 依赖管理与导入问题审计报告

**审计日期**: 2026-07-27  
**审计范围**: 依赖一致性、导入问题、架构合规性

---

## 执行摘要

本次审计共发现 **6 大类问题**，其中严重问题 1 个，重要问题 4 个，提醒类问题 1 个。

| 序号 | 问题类型 | 严重程度 | 数量 |
|------|----------|----------|------|
| 1 | venv_lock.txt 为空 | 🔴 严重 | 1 |
| 2 | requirements 与 pyproject.toml 不一致 | 🟠 重要 | 37 个依赖 |
| 3 | setup.py 依赖不完整 | 🟡 提醒 | 30 个缺失 |
| 4 | 未使用的 import | 🟡 提醒 | 28% 抽样文件 |
| 5 | 循环导入风险 | 🟠 重要 | 12 个循环 |
| 6 | 金字塔架构违例 | 🟠 重要 | 151 个向上导入 |

---

## 1. Requirements 文件一致性检查

### 1.1 文件概览

| 文件 | 依赖数量 | 用途 |
|------|----------|------|
| base.txt | 40 | 生产环境基础依赖 |
| dev.txt | 19 | 开发环境依赖 |
| venv_lock.txt | **0** | 锁定版本（应为完整列表） |

### 1.2 🔴 严重问题：venv_lock.txt 为空

**问题描述**: `requirements/venv_lock.txt` 文件几乎为空，仅包含注释，没有实际的锁定依赖。

**风险**:
- 无法确保不同环境间的依赖版本一致性
- CI/CD 流水线可能因依赖版本变更而失败
- 生产环境部署时可能引入未测试的新版本依赖
- 问题排查困难，无法准确复现历史环境

**建议**:
```bash
# 生成完整的锁定依赖列表
pip freeze > requirements/venv_lock.txt

# 或者使用 pip-tools
pip-compile requirements/base.txt -o requirements/venv_lock.txt
```

### 1.3 base.txt 与 dev.txt 差异分析

**仅在 dev.txt 中的依赖（15个）**:
- black (代码格式化)
- build (构建工具)
- flake8, flake8-docstrings (代码检查)
- isort (导入排序)
- memory-profiler, py-spy (性能分析)
- pytest, pytest-cov, pytest-mock (测试框架)
- setuptools, wheel (打包工具)
- sphinx, sphinx-rtd-theme (文档生成)
- types-setuptools (类型提示)

**仅在 base.txt 中的依赖（36个）**:
- 核心依赖: numpy, scipy, pandas, requests, pyyaml, psutil 等
- ML/AI: torch, torchvision, transformers, accelerate, scikit-learn, onnxruntime 等
- 计算机视觉: opencv-python, Pillow, pytesseract
- 桌面控制: pyautogui
- 音频: sounddevice
- 可视化: matplotlib, seaborn, plotly, networkx
- Web/API: flask, flask-cors, flask-socketio, aiohttp
- 安全: cryptography
- 工具: tqdm, click, colorama, python-dotenv, chardet, safetensors
- 类型检查: mypy, pylint, types-pyyaml, types-requests, types-Pillow
- 硬件加速: numba
- 农历: lunardate

### 1.4 版本不一致的依赖（4个）

| 依赖包 | base.txt 版本 | dev.txt 版本 | 建议 |
|--------|---------------|--------------|------|
| types-requests | >=2.0.0 | >=2.25.0 | 统一为更高版本 |
| pylint | >=3.0.0 | >=2.15.0 | base.txt 版本更高，建议 dev.txt 升级 |
| mypy | >=1.0.0 | >=0.950 | base.txt 版本更高，建议 dev.txt 升级 |
| types-pyyaml | >=6.0.0 | >=6.0 | 基本一致，建议统一格式 |

---

## 2. pyproject.toml 与 requirements 一致性

### 2.1 概览

| 来源 | 核心依赖 | 可选依赖 | 总计 |
|------|----------|----------|------|
| pyproject.toml | 23 | 39 | 55 |
| base.txt | 40 | - | 40 |

### 2.2 🟠 在 base.txt 但不在 pyproject.toml（11个）

这些依赖在 requirements/base.txt 中声明，但在 pyproject.toml 中缺失：

| 依赖包 | 用途分类 | 建议处理 |
|--------|----------|----------|
| accelerate | ML/AI | 添加到 ml 可选组 |
| click | 工具 | 添加到核心依赖 |
| colorama | 工具 | 添加到核心依赖 |
| lunardate | 工具 | 添加到 optional 组 |
| plotly | 可视化 | 添加到 visualization 组 |
| pytesseract | 计算机视觉 | 添加到 cv 可选组 |
| seaborn | 可视化 | 添加到 visualization 组 |
| sentencepiece | ML/AI | 添加到 ml 可选组 |
| types-Pillow | 类型检查 | 添加到 dev 组 |
| types-pyyaml | 类型检查 | 添加到 dev 组 |
| types-requests | 类型检查 | 添加到 dev 组 |

### 2.3 🟡 在 pyproject.toml 但不在 base.txt（26个）

这些依赖在 pyproject.toml 中声明，但在 base.txt 中缺失：

**可选功能组**:
- fastapi, uvicorn, gunicorn, websockets (api 组)
- soundfile, librosa, pydub (audio 组)
- snntorch, spikingjelly (snn 组)
- jieba (nlp 组)
- intel-extension-for-pytorch, openvino (hardware 组)
- onnxruntime, jax, jaxlib, numba, mlflow, hydra-core, gym, stable-baselines3, dataclasses-json (optional 组)
- mss, pynput (pipeline_io 组)

**开发工具**:
- black, flake8, isort, pytest (dev 组)

**分析**: 这些依赖中的大部分是 pyproject.toml 的可选依赖组，base.txt 只包含核心依赖，这种差异在一定程度上是合理的。但建议：
1. base.txt 应包含所有"必需"的核心依赖
2. 可选依赖应有明确的文档说明如何安装
3. 考虑在 base.txt 顶部添加 `-r` 引用说明

---

## 3. setup.py 依赖检查

### 3.1 概览

setup.py 中检查的依赖仅 **12 个**，远少于 base.txt 的 40 个。

**setup.py 检查的依赖**:
flask, mss, networkx, numpy, opencv-python, pillow, psutil, pyautogui, pynput, pyyaml, requests, scipy

### 3.2 差异分析

**在 setup.py 但不在 base.txt（2个）**:
- mss
- pynput

这两个依赖在 pyproject.toml 的 pipeline_io 组中，但 base.txt 中没有。

**在 base.txt 但不在 setup.py（30个）**:
包括 torch, transformers, pandas, matplotlib 等重要依赖都未在 setup.py 中检查。

### 3.3 问题分析

setup.py 的主要用途是 WPS 云盘同步后的初始化检查，它只检查了最核心的 12 个依赖。这是一个**合理的设计选择**，因为：
- 完整安装所有依赖耗时很长
- 某些依赖（如 torch）可能需要特殊安装方式
- 初始化脚本只确保系统能基本启动

**建议**:
1. 在 setup.py 中添加可选的"完整安装"模式
2. 明确区分"核心依赖"和"可选依赖"
3. 添加依赖安装的文档说明

---

## 4. 未使用的 Import 检测

### 4.1 抽样结果

- 抽样检查文件数：100 个（非 __init__.py 文件）
- 存在未使用 import 的文件：**28 个**（28%）

### 4.2 典型问题示例

**多余的 typing 导入**:
```python
# common/L0_0_adapters/external/import_hook.py
from typing import List  # 未使用

# common/L0_0_adapters/external/numpy_adapter.py
import sys  # 未使用
from typing import Optional, Any  # 未使用
```

**模块级导入未使用**:
```python
# common/L1_0_definitions/config/camera_config.py
from common.L0_0_adapters.hardware.camera.config import (
    register_camera_owner,
    get_camera_owner,
    read_camera_device_index,
    scan_camera_index,
    open_camera_silently,
)  # 全部未使用
```

### 4.3 风险与建议

**风险**:
- 增加模块加载时间
- 可能导致循环导入
- 代码可读性下降
- 误导读者认为这些依赖是必需的

**建议**:
```bash
# 使用 autoflake 自动移除未使用的导入
pip install autoflake
autoflake --remove-all-unused-imports --recursive --in-place src/

# 或者使用 pycln
pip install pycln
pycln src/ --all
```

---

## 5. 循环导入风险分析

### 5.1 导入图概览

- 总模块数：4,077
- 有导入关系的模块：2,171
- 检测到的循环导入：**12 个**

### 5.2 循环导入详情

#### 循环 #1: web_fetcher 模块内循环
```
common.L3_0_base.models_cognitive.web_fetcher.real
  → common.L3_0_base.models_cognitive.web_fetcher.gateway
  → common.L3_0_base.models_cognitive.web_fetcher.real
```
**层级**: L3（基础层）  
**风险等级**: 中  
**建议**: 将共享逻辑提取到独立的基础模块

#### 循环 #2: reasoner_factory 循环
```
common.L4_0_engines.agents.reasoners.reasoner_factory
  → common.L4_0_engines.agents.reasoners.local.model.reasoner
  → common.L4_0_engines.agents.reasoners.reasoner_factory
```
**层级**: L4（引擎层）  
**风险等级**: 中  
**建议**: 使用延迟导入或重构工厂模式

#### 循环 #3: pretrained 种子工具循环
```
common.L2_0_tools.seeds.pretrained_inject
  → common.L2_0_tools.seeds.pretrained_scan
  → common.L2_0_tools.seeds.pretrained_inject
```
**层级**: L2（工具层）  
**风险等级**: 低  
**建议**: 合并为单个模块或提取共享逻辑

#### 循环 #4-7: 系统编排循环（4个相关循环）
涉及模块:
- `common.L5_2_services.orchestrators.integration_orchestrator`
- `common.L5_1_system.tiandao_system`
- `common.L5_1_system.tiandao_system_init`
- `common.L5_1_system.registry`

**层级**: L5（应用层）  
**风险等级**: 高  
**说明**: 这是最复杂的循环组，涉及系统核心编排模块。多个循环相互关联。  
**建议**: 
1. 引入事件驱动架构解耦
2. 使用依赖注入模式
3. 将初始化逻辑与运行逻辑分离

#### 循环 #8: 安全矩阵循环
```
common.L4_0_engines.cognitive.security.matrix
  → common.L4_0_engines.cognitive.security.instance
  → common.L4_0_engines.cognitive.security.matrix
```
**层级**: L4（引擎层）  
**风险等级**: 中

#### 循环 #9-10: 安全防护循环（2个相关）
涉及模块:
- `common.L4_0_engines.safety.security.ai.virus.defense`
- `common.L4_0_engines.safety.security.cognitive.immune.bridge`
- `common.L4_0_engines.safety.security.emergency_response`

**层级**: L4（引擎层）  
**风险等级**: 中高

### 5.3 循环导入的常见解决方案

| 解决方案 | 适用场景 | 实现复杂度 |
|----------|----------|------------|
| 重新组织代码结构 | 循环是因结构不合理导致 | 中 |
| 延迟导入（函数内 import） | 循环只在特定路径触发 | 低 |
| 依赖注入 | 高层依赖低层接口 | 中 |
| 事件驱动/观察者模式 | 模块间需要通知而非直接调用 | 高 |
| 合并模块 | 两个模块高度耦合 | 低 |

---

## 6. 金字塔架构跨层导入违例检测

### 6.1 金字塔架构规则回顾

根据 `configs/layers/layers.yaml` 定义的七层架构：

| 层级 | 名称 | 允许依赖的层级 |
|------|------|---------------|
| L0 | adapters | 无 |
| L1 | definitions | L0 |
| L2 | toolkit | L0, L1 |
| L3 | foundation | L0, L1, L2 |
| L4 | engines | L0, L1, L2, L3 |
| L5 | runtime | L0, L1, L2, L3, L4 |
| L6 | business | 所有低层 |

**核心规则**: 低层不能导入高层（向上导入），也不能跳过中间层（跨层导入）。

### 6.2 违例统计

| 违例类型 | 数量 |
|----------|------|
| 向上导入（低层导入高层） | **151** |
| 跨层导入（跳过中间层） | 0 |
| 总计 | 151 |

### 6.3 向上导入违例分布

**按源层级分布**:

| 源层级 | 违例数 | 典型问题 |
|--------|--------|----------|
| L1 → L2 | 2 | 定义层导入工具层 |
| L2 → L3 | 2 | 工具层导入基础层 |
| L2 → L4 | 147 | 工具层直接导入引擎层（最严重） |
| 其他 | 0 | - |

### 6.4 典型违例分析

#### L1 → L2 违例（2个）

**示例**:
```python
# common/L1_0_definitions/types/extraction_types.py
from common.L2_0_tools.path.canon import ...  # 违反：L1 不能导入 L2

# common/L1_0_definitions/types/language/chinese/multimodal/aligner.py
from common.L2_0_tools.importer.dynamic import ...  # 违反：L1 不能导入 L2
```

**问题**: L1（定义层）应该只有纯数据定义，不能依赖工具层。

**建议**:
- 将路径规范化函数移到 L0 或 L1 内部
- 动态导入逻辑应在更高层处理
- 类型定义应保持纯净，无业务逻辑依赖

#### L2 → L4 违例（147个，最严重）

**重灾区文件**:
```
common/L2_0_tools/connectors/bootstrap_adapter.py
```
该文件导入了大量 L4 引擎层模块，包括：
- vision.generative.vision.encoder
- cognitive.curiosity.environment_learner
- research.godel
- cognitive.integrations.bridges.trainable.consciousness
- infra.topology.dynamic.topology.executor
- transformer.variants.deep_stack
- modeling.self.assembling.model
- cognitive.fingerprint
- ... 等等

**问题分析**:
- `bootstrap_adapter.py` 位于 L2 工具层，但直接依赖 L4 引擎层
- 这违反了金字塔架构的"单向依赖"原则
- 会导致低层模块不稳定，受高层变更影响

**建议方案**:
1. **依赖倒置**: 在 L3 foundation 层定义抽象接口，L2 依赖接口，L4 实现接口
2. **插件机制**: L2 提供注册接口，L4 模块在启动时自动注册
3. **配置驱动**: 通过配置文件指定实现类，L2 动态加载
4. **文件下移**: 如果 bootstrap_adapter 确实需要 L4 依赖，应将其移到 L4 或 L5

### 6.5 架构整改优先级

| 优先级 | 整改项 | 预计工作量 | 收益 |
|--------|--------|------------|------|
| P0 | bootstrap_adapter.py 重构 | 高 | 消除 147 个违例 |
| P1 | L1 → L2 的 2 个违例 | 低 | 恢复定义层纯净性 |
| P2 | L2 → L3 的 2 个违例 | 低 | 工具层与基础层解耦 |

---

## 7. 综合建议与改进路线图

### 7.1 立即处理（P0 - 本周内）

1. **修复 venv_lock.txt**
   - 生成完整的依赖锁定文件
   - 纳入版本控制

2. **bootstrap_adapter.py 架构整改**
   - 这是最大的架构违例源（147个）
   - 建议采用依赖倒置模式重构

### 7.2 短期处理（P1 - 2周内）

1. **统一依赖管理**
   - 以 pyproject.toml 为唯一权威来源
   - 使用 pip-tools 生成 requirements 文件
   - 同步 base.txt 和 pyproject.toml 的核心依赖

2. **修复循环导入**
   - 优先处理 L5 系统编排层的循环（4个）
   - 其次处理安全模块循环（3个）

3. **清理未使用的 import**
   - 使用 autoflake 或 pycln 批量清理
   - 将清理规则加入 pre-commit hooks

### 7.3 中期处理（P2 - 1个月内）

1. **完善 setup.py**
   - 添加完整/最小安装模式
   - 与 requirements 保持同步

2. **建立架构守护机制**
   - 将跨层导入检查加入 CI/CD
   - 使用 `_scan_jump_imports.py` 作为门禁
   - 新代码必须通过架构检查才能合并

3. **版本号统一**
   - 统一 base.txt 和 dev.txt 中的版本范围
   - 建立依赖版本升级流程

### 7.4 长期建议（P3 - 3个月内）

1. **引入依赖注入框架**
   - 减少模块间直接依赖
   - 提高可测试性

2. **模块化拆分**
   - 将大模块拆分为更小的、职责单一的模块
   - 明确模块边界和依赖方向

3. **架构文档完善**
   - 补充各层级的详细设计文档
   - 建立架构决策记录（ADR）

---

## 附录

### A. 审计方法说明

- **依赖一致性**: 文本解析 + 集合比较
- **未使用 import**: AST 静态分析（抽样 100 文件）
- **循环导入**: DFS 深度优先搜索 + 递归栈检测
- **架构违例**: 路径层级识别 + 导入方向校验

### B. 相关文件

- 依赖文件: `requirements/base.txt`, `requirements/dev.txt`, `requirements/venv_lock.txt`
- 配置文件: `pyproject.toml`, `setup.py`
- 架构定义: `configs/layers/layers.yaml`
- 已有工具: `scripts/_ast_import_graph.py`, `scripts/_scan_jump_imports.py`

### C. 免责声明

本报告基于静态代码分析生成，部分"问题"可能有其设计考量。在进行大规模重构前，建议：
1. 与原设计者确认设计意图
2. 先在非核心模块试点
3. 确保有充分的测试覆盖
4. 逐步推进，避免大爆炸式重构

---

*报告生成时间: 2026-07-27*
