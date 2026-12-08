# 个人开发规则

> **DEPRECATED — 已归档**
> 本文件已于 2026-07-27 归档到 `docs/archive/rules_legacy/personal_rules.md`。
> **替代文档**：
> - 类型注解与代码质量规范：已合并入 [project_rules.md](project_rules.md)
> - 通用入口与核心原则：[AGENT_RULES.md](AGENT_RULES.md)
>
> **归档原因**：内容与 project_rules.md 大量重复（不创建独立模块、配置驱动、目录命名、AI 开发流程），合并冗余文档以减少判断干扰。

---

> **生效日期**：2026-05-28  
> **状态**：🔴 强制执行

---

## 一、核心开发原则

### 🔴 核心原则：不创建独立模块

> **项目当中没有独立的模块** - 记住这个核心需求！

所有的开发工作都是：
1. **对当前项目已有的问题的发现、优化和解决**
2. **新增新的功能来实现更完善的功能**

> **不要创建独立的功能模块** - 而是：
> - 优化现有模块
> - 在现有模块基础上扩展功能
> - 合并重构重复的实现

---

## 二、类型安全与代码质量规范（新增）

### 🔴 类型注解强制要求

#### 1. 所有公共函数和方法必须加类型注解
```python
# ✅ 正确
def process_features(features: np.ndarray, config: Dict[str, Any]) -> Tuple[bool, np.ndarray]:
    pass

# ❌ 禁止
def process_features(features, config):
    pass
```

#### 2. 优先使用精确类型
```python
# ✅ 精确类型
from typing import List, Dict, Tuple, Optional, Union, Any, Protocol, Generic, TypeVar

T = TypeVar('T')
class Processor(Protocol):
    def process(self, data: np.ndarray) -> np.ndarray: ...

# ❌ 避免过度使用Any
def bad_func(data: Any) -> Any:  # 除非确实需要
    pass
```

#### 3. 使用@overload处理复杂函数签名
```python
# ✅ 使用@overload
from typing import overload

@overload
def get_data(key: str) -> str: ...

@overload
def get_data(key: str, default: T) -> Union[str, T]: ...

def get_data(key: str, default: Optional[T] = None) -> Union[str, Optional[T]]:
    pass
```

#### 4. 模块导出时标注类型
```python
# 在 __init__.py 中
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .lif_neuron import NumPySNN
```

### 代码质量检查流程

#### 1. 实现前必须检查的工具
| 工具 | 用途 | 命令 |
|------|------|------|
| **mypy** | 静态类型检查 | `mypy src/common/L4_1_models/snn/` |
| **pylint** | 代码风格检查 | `pylint src/systems/tiandao/ --max-line-length=100` |
| **py_compile** | 语法检查 | `python -m py_compile <file>` |

#### 2. 检查执行顺序（强制）
```
1. 概念相似度检测 → 2. 功能映射检查 → 3. 类型检查(mypy) → 4. 代码风格检查(pylint) → 5. 实现
```

#### 3. 检查失败的处理
- **类型错误**：必须修复类型注解，不能忽略
- **语法错误**：立即修复
- **风格警告**：尽量修复，超过3个警告不得合并

### 📦 Python生态的优势与限制

#### 为什么选择Python（项目定位）
- ✅ AI/ML生态无可替代（PyTorch、NumPy、TensorFlow）
- ✅ 快速原型迭代，适合探索性开发
- ✅ 与现有系统兼容性好

#### Python的不足与应对
| 不足 | 应对措施 |
|------|----------|
| 无严格类型系统 | 强制类型注解 + mypy检查 |
| 容易出冗余代码 | 功能映射检查 + 合并重构流程 |
| AI生成代码质量差异大 | 逻辑梳理步骤 + 严格验证流程 |

---

## 三、项目核心架构

### 核心流程

```
虚拟屏
  ↓
多模态输入（三线认证机制）
  ↓
认知意识矩阵（核心处理）
  ↓
验证 + 模拟验证 + 世界模型
  ↓
多模态输出
  ↓
虚拟屏操作
```

### 核心原则

✅ **权重和参数数据是分离的**

### 核心文件（必须保留）

#### 1. 虚拟屏相关
- `src/systems/tiandao/world_model/realtime_demo.py` - 实时摄像头捕获（已扩展屏幕状态获取接口）
- `src/systems/tiandao/hardware/action_executor.py` - 动作执行器（已扩展动作分发能力）
- `src/systems/tiandao/visual/screen_capture.py` - 屏幕捕获（保留，不删除）
- `src/systems/tiandao/visual/action_dispatcher.py` - 动作分发（保留，不删除）
- `src/systems/tiandao/visual/virtual_screen.py` - 统一虚拟屏接口（保留，不删除）

#### 2. 多模态输入输出（三线认证）
- `src/common/L4_1_models/cognitive/triple_line_verification.py` - 三线验证
- `src/common/L4_1_models/cognitive/bidirectional_verification_loop.py` - 双向验证循环

#### 3. 认知意识矩阵（核心）
- `src/common/L4_1_models/cognitive/cognitive_matrix_*.py` - 认知矩阵系列
- `src/common/L4_1_models/cognitive/cognitive_matrix_unified.py` - 统一入口

#### 4. 世界模型
- `src/common/L4_1_models/cognitive/unified_world_model.py` - 统一世界模型

#### 5. 多模态集成
- `src/common/L4_1_models/multimodal/multimodal_integration.py` - 多模态集成

---

## 四、如何添加功能

### 正确的方式：优化现有模块

当需要新功能时，不要创建新模块，而是：

1. **找到最相关的现有模块**
2. **在现有模块中添加功能**
3. **或者扩展现有模块的能力**

### 示例：虚拟屏功能实现

❌ **错误方式**：
```
创建独立模块：
  screen_capture.py
  action_dispatcher.py
  virtual_screen.py
```

✅ **正确方式**：
```
扩展现有模块：
  1. 在 realtime_demo.py 中添加屏幕状态获取接口
  2. 在 action_executor.py 中添加动作分发能力
  3. 在 visual/__init__.py 中提供统一的访问入口
```

---

## 五、核心流程之外的文件

### 分类定义

核心流程之外的文件分为两类：

#### 1. 基础功能模块
- SNN相关
- Transformer相关
- 强化学习相关
- 工具类

#### 2. 优化功能模块
- 各种注意力优化
- 各种矩阵优化变体
- 各种记忆优化变体
- 各种世界模型优化变体

### 处理规则

✅ **可以保留** - 有用的基础功能和优化  
✅ **可以扩展** - 优化核心流程  
✅ **合并重构** - 把多个实现的优点合并成一个更好的实现

---

## 六、重复文件处理规则

### 核心原则：合并重构，不删除

> ❌ **不要删除** - 每次生成的代码质量不同，直接删除会丢失有价值的内容  
> ✅ **合并重构** - 把多个实现的优点综合起来，创建一个更好的统一实现

### 为什么会有重复

- 每次AI生成的代码质量都不同
- 有的实现算法更优，有的实现逻辑更清晰
- 有的处理了某些边界情况，有的性能更好
- 直接删除会丢失这些有价值的改进

### 如何处理：合并重构流程（必须包含逻辑梳理）

#### 1. **分析所有实现**

```python
# 文件1: cognitive_matrix_v1.py
def extract_features(self, data):
    # 逻辑：使用傅里叶变换提取频率特征
    fft_result = fft(data)
    return np.abs(fft_result)

# 文件2: cognitive_matrix_v2.py
def extract_features(self, data):
    # 逻辑：使用小波变换提取时频特征
    coeffs = wavelet(data)
    return coeffs

# 文件3: cognitive_matrix_v3.py
def extract_features(self, data):
    # 逻辑：使用PCA降维后提取
    reduced = pca(data)
    return reduced
```

#### 2. **逻辑梳理（核心步骤）**

**必须进行逻辑梳理，这是合并重构的灵魂！**

##### 2.1 提取每个实现的核心逻辑

```python
# cognitive_matrix_v1.py 分析
核心逻辑：
  1. 输入数据
  2. FFT变换
  3. 提取频率分量
  4. 返回频率特征

优点：
  - 频率分析准确
  - 对周期性信号效果好
  - 算法成熟稳定

缺点：
  - 无法捕捉瞬时变化
  - 对非周期信号效果差
```

##### 2.2 对比分析

```python
# cognitive_matrix_v2.py 分析
核心逻辑：
  1. 输入数据
  2. 小波变换
  3. 多尺度分析
  4. 返回时频特征

优点：
  - 时频分析准确
  - 对非平稳信号效果好
  - 能捕捉瞬时特征

缺点：
  - 计算复杂度高
  - 参数调优困难
```

##### 2.3 综合逻辑

```python
# 逻辑梳理后的综合方案：
核心逻辑：
  1. 先判断信号特性（周期 vs 非周期）
  2. 根据特性选择合适的方法
  3. 或者组合使用两种方法

优化点：
  - ✅ FFT的频率准确性保留
  - ✅ 小波的时频局部性保留
  - ✅ 自动判断信号类型
  - ✅ 组合使用，取长补短
```

#### 3. **合并重构**

```python
# cognitive_matrix_merged.py - 综合所有优点
def extract_features(self, data):
    # 逻辑梳理后的综合方案：
    # 1. 分析信号特性
    is_periodic = self._detect_periodicity(data)
    
    # 2. 根据特性选择方法
    if is_periodic:
        # FFT: 频率准确
        return self._fft_extract(data)
    else:
        # 小波: 时频局部性
        return self._wavelet_extract(data)
```

#### 4. **删除被合并的文件**

合并完成后，删除被合并的重复文件

#### 5. **保留统一入口**

在统一入口中提供访问

### 逻辑梳理的具体步骤

| 步骤 | 内容 | 说明 |
|------|------|------|
| **理解** | 读懂每个实现的核心逻辑 | 不要只看代码，要理解算法原理 |
| **提取** | 写出每个实现的逻辑流程 | 用自然语言描述算法步骤 |
| **对比** | 分析每个实现的优缺点 | 找出会什么、不会什么 |
| **综合** | 梳理出更好的逻辑 | 找出取长补短的方案 |
| **实现** | 用新逻辑重写代码 | 不是简单拼接，是重新设计 |
| **验证** | 确保新实现工作正常 | 测试边界情况和性能 |

### 逻辑梳理的好处

✅ **保留精华** - 每个实现的好想法都保留  
✅ **消除冗余** - 重复的逻辑只保留一份  
✅ **优化流程** - 找出更优的处理顺序  
✅ **提升质量** - 综合后的实现比任何单一实现都好  
✅ **知识沉淀** - 整理出清晰的算法逻辑文档  

### 认知矩阵合并策略

#### 可以合并（同一功能的不同实现）
- 多个特征提取实现 → 合并成一个（必须逻辑梳理）
- 多个频率分析实现 → 合并成一个（必须逻辑梳理）
- 多个初始化实现 → 合并成一个（必须逻辑梳理）

#### 不要合并（不同功能）
- 波动处理、时空处理、表示融合等独立功能保留

#### 合并原则

✅ **可以合并** - 同一功能的不同实现  
✅ **必须梳理** - 合并前必须进行逻辑梳理，不能简单拼接  
❌ **不要合并** - 不同功能  
✅ **保留独特功能** - 有独特价值的实现不要合并

---

## 七、代码组织

### 扁平化布局
- 优先使用"主文件夹+扁平文件"结构，避免嵌套子包
- 文件名使用小写字母和下划线

### 模块拆分
- 单个模块代码行数不超过500行（对齐 jgsj1.md 第606行）
- 每行不超过100字符
- **现有文件豁免（仅限500行规则）：** 语法正确且功能正常的已有超限文件不强制拆分。**本豁免仅对"模块不超过500行"这一条规则有效，不豁免其他任何规则。** 已有超限文件仍需严格遵守：每行不超过100字符、修复所有代码错误/逻辑错误/依赖冲突。
- **新增代码禁止追加到已有超限文件，必须另起新模块文件**

### 拆分策略（强制）
- 对大文件进行模块拆分时，**必须采用重构方式**而非简单复制粘贴
- ✅ **重构拆分** - 理解原代码逻辑后，重新设计实现，优化语法和架构
- ❌ **禁止直接复制** - 禁止原样复制粘贴原代码到新文件中
- 🛠️ **代码质量要求** - 拆分过程中必须修复原代码中的问题，优化实现方式

### 导入规范
- **绝对导入优先** - 使用 `from common.L4_1_models import X` 而非相对导入
- **禁止子模块间直接导入** - 子模块之间不得直接 `from .other import`
- **延迟导入** - 跨模块引用必须在函数内部使用延迟导入
- **统一入口** - 所有跨模块调用必须通过顶层 `__init__.py` 暴露的符号

### 依赖管理
- **单向依赖链** - 依赖关系必须是单向的，禁止循环依赖
- **无相互依赖** - 断绝子模块之间的相互依赖（可解决30%-50%的常见Bug）

---

## 八、工作流程规范

### AI开发前置检查（强制）

#### 检查顺序（必须严格遵守）
```
1. 概念相似度检测 → 2. 功能映射检查 → 3. 类型检查(mypy) → 4. 代码风格检查(pylint) → 5. 实现
```

#### 1. **概念相似度检测（最重要）**
   - 特别是涉及核心概念时必须执行
   ```bash
   python scripts/detect_similar_concepts.py --dir src/common/L4_1_models/cognitive --threshold 0.5
   ```

#### 2. **查询功能映射表**
   ```bash
   python scripts/check_function_mapping.py --query="你的功能描述"
   ```

#### 3. **检查是否有重复实现**
   ```bash
   python scripts/check_duplicate_functions.py
   ```

#### 4. **核心概念检查清单**
   - 检查是否涉及认知/矩阵/意识/注意力/记忆/递归/循环/波动/追踪/SNN/量子等核心概念
   - 如果是，必须检查是否已有实现

#### 5. **类型检查（新增）**
   ```bash
   # 检查当前修改的模块
   mypy src/common/L4_1_models/snn/lif_neuron.py
   
   # 检查类型错误
   # 错误级别：error(必须修复)、warning(尽量修复)、note(可选)
   ```

#### 6. **代码风格检查（新增）**
   ```bash
   # 使用pylint检查
   pylint src/common/L4_1_models/snn/ --max-line-length=100
   
   # 检查指标：
   # - C: 约定违反（命名等）
   # - R: 重构建议
   # - W: 警告
   # - E: 错误（必须修复）
   ```

### 功能映射检查（强制）

#### 检查流程
1. **实现新功能前** - 必须先查询功能映射表
2. **如果功能已存在** - 使用现有实现或扩展它
3. **如果功能不存在** - 注册新功能到 `module_id.py` 的 `FUNCTION_ALIASES`
4. **完成后** - 更新功能映射表，添加新功能的别名

#### 检查工具使用
```bash
python scripts/check_function_mapping.py -q "功能关键词"
python scripts/check_function_mapping.py -l
python scripts/check_duplicate_functions.py
```

#### 违反规则的惩罚
- ❌ **禁止** - 在未查询功能映射的情况下创建新模块
- ❌ **禁止** - 创建与现有功能重复的实现
- ❌ **禁止** - 跳过功能映射检查步骤
- ❌ **禁止** - 跳过类型检查和代码风格检查
- ⚠️ **强制执行** - 每次实现前必须显示功能映射检查结果和类型检查结果

---

## 九、模块拆分重构流程（强制）

当需要对大文件进行拆分时，必须按以下流程操作：

### 步骤1：分析与评估
- 仔细阅读原文件，理解其功能和架构
- 评估原文件的代码质量：是否有语法错误、设计问题、循环依赖等
- 识别需要保留的核心功能和可以优化的部分

### 步骤2：设计新架构
- 根据单一职责原则，规划拆分后的模块结构
- 定义清晰的模块边界和接口
- 确保新架构符合项目的扁平化设计原则

### 步骤3：重构实现（关键）
- ❌ **禁止** - 直接复制粘贴原代码到新文件
- ✅ **必须** - 基于对原代码逻辑的理解，重新实现
- ✅ **必须** - 在重构过程中优化代码质量：
  - 修复语法错误和潜在Bug
  - 优化命名和代码结构
  - 改进算法实现
  - 添加必要的文档和注释
  - 添加类型注解
  - 确保代码符合项目规范

### 步骤4：验证与测试
- 运行语法检查：`python -m py_compile`
- 运行类型检查：`mypy <file>`
- 运行代码风格检查：`pylint <file>`
- 进行模块导入测试
- 运行相关的单元测试和集成测试
- 确保功能完整性不丢失

### 步骤5：更新引用与清理
- 更新所有引用旧模块的导入语句
- 在 `module_id.py` 中注册新模块
- 删除旧文件（验证通过后）

---

## 十、错误文件处理策略（强制）

> **触发条件**：原文件存在严重错误（如语法错误、设计缺陷、循环依赖、命名混乱），并且经过**一次模块拆分后仍然存在错误**。

### 处理流程（必须按顺序执行）

1. **停止修补式拆分** - 禁止继续对错误文件做"小修小补"式拆分
2. **整体重构** - 必须对该模块进行**完全重构**，重构范围包括：
   - **文件夹名称** - 按当前命名规范重新命名（参考目录命名白名单与扁平化原则）
   - **功能实现** - 重新设计算法逻辑，禁止照搬原错误实现
   - **接口定义** - 重新设计对外暴露的API，符合统一入口原则
   - **依赖关系** - 重新梳理依赖链，确保单向依赖
3. **删除原错误文件** - 重构验证通过后，**必须删除原错误文件**，禁止保留作为"备份"
4. **更新引用** - 全局搜索并更新所有指向旧文件的导入与引用
5. **注册新模块** - 在 `module_id.py` 中注册新模块，并更新 `FUNCTION_ALIASES`

### 禁止行为
- ❌ 禁止"原文件有错 → 拆分 → 拆分后还有错 → 再拆分"的恶性循环
- ❌ 禁止保留错误的旧文件作为"参考"或"备份"
- ❌ 禁止在错误文件基础上叠加补丁式修复

### 判定"拆分后仍有错"的标准
- 拆分后子模块仍然存在语法错误、导入错误、循环依赖
- 拆分后模块职责仍然混乱、不符合单一职责原则
- 拆分后仍然违反目录命名规范或扁平化设计原则
- 类型检查（mypy）发现错误未修复

---

## 十一、目录命名规范

### 根目录白名单
| 目录 | 用途 | 禁用别名 |
|------|------|----------|
| `configs/` | 配置文件 | config/, conf/, cfg/, settings/ |
| `docs/` | 文档 | doc/, documentation/ |
| `scripts/` | 工具脚本 | script/, tools/ |
| `tests/` | 测试代码 | test/, testing/ |
| `logs/` | 运行日志 | log/ |
| `backups/` | 备份快照 | backup/ |
| `services/` | 第三方服务集成 | — |
| `requirements/` | pip依赖配置 | reqs/, deps/ |
| `examples/` | 示例代码 | example/, samples/, demo/ |
| `deployments/` | 部署相关 | deploy/, deployment/ |
| `tmp/` | 临时文件 | temp/, cache/ |
| `bin/` | 编译产物 | build/, dist/ |

---

## 十二、配置驱动模块集成（新增 - 解决硬编码问题）

> **版本**：2.0.0 | **生效日期**：2026-05-28  
> **状态**：🔴 强制执行

### 核心原则：配置即架构，消除硬编码

> **所有模块的注册、依赖、初始化顺序、数据流都必须通过配置文件定义，禁止在 Python 代码中硬编码。**

### 设计理念

模块集成配置让系统**真正解决了硬编码问题**：

```
❌ 硬编码方式：在 __init__.py 写死 import，依赖关系隐藏在代码里
↓
✅ 配置方式：module_integration.yaml 声明一切，代码只做加载

效果：模块注册、依赖注入、初始化顺序、管道搭建全部由配置驱动
——新增模块只需改 YAML，无需改 Python 代码
```

### 权威配置文件

| 配置文件 | 路径 | 用途 |
|---------|------|------|
| **module_integration.yaml** | `configs/module_integration.yaml` | 🏆 **唯一权威**：模块注册、拓扑、管道、硬件适配 |
| path_registry.yaml | `configs/path_registry.yaml` | 路径映射（不重复定义模块） |
| module_registry.yaml | `configs/module_registry.yaml` | ⚠ 已被 module_integration.yaml 覆盖，仅保留作兼容 |

### module_integration.yaml 四合一架构

```
module_integration.yaml
├── 一、modules（32个模块注册）
│    每个模块: module_id / python_path / dependencies / exports / layer
│
├── 二、topologies（2个子拓扑）
│    模块内部的组件连接关系（节点 + 边）
│
├── 三、pipelines（5条全局管道）
│    端到端数据流定义（步骤 + 输入输出 + 闭环标记）
│
├── 四、init_order（拓扑排序启动顺序）
│    + hardware_profiles（3档硬件自适应）
│    + alias_map（25个短别名）
│    + schedule（管道频率 + 并发策略）
```

### 新增模块时的正确做法

```
❌ 错误做法：在 Python 中 from xxx import yyy 硬编码导入
❌ 错误做法：在 __init__.py 中写死初始化顺序
❌ 错误做法：多个模块在代码中互相直接 import

✅ 正确做法1：在 module_integration.yaml 的 modules 中添加注册节点
✅ 正确做法2：声明 dependencies（编排器自动拓扑排序）
✅ 正确做法3：如果模块属于某个管道，在 pipelines 中添加步骤
✅ 正确做法4：运行 python scripts/verify_integration.py 验证
```

### 新增模块步骤

```yaml
# 在 configs/module_integration.yaml 中添加:
modules:
  my_new_module:
    module_id: "common.L4_1_models.xxx.my_new_module"
    python_path: "common.L4_1_models.xxx.my_new_module"
    description: "新模块描述"
    layer: models
    dependencies: ["core", "snn_lif"]          # 声明依赖
    exports: ["MyNewClass", "my_function"]
    enabled: true
```

### 关键工具

```bash
# 验证集成配置完整性（每次修改后必须运行）
python scripts/verify_integration.py

# 验证 + 详细输出
python scripts/verify_integration.py --verbose

# 生成 Mermaid 依赖图
python scripts/verify_integration.py --graph

# 程序中动态构建系统
python -c "
from common.L5_0_core.integration_orchestrator import IntegrationOrchestrator
orchestrator = IntegrationOrchestrator()
system = orchestrator.build_system()
print(f'{system[\"module_count\"]} 模块, {system[\"pipeline_count\"]} 管道')
"
```

### 与现有规则的关系

- **module_id.py 的 FUNCTION_ALIASES**：功能别名映射（语义层）→ 通过别名找到模块
- **module_integration.yaml 的 alias_map**：短名映射（配置层）→ 短名定位模块配置
- **module_integration.yaml 的 modules**：模块注册（物理层）→ 定义模块的路径/依赖/导出
- **三层各司其职，不互相替代**

### 解决硬编码的效果

| 硬编码问题 | 配置驱动方案 | 效果 |
|-----------|------------|------|
| 导入顺序靠猜测 | 拓扑排序自动生成 init_order | ✅ 零出错 |
| 循环依赖难发现 | verify_integration.py 自动检测 | ✅ 零循环 |
| 模块依赖散落各处 | 单一 module_integration.yaml | ✅ 一站式 |
| 数据流不可见 | pipelines 定义端到端流程 | ✅ 可视化 |
| 硬件不适配 | hardware_profiles 3档自适应 | ✅ 自动选择 |
| 新增模块要改多处代码 | 只改 YAML 一个地方 | ✅ 零代码改动 |

---

## 十三、变更记录

| 日期 | 变更 |
|------|------|
| 2025-06-12 | **感知反馈优化迭代**：修复摄像头黑屏（CameraEye 连续失败恢复+占位帧）、麦克风静音降级（4次低能量→60s合成音频）、设备管理器配置驱动（summary+device_type遍历去硬编码）、遥测数据链修复（_warmup_system补初始化+心跳线程）、PerceptionBridge 单例 Bug 修复（不再new第二个TiandaoSystem）、感知→训练遥测桥接（_push_to_telemetry）、模型注册表格式检测（跳过权重注册表）、导航栏合并（摄像头→感知统一页面） |
| 2026-05-28 | **新增配置驱动模块集成规范（第十二章）** - 单一权威配置 module_integration.yaml，消除全部硬编码 |
| 2026-05-28 | **新增类型安全与代码质量规范** - 添加mypy/pylint检查、类型注解强制要求、@overload使用指南 |
| 2026-05-28 | **更新工作流程** - 在前置检查中增加类型检查和代码风格检查 |
| 2026-05-28 | **核心原则更新**：不创建独立模块，只优化现有模块或扩展功能 |
| 2026-05-28 | 核心原则更新：合并重构，不删除 - 强调把多个实现的优点综合起来，而不是直接删除 |
| 2026-05-28 | 新增：合并重构必须包含逻辑梳理 - 详细说明了逻辑梳理的步骤、方法和好处 |
| 2026-05-28 | 添加核心架构定义 |
| 2026-05-28 | 添加重复文件处理规则（合并重构方案） |
| 2026-05-28 | 明确核心流程与优化功能的区别 |
| 2026-05-28 | 添加认知矩阵统一入口 |
| 2026-05-27 | 初始版本，记录个人开发偏好和规则 |
| 2026-05-27 | 添加错误文件处理策略：拆分后仍有错时必须整体重构（含文件夹名称与功能），并删除原错误文件 |
| 2026-05-28 | 更新模块拆分策略：强调必须采用重构方式而非简单复制粘贴 |
| 2026-05-28 | 添加模块拆分重构流程：详细的5步重构工作流程，包含分析评估、设计新架构、重构实现、验证测试、更新引用清理 |
| 2026-05-28 | 添加功能映射检查机制：强制要求实现前查询 `FUNCTION_ALIASES` |
| 2026-05-28 | 补充缺失的功能映射：quantum_cognitive、virtual_screen、optical_flow、physical_engine、cell_automaton等8个新类别 |
| 2026-05-28 | 创建功能检查工具：`scripts/check_function_mapping.py` 和 `scripts/check_duplicate_functions.py` |
| 2026-05-28 | 强化执行机制：添加违反规则的惩罚说明，强制要求显示功能映射检查结果 |

