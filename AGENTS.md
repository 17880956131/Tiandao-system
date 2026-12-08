# 天道系统项目 AI 操作指南

> **⚠️ 统一规则入口：请先阅读 [`PROJECT_RULES.md`](./PROJECT_RULES.md)**
> 本文件 = **P145 专项治理指南 + 配置化实操细则（补充项）**：其正文（〇点五–〇点九、P145 铁律、开发流程、存量治理等）是真源未覆盖的实操内容，予以保留。
> **通用规则以 `PROJECT_RULES.md` 为唯一真源**，两者内容不重叠；若出现冲突，一律以真源为准。
> 分发点共 4 处（`.trae/rules/`、`.cursor/rules/`、`.workbuddy/`、`.github/`），均为指针壳（P432 v2），由真源生成，内容一律以真源为准。
> 改规则只改真源；分发壳日常**无需运行脚本**，仅在壳损坏/新增分发点时用 `python scripts/check_rule_sync.py [--fix]`。

<!-- RULE_INDEX:START -->
> **规则导航（唯一真源：根目录 [`PROJECT_RULES.md`](./PROJECT_RULES.md)，v5.2 | 2026-11-16 | 新增代码核查规则（§六：ruff check 列为提交前同步门禁、损坏文件隔离 archive、格式增量治理禁止全量重排）；v5.1 | 2026-11-09 | 规则体系一致性收敛（规则G 适用范围分为代码/Markdown 双口径、规则L 目录数复测 29/11dot、L6 编号重排为 1-4、规则L 与活性链 L0-L6 命名区分、L1-3 与规则V 双向锚定、分发脚本口径改日常免跑、规则M 增成果归位优先第 5 条（续写既有 P 文档、索引只做导航与编号登记））；v5.0 | 2026-11-05 | 新增规则Z：动手前 git 共识对齐与 tmp 交接约定（多会话/多执行线协作——2026-11-05 实测教训：44 项脏文件逐线收口全部提交后，工作区仍现 4 个传感器-视觉链路改动归属不明，来源=另一条未对齐共识的执行线；多会话共享同一工作区但不共享上下文，共识必须靠显式载体对齐）；v4.0 | 2026-10-30 | 新增规则Y：认知机械/认知景观分层判据（P916——组件设计第一问：机械=确定性逻辑→钢印化（精确/低变更/错不起）；景观=规律/知识/统计结构→权重化（可学/可勘探/可回滚）；三维判定=变更频率×错误代价×是否需泛化，高频变/需泛化→景观学，低频变/错不起→机械钢印；规律≠规则文本：规则给锚、权重学形，规则背后决策结构走蒸馏链 P392/P518/P911，规则原文直接当训练数据=低效）；v3.9 | 2026-10-28 | 新增规则X：重复数据/权重治理红线（P883 世代复制事故+P885 路径分裂教训——世代真增量三查：分片哈希异于上代/trainable_component_count>0/mtime 不冻结；权重存储唯一 registry 权威登记；世代路径唯一禁多路径并存；删重复先 SHA256 铁证+无消费确认；真实检查点禁按缓存清理）；v3.8 | 2026-10-26 | 活性链第七层「有效」：§一 活性链由六层扩为**七层**（注册→编排→接线→装配→消费→活着→**有效**），新增铁律**「活着 ≠ 有效」**——活着只保证"有真实效果"，不保证"效果达标"；判定须给目标指标前后对比真实改善（loss 真降/任务成功率提升/产物被下游真实使用），禁止以"有输出/有梯度/有日志"冒充有效；验收分两级"先验活，再验效"。典型反例：训练在跑但 loss 长期不降（在训≠在学）、组件有梯度但损失贡献恒 0（有梯度≠有用）、传感器有数据但 0 框/空音频（有输入≠有效输入）、机制算出但未被消费（算出来≠用上了）；v3.6：新增规则W：内存域治理红线（P866——物理内存不可耗尽/训练 WS 上限 65%/AI 助手加载训练前必查内存水位/offload·memory_reclaim·P484 保护机制钉死为强制；背景：31.4GB 板载 LPDDR5X 不可物理扩容，训练吃满内存导致其他程序卡顿与系统关机）；v3.5：P854 规则真源漂移修复：规则L 根目录顶层目录快照复测（2026-10-08 记 36 → 2026-10-21 复测 28，含 10 dot-dir；白名单 10 类外仍有 client/deployments/services/storage/artifacts/examples/requirements/resources 8 个非 dot 目录，状态仍为"形同虚设、新目录一律禁止"，存量待治理）；v3.4：新增规则V：组件下线闸门（P750——下线唯一合法理由=被更优算法替代，禁止以"无调用/孤儿"为由下线；v3.3：文档溯源署名规则（11.1 扩展：作者/生成模型必填，禁止"项目文档"无主体署名；本线续补：生成日期/工具来源字段、模型版本不可见诚实约束（禁止编造模型名）、AI 代理标识、新增规则U；v3.2：第三方仅参考强规则 P211 续；v3.1：注册闸门固化 L2 + 规则L 执行状态落地，P561 实测），自动生成，禁止手改）**：
> 正文以真源为准——进入项目后先读 `PROJECT_RULES.md` 全文；改规则只改该文件，AI 读真源即得最新，无需同步本区。
>
> - 规则G：文件行数硬约束
> - 规则M：P 编号分配闸门（P431 事故，强制）
> - 规则O：进程架构铁律（P484，强制）
> - 规则Q：诚实与独立判断（强制，AI 助手行为元规则）
> - 规则L：目录层级无冗余 + 根目录白名单（P360，强制）（规则L = 目录层级规则；与 §三 活性链 L0–L6（层级编号）无关，勿混用）
> - 规则S：并发流/多执行线提交责任（P603 事故教训，强制）
> - 规则T：测试文件绝对路径禁令（P594/P603 反复教训，强制）
> - 规则U：文档溯源标注（强制）
> - 规则V：组件下线闸门（P750，强制）
> - 规则X：重复数据/权重治理红线（P883 世代复制事故 + P885 路径分裂，强制）
> - 规则W：内存域治理红线（P866，强制——2026-10-22 新增）
> - 规则Y：认知机械/认知景观分层判据（P916，强制——组件设计第一问）
> - 规则Z：动手前 git 共识对齐与 tmp 交接约定（多会话/多执行线协作，强制）
<!-- RULE_INDEX:END -->

## 〇、根目录白名单（P360，强制闸门）

> **建任何新目录前，必须先查这个白名单！**

**根目录只允许以下目录存在。禁止创建表外的同义目录。**

| 目录 | 用途 | ❌ 禁止别名 |
|------|------|------------|
| `src/` | 源代码 | `source/`, `sources/` |
| `configs/` | 所有配置文件 | `config/`, `conf/`, `cfg/` |
| `data/` | 运行时数据与数据集 | `datas/`, `dataset/` |
| `docs/` | 文档 | `doc/`, `documentation/` |
| `scripts/` | 工具脚本 | `script/`, `tools/` |
| `tests/` | 测试代码 | `test/` |
| `logs/` | 运行日志 | `log/` |
| `tmp/` | 临时文件 | `temp/`, `cache/` |
| `build/` | 编译产物 | `dist/` |
| `backups/` | 备份快照 | `backup/` |

> 完整白名单见：`.trae/rules/directory-naming.md`

---

## 〇点五、配置化优先（P363，强制闸门）

> **写任何新功能前，先问：这个能不能走配置文件？能走配置就不要写代码！**

### 为什么要有这个？

**历史教训（P363 专项治理中反复出现的问题）：**

| 问题 | 根因 | 后果 |
|------|------|------|
| 视觉维度不匹配（256 vs 128） | 维度硬编码在代码里 | 每次改模型都要改代码 |
| 组件注册硬编码 | 在代码里 new 组件再 register | 加新组件要改代码，容易漏 |
| 优化器组映射硬编码 | 靠写死的属性名找组件 | auto_discover 经常找不到 |
| 调试代码误删变量 | 清理调试代码时不小心删了业务代码 | 引入新 bug |
| yaml 插错位置 | 手动改 yaml 没有校验 | 配置结构被破坏 |

**一句话：该配置的全硬编码了，所以每次都要改代码，每次都出小问题。**

### 强制规则

#### 1. 组件注册必须配置化

**禁止在代码里硬编码注册组件：**
```python
# ❌ 错误：硬编码
test_comp = WholeBrainSelfSupervisedComponent(visual_dim=128, ...)
engine.register_component(test_comp, "test_self_supervised")
```

**正确：从配置文件加载**
```python
# ✅ 正确：配置化
engine.load_trainable_components_from_config("unified_training")
```

**配置文件里声明：**
```yaml
# unified_training.yaml
trainable_components:
  - id: test_self_supervised
    file: src/common/.../self_supervised_component.py
    class: WholeBrainSelfSupervisedComponent
    config_section: self_supervised  # 从这个段读初始化参数
    enabled: true

self_supervised:
  visual_dim: 128
  audio_dim: 128
  hidden_dim: 512
```

#### 2. 超参数必须配置化

**禁止在代码里硬编码维度、学习率、权重等超参数：**
```python
# ❌ 错误：硬编码
visual_dim = 256  # 写死了
lr = 0.001
```

**正确：从配置文件读取**
```python
# ✅ 正确：配置化
cfg = load_yaml_config("unified_training")
visual_dim = cfg["self_supervised"]["visual_dim"]
```

#### 3. 配置路径必须走路由

**禁止硬编码配置文件路径：**
```python
# ❌ 错误：硬编码路径
with open("configs/services/training/unified_training.yaml") as f:
    cfg = yaml.safe_load(f)
```

**正确：走配置路由**
```python
# ✅ 正确：配置路由
from common.L3_0_base.config.config_router import load_yaml_config
cfg = load_yaml_config("unified_training")
```

#### 4. 复用现有机制，不要重复造轮子

**项目里已经有的机制（直接用，不要自己再搞一套）：**

| 机制 | 位置 | 数量 |
|------|------|------|
| 组件注册中心 | `configs/model/module_registry/` | 2044 个组件 |
| 配置路由 | `src/common/L3_0_base/config/config_router.py` | 统一入口 |
| 设备角色解析 | `src/common/L2_0_tools/hardware/device_role.py` | 按角色分配 |
| 全脑训练引擎 | `src/common/L4_0_engines/training/whole_brain/` | 统一训练 |
| 数据缓冲区 | `whole_brain_data_buffer.py` | 统一缓冲 |
| 路径规范化 | `src/common/L5_0_core/path_canon.py` | canonicalize() |

**红线：**
- ❌ 项目里有 module_registry，却在代码里硬编码注册组件
- ❌ 项目里有 config_router，却硬编码配置路径
- ❌ 项目里有 DeviceRoleResolver，却自己写设备分配逻辑
- ❌ 项目里有 path_canon，却硬编码数据路径
- ✅ 先查 quick_reference.yaml，有就复用，没有才新建

#### 4.1 数据路径必须走 canonicalize()（P382，强制）

**禁止在代码里直接写数据路径字符串！**

``python
# ❌ 错误：硬编码路径
out_dir = "data/weights/refined"
open("data/checkpoints/latest.pt", "rb")

# ✅ 正确：走 canonicalize
from common.L5_0_core.path_canon import path_canon

out_dir = path_canon.canonicalize("data/weights/refined")
open(path_canon.canonicalize("data/checkpoints/latest.pt"), "rb")
``

#### 5. 调试代码用完即删，删除时要小心

**教训：清理调试代码时误删了 `visual_feat = batch.get("visual_features")` 这行，导致 `NameError: name 'visual_feat' is not defined`。**

**规则：**
- 调试代码必须放在 `tmp/` 目录
- 调试完成后立即删除
- 删除调试代码时，**不要用正则批量替换**，容易误删业务代码
- 删除后必须运行 `py_compile` 验证语法
- 删除后必须运行系统验证功能正常

### 检查清单（每次提交前）

- [ ] 新组件是否在配置文件里声明？（不在代码里硬编码注册）
- [ ] 超参数是否从配置文件读取？（不硬编码维度/lr/权重）
- [ ] 配置路径是否走 config_router？（不硬编码文件路径）
- [ ] 数据路径是否走 path_canon.canonicalize()？（不直接写 data/xxx）
- [ ] 是否复用了现有机制？（先查 quick_reference.yaml）
- [ ] 调试代码是否已清理？（tmp/ 目录下的临时脚本）
- [ ] 清理后是否运行了 py_compile 和系统验证？

---

## 〇点六、组件变体与组合规则（P371，强制）

> **同一个概念会产生各种变体，先判断是打补丁还是建新组件。**

### 判断标准：接口变没变

| 场景 | 操作 | 原因 |
|------|------|------|
| 逻辑 bug，接口不变 | **原地改** | 调用方不用改 |
| 参数错了，接口不变 | **原地改** | 改成配置化 |
| 接口变了 | **建新组件/适配器** | 向后兼容，老接口保留 |
| 架构变了 | **建新组件** | 不向后兼容 |
| 损失函数变了 | **建新组件** | 训练目标不同 |

### 同概念组件的变体管理

**规则**：`概念名:变体名` 格式，标记 `status: active/deprecated/experimental`

```yaml
- module_id: vision_encoder:l425        # 标准实现
  status: active
- module_id: vision_encoder:lite        # 轻量变体
  status: deprecated
```

### 组合组件（核心规则）

> **只是现有组件的重新组合，不要写新 Python 文件，用配置组合组件！**

**判断标准：有没有新的算法逻辑**
- 没有，只是组合 → **配置组合组件**（不写新代码）
- 有 → **写新组件**（新代码）

**组合组件目录**：`configs/model/module_registry/composed/`

**组合组件基类**：`src/common/L3_0_base/base/composed_component.py`（只写一次）

**配置示例**：
```yaml
- module_id: vision+language+action:vla
  class: ComposedComponent
  provides: ["vla"]
  status: active

vla_composition:
  sub_components:
    - vision_encoder
    - language_model
    - motor_cortex
  fusion: concat
  output_dim: 128
```

**红线**：
- ❌ 只是把现有组件组合一下，却写了新 Python 文件
- ❌ 同概念组件没有标记 status，不知道哪个是标准
- ❌ 升级了却把老组件删了（老组件要保留用于回退/AB/权重兼容）

---

## 〇点七、配置三层结构（P372，强制闸门）

> **建配置文件前，先想清楚是哪一层的配置！**

### 三层结构

```
第一层：系统级（电脑系统 ↔ 智能体系统）
  - 硬件扫描、设备分配、资源管理、智能路由、请求分发
  - 位置：configs/systems/
  - 负责：硬件有什么、系统怎么跑、请求该给谁

第二层：系统↔模型级（智能体系统 ↔ 全脑模型）
  - 训练还是推理、数据从哪来、什么时候跑、模型入口
  - 位置：configs/services/training/
  - 负责：训练/推理开关、数据管线、调度

第三层：模型级（模型内部组件对接）
  - 脑区定义、组件注册、组件间接线、训练参数
  - 位置：configs/model/
  - 负责：有哪些组件、组件怎么接线、组件参数
```

### 各层负责什么

| 层 | 负责 | 不负责 |
|---|------|--------|
| 第一层 系统级 | 硬件、设备、资源、路由 | 模型内部组件 |
| 第二层 系统↔模型 | 训练/推理、数据管线、调度 | 模型内部组件细节 |
| 第三层 模型级 | 组件、接线、参数 | 硬件、系统调度 |

### 智能路由在哪？

**在第二层**——"系统怎么把请求分给模型/组件"是系统的事，不是模型的事。

模型只需要知道"我有哪些组件可以调用"，不需要知道"怎么路由、怎么调度"。

### 红线

- ❌ 在错误的层建配置文件
- ❌ 模型配置里写硬件/路由相关的东西
- ❌ 系统配置里写组件参数
- ✅ 先查三层结构，再建配置

---

## 〇点八、新组件标准接口规范（P373，强制闸门）

> **写任何新训练组件前，必须先遵守这个接口规范！**

### 为什么要有这个？

**历史教训（P360-P372 治理中反复出现的问题）：**

| 问题 | 根因 | 后果 |
|------|------|------|
| 组件加载失败 | 相对导入问题 | 动态加载时找不到组件 |
| train_step 返回值不对 | 返回 dict/tuple/float | 统一引擎不知道怎么处理 |
| 缺 get_train_config | 组件没实现 | 优化器不知道用什么参数 |
| 缺 is_trainable | 组件没实现 | 引擎不知道要不要训练 |
| 接口各自不同 | 每个组件自己造接口 | 每次都要改代码适配 |

**一句话：新组件不遵守标准接口，后面就要花大量时间兼容。**

### 新组件必须遵守的标准接口

**推荐继承 `BaseTrainableComponent`，自动获得所有默认实现：**

```python
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

class MyComponent(BaseTrainableComponent):
    def get_component_name(self) -> str:
        return "my_component"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        # 前向计算
        loss = ...
        metrics = {"loss": loss.item()}
        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
        )
```

### 必须实现的方法

| 方法 | 签名 | 说明 |
|------|------|------|
| `get_component_name()` | `-> str` | 返回组件名 |
| `train_step()` | `(batch, global_step) -> TrainStepResult` | 单步训练 |

### 自动继承的方法（不用自己写）

| 方法 | 说明 |
|------|------|
| `get_trainable_params()` | 返回可训练参数 |
| `get_train_config()` | 返回训练配置 |
| `is_trainable()` | 是否可训练 |
| `set_train_config()` | 设置训练配置 |
| `freeze()` / `unfreeze()` | 冻结/解冻 |

### train_step 返回值规范

**必须返回 `TrainStepResult`，不是 dict/tuple/float！**

```python
# ❌ 错误：返回 dict
return {"loss": loss, "metrics": {}}

# ❌ 错误：返回 tuple
return loss, {"loss": loss.item()}

# ❌ 错误：返回 float
return loss.item()

# ✅ 正确：返回 TrainStepResult
from common.L1_0_definitions.trainer_types import TrainStepResult
return TrainStepResult(
    loss=loss,           # 必须有 grad_fn，不能是 float
    metrics={"loss": loss.item()},
    auxiliary_losses={},
)
```

### 配置注册规范

**在 `unified_training.yaml` 里声明：**

```yaml
trainable_components:
  - id: my_component
    component_type: algorithm
    brain_region: my_brain_region  # 优先用脑区引用
    # 或者直接写：
    # file: src/common/.../my_component.py
    # class: MyComponent
    enabled: true
```

### 自动兼容层（兜底）

**系统有自动兼容层，缺的方法会自动补：**

- 缺 `get_component_name()` → 用配置里的 id
- 缺 `get_train_config()` → 用默认配置
- 缺 `is_trainable()` → 默认 True
- 缺 `get_trainable_params()` → 用 nn.Module.parameters()
- train_step 返回 tuple/dict → 自动包装成 TrainStepResult

**但新组件不要依赖兼容层！要自己实现标准接口！**

### 红线

- ❌ 新组件不继承 BaseTrainableComponent
- ❌ train_step 返回 dict/tuple/float
- ❌ 组件里自己写优化器/训练循环
- ❌ 新组件不注册到配置文件
- ✅ 新组件必须继承 BaseTrainableComponent
- ✅ train_step 必须返回 TrainStepResult
- ✅ 新组件必须在配置文件里声明

### 检查清单（新组件提交前）

- [ ] 继承了 BaseTrainableComponent？
- [ ] 实现了 get_component_name()？
- [ ] train_step 返回 TrainStepResult？
- [ ] 在 unified_training.yaml 里声明了？
- [ ] 配置格式是 brain_region 引用？
- [ ] 运行系统训练验证过了？

---

## 〇点九、P 编号分配闸门（P431 事故，强制）

> **新建任何 P 专项文档前，必须先查编号是否被占用！**

- 检查方式：`grep ^P<编号>_ docs/validation/` + 查 `docs/validation/_P系列专项文档统一索引.md` 第五章"编号冲突登记表"
- **成果归位优先（真源规则M 第 5 条，2026-11-09）**：同一主题的新结论必须**续写到该主题的既有 P 文档**，禁止写进统一索引；统一索引只承担主题导航与编号登记，不承载技术事实与运行态流水。判定标准是"该主题是否已有承载文档"，不是"是否还有编号可用"——确属新主题、检索确认无既有承载文档时才按下条实时分配编号新建；本条目的是减少文档数量、防止索引膨胀（统一索引已 1,598 行占全文 66%），不是禁止新建。
- 编号一律用 `python scripts/allocate_p_number.py --next` 实时分配后使用；**禁止在规则文本里写死当前最大编号**（历史事故编号可作案例引用，但不得作为"当前值"陈述）；**禁止复用历史编号**
- 存量撞号不改名（文件名已带主题可区分），在登记表标注 `PxxxB`
- 文档正文标题与文件名编号一致；代码注释 `[Pxxx]` 是语义标签不受影响
- 事故详情：`docs/validation/P431_P系列文档编号冲突事故记录与编号分配闸门专项.md`

---

## 一、核心架构铁律（P145）

### 1.0 新增组件前置检查（P326，强制闸门）

> **写任何新组件前，必须先查快速索引！**

快速索引位置：`configs/model/module_registry/quick_reference.yaml`

**流程（强制）**：
```
第一步：确定你要做的功能（如"世界模型"、"视觉编码器"）
    ↓
第二步：打开 quick_reference.yaml，搜索相关功能域
    ↓
第三步：有没有类似功能的组件？
    ├── 有 → 接入现有组件，扩展它，不新建
    └── 没有 → 新建组件，同时更新 quick_reference.yaml
```

**为什么要有这个？**
- 之前反复出现重复实现（世界模型7+个、视觉编码器5+个...）
- 原因：配置注册有200+个分片，想查也找不到
- 解决：一个精简的"黄页"，一眼看到每个功能域有什么

**红线**：
- ❌ 没查 quick_reference.yaml 就新建组件
- ❌ 新建了组件但没更新 quick_reference.yaml

### 1.1 配置文件加载规则（P327，强制）

> **不要硬编码配置文件路径！**

配置路由服务位置：`src/common/L3_0_base/config/config_router.py`

**流程（强制）**：
```
第一步：确定你要加载的配置名（如"weight_hot_switch"）
    ↓
第二步：用配置路由加载
    from common.L3_0_base.config.config_router import load_yaml_config
    cfg = load_yaml_config("weight_hot_switch")
    ↓
第三步：如果配置名还没注册，先注册到路由表
```

**为什么要有这个？**
- 之前反复出现：移动配置文件 → 代码找不到 → 系统崩了
- 原因：代码里硬编码了配置路径
- 解决：统一路由层，代码只问"要什么"，不问"在哪里找"

**红线**：
- ❌ 代码里硬编码配置文件路径（如 `open("configs/xxx.yaml")`）
- ❌ 配置名没注册到路由表就用
- ✅ 正确：用 `load_yaml_config("配置名")` 加载
- ✅ 正确：移动配置文件 → 只改路由表，不改业务代码

### 1.1.1 配置式组件声明规则（P340，强制）

> **新组件接入必须用配置式声明，禁止在源代码里加@component装饰器！**

**为什么要有这个？**
- 之前想在每个组件源代码里加@component装饰器
- 结果给381个文件加装饰器，导致循环导入，系统崩了
- 正确做法：在配置文件里声明，不用改源代码

**正确流程：**
```
第一步：新建组件类（不用加任何装饰器）
    ↓
第二步：在 configs/model/module_registry/ 里登记配置
    id: xxx_component
    file: "src/common/L4_xxx/xxx.py"
    class: "XxxComponent"
    provides: ["xxx"]
    requires: []
    ↓
第三步：运行自动化脚本，自动扫描生成配置
    python tmp/auto_generate_component_configs.py
    ↓
第四步：配置引擎自动读取配置，自动导入组件
```

**为什么这样更好？**
- ✅ 不侵入源代码 → 不用改任何组件的源代码
- ✅ 避免循环导入 → 按金字塔分层顺序导入
- ✅ 集中管理 → 所有组件都在配置里，一眼看清楚
- ✅ 自动化批量生成 → 写个脚本一下子就登记了

**红线（绝对禁止）：**
- ❌ 在组件源代码里加@component装饰器
- ❌ 一次性给太多文件加装饰器
- ✅ 正确：只在配置文件里声明
- ✅ 正确：按L0→L5金字塔分层顺序导入

### 1.1.2 禁止独立模块

**新功能必须通过核心扩展点接入，禁止创建独立模块。**

| 功能类型 | 核心扩展点 | 接入方式 |
|---------|-----------|---------|
| 硬件扫描 | `scan_hardware()` | 实现 `_probe_*` 函数 |
| 训练组件 | `WholeBrainTrainingEngine` | 实现 `TrainableComponent` 接口 |
| 服务/通讯 | `IntegrationOrchestrator` | 通过 `register_service()` 注册 |
| 模型组件 | `module_registry` | 在 `configs/model/module_registry/` 注册 |
| OS抽象 | `OSAbstractionLayer` | 实现平台接口并注册 |

### 1.2 禁止独立训练器（训练孤岛）

**所有训练必须通过 `WholeBrainTrainingEngine`，组件只实现 `TrainableComponent` 接口。**
#### 1.2.1 验证阶段 vs 实际运行（P297 补充规则）

| 阶段 | 训练方式 | 说明 |
|------|---------|------|
| **验证阶段** | 允许单独训练/独立脚本 | 仅用于测试组件效果、AB对比、机制验证，产物权重必须隔离，不得回流到全脑模型 |
| **实际运行** | 必须统一训练 | 所有组件在统一计算图中联合训练，训练推理循环一体，禁止单独训练器/独立优化器/独立backward |

**验证阶段单独训练的约束：**
- 验证脚本必须放在 `tmp/` 目录，验证完成后可清理
- 验证产生的权重文件必须隔离存放，不得作为全脑模型权重使用
- 验证通过的机制必须对齐到核心引擎（WholeBrainTrainingEngine），不得停留在脚本层面
- 禁止将验证阶段的单独训练逻辑硬编码到 `unified_train_step` 或主循环中

**实际运行统一训练的强制要求：**
- 视觉/听觉/语言等所有模态组件必须通过 `TrainableComponent.train_step()` 统一训练
- 禁止在 `unified_train_step` 中直接调用组件的内部训练方法（如 vae_encode/vae_decode）
- 禁止为单个组件创建独立优化器（如 `_unified_aud_optimizer`）
- 禁止为单个组件执行独立 `backward()`
- 统一优化器必须包含所有可训练组件的参数
- 数据预处理只负责采集和格式转换，不得包含训练逻辑

组件只负责：
- `get_trainable_params()`: 返回可训练参数
- `train_step()`: 单步前向计算，返回 loss 和 metrics
- `get_component_name()`: 组件名称

组件**禁止**：
- ❌ 创建自己的 Trainer 类
- ❌ 创建自己的优化器
- ❌ 实现训练循环
- ❌ 独立脚本训练
- ❌ 训练结果不回流到全脑模型

### 1.3 禁止独立验证脚本

验证必须通过核心测试框架，禁止创建 `P*_verify*.py` 独立脚本。

### 1.3.1 新组件设计防错规范（P0-2，强制）

> 完整规范见 `docs/validation/P0-2_新组件设计与验证防错规范.md`

**设计新组件时必须遵守**：

1. **train_step接口**：签名必须是`train_step(self, batch: dict, global_step: int) -> TrainStepResult`，返回的loss必须有grad_fn，禁止返回float
2. **batch键名**：只能用标准键名（brain_state/waveform/images/input_ids/labels/multi_source_inputs/latent_state），必须检查None并降级
3. **状态管理**：所有跨步保存的状态必须`.detach()`，`get_state()`必须返回detach张量
4. **计算图安全**：禁止组件间共享有计算图的张量，禁止in-place修改共享张量，动态层必须注册到self
5. **验证流程**：先单元验证（接口+梯度），再全脑接入验证（10步训练检查grad_flow=True）

**红线（绝对禁止）**：
- ❌ train_step返回float/int
- ❌ 保存有计算图的状态到self属性
- ❌ 使用非标准batch键名
- ❌ 为单个组件执行独立backward
- ❌ 使用`torch.tensor(x, requires_grad=True)`作为loss（无grad_fn）

### 1.4 禁止补丁脚本

核心代码修改必须通过 Edit 工具直接修改，禁止创建 `P*_patch*.py` 补丁脚本。
补丁脚本仅用于一次性迁移，执行后立即删除。

### 1.5 Mixin扩展模式（P168，强制）

**核心设计理念**：主类保持精简，新功能通过新增Mixin文件扩展，避免单个文件持续膨胀。

**未来新增功能的标准流程**：
1. 在对应文件夹下创建新的 `xxx_mixin.py` 文件
2. 在新文件中实现新功能的方法（每个Mixin文件≤500行）
3. 在主类文件中添加Mixin导入和继承
4. **禁止**在主类文件中直接添加新方法（除非是核心逻辑）

**Mixin拆分规范**：
- 按功能模块拆分，每个Mixin负责一个明确的功能域
- Mixin类名：`XxxMixin`（如 `AudioStreamingMixin`、`InformationFlowMixin`）
- Mixin文件名：`xxx_mixin.py`（与类名对应）
- 每个Mixin文件必须包含完整的文档字符串，说明功能、依赖、创建时间
- 主类通过多继承组合所有Mixin，继承顺序按依赖关系排列

**拆分流程（标准操作）**：
```
1. 分析功能模块，确定拆分边界
   ↓
2. 使用临时Python脚本提取模块内容（放tmp/目录）
   ↓
3. 生成Mixin文件（包含类定义、文档字符串、导入）
   ↓
4. 验证Mixin文件语法（py_compile）
   ↓
5. 在主类中添加Mixin导入和继承
   ↓
6. 使用临时Python脚本删除原方法
   ↓
7. 验证主类语法和功能（方法存在性检查）
   ↓
8. 运行架构审查工具，确认无新增WARNING
```

**注意事项**：
- 使用Python脚本处理大文件，不要用PowerShell数组索引（不可靠）
- 先验证Mixin语法再删除原方法，确保拆分不会破坏功能
- 区分类方法和模块级函数：模块级函数（如 `get_xxx_instance()`）必须留在主类文件中
- 临时脚本统一放 `tmp/` 目录，验证完成后可清理

**已完成的拆分案例**：
- `dynamic.py`：4322行 → 670行（减少84.5%，9个Mixin）
- `unified_audio_engine.py`：1454行 → 789行（减少46%，5个Mixin）

详见：`docs/validation/P168_代码长度治理专项方案与执行记录.md`

## 二、每次优化后的必做检查

### 2.1 运行架构审查工具

```bash
python scripts/architecture_audit.py
```

**通过标准：** 无新增 WARNING 级别问题。

### 2.2 检查清单

- [ ] 新功能是否通过核心扩展点接入？
- [ ] 是否创建了独立模块？（禁止）
- [ ] 是否创建了独立训练器？（禁止）
- [ ] 是否创建了独立验证脚本？（禁止）
- [ ] 是否创建了补丁脚本？（禁止，用完即删）
- [ ] 训练组件是否实现了 `TrainableComponent` 接口？
- [ ] 是否注册到 `module_registry` / `ComponentRegistry`？
- [ ] 架构审查工具是否无新增 WARNING？

## 三、关键文件路径

| 用途 | 路径 |
|------|------|
| 操作规范 | `docs/design/NEW_MODULE_COMPONENT_GUIDELINES.md` |
| P145 根治方案 | `docs/validation/P145_独立模块与训练孤岛根治方案.md` |
| 架构审查工具 | `scripts/architecture_audit.py` |
| TrainableComponent 接口 | `src/common/L3_0_base/base/trainer/trainable_component.py` |
| 全脑训练引擎 | `src/common/L4_0_engines/training/whole_brain/training_engine.py` |
| 硬件扫描 | `src/common/L3_0_base/hardware/capabilities.py` |
| 服务编排 | `src/common/L5_2_services/orchestrators/integration_orchestrator.py` |
| OS抽象层 | `src/common/L3_0_base/os_abstraction/` |
| 系统间通讯 | `src/common/L3_0_base/inter_system_communication/` |

## 四、新功能开发流程

```
1. 分析核心扩展点，确定接入方式
   ↓
2. 通过扩展点实现功能（禁止创建独立模块）
   ↓
3. 注册到 module_registry / ComponentRegistry
   ↓
4. 训练组件实现 TrainableComponent 接口
   ↓
5. 验证通过核心测试框架（禁止独立验证脚本）
   ↓
6. 运行架构审查工具 scripts/architecture_audit.py
   ↓
7. 确认无新增 WARNING 问题
   ↓
8. 结果回流到专项文档
```

## 五、存量治理状态

| 指标 | 当前值 | 目标值 |
|------|--------|--------|
| 训练类总数 | 138 | ≤5 |
| 训练孤岛 | 106 | 0 |
| 独立验证脚本 | 8 | 0 |
| 补丁脚本 | 7 | 0 |

**治理优先级：**
1. P0: L4_0_engines 下的训练类 → 迁移到 WholeBrainTrainingEngine
2. P1: L4_1_models 下组件自带的 trainer → 改造为 TrainableComponent
3. P2: L2_0_tools/training 下的通用训练工具 → 下沉为引擎内部工具
4. P3: 备份目录中的训练类 → 清理或确认已迁移

## 六、环境信息

- Python 虚拟环境: `.venv`
- 项目根目录: `C:\Users\17880\Desktop\Tiandao-system`
- 硬件: Intel Arc 130T GPU (16GB) + NPU + CPU
- 操作系统: Windows
- **分析工具导航（用户级·跨项目共享）**: `C:\Users\17880\tools\README.md` — 通用 AI 分析工具集（tree-sitter/ruff/pydeps/py-spy/txtai），分析海量代码/文档时直接用（环境: `C:\Users\17880\tools\analysis_env\`，不污染项目 .venv）

## 七、关联文档

- `docs/design/NEW_MODULE_COMPONENT_GUIDELINES.md` — 新建模块/组件/系统规范
- `docs/validation/P144_OSAL集成与系统间通讯协商.md` — OSAL与系统间通讯
- `docs/validation/P145_独立模块与训练孤岛根治方案.md` — 根治方案详情
- `docs/design/代码库独立审计登记与规则更新专项方案.md` — 代码审计规则
- `C:\Users\17880\tools\README.md` — 通用分析工具导航（跨项目共享；第三方参考池见 `services/third_party/` + `docs/problems/P211_*.md`）




