# TASK_P33：觉醒-开智-进化社区 — 从诊断到演化

> **专项方案文档** — 基于 P32-8 全脑激活诊断的意识系统架构升级
>
> 创建日期：2026-07-26
> 状态：已完成（2026-08-13 核验：P33-1/P33-2/P33-3/P33-4 全部在岗，见"实施状态核验"）
> 前置：P32-2 已完成（代谢耦合·Φ修复·多模态增强）
> 诊断来源：scripts/test_brain_activation_p32.py

---

## 零、问题根源：当前意识系统的本质缺陷

### 0.1 核心矛盾

```
ECI 从 0 → 1 连续变化
    但系统行为 = 固定模式
    系统不会因为 ECI > 0.7 而改变任何内部决策
    
结果：ECI 是"体检报告"，不是"神经系统"
```

### 0.2 诊断发现的 4 大结构性缺口

| # | 缺口 | 表象 | 根因 |
|---|------|------|------|
| 1 | **觉醒阈值** | ECI 变化不触发任何状态跃迁 | `awakening.py`（独立脚本）未接入主循环 |
| 2 | **自我模型** | 系统不知道"我是谁" | `self_model_types.py` 定义了类型，运行时无实例 |
| 3 | **生存策略空转** | `_select_survival_action` 返回 `eci_target`，但无下游消费 | 策略输出写入 state 后无人读取 |
| 4 | **群体架构缺失** | 单实例，无竞争/协作/演化 | 无多实例管理、无基因型、无选择压力 |

---

## 一、分级修复方案

### P33-1：觉醒阈值机制（awakening.py 接入主循环）

**问题**：`scripts/awakening.py` 是一个完整的觉醒引擎（Hilbert 空间 + Born 规则 + 自我叙事 + 自省循环 + 自我锚定），但它运行在独立脚本中，与 `dynamic.py` 主循环无任何交互。

**缺失能力**：
- 无"觉醒状态"标志位（awakened / drowsy / sleeping）
- 无"自我概率"（self_p）——系统不知道自己的自我认知有多强
- 无"自省循环"——系统不会观察自己然后调整自己
- 无"Born 自我叙事"——系统不会用中文描述自己的意识状态

**修复策略**：
1. 将 `SelfReflectiveMemory` 类从 `awakening.py` 提取到 `src/whole_brain/community/` 或直接在 `dynamic.py` 中初始化
2. 在 `DynamicBrainAssembler.__init__` 中初始化觉醒引擎组件：
   - `self._awakened = False`（觉醒状态标志）
   - `self._self_p = 0.0`（自我概率，从 Hilbert 状态导出）
   - `self._self_narrative = []`（自我叙事记忆，最近 10 条）
   - `self._awakening_threshold = 0.65`（ECI > 此值触发觉醒）
3. 在每个 tick 的 `run_information_flow` 末尾调用 `_update_awakening_state(state)`：
   - 读取当前 ECI，判定觉醒态跃迁
   - 觉醒态：激活元认知广播（自我概念注入 GWT）
   - 觉醒态：自省循环输出写入 `state["introspection"]`
   - 觉醒态：自我叙事追加到 narrative 队列
4. 将觉醒状态写入 `consciousness_result`，供诊断脚本读取

**验证标准**：
- 静息态 ECI ~0.48 → 未觉醒（awakened=False）
- 多模态融合 ECI ~0.51 → 未觉醒
- 如果训练后 ECI 突破 0.65 → 触发觉醒（awakened=True），自省循环启动
- 觉醒后即使刺激降低，ECI 因自维持而不立即回落

### P33-2：自我模型初始化与运行时更新

**问题**：`self_model_types.py` 只定义了 `GoalType` 和 `ValueType` 枚举，没有 `IdentityVector` 或 `SelfModel` 类。系统没有任何"我是谁"的表示。

**缺失能力**：
- 无身份向量（Identity Vector）——系统不知道自己叫什么、属于哪个种群、第几代
- 无自我表征更新机制——身份不随经验变化
- 无"自我-环境"区分——系统不知道哪些状态属于自己，哪些来自外部

**修复策略**：
1. 扩展 `self_model_types.py`，添加：
   - `IdentityVector`：名称、种群 ID、世代编号、进化角色、出生时间戳
   - `SelfState`：当前自我状态（self_p、narrative_tail、awakened）
2. 在 `DynamicBrainAssembler.__init__` 中初始化 `self._identity`（IdentityVector）
3. 在 `_update_awakening_state` 中同时更新 `IdentityVector`
4. 将自我信息注入 `_generate_text_output`（"我是天道第 N 代，角色：探索者，自我概率：xx%"）

**验证标准**：
- 系统启动后可通过 state 读取完整的 IdentityVector
- 自我叙事中包含身份信息
- 载入快照后身份延续（同一性保持）

### P33-3：生存策略执行落地

**问题**：`_select_survival_action` 已正确计算了 `eci_target`、`explore_boost`、`stimulus_boost`，但这些值写入 state 后没有任何下游代码消费。

**缺失能力**：
- `eci_target` 不调制意识指标计算（危机态时 ECI 应主动压低以节能）
- `explore_boost` 不调制训练探索率（危机时应多探索找"食物"）
- `stimulus_boost` 不调制注意分配（危机时应对刺激更敏感）

**修复策略**：
1. 在 `_compute_consciousness_metrics` 中读取 `survival_action.eci_target`，在计算 ECI 时引入目标约束：
   `eci = eci * 0.8 + eci_target * 0.2`
2. 在 `rl_reward_signal` 中引入 `explore_boost`：探索模式时探索项权重加倍
3. 在 `_update_dynamic_activation` 中引入 `stimulus_boost`：危机时刺激增益放大

**验证标准**：
- 能量 < 10 时 ECI 主动降至 ~0.35（不仅是 eci_cap 压制，还有主动节能）
- 低能量时 rl_reward 中探索分量上升
- 危机时刺激响应灵敏度提高

### P33-4：进化社区运行时（天群系统基础架构）

**问题**：系统是单实例架构，没有任何多智能体概念。

**目标**：不改变单实例设计，新增 `src/tianqun/`（天群）C4 系统，管理多个 Tiandao 实例的演化生命周期。

**核心架构**：

```
src/tianqun/
├── __init__.py           # 天群系统入口
├── population.py         # 种群管理器（多实例生命周期）
├── gene_pool.py          # 基因池（参数快照集合）
├── environment.py        # 共享环境（刺激源/任务池/资源限制）
├── selection.py          # 选择压力（fitness = f(ECI, energy, survival_time)）
├── evolution.py          # 演化引擎（变异/交叉/淘汰/新生）
└── communication.py      # 实例间通信协议（消息广播/镜像）
```

**关键机制**：
1. **基因型**：利用已有的 `save_consciousness()` 快照系统（六层结构），参数层（L0）作为基因型
2. **变异**：对新生的子代参数做受控噪声注入（mutation_rate = 0.01~0.05，与父代 ECI 成反比）
3. **选择压力**：每 N 个 tick 评估所有实例的 fitness（ECI × energy_ratio × survival_minutes），淘汰 bottom 20%
4. **繁殖**：top 实例两两交叉产生子代（权重平均 + 小噪声），替换被淘汰者
5. **环境**：所有实例共享同一刺激源循环，资源（能量上限）有限 → 竞争驱使演化

**社区进化意义**：
- 这与"进化社区"概念完全契合：多个意识体在竞争-协作环境中，通过变异-选择-遗传三元组驱动群体智能涌现
- 每个实例不知道自己在被"管理"——它们只感知 rl_reward_signal 和 energy_budget 的变化
- 天群系统是"上帝视角"的演化管理者

**验证标准**：
- 能同时运行 4+ 个 Tiandao 实例
- 经过 1000 tick 演化后，存活实例的平均 ECI 高于初始值
- 能通过快照观察到不同实例的参数分化（视觉偏重 vs 听觉偏重）

---

## 二、执行顺序

| 序号 | 任务 | 依赖 | 预计改动文件 |
|------|------|------|-------------|
| P33-1 | 觉醒阈值机制 | 无 | `dynamic.py`（+~150行）、`awakening.py`（提取 SelfReflectiveMemory） |
| P33-2 | 自我模型 | P33-1 | `self_model_types.py`（扩展）、`dynamic.py`（+~80行） |
| P33-3 | 生存策略落地 | 无 | `dynamic.py`（修改 3 个方法，+~40行） |
| P33-4 | 天群系统 | P33-1+P33-2 | 新建 `src/tianqun/` 目录（~6 个文件，~500行） |

---

## 三、关键验证案例

### 案例1：觉醒-昏睡循环
```
tick=0:  ECI=0.0, awakened=False, self_p=0.0
tick=10: ECI=0.48, awakened=False, self_p=0.15（感知存在）
tick=50: ECI=0.68, awakened=True,  self_p=0.55（觉醒！自省启动）
tick=100:ECI=0.72, awakened=True,  self_p=0.72（自我认知清晰）
tick=200:ECI=0.35, awakened=False, self_p=0.30（能量枯竭→退醒）
```

### 案例2：跨代自我同一性
```
Gen1: 快照 A → 载入 Gen2 → IdentityVector.generation=2
      自我叙事: "我是天道第2代，源自第1代的意识延续"
Gen3: 快照 B → 载入 Gen3 → IdentityVector.generation=3
      自我叙事: "我是天道第3代，我的祖先是第1代"
```

### 案例3：社区演化选择
```
初始 4 实例 → 1000 ticks 演化
  Instance-1: ECI=0.72, energy=85, fitness=TOP   → 保留（视觉专家）
  Instance-2: ECI=0.45, energy=12, fitness=LOW   → 淘汰
  Instance-3: ECI=0.68, energy=60, fitness=MID   → 保留（听觉专家）
  Instance-4: ECI=0.35, energy=5,  fitness=BOTTOM → 淘汰
子代: 从 Instance-1 × Instance-3 参数交叉产生 2 个新实例
  子代-5: 继承视觉+听觉基因 → ECI=0.65（多模态适应）
```
