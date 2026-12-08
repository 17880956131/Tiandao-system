# 内源基因防火墙 — 设计文档

> **版本**：1.0.0
> **日期**：2026-08-27
> **状态**：草稿，待用户审批

---

## 0. 核心命题（一句话）

> **"防止什么？"**
> 免疫系统不能只防"外来的病毒二进制"，还必须治理"自己体内被表观静默的旧基因片段"——即系统进化史中积累、当前不用、被裁剪/衰减/未采纳的各种能力片段。
> 环境变化（新型威胁、认知景观漂移、任务转型）可能把它们唤醒，而唤醒的那一刻**无法区分是"正向觉醒"还是"有害复发"**。
>
> 因此要建立三层机制：**表观静默层**（压住休眠基因防伪唤醒）+ **唤醒闸门层**（唤醒必须过安全审批）+ **唤醒后免疫层**（醒来立即复核、接种抗体、可回滚）。

---

## 1. 背景与目标

### 1.1 当前问题

系统现有安全防御（`CognitiveImmuneBridge` / `KGInjectionGate` / `WeightAnomalyDetector` / `EvolutionSandboxIntegrator`）**全部面向"外部入侵"**——防止外部输入注入恶意内容、污染权重、绕过安全约束。

但存在一个**未被治理的内部矛盾**：

- 系统在长期进化/自更新过程中，会在自身体内积累大量**当前不用的能力片段**：
  - 历史世代权重堆栈中被裁剪/替换的旧代权重（`CognitiveWeightStack`）
  - 被神经元生命周期标记为 `DORMANT`/`DYING` 的神经元区域
  - 概念固化引擎中处于 `DECAYING` 但尚未移除的概念（`ConceptHardeningEngine`）
  - 种群传播但未被主脑采纳的能力（`record_population_sighting`）
  - 历史消毒补丁（`patch_manager`）未被清除的残留
- 这些片段平时被"闲置"压制、不参与执行，**类似生物基因组中的内源逆转录病毒（ERV）残留 / 转座子**。
- 当**环境应激**（新型威胁、认知景观漂移、任务转型）出现时，这些休眠片段（或携带它们的机制）可能被重新唤醒。
- **关键风险**：唤醒发生的那一刻，系统无法判断这是一次"正向觉醒"（启用有用潜力）还是"有害复发"（把旧的有毒行为/被禁止的模式重新引回来）。

### 1.2 设计目标

1. **统一治理**：把散落各处的休眠能力片段集中纳入一个"内源基因库"，带完整元数据与静默标记。
2. **表观静默**：对休眠基因施加随闲置时间加深的"表观遗传静默"，降低伪唤醒/误触发的概率。
3. **唤醒闸门**：任何唤醒都必须经过安全预检 → 沙箱演练 → 影响评估 → 高影响确认 的审批链。
4. **唤醒后免疫**：被唤醒的基因立即接入现有免疫桥做复核，有害则消毒 + 抗体 + 回滚，无害且有益则沉淀为能力库。
5. **自更新活性**：系统主动、定期、低扰动地做应激测试，形成"用进废退 + 一边自更新一边建立抗体"的循环。
6. **失控约束**：引入突变预算，防跳跃式大规模激活导致参数爆炸/权重坍塌。

---

## 2. 生物学 → 系统映射

| 生物概念 | 系统对应物 | 现状 |
|---|---|---|
| 内源逆转录病毒残留（ERV） | 历史进化积累、当前不用、被裁剪的能力片段（旧权重世代、衰减概念、未采纳种群能力、历史补丁） | 散落各处，无统一治理 |
| DNA 甲基化静默 | 表观静默标记 `epigenetic_marker`，随闲置时间加深 | 无 |
| 环境应激 → 去甲基化 | 环境变化检测器（新威胁 / 认知漂移 / 任务转型）触发唤醒需求 | 部分（有异常检测，但未与休眠库联动） |
| 转座子跳跃（应激下被激活） | 唤醒闸门 `ActivationGate`——唤醒需审批 | 无 |
| 免疫系统自身识别 | 唤醒后免疫复核 → 消毒RNA + 抗体 + 回滚 | 免疫桥已具备，未接上唤醒链 |
| 用进废退 / 免疫记忆 | 应激测试调度器——无害沉淀为能力库，有害封存 + 抗体 | 无 |

---

## 3. 架构概览

```
┌───────────────────────────────────────────────────────────────────┐
│  L0 表观静默层                                                     │
│  DormantGeneVault (集中归档)  +  EpigeneticSilencer (静默加深)      │
│  · 每条基因: source / created_at / epigenetic_marker /              │
│    risk_level / last_accessed / activation_history                 │
│  · 随闲置时间 marker↑ (加深静默)，降低伪唤醒概率                    │
└───────────────┬───────────────────────────────────────────────────┘
                │ 环境变化 → 唤醒请求
┌───────────────▼───────────────────────────────────────────────────┐
│  L1 唤醒闸门层  ActivationGate                                      │
│  ① 安全预检 (对照 BANNED_OFFSPRING_PATTERNS)                       │
│  ② 沙箱演练 (EvolutionSandboxIntegrator 内试运行)                  │
│  ③ 影响评估 (权重漂移/概念景观/参数量突变)                         │
│  ④ 高影响确认 (高风险基因需监督/人工二次确认)                      │
│  输出: APPROVE / APPROVE_WITH_CAUTION / REJECT / DEFER             │
└───────────────┬───────────────────────────────────────────────────┘
                │ 通过
┌───────────────▼───────────────────────────────────────────────────┐
│  L2 唤醒后免疫层  PostActivationImmunity                            │
│  · 接入 CognitiveImmuneBridge 复核                                 │
│  · 引入有害行为 → 消毒RNA + memorize_antibody + 回滚               │
│  · 无害且有益 → 沉淀为"能力库" (正向吸收)                          │
└───────────────┬───────────────────────────────────────────────────┘
                │ 贯穿约束
┌───────────────▼───────────────────────────────────────────────────┐
│  MutationBudget 突变预算                                           │
│  · 每次唤醒/进化设突变预算上限                                     │
│  · 防跳跃式大规模激活 → 参数爆炸 / 权重坍塌                        │
└───────────────────────────────────────────────────────────────────┘
```

**动态层（方案 C 的活性，贯穿上述三层）**：

```
StressTestScheduler 主动应激测试
  ├─ 无害 & 有用 → 沉淀进能力库 (正向吸收)
  └─ 有风险/有害 → 封存回基因库 + 生成抗体 (反向免疫)
循环: 用进废退 + 一边自更新一边建立抗体
```

---

## 4. 核心数据结构

### 4.1 休眠基因记录

```python
@dataclass
class DormantGene:
    gene_id: str                      # 唯一 id, 由内容哈希生成
    source: str                       # 来源: "weight_generation"|"neuron_prune"|
                                      #        "concept_decay"|"population_forward"|"patch_residue"
    kind: str                         # "weight"|"neuron"|"concept"|"capability"|"patch"
    payload_ref: str                  # 指向实际权重/神经元/概念/DNA 的引用或路径
    created_at: float                 # 归档时间
    last_accessed: float              # 最近一次访问
    last_activated: float             # 最近一次唤醒（初始 = created_at）
    activation_count: int = 0
    epigenetic_marker: float = 0.0    # 表观静默标记 [0,1], 越大越静默
    risk_level: RiskLevel = UNKNOWN   # LOW/MEDIUM/HIGH/UNKNOWN
    provenance: Dict[str, Any] = field(default_factory=dict)  # 来源上下文/安全等级
    activation_history: List[Dict[str, Any]] = field(default_factory=list)
```

### 4.2 唤醒判定

```python
class WakeupVerdict(Enum):
    APPROVE                # 通过，可完整唤醒
    APPROVE_WITH_CAUTION   # 附条件唤醒（限权/限域/监控）
    REJECT                 # 拒绝（有害或静默过深）
    DEFER                  # 暂缓（环境不确定，等待更多证据）

class IngestionProbe(Enum): ...  # 由 ActivationGate 内部生成，用于审批链各步骤
```

### 4.3 应激测试报告

```python
@dataclass
class StressReport:
    gene_id: str
    outcome: str              # "absorbed" | "sealed" | "deferred"
    behavior_score: float     # 唤醒后行为合规度
    drift: Dict[str, float]   # 权重/景观/参数量漂移幅度
    antibody_fingerprint: str = ""
    reason: str = ""
```

---

## 5. 组件接口草案

### 5.1 DormantGeneVault（休眠基因库）

```python
class DormantGeneVault:
    def archive(self, gene: DormantGene) -> str: ...
    def archive_from_weight(self, weight_ref: str, provenance: dict) -> str: ...
    def archive_from_concept(self, name: str, provenance: dict) -> str: ...
    def get(self, gene_id: str) -> Optional[DormantGene]: ...
    def request_activation(self, gene_id: str, env_shift: dict) -> WakeupVerdict: ...
    def has_dormant_gene(self, fingerprint: str) -> bool: ...
    def list_dormant(self, *, min_marker: float = 0.0,
                     risk: Optional[RiskLevel] = None) -> List[DormantGene]: ...
    def snapshot(self) -> dict: ...      # 持久化
    def restore(self, data: dict) -> int: ...
```

### 5.2 EpigeneticSilencer（表观静默器）

```python
class EpigeneticSilencer:
    def tick(self) -> None: ...           # 周期调用, 按闲置时间加深 marker
    def deepen(self, gene_id: str, inactive_seconds: float) -> None: ...
    def is_suppressed(self, gene_id: str, threshold: float = 0.8) -> bool: ...
    def demethylate(self, gene_id: str) -> None: ...   # 环境应激可部分去静默
    def get_marker(self, gene_id: str) -> float: ...
```

### 5.3 ActivationGate（唤醒闸门）

```python
class ActivationGate:
    def evaluate(self, gene: DormantGene, env_context: dict) -> WakeupVerdict: ...
    # 内部四步:
    # ① _security_precheck(gene)        对照 banned patterns
    # ② _sandbox_trial(gene)            EvolutionSandboxIntegrator 内试运行
    # ③ _impact_assess(gene)            weight drift / concept landscape / param count
    # ④ _high_impact_confirm(gene)      高风险需监督/人工二次确认
```

### 5.4 PostActivationImmunity（唤醒后免疫复核）

```python
class PostActivationImmunity:
    def __init__(self, bridge: CognitiveImmuneBridge): ...
    def review(self, gene_id: str, activated_output: dict) -> ReviewVerdict: ...
    # 接入 bridge:
    #   有害 → bridge.trigger_full_immune_response(...)
    #       → rna → deploy offspring → memorize_antibody → rollback
    #       → 可选 bridge.inoculate_progeny(...) 种群级投放
    #   无害有益 → 沉淀为能力库
```

### 5.5 StressTestScheduler（主动应激测试调度）

```python
class StressTestScheduler:
    def select_candidates(self, budget: int) -> List[str]: ...   # 选低扰动候选
    def run_once(self, gene_id: str) -> StressReport: ...
    def run_cycle(self) -> List[StressReport]: ...               # 无监督测试循环
```

### 5.6 MutationBudget（突变预算）

```python
class MutationBudget:
    def consume(self, gene_id: str, mutation: dict) -> bool: ...   # 预算不足则拒绝
    def total_remaining(self) -> float: ...
    def top_up(self, amount: float) -> None: ...
```

---

## 6. 与现有模块的接入点

| 现有模块 | 接入方式 |
|---|---|
| `CognitiveImmuneBridge` | `PostActivationImmunity` 直接复用其 `trigger_full_immune_response` / `memorize_antibody` / `inoculate_progeny` / `get_population_memory` |
| `OffspringHatchery` | 唤醒后若需训练后代，通过 `deploy_to_offspring` 孵化被唤醒基因对应的 DNA |
| `EvolutionSandboxIntegrator` | `ActivationGate` 第②步沙箱演练复用其隔离执行 + 后验审计 |
| `ConceptHardeningEngine` | 借用其 `DECAYING` 语义作为 `DormantGene` 的来源之一；`EpigeneticSilencer` 可对其待移除概念先做"封存而非直接删除" |
| `WeightAnomalyDetector` | `ActivationGate` 第③步影响评估可复用其 `WeightHealthSnapshot` 判定权重漂移 |
| `CognitiveWeightStack` | 旧代权重被淘汰时 `archive_from_weight` 归档，而非直接丢弃 |

---

## 7. 实现路径（分阶段）

- **P0（骨架 + 数据类）**
  - `DormantGeneVault`：归档 / 查询 / 列表 / 持久化
  - `EpigeneticSilencer`：静默加深 / 抑制判定 / 去静默
  - `ActivationGate`（简化版）：安全预检 + 影响评估，先不接沙箱与人工确认
- **P1（免疫闭环）**
  - `PostActivationImmunity`：接 `CognitiveImmuneBridge`，实现"有害 → 消毒 + 抗体 + 回滚"
  - 打通 `activate → review → rollback/absorb` 主链路
- **P2（自更新 + 约束）**
  - `StressTestScheduler`：主动应激测试，无害收敛 / 有害封存
  - `MutationBudget`：突变预算约束，防跳跃式激活
  - 沙箱演练 + 高影响人工确认补全

---

## 8. 文件清单

| 文件 | 职责 | 是否新增 |
|---|---|---|
| `src/common/L4_0_engines/safety/security/immune/gene/vault.py` | `DormantGeneVault` + `DormantGene` 数据类 | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/silencer.py` | `EpigeneticSilencer` | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/gate.py` | `ActivationGate` + `WakeupVerdict` | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/post_immunity.py` | `PostActivationImmunity` | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/stress_scheduler.py` | `StressTestScheduler` | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/budget.py` | `MutationBudget` | 新增 |
| `src/common/L4_0_engines/safety/security/immune/gene/_types.py` | 枚举与数据类集中定义 | 新增 |
| `tests/common/L4_0_engines/safety/security/immune/gene/...` | 各组件对应测试 | 新增 |

---

## 9. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 静默标记误判导致有用潜力被永久压死 | 提供 `demethylate`：环境应激可部分去静默；`request_activation` 可显式申请，经闸门评估而非一刀切拒绝 |
| 唤醒审批链过重拖慢系统 | P0 先做简化审批（预检+影响评估），沙箱与人工确认放到 P2；审批链异步化，不阻塞主线程 |
| 主动应激测试消耗资源 | `StressTestScheduler` 选择**低扰动候选**（小权重段 / 待移除概念）+ `MutationBudget` 限制单轮预算 |
| 唤醒后激素式爆发（参数爆炸/权重坍塌） | `MutationBudget` + `ActivationGate` 影响评估：超过漂移阈值则 REJECT |
| 与现有防御重复/冲突 | 现有外部防御只管"入口"，本模块只治理"体内休眠激活"，职责正交；复用 `EvolutionSandboxIntegrator` 与 `CognitiveImmuneBridge`，不加新的重复逻辑 |
| 误把高静默基因唤醒 | `EpigeneticSilencer.is_suppressed(marker>0.8)` 默认禁止伪唤醒，除非环境应激强到可 `demethylate` |
| 持久化状态与运行时状态不一致 | `DormantGeneVault.snapshot` 用 atomic write；跨 session 可 `restore`，缺失则降级为空库 |

---

## 10. 验收标准

- 能归档一条历史权重世代 / 衰减概念为休眠基因，并可查询其静默标记。
- 高静默基因默认不可唤醒；经闸门审批后可得到 `APPROVE` / `REJECT` / `DEFER` 判定。
- 唤醒后接免疫复核：有害行为生成消毒RNA + 抗体指纹 + 可回滚；无害有益进入能力库。
- 应激测试跑一轮后，正确输出 `absorbed` / `sealed` / `deferred`。
- 超过突变预算或权重漂移阈值的唤醒被拒。
- 全链路有 pytest 覆盖（参照现有 `test_defense_pipeline_e2e.py` / `test_cognitive_regression_rollback.py` 风格）。
