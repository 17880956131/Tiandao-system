# P511 进化驱动层（EvolutionDriver）设计专项

> 状态：Phase1-3 已实现（2026-10-06：基础设施自适应/模型认知闭环/反馈回路闭环，单测 27 PASS + 真实启动日志实证）；Phase4 算力扩容 ✅ 已实现（2026-10-09），统一协调器落地 | 编号分配：2026-10-06 | 前置：P510（自适应设备治理）、P507（多时代迭代加载与世代MoE）

---

## 一、背景与动机

**锁版本是冻结，冻结必然被淘汰。** 驱动在进化、依赖在进化、硬件在进化、模型在进化——系统的稳定**不能靠锁版本固定某一配件**——要靠**持续自适应进化**。

- P510 看门狗解决了"崩溃后怎么办"（被动降级）——但它是**崩溃才知道**——缺"变化主动感知"。
- P507 世代 MoE 解决了"模型怎么迭代加载"（加载骨架）——但缺"认知演化闭环"（怎么评估、怎么更替）。
- 本设计将两者统一为 **EvolutionDriver（进化驱动层）**：监控外部变化 → 能力矩阵 → 自动适配决策 → 闭环反馈。

**核心命题**：系统稳定的正确姿态不是"这版本配不配"，而是"新环境能力是什么，我该怎么跑"。

---

## 二、三层变化源（进化输入）

| 变化源 | 示例 | 系统响应 |
|--------|------|----------|
| **驱动层** | 显卡驱动更新（9/24 → 新版） | 版本登记 → 能力重探测 → 兼容评估 → GPU 可用性决策（自动回归/保持降级） |
| **依赖层** | torch / oneAPI / gguf 换版本 | 依赖树完整性检查 → 算子能力矩阵刷新 → 降级路径选择 |
| **硬件层** | 换卡 / NPU 增减 / 显存变化 | 设备清单重扫描 → 算力矩阵 → 路由决策 |
| **模型层** | 新世代/新品牌模型进场 | 认知增益实测 → 世代纳入/拒绝 → gate 重训练触发 |

---

## 三、核心架构（进化循环）

```
┌────────────────────────────────────────────────────┐
│  监控（变化源探测）                                  │
│  驱动版本 / 依赖版本 / 硬件清单 / 模型清单 → diff    │
└──────────────────────┬─────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────┐
│  能力矩阵（登记 + 更新）                             │
│  设备能力矩阵 / 依赖兼容矩阵 / 模型认知矩阵           │
└──────────────────────┬─────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────┐
│  决策（规则 + 阈值评估）                             │
│  GPU可用性 / 依赖降级 / 世代纳入 / 世代更替 / 回归   │
└──────────────────────┬─────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────┐
│  执行（切换/降级/纳入/重训练）                       │
└──────────────────────┬─────────────────────────────┘
                       ▼
┌────────────────────────────────────────────────────┐
│  反馈（心跳 + 监控 → 回写矩阵）→ 回到监控            │
└────────────────────────────────────────────────────┘
```

**核心循环**：监控 → 矩阵 → 决策 → 执行 → 反馈（闭环——每次变化都重新评估，不锁死任何状态）。

---

## 四、三层能力矩阵

### 4.1 设备能力矩阵（硬件层）

```yaml
devices:
  - id: xpu
    type: gpu
    driver_version: "32.0.101.9033"      # 登记（启动时探测）
    capability:
      ops: [inference, expert_forward, verify]   # 可用算子
      mem_total_mb: 16384
      status: degraded | ok | unknown    # P510 看门狗崩溃反馈回写
    last_change: 2026-09-24
  - id: cpu
    type: cpu
    capability:
      ops: [training, assembly, dequant, warmup]
      status: ok
```

### 4.2 依赖兼容矩阵（依赖层）

```yaml
deps:
  torch_xpu:
    version: "2.13.0+xpu"
    integrity: ok                          # 依赖树完整性检查（PE解析）
    delay_imports: 0
    compat_with_driver: unknown            # 驱动↔依赖契约（崩溃反馈后置 degraded）
  oneapi:
    version: "2026.0"
    integrity: ok
  gguf_llama:
    version: "0.3.36"
    has_sycl_backend: false                # 反量化纯CPU（已知）
```

### 4.3 模型认知矩阵（模型层）

```yaml
models:
  - id: deepseek-r1-1.5b
    era: 2025
    brand: deepseek
    layers: 28
    dim: 2048
    cognitive_gain: unknown | 实测值       # 认知监控实测（P507 补环）
    gate_weight: 0.42                       # gate 训练产出
    status: active | retired               # 世代更替状态
```

---

## 五、自动适配决策算法（状态机）

```
变化事件（版本/硬件/模型 diff ≠ 空）
  → 重探测（设备探测 / 依赖完整性 / 认知评估触发）
  → 评估（规则 + 阈值）：
       GPU 可用性：崩溃计数 < 阈值 且 驱动契约匹配 → gpu；否则 cpu
       依赖降级：integrity=broken → 该 op 走备选路径
       世代纳入：cognitive_gain > 阈值 → 纳入 + gate 重训练；否则拒绝
       世代更替：老世代被新世代全面超越 → retired + 释放驻留
  → 决策输出（device / op_path / model_status）
  → 执行（切换设备 / 加载专家 / 重训练 gate）
  → 反馈（看门狗崩溃/心跳 → 回写矩阵 status）
  → 回到监控（等待下次变化）
```

**关键设计原则**：
1. **不锁版本**：矩阵登记"当前是什么"，不假定"必须是什么"——变化即重评估。
2. **崩溃反馈驱动**：GPU 崩溃（P510 看门狗已有）→ 回写 compat_with_driver=degraded → 自动降级——**驱动修复后版本变化 → 重探测 → 自动回归 GPU**（不需要人手动切）。
3. **模型进化由数据驱动**：认知增益实测（不是手动判断）——增益够才纳入世代。

---

## 六、与现有机制的关系（升级路径）

| 现有机制 | 位置 | 升级为（P511） |
|----------|------|----------------|
| P510 看门狗（崩溃→降级） | `scripts/adaptive_watchdog.py` | **变化检测器**（启动登记驱动/依赖版本 → diff → 主动重评估）——从被动变主动 |
| P510 探针（小张量 xpu） | 看门狗 decide_device | **能力矩阵重探测**（设备/依赖/算子全量刷新） |
| P507 gate 训练 | `era_moe_gate.py` | **模型认知矩阵** + 世代评估/更替触发 |
| 认知统筹（认知曲线**无运行组件**） | `language_model_tree.yaml` | **认知监控组件**（新模型进场实测认知损失/增益） |
| P502 GPU 调度器（组队限额） | `gpu_cohort_scheduler.py` | 设备能力矩阵的**内存预算来源**（12000MB/组队3） |

---

## 七、落地清单（分期）

### Phase 1：基础设施自适应（驱动/依赖/硬件）——✅ 已实现（2026-10-06）
- [x] 版本登记表：启动时探测驱动版本（注册表 winreg——Intel Arc 32.0.101.9033 实测）+ torch/gguf 版本 → `data/state/evolution_manifest.json`
- [x] 变化检测器：启动时 diff 登记表（driver/torch/gguf 版本）→ 有变化则重置降级（自动回归 GPU 试探）
- [~] 能力矩阵刷新：版本探测已接入（矩阵登记源）——深度完整性重探测（PE 解析等）为增强项（Phase 3 完整闭环）
- [x] 自动决策：版本变化 → 重置降级（GPU-PROBE 自动回归试探）——无变化保持崩溃反馈驱动
- [x] **接入点**：`adaptive_watchdog.py` main() 内——state 加载后插入 EvolutionDriver 逻辑（`evolution.enabled` 配置控制）
- 实现提交：`adaptive_watchdog.py`（probe_versions/detect_change/load_manifest/save_manifest/manifest_file）+ `adaptive_device.yaml`（evolution 段）
- 验证：单测 8 项全 PASS（tmp/verify_evolution.py）+ 真实启动日志实证（`[P511] first_run → 重置降级 → GPU-PROBE` + manifest 落盘 + 状态 GPU-PROBE）

### Phase 2：模型认知闭环（模型层）——✅ 已实现（2026-10-06）
- [x] 认知监控组件：复用 `expert_batch_losses`（自回归 cross-entropy——零额外成本测量）→ 认知矩阵 `data/state/model_cognition.json`（基线/current EMA 平滑/gain/dominant/samples）
- [x] 世代评估：`evaluate_generations()`——dominant 追踪（current_loss 最低）+ underperforming 保守标记（落后 dominant 15%+ 且 samples≥20——不自动废弃）
- [x] 世代更替：`retire_expert()` 显式接口——释放驻留 + status=retired（模型稀缺——不自动）
- [x] **接入点**：`era_moe_gate.py` train_gate_from_batch 内（update_cognition 每次 + 间隔 evaluate_generations——配置 eval_interval）
- 配置：`language_model_tree.yaml` era_moe_gate.cognition 段（enabled/file/eval_interval/ema_alpha/underperform_factor/min_samples）
- 实现：`era_moe_gate.py`（update_cognition/evaluate_generations/retire_expert/_cognition_cfg 懒加载缓存）
- 验证：单测 12/12 PASS（tmp/verify_cognition.py）+ 真实验证 PASS（tmp/verify_cognition_real.py——4 专家真实测量 deepseek 8.27 最低 → dominant=deepseek-r1-1.5b + 认知矩阵完整落盘）
- 诚实口径：认知增益 = 语言建模损失（perplexity 代理）；dominant = 最低 loss 专家；generation 数值比较未启用（laya 非数值 generation——保守）

### Phase 3：完整进化闭环——✅ 反馈回路已实现（2026-10-06）；机器学习化远期
- [x] **反馈回路（闭环自动化）**：认知矩阵 dominant（Phase 2 测量）→ **决策**（dominant 优先路由源/加载顺序）→ **执行**（本次运行真实生效）→ 下次测量再更新——闭环打通
  - `_cognitive_dominant()`：读认知矩阵 dominant（跨会话——上次认知结论驱动本次加载）
  - `forward_moe` 路由源：dominant 优先（认知最佳专家先跑——gate 路由源更可靠）——失败回退其余
  - `cognitive_orchestration`：无实时 loss_dict → 持久矩阵 dominant 回退（跨会话）
  - 注册时打印认知状态（闭环反馈可见）
- [ ] 决策规则机器学习化（自适应学习——远期登记——非本轮范围）
- 验证：单测 7/7 PASS（tmp/verify_evolution_closed_loop.py——dominant 优先路由源 + 持久回退 + 无矩阵缺省不变）

### Phase 4：算力增加→自动扩容（统一协调器）——✅ 已实现（2026-10-09），统一协调器落地

> 需求口径：服务器/硬件算力增加（新卡到位 / 显存增大 / 档位上升）时，系统自动把"多出来的算力"用起来——不是各脑区各摊各的，而是**单一协调器统一决策、统一分发**。本段已按统一口径落地（2026-10-09），落点/键名/档位均以实现为准回写。

#### 4.1 硬件能力矩阵 → 算力档位（tier）判定
- 设备能力矩阵（Phase1 已登记：卡数 / 显存 `mem_total_mb` / 可用算子 `ops`）→ 映射为**算力档位 tier**：`baseline` / `boosted` / `cluster`（实际档位）。
- 档位阈值**全部来自配置**：`configs/systems/adaptive_device.yaml` 的 `scaling` 段——禁止硬编码阈值（P363 配置化闸门）。实际阈值：

| tier | 显存阈值 | 卡数阈值 |
|------|---------|---------|
| baseline | 0 GB | 1 卡 |
| boosted | 16 GB | 1 卡 |
| cluster | 32 GB | 2 卡 |

- 判定为确定性规则（同 Phase1/3 决策状态机），可审计。

#### 4.2 扩容决策（复用 Phase1 变化检测 + 矩阵 diff）
- 复用 Phase1 **变化检测器**与**能力矩阵**：启动/周期 diff 设备清单——探测到能力提升（新卡登记 / `mem_total_mb` 增大 / tier 上升）→ 触发扩容决策。
- 每档 tier 对应一组**扩容目标**（幅度全部来自配置 `scaling.tier.<tier>`，不硬编码）：

| tier 维度 | 配置键（scaling.tier.<tier>） | 说明 |
|-----------|------------------------------|------|
| 模型维度增幅 | `dim_growth_ratio` | 模型侧维度增长比例目标值 |
| 脑区激活率目标 | `activation_rate` | 运行时激活率 |
| 组队率目标 | `team_up_rate` | 装配期组队率（联动 P502 显存预算） |

- 决策输出 = 从旧 tier → 新 tier 的三目标（读配置表）；同档/降档/disabled 不扩容（返回 None）。

#### 4.3 三目标联动——单一协调器统一分发
**用户硬约束：综合协调、统一管理，不是各摊各的。** 一个协调器产出扩容决策，统一分发三个目标：

| 目标 | 落点 | 消费时机 |
|------|------|---------|
| ① 模型侧维度增幅（`dim_growth_ratio`） | **决策状态文件** `data/state/scaling_decision.json`（路径走 `path_canon.canonicalize()`） | 下次装配/训练读取 |
| ② 脑区激活率（`activation_rate`） | **决策状态文件** `data/state/scaling_decision.json` | 下次启动运行时目标读取 |
| ③ 组队率（`team_up_rate`） | **决策状态文件** `data/state/scaling_decision.json`（联动 P502 显存预算） | 下次装配读取 |

- 协调器为唯一对外出口：读能力矩阵 → 查 tier → 产出三目标 → 统一写入 `scaling_decision.json`；不允许脑区/模型各自为政地"自己涨"。
- **落点口径修正（以实现为准）**：三目标写入运行时决策状态文件 `data/state/scaling_decision.json`，**不写 `configs/model/` 文件**——"引擎只决策与触发、不改模型代码"这条守住。

#### 4.4 配置/装配落地（P372 三层归属）

| 层 | 职责 | 位置 |
|----|------|------|
| 第一层 系统级 | 能力矩阵 + 扩容参数（tier 阈值 / 各档三目标） | `configs/systems/adaptive_device.yaml`（scaling 段） |
| 第二层 系统↔模型（引擎层） | **决策与触发**：变化检测 → tier 判定 → 产出扩容决策 → 写决策状态文件 | `src/common/L4_0_engines/hardware/scaling_coordinator.py`（ScalingCoordinator 单一协调器，263 行）；接入 `scripts/adaptive_watchdog.py`（`_probe_capability_snapshot()` 隔离子进程探测，main 内 Phase1 块后 L390-412） |
| 第三层 模型级 | 三目标由决策状态文件消费（**不写 `configs/model/` 文件**，引擎不改模型代码） | `data/state/scaling_decision.json`（`path_canon.canonicalize()`） |

> 引擎**只决策与触发，不直接改模型代码**——三目标写入 `data/state/scaling_decision.json` 供下次装配/训练读取，不写 `configs/model/` 文件。
- 组件登记：`configs/model/module_registry/quick_reference.yaml` 登记 `p511_scaling_coordinator`。

#### 4.5 复用与边界
- ✅ **复用 Phase1-3 机制**：变化检测器 / 能力矩阵 / 决策状态机——不重做。
- ✅ 机器学习化仅**远期登记**（同 Phase3——非本轮范围）。
- ❌ 不碰：训练/推理质量本身、前端壳、XPU 驱动治理（P513 范畴）。
- ❌ 不扩大为"改所有硬件机制"——只做"算力增加→统一扩容"这一条链。

#### 4.6 诚实边界
1. **增长作用于目标值/装配期**：扩容产出的是**目标值与装配策略**（未来服务器扩容预置），**非运行中突变已加载模型**——不做运行中热改维度/层数。
2. 能力矩阵提升的探测仍为启动/周期 diff（同 Phase1），非实时硬件热插拔事件（诚实标注）。
3. **档位阈值全部来自配置**（`adaptive_device.yaml` scaling 段），代码不硬编码。
4. **真实硬件能力探测走隔离子进程**（`_probe_capability_snapshot()`）；单测验证用 `P511_SCAL_MOCK_SNAPSHOT` env 注入 mock 快照绕行（不触发 P560 XPU 崩溃）。
5. **决策文件在下次 watchdog 启动时自然重建**（幂等，不累积脏状态）。

#### 4.7 落地与验证记录（2026-10-09）
- **实现**：
  - `src/common/L4_0_engines/hardware/scaling_coordinator.py`（ScalingCoordinator 单一协调器，263 行）
  - `scripts/adaptive_watchdog.py`（`_probe_capability_snapshot()` 隔离子进程探测；main 内 Phase1 块后 L390-412 接入）
  - `configs/systems/adaptive_device.yaml`（scaling 段：tier 阈值 + 三目标键）
  - `configs/model/module_registry/quick_reference.yaml`（登记 `p511_scaling_coordinator`）
- **验证**：
  - 单测 `tmp/verify_scaling.py`：6 用例 23 断言全 PASS——baseline→cluster 真实增长（dim=1.50 / act=0.90 / team=0.75）；负例（同档 / 降档 / disabled）均不扩容返回 None。
  - `py_compile` 通过。
  - `scripts/architecture_audit.py`：CRITICAL=0 / ERROR=0 / WARNING=0（2059 条 INFO 为存量代码长度，非新增问题）。
  - 真实日志 `tmp/real_run_scaling_out.txt`：完整链（探测 → 档位判定 → 决策 → 三目标分发 → 落盘 → 负例不扩容）。

---

## 八、诚实边界

1. **Phase 1-3 已实现**（基础设施自适应 + 模型认知闭环 + 反馈回路闭环）；机器学习化未实现（远期登记）。
2. **认知增益测量口径**：已落地 = 语言建模损失（perplexity 代理）——真实推理 loss（cross-entropy）——dominant = 最低 loss 专家；世代数值比较未启用（laya 非数值 generation——保守标记不自动废弃）。
3. **驱动版本变化感知的探测手段**：已用注册表（winreg）实现（WMI 对照实测一致）；但"驱动契约匹配"无直接 API——以崩溃反馈（P510 看门狗已有）+ 版本 diff 间接推断——诚实标记为启发式。
4. **决策规则为阈值+规则**（确定性、可审计——dominant 最低 loss/版本变化重置/崩溃降级）；机器学习化是远期方向。
5. **不替代现有治理**：P510 看门狗（崩溃兜底）与 P502 调度器（内存限额）继续运行——EvolutionDriver 是它们之上的**主动适配层**。
6. 能力矩阵的深度重探测（PE 依赖完整性等）未集成进看门狗（启动成本权衡）。
7. 闭环的"认知 dominant → 路由源"依赖专家切片装配（未装配的专家会前向失败 → 回退注册序——诚实标注为降级路径）。

---

## 关联

- `docs/validation/P510_自适应设备治理专项.md`（看门狗基础）
- `docs/validation/P510_GPU版本矩阵与根因结论.md`（版本栈实测）
- `docs/validation/P507_多时代迭代加载与世代MoE专项.md`（世代 MoE 基础）
- `configs/systems/adaptive_device.yaml`（看门狗配置）
- `src/common/L4_0_engines/language/era_moe_gate.py`（gate 训练）
