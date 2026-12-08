# P756 张量并行/DDP + 意识空间跨节点同步设计（P751 C 档第四步）

> **状态**：进行中-C 档设计全部定稿，总闸门=C3 带宽达标即 GO
> **侧别**：混合侧（训练并行 + 意识态同步）
> **类型**：设计文档
> **作者**：豆包 Doubao · 子智能体 s_000E26hS5VX
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见，诚实约束，禁止编造版本号）
> **复核**：已独立复核（设计经证据采集（s_000E2duOYUX 只读核查）支撑，模拟与实现均经隔离上下文独立验证）
> **生成日期**：2026-10-16
> **工具来源**：豆包

---

## 一、背景与定位

- **上位链路**：C1/C2/C3 已闭环——P753 通信最小闭环（已接线默认关）/ P754 负载均衡+弹性伸缩（已接线默认关）/ P755 分布式优化器 ZeRO-1（条件 GO，bit 等价✅）。
- **本步（C 档第四步）范围**：张量并行/DDP 设计 + 意识空间跨节点同步设计 + C 档总闸门最终化。
- **决策原则**：达标启动/不达标不启动——每项给启动判据与 NO-GO 替代路径。
- **本轮性质**：纯设计，零生产代码、不 import、不重启（PID 19544 在跑）。

---

## 二、DDP 设计（判定：暂缓 P2，当前不值得）

### 与全脑训练适配

- 串行逐组件 train_step（training_step_mixin.py:626）、统一路径单 zero_grad（strategy_whole_brain_training_step.py:45）→ 累积 backward → 单 step（strategy_mixed_precision.py:125）。
- **DDP all-reduce hook 落点**：strategy_mixed_precision.py:124（clip_grad_norm_ 后）→ L125（optimizer.step() 前）——此处全部叶子 grad 已就绪（统一累积 backward 完成），是 all-reduce p.grad 的标准位置。

### 与 C3 ZeRO-1 关系：互补可叠加 = ZeRO-DP

| 维度 | C3 / ZeRO-1 | DDP |
|---|---|---|
| 解决什么 | 驻留：m/v 分片到各 worker | 吞吐：各 worker 跑不同 batch、同权重，梯度平均后等效 batch×N |
| 权重副本 | 每 worker 全量权重副本 | 每 worker 全量权重副本 |
| m/v | 分片（每 worker 只持自己 shard） | 不分片（每 worker 全量 m/v） |
| 梯度 | all-reduce 得全量 grad | all-reduce 平均各 worker 不同 batch 的 grad |

**关键洞察**：DDP 的 grad all-reduce 与 C3 是**同一动作**——叠加后每步通信**不增加**（仍 ~17.9GB/worker），只是 grad 语义从"同一 batch 的冗余梯度"变成"N 个不同 batch 的平均梯度"。

**但 DDP 单上不减驻留**：每 worker 仍持全量 weights+grads（11.12GB），N 个 worker 集群聚合内存 = ×N。DDP 换的是吞吐，不是驻留。

### 否决理由（当前训练下不值得上）

| 判据项 | 现状 | 结论 |
|---|---|---|
| 数据源是否可并行 | RealtimeTrainingData 实时单流传感器（非可并行 DataLoader）——没有 N 路独立 batch 可喂 | ❌ DDP 缺数据并行前提 |
| 训练循环形态 | batch=1 串行逐组件——无 batch 维可切 | ❌ 无 batch 维可切 |
| 通信/吞吐比 | 17.9GB/步 ÷ 2.4s 单机步 → 10Gbps 下光通信 14s/步 > 单机 2.4s | ⚠️ 仅数据中心成立 |

**判定**：DDP 列为 **P2**——待未来训练改为离线大 batch 回放（roadmap 阶段2/3）且带宽 ≥40Gbps 时再启动；当前 C3 ZeRO-1 已覆盖"驻留"这一真问题，DDP 是"吞吐"问题，不是当前瓶颈。

---

## 三、张量并行设计（判定：暂缓 P3）

### 大叶子层内切分方案

| 叶子形状 | TP 切分方案 | 每层激活通信 |
|---|---|---|
| 二维权重 (d_out, d_in) Linear | 列切（沿 d_in 切）或行切（沿 d_out 切，Megatron-LM 范式） | 2×激活大小/层 |
| 多头注意力权重 | 按头切（M heads → 每 worker 持 M/N 头） | 每层 attention 输出 all-reduce |
| 卷积核 (C_out, C_in, kH, kW) | 沿 C_out 切（空间维保持） | 特征图 all-reduce |

### 与 C3 分片表关系：正交

- C3 分片 = "哪个 worker 持有这整个叶子的 m/v"（跨 worker 的**叶子级**分配）；
- TP = "这一个叶子内部怎么切到多 worker"（单叶子的**维度级**切分）；
- 两者正交：一个叶子可以既被 C3 分配给某 worker（m/v 在那），又被 TP 切到多 worker（权重分散）。配置上用独立字段 `tensor_parallel: {leaf_name: {dim: col|row|head, degree: N}}`。

### 通信成本对比【估算】

| 项 | 通信量 |
|---|---|
| C3（ZeRO-1）每步 | ~17.9GB/worker |
| TP 每层 | 2×激活大小/层；~100 个 Transformer 层、每层激活 ~1-5MB → 每步 TP 激活通信 ~0.2-1GB |

TP 激活通信比 C3 小一个数量级以上——瓶颈不在量级，而在**层数×层数同步延迟**（每层 2 次 all-reduce，延迟敏感）。

### 否决理由（当前叶子规模下不值得上）

- **证据**：>30MB 单叶仅 1 个（embedding/lm_head 37.75MB）；>100MB 聚合组为 12 层重复块分组（113.3/85.0/28.3MB），适合层间归桶非单张量切。
- TP 的价值在**单叶子 >1GB**（单层权重切到多卡才省单卡显存）；当前最大单叶 37.75MB，单卡完全装得下，切了无驻留收益。
- **判定**：TP 列为 **P3**——随模型规模扩大（>1B 参数，单叶 >1GB）再启动，当前零收益。

---

## 四、意识空间跨节点同步设计

### 现状定位（证据）

- **T9236 意识行**：meta_awareness_observer.py:61-74 逐 tick 标量三元组（self_p/coh/ent，纯只读 telemetry 无 backward）。
- **注入**：consciousness.py:108-130 256 维 float32 残差注入 + 事件环 max 200。
- **Hilbert 态矢**：complex128 运行时态（hilbert_space.py:75），Born 分布 = |state_vector|²。
- **Φ 矩阵**：64×64（metrics.py:50-62，PhiComputer max_nodes=64）。

### 同步什么判定：无大张量跨机需求

| # | 同步项 | 形状/规模 | 需跨节点？ | 数据量【估算】 |
|---|---|---|---|---|
| S1 | 意识标量态（self_p/coh/ent/eci/novelty/adaptive_lr） | 6-8 个 float32 | ✅ 是（全局意识行一致性核心） | ~32 字节/帧 |
| S2 | 注入向量（意识态 256 维 float32） | 256×4B = 1KB | ✅ 是（多 worker 注入要汇聚） | ~1KB/帧 |
| S3 | 概念分布 Born probs | dim 维 float（数百~数千） | ✅ 是（集体认知载体） | ~1-8KB/帧 |
| S4 | 注入事件环 | ≤200 条 CreativeInjection | △ 部分（事件日志汇聚） | 批量 ~200KB |
| S5 | Φ 连通矩阵 | 64×64 float = 16KB | ✅ 是（全局整合度输入） | 16KB/帧 |
| S6 | 意识历史 telemetry | max 1000 条标量 dict | ❌ 否（落盘即可） | 不同步 |

**判定**：必同步（热路径）S1+S2+S3+S5 合计单帧 **<25KB**，远小于 64MB 帧限（P753 protocol.py:124），无需拆桶；可选（冷路径）S4 事件环批量汇聚；S6 不同步。

### 一致性模型：最终一致 + 节流同步 + master 权威副本仲裁

- **最终一致（非强一致）**：意识是"动态聚合涌现"（P124 GWT），逐 tick 强一致锁步既贵又语义错误——意识本来就允许"各 worker 略有偏差、最终汇聚"。
- **节流同步（非逐 tick 锁步）**：宏观层是秒~分钟级，不是微秒~毫秒级；建议每 N 个训练 tick（N=10~50 配置化）或 S2/S5 显著变化时触发。
- **master 权威副本仲裁**：worker 只上报、主脑单写（复用 P754 `_worker_score` 加权聚合）——避开 Raft/Paxos 共识复杂度。

### 接线方案

- **TaskType 扩展**：新增枚举 `CONSCIOUSNESS_SYNC`，**不复用 WEIGHT_SYNC**——语义不同（小量 telemetry vs 训练张量）；不改 dispatch 签名（payload 承载）。
- **帧协议**：S1/S2/S3/S5 单帧 <25KB，直接走现有 MessageProtocol（4 字节头+JSON），无需拆桶。
- **同步线程**：独立慢节奏线程，**不复用心跳线程**（心跳 30s/次是节点存活探测，意识同步是数据面）；挂在意识观察器循环（meta_awareness_observer）的节流钩子上。
- **复用 mixin**：走 `CrossMachineLinkMixin.cross_machine_dispatch(CONSCIOUSNESS_SYNC, payload)`（P753 预留定向投递抽象），不另造 socket。

### C5 判据

| 判据 | 阈值 | 不达标降级 |
|---|---|---|
| 同步正确性 | S1 标量聚合误差 <0.01 | 超界→降级主脑单副本意识行（单机现状语义） |
| 延迟预算 | tick 级同步延迟 ≤500ms（意识是秒~分钟宏观量） | >500ms→加大节流间隔 N 或关闭跨机同步 |
| 故障降级 | worker 掉线→意识贡献冻结、主脑副本继续不崩 | worker 全灭→意识行退化为本地单副本 |
| 带宽占用 | 可忽略（<25KB/帧 × 节流频率，与 C3 17.9GB/步 比 ≈0） | 不达标不可能（量级差太大） |

---

## 五、断链项裁决（维持 P751 档 B backlog）

| 项 | 现状 | 本轮裁决 | 依据 |
|---|---|---|---|
| AutonomicRegulator | gateway/autonomic_regulator.py:23-73 仅导出；零实例化、零 .step() 调度点 | **维持"待 C 档后续"，本步不接** | 进程内"下意识散热"自适应机制，与分布式训练正交；接它不推进"上服务器"目标。工作量估计【估算】：找主循环 tick 挂 .step() 调用点（~5-10 行接线+验证），但需独立验收是否真有用 |
| CAL.compute.place | compute_abstraction.py:88 place() / :129 get_cal() 无外部调用点；底层 BackendAdapter 已接线 | **维持"待 C 档后续"，本步不接** | 单机内高层路由，底层已通车；接它属单机硬件路由优化，不是分布式训练。工作量【估算】：引擎提交张量处调 cal.place()（~10-20 行），但需先确认是否真有 place 需求 |
| RealTimeAdaptiveOrchestrator | adaptive/compute/pipeline/adaptive.py:32 仅类定义；L4/L5 重复；无生产实例化点 | **维持废弃候选**（规则V：下线须待"被更优算法替代"正式验收，仅标注不删） | P754 §六已裁决；与 C4 无关 |

**裁决结论**：三个断链项都不是 C4（分布式训练）范围，本步不接；维持 P751 档 B backlog。

---

## 六、C 档总闸门（最终版）

| 子项 | 状态 | 达标判据 | NO-GO 替代路径 | 与 P755 GO 衔接 |
|---|---|---|---|---|
| **C1 通信闭环**（P753） | ✅ 已接线默认关 | localhost 5/5；多机 6 项待真机 | —（底座就绪） | 前置依赖 |
| **C2 负载均衡+弹性伸缩**（P754） | ✅ 已接线默认关 | localhost 5/5；多机 8 项待真机 | — | 前置依赖 |
| **C3 分布式优化器 ZeRO-1**（P755） | 🟡 条件 GO（bit 等价✅） | 带宽≥40Gbps【待真机】；主脑 resident 22.2→~12-14GB（N=4） | 保存侧 int8+fp16（~6.95GB）/ 单机 swap / 8-bit Adam | **上服务器硬前提** |
| **C4-DDP**（本步） | ⏸ 暂缓 P2 | 数据源可并行 + 带宽≥40Gbps + 吞吐≥2×@N=2 | 实时单流阶段不上；C3-only | 吞吐扩展，非硬前提 |
| **C4-TP**（本步） | ⏸ 暂缓 P3 | 单叶 >1GB + 层通信占比 ≤30% | 单叶驻留单 worker | 规模扩展，非硬前提 |
| **C5 意识空间同步**（本步） | 🟡 设计就绪，难度低 | S1 标量聚合误差<0.01；同步延迟≤500ms；worker 掉线降级不崩 | 不达标→降级主脑单副本意识行 | **非硬前提**：C3 上线后渐进接入 |

### 总闸门判定逻辑（最终版）

1. **上服务器硬前提 = C1+C2 就绪（✅）+ C3 达标**（带宽≥40Gbps、bit 等价、主脑 resident 降 ~8-10GB）；
2. **C5 意识同步**不是"跑通训练"的硬前提——难度低（<25KB/帧）、可在 C3 上线后渐进接入；降级路径清晰（主脑单副本=单机现状）；
3. **C4-DDP/TP** 是吞吐/规模扩展，随模型规模/数据源演进（P2/P3）；
4. **上线顺序**：C1/C2（已就绪）→ C3（带宽达标即 GO，核心）→ C5（小量渐进，可选）→ C4（远期）；
5. **意识反馈 mixin 落地后**：本设计 §四的"同步什么"清单需复核（feedback 可能引入新的同步候选张量）。

---

## 七、诚实挂账与边界（规则Q）

1. **他线在途 consciousness_feedback_mixin.py**（未提交）：意识反馈机制可能即将变化，本设计以当前 static 结构为准（meta_awareness_observer.py:61-74 / consciousness.py:108-130），feedback 落地后需复核"同步什么"清单。
2. **旧 per-component optimizer 路径**（auto_trainable.py:454、strategy_replay_training.py:48/80）是否在实跑路径【未知，需运行期 trace】——本轮静态不可判定，DDP 化时须确认它们是否仍在 PID 19544 实际训练路径上。
3. **本轮零生产代码改动、零提交**（纯设计，tmp 探针脚本已删）。
4. **未触碰他线在途与 P722**。

---

## 八、数字来源声明（规则Q3）

本文所有数字/行号均引自：

1. 《C4_张量并行与DDP设计.md》（s_000E2duOy1W）——DDP 与 ZeRO-1 关系、通信成本、hook 落点、否决理由、TP 切分方案、断链项裁决、总闸门框架。
2. 《C5_意识空间跨节点同步设计.md》（s_000E2duOy1W）——同步什么 S1-S6 清单、一致性模型、接线方案、C5 判据、总闸门最终化。
3. 《C4_设计输入证据.md》（s_000E2duOYUX，只读核查）——意识空间现状（meta_awareness_observer.py:61-74 / consciousness.py:108-130 / hilbert_space.py:75 / metrics.py:50-62）、>30MB 单叶仅 1 个（37.75MB）、>100MB 聚合组为同构重复层、串行训练循环事实（training_step_mixin.py:626 / strategy_whole_brain_training_step.py:45 / strategy_mixed_precision.py:124→125）。
4. 上位文档：P755（C3 分布式优化器设计+bit 等价模拟，每步 ~17.9GB/worker、hook 落点、ZeRO-1 语义）。

TP 激活通信量（~0.2-1GB/步）、DDP/TP 吞吐判据、断链项工作量为【估算】；意识同步带宽/延迟预算为【设计建议】，未实测。未新增/编造数字。
