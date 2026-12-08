# P993 规律沉淀闭环三角结构：蒸馏执行与 stamped 盖章专项

> **编号**：P993（allocate_p_number.py --next 实查 = 993；统一索引实查 P920-P992 已占用，磁盘 docs/validation/ 双查零占用）
> **作者**：天道系统专项子代理（P993 蒸馏执行链最小接入 + 隔离验证探针 + 节省口径定义，主编整合）
> **生成方式**：AI 生成（用户拍板"继续"，推进 P992 后续项第一项）
> **生成模型**：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> **生成日期**：2026-11-03
> **关联**：P991（schema+三查判据，a05ec619）、P992（生产接线+实测，6c067842）、P916（规则 Y）、P297 §1.2.1（验证阶段隔离）、P392/P818/P911（蒸馏链实查）、P866/P515（内存红线）、规则 X v3.7/v3.8

---

## 〇、本专项推进语义

P992 把规律沉淀推进到生产接线（采集点+状态机+sqlite 持久层），queued_for_stamp 已标注 `registered_pending_distill_path` 待蒸馏链。本专项（P993）打通**最后一环：queued_for_stamp → stamped 真盖章的蒸馏执行链**。

- **生产现状（实查确认）**：patterns.db patterns 表 **0 行**（系统上次实测后未再运行到平稳期，无真实涌现候选）、window_log 2 行留痕。→ 生产无候选，**蒸馏链就绪但无锚可注**是预期状态。
- **本专项交付**：① 蒸馏执行链最小接入（锚注入→P392 式 MSE 对齐→loss 累进，缺口 1-4 最小实施）；② stamped 后"重复计算节省"可测口径定义（活性链⑦"有效"测量点）；③ 验证阶段隔离全链探针（P297：隔离数据走通"排队→对齐→回验→盖章"机制）；④ P993 文档 + 索引登记。
- **禁假落位**：生产无真实候选 → **生产 db 未真盖章**；隔离探针数据全部 `synthetic_demo_verification` 标注，未伪装生产涌现。如实。

验收对照（声明式）：
| 验收项 | 结果 |
|---|---|
| ① 蒸馏链最小接入源码可追溯（文件:行） | ✅ mixin L420-481 + orchestrator L910-922/L1114（见 §二） |
| ② mark_stamped 路径真实执行过（或如实说明） | ✅ 隔离层全链执行（queued→stamped 放行、candidate→stamped 拒绝）；**生产 0 候选未真盖章，如实标注** |
| ③ 有"stamped 后节省"的可测口径定义 | ✅ 节省 = 命中次数 N × 单次重推代价 C（双口径），测量点+表设计建议（见 §四） |
| ④ 无真实候选时如实标"无" | ✅ 生产 patterns 0 行，未盖章如实 |
| ⑤ 禁改清单未变 | ✅ 9 文件 SHA256 前后一致（见 §六） |
| ⑥ 三态标注 | ✅ 见 §七 |

---

## 一、编号闸门

- `allocate_p_number.py --next` 实查返回 **993**。
- 统一索引实查 P920-P992 已占用，993 空闲；磁盘 docs/validation/ 无 P993 文档。

---

## 二、改动表（蒸馏执行链最小接入）

| 文件 | 性质 | 关键位置 | 内容 |
|---|---|---|---|
| `configs/model/pattern_sedimentation.yaml` | 修改（production 段追加 distill 子段） | production 段内 | `distill: enabled=true / anchor_dim=128 / w_anchor=0.1 / anchor_cache_ttl_steps=50 / target_keys=[unified_latent, standard_hidden_states]`（P363 配置化，代码零硬编码） |
| `pattern_sedimentation_mixin.py` | 修改（+53 行 → 438 行，P168 ≤500 达标） | `list_queued_skeletons` L181；`_derive_anchor_vector` L420；`_get_anchors_cached` L433；`_compute_pattern_distill_loss` L444 | 锚提取（骨架确定性 SHA256→归一化向量，诚实标注推断实现）+ TTL 缓存（规则W）+ P392 式 MSE 蒸馏辅助 loss |
| `orchestrator.py` | 修改（第 5 处接线） | **L910-922**（unified_forward 分支后累进蒸馏 loss，全 try/except 自护）；**L1114**（结果 dict 加 `pattern_distill_loss` 观测字段） | 无锚/无目标键/禁用/维度不符 → None 静默零（零开销降级） |

**蒸馏 loss 语义（已查证）**：`MSE(目标表示, anchor.detach()) × w_anchor` 累进 `total_loss`；锚必 detach（P0-2：返回 loss 带 grad_fn、锚不反传）；目标表示按配置 target_keys 顺序取第一个存在的张量（P911 的 `batch["unified_latent"]` / P392 的 `batch["standard_hidden_states"]`）。

**关键诚实发现（已查证）**：`unified_forward` 当前返回键仅 logits/lm_loss/attention/verification——**unified_latent / standard_hidden_states 目标键当前不产出**，故生产侧蒸馏 loss 恒 0。"就绪但无锚、无目标键"是预期状态，**未用合成数据冒充生产已盖章**。后续真实规律涌现并入 queued 后，需让前向链路真实产出目标表示键（登记后续项）。

---

## 三、蒸馏执行链全链验证（验证阶段隔离，P297）

> 独立子任务探针 `tmp/p993_stamp_verify_probe.py` + 隔离目录 `tmp/p993_stamp_verify/mem_rule/p993_synthetic_plateau/`（含隔离 sqlite probe.db，16KB）。全部落在 tmp/，不进生产权重目录。

| 步骤 | 结果（真实运行） |
|---|---|
| ① 构造验证候选 | pattern_id=`mem_rule/p993_synthetic_plateau`，source=`synthetic_demo_verification:P993_isolated_probe`（禁假：非生产涌现，明确标注） |
| ② 三查模拟达标 | repro=3/3、span=3/3 → queued_for_stamp（check_records 4 条留痕） |
| ③ 骨架派生锚 | SHA256→32 维 L2 归一化，norm=1.000000 |
| ④ P392 式 MSE 对齐 | Linear(32,32)×0.1，300 步 Adam：**MAE 0.5031 → 0.0000**、MSE 0.498688 → 0.000000（"规则给锚、权重学形"实证） |
| ⑤ 回验 | 蒸馏 loss 真降 ✓（0.049869→0）；MSE 收敛 ✓；grad_flow 非零 ✓（收敛后极小残留 4.43e-08） |
| ⑥ 盖章语义 | queued_for_stamp→stamped **放行** ✓；candidate→stamped **拒绝** ✓（独立实现，与生产 `mark_stamped` L352 同语义） |
| ⑦ 隔离自证 | 8 个受保护文件 sha256/size 与基线一致；data/ jsonl 97 个未增；探针 write-set 审计 0 越界（全部落 tmp/ 允许集） |
| ⑧ 进程清理 | 无残留（规则W） |

**生产边界（如实）**：生产 patterns 表 0 行 → **生产 db 未真盖章**；盖章机制已用隔离数据验证走通（语义双向正确）。禁止将隔离验证伪装成生产盖章——本专项严格区分。

---

## 四、"stamped 后重复计算节省"可测口径（活性链第⑦层"有效"测量点）

> 独立子任务产出设计文档段 `tmp/P993_stamped_savings_design_section.md`（8.8KB），核心如下。

### 4.1 口径定义

```
节省 = 命中次数 N × 单次重推代价 C
C 双口径：C_wall_ms（时延）/ C_token（token 数），由固定硬件档位标定（建议，未实测）
```

- 固化前：每次遇到同规律场景都要重推（重复计算代价 C/次）。
- 固化后（stamped）：推理路径命中 stamped 候选 → 直接调用固化表示/跳过重推 → 命中打点 hit_count。

### 4.2 测量点设计（登记建议，本轮不实施生产接线）

- 测量点：推理循环入口查询 patterns.db `status='stamped'` 候选（P877 闭环语义），命中打点 hit_count；未命中不计。
- 表设计建议：独立 `pattern_hit_audit` 表（窗口级可回溯，不污染 patterns 主表）或 patterns 表加 savings_metric 列——**仅建议，未 ALTER 生产 db**。
- 三态判定：`measured`（真实命中计数）/ `registered_no_traffic`（盖章但零命中不算有效）/ `no_stamp_no_claim`（无盖章不声称有效）。

### 4.3 探针演示（合成标注）

N=50 场景，hit_count=20 命中 / 30 未命中，计数正确；savings=20×12.34ms=246.80ms（**C=12.34ms 为 toy 常数，非真实标定**）。

---

## 五、缺口 1-4 实施对照（P992 登记 → P993 处置）

| 缺口 | 处置 |
|---|---|
| 1. 无"规律锚→batch"注入接口 | **最小实施**：`_derive_anchor_vector` 骨架确定性派生锚 + `_compute_pattern_distill_loss` 在 train_step loss 累进点注入（无锚降级）。诚实：锚为骨架派生（推断），非真实行为模式向量 |
| 2. distill_trainer 硬编码 Ollama 教师 | **避开**：不走 distill_trainer，走 P392 式 MSE 辅助 loss（最小接入已实施） |
| 3. unified_latent_projector 无外部锚对齐 loss 分量 | **部分实施**：目标键配置化（unified_latent/standard_hidden_states 按存在取）；unified_forward 当前不产出目标键（登记后续项） |
| 4. P818 面向"语言→脑区"非"规律→景观" | **不强行复用**：独立辅助 loss 并列累进，与 P818 扩散 loss 互不干扰 |

---

## 六、禁改清单零触碰自证（已查证）

9 个生产文件 SHA256 与 P992 基线逐一吻合（weight_registry.yaml `BA34F2FE…` / configs/common/routes.yaml `E38C2E35…` / configs/model/routes.yaml `04ABA7C0…` / configs/other/routes.yaml `4356F85A…` / training_generation.yaml `DE4193F3…` / brain_buffer_mixin.py `9670417B…` / fusion_weight.py `A6AB2E81…` / unified_multimodal_encoder.py `E0A476B8…` / cerebellum_predictor_trainable_mixin.py `25D52642…`）。data/ 下 jsonl 未新增未修改（97 个与基线一致）。生产 patterns.db 未被探针创建/写入（patterns 0 行、window_log 2 行为 P992 实测留痕）。

（注：探针首跑期间观察到 3 个 P992 生产文件（yaml/mixin/orchestrator）被并行"蒸馏最小接入"子任务并发改写——本线预期内的并发写入，已重新拍基线吸收并二次核对一致；探针 write-set 审计证明本探针自身未写任何生产文件。）

---

## 七、关系矩阵（正交嵌套）

| 既有机制 | 本线关系 |
|---|---|
| P991 schema/判据/状态机 | **延续**：mark_stamped 语义不变（仅 queued→stamped 合法） |
| P992 生产接线（采集/状态机/持久层） | **延续**：蒸馏 loss 接入点复用 train_step 汇聚处，第 5 处接线 |
| P916 规则 Y（规则给锚、权重学形） | **执行**：锚=骨架派生向量（推断），MSE 对齐演示学形；规则文本未直接当训练数据 |
| P297 验证阶段隔离 | **执行**：全链验证在 tmp/ 隔离目录；生产 db 未盖章未污染 |
| P392/P818/P911 蒸馏链 | **复用**：P392 式 MSE×0.1 模式；目标键对齐 P911/P392 写回键；P818 不强行复用 |
| P866 内存门 + 规则 W | **遵守**：锚 TTL 缓存避免每步查库；探针轻量 CPU；实测前置闸门 |
| P145/P168/P363 | **遵守**：Mixin 扩展（438 行≤500）；配置化 distill 段；无独立模块/训练器/补丁脚本 |

---

## 八、诚实三态标注

- **已查证**：上述全部文件:行、yaml 结构、py_compile/hasattr 六断言（含 register_brain_components 仍 True）/架构审查 14=14 零新增/探针全链数值（MAE 0.5031→0、盖章语义双向、命中计数 20/30）/禁改 9 文件哈希前后一致；unified_forward 无目标表示键的事实。
- **推断**：锚向量为"骨架 SHA256→归一化向量"是推断实现（非真实规律行为模式向量）；w_anchor=0.1 未经真实 loss 标定；C（单次重推代价）未实测（toy 常数 12.34ms 仅为演示）。
- **建议/未做**：① 前向链路产出 unified_latent/standard_hidden_states 目标键（真实规律涌现并入 queued 后，P911 写回键接入）；② 生产测量点接线（推理入口 hit_count 打点 + pattern_hit_audit 表）；③ C 值硬件档位标定；④ 真实候选涌现后走真盖章闭环。

---

## 九、规则 U 署名栏

- 作者：天道系统专项子代理（P993 蒸馏执行链最小接入 + 隔离验证探针 + 节省口径定义，主编整合）
- 生成日期：2026-11-03
- 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
- AI 代理标识：本文档由 AI 子代理生成并主编整合，用户拍板"继续"授权。

---

## 十、未完成项与后续项（如实移交）

1. **生产真盖章闭环**：真实规律涌现（平稳期 ≥3 连续窗口 → queued）后，前向链路产出目标表示键 → 蒸馏 loss 真实非零 → 回验通过 → `mark_stamped()` 真盖章。当前生产 0 候选，未走。
2. **前向链路目标键产出**：unified_latent/standard_hidden_states 的 production 接入（P911/P392 写回键路径实查接入）。
3. **测量点生产接线**：推理入口 hit_count 打点 + pattern_hit_audit 表 + C 值标定。
4. **git 提交**：本线文件随本次交付提交（规则 S：显式路径 add、行级隔离、不 push）。
