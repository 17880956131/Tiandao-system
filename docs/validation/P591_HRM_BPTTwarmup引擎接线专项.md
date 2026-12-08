# P591 HRM BPTT warmup 引擎接线专项

> 编号 P591（任务书预分配）。承接 P589：warmup 组件 API 已就绪但无活动训练路径注入点。
> 真源规则：`PROJECT_RULES.md`；P145 禁止独立模块/训练器/验证脚本；P363 配置化优先；
> P373 组件接口；P168 Mixin 扩展。验证脚本在 `tmp/`（`tmp/p591_wire_verify.py`）。

---

## 一、做了什么

P589 交付了 `RecurrentTransformerWrapper` 的 BPTT warmup ramp 组件 API
（`set_global_step(step)` / `_compute_bptt_retained_depth` / forward 边界 `detach()`），
但留下两个缺口：① wrapper 在活动 WholeBrainTrainingEngine 路径中无实例化点；
② `set_global_step()` 无调用方，warmup 没进活动训练路径。

本专项选择**不侵入核心 trainer 的事件钩子**方式接线（任务书指定优先）：

**接线点：`src/common/L3_0_base/unified/training/loop.py`（UnifiedTrainingLoop）**

1. `wire_model(model)` 时一次性扫描模型树，用鸭子类型收集所有实现
   `set_global_step(step: int)` 的子模块，缓存到 `self._global_step_setters`
   （新增 `_discover_global_step_setters()` 静态方法）。
2. `step()` 在 `self._model.train()` 之后、forward（`_step_fp32/_step_amp → compute_loss`）
   之前，遍历缓存的 setter 注入当前 `self._step`。
3. **普通模型无 `set_global_step` → 缓存为空列表，每步空循环，零开销、零行为变化。**
   这是关键：该钩子对所有既有训练路径（VocabTrainer / EnsembleTrainingMixin / KnowledgeDistiller
   等 UnifiedTrainingLoop 子类）完全透明。

**为什么这是干净的接线：**
- warmup 的"截断反传深度"逻辑本就在 `wrapper.forward()` 里（P589 已实现 detach）；
  引擎唯一缺的就是"每步告诉 wrapper 现在第几步"。本钩子补上这一注入。
- 未来任何 recurrent/递归包装器只要实现 `set_global_step`，即被本钩子自动注入，
  无需再改引擎——这是通用扩展点，不是为 warmup 硬编码。
- 未触碰 3 个受保护 trainer.py（snn/learning、transformer/main/lm、multi/orchestrator）。
- 文件行数仍远低于 500 行（P168 无需拆分）。

**配置开关（P363）：** `configs/model/transformer/recurrent_bptt_warmup.yaml`
P589 已提供 `enabled: false` 默认开关，本专项不改该文件（默认 disabled 保零破坏）。

**quick_reference.yaml：** 新增 `unified_training_loop_global_step_hook` 条目
（`training.engine` 域），登记此接线点与消费方（RecurrentTransformerWrapper warmup）。

---

## 二、验证方式

环境 `TIANDAO_NO_GPU=1`，text-only 短步，避免多模态 pipeline DLL 崩溃。
脚本 `tmp/p591_wire_verify.py`（mock 线性文本 base model 包进 RecurrentTransformerWrapper，
经 UnifiedTrainingLoop 真实 `step()` 训练）。

- **V1 引擎接线真实生效**：enabled（start=1, increment=15, max=4, num_loops=4），
  经 `loop.step()` 跑 60 步；断言 ① `wire_model` 发现 setter；② wrapper 内部记录的
  `global_step` 序列严格 == 0..59（证明引擎每步注入）；③ 抽样 retained 深度 ramp；
  ④ loss 带 grad_fn、backward 成功、无 NaN、loss 曲线记录。
- **V2 零回归**：同种子，wrapper(bptt=None) vs wrapper(bptt={enabled:false}) 经同一 loop
  跑 30 步，逐位比 loss 轨迹。
- **V3 普通模型空操作**：无 `set_global_step` 的普通 nn.Module 经 loop 跑，setter 列表为空且正常跑通。
- **V4 py_compile loop.py**。
- **架构审查**：`python scripts/architecture_audit.py`。

---

## 三、结果

**V1 引擎接线生效 —— PASS**
- `wire_model` 发现 set_global_step 数量 = 1；
- retained 深度 ramp：观测 `{0:1, 15:2, 30:3, 45:4, 59:4}` == 预期，完全匹配；
- wrapper 收到的 global_step 序列 == 0..59 严格单调连续（引擎确实每步注入）；
- loss 曲线（每 10 步）：`[3.7439, 2.4, 1.1383, -0.1179, -1.4154, -2.8102]`，
  loss[0]=3.743880 → loss[-1]=-4.203410，正常下降、带 grad_fn、backward 全成功、无 NaN。

**V2 零回归 —— PASS**
- no_config loss[0]=0.6951584816 / loss[-1]=-2.8886818886；
- disabled  loss[0]=0.6951584816 / loss[-1]=-2.8886818886；
- 30 步 loss 逐位最大 diff = **0.000000000000**（逐位一致）。
  即：引擎每步调用 set_global_step 对 disabled wrapper 无任何前向影响。

**V3 普通模型空操作 —— PASS**：setter=0，5 步正常跑通。
**V4 py_compile —— PASS**。

**架构审查 —— PASS**：总问题 2078，CRITICAL=0 / ERROR=0 / **WARNING=0** /
INFO=2078（全部既有代码长度基线），训练孤岛=0、注册模块=1890、Python 文件=4883。
WARNING 数与 P589 V1 基线（2078/WARNING=0）一致，零新增 WARNING。

> 提交说明：执行期间并行专项 P590 落地（mixin 路径迁移），曾 `checkout` 冲掉本专项未提交的
> loop.py 改动与 quick_reference 条目。已重打补丁，并用 git plumbing 只把 P591 条目
> （+14 行纯新增）暂存进索引，**未卷入并行的 mixin 路径迁移改动**。

---

## 四、剩余缺口

1. **RecurrentTransformerWrapper 仍无生产实例化点**（P589 结论不变）：本专项交付的是
   **引擎侧通用注入钩子**——一旦未来有真实 HRM recurrent 模型被构造并接进
   UnifiedTrainingLoop，warmup 即自动生效，无需再改引擎。但在那之前，活动 WholeBrainTrainingEngine
   路径中仍不会真正触发 warmup（wrapper 本身在 module_registry 仍标 `deprecated`，历史标记未改）。
2. **显存节省未实测**：`TIANDAO_NO_GPU=1` 环境只能逻辑验证 detach 截断正确，无 16GB Arc 实测显存收益数字。
3. **生产端 wrapper 构造**：当前无人在生产路径用 `bptt_warmup=cfg` 构造 wrapper；
   配置 yaml 已就绪（`configs/model/transformer/recurrent_bptt_warmup.yaml`），待真实 HRM
   recurrent 模型立项时接线。
