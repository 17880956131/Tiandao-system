# P269 推理路径 Flush 落盘与间隔调度隐式 Bug 修复专项文档

| 项 | 内容 |
|---|---|
| 编号 | P269 |
| 类型 | 推理路径 writeback flush + 核心调度 bug 修复（P263 间隔语义真正生效） |
| 关联 | P263（统一间隔表）、P266（在线压缩）、P268（长时程压测）、P155（训练推理循环引擎）、P145 |
| 触发 | 用户指令：「继续」→ 执行 P263 文档"七、下一步方向"第 3 条：推理路径 flush 落盘 |
| 目标 | ① 推理步末按 writeback 间隔 flush（防长时推理期 fast weight pending 积累、Parameter 长期滞后） ② 验证过程中发现并修复 interval_due 隐式 bug（间隔语义从未在 joint 路径生效） |

---

## 一、实现

### 1.1 推理路径 flush（P263 下一步方向第 3 条）

- `training_engine.py` 新增 `_flush_writeback_all()`：遍历注册组件调 `flush_fast_weights()`（TTT fast weight pending → Parameter 慢速落盘）；`on_step_end`（训练步末）与 `infer_and_collect`（推理步末）**共用**，禁重复实现；
- `infer_and_collect` 尾部（infer_count 递增后）：`if self.interval_due("writeback", infer_count): self._flush_writeback_all()`——推理路径按统一间隔表 writeback=3 落盘，返回 `writeback_flushed` 标记。

### 1.2 interval_due 隐式 bug 修复（核心发现）

**根因**：`WholeBrainTrainingEngine.__init__` 不调用 `load_config()`，`whole_brain_train.py` 亦未调用——`self._intervals` 从未初始化；`interval_due` 的 `except → True` 使属性缺失时**所有慢速机制每步触发**。

**影响（重要更正）**：
- P266/P268 中"压缩每 20 步触发"的描述**不准确**——实际为**每步触发**（P268 80 步压缩 79 次；对比无压缩 30 步 68s vs 有压缩 113s 的 45s 开销吻合 29 次压缩）；
- P266"压缩不破坏训练"与 P268"长时程收敛"**结论仍然成立**（每步压缩都收敛，稳定性结论反而更强），但间隔语义从未生效；
- P263 间隔表（fast_step/consolidate/writeback/compression/...）在 joint 路径**首次真正生效**。

**修复（3 处）**：
1. 类常量 `_INTERVAL_DEFAULTS`（fast_step=1/consolidate=5/writeback=3/compression=20/governance=20/checkpoint=50/grad_diag=50）；
2. `__init__` 即 `self._intervals = dict(self._INTERVAL_DEFAULTS)`（不依赖 load_config）；`load_config` 以默认表为基底、yaml 覆盖同名键；
3. `interval_due` 异常时**保守返回 False**（防配置异常时慢速机制每步抖动）；`whole_brain_train.py` 构造后调 `engine.load_config()`。

---

## 二、验证

### 2.1 间隔表生效（修复后）

| 检查 | 结果 |
|---|---|
| 无 load_config 的引擎 | intervals=默认表；writeback@3/6=True、compression@20/40=True、@19=False |
| 有 load_config 的引擎 | 同值（yaml 覆盖同名键，值一致） |
| joint 25 步任务（compression_enabled=true） | `[P266] 压缩日志仅 1 次`（gs=20 触发；修复前应 24 次）；收敛=True（20.11→14.94） |

### 2.2 推理路径 flush 调度（infer ×7，writeback=3）

| infer_count | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| writeback_flushed | False | False | **True** | False | False | **True** | False |

- flush 精确触发于 infer_count=3、6（writeback=3 的倍数）——推理路径间隔落盘语义正确；
- 训练路径行为不变（on_step_end 复用同一 `_flush_writeback_all`）。

### 2.3 架构审计
`scripts/architecture_audit.py` exit=0、CRITICAL=0。

---

## 三、影响面

| 文件 | 变更 | 影响 |
|---|---|---|
| `src/.../whole_brain/training_engine.py` | +_INTERVAL_DEFAULTS、__init__ 初始化 _intervals、interval_due 保守失败、+_flush_writeback_all、infer_and_collect 接入 flush | 间隔语义真正生效；推理路径 flush 落盘 |
| `scripts/whole_brain_train.py` | 构造后调 engine.load_config() | unified_training.yaml 配置驱动生效 |
| `configs/train_tasks/whole_brain_interval_check.yaml` | 验证任务（completed 回填） | 可复现 |

- **性能收益**：修复后压缩/治理等慢速机制从每步触发恢复为按间隔触发（P268 80 步中约 60s 的每步压缩开销可省）；
- P266/P268 结论修正已记录（见上文"影响"），文档后续可补勘误。

---

## 四、结论

1. **推理路径 flush 落地**：推理步末按统一间隔表 writeback=3 触发 fast weight 落盘（验证 [3,6] 精确触发）——长时推理 Parameter 不再滞后；
2. **核心调度 bug 修复**：P263 间隔表在 joint 路径首次真正生效（压缩从每步恢复为 20 步间隔，25 步任务仅 1 次触发直证）；
3. P263 下一步方向第 3 条完成；剩余：间隔自适应与 SIOF 联动、世代粒度对齐。

---

## 五、收尾清单

- [x] _flush_writeback_all 公共方法（训练/推理共用）
- [x] infer_and_collect 推理路径 flush 接入
- [x] interval_due 隐式 bug 修复（类常量 + __init__ 初始化 + 保守失败）
- [x] whole_brain_train 调 load_config
- [x] 推理 flush 调度验证（[3,6]）
- [x] joint 25 步压缩仅 1 次触发验证
- [x] 架构审计 CRITICAL=0
- [x] 临时脚本已删
- [x] 本文档入索引

创建时间：2026-09-12
