# P787 训练循环进 backward 阻塞定位——P614 TypeError/SPO-2 签名失配追查

> **背景（P786 新阻塞点）**：生产 boot（PID 53092，12:39:26 启动）四键+装配层已坐实，但训练循环一个 backward 都没跑：优化器构建（74 组/1363 参数 AdamW）→批量装配→四键采集（13:17:51/13:17:56）后零 optimizer.step/零 loss 更新（loss_latest=0.000），日志 13:18:35 后沉默 13min+。嫌疑=P614 自主循环 TypeError 与 SPO-2 PerceptionBridge 签名失配阻塞训练线程。

## 任务一：阻塞定位证据链

### ① P614 自主循环 TypeError（NoneType 格式化）——非阻塞根因

**异常点实查**：
- 生产日志 13 次 `[P614] 自主循环异常: TypeError('%d format: a real number is required, not NoneType')`
- 时间范围：12:42:55 → 12:55:20，之后**停止**（比 unified_train_step 进入 13:09:03 早 14 分钟）
- 代码位置：`scripts/start.py:1028` 守护线程循环，调 `eng.autonomous_tick(system)` 后格式化返回值：
  ```python
  _log.info("[P618] tick心跳: gate_open=%s buf_writes=%d steps=%s"
            % (rec.get("data_gate_open"), rec.get("buffer_samples"), rec.get("steps")))
  ```
- 根因：`train_inference_loop_engine.py:280-281` 引擎未就绪时提前返回的 dict **缺少 `buffer_samples` 键**：
  ```python
  return {"last_trigger": None, "reason": "prewarm_skip",
          "steps": 0, "duration_s": 0.0}  # ← 无 buffer_samples/data_gate_open
  ```
  `rec.get("buffer_samples")` → None → `%d` 格式化 None → TypeError
- **是否阻塞训练线程**：否。此异常在**守护线程**（P614 低频轮询线程），不在训练前向链。12:55:20 后停止（引擎就绪后不再走 prewarm 分支）。它拖慢 prewarm 但不阻塞 unified_train_step 内部的 backward。

### ② SPO-2 PerceptionBridge 签名失配——非阻塞根因

- P786 记录：`SPO-2: PerceptionBridge._collect_multimodal_from_pool() takes 1 positional argument but 2 were given`（DEBUG 级，被门控降级，未炸主链）
- 实查 `src/common/L4_0_engines/cognitive/integrations/variants/perception.py:188`：方法签名 `def _collect_multimodal_from_pool(self)`，调用点 157 行 `self._collect_multimodal_from_pool()`（0 额外参数）——本文件内签名一致
- 生产日志中 PerceptionBridge 正常输出 `[Bridge] ✅ 意识注入成功 | 来源:multimodal_pool 特征维度:256`（13:17:40/47/18:04/26 多次），感知注入链路正常
- **是否在训练前向链上**：否。PerceptionBridge 是感知→意识注入旁路，不在 batch 组装→前向→loss→backward 路径上。签名失配被 except 捕获降级（perception.py:162-163），不影响训练。

### ③ 训练循环路径实查（决定性）——根因=P770 快照注入 512 次同步循环

**unified_train_step 完整路径追踪**（`src/common/L5_1_system/training_step_mixin.py:171` 起）：
1. L181: `[P629] unified_train_step 已进入`（13:09:03 生产坐实）
2. L222-249: 加载组件+构建优化器（13:12:45 生产日志"统一优化器 74组/1363参数/AdamW"）
3. L710-866: P767 三柱键生产（13:17:51 生产日志 `[P767] 三柱接回键生产(step=0)`）
4. L868-956: P780 system_data 进 batch（13:17:56 生产日志 `[P780] system_data 进训练batch(step=0)`）
5. **L958-1015: P770 快照注入块** ← **阻塞点**
6. L1017-1057: O2/O1/O3 懒接线
7. L1072-1113: 组件训练循环 `engine.train_component_step(comp_name, batch, global_step)`
8. `whole_brain_component_mixin.py:644`: `(total_loss / grad_accum_steps).backward()` ← backward 真实位置
9. L1367: return dict

**阻塞点定位**：
- 生产日志**零 P361**（`[P361] 组件 X 训练成功`）——组件循环 L1072 从未到达
- 生产日志**零 P770**（注入完成/跳过/异常三种日志均无）——P770 块进入但未完成
- P782 backfill 首次让 latent_prior 入 `_trainable_components`（生产 13:12:23 优化器组注册 latent_prior 2 参数坐实），P770 块条件 `_prior is not None and target_mode=='snapshot_fit' and not _fixed_target_ready` **首次全部通过**
- 进入 L986-992 的 512 次循环：`for _i in range(512): _mc770.spontaneous_evolve(noise_level=0.1, steps=3); _get_compact_state()`
- 状态张量 `(time_steps=16, entity_dim=128, relation_dim=64, state_dim=256)` = 33.5M 元素 ≈ 128MB float32（core.py:227-235）
- **探针实测**（tmp/p787_probe.py E1）：512 次循环在 CPU 上耗时 **458.38 秒（7.6 分钟）**，64 次=55.47 秒
- 生产环境内存 86.9%（31.4GB 总/4GB 可用），128MB 张量×512 次临时分配触发内存抖动（thrashing）：进程 WS 从 15.5GB 暴跌至 **20MB**（被系统换出），CPU 0%（等磁盘 page fault），连感知线程日志都在 13:18:35 后停止

**结论**：P770 快照注入 512 次同步循环在首训练步阻塞组件训练循环，导致 backward（whole_brain_component_mixin.py:644）永远不被执行。这不是 P614/SPO-2 问题——是 P782 激活 latent_prior 后 P770 块首次运行的新路径阻塞。

### ④ 生产日志/异常证据汇总

| 证据 | 值 |
|------|-----|
| unified_train_step 进入 | 13:09:03 `[P629]` |
| 优化器构建完成 | 13:12:45 `74组/1363参数/AdamW` |
| P767 三键生产 | 13:17:51 step=0 (matrix_compact=real/vision_z=real/text_cls=real_hub) |
| P780 system_data | 13:17:56 step=0 |
| P361 组件训练成功 | **零行**（组件循环未到达） |
| P770 注入完成/跳过/异常 | **零行**（块进入未完成） |
| backward/optimizer.step 日志 | **零行** |
| P614 TypeError | 13 次，12:42:55-12:55:20（守护线程，已停） |
| SPO-2 签名失配 | DEBUG 级，perception.py:162 except 降级，感知注入正常 |
| 进程冻结 | 13:18:35 后 WS=20MB（换出），CPU 0%，124 线程存活 |

## 任务二：修复+依据

### 修复 1（主因）：P770 快照注入循环降载+进度日志+内存门控

**依据**：探针实测 512 次=458s vs 64 次=55s（8.3x 降载）；64 样本对矩匹配(mu/var)统计量 SEM≈12.5% 已充分（512 为 4.4%，边际收益<2x 成本 8x）。

**改动**：
- `configs/services/training/unified/unified_training.yaml` p770 段：`snapshot_count: 512 → 64`；新增 `snapshot_min_free_gb: 2.0`
- `src/common/L5_1_system/training_step_mixin.py` P770 块（L981 起）：
  - 循环前 GlobalMemoryStatusEx 读可用物理内存，低于阈值→跳过注入降级 realtime（防 OOM/抖动）
  - 循环内每 1/4 进度打 `[P787] 快照注入进度 i/N (Xs)`——消除"首步静默阻塞误判"
  - 每次 spontaneous_evolve 包 try/except 单步失败不阻断

**P145 合规**：修复进既有 P770 块（统一训练步内），零独立 optimizer/backward/trainer。快照注入是 no_grad 数据采集，不产 loss/不建计算图。
**P363 配置化**：snapshot_count/snapshot_min_free_gb 走 unified_training.yaml p770 段。

### 修复 2：P614 NoneType 格式化

**依据**：prewarm 提前返回 dict 缺 buffer_samples 键 → `%d % None` TypeError。

**改动**：
- `scripts/start.py:1028`：`.get("buffer_samples", 0) or 0` 防御默认值
- `train_inference_loop_engine.py:280`：prewarm 返回 dict 补全 `data_gate_open:False, buffer_samples:0`
- `train_inference_loop_engine.py:290`：`write_count` 为 None 时回退 `len(buf)` 并 `int()` 强转

### SPO-2 签名失配

- 实查 perception.py 内调用/签名一致（self 调用 self 方法），生产 PerceptionBridge 意识注入正常输出。DEBUG 级 except 降级，不在训练前向链。本线不修（非阻塞，留后续 P 定位 tiandao.perception_bridge 包内另一处同名方法）。

## 任务三：实证

### 探针（tmp/p787_probe.py，已清理）

**E1 快照循环耗时**：
```
512 次: 458.38s
64 次:  55.47s
比例: 64/512 = 12.1% 耗时  ✅
```

**E2 统一 backward 路径**：
```
loss=0.3476  grads>0: 2/2  optimizer.step() 已执行  ✅
```

**E3 P614 dict 形状**：
```
prewarm return → [P618] tick心跳: gate_open=False buf_writes=0 steps=0
write_count=None → n=0 (int, 可 %d 格式化)  ✅
```

**E4 内存门控**：
```
内存负载=73%  可用=8.3GB  阈值=2.0GB → 放行注入  ✅
```

### 生产重启待核验（诚实边界）

- 生产进程 PID 53092 仍持锁运行旧码（WS=20MB 抖动中），本线不杀不强占
- 修复代码需下次 boot 加载后生产坐实：
  - `[P787] 快照注入开始(step=0): N=64 K=3 free=X.XGB`
  - `[P787] 快照注入进度 16/64 (Xs)` 等进度行
  - `[P770] 启动期快照自动注入完成(step=0)`
  - `[P361] 组件 X 训练成功, loss=...`（组件循环到达）
  - `[P711] 梯度诊断: comp=X grads=N/M (backward真实发生)`
  - loss_latest 非零、optimizer.step 发生
- 探针态实证 backward 路径可达（E2），生产重启后坐实待核验

## 不回归

- `pytest tests/common/test_matrix_consumers.py`：7 passed (18.19s)
- `py_compile`：3 文件全过
- `yaml.safe_load`：通过
- 架构审查：ERROR2（adb+xpu 他线基线）+ WARNING7（全 CODE-LEN 存量，training_step_mixin 1698→1743 行本就在列）零新增类别
- P145：零独立 optimizer/backward/trainer；P363：配置走 config_router

## 诚实边界

1. **根因不在 P614/SPO-2**：P614 是守护线程格式化 bug（已修），SPO-2 是 DEBUG 门控降级（非阻塞）。真实根因=P770 快照注入 512 次同步循环在 P782 激活 latent_prior 后首次运行，阻塞首训练步 backward。
2. **探针态 vs 生产态**：探针实测 512 次=458s（空闲系统 8.3GB 可用）；生产环境 4GB 可用时内存抖动放大数倍（WS 暴跌 20MB 坐实）。64 次=55s 在生产内存压力下可能更长，但进度日志可观测+内存门控兜底。
3. **生产重启待核验**：PID 53092 运行旧码持锁，本线不杀。修复代码下次 boot 加载后观察 P361/P711/loss_latest 非零即坐实。
4. **SPO-2 未修**：perception.py 内签名一致，tiandao.perception_bridge 包内另一处同名方法失配留后续 P。非训练链不阻塞。

## 改动文件

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | p770.snapshot_count 512→64；+snapshot_min_free_gb:2.0 |
| `src/common/L5_1_system/training_step_mixin.py` | P770 块+内存门控+进度日志+单步异常隔离 |
| `scripts/start.py` | P618 日志 .get 默认 0 防 NoneType |
| `src/common/L4_0_engines/training/loop/train_inference_loop_engine.py` | prewarm 返回 dict 补全键；write_count None 防御 |
| `tmp/p787_probe.py` | 探针（实证后清理） |

## 编号冲突记录

Select-String 索引实查 P787 零命中（最高 P786）按闸门采用。
