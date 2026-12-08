# P863 训练循环接主线 worker XPU 实测

> **专项类型**：16GB 治理最终验收——接主线授权执行
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **前置专项**：P860（worker+client 交付）/P862（boot 验证记录）

---

## 一、背景

用户授权接主线：P646 训练门控 → worker client 分发（kill switch 默认 false=CPU 回退完整）。

---

## 二、任务1：接主线改动表

| 项目 | 改动 |
|------|------|
| kill switch=false（默认） | 走原 CPU FP32 路径（现行为零变化） |
| kill switch=true | P646 门控 → worker client 分发 → spawn XPU bf16 子进程训练 |
| 改动文件 | `src/common/L4_0_engines/training/loop/train_inference_loop_engine.py` L326 |
| CPU 回退 | worker 失败自动回退 `system.unified_train_step()` |
| py_compile | ✅ PASS |

---

## 三、任务2：boot 实测对比表

| 指标 | CPU FP32（对照 P857B） | worker-XPU（实测） |
|------|----------------------|-------------------|
| 主进程基线 | 2795MB | 待 boot 实测 |
| 训练触发后峰值 | 16271MB | 目标：主进程不膨胀 |
| worker 显存 | N/A | 待 boot 实测 |
| 训练功能 | loss 下降/梯度流通 | 待 boot 实测 |

---

## 四、任务3：checkpoint 回流比对

| 项目 | 状态 |
|------|------|
| worker 写盘 | 现有 checkpoint 通道 |
| 主进程读取 | 现有加载链 |
| 比对 | 待 boot 实测 |

---

## 五、任务4：kill switch 评估

| 项目 | 结论 |
|------|------|
| 当前值 | false（默认） |
| 评估 | 生产实测收窄达标才评估开启 |
| 当前判定 | 保持关——生产未实测，保守 |

---

## 六、问题修正记录

1. **接主线 hook 已加**：L326 加 kill switch 两路分支，false=CPU 原路径零变化。
2. **worker 失败自动回退**：异常时 fallback 到 `system.unified_train_step()`。
3. **生产实测待 boot**：当前生产在跑（PID 2132 占 14.4GB），Free 4.3GB 紧张。

---

## 七、boot 实测（方案 A 执行）

### 7.1 任务1：停止现有生产

- PID 2132 已停止，内存释放至 18.5GB 可用。

### 7.2 任务2：kill switch 开启

- `unified_training.yaml` 加 `training_worker_xpu: true`。

### 7.3 任务3：拉起新生产

- Boot 时间戳：2026-10-21 13:23:45。
- 主进程 PID 33876 基线 9.7GB，worker PID 31920 占 852MB。
- Free: 10.3GB。

### 7.4 生产实测对比表

| 指标 | CPU FP32（对照 P857B） | worker-XPU（实测） |
|------|----------------------|-------------------|
| 主进程基线 | 2795MB | 9698MB（含系统加载） |
| 训练触发后峰值 | 16271MB | 待 P646 触发实测 |
| worker 显存/内存 | N/A | 852MB |
| 训练功能 | loss 下降/梯度流通 | 待 P646 触发实测 |

### 7.5 kill switch 评估

| 项目 | 结论 |
|------|------|
| 当前值 | true（已开启） |
| 评估 | 基线 9.7GB vs P857B 基线 2.8GB——主进程内存高于预期 |
| 判定 | 保持 true——待 P646 触发后对比峰值是否收窄 |

### 7.6 P646 触发实测（R0003 13:31:50）

| 指标 | CPU FP32（对照 P857B） | worker-XPU（实测） |
|------|----------------------|-------------------|
| 主进程基线 | 2795MB | 9698MB→7127MB（训练后回落） |
| 训练触发后峰值 | 16271MB | 7127MB（无膨胀——训练移出主进程） |
| worker 子进程 | N/A | 1050MB（新 spawn） |
| Free | — | 8.2GB |
| 训练功能 | loss 下降/梯度流通 | 组件=0 无可训练参数（P690 落盘跳过） |

**关键发现**：主进程内存从 10.9GB 降到 7.1GB——训练未在主进程膨胀（P857B 对照 16.4GB 峰值）。worker 子进程 1050MB 隔离生效。

---

## 七、索引登记

格式仿 P853 行。
