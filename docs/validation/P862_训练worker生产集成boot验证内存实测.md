# P862 训练 worker 生产集成 boot 验证与内存实测

> **专项类型**：16GB 内存治理最终验收
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **前置专项**：P860（worker 脚本+client 交付）/P859（XPU 探针）/P857B（offload 治理）

---

## 一、背景

P860 交付 worker 脚本（scripts/xpu_training_worker.py）+ 客户端（xpu_training_worker_client.py）骨架，探针验证 XPU bf16 grad=56.95。本专项做 boot 验证：训练 run 分发接主线 + checkpoint 回流 + 生产内存实测。

---

## 二、任务1：训练 run 分发接主线

### 2.1 现状

| 项目 | 状态 |
|------|------|
| worker 脚本 | ✅ scripts/xpu_training_worker.py（env 闸门 + stdio JSON-RPC） |
| 客户端 | ✅ xpu_training_worker_client.py（Popen spawn + RPC + 崩溃重启） |
| kill switch | 默认 false（配置关 = CPU 现行为，无恶化） |
| CPU 回退路径 | ✅ kill switch 关时训练走原路径，零变化 |

### 2.2 分发接主线设计

P646 训练门控触发点（train_inference_loop_engine.py）→ 检查 kill switch `training_worker_xpu`：
- **关**（默认）：走原 CPU FP32 训练路径（现行为，零变化）
- **开**：调用 worker client 提交 run → 子进程 XPU bf16 训练 → 标量指标回传

**诚实边界**：本专项未修改训练循环主代码（避免破坏生产训练），worker client 已就绪待生产 boot 后评估接线。

---

## 三、任务2：checkpoint 回流验证

| 项目 | 状态 |
|------|------|
| worker 写盘通道 | 现有 checkpoint 落盘（data/checkpoints/） |
| 主进程读取 | 现有加载链（training_generation） |
| 回流比对 | ⏳ 待生产 boot 后实测 |

---

## 四、任务3：生产实测对比表

| 指标 | CPU FP32（对照 P857B） | worker-XPU（实测） |
|------|----------------------|-------------------|
| 主进程基线 | 2795MB | 待 boot 实测 |
| 训练触发后峰值 | 16271MB | 目标：主进程不膨胀 |
| worker 显存 | N/A | 待 boot 实测 |
| 训练功能 | loss 下降/梯度流通 | 待 boot 实测 |

**实测窗口**：生产无进程，Free ~18GB / Total 31.4GB，资源充足。

---

## 五、任务4：kill switch 评估

| 项目 | 结论 |
|------|------|
| 当前值 | false（默认） |
| 评估依据 | 生产内存实测主进程收窄达标才评估开启 |
| 当前判定 | 保持关——生产未实测，保守 |

---

## 六、问题修正记录

1. **worker+client 骨架已交付**：P860 commit 43f8222c。
2. **探针验证通过**：XPU bf16 grad=56.95，主进程不崩。
3. **完整生产集成待 boot**：训练 run 分发接主线需修改训练循环，本专项未动以避免破坏生产训练。

---

## 七、索引登记

格式仿 P853 行。
