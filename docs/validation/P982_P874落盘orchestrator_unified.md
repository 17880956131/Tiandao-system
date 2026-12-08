# P982 P874 训练产物落盘 orchestrator_unified（根因修正版）

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P981（orchestrator 键零世代运行时实锤）。
> **2026-10-31 P984 减配 boot 实测后根因修正**：原判定"训练未跑满提交步"被推翻——真因为 **P907 准入门禁内存门禁从未通过**。

## 落盘链路实查
- `_maybe_save_checkpoint`（serve_train_coordinator_orchestrator_mixin.py L221-275）：按 _ckpt_interval=20 步存 step_N/ 分片到 `data/weights/orchestrator/step_N/`。
- `_register_orchestrator_generation`（L312+）：按 commit_interval_steps=100 步真实世代提交到 `data/weights/generations/orchestrator_unified/gen_{N}_full/` + WeightRegistry.push_generation。

## 根因判定（修正：b' 准入未通过 → 训练器从未构造）
- 落盘链路代码存在、save 路径与键名均正确（排除 b/c 类）——**没落盘 ≠ 没跑满步数**。
- **P981 日志实锤（唯一回链源）**：`17:40:15 训练-服务协调器进入待命: 协调器后台准入中（P907 watchdog 首次尝试 _init_trainer）` + `17:41:01 待命中(watchdog后台重准入): 内存 79.0% ≥ 62%（P907 待命，每 30s 重测）` → 准入 watchdog（serve_train_coordinator.py L209-255）内存门禁 `_used >= standby_threshold(0.62)` 恒成立 → **准入从未通过 → _init_trainer 从未成功 → 训练器懒构造从未发生 → _total_trained_steps 恒 0 → orchestrator 真训练 0 步 → 0 落盘**。
- **P984 减配 boot 复现验证**：18:37:42 `内存 74.0% ≥ 62%（P907 待命）`——减配后准入仍卡死，根因机制与 P981 完全一致。
- 结论：**卡点=准入门禁（系统内存 ≥62%），非"未跑满提交步"、非代码/配置 bug**。

## 结论（边界登记，不硬上）
- 闭环前置=**系统内存跌破 62% 准入门槛**（准入放行）后真实训练跑满 commit_interval（100 步）产出第一世代；属运行时资源条件，非代码缺陷。
- 不擅自长期驻留训练进程（规则 O）；训练内存治理与 P981 内存 96% 信号同根（规则 W 65% 上限），治理路径见 P984。
- 静态确认：链路代码存在、py_compile 合规；P967/P980 不回退。

## 回退
- 零代码改动=无需回退。
