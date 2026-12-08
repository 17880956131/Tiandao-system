# P968 P962 方案① learn_orchestrator 9 步装配接入

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；用户授权实施）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P962 方案①装配接入。

## 9 步 bootstrap 清单（实读 core.py L57-75）
| # | 步骤 | 方法 |
|---|---|---|
| 1 | web 引擎 | _bootstrap_web_engine(base) |
| 2 | consciousness | _bootstrap_consciousness(base) |
| 3 | hilbert 桥 | _bootstrap_hilbert_bridge() |
| 4 | integrated consciousness | _bootstrap_integrated_consciousness() |
| 5 | emergence middleware | _bootstrap_emergence_middleware() |
| 6 | 闭环编排 | _bootstrap_closed_loop_orchestrator() |
| 7 | tianshu | _bootstrap_tianshu() |
| 8 | trainer | _bootstrap_trainer(base) |
| 9 | continuous learner | _bootstrap_continuous_learner() |

- 全部 `_bootstrap_*` 内部 try/except fail-soft（单步失败不阻断）。

## 现状
- 薄壳 `get_learn_orchestrator()`（learn_orchestrator.py L27-32）已**惰性触发 bootstrap()**——首次调用即跑 9 步，幂等（_orchestrator 单例）。
- 即：装配入口代码已存在且 fail-soft；缺的是 system_mount 启动期主动调用。

## 边界登记（不硬接）
- 把 `get_learn_orchestrator()` 挂进 system_mount 需精确定位挂载扩展点（避免破坏启动链/P484 进程拓扑）；本项未在未确证挂载点的情况下硬编启动调用。
- bootstrap 已 fail-soft 惰性可触发；主动挂载登记为后续精确定位 system_mount 扩展点后落地。

## 回退锚点
- 本项零代码改动（边界登记）；后续挂载改动=单点接线块，可 revert。
