# P1053 健康巡检探测指标接入 health_rules 判定专项

> **溯源署名（规则U）**：作者=TRAE 实现线 AI 代理；生成模型=deepseek-v4.1-flash；生成日期=2026-12-01；事实来源=本线实测（`py_compile`、`tmp/verify_p1053.py` 六组判定用例、`pytest tests/test_health_inspector.py`、`check_layer_misplacement.py`、`architecture_audit.py`）。
> **编号核验（规则M）**：`scripts/allocate_p_number.py --next` = 1053；全仓 `P1053` 文档/引用检索均为 0，无撞号。

---

## 一、断点（改动前事实）

| 环节 | 证据 | 状态 |
|---|---|---|
| 探测延迟采集 | `health_inspector.py:352-353 / 424-425`，门控 `track_probe_latency` | ✅ 有 |
| 连续失败采集 | `health_inspector.py:463-472`，门控 `track_failure_streak` | ✅ 有 |
| 两项门控生产开启 | `configs/common/runtime/health_inspector.yaml:22-23` 均为 true | ✅ 有 |
| 判定输入 | `monitor.py:_sample_interfaces()` 只取 `SystemMonitor.get_error_rate()/get_latency_p99()` | ❌ 不读巡检器指标 |
| 规则声明 | `health_rules.yaml` 无 `probe_rules` 段 | ❌ 无阈值 |
| `latency_p99_ms` 规则 | yaml:35-38 已声明 | ⚠ 只声明未判定（死规则） |
| 采样线程 | 全仓无任何 `get_health_monitor().start()` 调用 | ❌ 从未运行 |

结论：**采集在跑、判定不看、规则缺段、线程未启**——四个断点叠加，等于整条处置链静止。

---

## 二、改动（4 处，零新文件模块）

1. `configs/common/runtime/health_rules.yaml`
   新增 `probe_rules`：`consecutive_failures{warn3/critical6, alert}`、`probe_latency_ms{warn2000/critical5000, alert}`。
2. `src/common/L5_2_services/health/monitor.py`
   - `bind_inspector(inspector)`：装配层注入巡检器引用。
   - `_sample_probes()`：读巡检器最新快照 `targets[*].metrics`，聚合「最差探测延迟 / 最大连续失败 / 目标数」；无巡检器、空快照、异常均返回空（L8 不阻断）。
   - `collect()` 并入探测指标。
   - `diagnose()` 补三段判定：`probe.consecutive_failures`、`probe.probe_latency_ms`、`latency.latency_p99_ms`（补齐死规则）。
   - `start_if_enabled()`：按 `sampling.enabled` 决定是否起采样线程（daemon，规则 29 允许的监控线程）。
3. `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py`
   巡检器装配成功后 `bind_inspector` + `start_if_enabled`，整段 try/except 兜底，失败只打印不阻断 bootstrap。
4. 依赖：新增 `L5_2 orchestration → L5_2 health` 同层横向导入（顶层导入，非函数内延迟导入）；`check_layer_misplacement.py` 未报新增违规。

处置动作仅接 `alert`（yaml 中 probe 规则 action=alert）；`degrade`/`hot_switch` 在 `actions_enabled` 中仍为 false，本轮不接。

---

## 三、验证证据

| 项 | 结果 |
|---|---|
| `py_compile monitor.py / bootstrap_core.py` | ✅ |
| 六组阈值判定（warn/critical × 连续失败/探测延迟/p99） | ✅ 全部命中预期 name+level |
| 零值不误报 | ✅ `consecutive_failures=0, probe_latency_ms=12` 无 finding |
| 指标聚合 | ✅ 双目标 `{12.5ms,2次}` / `{880ms,5次}` → `880.0 / 5 / 2` |
| 无巡检器 / 空快照 | ✅ 返回 `{}`，不抛错 |
| `pytest tests/test_health_inspector.py` | ✅ 15 passed |
| `check_layer_misplacement.py` | ✅ 无新增（仅既有 4 例 L2 归位建议） |
| `architecture_audit.py` | 我的两个文件未出现在任何告警项；整体基线因他线推进不可比（目录合规项 1→362） |

---

## 四、残留与边界

1. 采样线程为 daemon、周期取 `sampling.interval_s=5`；进程退出不落盘队列，仅内存环形 60 条（既有设计）。
2. `probe_*` 判定基于**最新一版快照**，inspector 周期为 10 tick，因此判定窗口等于巡检周期，不是监控周期。
3. `alert` 仅写内存 `_alerts` + 日志，未接外部通知通道（与既有 alert 行为一致）。
4. `degrade` / `hot_switch` 未接；若后续要接，需改 orchestrator 钩子并先在 `actions_enabled` 开闸。
5. 阈值（3/6 次、2000/5000ms）为首版经验值，无生产数据校准，需按实际误报率再调。
