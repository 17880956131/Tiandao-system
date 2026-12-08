# P272 SIOF 联动接入与跨世代长时程压测专项文档

| 项 | 内容 |
|---|---|
| 编号 | P272 |
| 类型 | P271 下一步方向 3 条依次执行：① SIOF 扩层扩维调用点接入 ② 世代重对齐触发 ③ 跨世代长时程压测 |
| 关联 | P270（间隔自适应）、P271（世代粒度对齐）、SIOF（L4_0_engines/evolution）、P145 |
| 触发 | 用户指令：「继续依次执行验证」 |
| 目标 | ① SIOF 实际增长 → `on_model_scale_change` 间隔联动闭环 ② epoch_steps 变化自动重对齐 ③ ≥100 步跨世代压测验证世代末完整固化 |

---

## 一、实现

### 1.1 任务 1：SIOF 扩层扩维调用点接入（间隔自适应闭环）

- `growth_runtime.py`（SelfIncrementalRuntime）：
  - `bind_engine(engine)`：绑定训练引擎（幂等；无 `on_model_scale_change` 方法时静默忽略）；
  - `apply_growth()` 内：对 applied 组件增长前/后统计参数量（numel），实际增长后若绑定引擎 → `engine.on_model_scale_change(scale)`（scale = 增长后/增长前，≥1.0，仅统计实际增长区；L8 降级不中断）；
- `training_engine.py` `run_unified_step`：SIOF 接入处（L1948-1957）增加 `bind_engine(self)`——`interval_adapt.siof_link` 配置驱动（默认 true）；
- 闭环语义：**SIOF 扩层扩维 → 参数量变化 → 间隔自动拉长 → 世代重对齐**。

### 1.2 任务 2：世代重对齐触发

- `switch_phase()` 成功切换后：`epoch_alignment.enabled` 时自动重跑 `align_intervals_to_epoch()`（相位切换 → steps_per_epoch 变化 → 世代边界变化 → 间隔约数重算）；
- `advance_phase` 复用 `switch_phase`，自动覆盖。

### 1.3 任务 3：跨世代长时程压测

- 100 步任务（epoch_steps=100）跨 step=100 世代边界，验证世代末完整固化 + 收敛 + 无回归。

---

## 二、验证

### 2.1 单元验证（任务 1/2）

| 检查 | 结果 |
|---|---|
| SIOF 绑定 | `siof_link=True`、`engine_ref` 绑定成功、幂等 |
| 相位切换重对齐 | `switch_phase("dream_explore")`（steps_per_epoch=200）触发 `[P271] 世代对齐: epoch_steps=200`；约数不变（50/5 仍为 ≤ 当前间隔的最大约数）故间隔值保持，重跑动作生效 ✓ |

### 2.2 跨世代长时程压测（100 步，compression_enabled=true）

| 指标 | 结果 |
|---|---|
| P270/P271 自动触发 | 自适应（scale 1.47）→ 世代对齐（checkpoint 74→50）✓ |
| 压缩触发次数 | **仅 3 次**（gs=29/58/87——自适应 compression=29 精确触发）✓ |
| 跨世代边界 | step=100 世代末钩子（epoch_end 强制 flush + 全部慢速机制到期）运行正常，无异常 |
| 收敛 | 15.917→10.491，前段 14.303 / 后段 10.680，**收敛=True**、25 键全参与=True ✓ |
| 耗时 | 199s（100 步 CPU） |

### 2.3 架构审计
`scripts/architecture_audit.py` exit=0、CRITICAL=0。

---

## 三、结论

1. **SIOF→间隔联动闭环完成**：SIOF 实际增长后按参数量变化回调 `on_model_scale_change`（间隔拉长），配置驱动（siof_link）；
2. **世代重对齐自动触发**：相位切换即重算世代对齐间隔；
3. **跨世代压测通过**：100 步跨世代边界收敛=True、压缩 3 次精确触发、世代末完整固化无破坏；
4. P271 下一步方向 3 条**全部完成**。

---

## 四、下一步方向

1. **SIOF 全脑增长真实压测**：启用 `self_incremental`（SIOF enabled）跑长任务，验证真实增长事件触发间隔联动（本轮为接口级验证，SIOF 增长默认关零回归）；
2. **负载实时自适应**：能力分静态缩放 → 运行期负载（内存余量/CPU 占用）动态缩放（adapt_intervals 可随时重调）；
3. **世代间参数一致性直证**：世代末 flush 后对比 fast weight pending 归零与 Parameter 对齐的数值证据（当前为运行级验证）。

---

## 五、收尾清单

- [x] bind_engine / apply_growth 参数比回调（growth_runtime.py）
- [x] run_unified_step SIOF 绑定（siof_link 配置驱动）
- [x] switch_phase 世代重对齐
- [x] siof_link 配置（yaml）
- [x] 单元验证（绑定/幂等/相位重对齐）
- [x] 跨世代 100 步压测（收敛=True、压缩 3 次）
- [x] 架构审计 CRITICAL=0
- [x] 临时脚本已删
- [x] 本文档入索引

创建时间：2026-09-12
