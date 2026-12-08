﻿# P642 status API 修复专项

> 日期：2026-10-12 ｜ 状态：✅ training_trigger 段可见

## 修复
mobile_ws.py _get_system_status()：精简降级分支也返回 training_trigger 段占位。

## 证据
Invoke-RestMethod /api/system/status 返回：
```json
"training_trigger": {
    "data_gate": {"buffer_writes": 20, "open": false},
    "duration_s": 0.0,
    "last_trigger": null,
    "reason": null,
    "steps": 0
}
```
- training_trigger 段可见（last_trigger/reason/steps/duration_s/data_gate.buffer_writes=20/open）。
- degraded_services 8 条可见（L2 原生服务降级）。
- layering 段可见（enabled=true/enable_native=false/degraded_count=8）。
