# 天道系统 AI 安全架构（现行）

> **本文档描述现行架构（v2026.05+）。**  
> 早期设计文档 `AI_SECURITY_SYSTEM.md` 已归档至 `docs/completed/AI_SECURITY_SYSTEM_ARCHIVED.md`，请参考本文档。

**文档版本**: 1.0  
**创建日期**: 2026-06-30  
**适用版本**: Tiandao v2026.05+

---

## 1. 安全体系概述

天道系统的 AI 安全防御由 **5 个天字辈 C4 独立业务系统** 协同完成，分布在 L6 业务层：

| 系统 | 职责 | 实现路径 |
|------|------|---------|
| **天眼 (Tianyan)** | 神经流轨迹监控与安全守护 | `src/systems/tianyan/neuro_guard.py` |
| **天盾 (Tiandun)** | 防御核心（加密/输入验证/限流） | `src/tiandun/tiandun_shield.py` |
| **天矛 (Tianmao)** | 反病毒（认知异常检测） | `src/systems/tianmao/virus_defense.py` |
| **天牢 (Tianlao)** | 隔离管控（违规隔离） | `src/tianlao/tianlao_prison.py` |
| **天兵 (Tianbing)** | 应急响应（ agent 部署执行） | `src/systems/tianbing/army.py` |

---

## 2. 各系统详解

### 2.1 天眼 (Tianyan) — 神经流轨迹监控

**定位**: 流轨迹监控、安全守护、可视化监测

**核心能力**:
- `NeuroGuard`: 分析 XFM 流可逆性、cycle_mse、consistency
- `VisualizerRegistry`: 动态视图插件系统（对标 Claude HUD）

**触发机制**: 异常时触发"天规"报警

**源码**: `src/systems/tianyan/neuro_guard.py`, `src/tianyan/visualizer.py`

---

### 2.2 天盾 (Tiandun) — 防御核心

**定位**: 输入验证、加密保护、访问控制

**核心能力**:
- 恶意模式阻断（SQL注入、XSS、路径遍历等）
- IP 白名单
- 请求频率限制
- 可选加密（Fernet）

**源码**: `src/tiandun/tiandun_shield.py`

---

### 2.3 天矛 (Tianmao) — 反病毒

**定位**: 认知异常检测、病毒防御

**核心能力**:
- `CognitiveAnomalyDetector`: 检测能量/熵/注意力异常
- 严重程度分级（low/medium/high/critical）
- 冻结机制（异常时冻结系统）

**源码**: `src/systems/tianmao/virus_defense.py`

---

### 2.4 天牢 (Tianlao) — 隔离管控

**定位**: 违规隔离、访问控制

**核心能力**:
- 隔离区管理
- 违规记录
- 释放审批

**源码**: `src/tianlao/tianlao_prison.py`

---

### 2.5 天兵 (Tianbing) — 应急响应

**定位**: 执行代理、任务部署

**核心能力**:
- `TianbingAgent`: 有状态执行代理
- `TianbingArmy`: 代理军团管理（部署/执行/监控）
- 并发控制

**源码**: `src/systems/tianbing/army.py`

---

## 3. 协同工作流程

```
[输入] → 天盾(输入验证) → 天眼(流轨迹监控) → 天矛(异常检测)
                                ↓
                        异常? → 天牢(隔离) ← 天兵(应急响应)
```

**典型流程**:
1. 请求进入 → 天盾验证输入合法性
2. 合法请求 → 天眼监控神经流轨迹
3. 检测到异常 → 天矛分析认知异常
4. 确认威胁 → 天牢隔离违规实体
5. 需要响应 → 天兵部署执行代理

---

## 4. 参考文档

- 11 个天字辈系统定义: `docs/completed/SUBSYSTEM_RELOCATION_PLAN.md`
- 天眼实现: `src/systems/tianyan/neuro_guard.py`
- 天盾实现: `src/tiandun/tiandun_shield.py`
- 天矛实现: `src/systems/tianmao/virus_defense.py`
- 天牢实现: `src/tianlao/tianlao_prison.py`
- 天兵实现: `src/systems/tianbing/army.py`

---

## 5. 历史文档

早期设计文档 `AI_SECURITY_SYSTEM.md` 描述的是 v1 设想架构，与现行架构不一致。该文档保留作历史参考，请勿按此文档对接现行代码。
