# P211 分类文档: durable control state (模型+系统侧协同)

> 本文件从 `P211_第三方项目参考机制分析与优化落地.md` 拆分而来
> 归类: 3_model_system_side (模型+系统侧协同)
> 日期: 2026-09-08

---

## 文件归类说明

**归类**: 3_model_system_side (模型+系统侧协同 — 需要模型和系统协同优化)

**归类原因**: 本机制 (loopx 的 durable control state) 的落地需要两侧同时改动:
- **模型侧**: FSEAM 4 支柱状态需要持久化,即模型内部的 FSEAM (Feeling/Sensing/Expression/Action/Memory) 状态需要可序列化、可恢复;
- **系统侧**: 需要引入 `DurableControlState` 管理器作为循环管理器,将每次循环视为原子受控事务,外层 Turn Loop Controller 决定唤醒/路由/修复/重计划/停止。

仅修改一侧无法完成 — 仅改系统侧,模型不持久化 FSEAM 4 支柱状态则循环失败无法回退;仅改模型侧,系统侧仍是散落的 mixin 则无法统一管理循环事务。两侧必须协同优化。

**机制说明**: 借鉴 loopx 的 durable control state 设计,长运行 agent 不依赖聊天记忆和定时器,而用紧凑的持久化控制状态驱动循环。每次 `run-once` 是原子受控事务,失败可回退;外层 Turn Loop Controller 决定唤醒/路由/修复/重计划/停止。

---

## 第二章: 机制三说明 (loopx 的 durable control state)

### 机制三: loopx 的 durable control state

**项目**: loopx (35 MB)
**核心设计**: 长运行 agent 不靠聊天记忆和定时器, 用紧凑的 durable control state 驱动循环

```
loopx 的做法:
  长运行 agent 不靠聊天记忆和定时器
  ↓
  用紧凑的 durable control state 驱动循环:
    human judgment → bounded agent slice → evidence/handoff → quota/next tick
  ↓
  run-once 是原子受控事务, 外层 Turn Loop Controller 决定唤醒/路由/修复/重计划/停止
  ↓
  禁止在 run-once 内嵌 sleep/cron/recurring daemon 或多 Turn 重计划循环
```

**对项目的参考价值**:
- 当前混合循环 (推理即训练) 的状态管理散落在多个 mixin
- 可引入 durable control state: 将 FSEAM 4 支柱状态持久化
- 每次循环是原子事务, 失败可回退
- 避免混合循环中状态丢失/不一致
- **作用点**: 模型侧 (FSEAM 4支柱状态) + 系统侧 (循环管理器) → 3_model_system_side

---

## 第三章: 优化落地计划 (本机制对应行)

| 机制 | 修改文件 | 优先级 |
|------|---------|--------|
| durable control state | ensemble.py + FSEAM 循环 | P1 |

---

## 第四章: 验证标准 (本机制对应项)

3. durable control state: FSEAM 4 支柱状态持久化, 循环失败可回退

---

## 原文档位置

- 原文档: `c:\Users\17880\Desktop\Tiandao-system\docs\problems\P211_第三方项目参考机制分析与优化落地.md` (已改为总览索引)

## 实现代码文件路径

- 系统侧: `ensemble.py` + 循环管理器 (引入 `DurableControlState`,将 run-once 作为原子事务)
- 模型侧: FSEAM 4 支柱状态 (Feeling/Sensing/Expression/Action/Memory) 持久化接口
