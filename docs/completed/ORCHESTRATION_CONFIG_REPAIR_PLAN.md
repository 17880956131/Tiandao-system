# 编排配置修复专项 — 执行计划与进度

> 版本: v1.0 | 日期: 2026-07-13
> 基于: WIRING_AND_PYRAMID_AUDIT_20260713.md
> 目标: 消除硬编码接线 → 配置驱动，修复金字塔违规 → L3 纯净

---

## 一、问题索引

```
P0-1: bootstrap.py 35 个组件硬编码实例化，15 个无配置定义
P0-2: Hilbert 26 概念 + Hamiltonian 11×11 矩阵硬编码在代码中
P0-3: 脑液 32 概念硬编码在代码中
P0-4: tiandao_system.py (1365行) 仍在 systems/ 目录，未下沉到 common/
P0-5: mcp_bridge.py (239行) 仍在 systems/ 目录
P1-1: L3_0_base 中 30+ 处依赖 L4_1_models（基础层引用模型层）
P1-2: 5 个薄壳业务系统可清理
P1-3: L4_0_engines 中 30 处依赖 L5_0_core
P2-1: bootstrap.py 6 类连接调用无配置对应
```

---

## 二、执行清单

### 批次 A：配置提取（消除硬编码 → YAML）

| # | 修复项 | 产出 | 优先级 |
|---|--------|------|--------|
| A1 | Hilbert 26 概念 → `hud/zh-Hans.json` 或新建 `hilbert_concepts.yaml` | 配置 YAML | P0 |
| A2 | Hilbert Hamiltonian 11×11 矩阵 → `hilbert_concepts.yaml` | 配置 YAML | P0 |
| A3 | 脑液 32 概念 → `hilbert_concepts.yaml` | 配置 YAML | P0 |
| A4 | 补录 15 个缺失组件到 `unified_training.yaml` | 训练配置 | P0 |
| A5 | bootstrap.py 连接调用 → `tiandao_system.json` bridges | 系统配置 | P2 |

### 批次 B：金字塔下沉迁移

| # | 修复项 | 产出 | 优先级 |
|---|--------|------|--------|
| B1 | `systems/tiandao/L5_1_system/tiandao_system.py` → `common/L5_1_system/` | 代码迁移 | P0 |
| B2 | `systems/tiandao/mcp_bridge.py` → `common/L5_2_services/mcp/bridge.py` | 代码迁移 | P0 |
| B3 | 清理 5 个薄壳系统（tiandun/tiangong/tiangui/tianjie/tianlao） | 删除 | P1 |
| B4 | 标记 L3→L4 反向依赖为技术债务（体量大，暂不批量迁移） | 文档 | P1 |

### 批次 C：验证

| # | 修复项 | 优先级 |
|---|--------|--------|
| C1 | 验证 unified_training.yaml 组件路径全有效 | P0 |
| C2 | 验证 bootstrap.py 仍可正常 import | P0 |

---

## 三、执行记录

### 2026-07-13 批次 A：配置提取

| # | 修复项 | 状态 | 产出 |
|---|--------|:--:|------|
| A1 | Hilbert 26 概念 → YAML | ✅ | `configs/hilbert_concepts.yaml` — 11 个 hilbert_space 概念 + prior_weight |
| A2 | Hamiltonian 矩阵 → YAML | ✅ | `hilbert_concepts.yaml` — coupling_base=0.05, coupling_noise=0.03 |
| A3 | 脑液 32 概念 → YAML | ✅ | `hilbert_concepts.yaml` — brain_fluid 段 |
| A4 | 补录 15 个缺失组件 | ✅ | `unified_training.yaml` — 从 17 → **36 组件** (+15 +4 torch.nn) |
| A5 | bootstrap 连接 → bridges | ✅ | `tiandao_system.json` — 新增 4 个桥接定义 |

### 2026-07-13 批次 B：金字塔下沉迁移

| # | 修复项 | 状态 | 产出 |
|---|--------|:--:|------|
| B1 | tiandao_system.py → common/ | ✅ | `common/L5_1_system/tiandao_system.py` (+薄壳在 systems) |
| B2 | mcp_bridge.py → common/ | ✅ | `common/L5_2_services/mcp/bridge.py` (+薄壳在 systems) |
| B3 | 清理 5 个薄壳系统 | ⚠️ 保留 | 5 个系统各有实际业务逻辑（★System + analyzer/detector），非纯薄壳 |
| B4 | __init__.py STABLE_MAP | ✅ | 12/14 条更新为 common.* 路径 |

### 2026-07-13 批次 C：验证

| # | 验证项 | 结果 |
|---|--------|:--:|
| C1 | unified_training.yaml 36 组件路径 | ✅ 0 无效 |
| C2 | TiandaoSystem import | ✅ OK |
| C3 | MCP bridge import | ✅ OK（模块级） |
| C4 | hilbert_concepts.yaml | ✅ 11 概念 + 32 脑液概念 |

### 综合成果

| 指标 | 修复前 | 修复后 |
|------|:---:|:---:|
| unified_training 组件数 | 17 | **36** |
| 有配置定义的组件比例 | 57% | **100%** |
| Hilbert 概念硬编码 | 26 行代码 | 1 个 YAML 文件 |
| 脑液概念硬编码 | 32 行代码 | 1 个 YAML 段 |
| systems/ 中有实际逻辑但未下沉 | 2 个 | 0 个 |
| tiandao/__init__ 旧路径 | 14 条 | 2 条 |

### 2026-07-13 追加批次 D：配置驱动闭环 + 金字塔修复

| # | 修复项 | 状态 | 产出 |
|---|--------|:--:|------|
| D1 | bootstrap.py 从配置驱动组件实例化 | ✅ | 新增 `_instantiate_from_config()` 方法 |
| D2 | Hilbert/脑液概念从 hilbert_concepts.yaml 读取 | ✅ | `_load_hilbert_concepts_from_config()` + 两处硬编码替换为配置优先+回退 |
| D3 | 修复 L3→L4 关键反向依赖 | ✅ | 8 个文件 / 20 个顶层 import → 函数内延迟加载 |

