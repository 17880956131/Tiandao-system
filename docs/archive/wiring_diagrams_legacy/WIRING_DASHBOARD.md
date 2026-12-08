# 系统接线图统一仪表板

> 生成时间：2026-07-06（最新刷新，含分支预测器整治后数据）
> 数据源：`configs/wiring/` 目录下所有接线配置
> 对应架构：三才四层（common / whole_brain / systems.tiandao + C4）

**2026-07-11 更新 · 接线配置组件组织专项完成**：
- tool_integrations 配置化累计 8 个（shannon/micro/meme/llama/mano/simulation/opencli/streaming）
- 混合集成意图路由委托 3 个（evolution/introspect/self_improvement），6 组路由统一管理
- 总计 14 个意图路由由 ToolIntegrationLoader 统一管理，原始 16 个路由完整保留
- composition_groups 组合组 + sinking_declarations 下沉声明 — 已完成
  - 5 个组合组（认知/执行/进化/研究工具/基础设施）
  - 4 条组合组级接线规则（cognitive→execution / execution→evolution / infra→all / research→cognitive）
  - 组合组级意图路由聚合（get_composition_routes + register_composition_routes）
  - sinking_declarations：14 模块 22 候选（6 done + 15 pending + 4 skip）
  - 扫描脚本 scan_sinking_candidates.py：175 个新增候选模块
  - CI 新增第 5 项检查：下沉声明 done 状态目标文件存在性验证
  - 设计文档：`docs/design/WIRING_COMPOSITION_AND_SINKING.md`
- A 类连接文件 169 个，B 类 176 个（扫描范围扩大至 351 个文件）
- B 轨大部分类型下沉已在 Phase 3/4 完成（87+160 文件）

---

## 一、总览指标

| 指标 | 数值 | 说明 |
|------|:---:|------|
| 连接型文件总数 | **342** | bridge/adapter/connector/fusion/pipeline/... 共 17 种 |
| 总内部 import 数 | 2,328 | 连接文件中对项目内部模块的引用 |
| 断点数量 | 108 | 引用了不存在的模块 |
| 断点率 | 4.6% | 108 / 2,328 |
| 涉及断点文件 | 63 | 至少有一个断点的连接文件 |
| 分层接线配置 | 7 个 | L0/L1/L2/L3/L4/L5/unknown |

---

## 二、连接类型分布

| 类型 | 数量 | 定位 | 所在层主要分布 |
|------|:---:|------|:---:|
| manager | 59 | 管理者/协调器 | L4(30) > L3(7) > L2(12) |
| integration | 44 | 集成/整合 | L4(28) > L3(6) > L5 |
| pipeline | 36 | 管道/流水线 | L4(19) > L2(13) > L5 |
| adapter | 34 | 适配器 | L4(19) > L2(6) > L3(4) |
| bridge | 34 | 桥接 | L5(9) > L4(12) > L2(6) |
| registry | 27 | 注册表 | L2(4) > L3(4) > L4(8) |
| orchestrator | 27 | 编排器 | L5(10) > L4 > L3 |
| loader | 26 | 加载器 | L2(11) > L4 > L5 |
| align | 15 | 对齐/校准 | L4(5) > L5 > L1 |
| fusion | 12 | 融合 | L5(4) > L4(7) > L1 |
| gate | 7 | 门控 | L4(5) > L5 |
| exporter | 6 | 导出器 | L2(2) > L3(1) > L4 |
| coordinator | 4 | 协调器 | L4(2) > L2 > L5 |
| router | 4 | 路由器 | L4(2) > L5 |
| compat | 3 | 兼容性层 | L2(2) > L4 |
| bootstrap | 2 | 启动引导 | L5 |
| connector | 1 | 连接器 | L2 |
| dispatcher | 1 | 分发器 | L4 |

---

## 三、分层分布

```
L5 应用层    ████████████████ 60 (17.5%)   ← 编排器多、桥接多
L4 模块层    ████████████████████████████████████████████ 175 (51.2%)  ← 主战场，manager/integration/adapter 最多
L3 基类层    ████████ 28 (8.2%)
L2 工具层    ████████████████ 62 (18.1%)   ← loader/pipeline/manager 多
L1 定义层    ███ 10 (2.9%)
L0 适配层    █ 3 (0.9%)
unknown      █ 4 (1.2%)
```

**层间关系**：
- L4 是连接最密集的层（引擎/模型实现），占一半以上
- L2 工具层连接也很多（加载器、管道、管理器）
- L5 应用层偏向编排和桥接（orchestrator/bridge）

---

## 四、三才四层分布

| 层 | 包路径 | 连接数 | 占比 | 说明 |
|----|--------|:---:|:---:|------|
| 共享层 | `common.L0-L3` | 113 | 33.0% | 工具/基类/定义，基础设施 |
| 模型层 | `whole_brain.*` | 1 | 0.3% | 模型组装，连接极少 |
| 系统层 | `systems.tiandao.*` | 226 | 66.1% | 主系统，L4+L5 为主 |
| C4 业务 | `systems.tian*` | 2 | 0.6% | 独立系统，横向连接少 |

> **结论**：连接高度集中在 `systems.tiandao` 系统内（2/3），共享层 `common` 提供基础连接（1/3），模型层和C4系统连接稀疏——符合架构设计预期。

---

## 五、断点分析（108 个）

### 5.1 按层分布

| 层 | 断点文件数 | 断点数 |
|----|:---:|:---:|
| L2 | 5 | 6 |
| L4 | 32 | 45 |
| L5 | 26 | 47 |

### 5.2 按连接类型分布

| 类型 | 断点数 |
|------|:---:|
| orchestrator | 20 |
| pipeline | 17 |
| integration | 17 |
| bridge | 9 |
| adapter | 7 |
| fusion | 7 |
| manager | 6 |
| bootstrap | 4 |
| align | 3 |
| registry | 2 |

### 5.3 断点性质分类

| 性质 | 估计数量 | 典型例子 | 处置建议 |
|------|:---:|----------|----------|
| **命名/路径微调** | ~40 | `extraction_detector` → `detector`，`components` → `component_set` | 自动/半自动修复 |
| **旧命名空间残留** | ~25 | `tiandao.core.*`、`tiandao.utils.*` | 批量替换为新路径 |
| **模块真删除** | ~30 | `trunk.*`、`dream_creativity_booster` | 确认废弃后清理引用 |
| **跨包引用错误** | ~13 | `common.L4_1_models.*` 实际在 `systems` 下 | 修正包路径 |

### 5.4 TOP 10 断点最多的文件

| # | 层/类型 | 模块 | 断点数 |
|---|---------|------|:---:|
| 1 | L5/pipeline | `systems.tiandao.L5_2_services.trunk.pipeline` | 6 |
| 2 | L5/bootstrap | `systems.tiandao.L5_2_services.orchestrators.self.evolving.orchestrator.bootstrap` | 4 |
| 3 | L5/bridge | `systems.tiandao.L5_2_services.tianlao.dream.bridge` | 4 |
| 4 | L4/manager | `systems.tiandao.L4_0_engines.infra.extraction.manager` | 3 |
| 5 | L4/orchestrator | `systems.tiandao.L4_0_engines.pipelines.spatial.orchestrator` | 3 |
| 6 | L5/fusion | `systems.tiandao.L5_2_services.chinese.semantic.fusion` | 3 |
| 7 | L2/pipeline | `common.L2_0_tools.training.pipeline_controller` | 2 |
| 8 | L4/integration | `systems.tiandao.L4_0_engines.cognitive.introspection.introspect_integration` | 2 |
| 9 | L4/orchestrator | `systems.tiandao.L4_0_engines.cognitive.orchestrators.rsi_orchestrator` | 2 |
| 10 | L4/orchestrator | `systems.tiandao.L4_0_engines.infra.unified.backup_storage.orchestrator` | 2 |

---

## 六、L4 核心域连接 TOP 10

| 域 | 连接文件数 | 主要连接类型 |
|----|:---:|----------|
| cognitive | 34 | manager(8) / integration(6) / orchestrator(4) |
| infra | 19 | manager(4) / orchestrator(4) / pipeline(3) |
| research | 16 | integration(4) / adapter(3) / bridge(2) |
| stc | 11 | manager(4) / adapter(2) / registry(1) |
| vision | 10 | pipeline(3) / bridge(2) / integration(2) |
| pipelines | 8 | orchestrator(5) / pipeline(2) / adapter(1) |
| desktop | 7 | pipeline(2) / integration(2) / manager(1) |
| evolution | 7 | pipeline(2) / integration(2) / bridge(1) |
| world_model | 7 | manager(2) / pipeline(2) / align(1) |
| modeling | 6 | loader(1) / registry(1) / manager(1) |

---

## 七、配置文件清单

所有接线图配置文件位于 `configs/wiring/`：

| 文件 | 内容 | 记录数 |
|------|------|:---:|
| `wiring_index.yaml` | 总索引 + 统计 | 342 |
| `wiring_L0.yaml` | L0 层接线 | 3 |
| `wiring_L1.yaml` | L1 层接线 | 10 |
| `wiring_L2.yaml` | L2 层接线 | 62 |
| `wiring_L3.yaml` | L3 层接线 | 28 |
| `wiring_L4.yaml` | L4 层接线 | 175 |
| `wiring_L5.yaml` | L5 层接线 | 60 |
| `wiring_unknown.yaml` | 未知层接线 | 4 |
| `wiring_breakpoints.yaml` | 断点分析报告 | 108 |
| `name_migration_map.json` | 旧名→新路径映射 | - |
| `logic_inventory.json` | 逻辑清册 | 736类/446函数 |
| `deletion_impact.json` | 删除影响分析 | - |
| `diffraction_report.json` | 衍射分析报告 | - |
| `second_recovery.json` | 二次恢复匹配 | - |
| `second_verified.json` | 二次恢复验证 | - |

---

## 八、可视化图

详见 [WIRING_DIAGRAMS.md](WIRING_DIAGRAMS.md)，包含：
1. 七层架构接线总览图（Mermaid flowchart）
2. 三才四层架构接线图（Mermaid flowchart）
3. L4 引擎层核心域接线图（Mermaid graph）
4. 连接类型统计

---

## 九、分支预测器整治后新增接线

本次整治在 `common.L3_0_base.base.predictor/` 下新增了统一接线：

| 文件 | 连接类型 | 连接关系 |
|------|----------|----------|
| `predictor/__init__.py` | registry | 导出基类 + 桥接层 |
| `predictor/base.py` | base | 3 个基类接口 |
| `predictor/bridge.py` | bridge | 认知矩阵 ↔ 离散预测器 |
| `predictor/variants/markov.py` | adapter | 马尔可夫预测器 |
| `predictor/variants/gshare.py` | adapter | GShare 预测器 |
| `predictor/variants/tournament.py` | bridge | 锦标赛 + BTB + 投机执行 |
| `predictor/variants/discretizer.py` | adapter | VQ + 随机投影离散化器 |

**接线方向**（单向依赖）：
```
variants/* → base.py → common.L3_0_base.BaseModule
bridge.py → base.py + variants/*
```

---

## 十、下一步建议

### P0（高优）
1. **自动修复命名微调类断点** — 约 40 个，用模糊匹配批量修正
2. **清理旧命名空间残留** — 约 25 个，`tiandao.core` → 正确新路径

### P1（中优）
3. **确认真删除模块，清理引用** — 约 30 个，在配置和代码中移除对已删除模块的引用
4. **跨包引用错误修正** — 约 13 个，`common.L4` → `systems.tiandao.L4`

### P2（低优）
5. **接线图配置驱动化** — 将硬编码连接迁移到 YAML 配置
6. **定期接线健康检查** — 纳入 CI，监控断点率趋势
7. **继续同概念多实现整治** — 世界模型(55)、知识图谱(37)、SNN(23) 等
