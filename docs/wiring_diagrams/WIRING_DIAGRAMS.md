# 系统接线图总览

> 自动生成，数据源：configs/wiring/wiring_index.yaml

# 接线图总览

## 一、七层架构接线总览图

```mermaid
flowchart TB
    classDef layer fill:#f0f8ff,stroke:#333,stroke-width:2px
    classDef glue fill:#fff0f5,stroke:#cc6699,stroke-dasharray: 5 5
    layer_L0["L0 适配层<br/><b>2 个连接文件</b>"]:::layer
    layer_L0_0["adapter: 2"]:::glue
    layer_L0 --- layer_L0_0
    layer_L1["L1 定义层<br/><b>6 个连接文件</b>"]:::layer
    layer_L1_0["integration: 2"]:::glue
    layer_L1 --- layer_L1_0
    layer_L1_1["manager: 2"]:::glue
    layer_L1 --- layer_L1_1
    layer_L1_2["loader: 1"]:::glue
    layer_L1 --- layer_L1_2
    layer_L0 --> layer_L1
    layer_L2["L2 工具层<br/><b>58 个连接文件</b>"]:::layer
    layer_L2_0["pipeline: 13"]:::glue
    layer_L2 --- layer_L2_0
    layer_L2_1["loader: 12"]:::glue
    layer_L2 --- layer_L2_1
    layer_L2_2["manager: 11"]:::glue
    layer_L2 --- layer_L2_2
    layer_L1 --> layer_L2
    layer_L3["L3 基类层<br/><b>28 个连接文件</b>"]:::layer
    layer_L3_0["manager: 7"]:::glue
    layer_L3 --- layer_L3_0
    layer_L3_1["integration: 6"]:::glue
    layer_L3 --- layer_L3_1
    layer_L3_2["adapter: 4"]:::glue
    layer_L3 --- layer_L3_2
    layer_L2 --> layer_L3
    layer_L4["L4 模块层<br/><b>175 个连接文件</b>"]:::layer
    layer_L4_0["manager: 30"]:::glue
    layer_L4 --- layer_L4_0
    layer_L4_1["integration: 28"]:::glue
    layer_L4 --- layer_L4_1
    layer_L4_2["adapter: 19"]:::glue
    layer_L4 --- layer_L4_2
    layer_L3 --> layer_L4
    layer_L5["L5 应用层<br/><b>59 个连接文件</b>"]:::layer
    layer_L5_0["orchestrator: 10"]:::glue
    layer_L5 --- layer_L5_0
    layer_L5_1["bridge: 9"]:::glue
    layer_L5 --- layer_L5_1
    layer_L5_2["manager: 8"]:::glue
    layer_L5 --- layer_L5_2
    layer_L4 --> layer_L5
```

## 二、三才四层架构接线图

```mermaid
flowchart TB
    classDef soul fill:#f0e6ff,stroke:#6633cc,stroke-width:2px
    classDef spirit fill:#e6f3ff,stroke:#3366cc,stroke-width:2px
    classDef body fill:#e6ffe6,stroke:#33cc33,stroke-width:2px
    classDef common fill:#fff0e6,stroke:#cc6633,stroke-width:2px

    subgraph 共享层 [🔧 共享层 foundation<br/>327 个连接]
        direction TB
        common_L0["L0 适配器"]:::common
        common_L1["L1 定义层"]:::common
        common_L2["L2 工具层"]:::common
        common_L3["L3 基类层"]:::common
        common_L4m["L4 模型组件"]:::common
    end

    subgraph 魂 [🧠 模型层 whole_brain<br/>1 个连接]
        soul_core["认知意识矩阵<br/>CognitiveMatrixCore"]:::soul
        soul_assembler["脑区组装器"]:::soul
    end

    subgraph 魄 [⚙️ 系统层 tiandao<br/>3 个连接]
        spirit_L5["L5 核心/系统/服务"]:::spirit
        spirit_L4["L4 引擎/模型"]:::spirit
    end

    subgraph 体 [🛡️ C4业务系统<br/>2 个连接]
        c4_tianwang["天网 感知"]:::body
        c4_tianshu["天书 知识"]:::body
        c4_tianbing["天兵 执行"]:::body
        c4_etc["... 共 10 个"]:::body
    end

    共享层 --> 魂
    共享层 --> 魄
    魂 --> 魄
    魄 --> 体
```

## 三、L4 引擎层核心接线图（TOP 域）

```mermaid
graph LR
    classDef domain fill:#e6f3ff,stroke:#3366cc,stroke-width:2px
    classDef conn fill:#fff0f5,stroke:#cc6699

    domain_0["cognitive<br/><b>34</b> 连接"]:::domain
    domain_1["infra<br/><b>19</b> 连接"]:::domain
    domain_2["research<br/><b>16</b> 连接"]:::domain
    domain_3["stc<br/><b>11</b> 连接"]:::domain
    domain_4["vision<br/><b>10</b> 连接"]:::domain
    domain_5["pipelines<br/><b>8</b> 连接"]:::domain
    domain_6["desktop<br/><b>7</b> 连接"]:::domain
    domain_7["evolution<br/><b>7</b> 连接"]:::domain
    domain_8["world_model<br/><b>7</b> 连接"]:::domain
    domain_9["modeling<br/><b>6</b> 连接"]:::domain

    domain_0 -.-> domain_1
    domain_1 -.-> domain_2
    domain_2 -.-> domain_3
    domain_3 -.-> domain_4
    domain_4 -.-> domain_5
    domain_5 -.-> domain_6
    domain_6 -.-> domain_7
    domain_7 -.-> domain_8
    domain_8 -.-> domain_9
```

**TOP 10 连接域（按连接文件数）：**

| 域 | 连接文件数 | 主要类型 |
|----|:---:|----------|
| cognitive | 34 | integration(10), pipeline(4), adapter(4) |
| infra | 19 | manager(7), registry(4), pipeline(2) |
| research | 16 | integration(4), bridge(3), adapter(3) |
| stc | 11 | manager(7), adapter(3), registry(1) |
| vision | 10 | adapter(2), pipeline(2), bridge(1) |
| pipelines | 8 | orchestrator(2), pipeline(2), adapter(1) |
| desktop | 7 | adapter(3), manager(2), integration(1) |
| evolution | 7 | integration(3), pipeline(2), orchestrator(1) |
| world_model | 7 | align(4), fusion(1), bridge(1) |
| modeling | 6 | manager(3), loader(2), registry(1) |

## 四、连接类型统计

| 类型 | 数量 | 定位 |
|------|:---:|------|
| manager | 58 | 管理者/协调器 |
| integration | 44 | 集成/整合 |
| pipeline | 35 | 管道/流水线 |
| adapter | 33 | 适配器 |
| bridge | 31 | 桥接 |
| loader | 27 | 加载器 |
| orchestrator | 27 | 编排器 |
| registry | 25 | 注册表 |
| align | 14 | 对齐/校准 |
| fusion | 12 | 融合 |
| gate | 7 | 门控 |
| exporter | 6 | 导出器 |
| router | 4 | 路由器 |
| compat | 3 | 兼容性层 |
| coordinator | 3 | 协调器 |
| bootstrap | 2 | 启动引导 |
| connector | 1 | 连接器 |
| dispatcher | 1 | 分发器 |

**总计：341 个连接型文件，17 种连接类型**
