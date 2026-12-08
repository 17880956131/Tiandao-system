# P887 智能体系统对接联动——AutoAgent 视觉特征消费闭环专项

> **状态**：实施完成（验证进行中，待运行实测）
> **侧别**：引擎侧（智能体 × 全脑模型联动）
> **类型**：联动对接（消费端接入）
> **作者**：豆包 Doubao · MainAgent
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：未复核
> **生成日期**：2026-10-26
> **工具来源**：豆包

## 一、定案背景

**用户指令**：优化全脑模型视觉处理流程框架 + 优化智能体系统相关流程设置设计对接联动（yt-dlp 流水线洞察——视频→转录→提炼→机器化处理，本地媒体为真实多模态语料来源）。

**智能体现状（调研）**：
- `AutoAgent`（`src/common/L4_0_engines/agents/auto/agent.py`，389 行，module_registry 097 文件 L96-103 已注册）：
  ScreenAnalysis 4×3 网格分块 → DecisionEngine（硬编码第 1-19 cycle 演示动作）→ 桌面执行 → `_inject_into_learning`（意识矩阵 update residual_weight=0.2 + `run_learn_cycle("探索_...")`）
- 学习注入原用 `screenshot_to_feature` 原始像素特征——**无语义、无视觉编码器接入**
- 存量问题（非本线）：`AutoAgent.start` 用 `threading.Thread` 独立线程跑循环，与规则 L2「禁止独立算法线程，由 unified_core 主循环驱动」冲突——登记，不在本线治理

## 二、实施（纯本线 hunk）

| 文件 | 改动 |
|---|---|
| `src/common/L4_0_engines/agents/auto/agent.py` | ① `__init__`：加 `_vision_encoder`（延迟初始化）/`_last_visual_feature`；② `bind`：加 `vision_encoder=None` 外部注入参数；③ 新增 `_encode_visual_feature(img)`：屏幕帧 → 64×64 归一化 → `VisionEncoderL425.encode_flat` → [D] float32 视觉语义特征（cv2 resize + torch，编码器延迟初始化、不可用显式日志并回退）；④ `_step`：截图后编码视觉特征并缓存；⑤ `_inject_into_learning`：加 `visual_feature` 可选参数——**语义特征优先注入意识矩阵与 learn_cycle（sensory_input），不可用时回退原始像素（真实数据，非模拟降级）** |
| `configs/common/registries/dependency_registry.yaml` | `L4_0_engines_to_L4_1_models.top_dependencies` 追加 `AutoAgent → VisionEncoderL425` 横向依赖声明（count: 1，used_by: agents/auto/agent.py） |

**闭环**：屏幕帧（真实感知）→ 全脑视觉特征（语义）→ 意识矩阵更新 + learn_cycle 消费（认知/学习注入）→ 行为决策 → 反馈循环。与 P886 写回链路共同构成「视觉→认知→行为→反馈」闭环。

## 三、验证（已执行/待执行）

**已执行**：
- ✅ `py_compile` agent.py 全过
- ✅ `detect_wiring_conflicts.py --strict`：无新增冲突
- ✅ dependency_registry YAML 有效

**待实测（判据，恢复训练后）**：
1. AutoAgent 启动后 `_encode_visual_feature` 产出视觉特征（观测 stats/日志无警告）
2. 注入学习时 `sensory_input` 为视觉语义特征（非原始像素）
3. 编码器不可用时回退原始像素路径且显式日志（不静默）

## 四、存量登记（非本线）

- AutoAgent 独立线程（threading.Thread）与规则 L2 冲突——存量，建议后续由 unified_core 主循环驱动
- DecisionEngine 硬编码演示动作（第 1-19 cycle）——存量，非本线范围

## 五、关联

- P886（视觉框架）：感知特征写回 + 媒体帧摄入——本线消费端依赖其 `encode_flat` 接口
- 下一步：恢复训练后运行实测；后续可将 AutoAgent 接入统一主循环治理独立线程问题
