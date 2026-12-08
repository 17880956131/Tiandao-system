# -*- coding: utf-8 -*-
"""表征预测vs像素预测的决策注释 — 注入已有核心文件

说明：以下为对已有架构的指导性注释和精简优化，非新文件。
      核心思想已被实现为 repr_world_model.py / state_bridge.py / visual_decoder.py。
      此文件提供配置建议和架构决策速查表。
"""

ARCHITECTURE_DECISION_TABLE = """
┌──────────────────────────────────────────────────────────────────────┐
│              Tiandao 世界模型预测目标决策表                            │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  场景                            │ 预测类型       │ 使用模块           │
│  ─────────────────────────────── │ ──────────────│─────────────────── │
│  认知矩阵状态推演 (核心循环)       │ 表征预测 ★★★  │ repr_world_model   │
│  多步未来展开 (planning)          │ 表征预测 ★★★  │ rollout()          │
│  物理模拟 (抓取/运动)             │ 表征预测 ★★☆  │ + PhysicsHead       │
│  视觉感知 (物体识别)              │ 表征预测 ★★★  │ JEPAEncoder        │
│  用户界面/可视化展示              │ 像素预测 (可选)│ OptionalPixelDecoder│
│  训练数据重构 (loss计算)          │ 表征重建       │ simplified decode   │
│  视频生成/演示                    │ 像素预测 (可选)│ decode_batch()      │
│  强化学习的world model             │ 表征预测 ★★★  │ rollout()          │
│                                                                      │
│  ★★★ = 核心路径 (必须在表征空间)                                     │
│  ★★☆ = 推荐表征 (像素冗余)                                          │
│  (可选) = 只在需要可视化时启用，不影响核心循环                          │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
"""


def get_recommended_config() -> dict:
    """推荐的世界模型配置 — 表征预测优先"""
    return {
        "core": {
            "module": "repr_world_model.RepresentationWorldModelCore",
            "latent_dim": 256,
            "prediction_mode": "representation_only",
            "pixel_decoding": "disabled_by_default",
        },
        "bridge": {
            "module": "state_bridge.StateBridge",
            "cognitive_dim": 240,
            "latent_dim": 256,
            "learnable": True,
            "online_improvement": True,
        },
        "visual_decoder": {
            "module": "visual_decoder.OptionalPixelDecoder",
            "enabled": False,
            "output_size": [56, 56],
            "lazy_load": True,
            "note": "Only enable when human visualization is needed",
        },
        "existing_adaptation": {
            "UnifiedWorldModel._fused_prediction": "replace_with_repr_core",
            "NvidiaWorldModelCore.autoregressive_rollout": "replace_with_repr_core",
            "cognitive_matrix -> world_model bridge": "replace_with_state_bridge",
            "world_model -> pixel output": "replace_with_visual_decoder",
        }
    }


COMPARISON_TABLE = """
┌─────────────────────────────────────────────────────────────────┐
│              像素预测 vs 表征预测 — 在天道中的落实              │
├──────────────┬──────────────────────┬───────────────────────────┤
│ 维度          │ 像素预测 (旧/可选)     │ 表征预测 (新/核心)          │
├──────────────┼──────────────────────┼───────────────────────────┤
│ 预测目标      │ H×W×3 原始RGB        │ 256D 潜在向量               │
│ 输出维度      │ 224×224×3 ≈ 150K    │ 256                        │
│ 计算开销      │ 极高 (需生成完整图像)  │ 极低 (< 200μs/步)         │
│ 与认知矩阵接轨  │ 无直接关系             │ StateBridge 精确投影      │
│ 可解释性      │ 直观 (人类可看)        │ 间接 (需解码器才可视)     │
│ 泛化能力      │ 差 (易过拟合像素纹理)   │ 好 (聚焦语义不变特征)     │
│ 在天道中的角色 │ visual_decoder (可选)  │ repr_world_model (核心)   │
│ 是否影响主循环  │ 不影响 (完全解耦)      │ 直接影响认知状态推演      │
└──────────────┴──────────────────────┴───────────────────────────┘
"""
