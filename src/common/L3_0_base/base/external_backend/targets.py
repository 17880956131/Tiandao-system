# -*- coding: utf-8 -*-
"""已接入统一接口的外部后端槽位登记（#71 参考实现）。

这里只记录 ``kind → 目标类路径 + 能力/可用性元信息``，不导入目标类；
目标类在工厂装配时才经 importlib 解析，避免接口层硬依赖具体后端。

Phase 1 仅登记一个最低耦合、自包含的参考后端（OSS 知识图谱连接器）；
其余后端（Nvidia / KAN / Sana / Pixel 等）按 Phase 2 计划分批登记。
"""
from __future__ import annotations

from common.L3_0_base.base.external_backend.registry import register_target

# 参考实现：OSS NetworkX 知识图谱（可选 networkx，缺失时 dict 降级）。
register_target(
    "oss_knowledge_graph",
    "common.L2_0_tools.communication.networking.oss_connector.OSSKnowledgeGraph",
    capabilities={
        "domain": "knowledge_graph",
        "persistence": "json_snapshot",
        "in_memory": True,
    },
    availability_attr="_available",
)


# ── 阶段A：确定性降级兜底槽位（#70 R/P 组，方案A 语义归一）────────────────
# 这些是“替不可用外部依赖兜底”的生产槽位，经委托壳接入统一接口；目标类自身
# 行为、可用性语义保持不变，仅在接缝层强制标注不可用并给出具体降级原因。
# 旧类名在各自模块保留为兼容别名，既有 import / dotted class_path / 工厂键不受影响。

register_target(
    "degraded_model_provider",
    "common.L3_0_base.base.model_provider.mock_provider.OfflineModelProvider",
    capabilities={
        "domain": "chat_completion",
        "offline_deterministic": True,
        "third_party_weights": False,
        "network": False,
    },
    degraded=True,
    degraded_reason="无可用外部模型后端（无网络/无合规权重），使用离线确定性兜底提供者",
)

register_target(
    "degraded_reasoner",
    "common.L4_0_engines.agents.reasoners.stub_reasoner.DegradedReasoner",
    capabilities={
        "domain": "reasoning",
        "offline_deterministic": True,
        "third_party_weights": False,
    },
    degraded=True,
    degraded_reason="无可用推理后端（Ollama/主模型不可用），使用确定性规则兜底推理器",
)

register_target(
    "degraded_governance",
    "common.L3_0_base.hardware.mobile.governance_mock.OfflineGovernanceBackend",
    capabilities={
        "domain": "mobile_governance",
        "side_effect_free": True,
        "data": "deterministic_canned",
    },
    degraded=True,
    degraded_reason="无真机/ADB 连接，使用确定性 canned 离线治理数据（不触碰真机）",
)

register_target(
    "degraded_llm_embedding",
    "common.L4_1_models.matrix.embedding_adapter.DegradedLLMEmbeddingAdapter",
    capabilities={
        "domain": "embedding",
        "third_party_weights": False,
        "fallback": "self_contained_nn_embedding",
    },
    degraded=True,
    degraded_reason="未提供合规授权 LLM 权重，退化为自研 nn.Embedding 安全桩",
)

register_target(
    "degraded_sota_backbone",
    "common.L4_1_models.sensory.backbone_adapter.DegradedSOTABackboneAdapter",
    capabilities={
        "domain": "vision_backbone",
        "third_party_weights": False,
        "fallback": "self_contained_conv_backbone",
    },
    degraded=True,
    degraded_reason="未提供合规授权 SOTA 权重，退化为轻量卷积 backbone 安全桩",
)


# ── Phase2 Batch1：真实外部/计算后端双轨接入（#71）────────────────────────
# 仅经 DelegatingExternalBackend 包装登记，原后端源码零改动；既有直连消费方
# 保持工作（双轨）。回退方式：删除下列槽位登记即可。这些后端非降级兜底，
# 可用性按目标自身状态探测。

register_target(
    "sana_patterns_engine",
    "common.L4_0_engines.research.sana.engine_core.SanaPatternsEngine",
    capabilities={
        "domain": "diffusion_patterns",
        "in_memory": True,
        "runtime": "numpy",
        "state": "component_stats",
    },
)

register_target(
    "pixel_world_model",
    "common.L4_0_engines.cognitive.world_model_pixel_backend.PixelWorldModelBackend",
    capabilities={
        "domain": "world_model_pixel",
        "in_memory": True,
        "runtime": "torch",
        "state": "projection_weights",
    },
    availability_attr="ok",
)

register_target(
    "kan_world_model",
    "common.L4_0_engines.cognitive.world_model_kan.KanWorldModelBackend",
    capabilities={
        "domain": "world_model_kan",
        "in_memory": True,
        "runtime": "numpy",
        "state": "spline_control_points",
    },
)

# Vidu 云端异步文生视频（生数科技）：分钟级批量生成，无实时/流式模型。
register_target(
    "vidu_video_generation",
    "common.L2_0_tools.communication.networking.vidu_connector.ViduVideoBackend",
    capabilities={
        "domain": "video_generation",
        "provider": "vidu",
        "realtime": False,
        "streaming": False,
        "async_task": True,
        "network": True,
    },
    availability_attr="is_available",
)

# Vidu S2-Avatar 实时会话（生数科技）：HTTP 创建 live + 客户端 WS/RTC 推流。
register_target(
    "vidu_realtime_avatar",
    "common.L2_0_tools.communication.networking.vidu_connector.ViduRealtimeBackend",
    capabilities={
        "domain": "realtime_avatar",
        "provider": "vidu",
        "realtime": True,
        "streaming": True,
        "async_task": False,
        "network": True,
    },
    availability_attr="is_available",
)

# 三槽路由器（本地/异步/实时 + 预算硬闸）。
register_target(
    "video_backend_router",
    "common.L3_0_base.base.external_backend.router.VideoBackendRouter",
    capabilities={
        "domain": "video_backend_routing",
        "composed": True,
    },
)
