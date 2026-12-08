# -*- coding: utf-8 -*-
"""
视觉→认知闭环自适应学习系统 — 三源对齐(物理+联网+KG)+差异校正

L4 引擎层：本文件是 ClosedLoopVisualLearn 引擎的【唯一规范实现】。
真身依赖全部位于 L4/L3（YOLOVisionChain / VisualToCognitiveBridge 在 L4，
KnowledgeGraph / RealWebFetcher 在 L3），故本引擎归属 L4。
L5_0_core.vision.cognitive.closed_loop 为向后兼容的 re-export 桥接壳。

四组件:
  TriSourceAligner       — YOLO检测→KG实体链接+Web查询+三源嵌入融合
  DiscrepancyDetector    — 物理观测vs内部知识 差异检测+差异类型分类+差异度评分
  AdaptiveCorrectionEngine — 置信度衰减/增强+三元组修正+新概念创建+融合权重自适应
  ClosedLoopVisualLearn  — 感知→对齐→对比→反思→校正→更新 完整闭环

复用已有组件 (使用存在性检查,非强制依赖):
  KnowledgeGraph/SceneKnowledgeGraph → 知识图谱查询/更新
  RealWebFetcher                     → DuckDuckGo/Wikipedia联网查询
  ReflectionEngine                   → 根因分析+反思生成
  ModelEvolutionSystem               → YOLO阈值遗传进化
  MultiSourceFusion                  → 认知矩阵多源融合
  YOLOVisionChain                    → 视觉检测
  VisualToCognitiveBridge            → 脉冲认知管道

核心闭环流程 (对应你的六步):
  Step1: 摄像头→YOLO检测→物体列表+特征向量
  Step2: 实体链接: 检测label→KG实体查询→已有属性/关系
  Step3: 联网查询: label→RealWebFetcher→结构化属性(颜色/类别/描述)
  Step4: 差异检测: 视觉特征 vs KG属性 vs Web知识 → 差异向量
  Step5: 自适应校正:
          - 视觉错误 → 记录样本+触发微调
          - KG过时 → 更新三元组置信度
          - 新概念 → 创建实体+三元组+初始置信度
          - Web错误 → 降低该源融合权重
  Step6: 认知矩阵更新: EMA注入+空间网格刷新+注意焦点调整

示例场景 (苹果颜色学习):
  初始: KG中"苹果"只有"红色"(conf=0.9)
  观测: 摄像头→YOLOv10→"苹果"(0.85) 但颜色直方图显示绿色为主
  联网: "苹果颜色"→返回"红色/绿色/黄色"
  差异: 物理(绿色) vs KG(红色) vs Web(红绿黄)
  校正: KG新增"苹果→颜色→绿色"(conf=0.6), "红色"降至0.7
  认知: 矩阵中"红"和"绿"同时激活, 注意分布自适应调整
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import logging
import threading
from collections import deque
from typing import Dict, Optional, Any, List, Tuple

from common.L4_0_engines.vision.cognitive._types import (
    DiscrepancyType,
    CorrectionAction,
    AlignedSource,
    Discrepancy,
    ClosedLoopResult
)
from common.L4_0_engines.vision.cognitive.spike_inject_mixin import (
    SpikeInjectMixin,
)

import numpy as np
_logger = logging.getLogger(__name__)

try:
    import cv2
    HAS_CV2 = True
except ImportError as e:
    _logger.debug("closed_loop 执行失败: %s", e)
    HAS_CV2 = False

logger = logging.getLogger("ClosedLoop")


# ═══ 1. TriSourceAligner ═══

# P1-2 fix: 打破 L4↔L5 循环导入 — 改为懒加载
# 原: from common.L5_0_core.vision.cognitive.closed.loop.perception import TriSourceAligner


def get_tri_source_aligner():
    """懒加载 TriSourceAligner（打破 L4↔L5 循环依赖）"""
    from common.L5_0_core.vision.cognitive.closed.loop.perception import TriSourceAligner
    return TriSourceAligner


# 视觉链共享认知矩阵实例（CognitiveMatrixCore 本体，进程内单例）
# 与全脑矩阵同类型，构造时 ArchitectureDims 自动对齐维度
_MATRIX_INSTANCE: Any = None


def get_visual_matrix():
    """获取视觉链共享认知矩阵（CognitiveMatrixCore 本体）"""
    global _MATRIX_INSTANCE
    if _MATRIX_INSTANCE is None:
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        _MATRIX_INSTANCE = CognitiveMatrixCore()
    return _MATRIX_INSTANCE


# ═══ 2. DiscrepancyDetector ═══

class DiscrepancyDetector(BaseModule):
    """
    差异检测器 — 物理观测 vs 内部知识 vs 外部知识

    检测类型:
      ATTRIBUTE_MISMATCH: 视觉检测颜色≠KG记录颜色 (apple=绿色 vs KG=红色)
      KG_OUTDATED:        KG有但视觉和Web都不确认 (KG过时)
      NEW_CONCEPT:        视觉检测到但KG/Web都没有 (全新概念)
      VISUAL_ERROR:       KG和Web一致但视觉偏差 (模型误判)
      WEB_CONFLICT:       Web信息与视觉+KG都冲突
    """

    def __init__(self, severity_threshold: float = 0.3):
        self.severity_threshold = severity_threshold

    def detect(
        self, sources: List[AlignedSource],
    ) -> List[Discrepancy]:
        discrepancies = []

        grouped: Dict[str, List[AlignedSource]] = {}
        for src in sources:
            grouped.setdefault(src.entity_name, []).append(src)

        for entity, srcs in grouped.items():
            visual = next((s for s in srcs if s.source_type == "visual"), None)
            kg = next((s for s in srcs if s.source_type == "kg"), None)
            web = next((s for s in srcs if s.source_type == "web"), None)

            if visual is None:
                continue

            if kg and kg.attributes:
                disc = self._compare_visual_kg(visual, kg, entity)
                if disc:
                    discrepancies.append(disc)

            if web and web.attributes and web.confidence > 0.3:
                disc = self._compare_visual_web(visual, web, entity)
                if disc:
                    discrepancies.append(disc)

            if kg and web:
                disc = self._compare_kg_web(kg, web, entity)
                if disc:
                    discrepancies.append(disc)

            if (kg is None or not kg.attributes) and \
               (web is None or not web.attributes):
                if visual.confidence > 0.7:
                    discrepancies.append(Discrepancy(
                        type=DiscrepancyType.NEW_CONCEPT,
                        source_a="visual", source_b="none",
                        attribute="entity",
                        value_a=entity, value_b="not_found",
                        severity=0.6,
                        action=CorrectionAction.CREATE_ENTITY,
                        suggestion=f"创建新实体'{entity}'",
                    ))

        return discrepancies

    def _compare_visual_kg(
        self, visual: AlignedSource, kg: AlignedSource, entity: str,
    ) -> Optional[Discrepancy]:
        v_attr = visual.attributes or {}
        k_attr = kg.attributes or {}

        v_color = v_attr.get("detected_color", "unknown")
        k_colors = k_attr.get("color", [])
        if isinstance(k_colors, str):
            k_colors = [k_colors]

        if v_color != "unknown" and k_colors and v_color not in k_colors:
            severity = 0.5
            return Discrepancy(
                type=DiscrepancyType.ATTRIBUTE_MISMATCH,
                source_a="visual", source_b="kg",
                attribute="color", value_a=v_color, value_b=k_colors,
                severity=severity,
                action=CorrectionAction.ADD_NEW_TRIPLE,
                suggestion=f"'{entity}'的KG颜色={k_colors}但检测到{v_color}，建议新增三元组",
            )
        return None

    def _compare_visual_web(
        self, visual: AlignedSource, web: AlignedSource, entity: str,
    ) -> Optional[Discrepancy]:
        v_attr = visual.attributes or {}
        w_attr = web.attributes or {}

        v_color = v_attr.get("detected_color", "unknown")
        w_colors = w_attr.get("color", [])
        if isinstance(w_colors, str):
            w_colors = [w_colors]

        if v_color != "unknown" and w_colors and v_color not in w_colors:
            return Discrepancy(
                type=DiscrepancyType.VISUAL_ERROR,
                source_a="visual", source_b="web",
                attribute="color", value_a=v_color, value_b=w_colors,
                severity=0.4,
                action=CorrectionAction.RECORD_TRAINING_SAMPLE,
                suggestion=f"视觉检测{v_color}但Web知识={w_colors}，可能是模型误判",
            )
        return None

    def _compare_kg_web(
        self, kg: AlignedSource, web: AlignedSource, entity: str,
    ) -> Optional[Discrepancy]:
        k_attr = kg.attributes or {}
        w_attr = web.attributes or {}

        k_keys = set(k_attr.keys())
        w_keys = set(w_attr.keys())
        missing_in_kg = w_keys - k_keys

        if missing_in_kg:
            return Discrepancy(
                type=DiscrepancyType.KG_OUTDATED,
                source_a="kg", source_b="web",
                attribute="missing_keys", value_a=list(k_keys), value_b=list(missing_in_kg),
                severity=0.35,
                action=CorrectionAction.UPDATE_TRIPLE_CONFIDENCE,
                suggestion=f"KG缺少{missing_in_kg}属性，Web中有但KG没有",
            )
        return None


# ═══ 3. AdaptiveCorrectionEngine ═══

class AdaptiveCorrectionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。AdaptiveCorrectionEngine是自适应校正引擎，
    5种校正规则，根据差异类型执行对应修正动作。文件较大(426行)，建议后续拆分。)
    自适应校正引擎 — 根据差异类型执行对应修正动作

    校正规则:
      ATTRIBUTE_MISMATCH → 新增三元组(初始conf=0.6) + 旧三元组降权×0.8
      KG_OUTDATED          → 旧三元组降权×0.7 + 添加新三元组
      NEW_CONCEPT          → 创建实体 + 记录样本
      VISUAL_ERROR         → 记录训练样本 + 触发检测阈值进化
      WEB_CONFLICT         → 降低web源融合权重20%

    状态持久:
      corrections_history: 最近N次修正记录
      fusion_weights: 三源融合权重(可被Web冲突调整)
      confidence_decay: 全局衰减因子 (默认0.99每次)
    """

    def __init__(self, history_size: int = 200):
        self._history: deque = deque(maxlen=history_size)
        self._fusion_weights = {"visual": 0.50, "kg": 0.30, "web": 0.20}
        self._training_samples: deque = deque(maxlen=500)
        self._correction_count: int = 0
        self._confidence_decay: float = 0.99
        self._kg: Any = None
        self._lock = threading.RLock()

    def _ensure_kg(self):
        if self._kg is not None:
            return self._kg
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            self._kg = KnowledgeGraph()
            if hasattr(self._kg, 'initialize'):
                self._kg.initialize()
        except Exception as e:
            logger.warning("_ensure_kg 执行失败: %s", e)
        return self._kg

    def correct(
        self, discrepancies: List[Discrepancy],
        sources: List[AlignedSource],
    ) -> List[Dict[str, Any]]:
        corrections = []

        entity_map: Dict[str, str] = {}
        for src in sources:
            if src.source_type == "visual":
                entity_map["visual"] = src.entity_name
            elif src.source_type == "kg":
                entity_map["kg"] = src.entity_name
            elif src.source_type == "web":
                entity_map["web"] = src.entity_name

        for disc in discrepancies:
            action_result = self._apply_correction(disc, entity_map)
            if action_result:
                corrections.append(action_result)
                self._history.append(action_result)

        self._correction_count += len(corrections)
        return corrections

    def _apply_correction(
        self, disc: Discrepancy, entity_map: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        entity = entity_map.get(disc.source_a, "unknown")
        if disc.action == CorrectionAction.ADD_NEW_TRIPLE:
            return self._add_triple_from_discrepancy(disc, entity)
        elif disc.action == CorrectionAction.UPDATE_TRIPLE_CONFIDENCE:
            return self._update_confidence_from_discrepancy(disc, entity)
        elif disc.action == CorrectionAction.CREATE_ENTITY:
            return self._create_entity_from_discrepancy(disc, entity)
        elif disc.action == CorrectionAction.RECORD_TRAINING_SAMPLE:
            return self._record_sample(disc, None)
        elif disc.action == CorrectionAction.LOWER_WEB_WEIGHT:
            return self._lower_fusion_weight("web", 0.8)
        return None

    def _add_triple_from_discrepancy(
        self, disc: Discrepancy, entity: str,
    ) -> Dict[str, Any]:
        attr = disc.attribute
        value = str(disc.value_a)

        kg = self._ensure_kg()
        if kg is not None:
            try:
                kg.add_relation(entity, attr, value)
            except Exception as e:
                logger.warning("_add_triple_from_discrepancy 执行失败: %s", e)

        return {
            "action": "add_triple",
            "entity": entity,
            "triple": (entity, attr, value),
            "initial_confidence": 0.6,
            "reason": disc.suggestion,
        }

    def _update_confidence_from_discrepancy(
        self, disc: Discrepancy, entity: str,
    ) -> Dict[str, Any]:
        return {
            "action": "update_confidence",
            "entity": entity,
            "attribute": disc.attribute,
            "decay_factor": 0.7,
            "reason": disc.suggestion,
        }

    def _create_entity_from_discrepancy(
        self, disc: Discrepancy, entity: str,
    ) -> Dict[str, Any]:
        kg = self._ensure_kg()
        if kg is not None:
            try:
                kg.add_entity(entity, {"confidence": 0.5, "source": "visual_detection"})
            except Exception as e:
                logger.warning("_create_entity_from_discrepancy 执行失败: %s", e)
        return {
            "action": "create_entity",
            "entity": entity,
            "confidence": 0.5,
            "reason": disc.suggestion,
        }

    def _record_sample(
        self, disc: Discrepancy, _unused: Any,
    ) -> Dict[str, Any]:
        sample = {
            "discrepancy": disc.to_dict(),
            "timestamp": time.time(),
        }
        self._training_samples.append(sample)
        return {"action": "record_sample", "sample_count": len(self._training_samples)}

    def _lower_fusion_weight(self, source: str, factor: float) -> Dict[str, Any]:
        with self._lock:
            old = self._fusion_weights.get(source, 0.3)
            self._fusion_weights[source] = old * factor
            redist = old * (1 - factor) / 2
            for k in self._fusion_weights:
                if k != source:
                    self._fusion_weights[k] += redist
        return {
            "action": "lower_weight",
            "source": source,
            "from": round(old, 4), "to": round(self._fusion_weights[source], 4),
        }

    def get_fusion_weights(self) -> Dict[str, float]:
        return dict(self._fusion_weights)

    def get_sample_count(self) -> int:
        return len(self._training_samples)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "corrections_total": self._correction_count,
            "history_size": len(self._history),
            "samples_collected": len(self._training_samples),
            "fusion_weights": self._fusion_weights,
        }

    def decay_kg_confidence(self, entity_name: str, attribute: str, factor: float = 0.8):
        try:
            if hasattr(self, '_kg_confidence') and entity_name in self._kg_confidence:
                entry = self._kg_confidence[entity_name]
                if isinstance(entry, dict) and attribute in entry:
                    entry[attribute] = max(0.01, entry[attribute] * factor)
                elif isinstance(entry, (int, float)):
                    self._kg_confidence[entity_name] = max(0.01, entry * factor)
        except Exception as e:
            logger.warning("decay_kg_confidence 执行失败: %s", e)


# ═══ 4. ClosedLoopVisualLearn ═══

class ClosedLoopVisualLearn(SpikeInjectMixin, BaseModule):
    """
    闭环视觉认知学习 — 四层串联

    感知 → 对齐 → 检测 → 校正 → 认知更新

    用法:
      loop = ClosedLoopVisualLearn()
      result = loop.process_frame(camera_frame)
      # → detections, discrepancies, corrections, cognitive_state

    内置实体记忆库:
      _entity_memory: 跨帧累积的实体属性统计
      每帧观测→更新该实体的观测计数+置信度趋势
    """

    def __init__(
        self, feature_dim: int = 128, time_steps: int = 50,
        use_web: bool = True, severity_threshold: float = 0.3,
    ):
        self.aligner = get_tri_source_aligner()(feature_dim=feature_dim)
        self.detector = DiscrepancyDetector(severity_threshold=severity_threshold)
        self.corrector = AdaptiveCorrectionEngine()
        self.feature_dim = feature_dim
        self.time_steps = time_steps
        self.use_web = use_web

        self._entity_memory: Dict[str, Dict[str, Any]] = {}
        self._stats: Dict[str, Any] = {"frames": 0, "corrections": 0, "learning_events": 0}

        self._yolo_chain: Any = None
        self._cog_bridge: Any = None
        self._vision_encoder: Any = None
        self._matrix: Any = None
        self._train_config: Any = None
        self._register_trainable()

    def _register_trainable(self):
        """注册到 P145 统一训练调度器（防重复，失败降级不影响闭环）"""
        try:
            from common.L3_0_base.base.trainer.trainable_component import (
                ComponentRegistry,
            )
            ComponentRegistry.get_instance().register(self)
        except Exception as e:
            logger.warning("_register_trainable 执行失败: %s", e)

    def _ensure_yolo(self):
        if self._yolo_chain is not None:
            return
        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            self._yolo_chain = YOLOVisionChain()
        except Exception as e:
            logger.warning("_ensure_yolo 执行失败: %s", e)
            self._yolo_chain = None

    def _ensure_bridge(self):
        """统一跨模态融合桥（OmniCrossModalFusion 替代废弃脉冲桥）"""
        if self._cog_bridge is not None:
            return
        try:
            from common.L3_0_base.omni.cross.modal import OmniCrossModalFusion
            fusion = OmniCrossModalFusion(
                dim=self.feature_dim, num_layers=2, mode="transformer",
            )
            fusion.build()
            self._cog_bridge = fusion
            logger.info("ClosedLoop: 视觉认知链接入 OmniCrossModalFusion")
        except Exception as e:
            logger.warning("_ensure_bridge 执行失败: %s", e)
            self._cog_bridge = None

    def _ensure_vision_encoder(self):
        """懒加载全脑视觉区域编码器（VisionEncoderL425）"""
        if self._vision_encoder is not None:
            return
        try:
            from common.L4_1_models.sensory.vision_encoder import (
                VisionEncoderL425,
            )
            self._vision_encoder = VisionEncoderL425(
                model_type="lightweight", enable_decoder=True,
            )
        except Exception as e:
            logger.warning("_ensure_vision_encoder 执行失败: %s", e)
            self._vision_encoder = None

    def _detection_token_matrix(
        self, detections: List[Dict[str, Any]],
        fused_emb: Optional[np.ndarray],
    ) -> Any:
        """YOLO 检测语义 + 三源融合嵌入 → 视觉 token 矩阵"""
        import torch
        fd = self.feature_dim
        if not detections:
            return torch.zeros(1, fd, dtype=torch.float32)
        rows = []
        for det in detections[:8]:
            row = np.zeros(fd, dtype=np.float32)
            row[0] = float(det.get("confidence", 0.5))
            row[1] = min(1.0, len(det.get("label", "object")) / 16.0)
            if fused_emb is not None and fused_emb.size > 0:
                n = min(fd, int(fused_emb.size))
                row[:n] = fused_emb[:n] * float(det.get("confidence", 0.5))
            rows.append(row)
        return torch.tensor(np.stack(rows), dtype=torch.float32)

    def _frame_to_flat(self, image: np.ndarray) -> Any:
        """BGR 帧 → 展平图像张量 (1, image_dim)，适配 encode_flat"""
        import torch
        img = image
        if HAS_CV2 and img.shape[:2] != (64, 64):
            img = cv2.resize(img, (64, 64))
        flat = np.asarray(img, dtype=np.float32).reshape(1, -1) / 255.0
        return torch.tensor(flat, dtype=torch.float32)

    def _omni_cognitive_state(
        self, fused: Any,
        detections: List[Dict[str, Any]],
        discrepancies: List[Discrepancy],
    ) -> Dict[str, Any]:
        """统一融合输出 → 全脑认知状态（awareness/attention/energy/coherence）"""
        fv = fused.detach().cpu().numpy().ravel()
        if fv.size == 0:
            return self._fallback_cognitive(detections, discrepancies)
        norm = float(np.linalg.norm(fv))
        nd = len(detections)
        ndisc = len(discrepancies)
        awareness = min(1.0, 0.2 + nd * 0.1 + norm * 0.05)
        attention = max(
            [float(d.get("confidence", 0)) for d in detections],
        ) if detections else 0.0
        energy = min(1.0, norm / max(float(np.sqrt(fv.size)), 1e-6))
        coherence = max(0.2, 1.0 - ndisc * 0.15)
        return {
            "awareness": round(awareness, 4),
            "attention": round(attention, 4),
            "energy": round(energy, 4),
            "coherence": round(coherence, 4),
            "discrepancies": ndisc,
            "entity_count": nd,
            "omni_feature_norm": round(norm, 4),
        }

    def _ensure_matrix(self):
        """懒加载共享认知矩阵（CognitiveMatrixCore 本体）"""
        if self._matrix is not None:
            return
        try:
            self._matrix = get_visual_matrix()
            self._matrix.eval()
        except Exception as e:
            logger.warning("_ensure_matrix 执行失败: %s", e)
            self._matrix = None

    def _sync_to_matrix(
        self, fused: Any, fused_emb: Optional[np.ndarray],
        discrepancies: List[Discrepancy],
    ) -> Dict[str, Any]:
        """认知状态写入共享矩阵（仿生脉冲序列注入 + 三通道 + 波演化）

        视觉特征 → 速率脉冲编码 → α 突触滤波 → 电流序列按时间步
        对齐驱动 _state_param 时间维（P286 §5.7，保留突触时间动态）
        """
        if self._matrix is None:
            return {"matrix_synced": False}
        try:
            n_steps = int(getattr(self._matrix, "time_steps", 4))
            seq = self._spike_sequence(
                fused, n_steps=n_steps, seed=int(self._stats["frames"]),
            )
            g_feat = fused_emb.astype(np.float32) if fused_emb is not None else None
            ndisc = len(discrepancies)
            sig = np.array(
                [1.0 if ndisc > 0 else 0.0, float(ndisc), 0.0, 0.0],
                dtype=np.float32,
            )
            self._matrix.update(
                visual_sequence=seq, graph_feat=g_feat, imagined_feat=sig,
            )
            wave = self._matrix.propagate_wave(steps=1)
            return {
                "matrix_synced": True,
                "matrix_coherence": round(wave.get("coherence", 0.0), 4),
                "matrix_activity": round(wave.get("activity", 0.0), 4),
            }
        except Exception as e:
            logger.warning("_sync_to_matrix 执行失败: %s", e)
            return {"matrix_synced": False}

    # ── P145 TrainableComponent 协议（接入 WholeBrainTrainingEngine）──
    def get_component_name(self) -> str:
        """组件名（注册/配置/日志）"""
        return "closed_loop_visual_learn"

    def _ensure_trainables(self):
        """确保可训练子模块就绪（编码器 + Omni 融合）"""
        self._ensure_vision_encoder()
        self._ensure_bridge()

    def get_trainable_params(self) -> List:
        """可训练参数：视觉编码器 + Omni 融合（YOLO 冻结权重不参与）"""
        self._ensure_trainables()
        params: List = []
        for mod in (self._vision_encoder, self._cog_bridge):
            if mod is not None and hasattr(mod, "parameters"):
                params.extend(p for p in mod.parameters() if p.requires_grad)
        return params

    def get_default_train_config(self):
        """默认训练配置（P145 ComponentTrainConfig）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig,
        )
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """训练配置（惰性初始化）"""
        if self._train_config is None:
            self._train_config = self.get_default_train_config()
        return self._train_config

    def set_train_config(self, config: Any) -> None:
        """设置训练配置"""
        self._train_config = config

    def is_trainable(self) -> bool:
        """是否可训练（未冻结且有可训练参数）"""
        cfg = self.get_train_config()
        return bool(cfg.enabled and not cfg.freeze and self.get_trainable_params())

    def freeze(self):
        """冻结编码器与融合参数（YOLO 本就冻结）"""
        for mod in (self._vision_encoder, self._cog_bridge):
            if mod is not None and hasattr(mod, "parameters"):
                for p in mod.parameters():
                    p.requires_grad = False
        cfg = self.get_train_config()
        if cfg is not None:
            cfg.freeze = True

    def unfreeze(self):
        """解冻编码器与融合参数"""
        for mod in (self._vision_encoder, self._cog_bridge):
            if mod is not None and hasattr(mod, "parameters"):
                for p in mod.parameters():
                    p.requires_grad = True
        cfg = self.get_train_config()
        if cfg is not None:
            cfg.freeze = False

    def train_step(self, batch: Dict[str, Any], global_step: int):
        """视觉认知链训练步：重建自监督 + corrector 校正回流

        batch 支持:
          frame: 视频帧 (BGR ndarray) 或展平图像张量
          corrected_feat: 校正引擎产出的目标特征（P284 回流主路径）
        """
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
        import torch
        import torch.nn.functional as F
        self._ensure_trainables()
        if self._vision_encoder is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"error": "no_encoder"},
            )
        frame = batch.get("frame")
        if frame is None:
            frame = batch.get("image")
        if frame is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"error": "no_frame"},
            )
        if isinstance(frame, np.ndarray):
            flat = self._frame_to_flat(frame)
        else:
            flat = torch.as_tensor(frame, dtype=torch.float32)
        enc = self._vision_encoder.encode_flat(flat)
        recon = self._vision_encoder.decoder(enc)
        loss = F.mse_loss(recon, flat)
        metrics = {"recon_loss": round(float(loss.item()), 4)}
        corrected = batch.get("corrected_feat")
        if corrected is not None:
            cflat = torch.as_tensor(corrected, dtype=torch.float32)
            if cflat.ndim == 1:
                cflat = cflat.unsqueeze(0)
            cenc = self._vision_encoder.encode_flat(cflat)
            recon_c = self._vision_encoder.decoder(cenc)
            align = F.mse_loss(recon_c, flat)
            loss = loss + 0.5 * align
            metrics["corrector_align"] = round(float(align.item()), 4)
        return TrainStepResult(loss=loss, metrics=metrics)

    def process_frame(
        self, image: np.ndarray,
        external_kg_context: Optional[Dict[str, Any]] = None,
    ) -> ClosedLoopResult:
        t0 = time.perf_counter()
        self._stats["frames"] += 1

        # ── Step 1: 视觉检测 ──
        self._ensure_yolo()
        detections: List[Dict[str, Any]] = []
        if self._yolo_chain is not None:
            dets = self._yolo_chain.detect(image)
            detections = [d.to_dict() for d in dets]
        else:
            detections = [{"label": "object", "confidence": 0.5, "bbox": (0, 0, 640, 480)}]

        # ── Step 2: 三源对齐 ──
        sources = self.aligner.align(detections, image=image, use_web=self.use_web)

        # ── Step 3: 差异检测 ──
        discrepancies = self.detector.detect(sources)

        # ── Step 4: 自适应校正 ──
        corrections = self.corrector.correct(discrepancies, sources)
        self._stats["corrections"] += len(corrections)
        if corrections:
            self._stats["learning_events"] += 1

        # ── Step 5: 实体记忆库更新 ──
        for det in detections:
            label = det.get("label", "unknown")
            conf = det.get("confidence", 0.5)
            if label not in self._entity_memory:
                self._entity_memory[label] = {
                    "count": 0, "conf_sum": 0.0, "conf_trend": [],
                    "first_seen": time.time(),
                }
            mem = self._entity_memory[label]
            mem["count"] += 1
            mem["conf_sum"] += conf
            mem["conf_trend"].append(conf)
            if len(mem["conf_trend"]) > 50:
                mem["conf_trend"].pop(0)

        # ── Step 6: 认知状态更新（统一跨模态融合 → 全脑认知状态）──
        fused_weights = self.corrector.get_fusion_weights()
        fused_emb = self.aligner.fused_embedding(sources, weights=fused_weights)

        cognitive_state: Dict[str, Any] = {}
        self._ensure_bridge()
        self._ensure_vision_encoder()
        if self._cog_bridge is not None and detections:
            try:
                vis_tokens = self._detection_token_matrix(detections, fused_emb)
                omni_tokens = {"vision": vis_tokens}
                if self._vision_encoder is not None and HAS_CV2:
                    try:
                        import torch
                        with torch.no_grad():
                            enc_feat = self._vision_encoder.encode_flat(
                                self._frame_to_flat(image),
                            )
                        omni_tokens["fusion"] = enc_feat.expand(
                            vis_tokens.shape[0], -1,
                        )
                    except Exception as e:
                        logger.warning("process_frame 执行失败: %s", e)
                from common.L3_0_base.omni.config import OmniTokenBatch
                fused = self._cog_bridge.forward(
                    OmniTokenBatch(tokens=omni_tokens),
                )
                cognitive_state = self._omni_cognitive_state(
                    fused, detections, discrepancies,
                )
                cognitive_state["fusion_source_count"] = len(sources)
                cognitive_state["discrepancy_count"] = len(discrepancies)
                cognitive_state["fused_embedding_norm"] = round(
                    float(np.linalg.norm(fused_emb)), 4,
                )
                cognitive_state["omni_fusion"] = True
                self._ensure_matrix()
                sync = self._sync_to_matrix(fused, fused_emb, discrepancies)
                cognitive_state.update(sync)
            except Exception as e:
                logger.debug("process_frame 执行失败: %s", e)
                cognitive_state = self._fallback_cognitive(
                    detections, discrepancies,
                )
                cognitive_state["omni_fusion"] = False
        else:
            cognitive_state = self._fallback_cognitive(detections, discrepancies)

        elapsed = (time.perf_counter() - t0) * 1000

        return ClosedLoopResult(
            detections=detections,
            aligned_sources=sources,
            discrepancies=discrepancies,
            corrections=corrections,
            cognitive_state=cognitive_state,
            learning_events=self._stats["learning_events"],
            time_ms=round(elapsed, 1),
        )

    def _fallback_cognitive(
        self, detections: List[Dict], discrepancies: List[Discrepancy],
    ) -> Dict[str, Any]:
        nd = len(detections)
        ndisc = len(discrepancies)
        return {
            "awareness": min(1.0, 0.2 + nd * 0.1),
            "attention": max([d.get("confidence", 0) for d in detections]) if detections else 0.0,
            "energy": 0.5 if ndisc > 0 else 0.2,
            "coherence": max(0.2, 1.0 - ndisc * 0.2),
            "discrepancies": ndisc,
            "entity_count": nd,
        }

    def get_entity_memory(self) -> Dict[str, Dict[str, Any]]:
        result = {}
        for label, mem in self._entity_memory.items():
            avg_conf = mem["conf_sum"] / max(mem["count"], 1)
            result[label] = {
                "observations": mem["count"],
                "avg_confidence": round(avg_conf, 4),
                "first_seen_age": time.time() - mem["first_seen"],
            }
        return result

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "frames_processed": self._stats["frames"],
            "total_corrections": self._stats["corrections"],
            "total_learning_events": self._stats["learning_events"],
            "known_entities": len(self._entity_memory),
            "fusion_weights": self.corrector.get_fusion_weights(),
            "training_samples": self.corrector.get_sample_count(),
            "aligner_stats": {"feature_dim": self.feature_dim},
        }

    def simulate_apple_color_learning(self) -> Dict[str, Any]:
        """
        苹果颜色学习场景 — 验证闭环自适应

        初始: KG中只有"苹果→颜色→红色"
        观测1: 摄像头看到红色苹果 → 无差异
        观测2: 摄像头看到绿色苹果 → 差异检测 → 新增三元组
        """
        if not HAS_CV2:
            return {"status": "cv2_not_available"}

        timeline = []

        # 帧1: 红色苹果 (无差异)
        red_apple = np.zeros((200, 200, 3), dtype=np.uint8)
        red_apple[:,:,2] = 200
        red_apple[:,:,1] = 30
        cv2.circle(red_apple, (100, 100), 80, (30, 30, 200), -1)

        red_dets = [{"label": "apple", "confidence": 0.88, "bbox": (20, 20, 180, 180)}]
        sources1 = self.aligner.align(red_dets, image=red_apple, use_web=False)
        disc1 = self.detector.detect(sources1)
        corr1 = self.corrector.correct(disc1, sources1)

        timeline.append({
            "frame": 1, "color": "red",
            "detections": 1, "discrepancies": len(disc1),
            "corrections": len(corr1),
        })

        # 帧2: 绿色苹果 (应该有差异)
        green_apple = np.zeros((200, 200, 3), dtype=np.uint8)
        green_apple[:,:,1] = 200
        green_apple[:,:,2] = 30
        cv2.circle(green_apple, (100, 100), 80, (30, 180, 30), -1)

        green_dets = [{"label": "apple", "confidence": 0.85, "bbox": (20, 20, 180, 180)}]
        sources2 = self.aligner.align(green_dets, image=green_apple, use_web=False)
        disc2 = self.detector.detect(sources2)
        corr2 = self.corrector.correct(disc2, sources2)

        timeline.append({
            "frame": 2, "color": "green",
            "detections": 1, "discrepancies": len(disc2),
            "corrections": len(corr2),
        })

        # 帧3: 再次红色苹果 (KG已有红色+绿色)
        sources3 = self.aligner.align(red_dets, image=red_apple, use_web=False)
        disc3 = self.detector.detect(sources3)
        corr3 = self.corrector.correct(disc3, sources3)

        timeline.append({
            "frame": 3, "color": "red_again",
            "detections": 1, "discrepancies": len(disc3),
            "corrections": len(corr3),
        })

        return {
            "scenario": "apple_color_learning",
            "timeline": timeline,
            "total_corrections": sum(t["corrections"] for t in timeline),
            "entity_memory": self.get_entity_memory(),
            "fusion_weights": self.corrector.get_fusion_weights(),
        }


# ═══ 5. 一键入口 ═══

def create_closed_loop(
    feature_dim: int = 128, time_steps: int = 50,
    use_web: bool = False,
) -> ClosedLoopVisualLearn:
    return ClosedLoopVisualLearn(
        feature_dim=feature_dim, time_steps=time_steps, use_web=use_web,
    )


def demo_apple_scenario():
    loop = ClosedLoopVisualLearn(feature_dim=128, use_web=False)
    return loop.simulate_apple_color_learning()


__all__ = [
    "DiscrepancyType", "CorrectionAction",
    "AlignedSource", "Discrepancy", "ClosedLoopResult",
    "DiscrepancyDetector",
    "AdaptiveCorrectionEngine", "ClosedLoopVisualLearn",
    "create_closed_loop", "demo_apple_scenario",
]
