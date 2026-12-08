# -*- coding: utf-8 -*-
"""
VisualPerceptionAdapter — YOLO 视觉识别 + 认知桥接

将 YOLO 目标检测接入天道系统:
  摄像头(HardwareRegistry驱动) → YOLO检测 → 概念映射 → 
  认知波值学习(ConceptWaveEncoder) → 输出验证 → 自然语言

不是硬编码 cv2/YOLO——通过 HardwareRegistry 获取设备驱动。

YOLO 预训练权重作为初始概念种子:
  互联网级预训练 → 通用感知能力 → 系统一旦有了视觉 "知道" 这是苹果
  但 "这个苹果多重/多滑/多大" → 不来自 YOLO → 来自接触/传感器/运行时发现

集成点:
  摄像头  → reg.get("camera") 或 reg.get("yolo_vision")
  YOLO   → 通过 registry 驱动实例化，非直接 import
  概念桥 → 检测到的 class_name → concept → ConceptWaveEncoder.learn()

用法:

  from systems.tiandao.hardware.hardware_registry import HardwareRegistry
  from common.L5_0_core.visual_perception_adapter import VisualPerceptionAdapter

  reg = HardwareRegistry(); reg.scan()
  vp = VisualPerceptionAdapter(registry=reg)

  vp.load_model("yolov8n")                 # 加载 Nano 模型 (CPU 友好)
  detections = vp.detect_from_camera()      # 摄像头拍 + YOLO 检测
  concepts = vp.map_to_concepts(detections)  # YOLO类名→天道概念
  vp.learn_concepts(concepts)               # 波值学习
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L1_0_definitions.types.cognitive.visual_perception_types import VisualPerceptionResult
from common.L4_0_engines.cognitive.integrations.bridges.concept.wave import ConceptWaveBridge
from common.L4_0_engines.infra.validation.output_validator import OutputValidatorL4367

logger = logging.getLogger("VisualPerceptionAdapter")


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════

@dataclass
class DetectedObject:
    """YOLO 检测到的单个对象"""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    area_ratio: float = 0.0

    def to_concept(self) -> Tuple[str, float]:
        return self.class_name, self.confidence


# ═══════════════════════════════════════════════════════════════
# COCO 类别名 → 天道概念 映射表
# ═══════════════════════════════════════════════════════════════

COCO_TO_CONCEPT: Dict[str, str] = {
    "apple": "苹果", "orange": "橙子", "banana": "香蕉",
    "carrot": "胡萝卜", "broccoli": "西兰花", "pizza": "披萨",
    "cake": "蛋糕", "donut": "甜甜圈", "sandwich": "三明治",
    "hot dog": "热狗",
    "cup": "杯子", "bottle": "瓶子", "wine glass": "酒杯",
    "bowl": "碗", "fork": "叉子", "knife": "刀", "spoon": "勺子",
    "chair": "椅子", "couch": "沙发", "bed": "床",
    "dining table": "餐桌",
    "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "keyboard": "键盘", "cell phone": "手机", "remote": "遥控器",
    "book": "书", "clock": "时钟", "scissors": "剪刀",
    "teddy bear": "泰迪熊",
    "person": "人", "dog": "狗", "cat": "猫",
    "bird": "鸟", "horse": "马", "sheep": "羊", "cow": "牛",
    "car": "汽车", "motorcycle": "摩托车", "bicycle": "自行车",
    "bus": "公交", "truck": "卡车",
    "backpack": "背包", "umbrella": "雨伞", "handbag": "手提包",
    "suitcase": "行李箱", "tie": "领带",
    "sports ball": "球", "frisbee": "飞盘", "baseball bat": "球棒",
    "baseball glove": "手套", "skateboard": "滑板", "tennis racket": "网球拍",
    "kite": "风筝", "surfboard": "冲浪板",
    "vase": "花瓶", "plant": "植物", "toilet": "马桶",
    "sink": "水槽", "refrigerator": "冰箱", "toaster": "烤面包机",
    "microwave": "微波炉", "oven": "烤箱",
}


# ═══════════════════════════════════════════════════════════════
# VisualPerceptionAdapter
# ═══════════════════════════════════════════════════════════════

class VisualPerceptionAdapter(BaseModule):
    """YOLO 视觉感知适配器

    不硬编码 cv2/YOLO——通过 HardwareRegistry 获取驱动。
    """

    def __init__(self, registry=None, model_name: str = None,
                  weight_registry=None):
        if model_name is None:
            model_name = configuration_get('models', 'default_vision_model', default='yolov8n')
        self._registry = registry
        self._model_name = model_name
        self._model = None
        self._loaded = False
        self._concept_bridge = None
        self._output_validator = None
        self._weight_registry = weight_registry  # WeightRegistry 实例

    @property
    def concept_bridge(self):
        if self._concept_bridge is None:
            self._concept_bridge = ConceptWaveBridge()
        return self._concept_bridge

    @property
    def output_validator(self):
        if self._output_validator is None:
            self._output_validator = OutputValidatorL4367()
        return self._output_validator

    # ── 模型加载 ─────────────────────────────────────────────

    def load_model(self, model_name: str = "yolov8n") -> bool:
        self._model_name = model_name
        if not model_name.endswith(".pt"):
            model_name = model_name + ".pt"
        model_path = self._resolve_weights(model_name)
        if model_path is None:
            logger.warning("YOLO %s 未找到, 跳过加载", model_name)
            return False
        try:
            from ultralytics import YOLO
            self._model = YOLO(model_path)
            self._loaded = True
            logger.info("YOLO模型加载: %s", model_path)
            return True
        except ImportError as e:
            logger.debug("load_model 执行失败: %s", e)
            logger.warning("ultralytics 未安装")
            return False
        except Exception as e:
            logger.warning("YOLO加载失败: %s", str(e)[:80])
            return False

    def _resolve_weights(self, model_name: str) -> str:
        if self._weight_registry is not None:
            resolved = self._weight_registry.resolve_model("yolo",
                                                            preferred=model_name)
            if resolved:
                return resolved
        if os.path.exists(model_name):
            return os.path.abspath(model_name)
        search_paths = [
            os.path.join(str(PROJECT_ROOT), "data", "models", "yolo", "weights"),
            os.path.join(str(PROJECT_ROOT), "data", "weights"),
        ]
        for base in search_paths:
            candidate = os.path.join(base, model_name)
            if os.path.exists(candidate) and self._is_valid_checkpoint(candidate):
                return os.path.abspath(candidate)
        return None

    @staticmethod
    def _is_valid_checkpoint(path: str) -> bool:
        try:
            return os.path.getsize(path) > 1024
        except OSError as e:
            logger.warning("_is_valid_checkpoint 执行失败: %s", e)
            return False

    # ── 目标检测 ─────────────────────────────────────────────

    def detect(self, frame: np.ndarray,
                conf_threshold: float = 0.25,
                ) -> List[DetectedObject]:
        """对单帧图像运行 YOLO 检测

        Returns:
          检测到的对象列表 (类名、置信度、bbox、中心坐标、面积比)
        """
        if not self._loaded or self._model is None:
            return []

        # 形状契约归一化：detect 只接受 HWC（BGR/RGB）。传感器池/帧缓冲可能
        # 给出 CHW（含 torch.Tensor），此处统一转 HWC numpy，避免 YOLO BCHW 报错。
        if hasattr(frame, "detach"):  # torch.Tensor → numpy
            frame = frame.detach().cpu().numpy()
        if frame.ndim == 3:
            _sh = frame.shape
            if _sh[0] in (1, 3) and _sh[2] not in (1, 3):
                # CHW → HWC
                frame = np.transpose(frame, (1, 2, 0))
            if frame.shape[2] == 1:  # 单通道 → 三通道
                frame = np.repeat(frame, 3, axis=2)

        h, w = frame.shape[:2]
        img_area = h * w

        results = self._model(frame, conf=conf_threshold, verbose=False)

        objects: List[DetectedObject] = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                class_name = self._model.names.get(cls_id, "unknown")
                area = (x2 - x1) * (y2 - y1)
                obj = DetectedObject(
                    class_name=class_name,
                    confidence=round(conf, 3),
                    bbox=(x1, y1, x2, y2),
                    center=(round(cx, 3), round(cy, 3)),
                    area_ratio=round(area / max(img_area, 1), 4),
                )
                objects.append(obj)

        objects.sort(key=lambda o: o.confidence, reverse=True)
        return objects

    def detect_from_camera(self,
                            conf_threshold: float = 0.25,
                            ) -> VisualPerceptionResult:
        """从摄像头拍一帧，运行 YOLO 检测

        通过 HardwareRegistry 获取摄像头驱动。
        """
        t0 = time.perf_counter()
        frame = self._capture_frame()
        shape = frame.shape if frame is not None else (0, 0, 0)

        if frame is None:
            return VisualPerceptionResult(
                frame_shape=shape,
                detection_count=0,
                objects=[],
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        objects = self.detect(frame, conf_threshold=conf_threshold)
        return VisualPerceptionResult(
            frame_shape=shape,
            detection_count=len(objects),
            objects=objects,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    def _capture_frame(self) -> Optional[np.ndarray]:
        """通过 UnifiedSensorPool 获取摄像头帧（禁止直接打开摄像头）"""
        cam = None
        if self._registry:
            cam = self._registry.get("camera")

        if cam is not None:
            if hasattr(cam, "read"):
                ret, frame = cam.read()
                if ret and frame is not None:
                    return frame
            if hasattr(cam, "read_frame"):
                frame = cam.read_frame()
                if frame is not None:
                    return frame

        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            sf = UnifiedSensorPool.get_instance().get_latest("camera/rgb")
            if sf is not None and sf.data is not None:
                return sf.data
        except Exception as e:
            logger.warning("_capture_frame 执行失败: %s", e)

        try:
            from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
            frame = CAMERA_EYE._frame_buffer
            if frame is not None and frame.size > 0:
                return frame
        except Exception as e:
            logger.warning("_capture_frame 执行失败: %s", e)

        return None

    # ── 概念映射 ─────────────────────────────────────────────

    def map_to_concepts(self,
                         objects: List[DetectedObject],
                         ) -> List[Tuple[str, float, DetectedObject]]:
        """YOLO 检测结果 → 天道概念 (类名、置信度、对象)

        映射规则:
          1. COCO类名在映射表中 → 直接映射 (如 apple → 苹果)
          2. COCO类名不在表中 → 保留英文类名作为概念
        """
        concepts: List[Tuple[str, float, DetectedObject]] = []
        for obj in objects:
            cn_name = COCO_TO_CONCEPT.get(obj.class_name, obj.class_name)
            concepts.append((cn_name, obj.confidence, obj))
        return concepts

    def learn_concepts(self,
                        concepts: List[Tuple[str, float, DetectedObject]],
                        ) -> List[Dict[str, Any]]:
        """将检测到的概念写入认知波值学习器

        YOLO 提供的: 类名 + 置信度 → 初始概念种子
        不提供: μ, mg, 硬度 → 这些在接触后由 GripForceController 发现
        """
        bridge = self.concept_bridge
        wave_results: List[Dict[str, Any]] = []

        for cn_name, conf, obj in concepts:
            visual_vec = np.array([
                obj.area_ratio,
                obj.center[0], obj.center[1],
                conf,
            ] + [0.0] * 252, dtype=np.float32)
            wv = bridge.encoder.learn(cn_name, visual_vec)
            wave_results.append({
                "concept": cn_name,
                "yolo_class": obj.class_name,
                "confidence": conf,
                "wave_frequency": round(wv.frequency, 2),
                "wave_energy": round(wv.energy, 3),
                "exposure_count": wv.exposure_count,
                "source": wv.source,
            })

        return wave_results

    # ── 完整认知管线 ────────────────────────────────────────

    def perceive_and_learn(self,
                            conf_threshold: float = 0.25,
                            ) -> VisualPerceptionResult:
        """完整视觉感知管线: 拍→检测→映射→波值学习

        Returns:
          VisualPerceptionResult (含检测对象、概念、波值)
        """
        result = self.detect_from_camera(conf_threshold=conf_threshold)

        if result.objects:
            concepts = self.map_to_concepts(result.objects)
            result.concepts = [(c, f) for c, f, _ in concepts]
            result.wave_values = self.learn_concepts(concepts)

        return result

    def describe_scene(self,
                        result: VisualPerceptionResult,
                        ) -> str:
        """将视觉感知结果转为自然语言描述

        通过 ConceptWaveBridge 的语言桥生成。
        """
        if not result.objects:
            return "我没有看到任何东西。"

        top = result.objects[:5]
        parts = []

        for obj in top:
            cn = COCO_TO_CONCEPT.get(obj.class_name, obj.class_name)
            if obj.confidence > 0.5:
                parts.append("%s(置信度%.0f%%)" % (cn, obj.confidence * 100))
            else:
                parts.append("可能是一个%s" % cn)

        desc = "我看到: " + "、".join(parts)
        if len(result.objects) > 5:
            desc += " 以及其他%d个物体。" % (len(result.objects) - 5)

        return desc

    def verify_output(self, description: str,
                       concepts: List[str] = None) -> Dict[str, Any]:
        """对视觉描述进行输出验证"""
        val = self.output_validator
        fact = val.check_facts(description)
        sem = val.check_transformer_semantic(description)

        concept_str = concepts[0] if concepts else ""
        nn = val.check_unified_nn(description, concept=concept_str, energy=0.7)

        return {
            "passed": fact["ok"] and sem["ok"],
            "fact_ok": fact["ok"], "semantic_ok": sem["ok"],
            "state_match": nn["ok"],
            "description": description,
        }

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        return self._model_name


__all__ = [
    "VisualPerceptionAdapter", "VisualPerceptionResult",
    "DetectedObject", "COCO_TO_CONCEPT",
]
