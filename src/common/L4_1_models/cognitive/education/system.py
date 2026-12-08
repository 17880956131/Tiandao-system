# -*- coding: utf-8 -*-
"""
认知教育系统 - 多模态感知 → 认知想象 → 概念输出 → 反馈学习
整合现有模块: 摄像头 + 认知矩阵 + 知识图谱 + 想象 + 学习
"""
from common.L3_0_base import BaseModule
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from collections import deque

# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_1_models.matrix import create_matrix_component
import logging
_logger = logging.getLogger(__name__)

_DEFAULT_CONCEPTS: Dict[str, Dict[str, Any]] = {
    "apple": {
        "category": "fruit", "color": "red/green", "shape": "round",
        "related": ["fruit", "red", "round", "vitamin", "health", "newton", "tree"],
        "description_cn": "苹果是一种圆形水果，红色或绿色，酸甜多汁。",
        "description_en": "An apple is a round fruit, red or green, sweet and juicy."
    },
    "laptop": {
        "category": "electronics", "color": "silver", "shape": "rectangular",
        "related": ["technology", "keyboard", "screen", "internet", "work"],
        "description_cn": "电脑是一种电子计算设备，用于工作、学习和娱乐。",
        "description_en": "A computer is an electronic device for work, study and entertainment."
    },
    "cat": {
        "category": "animal", "color": "various", "shape": "quadruped",
        "related": ["pet", "meow", "furry", "mouse", "sleep"],
        "description_cn": "猫是一种常见宠物，独立优雅，喜欢清洁。",
        "description_en": "A cat is a common pet, independent and elegant."
    },
    "book": {
        "category": "object", "color": "various", "shape": "rectangular",
        "related": ["reading", "knowledge", "paper", "library", "study"],
        "description_cn": "书是知识的载体，记录文字和信息，供人阅读学习。",
        "description_en": "A book carries knowledge, recording text for reading and learning."
    },
    "hand": {
        "category": "body_part", "color": "skin", "shape": "five_fingers",
        "related": ["human", "touch", "grab", "gesture", "write", "play"],
        "description_cn": "手是人类最重要的器官之一，用于抓握、触感和操作。",
        "description_en": "The hand is one of the most important human organs."
    },
}


class ConceptKnowledge(BaseModule):
    """概念知识库 - 存储和检索概念信息"""

    def __init__(self):
        self.concepts: Dict[str, Dict[str, Any]] = {}
        self.concept_to_idx: Dict[str, int] = {}
        self.idx_to_concept: Dict[int, str] = {}
        self.next_idx: int = 0
        self.association_matrix = np.zeros((500, 500), dtype=np.float32)
        self._init_defaults()

    def _init_defaults(self):
        for name, attrs in _DEFAULT_CONCEPTS.items():
            self.add_concept(name, attrs)

    def add_concept(self, name: str, attributes: Dict[str, Any]):
        self.concepts[name] = attributes
        if name not in self.concept_to_idx:
            self.concept_to_idx[name] = self.next_idx
            self.idx_to_concept[self.next_idx] = name
            self.next_idx += 1

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self.concepts.get(name)

    def associate(self, concept: str, depth: int = 2) -> List[Tuple[str, float]]:
        """概念联想 - 返回相关概念及关联强度"""
        info = self.concepts.get(concept)
        if not info:
            return []

        results: List[Tuple[str, float]] = []
        related = info.get("related", [])
        for i, rel in enumerate(related):
            strength = 1.0 / (i + 1)
            results.append((rel, strength))
            if depth > 1:
                sub = self.concepts.get(rel)
                if sub:
                    for j, sub_rel in enumerate(sub.get("related", [])[:2]):
                        if sub_rel not in [r for r, _ in results]:
                            results.append((sub_rel, strength * 0.5 / (j + 1)))
        return results

    def generate_description(self, concept: str, lang: str = "cn") -> str:
        """生成概念描述"""
        info = self.concepts.get(concept)
        if info:
            return info.get(f"description_{lang}", info.get("description_cn", ""))
        return f"这是一个{concept}。"

    def learn_from_observation(self, concept: str, visual_features: np.ndarray):
        """从观察中学习新概念"""
        if concept not in self.concepts:
            self.add_concept(concept, {
                "category": "observed",
                "color": self._infer_color(visual_features),
                "shape": self._infer_shape(visual_features),
                "related": ["observed", "new"],
                "description_cn": f"观察到的{concept}。",
                "description_en": f"An observed {concept}."
            })

    @staticmethod
    def _infer_color(features: np.ndarray) -> str:
        colors = ["red", "blue", "green", "yellow", "dark", "bright"]
        return colors[int(np.argmax(features[:6])) % len(colors)]

    @staticmethod
    def _infer_shape(features: np.ndarray) -> str:
        shapes = ["round", "rectangular", "irregular"]
        return shapes[int(np.argmax(np.abs(features[6:9]))) % len(shapes)]


class SimpleObjectDetector(BaseModule):
    """简化的物体检测器 - 基于颜色和形状特征"""

    def __init__(self):
        self.default_concepts = list(_DEFAULT_CONCEPTS.keys())

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """检测画面中的物体, 返回概念列表及置信度"""
        if frame is None:
            return []

        results: List[Dict[str, Any]] = []
        try:
            import cv2
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, w = frame.shape[:2]

            red_lower1 = np.array([0, 50, 50])
            red_upper1 = np.array([10, 255, 255])
            red_lower2 = np.array([170, 50, 50])
            red_upper2 = np.array([180, 255, 255])
            red_mask = cv2.inRange(hsv, red_lower1, red_upper1) | cv2.inRange(hsv, red_lower2, red_upper2)
            red_ratio = float(np.sum(red_mask > 0) / (h * w))

            green_lower = np.array([40, 50, 50])
            green_upper = np.array([80, 255, 255])
            green_mask = cv2.inRange(hsv, green_lower, green_upper)
            green_ratio = float(np.sum(green_mask > 0) / (h * w))

            blue_lower = np.array([100, 50, 50])
            blue_upper = np.array([130, 255, 255])
            blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
            float(np.sum(blue_mask > 0) / (h * w))

            if red_ratio > 0.08 or green_ratio > 0.08:
                results.append({"concept": "apple", "confidence": max(red_ratio, green_ratio) * 5})

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 5000:
                    continue
                approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                if len(approx) >= 4:
                    results.append({"concept": "laptop", "confidence": min(area / 50000, 0.9)})
                    break

            if not results:
                results.append({"concept": "unknown", "confidence": 0.2})

        except ImportError as e:
            _logger.debug("detect 执行失败: %s", e)
            results.append({"concept": "unknown", "confidence": 0.2})

        return results


class CognitiveEducationSystem(BaseModule):
    """认知教育系统 - 看→识别→想象→联想→描述→输出→学习

    整合现有模块:
    - RealTimeVisionEncoder: 实时视觉特征提取
    - SceneKnowledgeGraph: 场景知识图谱
    - LightweightImageGenerator: 想象画面生成
    - MultimodalCognitiveMatrix: 多模态认知矩阵
    - FeedbackLearningSystem: 反馈学习系统
    """

    def __init__(self, feature_dim: int = 256, entity_dim: int = 64,
                 relation_dim: int = 32, state_dim: int = 128, action_dim: int = 5):
        self.feature_dim = feature_dim
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        self.action_dim = action_dim

        # v2.0: 配置驱动工厂，消除硬编码变体接线
        self.vision_encoder = create_matrix_component(
            "real_time_vision_encoder", feature_dim=feature_dim)
        self.detector = SimpleObjectDetector()
        self.knowledge = ConceptKnowledge()
        self.scene_kg = create_matrix_component(
            "scene_knowledge_graph", entity_dim=entity_dim, relation_dim=relation_dim)
        self.image_generator = create_matrix_component(
            "lightweight_image_generator", latent_dim=64)

        self.cognitive_matrix = create_matrix_component(
            "multimodal_cognitive_matrix",
            time_steps=10, entity_dim=entity_dim,
            relation_dim=relation_dim, state_dim=state_dim
        )

        cognitive_dim = entity_dim * relation_dim * state_dim
        self.learning_system = create_matrix_component(
            "feedback_learning_system",
            cognitive_dim=cognitive_dim, action_dim=action_dim
        )

        self.running = False
        self.experience_history: deque = deque(maxlen=1000)
        self.step_count = 0
        self.total_feedback = 0.0

    def process(self, frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """核心认知处理: 看到 → 识别 → 想象 → 联想 → 描述"""
        self.step_count += 1

        visual_features = self.vision_encoder.extract_features(frame)

        detections = self.detector.detect(frame) if frame is not None else [
            {"concept": "unknown", "confidence": 0.3}
        ]
        top_detection = detections[0] if detections else {"concept": "unknown", "confidence": 0.1}
        concept = top_detection["concept"]
        confidence = float(top_detection["confidence"])

        scene_objects: List[Dict[str, Any]] = []
        if frame is not None and concept != "unknown":
            h, w = frame.shape[:2]
            scene_objects.append({
                "name": concept,
                "bbox": [w//4, h//4, 3*w//4, 3*h//4],
                "area": w * h // 4
            })
        self.scene_kg.update_from_scene(scene_objects)
        graph_features = self.scene_kg.get_graph_embedding()

        imagined_latent = self.image_generator.encode_visual_to_latent(
            visual_features[:self.image_generator.latent_dim]
        )
        imagined_image = self.image_generator.generate(imagined_latent)

        self.cognitive_matrix.update(
            visual_features[:self.entity_dim],
            graph_features[:self.relation_dim],
            imagined_latent[:self.state_dim]
        )

        associations = self.knowledge.associate(concept, depth=2)
        description_cn = self.knowledge.generate_description(concept, "cn")

        cognitive_state = self.cognitive_matrix.get_current_state()
        action_scores = self.learning_system.forward(cognitive_state)
        action = int(np.argmax(action_scores))

        imagination_loss = self.image_generator.compute_imagination_loss(
            visual_features[:self.image_generator.latent_dim], imagined_latent
        )

        return {
            "concept": concept,
            "confidence": confidence,
            "associations": associations,
            "description_cn": description_cn,
            "visual_features": visual_features,
            "graph_features": graph_features,
            "imagined_image": imagined_image,
            "imagined_latent": imagined_latent,
            "cognitive_state": cognitive_state,
            "imagination_loss": float(imagination_loss),
            "action": action,
            "action_scores": action_scores,
            "detections": detections,
            "step": self.step_count,
        }

    def learn_from_feedback(self, result: Dict[str, Any], feedback: float = 0.0):
        """从反馈信号中学习: 强化概念关联 + 更新认知矩阵"""
        self.total_feedback += feedback

        cognitive_state = result["cognitive_state"]
        next_state = cognitive_state

        reward = float(np.clip(
            feedback - result["imagination_loss"] * 0.1, -1.0, 1.0
        ))

        self.learning_system.learn_from_feedback(
            cognitive_state, result["action"], reward, next_state
        )

        if feedback > 0.3:
            concept = result["concept"]
            info = self.knowledge.concepts.get(concept, {})
            info["last_feedback"] = time.time()
            info["feedback_count"] = info.get("feedback_count", 0) + 1

        self.experience_history.append({
            "concept": result["concept"],
            "feedback": feedback,
            "associations": result["associations"],
            "timestamp": time.time()
        })

        return {
            "reward": reward,
            "total_feedback": self.total_feedback,
            "memory_size": len(self.experience_history),
            "learning_metrics": self.learning_system.get_metrics()
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "steps": self.step_count,
            "known_concepts": len(self.knowledge.concepts),
            "total_feedback": round(self.total_feedback, 2),
            "experience_count": len(self.experience_history),
            "kg_entities": self.scene_kg.get_stats()["entity_count"],
            "kg_relations": self.scene_kg.get_stats()["relation_count"],
            "learning_metrics": self.learning_system.get_metrics(),
            "running": self.running,
        }

    def get_cognitive_state(self) -> np.ndarray:
        return self.cognitive_matrix.get_current_state()


def detect_concept_from_frame(frame: np.ndarray) -> Tuple[str, float]:
    """快速单帧概念检测"""
    detector = SimpleObjectDetector()
    results = detector.detect(frame)
    if results:
        return results[0]["concept"], float(results[0]["confidence"])
    return "unknown", 0.0


def imagine_and_describe(concept: str) -> Dict[str, Any]:
    """给定概念，返回想象和描述"""
    knowledge = ConceptKnowledge()
    associations = knowledge.associate(concept, depth=2)
    description = knowledge.generate_description(concept, "cn")
    return {
        "concept": concept,
        "associations": associations,
        "description": description,
    }


def create_multimodal_education_system(
    camera_id: int = 0,
    use_microphone: bool = True,
    use_touchpad: bool = True,
) -> Dict[str, Any]:
    """一键创建完整多模态认知教育系统——摄像头+麦克风+触摸板+扬声器+认知处理

    返回 dict:
      - sensor_hub: MultimodalSensorHub (start_all/poll/say/stop_all)
      - education  : CognitiveEducationSystem (process/learn_from_feedback)
      - run_loop   : callable → 运行主循环

    使用方式:
      system = create_multimodal_education_system()
      system["sensor_hub"].start_all()
      result = system["education"].process(frame)
      system["sensor_hub"].say(result["description_cn"])
    """
    # [修复 2026-08-17 懒加载死引用] .multimodal_sensors 无实现 → 真实落点
    from common.L4_1_models.sensory.variants.multimodal_sensors import MultimodalSensorHub

    sensor_hub = MultimodalSensorHub(
        camera_id=camera_id,
        use_microphone=use_microphone,
        use_touchpad=use_touchpad
    )
    sensor_hub.start_all()

    education = CognitiveEducationSystem()

    if sensor_hub._cam_ok:
        status = sensor_hub.get_status()
        print(f"[System] 摄像头: {'OK' if status['camera_ok'] else 'FAIL'}, "
              f"麦克风: {'OK' if status['microphone_ok'] else 'OFF'}, "
              f"触摸板: {'OK' if status['touchpad_ok'] else 'OFF'}")

    return {
        "sensor_hub": sensor_hub,
        "education": education,
        "run_loop": lambda: _run_multimodal_loop(sensor_hub, education),
    }


def _run_multimodal_loop(sensor_hub, education):
    """主运行循环——实时采集→认知处理→语音输出→反馈学习"""
    import cv2
    print("多模态认知教育系统运行中... 按 q 退出")
    try:
        while True:
            if sensor_hub._cam_ok:
                frame = sensor_hub.camera.capture_frame()
                if frame is None:
                    continue
            else:
                frame = None

            result = education.process(frame)

            if result["confidence"] > 0.3:
                sensor_hub.say(result["description_cn"])

            touch_x, touch_y = sensor_hub.touchpad.get_position() if sensor_hub.touchpad else (0, 0)
            feedback = 0.7 if sensor_hub.touchpad and sensor_hub.touchpad.is_pressed else 0.0
            education.learn_from_feedback(result, feedback)

            if frame is not None:
                cv2.putText(frame, f"{result['concept']} ({result['confidence']:.2f})",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, result["description_cn"][:60],
                           (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.imshow("多模态认知教育系统", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt as e:
        _logger.warning("_run_multimodal_loop 执行失败: %s", e)
    finally:
        sensor_hub.stop_all()
        cv2.destroyAllWindows()
        print("系统已关闭")


__all__ = [
    "ConceptKnowledge",
    "SimpleObjectDetector",
    "CognitiveEducationSystem",
    "detect_concept_from_frame",
    "imagine_and_describe",
    "create_multimodal_education_system",
]
