# -*- coding: utf-8 -*-
"""
Multimodal Matrix Helper Components
[P168] Extracted from multimodal.py to control file size.
Contains: RealTimeVisionEncoder, SceneKnowledgeGraph, LightweightImageGenerator
"""

import torch
import torch.nn as nn
import logging
from common.L1_0_definitions.brand import get_logger
from common.L3_0_base import BaseModule
import importlib
_types_mod = importlib.import_module("common.L4_1_models.matrix.variants._types")
Experience = getattr(_types_mod, "Experience")
FusionResult = getattr(_types_mod, "FusionResult")
ModalityData = getattr(_types_mod, "ModalityData")
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
import numpy as np
import time
from typing import Dict, List, Tuple, Any, Optional
from common.L1_0_definitions.trainer_types import TrainStepResult
from collections import deque
logger = logging.getLogger("RealTimeVisionEncoder")
from common.L4_1_models.matrix.variants.multimodal_cognitive_matrix_trainable_mixin import (
    MultimodalCognitiveMatrixTrainableMixin,
)
from common.L4_1_models.matrix.variants.multimodal_fusion_trainable_mixin import (
    MultimodalFusionMultimodalTrainableMixin,
)
try:
    from common.L4_1_models.cognitive.multi.source.attention import MultiSourceFusion
except ImportError as e:
    logger.debug("multimodal_components 执行失败: %s", e)
    MultiSourceFusion = None


class RealTimeVisionEncoder(nn.Module, BaseModule):
    """实时视觉编码器 - 轻量级特征提取，适配集成显卡"""
    
    def __init__(self, feature_dim: int = 256, buffer_size: int = 10, layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        
        self.feature_dim = feature_dim
        self.buffer_size = buffer_size
        self.frame_buffer = deque(maxlen=buffer_size)
        
        try:
            import cv2
            self.cv2 = cv2
            self._has_cv2 = True
        except ImportError as e:
            logger.debug("__init__ 执行失败: %s", e)
            self._has_cv2 = False
        
        # 配置驱动的层构建（替代硬编码）
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={'feature_dim': feature_dim}
        )
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 当外部未提供配置时使用"""
        return [
            {
                'name': 'feature_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${feature_dim}',
                    'out_features': '${feature_dim}'
                }
            },
            {
                'name': 'feature_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${feature_dim}'
                }
            },
            {
                'name': 'feature_gate',
                'type': 'Linear',
                'args': {
                    'in_features': '${feature_dim}',
                    'out_features': '${feature_dim}'
                }
            }
        ]
    
    def forward(self, x):
        if x is None:
            raw_features = torch.randn(1, self.feature_dim)
        elif isinstance(x, np.ndarray):
            raw_features = torch.from_numpy(self.extract_features(x)).unsqueeze(0)
        else:
            raw_features = x
        
        projected = self.feature_projection(raw_features)
        gated = projected * torch.sigmoid(self.feature_gate(raw_features))
        normalized = self.feature_norm(gated)
        return normalized
    
    def extract_features(self, frame: Optional[np.ndarray] = None) -> np.ndarray:
        """从单帧提取特征向量"""
        if frame is None or not self._has_cv2:
            return np.random.randn(self.feature_dim).astype(np.float32)
        
        try:
            features = self._extract_opencv_features(frame)
        except Exception as e:
            logger.debug("extract_features 执行失败: %s", e)
            features = np.random.randn(self.feature_dim).astype(np.float32)
        
        self.frame_buffer.append(frame.copy() if frame is not None else None)
        return features.astype(np.float32)
    
    def _extract_opencv_features(self, frame: np.ndarray) -> np.ndarray:
        """使用OpenCV提取多模态视觉特征"""
        features = []
        
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        
        sift_feat = np.zeros(64, dtype=np.float32)
        try:
            sift = self.cv2.SIFT_create(nfeatures=50)
            _, descriptors = sift.detectAndCompute(gray, None)
            if descriptors is not None and len(descriptors) > 0:
                sift_feat = np.mean(descriptors, axis=0)[:64].astype(np.float32)
        except Exception as e:
            logger.debug("_extract_opencv_features 执行失败: %s", e)
            import traceback; import logging
            get_logger("cognitive_matrix_multimodal_loop").debug('skip: %s', traceback.format_exc()[-120:])
        features.extend(sift_feat)
        
        color_hist = np.zeros(96, dtype=np.float32)
        for i in range(3):
            hist = self.cv2.calcHist([frame], [i], None, [32], [0, 256]).flatten()
            hist = hist / (np.sum(hist) + 1e-8)
            color_hist[i*32:(i+1)*32] = hist.astype(np.float32)
        features.extend(color_hist)
        
        h, w = frame.shape[:2]
        layout_feat = np.zeros(12, dtype=np.float32)
        idx = 0
        for i in range(2):
            for j in range(2):
                patch = frame[i*h//2:(i+1)*h//2, j*w//2:(j+1)*w//2]
                layout_feat[idx:idx+3] = np.mean(patch, axis=(0, 1)).astype(np.float32)
                idx += 3
        features.extend(layout_feat)
        
        flow_feat = np.zeros(2, dtype=np.float32)
        if len(self.frame_buffer) > 1 and self.frame_buffer[-2] is not None:
            try:
                prev_gray = self.cv2.cvtColor(self.frame_buffer[-2], self.cv2.COLOR_BGR2GRAY)
                flow = self.cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                flow_feat = np.mean(np.abs(flow), axis=(0, 1)).astype(np.float32)
            except Exception as e:
                logger.debug("_extract_opencv_features 执行失败: %s", e)
                import traceback; import logging
                get_logger("cognitive_matrix_multimodal_loop").debug('skip: %s', traceback.format_exc()[-120:])
        features.extend(flow_feat)
        
        final_features = np.array(features, dtype=np.float32)
        if len(final_features) < self.feature_dim:
            final_features = np.pad(final_features, (0, self.feature_dim - len(final_features)))
        else:
            final_features = final_features[:self.feature_dim]
        
        return final_features.astype(np.float32)


class SceneKnowledgeGraph(BaseModule):
    """实时构建的场景知识图谱 - 存储实体、关系、属性"""
    
    def __init__(self, entity_dim: int = 64, relation_dim: int = 32):
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        
        self.entities: Dict[int, Dict[str, Any]] = {}
        self.relations: Dict[Tuple[int, str, int], float] = {}
        self.next_id = 0
        self.name_to_id: Dict[str, int] = {}
        
        self.relation_types = [
            "on", "under", "next_to", "contains", "inside",
            "above", "below", "left_of", "right_of", "part_of"
        ]
    
    def add_entity(self, name: str, embedding: Optional[np.ndarray] = None, 
                   bbox: Optional[List[int]] = None) -> int:
        """添加实体节点"""
        if name in self.name_to_id:
            entity_id = self.name_to_id[name]
            if embedding is not None:
                old_emb = self.entities[entity_id]['embedding']
                self.entities[entity_id]['embedding'] = 0.7 * old_emb + 0.3 * embedding
            if bbox is not None:
                self.entities[entity_id]['bbox'] = bbox
            return entity_id
        
        entity_id = self.next_id
        self.next_id += 1
        
        if embedding is None:
            embedding = np.random.randn(self.entity_dim).astype(np.float32)
        if bbox is None:
            bbox = [0, 0, 0, 0]
        
        self.entities[entity_id] = {
            'name': name,
            'embedding': embedding.astype(np.float32),
            'bbox': bbox,
            'first_seen': time.time(),
            'last_seen': time.time()
        }
        self.name_to_id[name] = entity_id
        return entity_id
    
    def add_relation(self, head: str, relation: str, tail: str, confidence: float = 1.0):
        """添加关系边"""
        if relation not in self.relation_types:
            return
        
        head_id = self.name_to_id.get(head)
        tail_id = self.name_to_id.get(tail)
        
        if head_id is None or tail_id is None:
            return
        
        key = (head_id, relation, tail_id)
        self.relations[key] = max(self.relations.get(key, 0), confidence)
    
    def get_graph_embedding(self) -> np.ndarray:
        """将知识图谱编码为向量 - 用于融合到认知矩阵"""
        if len(self.entities) == 0:
            return np.zeros(self.relation_dim, dtype=np.float32)
        
        entity_embs = [e['embedding'] for e in self.entities.values()]
        np.mean(entity_embs, axis=0)
        
        relation_matrix = np.zeros((len(self.relation_types), self.relation_dim), dtype=np.float32)
        for (h, r, t), weight in self.relations.items():
            r_idx = self.relation_types.index(r)
            head_emb = self.entities[h]['embedding'][:self.relation_dim]
            tail_emb = self.entities[t]['embedding'][:self.relation_dim]
            relation_matrix[r_idx] += weight * (head_emb + tail_emb)
        
        relation_agg = np.mean(relation_matrix, axis=0)
        
        return relation_agg.astype(np.float32)
    
    def update_from_scene(self, scene_objects: List[Dict[str, Any]]):
        """从场景检测结果更新知识图谱"""
        visual_embeddings = {}
        for obj in scene_objects:
            name = obj.get('name', 'unknown')
            bbox = obj.get('bbox', [0, 0, 0, 0])
            pos_emb = np.array([
                bbox[0] / 1920, bbox[1] / 1080,
                bbox[2] / 1920, bbox[3] / 1080
            ], dtype=np.float32)
            full_emb = np.pad(pos_emb, (0, self.entity_dim - 4))
            visual_embeddings[name] = full_emb
            self.add_entity(name, full_emb, bbox)
        
        for i, obj1 in enumerate(scene_objects):
            for j, obj2 in enumerate(scene_objects[i+1:], i+1):
                rel = self._infer_spatial_relation(obj1, obj2)
                if rel:
                    self.add_relation(obj1['name'], rel, obj2['name'], 0.8)
    
    def _infer_spatial_relation(self, obj1: Dict[str, Any], obj2: Dict[str, Any]) -> Optional[str]:
        """推断两个物体间的空间关系"""
        bbox1 = obj1.get('bbox', [0, 0, 0, 0])
        bbox2 = obj2.get('bbox', [0, 0, 0, 0])
        
        x1_c = (bbox1[0] + bbox1[2]) / 2
        y1_c = (bbox1[1] + bbox1[3]) / 2
        x2_c = (bbox2[0] + bbox2[2]) / 2
        y2_c = (bbox2[1] + bbox2[3]) / 2
        
        dx = x1_c - x2_c
        dy = y1_c - y2_c
        
        if abs(dx) < 50 and dy < -50:
            return "above"
        elif abs(dx) < 50 and dy > 50:
            return "below"
        elif dx < -50 and abs(dy) < 50:
            return "left_of"
        elif dx > 50 and abs(dy) < 50:
            return "right_of"
        
        return None
    
    def get_stats(self) -> Dict[str, int]:
        """获取知识图谱统计"""
        return {
            'entity_count': len(self.entities),
            'relation_count': len(self.relations)
        }


class LightweightImageGenerator(BaseModule):
    """轻量级图像生成器 - 用于想象和预测"""
    
    def __init__(self, latent_dim: int = 64, image_size: Tuple[int, int] = (64, 64)):
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        scale_in = np.sqrt(2.0 / latent_dim)
        scale_hidden = np.sqrt(2.0 / 256)
        scale_out = np.sqrt(2.0 / 512)
        
        self.decoder_weights = [
            np.random.randn(latent_dim, 256).astype(np.float32) * scale_in,
            np.random.randn(256, 512).astype(np.float32) * scale_hidden,
            np.random.randn(512, image_size[0] * image_size[1] * 3).astype(np.float32) * scale_out
        ]
    
    def encode_visual_to_latent(self, visual_features: np.ndarray) -> np.ndarray:
        """将视觉特征编码为隐空间向量"""
        latent = visual_features[:self.latent_dim].astype(np.float32)
        norm = np.linalg.norm(latent) + 1e-8
        return latent / norm
    
    def generate(self, latent_code: np.ndarray) -> np.ndarray:
        """从隐码生成图像"""
        x = latent_code.astype(np.float32)
        for w in self.decoder_weights:
            x = np.tanh(x @ w)
        img = x.reshape(self.image_size[0], self.image_size[1], 3)
        img = (img + 1) / 2
        return np.clip(img, 0, 1).astype(np.float32)
    
    def imagine_next_state(self, current_state: np.ndarray, action: int) -> np.ndarray:
        """想象执行动作后的下一状态"""
        latent = self.encode_visual_to_latent(current_state)
        
        action_code = np.zeros(5, dtype=np.float32)
        action_code[action] = 1.0
        
        combined = latent + 0.1 * np.pad(action_code, (0, self.latent_dim - 5))
        
        return self.generate(combined)
    
    def compute_imagination_loss(self, real_features: np.ndarray, 
                                  imagined_features: np.ndarray) -> float:
        """计算想象与现实的差异 - 用于驱动学习"""
        return float(np.mean((real_features - imagined_features) ** 2))


