# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""核心视觉处理器 - 子模块1


集成ResNet-50特征提取、光流计算、OVD目标检测。
"""

import cv2
import numpy as np
import os
import torch
import torchvision.models as models
from torchvision import transforms
import logging
_logger = logging.getLogger(__name__)


class CoreVisualProcessor(BaseModule):
    """核心视觉处理器"""

    def __init__(self, enable_ovd=True, enable_optical_flow=True):
        self.logger = logging.getLogger(__name__)
        self.enable_ovd = enable_ovd
        self.enable_optical_flow = enable_optical_flow
        self._init_components()
        self.logger.info("核心视觉处理器初始化完成")

    def _init_components(self):
        try:
            if hasattr(models, "ResNet50_Weights"):
                weights = models.ResNet50_Weights.DEFAULT
                ckpt_name = os.path.basename(weights.url)
                ckpt_path = os.path.join(
                    torch.hub.get_dir(), "checkpoints", ckpt_name
                )
                if os.path.exists(ckpt_path):
                    self.resnet50 = models.resnet50(weights=weights)
                else:
                    self.logger.info(
                        "resnet50 预训练权重未命中本地缓存(%s)，使用随机初始化（不触发下载）",
                        ckpt_name,
                    )
                    self.resnet50 = models.resnet50(weights=None)
            else:
                self.resnet50 = models.resnet50(weights=None)
        except Exception as e:
            self.logger.warning(
                "resnet50 预训练权重不可用（网络/缓存缺失），回退随机初始化: %s", str(e)[:60]
            )
            self.resnet50 = models.resnet50(weights=None)
        self.resnet50.eval()
        self._init_optical_flow()
        self._init_ovd()
        self.transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize(256),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
        ])

    def _init_optical_flow(self):
        self.optical_flow_processor = None
        if self.enable_optical_flow:
            try:
                from common.L4_0_engines.vision.optical_flow.unified import (
                    create_unified_optical_flow,
                    create_optical_flow_config
                )
                cfg = create_optical_flow_config(
                    algorithm="farneback", representation="vector",
                    preferred_device="gpu"
                )
                self.optical_flow_processor = (
                    create_unified_optical_flow(cfg)
                )
            except ImportError as e:
                _logger.debug("_init_optical_flow 执行失败: %s", e)
                self.logger.warning("光流模块导入失败")

    def _init_ovd(self):
        self.ovd_detector = None
        self.ovd_available = False
        if self.enable_ovd:
            try:
                from common.L4_1_models.sensory import get_sensor_class
                OVDDetector = get_sensor_class("ovd_detector")
                self.ovd_detector = OVDDetector()
                self.ovd_available = True
            except ImportError as e:
                _logger.debug("_init_ovd 执行失败: %s", e)
                self.logger.warning("OVD检测器不可用")

    def process(self, visual_input, custom_classes=None,
                use_ovd=None):
        image = self._load_image(visual_input)
        if image is None:
            return None
        image_rgb = self._to_rgb(image)
        result = {
            'type': 'visual',
            'static_features': self._extract_features(image_rgb),
            'optical_flow': None,
            'detections': []
        }
        do_ovd = use_ovd if use_ovd is not None else self.enable_ovd
        if do_ovd and self.ovd_available:
            result['detections'] = self.ovd_detector.detect(
                image, custom_classes
            )
        return result

    def process_frame_pair(self, frame1, frame2):
        f1 = self._load_image(frame1)
        f2 = self._load_image(frame2)
        if f1 is None or f2 is None:
            return None
        f1_rgb = self._to_rgb(f1)
        f2_rgb = self._to_rgb(f2)
        return {
            'type': 'visual_pair',
            'static_features1': self._extract_features(f1_rgb),
            'static_features2': self._extract_features(f2_rgb),
            'optical_flow': self._compute_flow(f1_rgb, f2_rgb),
        }

    def get_status(self):
        s = {
            'resnet50': 'active',
            'optical_flow': (
                'active' if self.enable_optical_flow else 'disabled'
            ),
            'ovd': 'active' if self.enable_ovd else 'disabled',
        }
        if self.optical_flow_processor is not None:
            try:
                s['optical_flow_status'] = (
                    self.optical_flow_processor.get_status()
                )
            except Exception as e:
                _logger.debug("get_status 执行失败: %s", e)
                import traceback; import logging
                logging.getLogger('common.L4_0_engines.vision.visual').debug('skip: %s', traceback.format_exc()[-120:])
        return s

    def _load_image(self, inp):
        return cv2.imread(inp) if isinstance(inp, str) else inp

    def _to_rgb(self, img):
        if len(img.shape) == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _extract_features(self, image):
        try:
            # [P306] 灰度图转换：确保transform输入是3通道RGB
            if isinstance(image, np.ndarray):
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 1:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            t = self.transform(image).unsqueeze(0)
            with torch.no_grad():
                x = self.resnet50.conv1(t)
                x = self.resnet50.bn1(x)
                x = self.resnet50.relu(x)
                x = self.resnet50.maxpool(x)
                x = self.resnet50.layer1(x)
                x = self.resnet50.layer2(x)
                x = self.resnet50.layer3(x)
                x = self.resnet50.layer4(x)
                x = self.resnet50.avgpool(x)
                return torch.flatten(x, 1).squeeze().numpy().tolist()
        except Exception as e:
            self.logger.error("特征提取失败: %s", str(e))
            return [0.0] * 512

    def _compute_flow(self, f1, f2):
        if self.optical_flow_processor is None:
            return None
        try:
            r = self.optical_flow_processor.compute(f1, f2)
            if 'vector' in r:
                return r['vector']
            if 'components' in r:
                return r['components']
            if 'polar' in r:
                mag, ang = r['polar'][..., 0], r['polar'][..., 1]
                return np.stack([mag * np.cos(ang), mag * np.sin(ang)],
                               axis=-1)
        except Exception as e:
            self.logger.error("光流计算失败: %s", str(e))
        return None


def create_core_visual_processor(enable_ovd=True,
                                 enable_optical_flow=True):
    return CoreVisualProcessor(enable_ovd=enable_ovd,
                              enable_optical_flow=enable_optical_flow)


__all__ = ['CoreVisualProcessor', 'create_core_visual_processor']
