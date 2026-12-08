# -*- coding: utf-8 -*-
"""
YOLO权重管理器 — 自动发现+多版本共存+运行时切换+模型叠加+自动下载

统一目录: data/models/yolo/weights/
  yolov8n.pt  (6.2MB)  最快, 边缘设备
  yolov8s.pt  (22.5MB) 平衡
  yolov10n.pt (5.6MB)  最新, 最快, 已有的
  yolov10s.pt (31.7MB) 高精度
  yolov11n.pt (5.4MB)  最新一代

功能:
  - 自动扫描 data/models/yolo/weights/ 发现所有权重
  - 默认加载最优模型 (yolov10n > yolov11n > yolov8n)
  - 运行时切换: mgr.switch("yolov8n")
  - 权重叠加: mgr.ensemble(["yolov10n","yolov8n"]) → WSD加权融合
  - 热更新: mgr.download_and_hotswap("yolov11n")
  - 自动下载: mgr.ensure_available("yolov8s")

用法:
  from common.L5_0_core.yolo_weight_manager import YOLOWeightManager, get_yolo_model

  mgr = YOLOWeightManager()
  model = mgr.get_model()  # 自动选择最优
  results = model(image, conf=0.5)

  # 切换版本
  mgr.switch("yolov8n")

  # 叠加多个模型
  mgr.ensemble(["yolov10n", "yolov8n"], method="wsd")
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import os
import glob
import hashlib
import logging
import threading
from collections import OrderedDict
from typing import Dict, Optional, Any, List, Tuple

from ._types import WeightInfo


logger = logging.getLogger("YoloWeightMgr")

# ═══ 权重目录 — 从 WeightRegistry 读取，回退到 path_canon ═══
_DEFAULT_WEIGHT_DIR: Optional[str] = None

def _resolve_yolo_weight_dir() -> str:
    # 1) WeightRegistry 优先（weight_registry.yaml 注册键为 yolo_models，指向 data/models/yolo/weights）
    try:
        from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        wr = WeightRegistry()
        wr.load()
        path = wr.resolve_model("yolo_models")
        if path and path.lower().endswith((".pt", ".pth", ".onnx")):
            return os.path.dirname(path)
        path = wr.resolve_model_path("yolo_models")
        if path:
            return path if os.path.isdir(path) else os.path.dirname(path)
        path = wr.resolve_model_path("yolo_weight_manager")
        if path:
            return path
    except Exception as e:
        logger.warning("_resolve_yolo_weight_dir 执行失败: %s", e)
    # 2) 标准目录 data/models/yolo/weights 真实存在且含权重时优先于旧的 data/weights/yolo
    try:
        from common.L2_0_tools.path.canon import path_canon
        std_dir = str(path_canon.resolve_path("data/models/yolo/weights"))
        if os.path.isdir(std_dir) and glob.glob(os.path.join(std_dir, "*.pt")):
            return std_dir
        return str(path_canon.get_data_dir("weights/yolo"))
    except ImportError as e:
        logger.debug("_resolve_yolo_weight_dir 执行失败: %s", e)
    try:
        from common.L1_0_definitions.constants.path_constants import resolve
        return str(resolve('data_models_dir', 'data/models') / 'yolo' / 'weights')
    except ImportError as e:
        logger.debug("_resolve_yolo_weight_dir 执行失败: %s", e)
        __dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "data", "models", "yolo", "weights"))
        return __dir

def _get_default_weight_dir() -> str:
    global _DEFAULT_WEIGHT_DIR
    if _DEFAULT_WEIGHT_DIR is None:
        _DEFAULT_WEIGHT_DIR = _resolve_yolo_weight_dir()
        os.makedirs(_DEFAULT_WEIGHT_DIR, exist_ok=True)
    return _DEFAULT_WEIGHT_DIR

def __getattr__(name: str):
    if name == "DEFAULT_WEIGHT_DIR":
        return _get_default_weight_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# ═══ 已知权重注册表 ═══
# 可通过 config_get('models', 'yolo_weights_extra') 扩展额外权重条目
KNOWN_WEIGHTS = OrderedDict({
    "yolov5nu": {"file": "yolov5nu.pt", "size_mb": 4.0,  "mAP": 28.0, "family": "v5",  "tier": "nano"},
    "yolov6n":  {"file": "yolov6n.pt",  "size_mb": 8.3,  "mAP": 37.5, "family": "v6",  "tier": "nano"},
    "yolov8n":  {"file": "yolov8n.pt",  "size_mb": 6.2,  "mAP": 37.3, "family": "v8",  "tier": "nano"},
    "yolov8s":  {"file": "yolov8s.pt",  "size_mb": 22.5, "mAP": 44.9, "family": "v8",  "tier": "small"},
    "yolov8m":  {"file": "yolov8m.pt",  "size_mb": 51.7, "mAP": 50.2, "family": "v8",  "tier": "medium"},
    "yolov9t":  {"file": "yolov9t.pt",  "size_mb": 49.4, "mAP": 53.0, "family": "v9",  "tier": "tiny"},
    "yolov10n": {"file": "yolov10n.pt", "size_mb": 5.6,  "mAP": 38.5, "family": "v10", "tier": "nano"},
    "yolov10s": {"file": "yolov10s.pt", "size_mb": 31.7, "mAP": 46.3, "family": "v10", "tier": "small"},
    "yolo11n":  {"file": "yolo11n.pt",  "size_mb": 5.4,  "mAP": 39.5, "family": "v11", "tier": "nano"},
    "yolo11s":  {"file": "yolo11s.pt",  "size_mb": 20.0, "mAP": 47.0, "family": "v11", "tier": "small"},
    "yolo12n":  {"file": "yolo12n.pt",  "size_mb": 5.0,  "mAP": 41.0, "family": "v12", "tier": "nano"},
})

AUTO_PRIORITY = ["yolo12n", "yolo11n", "yolov10n", "yolov8n", "yolov6n", "yolov5nu", "yolov9t", "yolov10s", "yolo11s", "yolov8s", "yolov8m"]


# ═══ YOLOWeightManager ═══

class YOLOWeightManager(BaseModule):
    """
    YOLO权重管理器 — 自动发现+多版本管理+叠加+热更新

    单例模式: 进程内共享同一个管理器实例
    """

    _instance: Optional[YOLOWeightManager] = None
    _lock = threading.RLock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, weight_dir: Optional[str] = None, auto_scan: bool = True, name: str = None):
        self.name = name or self.__class__.__name__
        self._is_shutdown = False
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.weight_dir = weight_dir or _get_default_weight_dir()
        self._weights: Dict[str, WeightInfo] = {}
        self._models: Dict[str, Any] = {}
        self._active: str = ""
        self._ensembles: Dict[str, List[str]] = {}
        self._stats: Dict[str, Any] = {"switches": 0, "ensembles": 0}
        self._initialized = True

        os.makedirs(self.weight_dir, exist_ok=True)

        if auto_scan:
            self.discover()

    # ── 发现 ──

    def discover(self) -> Dict[str, WeightInfo]:
        """扫描权重目录, 自动注册所有发现的权重文件"""
        with self._lock:
            self._weights = {}
            patterns = ["*.pt", "*.pth", "*.onnx"]
            for pat in patterns:
                for fpath in glob.glob(os.path.join(self.weight_dir, pat)):
                    fname = os.path.basename(fpath)
                    name = os.path.splitext(fname)[0]
                    size_mb = os.path.getsize(fpath) / (1024 * 1024)

                    known = KNOWN_WEIGHTS.get(name, {})
                    self._weights[name] = WeightInfo(
                        name=name, path=fpath, size_mb=size_mb,
                        mAP=known.get("mAP", 0),
                        family=known.get("family", "unknown"),
                        tier=known.get("tier", "unknown"),
                        hash_sha256=self._hash_file(fpath),
                    )

            if self._weights:
                logger.info("发现 %d 个YOLO权重: %s", len(self._weights),
                           list(self._weights.keys()))
            return dict(self._weights)

    def _hash_file(self, path: str, block_size: int = 65536) -> str:
        h = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(block_size), b""):
                    h.update(block)
            return h.hexdigest()
        except Exception as e:
            logger.warning("_hash_file 执行失败: %s", e)
            return ""

    # ── 自动选择 ──

    def auto_select(self) -> str:
        """按优先级自动选择最优可用权重"""
        for name in AUTO_PRIORITY:
            if name in self._weights:
                return name
        if self._weights:
            return next(iter(self._weights))
        return ""

    # ── 加载 ──

    def get_model(self, weight_name: Optional[str] = None) -> Optional[Any]:
        """
        获取YOLO模型实例。优先使用指定权重, 否则自动选择。
        成功加载后模型会被缓存, 后续调用直接返回缓存的实例。
        """
        try:
            from ultralytics import YOLO
        except ImportError as e:
            logger.debug("get_model 执行失败: %s", e)
            logger.warning("ultralytics未安装, 无法加载YOLO模型")
            return None

        name = weight_name or self.auto_select()
        if not name:
            logger.warning("没有可用的YOLO权重文件")
            return None

        with self._lock:
            if name in self._models:
                self._active = name
                return self._models[name]

            info = self._weights.get(name)
            if info is None:
                self.discover()
                info = self._weights.get(name)

            if info is None:
                logger.warning("权重 %s 未注册, 确保文件在 %s", name, self.weight_dir)
                return None

            model = YOLO(info.path)
            self._models[name] = model
            self._active = name
            info.loaded = True
            return model

    def switch(self, weight_name: str) -> Optional[Any]:
        """运行时切换到指定权重版本"""
        self._stats["switches"] += 1
        return self.get_model(weight_name)

    # ── 权重叠加 (模型融合) ──

    def ensemble(
        self, weight_names: List[str],
        method: str = "wsd",
    ) -> Optional[Any]:
        """
        多模型叠加/集成 — 加权融合检测 (WSD / NMS合并)

        WSD (Weighted Soft Decision):
          对每个框, 综合所有模型的置信度做加权平均
          confidence_final = Σ(w_i × confidence_i) / Σ(w_i)
          其中 w_i = model.mAP / 100

        NMS合并:
          各模型独立检测 → 合并所有框 → NMS去重
        """
        models = []
        model_weights = []

        for name in weight_names:
            m = self.get_model(name)
            if m is None:
                continue
            models.append(m)
            info = self._weights.get(name)
            model_weights.append(info.mAP / 100.0 if info and info.mAP > 0 else 0.5)

        if not models:
            logger.warning("没有可用的模型进行叠加")
            return None

        self._ensembles["last"] = weight_names
        self._stats["ensembles"] += 1
        return {"models": models, "weights": model_weights, "method": method}

    def detect_ensemble(
        self, image: Any, weight_names: List[str],
        method: str = "wsd", conf: float = 0.50, iou: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """
        多模型叠加检测 — 并合所有模型的检测结果

        WSD模式: 加权置信度融合
        """
        ensemble = self.ensemble(weight_names, method)
        if ensemble is None:
            return []

        models = ensemble["models"]
        weights = ensemble["weights"]
        if method != "wsd":
            return []

        all_dets: Dict[str, Dict[str, Any]] = {}
        for mi, model in enumerate(models):
            r = model(image, conf=conf, verbose=False)[0]
            if r.boxes is None:
                continue
            w = weights[mi]
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0]) * w
                xyxy = tuple(float(x) for x in box.xyxy[0].tolist())
                key = f"{cls_id}_{xyxy[0]:.0f}_{xyxy[1]:.0f}_{xyxy[2]:.0f}_{xyxy[3]:.0f}"
                if key in all_dets:
                    all_dets[key]["confidence"] = max(all_dets[key]["confidence"], conf_val)
                else:
                    label = model.names.get(cls_id, f"cls_{cls_id}")
                    all_dets[key] = {
                        "label": label, "class_id": cls_id,
                        "confidence": conf_val, "bbox": xyxy,
                    }

        w_sum = sum(weights)
        dets = []
        for d in all_dets.values():
            d["confidence"] = min(1.0, d["confidence"] / max(w_sum, 0.01))
            if d["confidence"] >= conf * 0.6:
                dets.append(d)
        dets.sort(key=lambda x: x["confidence"], reverse=True)
        return dets

    # ── 自动下载 ──

    def ensure_available(self, weight_name: str) -> bool:
        """确保权重可用, 不存在则自动下载"""
        if weight_name in self._weights:
            return True

        known = KNOWN_WEIGHTS.get(weight_name)
        if known is None:
            logger.warning("未知权重: %s", weight_name)
            return False

        target = os.path.join(self.weight_dir, known["file"])
        if os.path.exists(target):
            self.discover()
            return weight_name in self._weights

        # 优先用ultralytics下载(pip已安装)
        # 保存CWD, 切到权重目录, 防止下载到项目根目录
        _saved_cwd = os.getcwd()
        try:
            os.makedirs(self.weight_dir, exist_ok=True)
            os.chdir(self.weight_dir)
            from ultralytics import YOLO
            logger.info("下载 %s 到 %s ...", weight_name, self.weight_dir)
            model = YOLO(f"{weight_name}.pt")
            os.chdir(_saved_cwd)
        except Exception as e:
            logger.debug("ensure_available 执行失败: %s", e)
            os.chdir(_saved_cwd)
            raise

        try:
            import shutil
            dl_candidates = [
                os.path.join(self.weight_dir, f"{weight_name}.pt"),
                os.path.join(os.path.expanduser("~"), ".ultralytics", "weights", f"{weight_name}.pt"),
            ]
            src = None
            for cand in dl_candidates:
                if os.path.exists(cand):
                    src = cand
                    break

            if src and os.path.abspath(src) != os.path.abspath(target):
                shutil.copy2(src, target)
            elif not os.path.exists(target):
                raise FileNotFoundError(f"ultralytics下载失败: {weight_name}")
            self.discover()
            return True
        except Exception as e:
            logger.error("下载失败: %s", e)
            return False

    def download_all(self) -> Dict[str, bool]:
        """下载所有权重注册表中的模型"""
        results = {}
        for name in KNOWN_WEIGHTS:
            logger.info("  %s ...", name)
            results[name] = self.ensure_available(name)
            if results[name]:
                print(f"    ✅ {name}")
            else:
                print(f"    ❌ {name} (跳过)")
        return results

    # ── 热更新 ──

    def download_and_hotswap(self, weight_name: str) -> Optional[Any]:
        """下载新权重并立即热切换"""
        if self.ensure_available(weight_name):
            return self.switch(weight_name)
        return None

    def reload(self) -> Dict[str, WeightInfo]:
        """重新扫描+清空缓存+重新加载当前模型"""
        with self._lock:
            self._models.clear()
            self._ensembles.clear()
            self._active = ""
            return self.discover()

    # ── 查询 ──

    def get_active_name(self) -> str:
        return self._active

    def get_active_model(self) -> Optional[Any]:
        return self._models.get(self._active)

    def list_available(self) -> List[Dict[str, Any]]:
        return [w.to_dict() for w in self._weights.values()]

    def list_missing(self) -> List[Dict[str, Any]]:
        return [
            {"name": n, **v} for n, v in KNOWN_WEIGHTS.items()
            if n not in self._weights
        ]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "active": self._active,
            "available": len(self._weights),
            "loaded": len(self._models),
            "switches": self._stats["switches"],
            "ensembles": self._stats["ensembles"],
            "weight_dir": self.weight_dir,
            "available_list": list(self._weights.keys()),
        }

    def print_registry(self):
        print(f"\nYOLO权重注册表 — {self.weight_dir}")
        print(f"{'名称':<12s} {'状态':<8s} {'大小':<8s} {'mAP':<6s} {'家族':<6s}")
        print("-" * 45)
        for name, known in KNOWN_WEIGHTS.items():
            loaded = name in self._weights
            info = self._weights.get(name, known)
            size = info.size_mb if hasattr(info, 'size_mb') else known.get("size_mb", 0)
            print(f"  {name:<10s} {'✅' if loaded else '❌':<6s}  "
                  f"{size:<6.1f}MB {known['mAP']:<4.1f}  "
                  f"v{known['family'][1:]:<4s} {known['tier']}")
        print(f"\n  当前活跃: {self._active or '无'}")


# ═══ 便捷入口 ═══

_mgr_singleton: Optional[YOLOWeightManager] = None

def get_yolo_manager() -> YOLOWeightManager:
    global _mgr_singleton
    if _mgr_singleton is None:
        _mgr_singleton = YOLOWeightManager()
    return _mgr_singleton

def get_yolo_model(weight_name: Optional[str] = None) -> Optional[Any]:
    return get_yolo_manager().get_model(weight_name)

def detect_with_best_yolo(
    image: Any, conf: float = 0.50,
) -> Tuple[List[Dict[str, Any]], str]:
    """使用最优模型检测, 返回(detections, model_name)"""
    mgr = get_yolo_manager()
    model = mgr.get_model()
    if model is None:
        return [], "none"

    r = model(image, conf=conf, verbose=False)[0]
    names = model.names
    boxes = r.boxes
    dets = []
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            dets.append({
                "label": names.get(cls_id, f"cls_{cls_id}"),
                "class_id": cls_id,
                "confidence": float(box.conf[0]),
                "bbox": tuple(float(x) for x in box.xyxy[0].tolist()),
            })
    return dets, mgr.get_active_name()


__all__ = [
    "KNOWN_WEIGHTS",
    "WeightInfo",
    "YOLOWeightManager",
    "get_yolo_manager",
    "get_yolo_model",
    "detect_with_best_yolo",
    "AUTO_PRIORITY",
]

