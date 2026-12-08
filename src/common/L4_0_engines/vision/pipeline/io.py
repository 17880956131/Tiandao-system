# -*- coding: utf-8 -*-
"""视觉输入/输出 — 图像加载、保存、相机捕获、虚拟屏幕"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger("Vision.IO")


def load_image(path: str, color_mode: str = "bgr") -> Optional[np.ndarray]:
    try:
        import cv2
        if not Path(path).exists():
            logger.warning("图像不存在: %s", path)
            return None
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("图像解码失败: %s", path)
            return None
        if color_mode == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except ImportError as e:
        logger.debug("load_image 执行失败: %s", e)
        logger.error("cv2 不可用，回退到 PIL")
        try:
            from PIL import Image
            img = Image.open(path)
            arr = np.array(img.convert("RGB"))
            if color_mode == "bgr":
                arr = arr[:, :, ::-1]
            return arr
        except Exception as e:
            logger.error("图像加载失败: %s — %s", path, str(e)[:80])
            return None


def save_image(path: str, img: np.ndarray) -> bool:
    try:
        import cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(path), img)
    except ImportError as e:
        logger.debug("save_image 执行失败: %s", e)
        try:
            from PIL import Image
            arr = img[:, :, ::-1] if img.shape[-1] == 3 else img
            Image.fromarray(arr).save(path)
            return True
        except Exception as e:
            logger.error("图像保存失败: %s — %s", path, str(e)[:80])
            return False


def capture_screen(region: Optional[Tuple[int, int, int, int]] = None
                   ) -> Optional[np.ndarray]:
    try:
        try:
            import mss
            with mss.mss() as sct:
                monitor = sct.monitors[0]
                if region:
                    monitor = {"top": region[1], "left": region[0],
                               "width": region[2], "height": region[3]}
                frame = np.array(sct.grab(monitor))
                return frame[:, :, :3]
        except ImportError as e:
            logger.debug("capture_screen 执行失败: %s", e)
        try:
            from PIL import ImageGrab
            return np.array(ImageGrab.grab())
        except ImportError as e:
            logger.debug("capture_screen 执行失败: %s", e)
        logger.warning("屏幕捕获不可用 (mss/PIL)")
    except Exception as e:
        logger.warning("屏幕捕获失败: %s", str(e)[:80])
    return None


def load_image_batch(paths: list, color_mode: str = "rgb",
                      target_size: Optional[Tuple[int, int]] = None
                      ) -> np.ndarray:
    batch = []
    for p in paths:
        img = load_image(p, color_mode)
        if img is not None:
            if target_size:
                img = resize(img, target_size)
            batch.append(img)
    if not batch:
        return np.zeros((0, 0, 0), dtype=np.float32)
    max_h = max(img.shape[0] for img in batch)
    max_w = max(img.shape[1] for img in batch)
    padded = np.zeros((len(batch), max_h, max_w, 3), dtype=np.float32)
    for i, img in enumerate(batch):
        padded[i, :img.shape[0], :img.shape[1], :] = img
    return padded


def resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    try:
        import cv2
        return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    except ImportError as e:
        logger.debug("resize 执行失败: %s", e)
        if img.shape[:2] == size:
            return img
        return np.array(Image.fromarray(
            img.astype(np.uint8)).resize((size[1], size[0])))


def to_bgr(img: np.ndarray) -> np.ndarray:
    if len(img.shape) < 3 or img.shape[-1] == 1:
        return img
    try:
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except ImportError as e:
        logger.debug("to_bgr 执行失败: %s", e)
        return img[:, :, ::-1] if img.shape[-1] == 3 else img


try:
    from PIL import Image
except ImportError as e:
    logger.debug("io 执行失败: %s", e)
    Image = None
