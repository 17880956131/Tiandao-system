# -*- coding: utf-8 -*-
"""轻量运动事件检测（variants 补丁区，2026-08-22）

升级 ai_desktop 的"帧差变化检测"（bool 变了没变）为运动事件：
帧差分块 + 活跃区域 + 方向粗估（哪里动了、往哪动、动多大）。

- 纯 numpy 秒级，零新配置（L13 激活不依赖重模型）
- L8 优雅降级：异常/形状不符 → changed=False（感知路径不受影响）
- 与 UnifiedOpticalFlow/RAFT 的关系：RAFT 为精确光流（重模型），保留视频
  理解等需精确运动场的场景；本补丁面向 GUI 高频事件检测（滚动/弹窗/加载完成），
  用轻量运动矢量粗估，秒级可跑。
- generation: g1（首版）；status: active
"""
from __future__ import annotations
from typing import Dict, Any, List, Optional

import numpy as np
import logging
_logger = logging.getLogger(__name__)


def detect_motion(
    prev: Any,
    cur: Any,
    grid: tuple = (8, 8),
    threshold: float = 5.0,
    max_regions: int = 4,
) -> Dict[str, Any]:
    """检测两帧之间的运动事件。

    Args:
        prev/cur: RGB 或灰度图像（PIL/numpy）
        grid: 分块网格（gh, gw）
        threshold: 变化判定阈值（灰度均差）
        max_regions: 返回的活跃块数量上限

    Returns:
        {changed, magnitude, regions, direction}：
        - changed: bool 整体是否变化
        - magnitude: 全帧平均灰度差
        - regions: [{x,y,w,h,mag}] 活跃块（原图尺寸坐标，按 mag 降序）
        - direction: [cx, cy] | None 变化集中区中心（粗方向参考）
    """
    try:
        prev_g = _gray(prev)
        cur_g = _gray(cur)
        if prev_g is None or cur_g is None or prev_g.shape != cur_g.shape:
            return {"changed": False, "magnitude": 0.0, "regions": [], "direction": None}

        H, W = cur_g.shape
        diff = np.abs(cur_g.astype(np.float32) - prev_g.astype(np.float32))
        mag = float(diff.mean())

        gh, gw = grid
        bh, bw = max(1, H // gh), max(1, W // gw)
        regions: List[Dict[str, Any]] = []
        for i in range(gh):
            for j in range(gw):
                block = diff[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
                bm = float(block.mean())
                if bm > threshold:
                    regions.append({
                        "x": j * bw, "y": i * bh, "w": bw, "h": bh,
                        "mag": round(bm, 2),
                    })
        regions = sorted(regions, key=lambda r: -r["mag"])[:max_regions]
        changed = mag > threshold

        direction: Optional[List[float]] = None
        if changed:
            ys, xs = np.where(diff > threshold)
            if len(xs) > 50:
                direction = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]

        return {"changed": changed, "magnitude": round(mag, 2),
                "regions": regions, "direction": direction}
    except Exception as e:  # noqa: BLE001 — L8 降级
        _logger.debug("detect_motion 执行失败: %s", e)
        return {"changed": False, "magnitude": 0.0, "regions": [], "direction": None}


def _gray(img: Any) -> Optional[np.ndarray]:
    """转灰度 numpy 数组；无效输入返回 None"""
    try:
        a = np.asarray(img)
        if a.ndim == 3:
            return a[..., :3].mean(axis=2)
        if a.ndim == 2:
            return a
        return None
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_gray 执行失败: %s", e)
        return None
