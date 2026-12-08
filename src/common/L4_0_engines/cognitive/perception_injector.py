# -*- coding: utf-8 -*-
"""
身体感知注入器（Phase 7.2 P0-1 补丁模块）

定位：修复"身体感知断点"——SensorDataBridge（Phase 6.6）只接通了
      "物理世界→传感器池→训练循环"，未接入 BrainSoul.think() 推理路径。
      本模块把传感器帧合并进 think() 的 perception，使推理路径真正"有身体"。

职责：
  - 从 SensorDataBridge.collect_batch() 取传感器帧（vision/audio/touch/text）
  - 合并进 perception 字典（字段名对齐 run_information_flow → _route_modalities 消费格式）
  - L8 优雅降级：传感器不可用 → 返回原 perception + _body_meta 降级标记，不 crash
  - L13 激活报告：桥接层激活状态与失败原因

补丁方式（用户方法论）：
  - 本文件是补丁模块，感知注入逻辑全部在此
  - dashboard.py 仅插 import + 一行调用接线（函数内 import，避免服务层循环依赖）

用法：

  from common.L4_0_engines.cognitive.perception_injector import PerceptionInjector
  perception = PerceptionInjector.get_instance().inject(perception)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L1_0_definitions.brand import get_logger

logger = get_logger("perception_injector")


class PerceptionInjector:
    """身体感知注入器 — 传感器帧 → think() perception"""

    _instance: Optional["PerceptionInjector"] = None

    def __init__(self) -> None:
        self._bridge = None
        self._activated = False
        self._activation: Dict[str, Dict[str, Any]] = {
            "bridge": {"ok": False, "error": "未初始化"},
        }
        self._init_bridge()

    # ── 桥接层动态激活（L8） ──

    def _init_bridge(self) -> None:
        """懒加载 SensorDataBridge（失败降级，不 crash）"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
                SensorDataBridge,
            )
            self._bridge = SensorDataBridge()
            self._activation["bridge"] = {"ok": True, "error": None}
            self._activated = True
            logger.info("身体感知桥接已激活（SensorDataBridge）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["bridge"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("身体感知桥接激活失败(降级纯文本模式): %s", e)

    @classmethod
    def get_instance(cls) -> "PerceptionInjector":
        """单例获取（线程安全由 GIL 保证的懒加载）"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── 传感器帧采集 ──

    def _collect_batch(self) -> Optional[Dict[str, Any]]:
        """从传感器池采集多模态批次（失败返回 None）"""
        if not self._activated or self._bridge is None:
            return None
        try:
            batch = self._bridge.collect_batch()
            return batch or None
        except Exception as e:  # noqa: BLE001 — 采集失败降级
            self._activation["bridge"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.debug("传感器批次采集失败(降级): %s", e)
            return None

    # ── 注入 ──

    def inject(self, perception: Dict[str, Any],
               batch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """把传感器帧合并进 perception（失败降级为纯文本模式）

        Args:
            perception: think() 的输入字典（text/modality/...）
            batch: 外部传入的传感器批次（测试用）；None 时自动采集

        Returns:
            合并后的 perception（含 _body_meta 标记传感器状态）
        """
        body_batch = batch if batch is not None else self._collect_batch()
        if not body_batch:
            # 降级：保持原输入 + 标记身体不可用（L8）
            perception["_body_meta"] = {
                "available": False,
                "reason": self._activation["bridge"].get("error", "传感器不可用"),
                "modalities": [],
            }
            return perception

        # [Phase 7.2-补丁 F-2] 空池识别：collect_batch() 在池子无帧时返回
        # 仅含 _source/_simulated/_metadata 的空批次字典（非 None）。
        # 若直接按 available=True 处理会误导下游（真数据 vs 空批次无法区分）。
        has_modality = any(body_batch.get(k) is not None
                           for k in ("vision", "audio", "touch", "text"))
        if not has_modality:
            perception["_body_meta"] = {
                "available": False,
                "reason": "传感器池为空（无任何模态数据帧）",
                "modalities": [],
            }
            return perception

        # 合并传感器模态（字段名对齐 _route_modalities 消费格式）
        for key in ("vision", "audio", "touch", "text"):
            if body_batch.get(key) is not None:
                perception[key] = body_batch[key]

        perception["_body_meta"] = {
            "available": True,
            "source": body_batch.get("_source", "unknown"),
            "simulated": body_batch.get("_simulated", True),
            "modalities": [k for k in ("vision", "audio", "touch")
                           if body_batch.get(k) is not None],
        }
        logger.debug("身体感知注入: %s (source=%s, simulated=%s)",
                     perception["_body_meta"]["modalities"],
                     perception["_body_meta"]["source"],
                     perception["_body_meta"]["simulated"])
        return perception

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13: 身体感知注入器激活状态报告"""
        return {
            "module": "PerceptionInjector",
            "ok": self._activated,
            "bridge": self._activation["bridge"],
            "inject_available": self._activated,
        }


__all__ = ["PerceptionInjector"]
