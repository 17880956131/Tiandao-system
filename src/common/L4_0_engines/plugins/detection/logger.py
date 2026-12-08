# -*- coding: utf-8 -*-
"""DetectionLoggerPlugin — 检测日志算法插件

归位记录（2026-07-07，P1-1）：
  原位置: common.L2_0_tools.plugins.plugin.detection.logger
  新位置: common.L4_0_engines.plugins.detection.logger  (本文件)
  原因:   AlgorithmPlugin 子类是行为类，应在 L4 引擎层而非 L2 工具层
  原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
"""

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    AlgorithmPlugin, PluginContext)

import logging
logger = logging.getLogger("Plugin.DetectionLogger")


class DetectionLoggerPlugin(AlgorithmPlugin):
    plugin_id = "detection_logger"
    phase = "perceive"
    priority = 10

    def on_perceive(self, perception, ctx: PluginContext):
        dets = getattr(perception, "yolo_detections", [])
        if dets:
            entities = [d.get("concept", d.get("class", "?")) for d in dets[:5]]
            logger.debug("tick=%d query=%s detections=%s",
                         ctx.tick, ctx.query[:30], ", ".join(entities))
        return perception


__all__ = ["DetectionLoggerPlugin"]
