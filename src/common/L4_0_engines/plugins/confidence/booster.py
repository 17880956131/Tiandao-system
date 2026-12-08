# -*- coding: utf-8 -*-
"""ConfidenceBoosterPlugin — 置信度提升算法插件

提升归位记录（2026-07-07，P1-2）：
  原位置: common.L2_0_tools.plugins.plugin.confidence.booster
  新位置: common.L4_0_engines.plugins.confidence.booster  (本文件)
  原因:   AlgorithmPlugin 子类是行为类，应在 L4 引擎层而非 L2 工具层
  原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
"""

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    AlgorithmPlugin, PluginContext)

import logging
logger = logging.getLogger("Plugin.ConfidenceBooster")


class ConfidenceBoosterPlugin(AlgorithmPlugin):
    plugin_id = "confidence_booster"
    phase = "learn"
    priority = 60

    def on_learn(self, output_vr, cognitive, action, ctx: PluginContext):
        kg = ctx.kg
        if kg is None:
            return
        concepts = getattr(cognitive, "active_concepts", [])
        for concept in concepts[:3]:
            try:
                node = kg.get_node(concept)
                if not node:
                    continue
                high_conf_count = 0
                for rel in getattr(node, "relations", {}).values():
                    if getattr(rel, "confidence", 0) >= 0.85:
                        high_conf_count += 1
                if high_conf_count >= 5:
                    logger.debug("概念 %s 有 %d 条高置信度事实 → 学习阶段记录",
                                 concept[:20], high_conf_count)
            except Exception as e:
                logger.warning("on_learn 执行失败: %s", e)


__all__ = ["ConfidenceBoosterPlugin"]
