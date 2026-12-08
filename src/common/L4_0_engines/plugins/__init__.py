# -*- coding: utf-8 -*-
"""L4 引擎层 — 算法插件目录

所有 AlgorithmPlugin 的具体实现均归位到此目录（从 L2_0_tools/plugins/plugin/ 迁移）。
原因：AlgorithmPlugin 子类是行为类，应在 L4 引擎层，而非 L2 工具层。

按 plugin 功能分子目录：
  detection/   — 检测日志插件
  confidence/  — 置信度提升插件
  ...
"""
