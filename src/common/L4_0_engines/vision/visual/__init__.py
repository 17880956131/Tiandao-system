# -*- coding: utf-8 -*-
"""视觉模块 - 统一动态路径配置

按模块化设计规范组织：
  1. 主文件夹 visual/
  2. 子模块按功能分组沉积到子目录
  3. 通过本配置文件统一导入，防止循环依赖
  4. 其他模块只需 import tiandao.L4_0_engines.vision.visual 即可访问全部子模块

子模块列表 (根目录):
  - core_processor.py  核心视觉处理器（ResNet + 光流 + OVD）
  - encoder.py         视觉编码器（多模型 + 缓存）
  - encoder_builder.py 编码器模型构建器（供 encoder.py 延迟导入）
  - pipeline.py        视觉认知管道（检测→语义→波值→脉冲→认知）
  - genetic.py         遗传编码可视化（基因序列 + 目标矩阵）

子目录:
  - virtual_screen/   虚拟屏子模块 (ScreenCapture / ActionDispatcher / Interface)
  - hud/              HUD 仪表盘 (AvatarOverlay / Cognition / System)

外部权威实现:
  - tianyan.visualizer  ArchitectureRenderer / VisualizerPlugin 等可视化插件系统
"""

import os as _os
import logging as _logging

_logger = _logging.getLogger(__name__)

_MODULE_DIR = _os.path.dirname(_os.path.abspath(__file__))
_PACKAGE_NAME = 'common.L4_0_engines.vision.visual'

# ─── 根目录子模块映射 ───
_SUB_MODULES = {
    'core_processor': ('core_processor', [
        'CoreVisualProcessor',
        'create_core_visual_processor'
    ]),
    'encoder': ('encoder', [
        'VisionEncoder'
    ]),
    'pipeline': ('pipeline', [
        'VisualCognitivePipeline',
        'SemanticFeature',
        'WaveValue',
        'SpikeSequence',
        'VisualCognitiveState'
    ]),
    'genetic': ('genetic', [
        'GeneSequenceVisualizer',
        'TargetMatrixVisualizer',
        'GeneticBlueprintGenerator'
    ]),
}

# 辅助模块
_AUX_MODULES = {
    'encoder_builder': ('encoder_builder', ['build_model']),
}

# 虚拟屏模块（沉积到 virtual_screen/ 子目录）
_VIRTUAL_SCREEN_MODULES = {
    'screen_capture': ('virtual_screen.screen_capture', [
        'ScreenCapture',
        'create_screen_capture'
    ]),
    'action_dispatcher': ('virtual_screen.action_dispatcher', [
        'ActionDispatcher',
        'create_action_dispatcher'
    ]),
    'virtual_screen': ('virtual_screen.interface', [
        'VirtualScreenInterface',
        'VirtualScreenFactory',
        'create_virtual_screen'
    ]),
}

# HUD 模块（沉积到 hud/ 子目录）
_HUD_MODULES = {
    'avatar_overlay': ('hud.avatar_overlay', ['AvatarOverlay']),
    'cognition': ('hud.cognition', ['CognitionMatrixVisualizer']),
    'system': ('hud.system', ['SystemDashboard']),
}


def _import_submodule(alias):
    """动态导入子模块，避免循环依赖"""
    if alias in _SUB_MODULES:
        filename, symbols = _SUB_MODULES[alias]
    elif alias in _AUX_MODULES:
        filename, symbols = _AUX_MODULES[alias]
    elif alias in _VIRTUAL_SCREEN_MODULES:
        filename, symbols = _VIRTUAL_SCREEN_MODULES[alias]
    elif alias in _HUD_MODULES:
        filename, symbols = _HUD_MODULES[alias]
    else:
        raise ImportError(f"未知子模块: {alias}")

    module_path = f"{_PACKAGE_NAME}.{filename}"
    try:
        mod = __import__(module_path, fromlist=symbols)
        return mod, symbols
    except ImportError as e:
        _logger.warning("子模块导入失败: %s (%s)", alias, str(e))
        raise


def get_submodule(alias):
    """获取子模块实例（懒加载）"""
    mod, _ = _import_submodule(alias)
    return mod


def list_submodules():
    """列出所有可用的子模块"""
    result = {}
    for alias, (filename, symbols) in _SUB_MODULES.items():
        result[alias] = {
            'file': f"{filename}.py",
            'exports': symbols,
            'full_path': _os.path.join(_MODULE_DIR, f"{filename}.py")
        }
    for alias, (filename, symbols) in _VIRTUAL_SCREEN_MODULES.items():
        result[alias] = {
            'file': f"{filename}.py",
            'exports': symbols,
        }
    for alias, (filename, symbols) in _HUD_MODULES.items():
        result[alias] = {
            'file': f"{filename}.py",
            'exports': symbols,
        }
    return result


def get_module_info():
    """获取模块配置信息"""
    return {
        'package': _PACKAGE_NAME,
        'directory': _MODULE_DIR,
        'submodules': list(_SUB_MODULES.keys()),
        'aux_modules': list(_AUX_MODULES.keys()),
        'virtual_screen_modules': list(_VIRTUAL_SCREEN_MODULES.keys()),
        'hud_modules': list(_HUD_MODULES.keys()),
    }


# ─── 直接导入常用类 ───

try:
    _mod, _ = _import_submodule('core_processor')
    CoreVisualProcessor = getattr(_mod, 'CoreVisualProcessor')
    create_core_visual_processor = getattr(_mod, 'create_core_visual_processor')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    CoreVisualProcessor = None
    create_core_visual_processor = None

try:
    _mod, _ = _import_submodule('encoder')
    VisionEncoder = getattr(_mod, 'VisionEncoder')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    VisionEncoder = None

try:
    _mod, _ = _import_submodule('pipeline')
    VisualCognitivePipeline = getattr(_mod, 'VisualCognitivePipeline')
    SemanticFeature = getattr(_mod, 'SemanticFeature')
    WaveValue = getattr(_mod, 'WaveValue')
    SpikeSequence = getattr(_mod, 'SpikeSequence')
    VisualCognitiveState = getattr(_mod, 'VisualCognitiveState')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    VisualCognitivePipeline = None
    SemanticFeature = None
    WaveValue = None
    SpikeSequence = None
    VisualCognitiveState = None

try:
    _mod, _ = _import_submodule('genetic')
    GeneSequenceVisualizer = getattr(_mod, 'GeneSequenceVisualizer')
    TargetMatrixVisualizer = getattr(_mod, 'TargetMatrixVisualizer')
    GeneticBlueprintGenerator = getattr(_mod, 'GeneticBlueprintGenerator')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    GeneSequenceVisualizer = None
    TargetMatrixVisualizer = None
    GeneticBlueprintGenerator = None

# 虚拟屏模块
try:
    _mod, _ = _import_submodule('screen_capture')
    ScreenCapture = getattr(_mod, 'ScreenCapture')
    create_screen_capture = getattr(_mod, 'create_screen_capture')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    ScreenCapture = None
    create_screen_capture = None

try:
    _mod, _ = _import_submodule('action_dispatcher')
    ActionDispatcher = getattr(_mod, 'ActionDispatcher')
    create_action_dispatcher = getattr(_mod, 'create_action_dispatcher')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    ActionDispatcher = None
    create_action_dispatcher = None

try:
    _mod, _ = _import_submodule('virtual_screen')
    VirtualScreenInterface = getattr(_mod, 'VirtualScreenInterface')
    VirtualScreenFactory = getattr(_mod, 'VirtualScreenFactory')
    create_virtual_screen = getattr(_mod, 'create_virtual_screen')
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    VirtualScreenInterface = None
    VirtualScreenFactory = None
    create_virtual_screen = None

# ─── 可视化插件系统 ───
# [2026-07-31 阶段6] 架构-品牌分离
# 通用基类从 common.visualizer_base 导入 (架构层协议)
# 品牌特定实现通过 brand_resolver 动态加载
ArchitectureRenderer = None

# 通用基类 — 架构层直接依赖,不经过品牌层
from common.L4_0_engines.vision.visual.visualizer_base import (
    VisualizerPlugin,
    VisualizerConfig,
    VisualizerOutput,
    PluginCategory,
)

# 品牌特定实现 — 通过 brand_resolver 动态加载
try:
    import importlib
    from common.L1_0_definitions.brand import get_c4_brand_path
    _tianyan_path = get_c4_brand_path("MonitoringLayer")
    if _tianyan_path:
        _viz_mod = importlib.import_module(f"{_tianyan_path}.visualizer")
        LISPVidualizer = getattr(_viz_mod, "LISPVidualizer", None)
        ArchitectureExporter = getattr(_viz_mod, "ArchitectureExporter", None)
        render_architecture = getattr(_viz_mod, "render_architecture", None)
        export_architecture = getattr(_viz_mod, "export_architecture", None)
        VisualizerRegistry = getattr(_viz_mod, "VisualizerRegistry", None)
    else:
        LISPVidualizer = None
        ArchitectureExporter = None
        render_architecture = None
        export_architecture = None
        VisualizerRegistry = None
except (ImportError, AttributeError) as e:
    _logger.debug("__init__ 执行失败: %s", e)
    LISPVidualizer = None
    ArchitectureExporter = None
    render_architecture = None
    export_architecture = None
    VisualizerRegistry = None


__all__ = [
    # 子模块核心类
    'CoreVisualProcessor', 'create_core_visual_processor',
    'VisionEncoder',
    'VisualCognitivePipeline', 'SemanticFeature', 'WaveValue',
    'SpikeSequence', 'VisualCognitiveState',
    'GeneSequenceVisualizer', 'TargetMatrixVisualizer',
    'GeneticBlueprintGenerator',
    # 虚拟屏模块
    'ScreenCapture', 'create_screen_capture',
    'ActionDispatcher', 'create_action_dispatcher',
    'VirtualScreenInterface', 'VirtualScreenFactory', 'create_virtual_screen',
    # 可视化插件系统（兼容性重导出）
    'ArchitectureRenderer', 'LISPVidualizer', 'ArchitectureExporter',
    'render_architecture', 'export_architecture',
    'VisualizerPlugin', 'VisualizerConfig', 'VisualizerOutput',
    'PluginCategory', 'VisualizerRegistry',
    # 工具函数
    'get_submodule', 'list_submodules', 'get_module_info',
]
