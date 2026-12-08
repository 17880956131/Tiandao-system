# -*- coding: utf-8 -*-
"""推理内核工厂 — 配置驱动选择后端 + fallback 链

读取 configs/model/reasoner.yaml 选择推理后端, 支持 fallback:
    首选后端不可用 → 依次尝试 fallback 链 → 最终 StubReasoner 兜底

这是双轨热替换的落地: 验证期 backend=ollama, 终局改 backend=local,
agent 执行链通过 get_reasoner() 拿到实例, 完全无感切换。
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Dict, Any, List

logger = logging.getLogger("reasoner_factory")

from common.L3_0_base.base.reasoner.reasoner import BaseReasoner
from common.L4_0_engines.agents.reasoners.stub_reasoner import StubReasoner
from common.L4_0_engines.agents.reasoners.ollama_reasoner import OllamaReasoner
from common.L4_0_engines.agents.reasoners.local.model.reasoner import LocalModelReasoner
from common.L2_0_tools.path.canon import path_canon

_CONFIG_FILENAME = "reasoner.yaml"
_SINGLETON: Optional[BaseReasoner] = None
_LAST_CONFIG_MTIME: float = 0.0
_PATH_CHECK_DONE: bool = False


def _get_config_path() -> str:
    """获取配置文件路径 — 优先配置路由层，回退 path_canon"""
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("reasoner", required=False)
        if _routed:
            return str(_routed)
    except Exception as e:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
        logger.debug("_get_config_path 执行失败: %s", e)
    try:
        p = path_canon.resolve_config_path(_CONFIG_FILENAME)
        return str(p)
    except Exception as e:
        logger.debug("_get_config_path 执行失败: %s", e)
        return os.path.join("configs", _CONFIG_FILENAME)


def _load_config() -> dict:
    """加载配置文件"""
    config_path = _get_config_path()
    try:
        import yaml
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


def _get_backend_configs(cfg: dict) -> Dict[str, Any]:
    """从配置中提取各后端配置"""
    reasoner_cfg = cfg.get("reasoner", {}) if isinstance(cfg, dict) else {}
    backends = {}
    if isinstance(reasoner_cfg, dict):
        for key, val in reasoner_cfg.items():
            if isinstance(val, dict) and key not in ("backend", "fallback"):
                backends[key] = val
    return backends


def _build_stub(cfg: dict) -> BaseReasoner:
    return StubReasoner(mode=cfg.get("mode", "echo"))


def _build_ollama(cfg: dict) -> BaseReasoner:
    model = cfg.get("model", "")
    # [2026-08-21 专项修复] model 为 auto/空 → 扫描器从 ollama 库按 prefer 自动分配，
    # 配置只声明偏好不写死模型（消除"硬编码已删模型 → 404 → 工具调用恒 0"断联）。
    if not model or str(model).strip().lower() == "auto":
        try:
            from common.L4_0_engines.cognitive.model_scanner import OllamaModelScanner
            model = OllamaModelScanner.get_instance().resolve_auto(
                cfg.get("host", "http://localhost:11434"), prefer=cfg.get("prefer"))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("reasoner auto 模型分配失败: %s", str(e)[:100])
            model = ""
    return OllamaReasoner(
        model=model or None,
        host=cfg.get("host", "http://localhost:11434"),
        timeout_s=cfg.get("timeout_s", 30.0),
    )


def _build_local(cfg: dict) -> BaseReasoner:
    return LocalModelReasoner(
        auto_load_weights=cfg.get("auto_load_weights", True),
    )


_BUILDERS = {
    "stub": _build_stub,
    "ollama": _build_ollama,
    "local": _build_local,
}


def register_reasoner_backend(name: str, builder):
    """注册自定义推理后端"""
    _BUILDERS[name] = builder


def list_available_backends() -> List[str]:
    """列出所有可用的后端名称"""
    return list(_BUILDERS.keys())


def _build(name: str, cfg: dict) -> Optional[BaseReasoner]:
    builder = _BUILDERS.get(name)
    if builder is None:
        return None
    try:
        return builder(cfg)
    except Exception as e:
        logger.warning("_build 执行失败: %s", e)
        return None


def create_reasoner(backend: Optional[str] = None,
                    use_fallback: bool = True,
                    force_reload: bool = False) -> BaseReasoner:
    """按配置创建推理器, 不可用时走 fallback 链, 最终 Stub 兜底

    Args:
        backend: 指定后端，None 则从配置读取
        use_fallback: 首选不可用时是否走 fallback 链
        force_reload: 是否强制重新加载配置
    """
    global _LAST_CONFIG_MTIME, _PATH_CHECK_DONE
    if not _PATH_CHECK_DONE:
        try:
            from common.L2_0_tools.path.path_health_check import PathHealthChecker
            checker = PathHealthChecker()
            report = checker.check_all(level="L2")
            failed_l1l2 = report.failed_items(min_level="L2")
            if failed_l1l2:
                logger.warning("路径健康检查 L1/L2 有 %d 项失败: %s",
                               len(failed_l1l2), [r.name for r in failed_l1l2])
            else:
                logger.info("路径健康检查 L1/L2 通过 (%d 项)", report.passed)
        except Exception as e:
            logger.debug("路径健康检查跳过: %s", e)
        _PATH_CHECK_DONE = True

    cfg = _load_config()
    reasoner_cfg = cfg.get("reasoner", {}) if isinstance(cfg, dict) else {}
    backend = backend or reasoner_cfg.get("backend", "stub")
    backend_opts = reasoner_cfg.get(backend, {}) if isinstance(reasoner_cfg, dict) else {}

    primary = _build(backend, backend_opts)
    if primary is not None and primary.is_available():
        return primary

    if use_fallback:
        fallback_list = reasoner_cfg.get("fallback", ["stub"])
        if isinstance(fallback_list, str):
            fallback_list = [fallback_list]
        for name in fallback_list:
            r = _build(name, reasoner_cfg.get(name, {}))
            if r is not None and r.is_available():
                return r

    return StubReasoner()


def get_reasoner() -> BaseReasoner:
    """全局单例推理器 — agent 执行链的统一入口"""
    global _SINGLETON, _LAST_CONFIG_MTIME

    if _SINGLETON is None:
        _SINGLETON = create_reasoner()
        return _SINGLETON

    config_path = _get_config_path()
    try:
        mtime = os.path.getmtime(config_path)
        if mtime > _LAST_CONFIG_MTIME:
            _LAST_CONFIG_MTIME = mtime
            _SINGLETON = create_reasoner()
    except Exception as e:
        logger.warning("get_reasoner 执行失败: %s", e)

    return _SINGLETON


def reset_reasoner():
    """重置单例(用于配置热切换/测试)"""
    global _SINGLETON, _LAST_CONFIG_MTIME
    _SINGLETON = None
    _LAST_CONFIG_MTIME = 0.0


def get_active_backend() -> str:
    """获取当前激活的后端名称"""
    return get_reasoner().backend

