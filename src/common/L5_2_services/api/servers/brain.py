# -*- coding: utf-8 -*-
"""
全脑模型统一 API 端点 — 版本化推理 + 模型列表 + 品牌配置

新增三个端点（独立于现有 /api/chat，向后兼容）：
  - POST /api/brain/think    统一推理（支持 model/version 选择）
  - GET  /api/brain/models   可用模型版本列表（前端动态拉取）
  - GET  /api/brand/config   品牌配置（前端动态拉取）

联动文档：docs/design/全脑模型版本化与API统一专项方案.md
联动配置：configs/common/registries/api_registry.yaml §brain
联动注册表：ModelVersionRegistry（多版本共存）
"""

from __future__ import annotations

import os
import sys
import time
import logging
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# 确保项目 src 在 path 中
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


# ── 请求/响应 schema ──

@dataclass
class BrainThinkRequest:
    """全脑模型推理请求 — 标准化 schema"""
    input: str                              # 用户输入文本
    model: str = "whole_brain"              # 模型 ID
    version: str = "latest"                 # 模型版本（"latest" 表示最新）
    stream: bool = False                    # 是否流式返回（当前版本不支持流式，字段预留）
    context: Optional[Dict[str, Any]] = None  # 可选上下文

    @classmethod
    def from_dict(cls, data: dict) -> "BrainThinkRequest":
        return cls(
            input=data.get("input", ""),
            model=data.get("model", "whole_brain"),
            version=data.get("version", "latest"),
            stream=data.get("stream", False),
            context=data.get("context"),
        )

    def validate(self) -> Optional[str]:
        """校验请求，返回错误消息或 None"""
        if not self.input or not self.input.strip():
            return "input 字段不能为空"
        if len(self.input) > 10000:
            return "input 字段过长（上限 10000 字符）"
        return None


@dataclass
class BrainThinkResponse:
    """全脑模型推理响应 — 标准化 schema"""
    text: str                               # 主文本输出
    model: str                              # 实际使用的模型 ID
    version: str                            # 实际使用的版本
    consciousness: Dict[str, Any]           # 意识状态（eci/phi/gwt 等）
    emotion: Dict[str, Any]                 # 情感状态
    latency_ms: float                       # 推理耗时（毫秒）
    degraded: bool                          # 是否降级（版本不可用降级到默认）

    def to_dict(self) -> dict:
        return asdict(self)


# ── 单例缓存 ──

_version_registry = None
_brand_config = None
_brain_soul_instance = None


def _get_version_registry():
    """延迟加载 ModelVersionRegistry 单例"""
    global _version_registry
    if _version_registry is not None:
        return _version_registry
    try:
        from common.L4_1_models.base.registry.model_version_registry import ModelVersionRegistry
        _version_registry = ModelVersionRegistry()
        _version_registry.load_from_configs()
        logger.info("ModelVersionRegistry 加载完成: %d 个版本",
                    len(_version_registry.list_models()))
    except Exception as e:
        logger.error("ModelVersionRegistry 加载失败: %s", e)
        _version_registry = None
    return _version_registry


def _get_brand_config() -> dict:
    """延迟加载品牌配置"""
    global _brand_config
    if _brand_config is not None:
        return _brand_config
    try:
        # 尝试通过 path_canon 定位配置文件
        try:
            from common.L2_0_tools.path.canon import path_canon
            brand_path = str(path_canon.get_configs_dir("brand_config.yaml"))
        except Exception:
            brand_path = os.path.join(_SRC, "..", "configs", "brand_config.yaml")

        if not os.path.exists(brand_path):
            logger.warning("brand_config.yaml 不存在: %s", brand_path)
            _brand_config = _default_brand_config()
            return _brand_config

        with open(brand_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        # 提取前端需要的字段
        _brand_config = {
            "display_name": cfg.get("display_name", "天道"),
            "display_name_en": cfg.get("display_name_en", "Tiandao"),
            "canonical_name": cfg.get("canonical_name", "WholeBrainSystem"),
            "architecture_name": cfg.get("architecture_name", ""),
            "cli_prompt": cfg.get("cli_prompt", "tiandao> "),
            "logger_prefix": cfg.get("logger_prefix", "tiandao"),
            "env_prefix": cfg.get("env_prefix", "TIANDAO"),
            "config_key": cfg.get("config_key", "tiandao"),
        }
        logger.info("品牌配置加载完成: display_name=%s", _brand_config["display_name"])
    except Exception as e:
        logger.error("品牌配置加载失败: %s", e)
        _brand_config = _default_brand_config()
    return _brand_config


def _default_brand_config() -> dict:
    """默认品牌配置（优雅降级）"""
    return {
        "display_name": "天道",
        "display_name_en": "Tiandao",
        "canonical_name": "WholeBrainSystem",
        "architecture_name": "",
        "cli_prompt": "tiandao> ",
        "logger_prefix": "tiandao",
        "env_prefix": "TIANDAO",
        "config_key": "tiandao",
    }


def _get_brain_soul():
    """延迟加载 BrainSoul 单例

    BrainSoul 本身是单例模式，这里只是延迟触发初始化。
    版本差异通过 weight_key 切换权重实现，不创建多个 BrainSoul 实例。
    """
    global _brain_soul_instance
    if _brain_soul_instance is not None:
        return _brain_soul_instance
    try:
        from whole_brain.interfaces.brain_soul import BrainSoul
        _brain_soul_instance = BrainSoul()
        if not getattr(_brain_soul_instance, "_awake", False):
            _brain_soul_instance.awaken(mode="rest_default")
        logger.info("BrainSoul 加载完成")
    except Exception as e:
        logger.error("BrainSoul 加载失败: %s", e)
        _brain_soul_instance = None
    return _brain_soul_instance


# ── 推理执行 ──

def _ollama_fallback(user_input: str) -> str:
    """全脑模型不可用/沉默时，用系统侧 Ollama（阿里 Qwen）兜底生成

    L8：Ollama 不可用/异常 → 返回空串，调用方走原降级提示语。
    定位：第三方模型只作系统侧推理增强，不注入主模型（用户拍板）。
    """
    try:
        from common.L4_0_engines.cognitive.ollama_bridge import OllamaBridge
        bridge = OllamaBridge()
        if bridge is None or not bridge.is_available():
            return ""
        return bridge.chat(
            user_input,
            system_prompt="你是一个简洁的中文助手，请直接回答用户问题。",
        ) or ""
    except Exception as e:  # noqa: BLE001 — L8 兜底不阻断
        logger.debug("Ollama 兜底失败: %s", str(e)[:80])
        return ""


def _execute_think(req: BrainThinkRequest) -> BrainThinkResponse:
    """执行全脑模型推理

    流程：
    1. 从 ModelVersionRegistry 查找版本记录
    2. 获取 BrainSoul 单例
    3. 调用 BrainSoul.think() 执行推理
    4. 标准化响应

    降级策略：
    - 版本不可用 → 降级到默认版本（degraded=true）
    - BrainSoul 不可用 → 返回错误文本（degraded=true）
    """
    start_time = time.time()
    degraded = False
    actual_model = req.model
    actual_version = req.version

    # [P46-A1] 用户交互让位（服务优先）：API 推理入口 = 交互信号 →
    # 训练-服务协调器在 defer_after_interaction_s 内暂停训练（L8 不可用跳过）
    try:
        from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
            ServeTrainCoordinator,
        )
        _stc = ServeTrainCoordinator.get_instance()
        if getattr(_stc, "ok", False):
            _stc.mark_interaction()
    except Exception as e:
        logger.debug("_execute_think 操作失败: %s", e)

    # 1. 查找版本记录
    registry = _get_version_registry()
    version_record = None
    if registry is not None:
        version_record = registry.get(req.model, req.version)
        if version_record is not None:
            actual_model = version_record.model_id
            actual_version = version_record.version
            # 如果请求的版本与实际版本不一致，说明发生了降级或重定向
            if req.version != "latest" and req.version != actual_version:
                degraded = True
        # else: 模型完全不存在，继续降级处理

    # 2. 获取 BrainSoul
    soul = _get_brain_soul()

    # 3. 执行推理
    text_output = ""
    consciousness = {}
    emotion = {}

    if soul is not None:
        try:
            import numpy as np
            # 构造输入（与 chat.py 的 _try_internal_model 一致）
            try:
                from common.L5_2_services.language.tokenizer import TiandaoTokenizer
                tok = TiandaoTokenizer()
                ids = tok.encode(req.input, max_len=64)
            except Exception:
                # tokenizer 不可用时用简单 hash
                ids = [hash(req.input[i:i+3]) % 500
                       for i in range(0, min(len(req.input), 192), 3)]
                if not ids:
                    ids = [0]

            vec = np.zeros(768, dtype=np.float32)
            for i, tid in enumerate(ids[:64]):
                vec[i * 12 % 768] = (tid % 1000) / 1000.0
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                vec = vec / norm

            perception = {
                "text": vec.reshape(1, -1),
                "_scene_meta": {
                    "scene": "API 推理",
                    "text": req.input,
                    "vision_prompt": "",
                    "audio_prompt": "",
                    "touch_prompt": "",
                    "color": "",
                    "concepts": [req.input[:8]],
                },
            }
            result = soul.think(perception)
            if isinstance(result, dict):
                text_output = result.get("text_output", "") or ""
                consciousness = result.get("consciousness", {}) or {}
                emotion = result.get("emotion", {}) or {}
                # [P74-审计发现] 模型沉默检测：think 正常返回但无文本产出
                # 时视为降级（训练中/权重未就绪），避免前端收到空白回复
                if not text_output.strip():
                    degraded = True
                    # [Ollama 桥补丁] 全脑模型沉默 → Qwen 兜底生成（L8 不可用回退提示语）
                    qwen_text = _ollama_fallback(req.input)
                    if qwen_text:
                        text_output = qwen_text
                    else:
                        text_output = ("[模型沉默] 全脑模型未产出回复"
                                       "（训练中或权重未就绪，请稍后再试）")
        except Exception as e:
            logger.error("BrainSoul.think() 调用失败: %s", e)
            text_output = f"[推理失败] {type(e).__name__}: {e}"
            degraded = True
    else:
        # BrainSoul 不可用 — 优雅降级（Ollama Qwen 兜底，不可用则提示语）
        qwen_text = _ollama_fallback(req.input)
        if qwen_text:
            text_output = qwen_text
        else:
            text_output = (f"[系统降级] 全脑模型暂不可用，"
                           f"已收到输入：{req.input[:50]}{'...' if len(req.input) > 50 else ''}")
        degraded = True

    latency_ms = (time.time() - start_time) * 1000

    return BrainThinkResponse(
        text=text_output,
        model=actual_model,
        version=actual_version,
        consciousness=consciousness,
        emotion=emotion,
        latency_ms=round(latency_ms, 2),
        degraded=degraded,
    )


# ── Flask 路由注册 ──

def register_brain_routes(app):
    """将全脑模型 API 路由注册到 Flask app

    用法：
        from common.L5_2_services.api.servers.brain import register_brain_routes
        register_brain_routes(app)

    幂等守卫：同一 app 重复调用时跳过（避免 Flask
    "overwriting an existing endpoint function" 错误）。
    """
    if "handle_brain_think" in app.view_functions:
        logger.debug("brain 路由已注册，跳过重复注册")
        return app
    from flask import request, jsonify

    @app.route("/api/brain/think", methods=["POST"])
    def handle_brain_think():
        """全脑模型统一推理 — 支持模型/版本选择"""
        # [P515] 用户窗口打标：请求进入=任务（source=user），响应完成闭环释放；
        # 任务存在期间活动层（自主循环/学习循环/感知）自动降频让资源。
        # [P515-A2] 与 P46-A1 让位统一：同一用户请求一个入口触发
        # 任务打标 + 交互让位（幂等，_execute_think 内 mark_interaction 兜底）。
        _ats, _ats_tid = None, ""
        try:
            from common.L4_0_engines.infra.activity_task_scheduler import (
                get_activity_task_scheduler,
            )
            _ats = get_activity_task_scheduler()
            _ats_tid = _ats.begin_task(source="user", name="brain.think")
            from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
                ServeTrainCoordinator,
            )
            _stc = ServeTrainCoordinator.get_instance()
            if getattr(_stc, "ok", False):
                _stc.mark_interaction()
        except Exception as e:
            logger.debug("handle_brain_think 操作失败: %s", e)
        try:
            data = request.get_json(silent=True) or {}
            req = BrainThinkRequest.from_dict(data)

            # 校验
            err = req.validate()
            if err is not None:
                return jsonify({"error": err}), 400

            # [P74] 算力计量旁路（L8：不可用跳过）
            try:
                from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
                rm = ResourceMeter.get_instance()
                if rm is not None and getattr(rm, "ok", False):
                    rm.record("inference")
            except Exception as e:
                logger.debug("handle_brain_think 操作失败: %s", e)

            # 执行推理
            resp = _execute_think(req)
            return jsonify(resp.to_dict())

        except Exception as e:
            logger.error("/api/brain/think 异常: %s", e, exc_info=True)
            return jsonify({"error": f"内部错误: {e}"}), 500
        finally:
            if _ats is not None and _ats_tid:
                _ats.end_task(_ats_tid)

    @app.route("/api/brain/models", methods=["GET"])
    def handle_brain_models():
        """可用模型版本列表 — 前端动态拉取"""
        try:
            registry = _get_version_registry()
            if registry is None:
                # 优雅降级：返回默认列表
                return jsonify({
                    "models": [
                        {
                            "model_id": "whole_brain",
                            "version": "1.2",
                            "label": "天道 v1.2",
                            "default": True,
                            "status": "active",
                            "description": "全脑认知意识模型 v1.2（降级默认）",
                        }
                    ],
                    "degraded": True,
                })

            models = registry.list_active_models_for_api()
            return jsonify({"models": models, "degraded": False})

        except Exception as e:
            logger.error("/api/brain/models 异常: %s", e, exc_info=True)
            return jsonify({"error": f"内部错误: {e}"}), 500

    @app.route("/api/sensory/wifi", methods=["GET"])
    def handle_sensory_wifi():
        """[P561] WiFi CSI 感知查询 — 返回 WiFi CSI 编码器状态与感知特征

        无真实 CSI 硬件时降级：返回组件状态 + 合成特征示例（真实数据接入可续训）。
        """
        try:
            sys_iface = None
            try:
                from common.L5_2_services.orchestrators.integration_orchestrator import (
                    IntegrationOrchestrator,
                )
                sys_iface = IntegrationOrchestrator.get_system()
            except Exception:
                sys_iface = None
            comp = getattr(sys_iface, "wifi_encoder", None) if sys_iface is not None else None
            if comp is None:
                return jsonify({
                    "ok": True,
                    "degraded": True,
                    "status": "wifi_encoder_unavailable",
                    "message": "WiFi CSI 编码器未装配（系统未启动或装配失败）",
                })

            import torch
            with torch.no_grad():
                sample = torch.randn(1, 64)  # 合成示例（真实 CSI 数据接入后替换）
                z = comp.encode(sample)
                if isinstance(z, tuple):
                    z = z[0]
                feats = z.detach().numpy().tolist()[0]
                hyp = comp.predict_hypotheses(sample, n=4)
            return jsonify({
                "ok": True,
                "degraded": True,
                "status": "active",
                "latent_dim": 128,
                "input_dim": 64,
                "feature_sample": feats[:16],
                "feature_norm": round(float(sum(abs(v) for v in feats[:16])), 4),
                "hypotheses": {k: (v.tolist()[:4] if hasattr(v, "tolist") else v) for k, v in hyp.items()},
                "note": "合成示例特征（无真实 CSI 硬件）；真实数据接入后可续训",
            })
        except Exception as e:
            logger.error("/api/sensory/wifi 异常: %s", e, exc_info=True)
            return jsonify({"error": f"内部错误: {e}"}), 500

    @app.route("/api/brand/config", methods=["GET"])
    def handle_brand_config():
        """品牌配置 — 前端动态拉取品牌信息"""
        try:
            cfg = _get_brand_config()
            return jsonify(cfg)
        except Exception as e:
            logger.error("/api/brand/config 异常: %s", e, exc_info=True)
            return jsonify(_default_brand_config()), 200

    # [P74] 资源消耗监控数据源（独立监控页 /resources.html 消费；L8 降级不可用返回空结构）
    @app.route("/api/resources", methods=["GET"])
    def handle_resources():
        """资源消耗汇总（电能/流量/算力 三域 + 限额告警 + 防断网护栏状态）"""
        try:
            from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
            m = ResourceMeter.get_instance()
            if m is None or not getattr(m, "ok", False):
                return jsonify({"ok": False, "degraded": True,
                                "reason": getattr(m, "failed_reason", "计量不可用")}), 200
            return jsonify(m.summary())
        except Exception as e:
            logger.error("/api/resources 异常: %s", e, exc_info=True)
            return jsonify({"ok": False, "degraded": True,
                            "error": f"资源计量不可用: {e}"}), 200

    # [P74] 资源消耗监控页（独立页 /resources，与 /api/resources 数据源同服）
    @app.route("/resources")
    def handle_resources_page():
        from flask import send_from_directory
        web_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))))),
            "client", "web")
        return send_from_directory(web_dir, "resources.html")

    logger.info("全脑模型 API 路由已注册: /api/brain/think, /api/brain/models, /api/brand/config, /api/resources, /resources")
    return app


__all__ = [
    "BrainThinkRequest",
    "BrainThinkResponse",
    "register_brain_routes",
]
