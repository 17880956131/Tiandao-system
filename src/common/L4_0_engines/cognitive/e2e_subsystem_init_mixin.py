# -*- coding: utf-8 -*-
"""
E2E 语言桥子系统初始化 Mixin — P168 代码长度治理提取

从 e2e_language_bridge.py 提取的子系统懒加载初始化方法：
  - _init_hud / _init_mcp / _init_action / _init_decision
  - _load_component_registry
  - _init_imagination / _init_vocab_growth / _init_knowledge_extraction
  - _init_dual_camera / _init_self_questioning / _init_component_registry
  - _init_acoustic
"""
from __future__ import annotations

import torch
from typing import Any, Optional

from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.strict_init import handle_init_error

logger = get_logger("e2e_subsystem_init_mixin")


class E2ESubsystemInitMixin:
    """子系统初始化 Mixin：各外设/服务懒加载"""

    def _init_hud(self) -> None:
        """[Phase 8-耦合-HUD] 懒加载感知转译 HUD（YOLO/STT 第三方语义提示）

        用户思想：模型无法直接理解原始视频/音频，需第三方转译提供语义提示
        （第一视角 HUD 系统面板），随数据积累退火取消。
        """
        try:
            from common.L4_0_engines.cognitive.perception_hud import PerceptionHud
            self._hud = PerceptionHud.get_instance()
            self._activation["hud"] = {"ok": True, "error": None}
            logger.info("感知转译 HUD 已激活（YOLO 视觉 + STT 音频 → 语义提示）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._hud = None
            self._activation["hud"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("感知转译 HUD 激活失败(降级原始感知): %s", e)

    def _init_mcp(self) -> None:
        """[Phase 9-MCP] 懒加载 MCP 工具网关（主系统侧 MCP client）

        工具调用结果经 HUD tool_hint 通道注入（不违背"模型不嵌网络"）。
        """
        try:
            from common.L4_0_engines.cognitive.mcp_hub import MCPHub
            self._mcp = MCPHub.get_instance()
            rep = self._mcp.get_activation_report() if self._mcp else {}
            self._activation["mcp"] = {
                "ok": bool(rep.get("ok", False)),
                "tool_count": rep.get("tool_count", 0),
                "tools": rep.get("tools", []),
                "error": rep.get("failed_reason"),
            }
            if rep.get("ok"):
                logger.info("MCP 工具网关已激活（%d 工具）", rep.get("tool_count", 0))
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._mcp = None
            self._activation["mcp"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("MCP 工具网关激活失败(降级): %s", e)

    def _init_action(self) -> None:
        """[Phase 9-MCP P1] 懒加载动作-环境-感知闭环（physical/simulated）

        动作结果经 HUD action_result 通道注入（与 MCP tool_hint 平行）。
        """
        try:
            from common.L4_0_engines.cognitive.action_loopback import ActionLoopback
            self._action = ActionLoopback.get_instance()
            rep = self._action.get_activation_report() if self._action else {}
            self._activation["action"] = {
                "ok": bool(rep.get("ok", False)),
                "backend": rep.get("backend"),
                "error": rep.get("failed_reason"),
            }
            if rep.get("ok"):
                logger.info("动作闭环已激活（backend=%s）", rep.get("backend"))
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._action = None
            self._activation["action"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("动作闭环激活失败(降级): %s", e)

    def _init_decision(self) -> None:   # 保留方法名向后兼容，委托给统一 loader
        self._load_component_registry()

    # ── 统一动态激活加载器（R1-R9 合规） ──

    def _load_component_registry(self) -> None:
        """[Phase 10-补丁15 P0 v2.0] 配置驱动的组件统一动态激活

        读取 configs/common/registries/component_registry.yaml → importlib 批量动态加载
        → 按 NAME_TO_ATTR 映射 dispatch 到 self._xxx 属性（向后兼容）
        → L8：单组件失败跳过继续；L13：每组件激活状态可审计

        依据：docs/rules/COMPONENT_WIRING_RULES.md R1-R9
        """
        if self._activation.get("component_registry", {}).get("ok"):
            return  # 已加载
        # 属性名映射（配置名 → self._xxx），保持现有消费方兼容
        NAME_TO_ATTR = {
            "consciousness_decision": "_decision",
            "imagination": "_imagination",
            "vocab_growth": "_vocab_growth",
            "knowledge_extraction": "_knowledge_extraction",
            "dual_camera_learner": "_dual_camera",
            "self_questioning": "_self_questioning",
            "hallucination_evaluator": "_hallucination",   # 在 generate 中消费
        }
        reg_cfg = {}
        try:
            import yaml
            from pathlib import Path
            # P327: 通过配置路由加载，不再硬编码路径
            cfg_path = (Path(__file__).parents[5] / "configs"
                        / "component_registry.yaml")  # 降级用原路径
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("component_registry", required=False)
                if _routed:
                    cfg_path = Path(_routed)
            except Exception as e:  # noqa: BLE001
                handle_init_error("e2e_subsystem_init", e, logger=logger)
                logger.warning("_load_component_registry 执行失败: %s", e)
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    reg_cfg = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("e2e_subsystem_init", e, logger=logger)
            logger.warning("_load_component_registry 执行失败: %s", e)
        registry = reg_cfg.get("component_registry", {}) or {}
        if not registry.get("enabled", False):
            self._activation["component_registry"] = {
                "ok": True, "loaded": 0, "note": "配置 disabled",
            }
            return
        import importlib
        loaded = {}
        for name, spec in sorted(registry.items(),
                                 key=lambda x: (x[1].get("priority", 99)
                                                if isinstance(x[1], dict) else 99)):
            if name in ("enabled", "description", "version"):
                continue
            if not isinstance(spec, dict):
                continue
            cls_path = spec.get("class_path", "")
            cls_name = spec.get("class_name", "")
            if not cls_path or not cls_name:
                continue
            try:
                mod = importlib.import_module(cls_path)
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    loaded[name] = {"ok": False, "error": f"类 {cls_name} 不存在"}
                    continue
                attr = NAME_TO_ATTR.get(name)
                if attr is None:
                    # [P0-B5 联动断点修复] 非桥消费组件仅做导入校验——
                    # 此前全部实例化造成 31 个悬挂实例（"伪激活"），实例化
                    # 改由组件自身消费方懒加载（get_instance 惰性创建）
                    loaded[name] = {"ok": True, "class": cls_name,
                                    "policy": "import_only",
                                    "note": "非桥消费组件，实例化由消费方懒加载"}
                    continue
                if hasattr(cls, "get_instance"):
                    instance = cls.get_instance()
                else:
                    instance = cls()
                loaded[name] = {"ok": True, "class": cls_name,
                                "policy": spec.get("policy", "lazy")}
                # 向后兼容：dispatch 到 self._xxx
                if attr and hasattr(self, attr):
                    setattr(self, attr, instance)
            except Exception as e:  # noqa: BLE001
                handle_init_error("e2e_subsystem_init", e, logger=logger)
                loaded[name] = {"ok": False,
                                "error": f"{type(e).__name__}: {e}",
                                "known_issue": spec.get("known_issue")}
        self._activation["component_registry"] = {
            "ok": True,
            "loaded": sum(1 for v in loaded.values() if v.get("ok")),
            "total": len(loaded),
            "components": loaded,
        }
        failed = {k: v for k, v in loaded.items() if not v.get("ok")}
        if failed:
            logger.info("组件注册表: %d/%d 激活，%d 降级: %s",
                        sum(1 for v in loaded.values() if v.get("ok")),
                        len(loaded), len(failed),
                        ", ".join(failed.keys())[:120])

    def _init_imagination(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_vocab_growth(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_knowledge_extraction(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_dual_camera(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_self_questioning(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_component_registry(self) -> None:   # 委托给统一 loader
        self._load_component_registry()

    def _init_acoustic(self) -> None:
        """[Phase 8-耦合-感知-声学回路] 懒加载发声自听回路（TTS + 软件回环）

        用户思想：模型 TTS 发声后，声音经回路回去被"听到"，
        同时传递脉冲（通路A）和文字解析（通路B）——发声-听觉自我监控闭环。
        """
        try:
            from common.L4_0_engines.cognitive.acoustic_loopback import AcousticLoopback
            self._acoustic = AcousticLoopback.get_instance()
            ac_rep = self._acoustic.get_activation_report()
            act = ac_rep.get("activation", {})
            self._activation["acoustic"] = {
                "ok": bool(act.get("ok", False)),
                "error": act.get("error"),
            }
            if act.get("ok"):
                logger.info("声学回路已激活（TTS 发声 + 自听回环）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._acoustic = None
            self._activation["acoustic"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("声学回路激活失败(降级): %s", e)
