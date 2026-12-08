# -*- coding: utf-8 -*-
"""mcp_hub_governance_mixin.py — P830 MCPHub 治理工具 Mixin。

把 P823/P826 MobileGovernanceService 的手机端系统治理 API 收敛为
MCPHub internal 工具 ``mobile_governance``，供本地模型经标准协议
``MCPHub.invoke()`` 调用并拿到结构化 JSON 结果。

设计约束（P145/P168/P363）：
  - 唯一职责：``_tool_mobile_governance(self, args) -> str``，纯 Mixin 挂接，
    不新建独立模块、不碰服务层源码；
  - 后端选择全配置驱动：默认沿用服务配置 ``default_backend``；调用方可传
    ``backend=adb|mock|...``，按 ``backends.<name>.class_path`` importlib
    动态装载——后端类零硬编码；
  - 返回 JSON 字符串：成功 ``{"ok":true,"action":...,"data":...}``；
    服务异常 ``{"ok":false,"action":...,"error":...}``；
    未知 action 抛 ValueError，由 invoke 层统一包装为 ok=False。

作者：徐源泽 + AI 辅助；创建日期：2026-10-20；
工具来源：豆包（生成模型版本不可见，如实标注）。
"""
from __future__ import annotations

import importlib
import json
from typing import Any, Dict


class MCPHubGovernanceMixin:
    """MCPHub 治理能力 Mixin（唯一公共入口 _tool_mobile_governance）。"""

    # action → (服务方法名, 允许透传的参数清单)；与 P826 服务层签名一一对应。
    _GOV_ACTIONS = {
        "self_check": ("self_check", []),
        "list_apps": ("list_apps", ["include_system"]),
        "scan_suspicious": ("scan_suspicious", ["threshold"]),
        "uninstall": ("uninstall", ["pkg", "keep_data", "force"]),
        "cleanup_residue": ("cleanup_residue", ["pkg"]),
        "audit_permissions": ("audit_permissions", ["pkg"]),
        "audit_all_permissions": ("audit_all_permissions", ["top_n"]),
        "revoke_permission": ("revoke_permission", ["pkg", "permission"]),
        "get_cache_sizes": ("get_cache_sizes", ["top_n"]),
        "preview_reclaimable": ("preview_reclaimable", []),
        "clear_cache": ("clear_cache", ["pkg", "full"]),
    }

    def _get_governance_service(self):
        """懒加载 MobileGovernanceService（实例属性缓存，不另造全局单例）。"""
        svc = getattr(self, "_gov_service", None)
        if svc is None:
            from common.L3_0_base.hardware.mobile.mobile_governance import (
                MobileGovernanceService)
            svc = MobileGovernanceService(config_name="mobile_governance")
            self._gov_service = svc
        return svc

    def _attach_backend(self, svc, backend: str) -> None:
        """按配置动态装载指定后端并挂到服务实例（class_path 零硬编码）。"""
        be_conf = (svc.config.get("backends", {}) or {}).get(backend, {}) or {}
        class_path = be_conf.get("class_path", "")
        if not class_path:
            raise ValueError(f"backend [{backend}] 未配置 class_path")
        module_path, _, cls_name = class_path.rpartition(".")
        module = importlib.import_module(module_path)
        cls = getattr(module, cls_name)
        svc.backend = cls(**dict(be_conf.get("default_kwargs") or {}))
        svc._backend_error = None

    def _tool_mobile_governance(self, args: Dict[str, Any]) -> str:
        """MCP internal 工具：P826 手机治理 API 标准协议入口。

        args:
          action（必填枚举，见 _GOV_ACTIONS）；
          backend（可选 adb/mock/shizuku/termux）：指定时动态装载该后端；
          include_system/threshold/pkg/keep_data/force/top_n/permission/full
          按 action 对应关系透传。
        """
        action = str(args.get("action", "") or "").strip()
        mapping = self._GOV_ACTIONS.get(action)
        if mapping is None:
            # 抛异常 → invoke 层统一包装 ok=False（与白名单/校验失败同语义）
            raise ValueError(f"unknown action: {action}")
        method_name, pass_keys = mapping
        svc = self._get_governance_service()
        backend = str(args.get("backend", "") or "").strip()
        try:
            if backend:
                self._attach_backend(svc, backend)
            kwargs = {k: args[k] for k in pass_keys
                      if k in args and args[k] is not None}
            data = getattr(svc, method_name)(**kwargs)
            return json.dumps(
                {"ok": True, "action": action, "data": data},
                ensure_ascii=False, default=str)
        except Exception as exc:
            return json.dumps(
                {"ok": False, "action": action,
                 "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False, default=str)


__all__ = ["MCPHubGovernanceMixin"]
