# -*- coding: utf-8 -*-
"""
合规协议框架（ConsentLifecycle + FileOwnershipRegistry）— 跨设备算力池 V2 · L7

用户关切（设计 §3.8）："用户协议、隐私权限申请与收回、资产协议、用户上传文件的
归属权——涉及相关法律法规问题。"

本模块只实现**机制框架**（协议生命周期状态机 + 权限分类 + 文件归属权）；
具体法律条款（PIPL/GDPR 对照、条款文本）由 **compliance-review 插件 + pkulaw
法条检索**产出，不在此编写条文。

机制：
  协议生命周期（ConsentLifecycle，配置驱动）：
    ① 申请  requested  → 明确告知（用途/范围/期限）→ 授权记录留存
    ② 使用  granted    → 按授权范围执行；越权 → 阻断 + 提示
    ③ 收回  revoked    → 立即停用对应权限 + 关联数据处置
    ④ 删除  deleted    → 数据擦除（含已回传聚合中的该用户贡献注销）
  权限分类（默认拒绝，逐项授权）：
    compute_share / knowledge_share / perception_collect / file_upload
  文件归属权（FileOwnershipRegistry）：
    文件所有权归用户；项目仅按授权用于知识提取/训练；撤销授权即删除，可随时处置

L8：配置缺失/异常 → 保守策略（默认拒绝一切越权），不 crash。
"""
from __future__ import annotations

import logging
import os
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("ConsentCompliance")


class PermissionScope(Enum):
    """权限分类（默认拒绝，逐项授权）"""
    COMPUTE_SHARE = "compute_share"           # 计算贡献（参与远端算力池）
    KNOWLEDGE_SHARE = "knowledge_share"       # 训练知识贡献（通用/特点知识回传）
    PERCEPTION_COLLECT = "perception_collect"  # 感知采集（摄像头/麦克风）
    FILE_UPLOAD = "file_upload"                # 文件上传（知识提取/训练用）


class ConsentLifecycle:
    """协议生命周期状态机：requested → granted → revoked/deleted（四态）"""

    REQUESTED, GRANTED, REVOKED, DELETED = "requested", "granted", "revoked", "deleted"

    def __init__(self, user_id: str = "default", default_deny: bool = True,
                 on_data_disposed: Optional[Callable[[str, str], None]] = None):
        self.user_id = user_id
        self.default_deny = default_deny          # 默认拒绝（未授权 → 阻断）
        self.on_data_disposed = on_data_disposed  # 数据处置钩子（revoke/delete 时调用）
        self._consents: Dict[str, Dict[str, Any]] = {}  # scope → {state, purpose, granted_at}
        self._activation = {"ok": True, "loaded": True, "user": user_id,
                            "default_deny": default_deny,
                            "modules": {"lifecycle": "requested/granted/revoked/deleted",
                                        "enforcement": "deny-by-default"}}

    # ── ① 申请 ──

    def request(self, scope: PermissionScope, purpose: str = "",
                duration: Optional[str] = None) -> Dict[str, Any]:
        """功能/权限首次使用 → 申请（明确告知用途/范围/期限 → 记录留存）。"""
        key = scope.value
        now = __import__("time").time()
        self._consents[key] = {
            "state": self.REQUESTED, "purpose": purpose,
            "duration": duration, "requested_at": now, "granted_at": None,
        }
        return {"scope": key, "state": self.REQUESTED, "purpose": purpose}

    # ── ② 授权/使用 ──

    def grant(self, scope: PermissionScope) -> bool:
        """用户授权 → granted（授权记录留存）。"""
        key = scope.value
        if key not in self._consents:
            return False
        self._consents[key]["state"] = self.GRANTED
        self._consents[key]["granted_at"] = __import__("time").time()
        return True

    def is_allowed(self, scope: PermissionScope) -> bool:
        """越权阻断：默认拒绝；仅 granted 放行。"""
        if self.default_deny:
            return self._consents.get(scope.value, {}).get("state") == self.GRANTED
        # 非默认拒绝模式：granted 或已申请未拒绝 → 放行（保守仍要求已申请）
        return self._consents.get(scope.value, {}).get("state") in (self.GRANTED, self.REQUESTED)

    def check(self, scope: PermissionScope) -> Dict[str, Any]:
        """越权检查：allowed + 未授权提示。"""
        ok = self.is_allowed(scope)
        return {"allowed": ok, "scope": scope.value,
                "denied": (not ok and self.default_deny)}

    # ── ③ 收回 ──

    def revoke(self, scope: PermissionScope) -> bool:
        """用户撤回授权 → 立即停用 + 关联数据处置钩子。"""
        key = scope.value
        if self._consents.get(key, {}).get("state") != self.GRANTED:
            return False
        self._consents[key]["state"] = self.REVOKED
        try:
            if self.on_data_disposed is not None:
                self.on_data_disposed(self.user_id, key)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权限收回数据处置失败(降级): %s", str(e)[:100])
        return True

    # ── ④ 删除 ──

    def delete(self, scope: PermissionScope) -> bool:
        """数据擦除（含已回传聚合中的该用户贡献注销）。"""
        key = scope.value
        if key not in self._consents:
            return False
        self._consents[key]["state"] = self.DELETED
        try:
            if self.on_data_disposed is not None:
                self.on_data_disposed(self.user_id, key)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("数据擦除处置失败(降级): %s", str(e)[:100])
        return True

    # ── 查询 ──

    def state_of(self, scope: PermissionScope) -> str:
        return self._consents.get(scope.value, {}).get("state", "unregistered")

    def granted_scopes(self) -> List[str]:
        return [k for k, v in self._consents.items() if v.get("state") == self.GRANTED]

    def get_activation_report(self) -> Dict[str, Any]:
        return {**dict(self._activation), "consents": {
            k: v["state"] for k, v in self._consents.items()}}


class FileOwnershipRegistry:
    """文件归属权：所有权归用户；仅按授权用于知识提取/训练；撤销授权即删除。"""

    def __init__(self):
        self._files: Dict[str, Dict[str, Dict[str, Any]]] = {}  # owner → file_id → {path, note}
        self._activation = {"ok": True, "loaded": True,
                            "modules": {"ownership": "owner→files",
                                        "revoke": "delete-on-revoke"}}

    def register(self, owner: str, file_id: str, path: str, note: str = "") -> bool:
        """登记文件归属（所有权归用户；仅按授权使用）。"""
        if not owner or not file_id or not path:
            return False
        self._files.setdefault(owner, {})[file_id] = {"path": path, "note": note}
        return True

    def get_files(self, owner: str) -> Dict[str, Dict[str, Any]]:
        return dict(self._files.get(owner, {}))

    def revoke(self, owner: str, file_id: str) -> bool:
        """撤销授权 → 删除文件 + 移除归属记录（可随时处置）。L8：删除失败记录不 crash。"""
        entry = self._files.get(owner, {}).get(file_id)
        if entry is None:
            return False
        path = entry.get("path", "")
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("授权撤销文件删除失败(%s): %s", path, str(e)[:100])
        self._files[owner].pop(file_id, None)
        return True

    def revoke_all(self, owner: str) -> int:
        ids = list(self._files.get(owner, {}).keys())
        return sum(1 for fid in ids if self.revoke(owner, fid))

    def get_activation_report(self) -> Dict[str, Any]:
        rep = dict(self._activation)
        rep["total_owners"] = len(self._files)
        rep["total_files"] = sum(len(v) for v in self._files.values())
        return rep


__all__ = ["PermissionScope", "ConsentLifecycle", "FileOwnershipRegistry"]
