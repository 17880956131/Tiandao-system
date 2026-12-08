# -*- coding: utf-8 -*-
import time
from typing import Dict, Optional, Any, List
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.models_cognitive.kg.slice_manager import KGSliceManager
from common.L3_0_base.models_cognitive.kg.slice.overlay.query import KGSliceOverlayQuery, QueryMode


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.knowledge_graph.tamper_types import (
    TamperSeverity, DefenseAction, TamperReport,
)
_logger = logging.getLogger(__name__)


class KGTamperDetector(BaseModule):
    """
    知识图谱篡改检测器 — 天眼 + 天盾

    防御策略：
    1. 定期校验  — 对比当前活跃 KG 与上一健康切片
    2. 异常定位  — 精确找出被篡改的三元组/节点
    3. 自动修复  — 从健康切片恢复被篡改部分
    4. 分级响应  — LOW(仅记录) → MEDIUM(告警) → HIGH(自动恢复) → CRITICAL(只读模式)
    5. 只读模式  — 禁止任何 KG 写入操作

    和 SliceManager 的区别：
    一 SliceManager 负责"状态记录"，这里是专门的"异常检测+防御"
    """

    def __init__(
        self,
        slice_mgr=None,
        overlay_query=None,
        kg=None,
        check_interval=3600.0,
        node_change_threshold=0.3,
        edge_change_threshold=0.3,
        auto_restore_enabled=True,
        alert_callback=None,
    ):
        super().__init__(name='KGTamperDetector')
        self.slice_mgr = slice_mgr
        self.overlay_query = overlay_query
        self.kg = kg
        self.check_interval = check_interval
        self.node_change_threshold = node_change_threshold
        self.edge_change_threshold = edge_change_threshold
        self.auto_restore_enabled = auto_restore_enabled
        self.alert_callback = alert_callback

        self._last_check_time: float = 0.0
        self._reports: List[TamperReport] = []
        self._report_counter = 0
        self._last_healthy_slice_id: Optional[str] = None

    def tick(self) -> Optional[TamperReport]:
        now = time.time()
        if now - self._last_check_time < self.check_interval:
            return None
        self._last_check_time = now
        return self.check()

    def check(self, baseline_slice_id: Optional[str] = None) -> Optional[TamperReport]:
        if self.kg is None:
            return None

        if baseline_slice_id is None:
            baseline_slice_id = self._last_healthy_slice_id

        if baseline_slice_id is None:
            recent = self.slice_mgr.get_recent_slices(1)
            if recent:
                baseline_slice_id = recent[0]
                self._last_healthy_slice_id = baseline_slice_id

        if baseline_slice_id is None:
            return None

        baseline_nodes, baseline_edges = self.slice_mgr.load_nodes_edges(baseline_slice_id)
        if not baseline_nodes and not baseline_edges:
            return None

        current_nodes_set = set(self.kg.get_all_nodes())
        current_edges_raw = self.kg.get_all_edges()
        current_edges_set = {(s, t, r) for s, t, r, _ in current_edges_raw}

        baseline_nodes_set = set(baseline_nodes.keys())
        baseline_edges_set = {(s, t, r) for s, t, r, _ in baseline_edges}

        total_original = max(len(baseline_nodes_set), 1)
        total_edges_original = max(len(baseline_edges_set), 1)

        added_nodes = current_nodes_set - baseline_nodes_set
        removed_nodes = baseline_nodes_set - current_nodes_set
        added_edges = current_edges_set - baseline_edges_set
        removed_edges = baseline_edges_set - current_edges_set

        node_change_ratio = (len(added_nodes) + len(removed_nodes)) / total_original
        edge_change_ratio = (len(added_edges) + len(removed_edges)) / total_edges_original

        modified_nodes = []
        for nid in current_nodes_set & baseline_nodes_set:
            cur = self.kg.get_node(nid)
            prev = baseline_nodes.get(nid, {})
            if isinstance(cur, dict) and isinstance(prev, dict):
                if cur != prev:
                    modified_nodes.append({
                        "node_id": nid,
                        "current_attrs": {k: str(v)[:100] for k, v in cur.items()},
                        "previous_attrs": {k: str(v)[:100] for k, v in prev.items()},
                    })

        anomalies = []
        severity = TamperSeverity.NONE

        if len(removed_nodes) > 0:
            anomalies.append({
                "type": "nodes_removed",
                "count": len(removed_nodes),
                "samples": list(removed_nodes)[:10],
            })

        if len(removed_edges) > 0:
            anomalies.append({
                "type": "edges_removed",
                "count": len(removed_edges),
                "samples": [f"{s}-{r}->{t}" for s, t, r in list(removed_edges)[:10]],
            })

        if modified_nodes:
            anomalies.append({
                "type": "nodes_modified",
                "count": len(modified_nodes),
                "details": modified_nodes[:5],
            })

        if edge_change_ratio > self.edge_change_threshold or node_change_ratio > self.node_change_threshold:
            if len(removed_edges) > 10 or len(removed_nodes) > 5:
                severity = TamperSeverity.CRITICAL
            elif edge_change_ratio > 0.5 or node_change_ratio > 0.5:
                severity = TamperSeverity.HIGH
            elif edge_change_ratio > self.edge_change_threshold * 1.5:
                severity = TamperSeverity.MEDIUM
            else:
                severity = TamperSeverity.LOW

        action = self._determine_action(severity, anomalies)
        self._execute_defense(action, baseline_slice_id)

        report = TamperReport(
            report_id=self._new_report_id(),
            severity=severity,
            action_taken=action,
            message=self._build_message(severity, anomalies, node_change_ratio, edge_change_ratio),
            detected_at=time.time(),
            anomalies=anomalies,
            restored_from_slice=baseline_slice_id if action == DefenseAction.AUTO_RESTORE else None,
            details={
                "node_change_ratio": node_change_ratio,
                "edge_change_ratio": edge_change_ratio,
                "added_nodes": len(added_nodes),
                "removed_nodes": len(removed_nodes),
                "added_edges": len(added_edges),
                "removed_edges": len(removed_edges),
                "baseline_slice": baseline_slice_id,
            },
        )

        self._reports.append(report)
        if len(self._reports) > 100:
            self._reports.pop(0)

        if action == DefenseAction.AUTO_RESTORE and self.auto_restore_enabled:
            self._last_healthy_slice_id = baseline_slice_id

        if self.alert_callback and severity != TamperSeverity.NONE:
            try:
                self.alert_callback(report)
            except Exception as e:
                _logger.debug("check 执行失败: %s", e)
                import traceback; import logging
                get_logger("kg_tamper_detector").debug('skip: %s', traceback.format_exc()[-120:])
        return report

    def _determine_action(
        self, severity: TamperSeverity, anomalies: List[Dict[str, Any]]
    ) -> DefenseAction:
        if severity == TamperSeverity.NONE:
            return DefenseAction.NONE
        elif severity == TamperSeverity.LOW:
            return DefenseAction.LOG_ONLY
        elif severity == TamperSeverity.MEDIUM:
            return DefenseAction.ALERT
        elif severity == TamperSeverity.HIGH:
            return DefenseAction.AUTO_RESTORE if self.auto_restore_enabled else DefenseAction.ALERT
        elif severity == TamperSeverity.CRITICAL:
            return DefenseAction.LOCKDOWN
        return DefenseAction.NONE

    def _execute_defense(self, action: DefenseAction, baseline_slice_id: str):
        if action == DefenseAction.AUTO_RESTORE:
            if self.kg is not None:
                self.slice_mgr.override_current_kg(baseline_slice_id, self.kg)
                self.logger.warning("自动恢复: KG从切片 %s 恢复", baseline_slice_id[:24])

        elif action == DefenseAction.LOCKDOWN:
            self.slice_mgr.set_readonly(True)
            self.logger.critical("天盾锁定: KG 进入只读模式")

        elif action == DefenseAction.READONLY_MODE:
            self.slice_mgr.set_readonly(True)
            self.logger.warning("只读模式: KG 写入已禁用")

    def _build_message(
        self, severity: TamperSeverity, anomalies: List[Dict[str, Any]],
        node_ratio: float, edge_ratio: float,
    ) -> str:
        if severity == TamperSeverity.NONE:
            return "KG 状态正常"
        parts = [f"检测到 {len(anomalies)} 类异常"]
        parts.append(f"节点变化率: {node_ratio:.1%}, 边变化率: {edge_ratio:.1%}")
        for a in anomalies[:3]:
            parts.append(f"{a['type']}: {a['count']}个")
        return "; ".join(parts)

    def verify_and_query(
        self, subject: str, predicate: str,
    ) -> Dict[str, Any]:
        recent_slices = self.slice_mgr.get_recent_slices(3)
        if not recent_slices:
            return {"status": "no_baseline"}

        result = self.overlay_query.query(subject, predicate, mode=QueryMode.DECAY_AVG)
        if result is None:
            return {"status": "not_found", "subject": subject, "predicate": predicate}

        current = self.overlay_query.query(subject, predicate, mode=QueryMode.CURRENT)
        current_obj = current.object if current else None

        return {
            "status": "verified",
            "subject": subject,
            "predicate": predicate,
            "current_value": current_obj,
            "decay_averaged_value": result.object,
            "decay_confidence": result.confidence,
            "slices_queried": result.total_slices_queried,
            "slices_matched": result.slices_with_match,
            "consensus": (
                "consistent" if current_obj == result.object
                else "divergent"
            ),
            "all_candidates": result.metadata.get("all_candidates", {}),
        }

    def force_restore(self, slice_id: Optional[str] = None) -> Dict[str, Any]:
        if self.kg is None:
            return {"status": "no_kg_wired"}

        restore_id = slice_id
        if restore_id is None:
            recent = self.slice_mgr.get_recent_slices(5)
            for sid in recent:
                if sid != self._last_healthy_slice_id:
                    restore_id = sid
                    break
            if restore_id is None and recent:
                restore_id = recent[0]

        if restore_id is None:
            return {"status": "no_restore_candidate"}

        ok = self.slice_mgr.override_current_kg(restore_id, self.kg)
        if ok:
            self._last_healthy_slice_id = restore_id
            return {"status": "restored", "from_slice": restore_id}
        return {"status": "restore_failed"}

    def get_reports(self, n: int = 20) -> List[Dict[str, Any]]:
        return [
            {
                "report_id": r.report_id,
                "severity": r.severity.value,
                "action": r.action_taken.value,
                "message": r.message,
                "detected_at": r.detected_at,
                "anomaly_count": len(r.anomalies),
            }
            for r in self._reports[-n:]
        ]

    def get_statistics(self) -> Dict[str, Any]:
        all_reports = self._reports
        by_severity = {}
        for r in all_reports:
            s = r.severity.value
            by_severity[s] = by_severity.get(s, 0) + 1
        return {
            "total_checks": len(all_reports),
            "by_severity": by_severity,
            "last_check_time": self._last_check_time,
            "auto_restore_enabled": self.auto_restore_enabled,
            "readonly_mode": self.slice_mgr._readonly_mode,
        }

    def _new_report_id(self) -> str:
        self._report_counter += 1
        return f"tamper_{int(time.time() * 1000)}_{self._report_counter:04d}"


__all__ = [
    "TamperSeverity",
    "DefenseAction",
    "TamperReport",
    "KGTamperDetector",
]
