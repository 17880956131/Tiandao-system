# -*- coding: utf-8 -*-
"""认知测评服务（P3 对外服务，P450 落地）

面向客户端/大众的认知偏差体检服务：
- 客观题（题目库配置化，选项绑定偏差类型）→ 答题评分 → 狼/羊分级 + 纠偏建议；
- 自由文本 assess_text：复用 CognitiveBiasMonitor 直接检测一段话的认知偏差/自我催眠，
  呼应「检测大众因信息差构建的认知偏差」。

定位与合规：
- 配置驱动（P363）：题目库/分级阈值进 configs/common/cognitive/cognitive_assessment.yaml，
  经 config_router 加载，不在代码硬编码路径；
- 服务定位器（L3_0_base.service_locator）：register_service("cognitive_assessment") 注册，
  客户端/API 可 get_service("cognitive_assessment") 消费（客户端服务内容）；
- 判定内核复用：CognitiveBiasMonitor（P450 已落地），不重复实现偏差判定。

狼/羊分级（呼应用户最初「是狼是羊」）：
- 偏差倾向率 = 偏差选项命中数 / 总题数
- 偏差率 ≤ wolf_threshold(0.30) → 狼（独立理性判断强）
- 偏差率 > sheep_high_threshold(0.60) → 羊（易受认知偏差/信息差裹挟，需纠偏）
- 中间 → 羊倾向（提示强化）

用法：
    from common.L5_2_services.cognitive.cognitive_assessment_service import (
        CognitiveAssessmentService)
    svc = CognitiveAssessmentService()
    questions = svc.get_questions()
    report = svc.submit({"q1": "A", "q2": "C", ...})   # → 分级 + 逐题纠偏
    bias = svc.assess_text("所有农民工都没有文化。")      # → 自由文本偏差检测
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.monitor.variants.cognitive_bias_monitor import (
    CognitiveBiasMonitor)

logger = logging.getLogger(__name__)


class CognitiveAssessmentService:
    """认知测评服务：客观题评分（狼/羊分级）+ 纠偏 + 自由文本偏差检测。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._probe = CognitiveBiasMonitor.get_instance()
        self._cfg: Dict[str, Any] = config or self._load_config()
        self._questions: List[Dict[str, Any]] = (
            (self._cfg.get("assessment", {}) or {}).get("questions", []) or [])
        grading = (self._cfg.get("assessment", {}) or {}).get("grading", {}) or {}
        self._wolf_threshold = float(grading.get("wolf_threshold", 0.30))
        self._sheep_high_threshold = float(grading.get("sheep_high_threshold", 0.60))

    # ---- 配置加载（配置驱动，走 config_router）----
    @staticmethod
    def _load_config() -> Dict[str, Any]:
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            return load_yaml_config("cognitive_assessment") or {}
        except Exception:  # noqa: BLE001 — L8 自护
            logger.warning("认知测评题目库加载失败（用空题库）")
            return {}

    # ---- 对外接口 ----
    def get_questions(self) -> List[Dict[str, Any]]:
        """返回题目库（题干 + 选项文本，不暴露正确答案，供答题/展示）。"""
        return [{
            "id": q.get("id"),
            "scenario": q.get("scenario", ""),
            "bias": q.get("bias", ""),
            "options": [{"id": o.get("id"), "text": o.get("text", "")}
                        for o in q.get("options", [])],
        } for q in self._questions]

    def get_question(self, qid: str) -> Optional[Dict[str, Any]]:
        """按题号取单题（含正确答案/纠偏，供解析用）。"""
        for q in self._questions:
            if q.get("id") == qid:
                return q
        return None

    def submit(self, answers: Dict[str, str]) -> Dict[str, Any]:
        """提交答案 {题号: 选项id} → 狼/羊分级 + 逐题纠偏报告。

        Returns:
            {score, bias_rate, grade, grade_label, summary,
             per_question: [{id, chosen, chosen_bias, correct, explanation}]}
        """
        per_question: List[Dict[str, Any]] = []
        bias_hit = 0
        answered = 0
        for q in self._questions:
            qid = q.get("id")
            chosen = (answers or {}).get(qid)
            if chosen is None:
                continue
            answered += 1
            chosen_bias = None
            for o in q.get("options", []):
                if o.get("id") == chosen:
                    chosen_bias = o.get("bias")
                    break
            is_bias = bool(chosen_bias)
            if is_bias:
                bias_hit += 1
            per_question.append({
                "id": qid,
                "scenario": q.get("scenario", ""),
                "chosen": chosen,
                "chosen_text": self._option_text(q, chosen),
                "chosen_bias": chosen_bias or "理性选择",
                "is_bias": is_bias,
                "correct_bias": q.get("bias", ""),
                "explanation": q.get("explanation", ""),
            })
        total = max(1, len(self._questions))
        bias_rate = bias_hit / total
        grade, label = self._grade(bias_rate)
        return {
            "score": {"answered": answered, "bias_hit": bias_hit,
                      "total": len(self._questions)},
            "bias_rate": round(bias_rate, 2),
            "grade": grade,
            "grade_label": label,
            "summary": self._summary(grade, bias_rate),
            "per_question": per_question,
        }

    def assess_text(self, text: str, gradient_norm: Optional[float] = None) -> Dict[str, Any]:
        """对一段自由文本做认知偏差/自我催眠检测（复用探针内核）。"""
        try:
            ev = self._probe.monitor(text=text, gradient_norm=gradient_norm)
            return {
                "detected": ev["detected"],
                "severity": ev["severity"],
                "issue": ev["issue"],
                "correction": self._correction_for(ev),
            }
        except Exception as e:  # noqa: BLE001 — L8
            return {"detected": False, "severity": 0.0,
                    "issue": "", "correction": f"检测异常: {e}"}

    # ---- 内部 ----
    @staticmethod
    def _option_text(q: Dict[str, Any], opt_id: str) -> str:
        for o in q.get("options", []):
            if o.get("id") == opt_id:
                return o.get("text", "")
        return ""

    def _grade(self, bias_rate: float) -> tuple:
        if bias_rate <= self._wolf_threshold:
            return "wolf", "狼"
        if bias_rate > self._sheep_high_threshold:
            return "sheep", "羊"
        return "sheep_tendency", "羊倾向"

    @staticmethod
    def _summary(grade: str, bias_rate: float) -> str:
        if grade == "wolf":
            return (f"认知独立性较强（偏差率 {bias_rate:.0%}）——倾向用数据与多元视角判断，"
                    "较难被信息差/偏见裹挟。建议保持求证习惯，警惕偶发绝对化。")
        if grade == "sheep":
            return (f"认知偏差倾向偏高（偏差率 {bias_rate:.0%}）——易把个别当全体、"
                    "把复杂归单一、把传闻当真。信息差放大风险高，建议建立'查证-对比-归因'三步。")
        return (f"存在羊倾向（偏差率 {bias_rate:.0%}）——部分判断受刻板/绝对化影响，"
                "建议重点复盘选中偏差项的纠偏解释。")

    @staticmethod
    def _correction_for(ev: Dict[str, Any]) -> str:
        if not ev.get("detected"):
            return "未检出显著认知偏差/自我催眠。"
        issue = ev.get("issue", "")
        if "以偏概全" in issue:
            return "纠偏：个别≠全体，用样本/数据说话，警惕'都/全/没有例外'。"
        if "绝对化" in issue or "非黑即白" in issue:
            return "纠偏：多数问题存在中间态与灰度，警惕'要么A要么B/永远/绝不'。"
        if "归因单一" in issue:
            return "纠偏：复杂结果多因多果，列出至少两个以上解释再下结论。"
        if "主观臆断" in issue:
            return "纠偏：先查证信源/数据，再下结论，警惕'凭直觉/肯定/毫无疑问'。"
        if "自我重复" in issue:
            return "纠偏：同一结论复读可能封闭更新，主动寻找反例与不同视角。"
        if "认知固化" in issue:
            return "纠偏：认知梯度趋零即停止更新，建议引入新信息打破固化。"
        if "自我肯定" in issue:
            return "纠偏：全盘自我肯定/拒绝改变是封闭信号，主动接受可证伪的反驳。"
        return "建议对照四类谬误复核该表述。"
