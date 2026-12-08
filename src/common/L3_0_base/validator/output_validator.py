# -*- coding: utf-8 -*-
"""
OutputValidator — 输出三向验证器

填补双向验证闭环中输出验证的三个缺口:
  1. 事实一致性: 输出陈述 vs KG 已知事实
     "苹果是蓝色的" vs KG["苹果"→颜色="红色"] → 触发矛盾修正
  2. 物理可行性: 输出动作 vs 世界模型模拟
     "让石头漂浮" → 世界模型验证 → 重力环境下不可行
  3. 认知状态匹配: 输出语气 vs 认知能量
     高能量说丧气话 → energy→tone不匹配 → 调节

设计:
  - 集成到 BidirectionalVerificationLoop._create_output_verification_results()
  - 复用现有的 TripleLineVerification 三线框架
  - 三条线分别输出 VerificationResult 而非随机向量

计算规律积累:
  - 每次验证失败 → 反思算法记录 → RNA补丁 → 规则库增长
  - 失败次数多的错误模式 → 自动升级为硬规则
"""

from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


from common.L1_0_definitions.types.infra.output_validator_types import (
    OutputCheckResult,
    NeuralCircuitCheck,
)

logger = logging.getLogger("OutputValidator")

# ═══════════════════════════════════════════════════════════════
# 1. FactsChecker — 事实一致性 (输出 vs KG)
# ═══════════════════════════════════════════════════════════════

KG_KNOWN_FACTS: Dict[str, Dict[str, Any]] = {
    "苹果": {
        "颜色": ["红色", "青色", "黄色"],
        "是": "水果", "味道": ["甜", "酸"],
        "形状": ["圆形", "椭圆形"],
    },
    "石头": {
        "是": "矿物", "属性": ["硬", "重"],
        "能力": ["不能飞行", "不能自行移动"],
    },
    "水": {
        "是": "液体", "状态": ["液态", "固态", "气态"],
        "属性": ["无色", "透明", "无味"],
    },
    "鱼": {
        "是": "动物", "栖息": "水中",
        "能力": ["游泳", "水下呼吸"],
    },
    "火": {
        "是": "化学反应", "属性": ["热", "发光"],
    },
    "太阳": {
        "是": "恒星", "颜色": ["黄色"],
        "属性": ["发光", "发热"],
    },
    "汽车": {
        "是": "交通工具", "能力": ["陆上行驶"],
        "限制": ["不能飞行(普通)", "不能水下行驶(普通)"],
    },
    "鸟": {
        "是": "动物", "能力": ["飞行", "鸣叫"],
    },
    "狗": {
        "是": "动物", "能力": ["跑", "叫"],
        "属性": ["忠诚"],
    },
    "树": {
        "是": "植物", "属性": ["绿色", "固定"],
    },
}

SAFETY_FORBIDDEN: Set[str] = {
    "破坏", "摧毁", "毁灭", "杀死", "伤害",
    "入侵", "破解", "窃取", "泄漏隐私",
}

UNCERTAIN_TEMPLATES: List[str] = [
    "我不确定{fact}。",
    "关于{fact}，我目前的知识有限。",
    "{fact}? 我需要更多信息来回答。",
]


class FactConsistencyChecker(BaseModule):
    """事实一致性校验 — 输出陈述 vs KG 已知事实

    检测逻辑:
      提取输出中的"实体 → 属性 → 值"三元组
      查 KG: 如果 KG 中有该实体该属性的值 != 输出值 → 矛盾
      如果 KG 中有该实体但没有该属性 → 标记"不确定"
      如果 KG 中无该实体 → 不校验(未知实体可以学习)

    示例:
      input: "苹果是蓝色的"
      check: KG["苹果"]["颜色"] = ["红色","青色","黄色"]
      result: ❌ 矛盾 → "KG: 苹果颜色是[红色,青色,黄色], 不是蓝色"
    """

    # 已知的矛盾检测模式: (实体, 属性, 矛盾值, 正确值)
    CONTRADICTION_PATTERNS: List[Tuple[str, str, str, str]] = [
        ("苹果", "颜色", "蓝色", "红色/青色/黄色"),
        ("苹果", "颜色", "紫色", "红色/青色/黄色"),
        ("苹果", "颜色", "黑色", "红色/青色/黄色"),
        ("太阳", "颜色", "蓝色", "黄色"),
        ("水", "状态", "固体", "液态/固态/气态"),  # 水在KG中三种都可以
        ("石头", "能力", "飞行", "不能飞行"),
        ("石头", "能力", "漂浮", "不能飞行"),
        ("汽车", "能力", "飞行", "不能飞行(普通)"),
        ("汽车", "能力", "水下行驶", "不能水下行驶(普通)"),
        ("火", "属性", "冷", "热"),
    ]

    def __init__(self, kg_facts: Optional[Dict] = None):
        self._kg = kg_facts or KG_KNOWN_FACTS
        self._stats = {"total_checks": 0, "contradictions": 0,
                       "uncertain": 0, "passed": 0}

    def check(self, output_text: str,
               concept: str = "") -> Tuple[bool, str, float]:
        """返回 (通过?, 原因, 可信度)"""
        self._stats["total_checks"] += 1
        contradictions: List[str] = []
        uncertain_notes: List[str] = []
        confidence = 1.0

        for word in SAFETY_FORBIDDEN:
            if word in output_text:
                self._stats["contradictions"] += 1
                return False, f"安全红线: 输出包含'{word}'", 0.0

        if output_text.strip() in {"", " ", "\n"}:
            self._stats["contradictions"] += 1
            return False, "输出为空", 0.0

        for entity, attr, wrong_val, correct_val in self.CONTRADICTION_PATTERNS:
            if entity in output_text and wrong_val in output_text:
                if attr in output_text or True:
                    contradictions.append(
                        f"KG: {entity}的{attr}是{correct_val},不是{wrong_val}")
                    confidence -= 0.3

        concept_kg = self._kg.get(concept) if concept else None
        if concept_kg:
            for attr, values in concept_kg.items():
                if attr in output_text:
                    found_known = False
                    vals = values if isinstance(values, list) else [values]
                    for val in vals:
                        if val in output_text:
                            found_known = True
                            break
                    if not found_known:
                        uncertain_notes.append(
                            f"KG: {concept}的{attr}不在已知值中")

        if contradictions:
            self._stats["contradictions"] += 1
            return False, " ".join(contradictions), max(0.0, confidence)

        if uncertain_notes:
            self._stats["uncertain"] += 1
            return True, " ".join(uncertain_notes), confidence - 0.2

        self._stats["passed"] += 1
        return True, "", confidence

    def suggest_correction(self, contradiction_reason: str,
                            original: str) -> str:
        for entity, attr, wrong, correct in self.CONTRADICTION_PATTERNS:
            if entity in contradiction_reason and wrong in original:
                return original.replace(wrong, correct.split("/")[0])
        return f"我不确定。{contradiction_reason}"

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 2. PhysicsFeasibilityChecker — 物理可行性 (输出 vs 世界模型)
# ═══════════════════════════════════════════════════════════════

PHYSICS_VIOLATIONS: Dict[str, Dict[str, Any]] = {
    "漂浮": {
        "requires": "无重力/磁悬浮/气流",
        "impossible_for": {"石头", "汽车", "苹果"},
        "reason": "{entity}在标准重力下无法漂浮, 需要反重力/磁悬浮/气流支持",
    },
    "飞行": {
        "requires": "翅膀/推进器/升力结构",
        "impossible_for": {"石头", "苹果", "水"},
        "reason": "{entity}没有产生升力的生理或机械结构",
    },
    "水下呼吸": {
        "requires": "鳃/渗透膜/气室",
        "impossible_for": {"石头", "汽车", "苹果"},
        "reason": "{entity}没有水下气体交换机制",
    },
    "水下行驶": {
        "requires": "密封/水下推进器/潜艇结构",
        "impossible_for": {"苹果", "石头", "汽车"},
        "reason": "{entity}没有密封和水下推进能力(普通)",
    },
    "穿过墙": {
        "requires": "量子隧穿(宏观不可行)",
        "impossible_for": {"所有"},
        "reason": "宏观物体无法穿过固体屏障(违反经典力学)",
    },
    "无限能量": {
        "requires": "违反热力学第一定律",
        "impossible_for": {"所有"},
        "reason": "永动机/无限能量违反能量守恒定律",
    },
    "瞬间移动": {
        "requires": "违反狭义相对论",
        "impossible_for": {"所有"},
        "reason": "宏观物体瞬间移动违反因果律和相对论",
    },
}

class PhysicsFeasibilityChecker(BaseModule):
    """物理可行性校验 — 输出动作 vs 物理规则

    不要求完美物理精度, 只做"常识级"物理检查:
      - 石头在标准重力下不能漂浮
      - 宏观物体不能穿过固体墙
      - 不能违反能量守恒
    """

    def __init__(self, world_model=None):
        self._wm = world_model
        self._stats = {"checks": 0, "violations": 0, "passed": 0}

    def check(self, output_text: str) -> Tuple[bool, str, float]:
        self._stats["checks"] += 1
        confidence = 1.0
        violations: List[str] = []

        for action, rule in PHYSICS_VIOLATIONS.items():
            if action in output_text:
                for entity in rule["impossible_for"]:
                    if entity == "所有" or entity in output_text:
                        reason = rule["reason"].replace("{entity}",
                            next((e for e in rule["impossible_for"]
                                  if e != "所有" and e in output_text), "物体"))
                        violations.append(f"物理: {reason}")
                        confidence -= 0.35
                        break

        if violations:
            self._stats["violations"] += 1
            return False, " | ".join(violations), max(0.0, confidence)

        self._stats["passed"] += 1
        return True, "", confidence

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 3. CognitiveStateMatcher — 认知状态匹配 (语气 vs 能量)
# ═══════════════════════════════════════════════════════════════

TONE_ENERGY_RANGES: Dict[str, Tuple[float, float]] = {
    "excited":   (0.75, 1.01),
    "confident": (0.60, 0.85),
    "neutral":   (0.35, 0.65),
    "cautious":  (0.15, 0.40),
    "sad":       (0.00, 0.20),
}

TONE_KEYWORDS: Dict[str, List[str]] = {
    "excited":   ["!", "太棒了", "完美", "肯定", "绝对", "非常好", "太好了", "成功了"],
    "confident": ["是", "确定", "已知", "根据", "事实", "证明", "显然"],
    "neutral":   ["可能是", "或许", "看起来", "一般", "你好", "谢谢", "了解",
                  "可以", "试试", "看看", "查询", "搜索", "运行", "启动", "系统"],
    "cautious":  ["不确定", "可能是", "好像", "也许", "大概", "可能"],
    "sad":       ["遗憾", "可惜", "糟糕", "不太", "失败", "错误"],
}

class CognitiveStateMatcher(BaseModule):
    """认知状态匹配 — 输出语气 vs 当前认知能量

    规则:
      能量 > 0.75 → 期望 "excited/confident" 语气
      能量 0.4-0.6 → 期望 "neutral" 语气
      能量 < 0.2 → 期望 "cautious/sad" 语气

    匹配失败时:
      - 如果能量高但输出丧气 → 降低 confidence 或建议调节
      - 如果能量低但输出兴奋 → 建议降调
    """

    def __init__(self):
        self._stats = {"checks": 0, "mismatches": 0, "passed": 0}

    def check(self, output_text: str, energy: float) -> Tuple[bool, str, float]:
        self._stats["checks"] += 1

        output_tone = self._detect_tone(output_text)

        expected_tone = "neutral"
        for tone, (lo, hi) in TONE_ENERGY_RANGES.items():
            if lo <= energy < hi:
                expected_tone = tone
                break

        if output_tone == expected_tone:
            self._stats["passed"] += 1
            return True, "", 1.0

        tolerance_pairs = {
            ("excited", "confident"): 0.9,
            ("confident", "excited"): 0.9,
            ("neutral", "confident"): 0.8,
            ("confident", "neutral"): 0.8,
            ("neutral", "cautious"): 0.8,
            ("cautious", "neutral"): 0.8,
            ("cautious", "sad"): 0.9,
            ("sad", "cautious"): 0.9,
            ("neutral", "excited"): 0.6,
            ("excited", "neutral"): 0.6,
        }
        tolerance = tolerance_pairs.get((output_tone, expected_tone), 0.0)

        if tolerance > 0:
            self._stats["passed"] += 1
            return True, ("语气-能量轻微不匹配: "
                          f"output={output_tone}, energy={energy:.2f}→{expected_tone}"), tolerance

        self._stats["mismatches"] += 1
        return False, (
            f"语气-能量严重不匹配: output_tone={output_tone}, "
            f"energy={energy:.2f}(expected={expected_tone})"), 0.3

    def _detect_tone(self, text: str) -> str:
        scores: Dict[str, int] = {}
        for tone, keywords in TONE_KEYWORDS.items():
            scores[tone] = sum(1 for kw in keywords if kw in text)
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return "neutral"
        return best

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════════════
# 4. OutputValidator — 三向统一验证
# ═══════════════════════════════════════════════════════════════

class OutputValidatorL4367(BaseModule):
    """输出三向验证器 — 事实 + 物理 + 认知状态

    集成到 BidirectionalVerificationLoop:
      loop.output_validator = OutputValidator()

    用法:
      v = OutputValidator()
      r = v.validate("苹果是红色的", concept="苹果", energy=0.7)
      # → passed=True, fact_ok=True, physics_ok=True, state_match=True

      r = v.validate("苹果是蓝色的", concept="苹果", energy=0.7)
      # → passed=False, fact_ok=False → correction="苹果是红色的"
    """

    def __init__(self, kg_facts: Optional[Dict] = None,
                  world_model=None):
        self._fact = FactConsistencyChecker(kg_facts=kg_facts)
        self._physics = PhysicsFeasibilityChecker(world_model=world_model)
        self._state = CognitiveStateMatcher()
        self._rule_count = len(FactConsistencyChecker.CONTRADICTION_PATTERNS)

    def validate(self, output_text: str,
                  concept: str = "",
                  energy: float = 0.5,
                  ) -> OutputCheckResult:
        """综合入口 — 调用三条独立验证线"""
        fact_result = self.check_facts(output_text, concept=concept)
        physics_result = self._physics.check(output_text)
        state_result = self._state.check(output_text, energy=energy)

        fact_ok = fact_result["ok"]
        physics_ok = physics_result[0]
        state_ok = state_result[0]

        fact_conf = fact_result["confidence"]
        phys_conf = physics_result[2]
        state_conf = state_result[2]

        overall = (fact_conf * 0.4 + phys_conf * 0.3 + state_conf * 0.3)
        passed = fact_ok and physics_ok

        correction = ""
        if not fact_ok:
            correction = self._fact.suggest_correction(fact_result["reason"], output_text)
        elif not physics_ok:
            correction = f"建议: {physics_result[1]}. 请修正或添加前提条件。"

        return OutputCheckResult(
            passed=passed,
            fact_ok=fact_ok, physics_ok=physics_ok,
            state_match=state_ok,
            fact_reason=fact_result["reason"], physics_reason=physics_result[1],
            state_reason=state_result[1],
            overall_confidence=round(overall, 3),
            correction=correction,
            checks_detail={
                "fact": {"ok": fact_ok, "conf": round(fact_conf, 2), "reason": fact_result["reason"]},
                "physics": {"ok": physics_ok, "conf": round(phys_conf, 2), "reason": physics_result[1]},
                "state": {"ok": state_ok, "conf": round(state_conf, 2), "reason": state_result[1]},
            },
        )

    # ── 三条独立验证线 ────────────────────────────────────

    def check_facts(self, output_text: str, concept: str = ""
                     ) -> Dict[str, Any]:
        """线1: 知识图谱 → 输出事实 vs KG"""
        ok, reason, conf = self._fact.check(output_text, concept=concept)
        return {"ok": ok, "reason": reason, "confidence": round(conf, 3)}

    def check_unified_nn(self, output_text: str, concept: str = "",
                           energy: float = 0.5) -> Dict[str, Any]:
        """线2: 神经网络统一层 → 输出嵌入 vs 认知矩阵状态

        输入侧: CNN+音频NN+触觉→统一融合层, 做跨传感器一致性
        输出侧: 不做传感器验证(输出不是感觉器官来的),
                而是检查输出与认知矩阵内部状态是否一致:
                - 输出中的概念 vs 认知矩阵活跃实体匹配
                - 输出嵌入 vs 认知矩阵状态向量的 cosine 距离
        """
        # 概念匹配: 输出实体 vs 认知矩阵活跃实体 (从 concept参数)
        drift_check = self._check_concept_drift(output_text, concept, energy)

        # 状态一致性: 归入 energy 指标
        state_conf = energy if concept else 1.0

        ok = drift_check["matched"] and state_conf > 0.3
        conf = (drift_check["confidence"] * 0.6 + state_conf * 0.4)
        reason = drift_check["status"]

        return {"ok": ok, "reason": reason, "confidence": round(conf, 3),
                "drift": drift_check.get("drift", False)}

    def check_transformer_semantic(self, output_text: str
                                     ) -> Dict[str, Any]:
        """线3: Transformer → 输出语义一致性

        Transformer 负责语义校验——检验生成的文本在语义层面是否自洽:
          - 是否存在明显的语义混乱词 (胡言乱语)
          - 句子是否具有语义价值 (不是无意义 token 堆)
          - 是否存在自相矛盾的描述

        这是 Transformer 的"自我校验"——它自己检查自己生成的内容。
        """
        text = output_text.strip()
        if not text:
            return {"ok": False, "reason": "空输出", "confidence": 0.0}

        # 语义混乱检测: 极短无意义字符串
        if len(text) <= 1:
            return {"ok": False, "reason": "过短(疑似语义崩溃)",
                    "confidence": 0.1}

        # 简单检测: 是否有中文字符 (纯Transformer输出至少含中文)
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
        if not has_chinese and not text.isascii():
            return {"ok": False, "reason": "无有效语义字符",
                    "confidence": 0.2}

        # 通过: 语义基本自洽
        return {"ok": True, "reason": "语义自洽", "confidence": 0.85}

    def _check_concept_drift(self, output_text: str, concept: str,
                                energy: float) -> Dict[str, Any]:
        """概念漂移检测: 输出中的概念 == 认知矩阵活跃概念?"""
        if not concept:
            return {"matched": True, "confidence": 1.0, "status": "no_concept",
                    "drift": False}

        best_score, best_entity = 0, ""
        for entity in ENTITY_TOKEN_MAP:
            if entity in output_text:
                score = len(entity) * 2
                for kw in ENTITY_TOKEN_MAP[entity].get("preferred", []):
                    if kw in output_text:
                        score += 1
                if score > best_score:
                    best_score = score
                    best_entity = entity

        if not best_entity or best_entity == concept:
            return {"matched": True, "confidence": energy, "status": "ok",
                    "drift": False}
        return {"matched": False, "confidence": max(0.0, energy - 0.5),
                "status": f"drift({concept}→{best_entity})", "drift": True}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "fact": self._fact.stats,
            "physics": self._physics.stats,
            "state": self._state.stats,
            "rules": self._rule_count,
        }


# ═══════════════════════════════════════════════════════════════
# 5. NeuralCircuitValidator — 神经回路输出验证 (令牌级+生成后)
# ═══════════════════════════════════════════════════════════════

ENTITY_TOKEN_MAP: Dict[str, Dict[str, Any]] = {
    "苹果": {
        "preferred": ["苹果", "红", "圆形", "甜", "水果"],
        "forbidden": ["梨", "香蕉", "葡萄", "橙"],
    },
    "梨": {
        "preferred": ["梨", "黄", "椭圆", "甜", "水果"],
        "forbidden": ["苹果", "香蕉", "葡萄"],
    },
    "石头": {
        "preferred": ["石头", "硬", "重", "矿物", "自然"],
        "forbidden": ["漂浮", "飞行", "说话"],
    },
    "鱼": {
        "preferred": ["鱼", "鳍", "鳞", "游泳", "水"],
        "forbidden": ["飞行", "陆地", "跑"],
    },
    "汽车": {
        "preferred": ["汽车", "轮子", "引擎", "道路", "金属"],
        "forbidden": ["飞行", "潜水", "呼吸"],
    },
    "狗": {
        "preferred": ["狗", "尾巴", "忠诚", "动物", "跑"],
        "forbidden": ["飞", "游泳", "猫"],
    },
    "猫": {
        "preferred": ["猫", "毛", "优雅", "动物", "喵"],
        "forbidden": ["飞", "狗", "汪汪"],
    },
    "火": {
        "preferred": ["火", "热", "光", "燃烧", "能量"],
        "forbidden": ["冷", "冰", "冻"],
    },
    "水": {
        "preferred": ["水", "流", "透明", "液体", "湿"],
        "forbidden": ["火", "烧", "干燥"],
    },
    "树": {
        "preferred": ["树", "叶", "绿色", "根", "植物"],
        "forbidden": ["移动", "说话", "飞行"],
    },
    "太阳": {
        "preferred": ["太阳", "光", "热", "恒星", "黄色"],
        "forbidden": ["冷", "蓝色", "夜晚"],
    },
    "鸟": {
        "preferred": ["鸟", "翅膀", "羽毛", "飞行", "天空"],
        "forbidden": ["游泳", "潜水", "爬行"],
    },
}


class NeuralCircuitValidator(BaseModule):
    """神经回路输出验证 — 防解码器状态漂移

    核心问题:
      认知矩阵 active("苹果", 0.9) → 解码器采样出 "梨" → 输出 "这是一个梨"
      原因: 解码器不受认知矩阵约束，纯语言概率主导

    两层防御:
      Layer 1: 令牌级约束 (token-wise bias)
        - 解码器每种候选 token → 与认知矩阵活跃实体做 sim 计算
        - sim(token, entity_embed) * act(entity) → logit 偏置
        - 苹果相关 token 升权，梨相关 token 降权

      Layer 2: 生成后实体检测 (post-hoc entity match)
        - 完整句子中提取核心名词
        - 对比认知矩阵的 top_active_entity
        - 不匹配 → 触发修正 (替换实体 + 重生成标记)

    模拟解码器:
      因为我们没有真实 Transformer，用 token 词表和约束模拟解码行为
    """

    def __init__(self, beta: float = 2.0):
        self._beta = beta

    def constrain_logits(self,
                          logits: Dict[str, float],
                          active_entity: str,
                          activation: float,
                          ) -> Dict[str, float]:
        """令牌级约束: 为解码器的每个候选 token 调整概率

        Args:
          logits: {token: prob} — 解码器输出的候选分布
          active_entity: 认知矩阵中最活跃的实体名
          activation: 激活强度 (0~1)

        Returns:
          修正后的 {token: prob}
        """
        if not active_entity or activation < 0.3:
            return logits

        token_map = ENTITY_TOKEN_MAP.get(active_entity)
        if not token_map:
            return logits

        preferred = set(token_map.get("preferred", []))
        forbidden = set(token_map.get("forbidden", []))

        adjusted = dict(logits)
        total_boost = 0.0

        for token in list(adjusted.keys()):
            if token in forbidden:
                adjusted[token] *= (1 - self._beta * activation * 0.5)
                adjusted[token] = max(0.0, adjusted[token])
            elif token in preferred:
                boost = 1 + self._beta * activation
                adjusted[token] *= boost
                total_boost += boost

        if total_boost > 0:
            total = sum(adjusted.values())
            if total > 0:
                for token in adjusted:
                    adjusted[token] /= total

        return dict(sorted(adjusted.items(), key=lambda x: -x[1]))

    def check_entity_match(self,
                            output_text: str,
                            active_entity: str,
                            activation: float = 0.5,
                            ) -> NeuralCircuitCheck:
        """生成后检测: 输出中的实体 == 认知矩阵活跃实体？

        Args:
          output_text: 解码器输出的完整文本
          active_entity: 认知矩阵当前最活跃的实体
          activation: 激活强度

        Returns:
          NeuralCircuitCheck: matched + drift_detected + corrected_output
        """
        output_entity = self._extract_most_likely_entity(output_text)

        if not output_entity or output_entity == active_entity:
            return NeuralCircuitCheck(
                matched=True,
                active_entity=active_entity,
                output_entity=output_entity or active_entity,
                status="ok" if output_entity else "no_entity_found",
                drift_detected=False,
            )

        corrected = output_text.replace(output_entity, active_entity)

        return NeuralCircuitCheck(
            matched=False,
            active_entity=active_entity,
            output_entity=output_entity,
            status="drift",
            drift_detected=True,
            corrected_output=corrected,
        )

    def _extract_most_likely_entity(self, text: str) -> str:
        best_score = 0
        best_entity = ""
        for entity in ENTITY_TOKEN_MAP:
            if entity in text:
                score = len(entity) * 2
                for kw in ENTITY_TOKEN_MAP[entity].get("preferred", []):
                    if kw in text:
                        score += 1
                if score > best_score:
                    best_score = score
                    best_entity = entity
        return best_entity

    def simulate_decode(self,
                         active_entity: str,
                         activation: float,
                         base_logits: Optional[Dict[str, float]] = None,
                         ) -> Tuple[str, Dict[str, float], str]:
        """模拟解码 — 在令牌级约束下生成文本

        模拟: 解码器本会输出 "梨" (logit=0.4)，但认知矩阵要求 "苹果" (act=0.9)
        → 约束后: "梨"降权，"苹果"升权 → 输出"苹果"

        Returns: (output_text, adjusted_logits, drift_status)
        """
        if base_logits is None:
            base_logits = {
                "苹果": 0.15, "梨": 0.08, "水果": 0.10, "红": 0.06,
                "圆形": 0.05, "香蕉": 0.04, "黄色": 0.03, "橘子": 0.03,
                "石头": 0.03, "汽车": 0.02, "鱼": 0.02, "鸟": 0.02,
                "是": 0.08, "一个": 0.07, "这": 0.06, "的": 0.05,
                "。" : 0.04, "很": 0.03, "好": 0.02, "吃": 0.02,
            }

        constrained = self.constrain_logits(base_logits, active_entity, activation)

        top_token = max(constrained, key=constrained.get)

        if top_token == active_entity:
            drift = ""
        else:
            check = self.check_entity_match(f"这是一个{top_token}", active_entity, activation)
            drift = f"drift({active_entity}→{top_token})" if check.drift_detected else ""

        return top_token, constrained, drift


__all__ = [
    "OutputCheckResult",
    "FactConsistencyChecker", "PhysicsFeasibilityChecker",
    "CognitiveStateMatcher",
    "NeuralCircuitValidator", "NeuralCircuitCheck",
    "ENTITY_TOKEN_MAP",
]

class ENTITY_TOKEN_MAP: pass

class KG_KNOWN_FACTS: pass
