# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
# 下沉到 L4_0_engines/cognitive/imagination/ 以消除 L4→L5 反向依赖

import logging
import random
import time
from typing import Any, Dict, List, Set, Tuple

from common.L1_0_definitions.types.cognitive.imagination_types import (
    SimulationResult,
    ImaginationIteration,
    ImaginationResult,
)

logger = logging.getLogger("ImaginationSystem")


class CreativeGenerator(BaseModule):

    CATEGORIES = {
        "水下呼吸": {
            "constraints": ["需要气体交换", "在水中", "不破坏物体本质"],
            "variants": [
                "长出{organ}, 可以在水中{action}",
                "外壳变为多孔材料, 内部有空气腔, 能在水中{action}并交换氧气",
                "表面覆盖一层{adaptation}, 从水中提取{resource}",
                "内部进化出{organ}, 通过{mechanism}实现水下{action}",
                "与{organism}共生, 由共生体提供{benefit}",
            ],
            "organs": ["鳃", "气鳔", "薄膜", "渗透膜", "气泡囊"],
            "actions": ["呼吸", "交换气体", "滤氧", "浮起"],
            "adaptations": ["纳米涂层", "半透膜", "黏液层"],
            "resources": ["溶解氧", "氧气", "空气"],
            "mechanisms": ["渗透压", "化学反应", "电解"],
            "organisms": ["藻类", "细菌", "珊瑚"],
            "benefits": ["氧气", "保护", "能量"],
        },
        "太空": {
            "constraints": ["无重力", "真空", "极端温度"],
            "variants": [
                "由于{reason}, {subject}在太空中{action}",
                "{subject}适应了真空环境, 通过{mechanism}实现{action}",
                "在{gravity_situation}下, {subject}以{pattern}的方式{action}",
            ],
            "reasons": ["失重", "没有空气阻力", "太阳辐射"],
            "actions": ["漂浮", "旋转", "飞行", "变形"],
            "mechanisms": ["自身旋转", "喷射推进", "磁场控制"],
            "gravity_situations": ["微重力", "零重力", "人造重力场"],
            "patterns": ["螺旋", "弹跳", "无规律飘荡", "沿轨道"],
        },
        "飞行": {
            "constraints": ["需要升力", "克服重力", "可持续"],
            "variants": [
                "{subject}长出{organ}, 通过{mechanism}实现飞行",
                "{subject}利用{principle}, 以{pattern}的方式在空中{action}",
                "经过{evolution}后, {subject}获得了{ability}, 能够{action}",
            ],
            "organs": ["翅膀", "螺旋桨", "喷气口", "气囊", "反重力装置"],
            "mechanisms": ["拍打", "旋转", "喷射", "磁悬浮", "热气流"],
            "principles": ["伯努利原理", "反重力", "磁悬浮", "空气动力学"],
            "patterns": ["盘旋", "滑翔", "悬停", "俯冲"],
            "actions": ["飞行", "翱翔", "巡航", "穿越"],
            "evolutions": ["基因突变", "技术改造", "环境适应"],
            "abilities": ["飞行能力", "悬浮能力", "空中机动"],
        },
    }

    def __init__(self, kg_query=None, seed: int = 0):
        self._kg = kg_query
        self._rng = random.Random(seed or int(time.time() * 1000))

    def generate(self, prompt: str, temperature: float = 1.2,
                  correction: str = "", iteration: int = 0) -> str:
        subject = self._extract_subject(prompt)
        category, confidence = self._detect_category(prompt)

        if correction and iteration > 0:
            return self._apply_correction(correction, subject, category)

        if category and confidence > 0.3:
            return self._generate_from_category(subject, category, temperature)

        return self._generate_freeform(prompt, temperature)

    def _extract_subject(self, prompt: str) -> str:
        subjects = ["苹果", "汽车", "石头", "水滴", "椅子", "树",
                    "鱼", "鸟", "云", "手机", "书", "球"]
        for s in subjects:
            if s in prompt:
                return s
        return "物体"

    def _detect_category(self, prompt: str) -> Tuple[str, float]:
        best_score = 0.0
        best_cat = ""
        prompt_clean = (prompt.replace("想象一个", "").replace("想象", "")
                         .replace("能在", " ").replace("可以", " ")
                         .replace("的", " "))
        trigger_map = {
            "飞": "飞行", "呼吸": "水下呼吸", "水下": "水下呼吸",
            "太空": "太空", "宇宙": "太空", "真空": "太空",
        }
        for trigger, category in trigger_map.items():
            if trigger in prompt:
                best_score = 0.5
                best_cat = category
        for cat_name, cat_data in self.CATEGORIES.items():
            score = 0.0
            for c in cat_data.get("constraints", []):
                for word in c.replace("，", " ").replace("、", " ").split():
                    if word in prompt or word in prompt_clean:
                        score += 0.3
            if cat_name in prompt:
                score += 0.5
            if score > best_score:
                best_score = score
                best_cat = cat_name
        return best_cat, min(best_score, 1.0)

    def _generate_from_category(self, subject: str, category: str,
                                  temperature: float) -> str:
        cat = self.CATEGORIES[category]
        variants = cat["variants"]
        variant = self._rng.choice(variants)

        collect_keys = ["organs", "actions", "adaptations", "resources",
                         "mechanisms", "organisms", "benefits", "reasons",
                         "gravity_situations", "patterns", "principles",
                         "evolutions", "abilities"]
        placeholders: Dict[str, List[str]] = {}
        for key in collect_keys:
            if key in cat:
                placeholders[key] = cat[key]
        placeholders["subject"] = [subject]

        if "organs" in placeholders:
            placeholders["organ"] = placeholders["organs"]
        if "actions" in placeholders:
            placeholders["action"] = placeholders["actions"]
        if "reasons" in placeholders:
            placeholders["reason"] = placeholders["reasons"]
        if "mechanisms" in placeholders:
            placeholders["mechanism"] = placeholders["mechanisms"]
        if "adaptations" in placeholders:
            placeholders["adaptation"] = placeholders["adaptations"]

        result = variant
        for key, options in placeholders.items():
            placeholder = "{" + key + "}"
            if placeholder in result:
                if temperature > 0.8:
                    result = result.replace(placeholder, self._rng.choice(options))
                else:
                    result = result.replace(placeholder, options[0])

        return result + "。"

    def _generate_freeform(self, prompt: str, temperature: float) -> str:
        subject = self._extract_subject(prompt)
        if "生长" in prompt:
            templates = [
                (f"{subject}的分子结构中嵌入了自复制纳米机器人, "
                 f"从环境中提取矿物元素, 以每年1毫米的速度缓慢扩展体积。"),
                (f"{subject}表面生长出一层共生苔藓, 苔藓通过光合作用"
                 f"为{subject}提供有机物质, 形成了活体矿物复合体。"),
                (f"{subject}内部晶体结构具有自催化特性, 在特定温度下"
                 f"自发排列生长, 类似生物骨骼的形成过程。"),
            ]
            return self._rng.choice(templates)
        if "唱歌" in prompt or "声音" in prompt:
            templates = [
                (f"{subject}进化出特殊的共鸣腔体, 通过肌肉振动产生"
                 f"多样化的水下声波, 形成了独特的'水下歌声'。"),
                (f"{subject}利用水流经特殊结构的摩擦振动, 发出"
                 f"不同频率的悦耳声响, 实现了水的交响乐。"),
            ]
            return self._rng.choice(templates)
        templates = [
            "在想象中, {subject}获得了前所未有的{property}, 它开始{action}。",
            "{subject}突破了物理常理, 展现出{property}的{aspect}, 仿佛{metaphor}。",
            "由于某个未知的{event}, {subject}发生了{change}, 变成了{result}。",
            "{subject}经过漫长的{evolution}, 演化出了{property}的能力, 能够{action}。",
        ]
        props = ["弹性", "发光", "透明", "磁力", "反重力", "智能", "变色",
                  "变形", "自愈", "分身"]
        actions = ["漂浮", "说话", "飞行", "穿越", "融合", "生长", "发光",
                    "唱歌", "跳舞", "瞬移"]
        aspects = ["奇妙能力", "异常状态", "梦幻景象"]
        metaphors = ["童话中的魔法", "梦境里的幻象", "来自未来的科技"]
        events = ["量子波动", "时空扭曲", "基因突变", "外星干预"]
        changes = ["本质变化", "形态转变", "能力觉醒"]
        results = ["全新的存在", "未知的生命形态", "奇迹般的存在"]
        evolutions = ["进化历程", "环境适应", "突变积累", "共生演化"]

        template = self._rng.choice(templates)
        subject = self._extract_subject(prompt)

        result = template.format(
            subject=subject,
            property=self._rng.choice(props),
            action=self._rng.choice(actions),
            aspect=self._rng.choice(aspects),
            metaphor=self._rng.choice(metaphors),
            event=self._rng.choice(events),
            change=self._rng.choice(changes),
            result=self._rng.choice(results),
            evolution=self._rng.choice(evolutions),
        )
        return result

    def _apply_correction(self, correction: str, subject: str,
                            category: str) -> str:
        aquatic_subjects = {"苹果", "石头", "金属", "物体"}

        if category == "水下呼吸" or (subject in aquatic_subjects and
                                        ("多孔" in correction or "共生" in correction)):
            templates = [
                (f"{subject}的外壳演化为多孔纳米结构, 内部形成气室, "
                 f"能在水中通过微孔膜持续交换溶解氧。"),
                (f"{subject}与微型共生藻形成互惠关系, 藻类光合产氧, "
                 f"{subject}获得水下持久生存能力。"),
                (f"{subject}表面演化出超薄渗透薄膜, 直接从水中提取溶解氧, "
                 f"实现类似鳃的气体交换功能。"),
            ]
            return self._rng.choice(templates)
        if category == "飞行":
            templates = [
                (f"{subject}通过磁悬浮装置抵消重力, 利用空气动力学外形"
                 f"在空中滑翔, 无需传统燃料。"),
                (f"{subject}装备了反重力引擎, 能够垂直起降并以"
                 f"可控速度在空中巡航。"),
            ]
            return self._rng.choice(templates)
        if category == "太空":
            templates = [
                (f"在微重力环境中, {subject}由于内部质量不均匀而自然旋转, "
                 f"不同面受太阳辐射差驱动了视觉上的'舞蹈'效果。"),
                (f"{subject}被封装在透明保护壳内, 在太空站中利用磁力场"
                 f"悬浮并旋转, 呈现出优雅的太空芭蕾。"),
            ]
            return self._rng.choice(templates)
        if "发光" in correction or "透明" in correction:
            return (f"{subject}获得了生物发光特性, 在特定波长下发出荧光, "
                    f"展示出超越自然的视觉奇观。")
        return (f"经修正后: {subject}通过{self._rng.choice(['物理原理','生物进化','工程方案'])} "
                f"实现了自我超越——{self._rng.choice(['部分可行','逻辑自洽','合理推演'])}的结果。")


class RealitySimulator(BaseModule):

    KG_KNOWN_FACTS = {
        "苹果": {
            "has_color": ["红色", "青色", "黄色"],
            "is_a": ["水果", "食物"],
            "has_part": ["果皮", "果肉", "果核", "种子"],
            "needs": ["阳光", "水", "土壤"],
            "cannot": ["飞行", "在水下呼吸", "说话", "自行移动", "唱歌", "跳舞"],
        },
        "汽车": {
            "is_a": ["交通工具", "机械"],
            "has_part": ["发动机", "轮子", "方向盘"],
            "needs": ["燃料", "道路"],
            "cannot": ["飞行(普通)", "在水下行驶(普通)", "自我修复"],
        },
        "鱼": {
            "is_a": ["动物", "水生生物"],
            "has_part": ["鳃", "鳍", "鳞片"],
            "can": ["在水下呼吸", "游泳", "水中运动", "发出声音"],
            "cannot": ["飞行", "在陆地呼吸", "跳舞(陆地意义上)"],
        },
        "鸟": {
            "is_a": ["动物", "飞行生物"],
            "has_part": ["翅膀", "羽毛", "喙"],
            "can": ["飞行", "鸣叫"],
            "cannot": ["在水下呼吸", "无重力飞行"],
        },
        "石头": {
            "is_a": ["矿物", "自然物体"],
            "has_property": ["坚硬", "沉重", "不可生长"],
            "cannot": ["自行移动", "飞行", "生长", "呼吸", "唱歌", "说话"],
        },
    }

    PHYSICS_RULES = {
        "水下呼吸": {
            "feasible_for": ["鱼", "水生生物", "两栖动物"],
            "not_feasible_for": ["苹果", "汽车", "石头", "金属"],
            "contradiction": "{subject}的本质是{essence}, 没有生物呼吸系统",
            "partial_feasible": "{subject}可以通过{workaround}间接实现气体交换",
            "workarounds": ["多孔材料", "共生系统", "化学反应舍氧"],
        },
        "飞行": {
            "feasible_for": ["鸟", "飞机", "气球"],
            "not_feasible_for": ["石头", "苹果(无动力)", "鱼(空中)"],
            "contradiction": "{subject}没有产生升力的结构",
            "partial_feasible": "在{environment}环境下, {subject}可以借助{force}短暂飞行",
            "environments": ["微重力", "强风", "真空"],
            "forces": ["气流", "磁力", "惯性"],
        },
        "太空生存": {
            "feasible_for": ["宇航员(装备)", "卫星", "探测器"],
            "not_feasible_for": ["苹果", "鱼", "鸟(无重力无法飞行)"],
            "contradiction": "{subject}无法在真空和极端温度下维持",
        },
    }

    def __init__(self, world_model=None, kg_query=None):
        self._wm = world_model
        self._kg = kg_query

    def validate(self, idea: str) -> SimulationResult:
        contradictions: List[str] = []
        physics_score = 1.0
        kg_support = 1.0

        subject = self._extract_subject(idea)
        subject_facts = self.KG_KNOWN_FACTS.get(subject, {})

        if subject_facts:
            cannot_list = subject_facts.get("cannot", [])
            for action in cannot_list:
                if action in idea:
                    contradictions.append(
                        f"KG: {subject}不具备'{action}'的能力")
                    kg_support -= 0.3

            can_list = subject_facts.get("can", [])
            for ability in can_list:
                if ability in idea:
                    kg_support = min(1.0, kg_support + 0.1)

        break_keywords = ["发生了本质变化", "突破了物理常理",
                          "变成了全新的存在", "变成了奇迹般的存在",
                          "未知的时空扭曲", "未知的外星干预",
                          "未知的基因突变", "未知的量子波动"]
        for bk in break_keywords:
            if bk in idea:
                physics_score -= 0.3
                contradictions.append(f"物理: 缺乏具体机制('{bk}'过于笼统)")
                break

        for rule_name, rule in self.PHYSICS_RULES.items():
            if rule_name in idea:
                not_feasible = rule.get("not_feasible_for", [])
                if subject in not_feasible:
                    contradiction = rule["contradiction"].format(
                        subject=subject,
                        essence=subject_facts.get("is_a", ["未知物体"])[0])
                    contradictions.append(f"物理: {contradiction}")
                    physics_score -= 0.4

                feasible = rule.get("feasible_for", [])
                if subject in feasible:
                    physics_score = min(1.0, physics_score + 0.2)
                    kg_support = min(1.0, kg_support + 0.2)

        physics_score = max(0.0, physics_score)
        kg_support = max(0.0, kg_support)

        total = (physics_score * 0.5 + kg_support * 0.5)
        feasible = total >= 0.5 and len(contradictions) <= 2

        return SimulationResult(
            feasible=feasible,
            physics_score=round(physics_score, 2),
            kg_support=round(kg_support, 2),
            contradictions=contradictions,
            detail=f"physics={physics_score:.2f} kg={kg_support:.2f} "
                    f"contradictions={len(contradictions)}",
        )

    @staticmethod
    def _extract_subject(idea: str) -> str:
        for s in ["苹果", "汽车", "鱼", "鸟", "石头", "水滴", "树", "云",
                   "手机", "书", "椅子", "球"]:
            if s in idea:
                return s
        return "物体"


class CreativeReflector(BaseModule):

    def reflect(self, simulation: SimulationResult, idea: str) -> str:
        if simulation.feasible and len(simulation.contradictions) == 0:
            return ""

        corrections = []
        for c in simulation.contradictions:
            if "呼吸" in c:
                corrections.append(
                    "建议: 通过外部装置或共生关系实现气体交换, "
                    "例如多孔结构或共生藻类。")
            elif "飞行" in c:
                corrections.append(
                    "建议: 考虑被动飞行可能性——风力气流、磁悬浮、或微重力环境。")
            elif "颜色" in c or "变色" in c or "色变" in c or "光照" in c:
                corrections.append(
                    "建议: 颜色变化可能来自光照角度变化或表面反"
                    "射而非材质本身变色——用光学效果替代化学变化。")
            elif "旋转" in c or "重力" in c:
                corrections.append(
                    "建议: 在微重力下, 旋转是自然的物理结果。")
            elif "真空" in c or "温度" in c:
                corrections.append(
                    "建议: 考虑在封闭生态系统或人造环境中实现。")
            elif "过于笼统" in c or "缺乏具体" in c:
                corrections.append(
                    "建议: 给出具体机制——多孔材料、共生藻类、微重力旋转——"
                    "而不是'未知的时空扭曲'类笼统描述。")
            else:
                corrections.append(
                    "建议: 寻找该能力的间接实现方式——通过工具、"
                    "环境条件、或外部辅助。")

        if not corrections:
            corrections.append(
                "建议: 降低想象的大胆程度, 寻找更接近现实的变体。")

        return " ".join(corrections[:3])

    def score_creativity(self, idea: str) -> float:
        novelty_keywords = ["长出", "变形", "进化", "共生", "纳米",
                            "突破", "未知", "奇迹", "魔法"]
        score = 0.3
        for kw in novelty_keywords:
            if kw in idea:
                score += 0.1
        return min(1.0, score)


__all__ = [
    "CreativeGenerator", "RealitySimulator", "CreativeReflector",
    "SimulationResult", "ImaginationIteration", "ImaginationResult",
]
