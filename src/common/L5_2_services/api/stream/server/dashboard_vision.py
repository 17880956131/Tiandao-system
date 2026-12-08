# -*- coding: utf-8 -*-
from __future__ import annotations
r"""dashboard_vision — 统一视觉感知流水线·语义理解与时序聚合层（P512 方案B 优化）

用户架构观（2026-10-07）：图像识别/视频识别、图像理解/视频理解不是碎片功能，
而是同一条处理流水线——视频只是帧序列的时序形态。本模块承载流水线的
语义层与时序层（纯函数/常量），由 dashboard.py 的 _vision_worker 调用：

  输入帧(图像/视频帧) → ①检测识别(YOLO) → ②特征编码 →
  ③语义理解(本模块 _understand_scene) → ④时序聚合(本模块 _temporal_events) →
  ⑤图谱联动 → ⑥认知注入 → ⑦第一视角呈现

诚实说明：③语义理解当前为**规则映射层**（COCO 类目 → 中文场景描述），
非深度学习语义模型——最小可用视觉理解；后续可接入多模态语言模型增强。
"""
from typing import Dict, List, Optional, Set

# ── COCO 80 类目 → 中文映射（识别结果转中文语义）──────────────────
COCO_ZH: Dict[str, str] = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停车标志", "parking meter": "停车计时器", "bench": "长椅",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
    "handbag": "手提包", "tie": "领带", "suitcase": "行李箱", "frisbee": "飞盘",
    "skis": "滑雪板", "snowboard": "滑雪板", "sports ball": "运动球",
    "kite": "风筝", "baseball bat": "棒球棒", "baseball glove": "棒球手套",
    "skateboard": "滑板", "surfboard": "冲浪板", "tennis racket": "网球拍",
    "bottle": "瓶子", "wine glass": "酒杯", "cup": "杯子", "fork": "叉子",
    "knife": "刀", "spoon": "勺子", "bowl": "碗", "banana": "香蕉",
    "apple": "苹果", "sandwich": "三明治", "orange": "橙子", "broccoli": "西兰花",
    "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "披萨", "donut": "甜甜圈",
    "cake": "蛋糕", "chair": "椅子", "couch": "沙发", "potted plant": "盆栽",
    "bed": "床", "dining table": "餐桌", "toilet": "马桶", "tv": "电视",
    "laptop": "笔记本电脑", "mouse": "鼠标", "remote": "遥控器",
    "keyboard": "键盘", "cell phone": "手机", "microwave": "微波炉",
    "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽", "refrigerator": "冰箱",
    "book": "书", "clock": "时钟", "vase": "花瓶", "scissors": "剪刀",
    "teddy bear": "泰迪熊", "hair drier": "吹风机", "toothbrush": "牙刷",
}

# ── 场景语义规则（概念组合 → 场景描述；规则式视觉理解，诚实标注）────
SCENE_RULES: List[tuple] = [
    ({"person", "dining table", "chair"}, "室内会议/就餐场景"),
    ({"person", "chair", "laptop"}, "办公/学习场景"),
    ({"car", "truck", "bus", "traffic light"}, "交通/道路场景"),
    ({"laptop", "keyboard", "mouse", "cell phone"}, "办公/数字设备场景"),
    ({"tv", "remote", "couch"}, "影音娱乐场景"),
    ({"bed", "couch", "potted plant"}, "居家休息场景"),
    ({"dog", "cat", "bird", "horse"}, "动物/宠物场景"),
    ({"bottle", "cup", "knife", "fork", "bowl"}, "餐饮场景"),
    ({"book", "clock", "vase"}, "室内陈设场景"),
    ({"person", "bicycle", "motorcycle"}, "户外出行场景"),
    ({"sports ball", "frisbee", "kite"}, "户外运动场景"),
]


def _zh(c: str) -> str:
    """COCO 类目 → 中文（未知保留原文）"""
    return COCO_ZH.get(c, c)


def understand_scene(concepts: List[str]) -> str:
    """阶段③ 语义理解：识别概念集合 → 场景语义描述（规则映射层）

    规则判定：概念与规则键**共现 ≥2** 才认定场景（单物体不构成场景——
    避免"出现 laptop 就误判办公场景"）。
    """
    cs = {c for c in (concepts or []) if c}
    for keys, desc in SCENE_RULES:
        if len(keys & cs) >= 2:  # 共现 ≥2 → 场景成立
            return desc
    if cs:
        return "包含%s的场景" % "、".join(_zh(c) for c in list(cs)[:3])
    return "未识别到典型物体（视觉输入持续监测中）"


def temporal_events(prev: Optional[Set[str]], cur: Set[str]) -> List[str]:
    """阶段④ 时序聚合（视频形态）：跨帧识别差 → 出现/消失/持续事件

    视频识别 = 图像识别在帧序列上的时序观察：
    出现（新识别物体）、消失（离开视野）、持续（稳定存在）。
    """
    events: List[str] = []
    if prev is None:
        if cur:
            events.append("初始识别:%s" % "、".join(_zh(c) for c in list(cur)[:3]))
        return events
    for c in sorted(cur - prev):
        events.append("出现:%s" % _zh(c))
    for c in sorted(prev - cur):
        events.append("消失:%s" % _zh(c))
    return events


def describe_objects(concepts: List[str]) -> str:
    """识别结果 → 展示文本（"人 0.87 | 笔记本电脑 0.62"）"""
    parts = []
    for c in concepts:
        if isinstance(c, dict):
            parts.append("%s %.2f" % (_zh(c.get("concept", "?")),
                                      c.get("confidence", 0)))
        else:
            parts.append(_zh(str(c)))
    return " | ".join(parts[:5])


def kg_lookup(concepts: List[str]) -> List[dict]:
    """阶段⑤ 图谱联动：识别概念 → 知识图谱关联三元组（跨文件读 data/knowledge）"""
    try:
        import json as _json
        import os as _os
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        p = str(PROJECT_ROOT / "data" / "knowledge" / "knowledge_graph.json")
        if not _os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            g = _json.load(f)
        edges = g.get("edges", []) or []
        out = []
        for e in edges:
            s = str(e.get("source", ""))
            t = str(e.get("target", ""))
            r = str(e.get("relation", ""))
            for c in concepts:
                if c and (c in s or c in t):
                    out.append({"concept": c, "source": s,
                                "relation": r, "target": t})
                    break
        return out[:12]
    except Exception:  # noqa: BLE001 — 图谱缺失/损坏 → 空联动（不阻断流水线）
        return []


def accumulate(accum: dict, objs: List[dict], current_concepts: List[str],
               min_frames: int = 2, min_conf: float = 0.25) -> List[dict]:
    """阶段②注入链增强：跨帧置信度聚合

    同一物体**连续出现 ≥min_frames 帧且平均置信度 ≥min_conf** 才进入聚合概念
    （模型"确认"后注入认知——单帧低置信度视为噪声，不污染认知）。
    accum: {"concept": {"n": 帧数, "sum": 累计置信度}}（调用方跨帧持有）。
    """
    cs = set(current_concepts)
    for c in list(accum):  # 本轮未出现 → 衰减（消失物体清除）
        if c not in cs:
            a = accum[c]
            a["n"] -= 1
            if a["n"] <= 0:
                del accum[c]
    for o in objs:  # 本轮出现 → 累计
        c = o.get("concept", "")
        if not c:
            continue
        a = accum.get(c, {"n": 0, "sum": 0.0})
        a["n"] += 1
        a["sum"] += float(o.get("confidence", 0.0))
        accum[c] = a
    out = []
    for c, a in accum.items():
        if a["n"] >= min_frames and (a["sum"] / a["n"]) >= min_conf:
            out.append({"concept": c, "confidence": round(a["sum"] / a["n"], 3)})
    return out


def scene_switch(prev_energy: Optional[float], cur_energy: float,
                 threshold: float = 0.35) -> tuple:
    """阶段④视频场景分割：帧能量变化率 → 是否场景切换

    画面大幅变化（能量跳变 ≥threshold）判定为镜头/场景切换
    （轻量版场景分割——完整版需像素级变化检测）。
    """
    if prev_energy is None or prev_energy <= 0:
        return False, 0.0
    rate = abs(cur_energy - prev_energy) / max(prev_energy, 1e-6)
    return bool(rate >= threshold), round(float(rate), 3)


def behavior_event(prev_concepts: Optional[Set[str]],
                   cur_concepts: Set[str]) -> List[str]:
    """阶段④视频行为识别（轻量规则式）：物体组合变化 → 行为事件

    例：人 + 电视 → "人 正在 使用 电视"；人进入/离开视野。
    （完整行为识别需 Pose/时序模型——当前为可解释规则层）
    """
    events: List[str] = []
    cur = {c for c in cur_concepts if c}
    prev = {c for c in (prev_concepts or []) if c}
    if "person" in cur:
        devices = cur & {"tv", "laptop", "cell phone", "keyboard", "mouse"}
        for d in sorted(devices):
            events.append("人 正在 使用 %s" % _zh(d))
    if "person" in prev and "person" not in cur:
        events.append("人 离开视野")
    if "person" not in prev and "person" in cur:
        events.append("人 进入视野")
    return events


__all__ = [
    "COCO_ZH", "SCENE_RULES", "understand_scene",
    "temporal_events", "describe_objects", "kg_lookup",
    "accumulate", "scene_switch", "behavior_event",
]
