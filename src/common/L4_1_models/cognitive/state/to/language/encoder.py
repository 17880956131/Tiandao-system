# -*- coding: utf-8 -*-
"""状态→语言语义编码器 — 绘画修正参数 → 结构化自然语言

将所有绘画过程中的数值参数(像素差异、三线验证分数、光流场、已执行动作)
转换为结构化自然语言描述，使其可通过 Transformer 处理。

转换规则：
  像素差异 → 物体描述 ("苹果叶子缺失" / "盘子形状不圆")
  三线分数 → 综合评估 ("视觉相似度0.6, 语义完整性0.4")
  光流场   → 运动建议 ("在(120,80)处添加曲线, 力度0.7")
  已执行动作 → 上下文记录 ("上一步:向右移动5像素, 压力+0.2")

输出格式: PipelineStateText 包含:
  - user_instruction: 用户原始指令
  - current_state_text: 当前状态描述 (供编码器)
  - recommended_action_text: 推荐修正描述 (供解码器)
  - combined_text: 拼接后的完整文本 (供 Transformer 输入)

与四头Transformer的集成:
  编码器输入: combined_text 的 token 嵌入
  I头提取: current_state_text 中的意图成分 → 调制注意力

用法:
  encoder = StateToLanguageEncoder()
  state_text = encoder.encode(painting_state, target_desc)
  # → "用户要求:画一个红苹果。当前状态:苹果叶子缺失,盘子形状不圆。
  #     视觉相似度0.6。推荐:在(120,80)处添加绿色曲线,力度0.7。"
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("State2Lang")

# 颜色名称映射
COLOR_NAMES = {
    (0.9, 0.1, 0.1): "红色", (0.8, 0.2, 0.1): "深红",
    (1.0, 0.5, 0.1): "橙色", (0.9, 0.8, 0.1): "黄色",
    (0.1, 0.8, 0.1): "绿色", (0.1, 0.6, 0.2): "深绿",
    (0.1, 0.3, 0.8): "蓝色", (0.1, 0.2, 0.5): "深蓝",
    (0.5, 0.2, 0.8): "紫色", (0.8, 0.1, 0.5): "粉色",
    (0.9, 0.9, 0.9): "白色", (0.3, 0.3, 0.3): "深灰",
    (0.1, 0.1, 0.1): "黑色", (0.6, 0.4, 0.2): "棕色",
}

SHAPE_MAP = {"圆": "圆形", "方": "方形", "三角形": "三角",
             "椭圆": "椭圆", "弯条": "弯曲", "流线形": "流线形",
             "梭形": "梭形", "长方": "长方形", "放射": "放射状",
             "不规则": "不规则形状"}


@dataclass
class PipelineStateText:
    user_instruction: str
    current_state_text: str
    recommended_action_text: str
    combined_text: str
    triple_scores: Dict[str, float] = field(default_factory=dict)
    flow_summary: Dict[str, Any] = field(default_factory=dict)
    action_history_context: str = ""
    step_idx: int = 0
    components: 'Any' = None
    text: 'Any' = None
    timestamp: 'Any' = None

    def to_encoder_input(self) -> str:
        """生成 Transformer 编码器输入文本"""
        return self.combined_text

    def to_embedding_hint(self) -> Dict[str, Any]:
        """生成可用于嵌入的特征提示"""
        return {
            "instruction": self.user_instruction,
            "state": self.current_state_text,
            "action": self.recommended_action_text,
            "scores": self.triple_scores,
        }

    def to_tokenized(self, max_len: int = 128) -> List[str]:
        """简单分词 (供无外部分词器时使用)"""
        text = self.combined_text
        tokens = []
        for ch in text:
            if '\u4e00' <= ch <= '\u9fff':
                tokens.append(ch)
            elif ch.isalpha():
                if tokens and tokens[-1] and tokens[-1][-1].isalpha():
                    tokens[-1] += ch
                else:
                    tokens.append(ch)
            elif ch.isdigit() or ch in "+-.,()":
                if tokens and tokens[-1] and (
                    tokens[-1][-1].isdigit()
                        or tokens[-1][-1] in "+-.,()"):
                    tokens[-1] += ch
                else:
                    tokens.append(ch)
            else:
                if ch.strip():
                    tokens.append(ch)
        return tokens[:max_len]


class StateToLanguageEncoderLanguage(BaseModule):
    """绘画状态 → 自然语言编码器

    将绘画闭环产生的所有数值参数转换为自然语言描述，
    确保 Transformer 接收的是语义化输入而非原始数值。
    """

    def __init__(self, max_state_text_len: int = 200):
        self.max_state_text_len = max_state_text_len
        self._step = 0
        self._history: List[PipelineStateText] = []

    def encode(self, canvas_diff: np.ndarray,
                triple_scores: Dict[str, float],
                flow_field: np.ndarray = None,
                performed_actions: List[Dict[str, Any]] = None,
                user_instruction: str = "",
                target_objects: List[Dict[str, Any]] = None,
                step_idx: int = 0) -> PipelineStateText:
        """将绘画状态编码为结构化自然语言

        Args:
            canvas_diff:   [H,W,3] 当前画布与目标的像素差异
            triple_scores: {"kg": 0.3, "tf": 0.4, "nn": 0.2}
            flow_field:    [H,W,2] 逆光流场
            performed_actions: 上一步已执行的动作列表
            user_instruction:  用户原始指令
            target_objects:    目标物体列表
            step_idx:         当前循环步数

        Returns:
            PipelineStateText
        """
        self._step += 1

        state_parts = []
        action_parts = []

        # 1. 像素差异 → 物体缺失/形状描述
        if canvas_diff is not None:
            diff_desc = self._describe_pixel_diff(canvas_diff, target_objects)
            state_parts.append(diff_desc)

        # 2. 三线验证分数 → 综合评估
        score_desc = self._describe_triple_scores(triple_scores)
        state_parts.append(score_desc)

        # 3. 光流场 → 运动方向建议
        if flow_field is not None and flow_field.size > 0:
            flow_desc = self._describe_flow_field(flow_field)
            action_parts.append(flow_desc)

        # 4. 根据三线分数生成推荐动作
        if triple_scores:
            rec_desc = self._generate_action_recommendation(
                triple_scores, target_objects, canvas_diff)
            action_parts.append(rec_desc)

        # 5. 已执行动作 → 上下文记录
        action_context = ""
        if performed_actions and len(performed_actions) > 0:
            action_context = self._describe_performed_actions(
                performed_actions)

        # 组装
        current_state = "。".join(state_parts)
        if len(current_state) > self.max_state_text_len:
            current_state = current_state[:self.max_state_text_len]

        recommended = "。".join(action_parts)

        combined = ("用户要求:" + user_instruction + "。"
                     + "当前状态:" + current_state + "。"
                     + "建议:" + recommended + "。")

        if action_context:
            combined += "历史:" + action_context + "。"
            current_state += "。" + action_context

        result = PipelineStateText(
            user_instruction=user_instruction,
            current_state_text=current_state,
            recommended_action_text=recommended,
            combined_text=combined,
            triple_scores=triple_scores,
            flow_summary=self._summarize_flow(flow_field)
            if flow_field is not None else {},
            action_history_context=action_context,
            step_idx=step_idx,
        )
        self._history.append(result)
        if len(self._history) > 100:
            self._history.pop(0)

        return result

    def _describe_pixel_diff(self, diff: np.ndarray,
                              target_objects: List[Dict[str, Any]] = None
                              ) -> str:
        """像素差异 → 物体描述"""
        d = np.atleast_3d(diff).astype(np.float32)
        if d.max() > 1.0:
            d = d / 255.0

        mean_diff = float(np.mean(np.abs(d)))
        max_diff = float(np.max(np.abs(d)))
        H, W = d.shape[:2]

        parts = []
        if mean_diff > 0.3:
            parts.append("画面与目标差异很大")
        elif mean_diff > 0.15:
            parts.append("画面已接近目标但仍有差距")
        elif mean_diff > 0.05:
            parts.append("画面基本成形,细节待完善")
        else:
            parts.append("画面非常接近目标")

        if target_objects:
            shape_diffs = []
            for obj in target_objects:
                obj_name = obj.get("name", "")
                shape = obj.get("shape", "")
                shape_cn = SHAPE_MAP.get(shape, shape)
                if shape == "圆":
                    center = H // 2, W // 2
                    region = d[
                        max(0, center[0]-H//6):min(H, center[0]+H//6),
                        max(0, center[1]-W//6):min(W, center[1]+W//6)]
                    if region.size > 0:
                        reg_mean = float(np.mean(np.abs(region)))
                        if reg_mean > 0.2:
                            shape_diffs.append(
                                obj_name + "的" + shape_cn + "形状需调整")

            if shape_diffs:
                parts.extend(shape_diffs[:3])

        return "画面状态:" + ",".join(parts)

    def _describe_triple_scores(self, scores: Dict[str, float]) -> str:
        """三线分数 → 评估描述"""
        kg = scores.get("kg", 0.5)
        tf = scores.get("tf", 0.5)
        nn = scores.get("nn", 0.5)
        total = scores.get("total", (kg + tf + nn) / 3)

        kg_w = "物体组成完整" if kg < 0.3 else (
            "物体基本齐全" if kg < 0.6 else "物体缺失较多")
        tf_w = "语义匹配" if tf < 0.3 else (
            "语义部分匹配" if tf < 0.6 else "语义不匹配")
        nn_w = "视觉相似度高" if nn < 0.3 else (
            "视觉有些差异" if nn < 0.6 else "视觉差异大")

        if total < 0.2:
            overall = "接近完成"
        elif total < 0.4:
            overall = "正在接近中"
        elif total < 0.6:
            overall = "还需较多修正"
        else:
            overall = "差距较大"

        return ("综合评估:" + overall + "。KG:" + kg_w + "。TF:" + tf_w
                 + "。NN:" + nn_w)

    def _describe_flow_field(self, flow: np.ndarray) -> str:
        """光流场 → 运动方向描述"""
        if len(flow.shape) < 3:
            return ""
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        max_pos = np.unravel_index(np.argmax(mag), mag.shape)

        mean_dx = float(np.mean(flow[..., 0]))
        mean_dy = float(np.mean(flow[..., 1]))

        dir_desc = ""
        if abs(mean_dx) > 0.1 and abs(mean_dy) > 0.1:
            dir_desc = ("向右" if mean_dx > 0 else "向左") + (
                "下" if mean_dy > 0 else "上") + "调整"
        elif abs(mean_dx) > 0.1:
            dir_desc = ("向右" if mean_dx > 0 else "向左") + "调整"
        elif abs(mean_dy) > 0.1:
            dir_desc = ("向下" if mean_dy > 0 else "向上") + "调整"

        active = float((mag > 0.05).sum()) / max(mag.size, 1)
        if active > 0.5:
            return "大面积需" + dir_desc if dir_desc else "大面积需调整"
        elif active > 0.1:
            return "在坐标(" + str(max_pos[1]) + "," + str(
                max_pos[0]) + ")附近需" + dir_desc if dir_desc else (
                "在坐标(" + str(max_pos[1]) + "," + str(max_pos[0])
                + ")附近需调整")
        else:
            return "小范围微调"

    def _generate_action_recommendation(self,
                                         scores: Dict[str, float],
                                         target_objects: List[Dict[str, Any]],
                                         canvas_diff: np.ndarray = None
                                         ) -> str:
        """根据三线分数生成推荐修正动作"""
        kg = scores.get("kg", 0.5)
        tf = scores.get("tf", 0.5)
        nn = scores.get("nn", 0.5)

        recs = []

        if kg > 0.5 and target_objects:
            obj_names = [o.get("name", "") for o in target_objects[:3]]
            recs.append("完善" + "、".join(obj_names) + "的形状")

        if tf > 0.5:
            recs.append("调整整体构图以匹配语义")

        if nn > 0.5:
            recs.append("加强颜色饱和度和纹理细节")

        if kg > 0.5:
            recs.append("补全缺失的关键部分")

        if not recs:
            recs.append("进行精细微调")

        return "推荐动作:" + "；".join(recs[:3])

    def _describe_performed_actions(self,
                                     actions: List[Dict[str, Any]]) -> str:
        """已执行动作 → 上下文文本"""
        if not actions:
            return ""
        recent = actions[-min(3, len(actions)):]
        parts = []
        for a in recent:
            if a.get("action") == "stroke":
                frm = a.get("from", [0, 0])
                to = a.get("to", [0, 0])
                color = a.get("color", [0, 0, 0])
                color_name = self._nearest_color(tuple(color))
                parts.append("在(" + str(frm[0]) + "," + str(frm[1])
                              + ")画" + color_name + "笔")
        return "上一步:" + "；".join(parts) if parts else ""

    def _nearest_color(self, rgb: Tuple[float, float, float]) -> str:
        """找最近的命名颜色"""
        min_dist = float('inf')
        best = "彩色"
        for c_val, c_name in COLOR_NAMES.items():
            d = ((rgb[0]-c_val[0])**2 + (rgb[1]-c_val[1])**2
                  + (rgb[2]-c_val[2])**2)
            if d < min_dist:
                min_dist = d
                best = c_name
        return best if min_dist < 0.5 else "彩色"

    def _summarize_flow(self, flow: np.ndarray) -> Dict[str, Any]:
        if flow is None or flow.size == 0:
            return {}
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        return {
            "mean_magnitude": round(float(np.mean(mag)), 4),
            "max_position": list(np.unravel_index(np.argmax(mag), mag.shape)),
            "active_ratio": round(float((mag > 0.05).sum()) / mag.size, 4),
        }

    def get_history(self, n: int = 5) -> List[PipelineStateText]:
        return self._history[-n:]

    def reset(self):
        self._step = 0
        self._history.clear()
