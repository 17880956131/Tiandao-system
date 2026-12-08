# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移
# 原位置: common.L4_0_engines.research.vibe.thinker (ActiveIgnorance 类)
# 新位置: common.L3_0_base.runtime.self.validator.active_ignorance (本文件)
# 迁移原因: 主动无知是纯 numpy 验证器 (无训练), 应在系统侧共享层 L3
# 原位置已改为薄壳重导出, 向后兼容
r"""
主动无知 — Born < 阈值 → "超出本模型验证范围" 拒绝回答, 不会编造假答案

设计:
  无梯度, 无 torch 训练, 仅 numpy 验证
  读取 H (HilbertConsciousnessSpace) 的态矢, 评估当前域的 Born 概率
  被 VibeThinkerEngine (混合层) 调用
"""
import numpy as np
from typing import List


class ActiveIgnorance:
    """主动无知 — 不懂不编, 拒绝回答而非产生幻觉"""

    DOMAINS = {
        "math": ["逻辑", "推理", "数学", "抽象"],
        "code": ["逻辑", "语言", "推理", "模式识别"],
        "physics": ["空间", "时间", "现实", "逻辑"],
        "history": ["记忆", "时间", "情感", "现实"],
        "weather": ["感知", "现实", "时间", "空间"],
        "consciousness": ["自我", "意识", "认知"],
    }

    def __init__(self, H, min_conf: float = 0.08, unk_thresh: float = 0.03):
        self.H = H
        self.min_conf = min_conf
        self.unk_thresh = unk_thresh
        self.refusals: List[str] = []

    def check(self, domain: str):
        concepts = self.DOMAINS.get(domain, ["自我", "意识"])
        psi = self.H._state_vec
        # [P214] 兼容 torch.Tensor
        if hasattr(psi, 'detach'):
            psi = psi.detach().cpu().numpy()
        probs = np.abs(psi) ** 2

        confs = [
            float(probs[self.H._basis[n]])
            if n in self.H._basis and self.H._basis[n] < len(probs)
            else 0
            for n in concepts
        ]
        avg = np.mean(confs) if confs else 0
        msgs = {
            "math": "此数学推理超出本模型当前概念空间的验证范围。",
            "code": "此编程问题超出本模型已验证的逻辑路径范围。",
            "history": "此问题涉及历史因果链与制度适配性, 超出本模型验证范围。",
            "weather": "模型未接入天气API, 未学习气温数据。",
            "general": "此问题超出已验证知识范围——为避免幻觉, 拒绝回答。",
        }
        if avg >= self.min_conf:
            return True, "expert", ""
        elif avg >= self.unk_thresh:
            return True, "partial", f"模型在此领域仅有部分知识(置信度{avg:.1%})。"
        else:
            self.refusals.append(domain)
            return False, "unknown", msgs.get(domain, msgs["general"])
