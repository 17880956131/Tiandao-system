# -*- coding: utf-8 -*-
"""
词元计量与配额模块（TokenMeter）— 词元↔流量计价模型落地实现

核心定义（用户确认）:
  1 词元 = 1 字节（简化换算基准）
  1G 词元 = 1GB（1024³ 换算）
  100G 词元 = 100GB

双锚点混合定价（用户确认）:
  锚点A: 互联网流量历史价（拨号 ¥60-100/GB → 3G ¥30-50/GB → 现代 ¥0.3-1/GB）
  锚点B: LLM API 市价成本（约 ¥3000-6000/GB 词元, 混合输入输出折算）
  混合: 成本保底（锚点B 不低于成本）+ 流量感知定价（锚点A 的梯度感知）

功能:
  - estimate_tokens(text)   估算 token（复用词数×1.3 模式）
  - record_usage()          记录词元消耗（输入/输出/合计）
  - get_usage_report()      统计报告（含 GB 换算 + 当前阶梯）
  - check_quota()           配额检查 + 阶梯提醒 + 超限策略
  - 持久化到 data/token_usage/usage.jsonl

用法:
  meter = TokenMeter()
  meter.record_usage(prompt_tokens=1200, completion_tokens=800, context="train")
  report = meter.get_usage_report()
  quota = meter.check_quota()
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_l = logging.getLogger("TokenMeter")

# 换算常量（1 词元 = 1 字节）
BYTES_PER_TOKEN = 1
GB_BYTES = 1024 ** 3
TOKENS_PER_GB = GB_BYTES // BYTES_PER_TOKEN  # 1GB = 10.7亿 词元

# ── 能量锚点 C 常量（词元能量等价分析专项） ──
# 每 token 计算能耗 ~2J（产生）; 传输能耗 ~10⁻⁵~10⁻⁴J（忽略不计）
JOULES_PER_TOKEN = 2.0                # 产生能耗估算（焦耳/token）
KWH_PER_JOULE = 2.77777778e-7         # 1 J = 2.78×10⁻⁷ kWh
PRICE_PER_KWH_CNY = 0.5               # 电价（元/kWh）基准
# 每 M token 纯电成本 ≈ 2J × 2.78e-7 kWh/J × 0.5 元/kWh × 1e6 ≈ 0.278 元
ENERGY_COST_PER_MTOKEN_CNY = (
    JOULES_PER_TOKEN * KWH_PER_JOULE * PRICE_PER_KWH_CNY * 1_000_000
)

# ── 双锚点混合定价表（阶梯） ──
# anchor_a: 流量历史价锚点(元/GB), anchor_b: LLM成本锚点(元/GB词元),
# anchor_c: 电价底线锚点(元/GB词元, 由 ENERGY_COST_PER_MTOKEN 折算),
# price: 混合建议价(元/月) —— 三锚点取最高: max(B×1.2, A×系数, C×1.2)
def _anchor_c_per_gb() -> float:
    """锚点 C: 电价底线（元/GB 词元）"""
    return ENERGY_COST_PER_MTOKEN_CNY * 1024.0  # 1GB = 1024M 词元

TIER_CONFIG: List[Dict[str, Any]] = [
    {"name": "免费体验", "quota_tokens": 1_000_000,        "quota_gb": 0.001,
     "anchor_a": 60.0, "anchor_b": 3000.0, "anchor_c": _anchor_c_per_gb(), "price_cny": 0.0},
    {"name": "入门",    "quota_tokens": 100_000_000,       "quota_gb": 0.1,
     "anchor_a": 50.0, "anchor_b": 3500.0, "anchor_c": _anchor_c_per_gb(), "price_cny": 19.0},
    {"name": "标准",    "quota_tokens": 1_073_741_824,     "quota_gb": 1.0,
     "anchor_a": 40.0, "anchor_b": 4000.0, "anchor_c": _anchor_c_per_gb(), "price_cny": 99.0},
    {"name": "专业",    "quota_tokens": 10_737_418_240,    "quota_gb": 10.0,
     "anchor_a": 10.0, "anchor_b": 4500.0, "anchor_c": _anchor_c_per_gb(), "price_cny": 699.0},
    {"name": "旗舰",    "quota_tokens": 107_374_182_400,   "quota_gb": 100.0,
     "anchor_a": 1.0,  "anchor_b": 5000.0, "anchor_c": _anchor_c_per_gb(), "price_cny": 4999.0},
]

WARN_RATIOS = (0.6, 0.8, 0.95)  # 阶梯提醒阈值: 60% / 80% / 95%


class TokenMeter:
    """词元计量与配额模块（单例）"""

    _instance: Optional["TokenMeter"] = None
    _lock = threading.RLock()

    def __init__(self, data_dir: str = "data/token_usage"):
        self._data_dir = data_dir
        self._usage_file = os.path.join(data_dir, "usage.jsonl")
        self._usage_log: List[Dict[str, Any]] = []
        self._total_tokens = 0
        self._total_prompt = 0
        self._total_completion = 0
        self._by_context: Dict[str, int] = {}
        self._lock = threading.RLock()
        self._load()

    @classmethod
    def get_instance(cls, data_dir: str = "data/token_usage") -> "TokenMeter":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(data_dir=data_dir)
        return cls._instance

    # ── 持久化 ──

    def _load(self) -> None:
        try:
            if not os.path.exists(self._usage_file):
                return
            with open(self._usage_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._usage_log.append(entry)
                    tokens = entry.get("total_tokens", 0)
                    self._total_tokens += tokens
                    self._total_prompt += entry.get("prompt_tokens", 0)
                    self._total_completion += entry.get("completion_tokens", 0)
                    ctx = entry.get("context", "other")
                    self._by_context[ctx] = self._by_context.get(ctx, 0) + tokens
        except Exception as e:
            _l.warning("TokenMeter 加载失败: %s", e)

    def _append(self, entry: Dict[str, Any]) -> None:
        try:
            os.makedirs(self._data_dir, exist_ok=True)
            with open(self._usage_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            _l.warning("TokenMeter 写入失败: %s", e)

    # ── token 估算（复用词数×1.3 模式） ──

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """估算文本 token 数（1 词元 = 1 字节换算基准）"""
        if not text:
            return 0
        # 中文按字符数（1字符≈1token），英文按词数×1.3（与 SessionCompactor 一致）
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        words = len(re.findall(r"\w+", text))
        other = max(0, len(text) - cjk - sum(len(w) for w in re.findall(r"\w+", text)))
        return max(1, int(cjk + words * 1.3 + other * 0.5))

    # ── 记录 ──

    def record_usage(self, prompt_tokens: int = 0, completion_tokens: int = 0,
                     context: str = "other", metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """记录一次词元消耗

        Args:
            prompt_tokens: 输入词元
            completion_tokens: 输出词元
            context: 场景标记（train/inference/chat/agent...）
            metadata: 附加元数据（如 model、session_id）

        Returns:
            本次记录 entry
        """
        total = int(prompt_tokens or 0) + int(completion_tokens or 0)
        entry = {
            "timestamp": time.time(),
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "total_tokens": total,
            "context": context,
            "metadata": metadata or {},
        }
        with self._lock:
            self._usage_log.append(entry)
            self._total_tokens += total
            self._total_prompt += entry["prompt_tokens"]
            self._total_completion += entry["completion_tokens"]
            self._by_context[context] = self._by_context.get(context, 0) + total
        self._append(entry)
        return entry

    def record_text(self, prompt_text: str = "", completion_text: str = "",
                    context: str = "other", metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """按文本记录（内部估算 token）"""
        return self.record_usage(
            prompt_tokens=self.estimate_tokens(prompt_text),
            completion_tokens=self.estimate_tokens(completion_text),
            context=context, metadata=metadata,
        )

    # ── 换算 ──

    @staticmethod
    def tokens_to_gb(tokens: int) -> float:
        """词元 → GB（1 词元 = 1 字节）"""
        return tokens / TOKENS_PER_GB

    @classmethod
    def gb_to_tokens(cls, gb: float) -> int:
        """GB → 词元"""
        return int(gb * GB_BYTES)

    # ── 报告与配额 ──

    def get_usage_report(self) -> Dict[str, Any]:
        """统计报告: 总量 + GB 换算 + 按场景分解"""
        return {
            "total_tokens": self._total_tokens,
            "total_gb": round(self.tokens_to_gb(self._total_tokens), 6),
            "prompt_tokens": self._total_prompt,
            "completion_tokens": self._total_completion,
            "by_context": dict(self._by_context),
            "entries": len(self._usage_log),
            "to_100g_ratio": round(self._total_tokens / TIER_CONFIG[-1]["quota_tokens"], 6),
        }

    def check_quota(self, tier_name: str = "旗舰") -> Dict[str, Any]:
        """配额检查 + 阶梯提醒 + 三锚点成本核算

        Args:
            tier_name: 当前用户套餐档位（默认旗舰 100G）

        Returns:
            {tier, quota_tokens, quota_gb, used_tokens, used_gb, ratio,
             warnings, exhausted, anchor_b_implied_cost, anchor_c_energy_cost,
             recommended_price_cny}
        """
        tier = next((t for t in TIER_CONFIG if t["name"] == tier_name), TIER_CONFIG[-1])
        used = self._total_tokens
        ratio = used / tier["quota_tokens"] if tier["quota_tokens"] else 1.0

        warnings = []
        for r in WARN_RATIOS:
            if ratio >= r:
                warnings.append({
                    "ratio": r,
                    "level": "critical" if r >= 0.95 else ("warning" if r >= 0.8 else "notice"),
                    "message": f"词元额度已用 {ratio:.0%}（≥{r:.0%}）",
                })
        # 三锚点混合: B 市价折算 + C 电价底线折算
        anchor_b_cost = used / 1e6 * (tier["anchor_b"] / 1000.0)  # 元
        anchor_c_cost = self.estimate_energy_cost(used)           # 元（纯电费）
        return {
            "tier": tier["name"],
            "quota_tokens": tier["quota_tokens"],
            "quota_gb": tier["quota_gb"],
            "used_tokens": used,
            "used_gb": round(self.tokens_to_gb(used), 6),
            "ratio": round(ratio, 6),
            "warnings": warnings,
            "exhausted": ratio >= 1.0,
            "anchor_a_per_gb": tier["anchor_a"],
            "anchor_b_per_gb": tier["anchor_b"],
            "anchor_c_per_gb": tier["anchor_c"],
            "anchor_b_implied_cost_cny": round(anchor_b_cost, 2),
            "anchor_c_energy_cost_cny": round(anchor_c_cost, 2),
            "recommended_price_cny": tier["price_cny"],
        }

    # ── 能量锚点 C（词元能量等价分析专项） ──

    @classmethod
    def estimate_energy_cost(cls, tokens: int,
                             price_per_kwh: float = PRICE_PER_KWH_CNY) -> float:
        """估算 tokens 的纯电费（元）— 锚点 C 电价底线

        每 token 产生能耗 ~2J（传输能耗 ~10⁻⁵J 忽略不计）:
          kWh = tokens × 2J × 2.78e-7
          电费 = kWh × 电价

        Args:
            tokens: 词元数
            price_per_kwh: 电价（元/kWh），默认 0.5

        Returns:
            纯电费（元）
        """
        return tokens * JOULES_PER_TOKEN * KWH_PER_JOULE * price_per_kwh

    @classmethod
    def energy_cost_per_mtoken(cls, price_per_kwh: float = PRICE_PER_KWH_CNY) -> float:
        """每 M token 纯电成本（元）"""
        return cls.estimate_energy_cost(1_000_000, price_per_kwh)

    def reset(self) -> None:
        """清空计量（测试用）"""
        with self._lock:
            self._usage_log = []
            self._total_tokens = 0
            self._total_prompt = 0
            self._total_completion = 0
            self._by_context = {}
        try:
            os.makedirs(self._data_dir, exist_ok=True)
            with open(self._usage_file, "w", encoding="utf-8") as f:
                f.write("")
        except Exception as e:
            _l.debug("reset 操作失败: %s", e)


__all__ = ["TokenMeter", "TIER_CONFIG", "WARN_RATIOS", "TOKENS_PER_GB",
           "JOULES_PER_TOKEN", "ENERGY_COST_PER_MTOKEN_CNY"]
