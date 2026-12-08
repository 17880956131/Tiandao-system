# -*- coding: utf-8 -*-
"""
词元-流量计价模型验证（词元计量专项）

验证点:
  V1 换算正确: 1G 词元 = 1GB; 100GB = 100G 词元
  V2 估算合理: 中文/英文混合文本估算非零且量级正确
  V3 持久化: 记录后重新实例化, 总量一致
  V4 配额阶梯: 60%/80%/95% warning 逐级触发; 100% exhausted
  V5 回归: 全量测试 0 失败（由全量回归覆盖）
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from common.L2_0_tools.token_meter import TokenMeter, TIER_CONFIG, TOKENS_PER_GB


@pytest.fixture()
def meter():
    """隔离的 TokenMeter（临时数据目录）"""
    tmp = tempfile.mkdtemp(prefix="token_meter_test_")
    m = TokenMeter(data_dir=tmp)
    yield m
    m.reset()


# ── V1: 换算 ──

def test_conversion_gb_tokens(meter):
    """V1: 1G 词元 = 1GB; 100GB = 100G 词元"""
    # 1GB = 1024^3 词元
    assert TokenMeter.tokens_to_gb(1024 ** 3) == 1.0
    assert TokenMeter.tokens_to_gb(TOKENS_PER_GB) == 1.0
    # 100GB 词元
    tokens_100g = TokenMeter.gb_to_tokens(100.0)
    assert tokens_100g == int(100 * 1024 ** 3)
    assert TokenMeter.tokens_to_gb(tokens_100g) == 100.0
    # 旗舰档配额 = 100G 词元
    flagship = TIER_CONFIG[-1]
    assert flagship["quota_gb"] == 100.0
    assert flagship["quota_tokens"] == TokenMeter.gb_to_tokens(100.0)


# ── V2: 估算 ──

def test_estimate_tokens(meter):
    """V2: 中英文混合估算非零且量级合理"""
    zh = TokenMeter.estimate_tokens("你好世界这是一个中文测试")
    assert zh > 0
    en = TokenMeter.estimate_tokens("hello world this is an english test")
    assert en > 0
    mixed = TokenMeter.estimate_tokens("你好 world 混合 123 text")
    assert mixed > 0
    # 中文按字符计（1字≈1token）
    assert zh >= 10
    assert TokenMeter.estimate_tokens("") == 0


def test_record_text_estimates(meter):
    """record_text 自动估算"""
    entry = meter.record_text(prompt_text="请解释认知矩阵", completion_text="认知矩阵是多模态融合核心")
    assert entry["total_tokens"] > 0
    assert entry["prompt_tokens"] > 0 and entry["completion_tokens"] > 0
    assert entry["context"] == "other"


# ── V3: 持久化 ──

def test_persistence(meter):
    """V3: 记录后重新实例化, 总量一致"""
    meter.record_usage(prompt_tokens=1000, completion_tokens=500, context="train")
    meter.record_usage(prompt_tokens=200, completion_tokens=300, context="chat")

    # 重新加载同一目录
    m2 = TokenMeter(data_dir=meter._data_dir)
    report = m2.get_usage_report()
    assert report["total_tokens"] == 2000, f"持久化后总量异常: {report}"
    assert report["prompt_tokens"] == 1200
    assert report["completion_tokens"] == 800
    assert report["by_context"]["train"] == 1500
    assert report["by_context"]["chat"] == 500


# ── V4: 配额阶梯 ──

def test_quota_warning_tiers(meter):
    """V4: 60%/80%/95% warning 逐级触发"""
    flagship = TIER_CONFIG[-1]
    quota = flagship["quota_tokens"]

    # 0% 用量: 无 warning
    q0 = meter.check_quota(tier_name="旗舰")
    assert q0["warnings"] == []
    assert q0["exhausted"] is False

    # 65% 用量: 触发 60% 提醒
    meter.record_usage(prompt_tokens=int(quota * 0.65))
    q65 = meter.check_quota(tier_name="旗舰")
    levels = [w["ratio"] for w in q65["warnings"]]
    assert 0.6 in levels and 0.8 not in levels, f"65% 阶梯异常: {levels}"

    # 85% 用量: 触发 60% + 80%
    meter.record_usage(prompt_tokens=int(quota * 0.20))
    q85 = meter.check_quota(tier_name="旗舰")
    levels = [w["ratio"] for w in q85["warnings"]]
    assert 0.6 in levels and 0.8 in levels and 0.95 not in levels

    # 100% 用量: exhausted
    meter.record_usage(prompt_tokens=int(quota * 0.15))
    q100 = meter.check_quota(tier_name="旗舰")
    assert q100["exhausted"] is True
    assert any(w["ratio"] == 0.95 for w in q100["warnings"])


def test_quota_tiers_config(meter):
    """5 档梯度表完整且递增"""
    assert len(TIER_CONFIG) == 5
    gbs = [t["quota_gb"] for t in TIER_CONFIG]
    assert gbs == sorted(gbs)  # 递增
    assert TIER_CONFIG[0]["price_cny"] == 0  # 免费档
    assert TIER_CONFIG[-1]["price_cny"] > 0  # 旗舰收费


# ── 能量锚点 C（词元能量等价分析专项） ──

def test_energy_cost_per_mtoken(meter):
    """V1: 每 M token 纯电成本 ≈0.28 元（0.5 元/kWh 时）"""
    from common.L2_0_tools.token_meter import (
        ENERGY_COST_PER_MTOKEN_CNY, JOULES_PER_TOKEN,
    )
    cost = TokenMeter.energy_cost_per_mtoken(price_per_kwh=0.5)
    # 2J × 2.78e-7 kWh/J × 0.5 元/kWh × 1e6 = 0.278 元
    assert abs(cost - 0.278) < 0.01, f"每M token 电费异常: {cost}"
    assert abs(ENERGY_COST_PER_MTOKEN_CNY - cost) < 1e-6
    assert JOULES_PER_TOKEN == 2.0


def test_energy_anchor_in_tiers(meter):
    """锚点 C 注入各档位, 且 C < B（电价底线低于市价）"""
    for tier in TIER_CONFIG:
        assert "anchor_c" in tier, f"{tier['name']} 缺 anchor_c"
        assert tier["anchor_c"] > 0
        # 电价底线(元/GB) < 市价锚点(元/GB)
        assert tier["anchor_c"] < tier["anchor_b"], (
            f"{tier['name']}: anchor_c={tier['anchor_c']} 应 < anchor_b={tier['anchor_b']}")


def test_check_quota_energy_fields(meter):
    """V2: check_quota 含锚点 C 能耗成本"""
    meter.record_usage(prompt_tokens=1_000_000)  # 1M token
    q = meter.check_quota(tier_name="旗舰")
    assert "anchor_c_energy_cost_cny" in q
    # 1M token 纯电费 ≈ 0.278 元
    assert abs(q["anchor_c_energy_cost_cny"] - 0.278) < 0.02, q
    assert "anchor_a_per_gb" in q and "anchor_b_per_gb" in q and "anchor_c_per_gb" in q
    # 三锚点关系: C < B
    assert q["anchor_c_per_gb"] < q["anchor_b_per_gb"]

def test_usage_report_fields(meter):
    meter.record_usage(prompt_tokens=100, completion_tokens=50)
    report = meter.get_usage_report()
    assert report["total_tokens"] == 150
    assert "total_gb" in report and report["total_gb"] >= 0.0
    assert "to_100g_ratio" in report
    assert report["entries"] == 1
