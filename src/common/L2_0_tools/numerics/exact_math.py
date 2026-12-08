"""精确数值计算工具 — 从 ai-berkshire 提取并适配天道系统

提供高精度 Decimal 运算和数值验证能力，避免浮点数漂移：
  - exact(): 精确 Decimal 转换
  - fmt_number(): 大数人性化格式化（亿/万亿/B/T/M/K）
  - verify_ratio(): 比值验算（如市值=股价×股本）
  - cross_validate_values(): 多源数据交叉验证
  - benford_law_check(): 本福特定律数据真实性检验
  - safe_divide(): 安全除法
  - percentage_deviation(): 百分比偏差计算

来源: ai-berkshire-main/tools/financial_rigor.py (MIT-like)
适配: 通用化接口，移除金融特定术语，扩展为通用数值工具
"""

import math
from decimal import Decimal, Context, ROUND_HALF_EVEN, InvalidOperation
from typing import Dict, List, Optional, Tuple, Union


# 全局 Decimal 上下文：28 位精度，银行家舍入
_CTX = Context(prec=28, rounding=ROUND_HALF_EVEN)


Numeric = Union[int, float, str, Decimal]


def exact(value: Numeric) -> Decimal:
    """将任意数值转换为精确 Decimal，避免 float 陷阱

    特别注意：float 会先转 str 再转 Decimal，防止二进制浮点误差传入。

    Args:
        value: 输入数值（int/float/str/Decimal）

    Returns:
        Decimal 精确值
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(str(value))


def fmt_number(value: Numeric, unit: str = "", precision: int = 2) -> str:
    """格式化大数字为人类可读形式

    支持单位：亿、万亿、B（十亿）、M（百万）、K（千）

    Args:
        value: 数值
        unit: 单位后缀（如 "元"、"个"、""）
        precision: 小数位数

    Returns:
        格式化后的字符串
    """
    v = float(exact(value))
    abs_v = abs(v)

    if unit.startswith("亿") or unit in ("亿元", "亿港元", "亿美元"):
        suffix = unit[1:] if len(unit) > 1 else ""
        if abs_v >= 10000:
            return f"{v/10000:.{precision}f}万亿{suffix}"
        return f"{v:.{precision}f}{unit}"

    if abs_v >= 1e12:
        return f"{v/1e12:.{precision}f}T"
    if abs_v >= 1e9:
        return f"{v/1e9:.{precision}f}B"
    if abs_v >= 1e6:
        return f"{v/1e6:.{precision}f}M"
    if abs_v >= 1e3:
        return f"{v/1e3:.{precision}f}K"
    return f"{v:,.{precision}f}"


def safe_divide(
    numerator: Numeric,
    denominator: Numeric,
    default: Numeric = 0,
) -> Decimal:
    """安全除法，分母为 0 时返回默认值

    Args:
        numerator: 分子
        denominator: 分母
        default: 分母为 0 时的默认值

    Returns:
        除法结果
    """
    n = exact(numerator)
    d = exact(denominator)
    if d == 0:
        return exact(default)
    return _CTX.divide(n, d)


def percentage_deviation(
    calculated: Numeric,
    reference: Numeric,
) -> float:
    """计算两个值的百分比偏差

    偏差 = |calculated - reference| / |reference| * 100

    Args:
        calculated: 计算值
        reference: 参考值

    Returns:
        偏差百分比（0~100+）
    """
    c = exact(calculated)
    r = exact(reference)
    if r == 0:
        return float("inf") if c != 0 else 0.0
    return float(abs(c - r) / abs(r) * 100)


def verify_ratio(
    factor_a: Numeric,
    factor_b: Numeric,
    reported_product: Numeric,
    label_a: str = "A",
    label_b: str = "B",
    label_product: str = "product",
    tolerance_pct: float = 5.0,
    warn_pct: float = 1.0,
) -> Tuple[bool, float, Decimal]:
    """比值验算：验证 product ≈ A × B

    Args:
        factor_a: 因子 A
        factor_b: 因子 B
        reported_product: 报告的乘积
        label_a: A 的标签名
        label_b: B 的标签名
        label_product: 乘积的标签名
        tolerance_pct: 容忍偏差（超过则失败）
        warn_pct: 警告偏差（超过则警告）

    Returns:
        (是否通过, 偏差百分比, 计算值)
    """
    a = exact(factor_a)
    b = exact(factor_b)
    r = exact(reported_product)

    calculated = _CTX.multiply(a, b)
    dev = percentage_deviation(calculated, r)

    passed = dev <= tolerance_pct
    return passed, dev, calculated


def cross_validate_values(
    values: Dict[str, Numeric],
    field_name: str = "value",
    unit: str = "",
    tolerance_pct: float = 3.0,
) -> Dict:
    """多源数据交叉验证

    从多个来源获取同一指标的值，检验一致性。

    Args:
        values: {来源名: 数值} 字典
        field_name: 字段名（用于输出）
        unit: 单位
        tolerance_pct: 容差百分比

    Returns:
        验证结果字典，包含：
          - passed: 是否通过
          - mean: 均值
          - max_deviation: 最大偏差
          - details: 各来源详情
    """
    if not values:
        return {"passed": False, "error": "no values provided"}

    decimals = {k: exact(v) for k, v in values.items()}
    vals = list(decimals.values())

    mean_val = sum(vals) / len(vals)

    deviations = {}
    max_dev = 0.0
    for name, val in decimals.items():
        dev = percentage_deviation(val, mean_val)
        deviations[name] = dev
        max_dev = max(max_dev, dev)

    passed = max_dev <= tolerance_pct

    details = []
    for name, val in decimals.items():
        details.append({
            "source": name,
            "value": float(val),
            "deviation_pct": deviations[name],
        })

    return {
        "passed": passed,
        "field": field_name,
        "unit": unit,
        "mean": float(mean_val),
        "max_deviation_pct": max_dev,
        "tolerance_pct": tolerance_pct,
        "num_sources": len(values),
        "details": details,
    }


def benford_law_check(
    values: List[Numeric],
    confidence: float = 0.95,
) -> Dict:
    """本福特定律（Benford's Law）数据真实性检验

    真实世界的数据（非人为编造）的首位数字分布遵循本福特定律：
      1: 30.1%, 2: 17.6%, 3: 12.5%, 4: 9.7%, 5: 7.9%,
      6: 6.7%, 7: 5.8%, 8: 5.1%, 9: 4.6%

    可用于检测数据是否被人为篡改。

    Args:
        values: 数值列表
        confidence: 置信度（0.95 或 0.99）

    Returns:
        检验结果字典，包含：
          - passed: 是否通过（未显著偏离）
          - chi_square: 卡方值
          - critical_value: 临界值
          - distribution: 实际首位数字分布
          - expected: 期望分布（本福特定律）
    """
    # 本福特定律首位数字期望概率
    benford_probs = {d: math.log10(1 + 1 / d) for d in range(1, 10)}

    # 提取首位数字
    first_digits = []
    for v in values:
        s = str(abs(float(exact(v))))
        for c in s:
            if c.isdigit() and c != '0':
                first_digits.append(int(c))
                break

    n = len(first_digits)
    if n < 30:
        return {"passed": False, "error": f"样本量不足（{n} < 30），无法进行本福特定律检验"}

    # 统计实际分布
    actual = {d: 0 for d in range(1, 10)}
    for d in first_digits:
        if d in actual:
            actual[d] += 1

    # 卡方检验
    chi_square = 0.0
    for d in range(1, 10):
        expected = n * benford_probs[d]
        observed = actual[d]
        chi_square += (observed - expected) ** 2 / expected

    # 卡方分布临界值（自由度 8）
    critical_values = {0.95: 15.507, 0.99: 20.090}
    critical_value = critical_values.get(confidence, 15.507)

    passed = chi_square < critical_value

    distribution = []
    for d in range(1, 10):
        distribution.append({
            "digit": d,
            "actual_count": actual[d],
            "actual_pct": actual[d] / n * 100,
            "expected_pct": benford_probs[d] * 100,
        })

    return {
        "passed": passed,
        "chi_square": chi_square,
        "critical_value": critical_value,
        "confidence": confidence,
        "sample_size": n,
        "distribution": distribution,
        "expected": {str(d): benford_probs[d] * 100 for d in range(1, 10)},
    }
