# -*- coding: utf-8 -*-
"""时间纪年坐标 — 统一连续时间基准 (JDN 内部 + 多纪年外部适配)

核心设计:
  内部存储: 儒略日 (Julian Day Number) — 连续整数, 公元前4713年1月1日=0
  外部接口: 西元 (公历/格里高利历), 自动从数据源对接
  显示适配: JDN → 公历 / 黄帝纪年 / 干支纪年 / 任意自定义纪年

纪年体系:
  gregorian   — 公历 (y,m,d), 含闰年处理
  huangdi     — 黄帝纪年 (公元前2697年起算), 单一递增整数
  ganzhi      — 干支纪年 (天干+地支, 60年循环)
  japanese    — 日本年号 (明治/大正/昭和/平成/令和)
  islamic     — 伊斯兰历 (希吉来历, 约算法)

使用:
  from common.L4_1_models.cognitive.temporal.chronology import Chronology
  c = Chronology()
  jdn = c.to_jdn(2024, 6, 2)                    # 公历 → JDN
  print(c.to_gregorian(jdn))                     # → (2024, 6, 2)
  print(c.to_huangdi(jdn))                       # → 4721
  print(c.to_ganzhi(jdn))                        # → "甲辰"
  print(c.to_display(jdn, era="huangdi"))        # → "黄帝4721年"
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List, Optional, Tuple

from common.L4_1_models.cognitive.temporal.lunar_calendar import LunarCalendar
from ._types import CalendarEra, CalendarDate

logger = get_logger("chronology")


TIANGAN = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
DIZHI   = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]
SHENGXIAO = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"]

HUANGDI_EPOCH = -2697
HUANGDI_OFFSET = 2697

ISLAMIC_EPOCH_JDN = 1948439.5

JAPANESE_ERAS = [
    ("令和", 2019, 5, 1),
    ("平成", 1989, 1, 8),
    ("昭和", 1926, 12, 25),
    ("大正", 1912, 7, 30),
    ("明治", 1868, 1, 25),
]

_GREGORIAN_CYCLE_DAYS = 146097
_GREGORIAN_CYCLE_YEARS = 400


def _is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _days_in_month(year: int, month: int) -> int:
    if month in (4, 6, 9, 11):
        return 30
    if month == 2:
        return 29 if _is_leap(year) else 28
    return 31


def gregorian_to_jdn(y: int, m: int, d: int) -> int:
    """公历日期 → 儒略日编号"""
    try:
        from datetime import date
        ref = date(1858, 11, 17)
        return (date(y, m, d) - ref).days + 2400001
    except (ValueError, OverflowError) as e:
        logger.warning("gregorian_to_jdn 执行失败: %s", e)
    a = (14 - m) // 12
    y2 = y + 4800 - a
    m2 = m + 12 * a - 3
    return d + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 - y2 // 100 + y2 // 400 - 32045


def jdn_to_gregorian(j: int) -> Tuple[int, int, int]:
    """儒略日编号 → 公历 (年, 月, 日)"""
    try:
        from datetime import date, timedelta
        ref = date(1858, 11, 17)
        result = ref + timedelta(days=int(j - 2400001))
        return result.year, result.month, result.day
    except (ValueError, OverflowError) as e:
        logger.warning("jdn_to_gregorian 执行失败: %s", e)
    f = j + 1401 + (((4 * j + 274277) // 146097) * 3) // 4 - 38
    e = 4 * f + 3
    g = (e % 1461) // 4
    h = 5 * g + 2
    D = (h % 153) // 5 + 1
    M = ((h // 153 + 2) % 12) + 1
    Y = e // 1461 - 4716 + (12 + 2 - M) // 12
    return Y, M, D


def jdn_to_ganzhi_index(j: int) -> int:
    """JDN → 干支序号 (0-59), 基于公历年份"""
    y, _, _ = jdn_to_gregorian(j)
    return ((y - 4) % 60 + 60) % 60


def ganzhi_name(index: int) -> str:
    return TIANGAN[index % 10] + DIZHI[index % 12]


class Chronology(BaseModule):
    """统一纪年引擎 — JDN 内部 + 多纪年转换 + 时间范围计算

    用法:
        c = Chronology()
        jdn = c.to_jdn(2024, 6, 2)
        c.to_gregorian(jdn)   # (2024, 6, 2)
        c.to_huangdi(jdn)     # 4721
        c.to_ganzhi(jdn)      # "甲辰"
        c.format(jdn, "huangdi")  # "黄帝4721年"

        c.parse_range("18世纪")  # (1700-01-01 JDN, 1799-12-31 JDN)
    """

    def __init__(self, default_era: str = "gregorian"):
        self._default_era = default_era
        self._era_handlers: Dict[str, Any] = {}
        self._lunar_calendar = None
        self._register_builtins()

    def _get_lunar(self):
        if self._lunar_calendar is None:
            self._lunar_calendar = LunarCalendar()
        return self._lunar_calendar

    @property
    def lunar(self):
        return self._get_lunar()

    def _register_builtins(self) -> None:
        self._era_handlers = {
            "gregorian": {
                "to_jdn": lambda y, m, d: gregorian_to_jdn(y, m, d),
                "from_jdn": lambda j: jdn_to_gregorian(j),
                "display": lambda j: self._gregorian_display(j),
            },
            "huangdi": {
                "to_jdn": lambda y, m=1, d=1: gregorian_to_jdn(y - HUANGDI_OFFSET, m, d),
                "from_jdn": lambda j: self._huangdi_from_jdn(j),
                "display": lambda j: self._huangdi_display(j),
            },
            "ganzhi": {
                "to_jdn": lambda y, m=1, d=1: None,
                "from_jdn": lambda j: self._ganzhi_from_jdn(j),
                "display": lambda j: self._ganzhi_display(j),
            },
            "islamic": {
                "to_jdn": lambda y, m=1, d=1: int(
                    ISLAMIC_EPOCH_JDN + (y - 1) * 354.36667 + (m - 1) * 29.5 + d - 1),
                "from_jdn": lambda j: self._islamic_from_jdn(j),
                "display": lambda j: self._islamic_display(j),
            },
            "japanese": {
                "to_jdn": lambda y, m, d: gregorian_to_jdn(y, m, d),
                "from_jdn": lambda j: self._japanese_from_jdn(j),
                "display": lambda j: self._japanese_display(j),
            },
        }

    def register_era(self, name: str,
                      to_jdn_fn, from_jdn_fn, display_fn=None) -> None:
        self._era_handlers[name] = {
            "to_jdn": to_jdn_fn,
            "from_jdn": from_jdn_fn,
            "display": display_fn or self._default_display,
        }

    def to_jdn(self, year: int, month: int = 1, day: int = 1,
                era: str = "gregorian") -> int:
        handler = self._era_handlers.get(era)
        if handler is None:
            raise ValueError(f"未知纪年体系: {era}")
        fn = handler["to_jdn"]
        return int(fn(year, month, day))

    def from_jdn(self, jdn: int, era: str = "gregorian") -> CalendarDate:
        handler = self._era_handlers.get(era)
        if handler is None:
            raise ValueError(f"未知纪年体系: {era}")
        result = handler["from_jdn"](jdn)
        if era == "huangdi":
            return CalendarDate(era=era, year=result, month=1, day=1,
                                jdn=jdn, display=handler.get("display", lambda _: "")(jdn))
        elif era == "ganzhi":
            gz_idx, gz_str = result
            return CalendarDate(era=era, year=0, month=1, day=1, jdn=jdn,
                                display=gz_str,
                                extra={"cycle_index": gz_idx, "tiangan": gz_str[0], "dizhi": gz_str[1]})
        elif era in ("japanese", "islamic"):
            display = handler.get("display", lambda _: "")(jdn)
            parts = result
            return CalendarDate(era=era, year=parts[0] if parts else 0,
                                month=parts[1] if len(parts) > 1 else 1,
                                day=parts[2] if len(parts) > 2 else 1,
                                jdn=jdn, display=display)
        if isinstance(result, tuple) and len(result) >= 3:
            y, m, d = result[0], result[1], result[2]
            return CalendarDate(era=era, year=y, month=m, day=d,
                                jdn=jdn, display=handler.get("display", lambda _: "")(jdn))
        return CalendarDate(era=era, year=0, jdn=jdn)

    def to_gregorian(self, jdn: int) -> Tuple[int, int, int]:
        return jdn_to_gregorian(jdn)

    def to_huangdi(self, jdn: int) -> int:
        g_year, _, _ = jdn_to_gregorian(jdn)
        return g_year + HUANGDI_OFFSET

    def to_ganzhi(self, jdn: int) -> str:
        return ganzhi_name(jdn_to_ganzhi_index(jdn))

    def to_ganzhi_full(self, jdn: int) -> Tuple[int, str, str]:
        idx = jdn_to_ganzhi_index(jdn)
        gz_str = ganzhi_name(idx)
        shengxiao = SHENGXIAO[idx % 12]
        return idx, gz_str, shengxiao

    def format(self, jdn: int, era: str = "", template: str = "") -> str:
        era = era or self._default_era
        handler = self._era_handlers.get(era)
        if handler and handler.get("display"):
            return handler["display"](jdn)
        return self._default_display(jdn)

    def to_display(self, jdn: int, era: str = "gregorian") -> str:
        if era == "huangdi":
            hd = self.to_huangdi(jdn)
            gz = self.to_ganzhi(jdn)
            return f"黄帝{hd}年（{gz}）"
        if era == "ganzhi":
            _, gz, sx = self.to_ganzhi_full(jdn)
            return f"{gz}年（{sx}）"
        if era == "gregorian":
            y, m, d = self.to_gregorian(jdn)
            return f"{y}年{m}月{d}日"
        return self.format(jdn, era)

    def parse_range(self, spec: str) -> Tuple[int, int]:
        """解析时代范围描述 → (start_jdn, end_jdn)"""
        import re

        chinese_century = re.match(r'(\d+)世纪', spec)
        if chinese_century:
            c = int(chinese_century.group(1))
            start_year = (c - 1) * 100 + 1
            end_year = c * 100
            return (self.to_jdn(start_year, 1, 1),
                    self.to_jdn(end_year, 12, 31))

        western_century = re.match(
            r'(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+century', spec, re.IGNORECASE)
        if western_century:
            c = int(western_century.group(1))
            start_year = (c - 1) * 100 + 1
            end_year = c * 100
            return (self.to_jdn(start_year, 1, 1),
                    self.to_jdn(end_year, 12, 31))

        chinese_dynasty = self._parse_chinese_dynasty(spec)
        if chinese_dynasty is not None:
            return chinese_dynasty

        year_range = re.match(r'(\d+)\s*[-~到至]\s*(\d+)', spec)
        if year_range:
            y1 = int(year_range.group(1))
            y2 = int(year_range.group(2))
            return (self.to_jdn(y1, 1, 1), self.to_jdn(y2, 12, 31))

        single_year = re.match(r'^(\d{1,4})$', spec.strip())
        if single_year:
            y = int(single_year.group(1))
            return (self.to_jdn(y, 1, 1), self.to_jdn(y, 12, 31))

        logger.debug("无法解析时代范围: %s", spec)
        today_jdn = self.today_jdn()
        return (today_jdn, today_jdn)

    def today_jdn(self) -> int:
        import time
        t = time.localtime()
        return gregorian_to_jdn(t.tm_year, t.tm_mon, t.tm_mday)

    def _parse_chinese_dynasty(self, spec: str) -> Optional[Tuple[int, int]]:
        dynasties = {
            ("秦", "秦朝", "qin"): (-221, -206),
            ("汉", "汉朝", "西汉", "东汉", "han"): (-202, 220),
            ("唐", "唐朝", "tang"): (618, 907),
            ("宋", "宋朝", "北宋", "南宋", "song"): (960, 1279),
            ("元", "元朝", "yuan"): (1271, 1368),
            ("明", "明朝", "ming"): (1368, 1644),
            ("清", "清朝", "qing"): (1644, 1912),
            ("三国",): (220, 280),
            ("南北朝",): (420, 589),
            ("五代十国", "五代"): (907, 960),
        }
        spec_lower = spec.strip().lower()
        for names, (start, end) in dynasties.items():
            for name in names:
                if name.lower() in spec_lower:
                    return (self.to_jdn(start, 1, 1), self.to_jdn(end, 12, 31))
        return None

    def jdn_range_for_year(self, year: int) -> Tuple[int, int]:
        return (self.to_jdn(year, 1, 1), self.to_jdn(year, 12, 31))

    def years_between(self, jdn1: int, jdn2: int) -> float:
        return abs(jdn1 - jdn2) / 365.2425

    def _huangdi_from_jdn(self, jdn: int) -> int:
        return self.to_huangdi(jdn)

    def _huangdi_display(self, jdn: int) -> str:
        hd = self.to_huangdi(jdn)
        gz = self.to_ganzhi(jdn)
        return f"黄帝{hd}年（{gz}）"

    def _ganzhi_from_jdn(self, jdn: int) -> Tuple[int, str]:
        idx = jdn_to_ganzhi_index(jdn)
        return idx, ganzhi_name(idx)

    def _ganzhi_display(self, jdn: int) -> str:
        _, gz, sx = self.to_ganzhi_full(jdn)
        return f"{gz}年（{sx}）"

    def _gregorian_display(self, jdn: int) -> str:
        y, m, d = jdn_to_gregorian(jdn)
        return f"{y}年{m}月{d}日"

    def _islamic_from_jdn(self, jdn: int) -> Tuple[int, int, int]:
        delta = jdn - int(ISLAMIC_EPOCH_JDN)
        y = int((delta) / 354.36667) + 1
        r = delta - int((y - 1) * 354.36667)
        m = int(r / 29.5) + 1
        d = int(r - (m - 1) * 29.5) + 1
        m = max(1, min(12, m))
        return y, m, d

    def _islamic_display(self, jdn: int) -> str:
        y, m, d = self._islamic_from_jdn(jdn)
        return f"伊斯兰历{y}年{m}月{d}日"

    def _japanese_from_jdn(self, jdn: int) -> Tuple[str, int, int, int]:
        y, m, d = jdn_to_gregorian(jdn)
        for era_name, era_y, era_m, era_d in JAPANESE_ERAS:
            if y > era_y or (y == era_y and m >= era_m and d >= era_d):
                era_offset = y - era_y + 1
                return era_name, era_offset, m, d
        return ("西暦", y, m, d)

    def _japanese_display(self, jdn: int) -> str:
        era, ey, m, d = self._japanese_from_jdn(jdn)
        if era == "西暦":
            return f"西暦{ey}年{m}月{d}日"
        return f"{era}{ey}年{m}月{d}日"

    def _default_display(self, jdn: int) -> str:
        return self._gregorian_display(jdn)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "available_eras": list(self._era_handlers.keys()),
            "default_era": self._default_era,
            "today_jdn": self.today_jdn(),
            "huangdi_offset": HUANGDI_OFFSET,
            "today_gregorian": jdn_to_gregorian(self.today_jdn()),
            "today_huangdi": self.to_huangdi(self.today_jdn()),
            "today_ganzhi": self.to_ganzhi(self.today_jdn()),
        }

    def to_lunar(self, jdn: int) -> Dict[str, Any]:
        y, m, d = jdn_to_gregorian(jdn)
        return self.lunar.get_lunar_info(y, m, d)

    def to_lunar_str(self, jdn: int) -> str:
        y, m, d = jdn_to_gregorian(jdn)
        ld = self.lunar.solar_to_lunar(y, m, d)
        return str(ld)

    def get_solar_terms(self, jdn: int) -> Optional[str]:
        y, m, d = jdn_to_gregorian(jdn)
        return self.lunar.get_solar_term_on(y, m, d)

    def get_festivals(self, jdn: int) -> List[Dict[str, str]]:
        y, m, d = jdn_to_gregorian(jdn)
        return self.lunar.get_festivals(y, m, d)

    def solar_terms_in_year(self, year: int) -> Dict[str, Tuple[int, int, int]]:
        return self.lunar.get_solar_terms(year)


def demo_chronology():
    print("=" * 60)
    print("  📅 天道系统 - 时间纪年坐标演示")
    print("=" * 60)

    c = Chronology()

    today_jdn = c.today_jdn()
    print(f"\n📆 今日 (JDN={today_jdn}):")
    print(f"  公历: {c.to_gregorian(today_jdn)}")
    print(f"  黄帝纪年: {c.to_huangdi(today_jdn)}")
    print(f"  干支: {c.to_ganzhi(today_jdn)}")
    print(f"  显示: {c.to_display(today_jdn, 'huangdi')}")

    test_dates = [
        (1750, 1, 15, "启蒙时代"), (1850, 6, 1, "工业革命"),
        (1950, 10, 1, "现代"), (-200, 3, 1, "秦朝"),
        (750, 5, 20, "唐朝"),
    ]

    print("\n📜 历史日期转换:")
    print(f"{'公历':^18} {'JDN':^8} {'黄帝':^10} {'干支':^8} {'生肖':^4} {'标签'}")
    print("-" * 70)
    for y, m, d, label in test_dates:
        jdn = c.to_jdn(y, m, d)
        hd = c.to_huangdi(jdn)
        _, gz, sx = c.to_ganzhi_full(jdn)
        print(f"{y:>6}-{m:0>2}-{d:0>2}  {jdn:>8}  {hd:>8}  {gz:^8} {sx:^4}  {label}")

    print("\n📏 时代范围解析:")
    specs = ["18世纪", "唐朝", "清", "1850~1900"]
    for spec in specs:
        try:
            s, e = c.parse_range(spec)
            sy = c.to_gregorian(s)
            ey = c.to_gregorian(e)
            print(f"  '{spec}' → JDN {s}~{e} ({sy[0]}-{sy[1]:0>2}-{sy[2]:0>2} ~ {ey[0]}-{ey[1]:0>2}-{ey[2]:0>2})")
        except Exception as exc:
            print(f"  '{spec}' → 解析失败: {exc}")

    print(f"\n📊 统计: {c.get_stats()}")

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_chronology()
