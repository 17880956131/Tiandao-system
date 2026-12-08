# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class CalendarEra(Enum):
    GREGORIAN = "gregorian"
    HUANGDI = "huangdi"
    GANZHI = "ganzhi"
    JAPANESE = "japanese"
    ISLAMIC = "islamic"
    JULIAN_DAY = "julian_day"


class SolarTerm(Enum):
    LI_CHUN = "立春"
    YU_SHUI = "雨水"
    JING_ZHE = "惊蛰"
    CHUN_FEN = "春分"
    QING_MING = "清明"
    GU_YU = "谷雨"
    LI_XIA = "立夏"
    XIAO_MAN = "小满"
    MANG_ZHONG = "芒种"
    XIA_ZHI = "夏至"
    XIAO_SHU = "小暑"
    DA_SHU = "大暑"
    LI_QIU = "立秋"
    CHU_SHU = "处暑"
    BAI_LU = "白露"
    QIU_FEN = "秋分"
    HAN_LU = "寒露"
    SHUANG_JIANG = "霜降"
    LI_DONG = "立冬"
    XIAO_XUE = "小雪"
    DA_XUE = "大雪"
    DONG_ZHI = "冬至"
    XIAO_HAN = "小寒"
    DA_HAN = "大寒"


@dataclass
class CalendarDate:
    era: str
    year: int
    month: int = 1
    day: int = 1
    jdn: int = 0
    display: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LunarDate:
    year: int
    month: int
    day: int
    is_leap_month: bool = False
    cyclical_year: str = ""
    zodiac: str = ""
    solar_term: Optional[SolarTerm] = None
    festival: Optional[str] = None

    def __str__(self) -> str:
        return self.short()

    def short(self) -> str:
        return f"{self.cyclical_year}{self.zodiac}年{'闰' if self.is_leap_month else ''}{self.month}月{self.day}日"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "year": self.year, "month": self.month, "day": self.day,
            "is_leap_month": self.is_leap_month,
            "cyclical_year": self.cyclical_year, "zodiac": self.zodiac,
            "solar_term": self.solar_term.value if self.solar_term else None,
            "festival": self.festival,
        }
