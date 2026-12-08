# -*- coding: utf-8 -*-
"""农历时间校准系统 — 公历/农历互转 + 二十四节气 + 节日文化属性

设计:
  - 查表法 (1900-2100): 编码数据表驱动公历↔农历转换，零外部依赖
  - 天文计算法: 太阳黄经公式计算二十四节气，支持任意年份(±4000年)
  - 节日数据库: 农历/公历节日 + 24节气 + 传统节日文化属性
  - JDN 嵌入: 与 Chronology 的儒略日体系无缝对接

数据来源:
  - 查表数据: 经典农历编码(来自 lunardate/zhdate 等同源数据集)
  - 节气计算: 基于日心黄经的简化天文公式 (Jean Meeus 天文算法)
"""

import math
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L4_1_models.cognitive.temporal._types import LunarDate, SolarTerm
from common.L4_1_models.cognitive.temporal._utils import (
    SOLAR_TERM_NAMES,
    SOLAR_TERM_NUM,
    SOLAR_TERMS_FESTIVALS,
    SOLAR_FESTIVALS,
    LUNAR_FESTIVALS,
    LUNAR_YEAR_BASE,
    LUNAR_MONTH_NAMES,
    LUNAR_YEAR_INFO,
    TIANGAN,
    DIZHI,
    SHENGXIAO,
    _get_solar_term_jd,
    _lunar_leap_month,
    _lunar_month_days,
    _lunar_year_days,
    gregorian_to_lunar,
    lunar_to_gregorian,
)
import logging
_logger = logging.getLogger(__name__)


class LunarCalendar(BaseModule):
    """农历时间校准系统 — 与 Chronology (JDN) 无缝对接"""

    def __init__(self):
        self._cache: Dict[str, Any] = {}

    def solar_to_lunar(self, year: int, month: int, day: int) -> LunarDate:
        return gregorian_to_lunar(year, month, day)

    def lunar_to_solar(self, year: int, month: int, day: int,
                        is_leap: bool = False) -> Tuple[int, int, int]:
        return lunar_to_gregorian(year, month, day, is_leap)

    def get_solar_terms(self, year: int) -> Dict[str, Tuple[int, int, int]]:
        result = {}
        for i, name in enumerate(SOLAR_TERM_NAMES):
            jd = _get_solar_term_jd(year, i)
            ref = date(2000, 1, 1)
            delta_days = int(jd - 2451545.0)
            d = ref + timedelta(days=delta_days)
            result[name] = (d.year, d.month, d.day)
        return result

    def get_solar_term_on(self, year: int, month: int, day: int) -> Optional[str]:
        terms = self.get_solar_terms(year)
        for name, (ty, tm, td) in terms.items():
            if ty == year and tm == month and td == day:
                return name
        terms_prev = self.get_solar_terms(year - 1)
        for name, (ty, tm, td) in terms_prev.items():
            if ty == year and tm == month and td == day:
                return name
        return None

    def get_solar_term_by_name(self, year: int, name: str) -> Optional[Tuple[int, int, int]]:
        terms = self.get_solar_terms(year)
        return terms.get(name)

    def get_festivals(self, year: int, month: int, day: int) -> List[Dict[str, str]]:
        results = []

        for (sm, sd), info in SOLAR_FESTIVALS.items():
            if sm == month and sd == day:
                results.append(dict(info))

        solar_term = self.get_solar_term_on(year, month, day)
        if solar_term and solar_term in SOLAR_TERMS_FESTIVALS:
            results.append(dict(SOLAR_TERMS_FESTIVALS[solar_term]))

        try:
            ld = self.solar_to_lunar(year, month, day)
            for (lm, lday), info in LUNAR_FESTIVALS.items():
                if ld.month == lm and ld.day == lday:
                    results.append(dict(info))
        except ValueError as e:
            _logger.warning("get_festivals 执行失败: %s", e)

        return results

    def get_lunar_info(self, year: int, month: int, day: int) -> Dict[str, Any]:
        try:
            ld = self.solar_to_lunar(year, month, day)
        except ValueError as e:
            _logger.warning("get_lunar_info 执行失败: %s", e)
            return {"error": "日期超出支持范围"}

        festivals = self.get_festivals(year, month, day)
        solar_term = self.get_solar_term_on(year, month, day)

        moon_phase = self._estimate_moon_phase(year, month, day)

        return {
            "gregorian": f"{year}-{month:02d}-{day:02d}",
            "lunar": ld.to_dict(),
            "solar_term": solar_term,
            "festivals": [f["name"] for f in festivals],
            "festival_details": festivals,
            "moon_phase": moon_phase,
            "is_leap_month": ld.is_leap,
            "lunar_display": str(ld),
        }

    def _estimate_moon_phase(self, year: int, month: int, day: int) -> str:
        n = math.floor(12.3685 * (year + (month - 1) / 12.0 - 2000))
        ref = date(2000, 1, 6)
        target = date(year, month, day)
        age = ((target - ref).days - n) % 29.53058867

        if age < 1:
            return "新月 🌑"
        elif age < 7:
            return "上弦月 🌒"
        elif age < 8:
            return "上弦 🌓"
        elif age < 14:
            return "盈凸月 🌔"
        elif age < 16:
            return "满月 🌕"
        elif age < 22:
            return "亏凸月 🌖"
        elif age < 23:
            return "下弦 🌗"
        elif age < 29:
            return "下弦月 🌘"
        else:
            return "新月 🌑"

    def year_has_leap_month(self, year: int) -> bool:
        try:
            import lunardate
            return lunardate.LunarDate.leapMonth(year) > 0
        except (ImportError, ValueError, AttributeError) as e:
            _logger.debug("year_has_leap_month 执行失败: %s", e)
        try:
            return _lunar_leap_month(year) > 0
        except ValueError as e:
            _logger.warning("year_has_leap_month 执行失败: %s", e)
            return False

    def get_leap_month(self, year: int) -> Optional[int]:
        try:
            import lunardate
            lm = lunardate.LunarDate.leapMonth(year)
            return lm if lm > 0 else None
        except (ImportError, ValueError, AttributeError) as e:
            _logger.debug("get_leap_month 执行失败: %s", e)
        try:
            lm = _lunar_leap_month(year)
            return lm if lm > 0 else None
        except ValueError as e:
            _logger.warning("get_leap_month 执行失败: %s", e)
            return None

    def get_year_lunar_info(self, year: int) -> Dict[str, Any]:
        try:
            leap = self.get_leap_month(year)
            year_days = _lunar_year_days(year)
        except ValueError as e:
            _logger.warning("get_year_lunar_info 执行失败: %s", e)
            return {"error": "超出支持范围"}

        tg_idx = (year - 4) % 10
        dz_idx = (year - 4) % 12
        months = []
        for m in range(1, 13):
            days = _lunar_month_days(year, m, False)
            months.append({"month": m, "name": LUNAR_MONTH_NAMES[m], "days": days})
            if leap == m:
                d_leap = _lunar_month_days(year, m, True)
                months.append({
                    "month": m, "is_leap": True,
                    "name": f"闰{LUNAR_MONTH_NAMES[m]}", "days": d_leap,
                })

        return {
            "year": year, "tg": TIANGAN[tg_idx], "dz": DIZHI[dz_idx],
            "sx": SHENGXIAO[dz_idx], "ganzhi": f"{TIANGAN[tg_idx]}{DIZHI[dz_idx]}",
            "leap_month": leap, "year_days": year_days,
            "months": months,
        }

    def solar_terms_for_range(self, start_year: int, end_year: int,
                               term_name: str = "") -> List[Dict[str, Any]]:
        results = []
        for y in range(start_year, end_year + 1):
            terms = self.get_solar_terms(y)
            for name, (ty, tm, td) in terms.items():
                if term_name and name != term_name:
                    continue
                results.append({
                    "year": ty, "month": tm, "day": td, "name": name,
                })
        return results

    def is_valid_lunar_range(self, year: int) -> bool:
        try:
            import lunardate
            lunardate.LunarDate.leapMonth(year)
            return True
        except (Exception,) as e:
            _logger.warning("is_valid_lunar_range 执行失败: %s", e)
        return LUNAR_YEAR_BASE <= year <= LUNAR_YEAR_BASE + len(LUNAR_YEAR_INFO) - 1

    def get_stats(self) -> Dict[str, Any]:
        return {
            "table_start": LUNAR_YEAR_BASE,
            "table_end": LUNAR_YEAR_BASE + len(LUNAR_YEAR_INFO) - 1,
            "solar_terms_count": SOLAR_TERM_NUM,
            "lunar_festivals_count": len(LUNAR_FESTIVALS),
            "solar_festivals_count": len(SOLAR_FESTIVALS),
            "algorithm": "查表法(A) + 天文计算法(B)",
        }
