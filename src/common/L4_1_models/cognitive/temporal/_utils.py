# -*- coding: utf-8 -*-
"""农历时间工具函数与数据表"""

import logging
from common.L1_0_definitions.brand import get_logger
import math
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from common.L4_1_models.cognitive.temporal._types import LunarDate, SolarTerm


logger = get_logger("lunar")


SOLAR_TERM_NAMES = [s.value for s in SolarTerm]
SOLAR_TERM_NUM = len(SOLAR_TERM_NAMES)

SOLAR_TERM_ANGLES = [i * 15 for i in range(SOLAR_TERM_NUM)]

LUNAR_MONTH_NAMES = [
    "", "正月", "二月", "三月", "四月", "五月", "六月",
    "七月", "八月", "九月", "十月", "十一月", "十二月",
]

LUNAR_DAY_NAMES = [
    "", "初一", "初二", "初三", "初四", "初五", "初六", "初七", "初八", "初九", "初十",
    "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十",
    "廿一", "廿二", "廿三", "廿四", "廿五", "廿六", "廿七", "廿八", "廿九", "三十",
]

LUNAR_DAYS_IN_MONTH = 30

TIANGAN = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
DIZHI = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]
SHENGXIAO = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"]

SOLAR_TERMS_FESTIVALS = {
    "立春": {"name": "立春", "type": "节气", "descr": "春季开始，万物复苏"},
    "清明": {"name": "清明节", "type": "节日+节气", "descr": "祭祖扫墓，踏青"},
    "冬至": {"name": "冬至", "type": "节气", "descr": "一年中白昼最短"},
    "夏至": {"name": "夏至", "type": "节气", "descr": "一年中白昼最长"},
    "春分": {"name": "春分", "type": "节气", "descr": "昼夜平分"},
    "秋分": {"name": "秋分", "type": "节气", "descr": "昼夜平分，丰收"},
}

LUNAR_FESTIVALS = {
    (1, 1):  {"name": "春节", "type": "传统", "descr": "农历新年"},
    (1, 15): {"name": "元宵节", "type": "传统", "descr": "赏灯吃元宵"},
    (2, 2):  {"name": "龙抬头", "type": "民俗", "descr": "春耕开始"},
    (5, 5):  {"name": "端午节", "type": "传统", "descr": "吃粽子赛龙舟"},
    (7, 7):  {"name": "七夕", "type": "传统", "descr": "牛郎织女"},
    (7, 15): {"name": "中元节", "type": "民俗", "descr": "鬼节"},
    (8, 15): {"name": "中秋节", "type": "传统", "descr": "吃月饼赏月"},
    (9, 9):  {"name": "重阳节", "type": "传统", "descr": "登高敬老"},
    (12, 8): {"name": "腊八节", "type": "民俗", "descr": "喝腊八粥"},
    (12, 30): {"name": "除夕", "type": "传统", "descr": "辞旧迎新"},
    (12, 29): {"name": "除夕", "type": "传统", "descr": "辞旧迎新（小进年）"},
}

SOLAR_FESTIVALS = {
    (1, 1):   {"name": "元旦", "type": "公历", "descr": "公历新年"},
    (2, 14):  {"name": "情人节", "type": "西方", "descr": "Valentine's Day"},
    (3, 8):   {"name": "妇女节", "type": "国际", "descr": "国际妇女节"},
    (5, 1):   {"name": "劳动节", "type": "国际", "descr": "国际劳动节"},
    (6, 1):   {"name": "儿童节", "type": "国际", "descr": "国际儿童节"},
    (10, 1):  {"name": "国庆节", "type": "公历", "descr": "国庆日"},
    (12, 25): {"name": "圣诞节", "type": "西方", "descr": "Christmas"},
}

LUNAR_YEAR_INFO = [
    0x04bd8, 0x04ae0, 0x0a570, 0x054d5, 0x0d260, 0x0d950, 0x16554, 0x056a0,
    0x09ad0, 0x055d2, 0x04ae0, 0x0a5b6, 0x0a4d0, 0x0d250, 0x1d255, 0x0b540,
    0x0d6a0, 0x0ada2, 0x095b0, 0x14977, 0x04970, 0x0a4b0, 0x0b4b5, 0x06a50,
    0x06d40, 0x1ab54, 0x02b60, 0x09570, 0x052f2, 0x04970, 0x06566, 0x0d4a0,
    0x0ea50, 0x16a95, 0x05ad0, 0x02b60, 0x186e3, 0x092e0, 0x1c8d7, 0x0c950,
    0x0d4a0, 0x1d8a6, 0x0b550, 0x056a0, 0x1a5b4, 0x025d0, 0x092d0, 0x0d2b2,
    0x0a950, 0x0b557, 0x06ca0, 0x0b550, 0x15355, 0x04da0, 0x0a5b0, 0x14573,
    0x052b0, 0x0a9a8, 0x0e950, 0x06aa0, 0x0aea6, 0x0ab50, 0x04b60, 0x0aae4,
    0x0a570, 0x05260, 0x0f263, 0x0d950, 0x05b57, 0x056a0, 0x096d0, 0x04dd5,
    0x04ad0, 0x0a4d0, 0x0d4d4, 0x0d250, 0x0d558, 0x0b540, 0x0b6a0, 0x195a6,
    0x095b0, 0x049b0, 0x0a974, 0x0a4b0, 0x0b27a, 0x06a50, 0x06d40, 0x0af46,
    0x0ab60, 0x09570, 0x04af5, 0x04970, 0x064b0, 0x074a3, 0x0ea50, 0x06b58,
    0x05ac0, 0x0ab60, 0x096d5, 0x092e0, 0x0c960, 0x0d954, 0x0d4a0, 0x0da50,
    0x07552, 0x056a0, 0x0abb7, 0x025d0, 0x092d0, 0x0cab5, 0x0a950, 0x0b4a0,
    0x0baa4, 0x0ad50, 0x055d9, 0x04ba0, 0x0a5b0, 0x15176, 0x052b0, 0x0a930,
    0x07954, 0x06aa0, 0x0ad50, 0x05b52, 0x04b60, 0x0a6e6, 0x0a4e0, 0x0d260,
    0x0ea65, 0x0d530, 0x05aa0, 0x076a3, 0x096d0, 0x04afb, 0x04ad0, 0x0a4d0,
    0x1d0b6, 0x0d250, 0x0d520, 0x0dd45, 0x0b5a0, 0x056d0, 0x055b2, 0x049b0,
    0x0a577, 0x0a4b0, 0x0aa50, 0x1b255, 0x06d20, 0x0ada0, 0x14b63, 0x09370,
    0x049f8, 0x04970, 0x064b0, 0x168a6, 0x0ea50, 0x06aa0, 0x1a6c4, 0x0aae0,
    0x092e0, 0x0d2e3, 0x0c960, 0x0d557, 0x0d4a0, 0x0da50, 0x05d55, 0x056a0,
    0x0a6d0, 0x055d4, 0x052d0, 0x0a9b8, 0x0a950, 0x0b4a0, 0x0b6a6, 0x0ad50,
    0x055a0, 0x0aba4, 0x0a5b0, 0x052b0, 0x0b273, 0x06930, 0x07337, 0x06aa0,
    0x0ad50, 0x14b55, 0x04b60, 0x0a570, 0x054e4, 0x0d160, 0x0e968, 0x0d520,
    0x0daa0, 0x16aa6, 0x056d0, 0x04ae0, 0x0a9d4, 0x0a4d0, 0x0d150, 0x0f252,
    0x0d520,
]

LUNAR_YEAR_BASE = 1900


def _get_lunar_year_info(year: int) -> int:
    if year < LUNAR_YEAR_BASE or year > LUNAR_YEAR_BASE + len(LUNAR_YEAR_INFO) - 1:
        raise ValueError(f"仅支持 {LUNAR_YEAR_BASE}-{LUNAR_YEAR_BASE + len(LUNAR_YEAR_INFO) - 1} 年")
    return LUNAR_YEAR_INFO[year - LUNAR_YEAR_BASE]


def _lunar_year_days(year: int) -> int:
    info = _get_lunar_year_info(year)
    total = 0
    for i in range(12):
        total += 29 + ((info >> (4 + i)) & 1)
    leap_month = info & 0xf
    if leap_month:
        total += 29 + ((info >> 16) & 1)
    return total


def _lunar_month_days(year: int, month: int, is_leap: bool = False) -> int:
    info = _get_lunar_year_info(year)
    leap_month = info & 0xf
    if is_leap and month == leap_month:
        return 30 if ((info >> 16) & 1) else 29
    return 29 + ((info >> (4 + month - 1)) & 1)


def _lunar_leap_month(year: int) -> int:
    return _get_lunar_year_info(year) & 0xf


def gregorian_to_lunar(year: int, month: int, day: int) -> LunarDate:
    try:
        import lunardate
        d = lunardate.LunarDate.fromSolarDate(year, month, day)
        lunar_year = d.year
        lunar_month = d.month
        lunar_day = d.day
        is_leap = bool(d.isLeapMonth)
    except (ImportError, ValueError, OverflowError) as e:
        logger.debug("gregorian_to_lunar 执行失败: %s", e)
        return _gregorian_to_lunar_table(year, month, day)

    tg_idx = (lunar_year - 4) % 10
    dz_idx = (lunar_year - 4) % 12
    tg = TIANGAN[tg_idx]
    dz = DIZHI[dz_idx]
    sx = SHENGXIAO[dz_idx]

    mn = LUNAR_MONTH_NAMES[lunar_month] if lunar_month <= 12 else f"第{lunar_month}月"
    dn = LUNAR_DAY_NAMES[lunar_day] if lunar_day <= 30 else str(lunar_day)

    return LunarDate(
        year=lunar_year, month=lunar_month, day=lunar_day,
        is_leap=is_leap,
        year_tg=tg, year_dz=dz, year_sx=sx,
        month_name=mn, day_name=dn,
    )


def _gregorian_to_lunar_table(year: int, month: int, day: int) -> LunarDate:
    base_date = date(LUNAR_YEAR_BASE, 1, 31)
    target_date = date(year, month, day)
    offset = (target_date - base_date).days

    lunar_year = LUNAR_YEAR_BASE
    while lunar_year < 2101 and offset >= 0:
        year_days = _lunar_year_days(lunar_year)
        if offset < year_days:
            break
        offset -= year_days
        lunar_year += 1

    if lunar_year > 2100:
        raise ValueError(f"年份 {year} 超出支持范围")

    leap_month = _lunar_leap_month(lunar_year)
    is_leap = False

    lunar_month = 1
    while lunar_month <= 12 and offset >= 0:
        mdays = _lunar_month_days(lunar_year, lunar_month, False)
        if offset < mdays:
            break
        offset -= mdays
        if lunar_month == leap_month and leap_month > 0:
            mdays_leap = _lunar_month_days(lunar_year, lunar_month, True)
            if offset < mdays_leap:
                is_leap = True
                break
            offset -= mdays_leap
        lunar_month += 1

    lunar_day = offset + 1

    tg_idx = (lunar_year - 4) % 10
    dz_idx = (lunar_year - 4) % 12
    tg = TIANGAN[tg_idx]
    dz = DIZHI[dz_idx]
    sx = SHENGXIAO[dz_idx]

    mn = LUNAR_MONTH_NAMES[lunar_month] if lunar_month <= 12 else f"第{lunar_month}月"
    dn = LUNAR_DAY_NAMES[lunar_day] if lunar_day <= 30 else str(lunar_day)

    return LunarDate(
        year=lunar_year, month=lunar_month, day=lunar_day,
        is_leap=is_leap,
        year_tg=tg, year_dz=dz, year_sx=sx,
        month_name=mn, day_name=dn,
    )


def lunar_to_gregorian(year: int, month: int, day: int, is_leap: bool = False
                        ) -> Tuple[int, int, int]:
    try:
        import lunardate
        d = lunardate.LunarDate(year, month, day, isLeapMonth=is_leap)
        sd = d.toSolarDate()
        return sd.year, sd.month, sd.day
    except (ImportError, ValueError, OverflowError) as e:
        logger.debug("lunar_to_gregorian 执行失败: %s", e)

    base_date = date(LUNAR_YEAR_BASE, 1, 31)
    offset = 0
    for y in range(LUNAR_YEAR_BASE, year):
        offset += _lunar_year_days(y)
    leap_month = _lunar_leap_month(year)
    for m in range(1, month):
        offset += _lunar_month_days(year, m, False)
        if m == leap_month:
            offset += _lunar_month_days(year, m, True)
    if is_leap:
        offset += _lunar_month_days(year, month, False)
    offset += day - 1
    result_date = base_date + timedelta(days=offset)
    return result_date.year, result_date.month, result_date.day


def _get_solar_term_jd(y: int, term_index: int) -> float:
    century = (y - 2000) / 100.0
    angle = term_index * 15.0

    math.radians(angle)
    math.radians(1.0)
    L = 280.4665 + 36000.7698 * century
    perihelion = 102.9373 + 1.7195 * century
    0.016708634 - 0.000042037 * century

    sun_anomaly = L - perihelion
    sun_anomaly_rad = math.radians(sun_anomaly)
    equation_center = (1.914602 - 0.004817 * century - 0.000014 * century * century
                        ) * math.sin(sun_anomaly_rad)
    equation_center += (0.019993 - 0.000101 * century) * math.sin(2 * sun_anomaly_rad)
    equation_center += 0.000289 * math.sin(3 * sun_anomaly_rad)

    true_longitude = L + equation_center

    delta = angle - true_longitude
    delta = (delta + 360) % 360
    if delta > 180:
        delta -= 360

    days_offset = delta / 360.0 * 365.2422

    jd2000 = 2451545.0
    days_from_2000 = century * 36525.0
    jd_season = jd2000 + days_from_2000 - 60 + days_offset

    return jd_season


def demo_lunar():
    import logging
    from common.L4_1_models.cognitive.temporal.lunar_calendar import LunarCalendar

    logging.basicConfig(level=logging.WARNING)

    print("=" * 60)
    print("  🌙 天道系统 - 农历时间校准系统演示")
    print("=" * 60)

    lc = LunarCalendar()

    print("\n📅 公历→农历转换:")
    print("-" * 50)
    test_dates = [
        (2024, 2, 10, "春节"),
        (2024, 9, 17, "中秋节"),
        (2024, 6, 10, "端午节"),
        (2025, 1, 29, "春节"),
        (1997, 7, 1, "香港回归"),
    ]
    for y, m, d, label in test_dates:
        ld = lc.solar_to_lunar(y, m, d)
        festivals = lc.get_festivals(y, m, d)
        f_names = ", ".join(f["name"] for f in festivals)
        print(f"  {y}-{m:02d}-{d:02d} ({label}) → {ld}  [{f_names}]")

    print(f"\n🌿 二十四节气 ({2024}):")
    print("-" * 50)
    terms = lc.get_solar_terms(2024)
    count = 0
    for name, (y, m, d) in terms.items():
        print(f"  {name}: {y}-{m:02d}-{d:02d}", end="  ")
        count += 1
        if count % 4 == 0:
            print()
    if count % 4 != 0:
        print()

    print(f"\n📊 统计: {lc.get_stats()}")

    print("\n🌖 月相估算:")
    for y, m, d in [(2024, 9, 17), (2024, 1, 1), (2024, 7, 15)]:
        phase = lc._estimate_moon_phase(y, m, d)
        print(f"  {y}-{m:02d}-{d:02d}: {phase}")

    print("\n🗓️  2024年农历信息:")
    info = lc.get_year_lunar_info(2024)
    print(f"  干支: {info['ganzhi']} 生肖: {info['sx']} 闰月: {info['leap_month'] or '无'} 全年{info['year_days']}天")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    demo_lunar()
