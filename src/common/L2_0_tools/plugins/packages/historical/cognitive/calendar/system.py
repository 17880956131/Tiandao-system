# -*- coding: utf-8 -*-
"""
日历系统模块

提供时间校准和纪年系统转换功能
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import logging
from typing import Dict, Any, List, Optional
from .types import CalendarSystem


class TimeCalibrationSystem(ToolBase):
    """时间校准管理系统"""

    def __init__(self):
        self.logger = logging.getLogger('TimeCalibrationSystem')
        self.calibration_data: Dict[str, Any] = {}
        self.error_logs: List[Dict[str, Any]] = []
        self.historical_calibrations: Dict[str, Dict[str, Any]] = {}

    def calibrate_time(
        self, year: int, month: int = 1, day: int = 1,
        source_system: CalendarSystem = CalendarSystem.WESTERN,
        target_system: CalendarSystem = CalendarSystem.WESTERN
    ) -> Dict[str, Any]:
        """校准时间"""
        calibration_record = {
            'timestamp': time.time(),
            'source_system': source_system.value,
            'target_system': target_system.value,
            'source_date': {'year': year, 'month': month, 'day': day},
            'target_date': None,
            'error': None
        }

        try:
            if source_system == CalendarSystem.WESTERN:
                if target_system == CalendarSystem.CHINESE_LUNAR:
                    target_date = CalendarConverter.western_to_chinese_lunar(
                        year, month, day)
                    calibration_record['target_date'] = target_date
                else:
                    target_date = CalendarConverter.convert(
                        year, source_system, target_system)
                    calibration_record['target_date'] = target_date

            key = f"{year}-{month}-{day}-{source_system.value}-{target_system.value}"
            self.calibration_data[key] = calibration_record

            return calibration_record
        except Exception as e:
            error_message = str(e)
            calibration_record['error'] = error_message
            self.error_logs.append(calibration_record)
            return calibration_record

    def get_calibration(
        self, year: int, month: int = 1, day: int = 1,
        source_system: CalendarSystem = CalendarSystem.WESTERN,
        target_system: CalendarSystem = CalendarSystem.WESTERN
    ) -> Optional[Dict[str, Any]]:
        """获取时间校准数据"""
        key = f"{year}-{month}-{day}-{source_system.value}-{target_system.value}"
        return self.calibration_data.get(key)

    def add_historical_calibration(
        self, event_id: str, year: int, calibration_data: Dict[str, Any]
    ):
        """添加历史事件的时间校准"""
        self.historical_calibrations[event_id] = {
            'year': year,
            'calibration_data': calibration_data,
            'timestamp': time.time()
        }

    def get_historical_calibration(self, event_id: str) -> Optional[Dict[str, Any]]:
        """获取历史事件的时间校准"""
        return self.historical_calibrations.get(event_id)

    def get_error_logs(self) -> List[Dict[str, Any]]:
        """获取错误日志"""
        return self.error_logs

    def clear_error_logs(self):
        """清除错误日志"""
        self.error_logs = []

    def validate_time(
        self, year: int, month: int = 1, day: int = 1,
        calendar_system: CalendarSystem = CalendarSystem.WESTERN
    ) -> bool:
        """验证时间的有效性"""
        try:
            if calendar_system == CalendarSystem.WESTERN:
                if month < 1 or month > 12:
                    return False
                if day < 1:
                    return False

                days_in_month = [31, 28, 31, 30,
                                 31, 30, 31, 31, 30, 31, 30, 31]
                if month == 2:
                    if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
                        days_in_month[1] = 29
                if day > days_in_month[month - 1]:
                    return False
            return True
        except Exception:
            return False


class CalendarConverter(ToolBase):
    """纪年系统转换类"""

    TIANGAN = ['甲', '乙', '丙', '丁', '戊', '己', '庚', '辛', '壬', '癸']
    DIZHI = ['子', '丑', '寅', '卯', '辰', '巳', '午', '未', '申', '酉', '戌', '亥']
    SHENGXIAO = ['鼠', '牛', '虎', '兔', '龙', '蛇', '马', '羊', '猴', '鸡', '狗', '猪']

    JAPANESE_ERA = {
        '明治': (1868, 1912),
        '大正': (1912, 1926),
        '昭和': (1926, 1989),
        '平成': (1989, 2019),
        '令和': (2019, 2100)
    }

    LUNAR_MONTHS = ['正月', '二月', '三月', '四月', '五月',
                    '六月', '七月', '八月', '九月', '十月', '冬月', '腊月']
    LUNAR_DAYS = ['初一', '初二', '初三', '初四', '初五', '初六', '初七', '初八', '初九', '初十',
                  '十一', '十二', '十三', '十四', '十五', '十六', '十七', '十八', '十九', '二十',
                  '廿一', '廿二', '廿三', '廿四', '廿五', '廿六', '廿七', '廿八', '廿九', '三十']

    @classmethod
    def western_to_chinese(cls, year: int) -> str:
        """西元转中国干支纪年"""
        if year < 1:
            year = abs(year) + 1
            is_bc = True
        else:
            is_bc = False

        tiangan_index = (year - 4) % 10
        dizhi_index = (year - 4) % 12

        ganzhi = cls.TIANGAN[tiangan_index] + cls.DIZHI[dizhi_index]
        shengxiao = cls.SHENGXIAO[dizhi_index]

        if is_bc:
            return f"公元前{year}年 ({ganzhi}年,{shengxiao}年)"
        else:
            return f"公元{year}年 ({ganzhi}年,{shengxiao}年)"

    @classmethod
    def chinese_to_western(cls, ganzhi: str) -> List[int]:
        """中国干支纪年转西元"""
        if len(ganzhi) != 2:
            return []

        tg = ganzhi[0]
        dz = ganzhi[1]

        if tg not in cls.TIANGAN or dz not in cls.DIZHI:
            return []

        tg_index = cls.TIANGAN.index(tg)
        dz_index = cls.DIZHI.index(dz)

        base_year = 4 + (tg_index - dz_index) % 10
        while (base_year - 4) % 12 != dz_index:
            base_year += 10

        years = []
        for i in range(-1000, 3000, 60):
            year = base_year + i
            years.append(year)

        return years

    @classmethod
    def western_to_chinese_lunar(cls, year: int, month: int = 1, day: int = 1) -> Dict[str, Any]:
        """西元转中国农历"""
        tiangan_index = (year - 4) % 10
        dizhi_index = (year - 4) % 12

        return {
            'year': year,
            'tiangan': cls.TIANGAN[tiangan_index],
            'dizhi': cls.DIZHI[dizhi_index],
            'shengxiao': cls.SHENGXIAO[dizhi_index],
            'lunar_month': cls.LUNAR_MONTHS[month - 1] if 1 <= month <= 12 else '',
            'lunar_day': cls.LUNAR_DAYS[day - 1] if 1 <= day <= 30 else ''
        }

    @classmethod
    def convert(
        cls, year: int,
        source_system: CalendarSystem,
        target_system: CalendarSystem
    ) -> Dict[str, Any]:
        """转换纪年系统"""
        if source_system == target_system:
            return {'year': year, 'month': 1, 'day': 1}

        if source_system == CalendarSystem.WESTERN:
            if target_system == CalendarSystem.CHINESE:
                return {
                    'year': year,
                    'chinese_era': cls.western_to_chinese(year)
                }
            elif target_system == CalendarSystem.CHINESE_LUNAR:
                return cls.western_to_chinese_lunar(year)

        return {'year': year, 'error': 'Unsupported conversion'}
