# -*- coding: utf-8 -*-
"""
天道历法模块 - 支持阴历/阳历双轨时间同步
"""

import datetime
from typing import Dict, Any


from common.L3_0_base import BaseModule
class WholeBrainCalendar(BaseModule):
    """天道历法系统"""

    def __init__(self):
        self.base_epoch = datetime.datetime(2000, 1, 1)
        self.lunar_month_names = [
            '初月', '二月', '三月', '四月', '五月', '六月',
            '七月', '八月', '九月', '十月', '冬月', '腊月'
        ]

    def get_current_time(self) -> Dict[str, Any]:
        """获取当前天道时间"""
        now = datetime.datetime.now()
        tiandao_time = now - self.base_epoch

        return {
            'gregorian': now.strftime('%Y-%m-%d %H:%M:%S'),
            'tiandao_seconds': tiandao_time.total_seconds(),
            'tiandao_text': f"天道{tiandao_time.days}天{tiandao_time.seconds // 3600}时{(tiandao_time.seconds % 3600) // 60}分",
            'timestamp': now.timestamp()
        }

    def calculate_system_tick(self) -> int:
        """计算系统节拍"""
        now = datetime.datetime.now()
        tiandao_time = now - self.base_epoch
        return int(tiandao_time.total_seconds())

    def get_system_cycle(self) -> str:
        """获取系统周期"""
        now = datetime.datetime.now()
        hour = now.hour

        if 5 <= hour < 7:
            return '黎明'
        elif 7 <= hour < 9:
            return '早晨'
        elif 9 <= hour < 12:
            return '上午'
        elif 12 <= hour < 14:
            return '正午'
        elif 14 <= hour < 18:
            return '下午'
        elif 18 <= hour < 20:
            return '黄昏'
        elif 20 <= hour < 23:
            return '夜晚'
        else:
            return '深夜'

    def get_day_phase(self) -> str:
        """获取天相"""
        now = datetime.datetime.now()
        hour = now.hour

        if 6 <= hour < 12:
            return '阳升'
        elif 12 <= hour < 18:
            return '阳盛'
        elif 18 <= hour < 24:
            return '阴升'
        else:
            return '阴盛'

    def get_lunar_month_name(self) -> str:
        """获取农历月份名称"""
        month = datetime.datetime.now().month
        return self.lunar_month_names[month - 1]

    def get_full_status(self) -> Dict[str, Any]:
        """获取完整状态"""
        current = self.get_current_time()
        return {
            'time': current,
            'tick': self.calculate_system_tick(),
            'cycle': self.get_system_cycle(),
            'phase': self.get_day_phase(),
            'lunar_month': self.get_lunar_month_name(),
            'epoch': self.base_epoch.strftime('%Y-%m-%d')
        }

    def convert_to_tiandao(self, gregorian_date: datetime.datetime) -> Dict[str, Any]:
        """转换公历到天道历"""
        tiandao_time = gregorian_date - self.base_epoch

        years = tiandao_time.days // 365
        remaining_days = tiandao_time.days % 365
        months = remaining_days // 30
        days = remaining_days % 30

        return {
            'tiandao_year': years + 1,
            'tiandao_month': months + 1,
            'tiandao_day': days + 1,
            'cycle': self._get_cycle_for_date(gregorian_date)
        }

    def _get_cycle_for_date(self, date: datetime.datetime) -> str:
        """获取日期对应的天道周期"""
        day_of_year = date.timetuple().tm_yday

        if 1 <= day_of_year <= 90:
            return '春生'
        elif 91 <= day_of_year <= 180:
            return '夏长'
        elif 181 <= day_of_year <= 270:
            return '秋收'
        elif 271 <= day_of_year <= 366:
            return '冬藏'

        return '未知'

    def is_critical_time(self) -> bool:
        """判断是否为关键时间点"""
        now = datetime.datetime.now()

        # 整点时刻为关键时间点
        if now.minute == 0 and now.second == 0:
            return True

        # 每天午夜为关键时间点
        if now.hour == 0 and now.minute == 0 and now.second == 0:
            return True

        return False

    def get_upcoming_critical_times(self) -> list:
        """获取即将到来的关键时间点"""
        now = datetime.datetime.now()
        upcoming = []

        # 下一个整点
        next_hour = now.replace(
            minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
        upcoming.append(next_hour.strftime('%Y-%m-%d %H:%M:%S'))

        # 下一个午夜
        next_midnight = now.replace(
            hour=0, minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)
        upcoming.append(next_midnight.strftime('%Y-%m-%d %H:%M:%S'))

        return upcoming

    def calculate_time_difference(self, time1: datetime.datetime, time2: datetime.datetime) -> Dict[str, float]:
        """计算两个时间的差异"""
        diff = abs(time2 - time1)
        return {
            'seconds': diff.total_seconds(),
            'minutes': diff.total_seconds() / 60,
            'hours': diff.total_seconds() / 3600,
            'days': diff.days
        }


if __name__ == "__main__":
    calendar = WholeBrainCalendar()
    print(calendar.get_full_status())

TiandaoCalendar = WholeBrainCalendar  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainCalendar）
