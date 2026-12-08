"""
时间工具
"""

import time
from datetime import datetime


def get_timestamp() -> float:
    """获取当前时间戳"""
    return time.time()


def format_time(timestamp: float, format_str: str = '%Y-%m-%d %H:%M:%S') -> str:
    """格式化时间"""
    return datetime.fromtimestamp(timestamp).strftime(format_str)


def parse_time(time_str: str, format_str: str = '%Y-%m-%d %H:%M:%S') -> float:
    """解析时间字符串"""
    return datetime.strptime(time_str, format_str).timestamp()


def format_duration(seconds: float) -> str:
    """格式化持续时间"""
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}分{secs:.0f}秒"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f"{int(hours)}小时{int(minutes)}分{secs:.0f}秒"


def get_current_time_str() -> str:
    """获取当前时间字符串"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def calculate_elapsed_time(start_time: float) -> float:
    """计算经过的时间"""
    return time.time() - start_time
