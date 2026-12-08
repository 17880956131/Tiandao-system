# -*- coding: utf-8 -*-
"""
LogRefinery 解析器模块

包含日志解析、模式匹配和统计相关功能。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L4_0_engines.infra.logging.log_refinery import (
    LogHealthReport,
    LogFileInfo,
    TrainingSample
)

logger = logging.getLogger("LogRefinery.parser")

# ═══════════════════════════════════════════════════════════════
# 正则模式
# ═══════════════════════════════════════════════════════════════

LEVEL_PATTERN = re.compile(r"\b(ERROR|WARN|WARNING|INFO|DEBUG|CRITICAL)\b")
ERROR_PATTERN = re.compile(
    r"(?i)(error|exception|failed|fail|crash|critical|timeout|denied|invalid|refused)"
)


class LogParser(BaseModule):
    """日志解析器"""

    @staticmethod
    def parse_levels(content: str) -> Dict[str, int]:
        """解析日志级别统计"""
        level_counts = defaultdict(int)
        for line in content.split("\n"):
            match = LEVEL_PATTERN.search(line)
            if match:
                level = match.group(1).upper()
                level_counts[level] += 1
        return dict(level_counts)

    @staticmethod
    def extract_errors(content: str, max_lines: int = 100) -> List[str]:
        """提取错误行"""
        errors = []
        lines = content.split("\n")
        for line in lines[-max_lines:]:
            if ERROR_PATTERN.search(line):
                errors.append(line.strip()[:200])
        return errors

    @staticmethod
    def count_errors_and_warns(content: str) -> tuple[int, int]:
        """统计错误和警告数量"""
        errors = len(re.findall(r"\bERROR\b", content, re.I))
        warns = len(re.findall(r"\bWARN(ING)?\b", content, re.I))
        return errors, warns


class LogStats(BaseModule):
    """日志统计器"""

    LABEL_MAP = {
        "error_pattern": 0,
        "health_trend": 1,
        "optimization_action": 2,
    }

    @staticmethod
    def generate_text_summary(content: str, level_counts: Dict) -> str:
        """生成文本摘要"""
        lines = content.split("\n")
        total = len(lines)
        summary_parts = []
        if total > 0:
            summary_parts.append(f"共{total}行")
        for level, count in sorted(level_counts.items()):
            summary_parts.append(f"{level}={count}")
        return " | ".join(summary_parts)

    @staticmethod
    def samples_to_labels(samples: List[TrainingSample]) -> Any:
        """将样本转换为标签"""
        try:
            import numpy as np
        except ImportError:
            return None
        label_map = LogStats.LABEL_MAP
        labels = [label_map.get(s.label_type, 0) for s in samples]
        return labels

    @staticmethod
    def samples_to_model_inputs(samples: List[TrainingSample]) -> Any:
        """将样本转换为模型输入"""
        try:
            import numpy as np
        except ImportError:
            return None
        inputs = []
        for sample in samples:
            hash_val = hashlib.md5(sample.input_text.encode()).digest()
            features = list(hash_val[:32])
            inputs.append(features)
        return inputs


class LogFileScanner(BaseModule):
    """日志文件扫描器"""

    LOG_DIRS = {
        "system": "logs/system",
        "health": "logs/health",
        "training": "logs/training",
        "output": "logs/output",
        "cognitive": "logs/cognitive",
        "diagnostics": "logs/diagnostics",
        "self_check": "logs/self_check",
    }

    @classmethod
    def scan_directory(cls, root: str, max_age: float) -> List[LogFileInfo]:
        """扫描日志目录"""
        files = []
        now = time.time()
        for category, rel_path in cls.LOG_DIRS.items():
            dir_path = os.path.join(root, rel_path)
            if not os.path.isdir(dir_path):
                continue
            for froot, _, fnames in os.walk(dir_path):
                for fname in fnames:
                    fpath = os.path.join(froot, fname)
                    try:
                        stat = os.stat(fpath)
                        info = LogFileInfo(
                            path=fpath,
                            size_bytes=stat.st_size,
                            mtime=stat.st_mtime,
                            category=category,
                            compressed=fname.endswith((".gz", ".zip")),
                        )
                        files.append(info)
                    except Exception as e:
                        logger.debug("scan_directory 操作失败: %s", e)
        return files

    @classmethod
    def get_compressible_files(
        cls, root: str, max_size_mb: int, max_age_days: int
    ) -> List[str]:
        """获取可压缩的文件列表"""
        max_size = max_size_mb * 1024 * 1024
        max_age = max_age_days * 86400
        now = time.time()
        result = []

        for category, rel_path in cls.LOG_DIRS.items():
            dir_path = os.path.join(root, rel_path)
            if not os.path.isdir(dir_path):
                continue
            for froot, _, fnames in os.walk(dir_path):
                for fname in fnames:
                    if fname.endswith((".gz", ".zip")):
                        continue
                    fpath = os.path.join(froot, fname)
                    try:
                        stat = os.stat(fpath)
                        age = now - stat.st_mtime
                        size = stat.st_size
                        if size > max_size or (age > max_age and size > 1024):
                            result.append(fpath)
                    except Exception as e:
                        logger.debug("get_compressible_files 操作失败: %s", e)
        return result


class LogCompressor(BaseModule):
    """日志压缩器"""

    @staticmethod
    def compress_file(fpath: str, compress_level: int = 6) -> bool:
        """压缩单个文件"""
        gz_path = fpath + ".gz"
        try:
            with open(fpath, "rb") as fin:
                with gzip.open(gz_path, "wb", compresslevel=compress_level) as fout:
                    shutil.copyfileobj(fout, fin)
            return True
        except Exception as e:
            logger.debug("压缩失败 %s: %s", fpath, str(e)[:50])
            return False

    @staticmethod
    def delete_file(fpath: str) -> bool:
        """删除文件"""
        try:
            os.remove(fpath)
            return True
        except Exception:
            return False


class SummarySaver(BaseModule):
    """摘要保存器"""

    @staticmethod
    def save_summaries(root: str, summaries: List[Dict]) -> Optional[str]:
        """保存摘要到文件"""
        if not summaries:
            return None
        summary_dir = os.path.join(root, "logs", "refined")
        os.makedirs(summary_dir, exist_ok=True)
        summary_file = os.path.join(summary_dir, f"log_summary_{int(time.time())}.json")
        try:
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.time(),
                    "summaries": summaries,
                }, f, ensure_ascii=False, indent=2)
            return summary_file
        except Exception as e:
            logger.debug("保存摘要失败: %s", str(e)[:50])
            return None


class HealthAnalyzer(BaseModule):
    """健康分析器"""

    @staticmethod
    def calculate_health_score(
        error_count: int, total_size: int, critical_issues: List[str], config: Dict
    ) -> float:
        """计算健康分数"""
        health_score = 1.0
        if error_count > config.get("error_threshold", 10):
            health_score -= 0.3
        if total_size > 100 * 1024 * 1024:
            health_score -= 0.2
        if critical_issues:
            health_score -= 0.2 * min(len(critical_issues), 3)
        return max(0.0, health_score)

    @staticmethod
    def generate_recommendations(
        error_count: int, total_size: float, health_score: float
    ) -> List[str]:
        """生成建议"""
        recommendations = []
        if error_count > 10:
            recommendations.append("错误数量过多，建议排查系统问题")
        if total_size > 100:
            recommendations.append("日志文件过大，建议增加压缩频率")
        if health_score < 0.7:
            recommendations.append("健康分数较低，建议进行全面检查")
        return recommendations


__all__ = [
    "LogParser",
    "LogStats",
    "LogFileScanner",
    "LogCompressor",
    "SummarySaver",
    "HealthAnalyzer",
    "LEVEL_PATTERN",
    "ERROR_PATTERN",
]
