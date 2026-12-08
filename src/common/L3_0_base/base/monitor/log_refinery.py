# -*- coding: utf-8 -*-
"""
LogRefinery — 日志提纯与自检系统

三层架构：
1. 日志提纯 (Log Distillation)
   - 日志压缩：gzip/zstd 压缩大日志文件
   - 日志摘要：提取关键事件、错误模式、趋势分析
   - 日志清理：删除过期日志，保留核心数据

2. 日志自检 (Log Health Check)
   - 异常检测：错误频率、异常模式识别
   - 健康报告：生成结构化健康报告
   - 趋势预测：预测潜在问题

3. 日志到模型闭环 (Log-to-Model Bridge)
   - 训练数据提取：从日志生成训练样本
   - 错误预测注入：生成错误预测样本
   - 增量学习：注入到主模型进行自我优化

配置来源: configs/common/infra/log_refinery.yaml
"""

from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule

import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L4_0_engines.infra.logging._types import LogFileInfo, LogHealthReport, TrainingSample

try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger("LogRefinery")

# ═══════════════════════════════════════════════════════════════
# 日志提纯器
# ═══════════════════════════════════════════════════════════════


class LogRefinery(BaseModule):
    """日志提纯器 — 三层流水线"""

    # 日志目录配置
    LOG_DIRS = {
        "system": "logs/system",
        "health": "logs/health",
        "training": "logs/training",
        "output": "logs/output",
        "cognitive": "logs/cognitive",
        "diagnostics": "logs/diagnostics",
        "self_check": "logs/self_check",
    }

    # 日志级别正则
    LEVEL_PATTERN = re.compile(r"\b(ERROR|WARN|WARNING|INFO|DEBUG|CRITICAL)\b")
    ERROR_PATTERN = re.compile(
        r"(?i)(error|exception|failed|fail|crash|critical|timeout|denied|invalid|refused)"
    )

    def __init__(self, project_root: Optional[str] = None, config: Optional[Dict] = None, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        if project_root is None:
            project_root = os.getcwd()
        self._root = project_root
        self._config = config or self._default_config()
        self._last_health_report: Optional[LogHealthReport] = None

    def _default_config(self) -> Dict:
        return {
            "enabled": True,
            "max_log_age_days": 7,          # 超过7天的日志压缩
            "max_log_size_mb": 10,          # 超过10MB压缩
            "compress_level": 6,             # zlib压缩级别
            "keep_summary_days": 30,        # 摘要保留30天
            "health_check_interval_h": 1,    # 每小时健康检查
            "error_threshold": 10,           # 错误阈值
            "training_sample_interval": 60,  # 每60分钟生成训练样本
        }

    # ═══════════════════════════════════════════════════════════
    # 公开接口
    # ═══════════════════════════════════════════════════════════

    def run_now(self) -> Dict[str, Any]:
        """立即执行一次完整提纯"""
        start = time.time()
        results = {
            "compressed": 0,
            "summarized": 0,
            "cleaned": 0,
            "freed_mb": 0.0,
            "health_report": None,
            "training_samples": 0,
        }

        # 1. 日志压缩
        comp_result = self._compress_old_logs()
        results["compressed"] = comp_result["compressed"]
        results["freed_mb"] = comp_result["freed_mb"]

        # 2. 日志摘要
        summary_result = self._summarize_logs()
        results["summarized"] = summary_result["summarized"]

        # 3. 日志清理
        clean_result = self._clean_expired_logs()
        results["cleaned"] = clean_result["cleaned"]

        # 4. 健康检查
        health = self._check_health()
        results["health_report"] = health.summary()

        # 5. 生成训练样本
        samples = self._generate_training_samples()
        results["training_samples"] = len(samples)

        results["elapsed_ms"] = (time.time() - start) * 1000

        logger.info(
            "[日志提纯] 压缩=%d 摘要=%d 清理=%d 释放=%.1fMB 健康=%s",
            results["compressed"], results["summarized"], results["cleaned"],
            results["freed_mb"], results["health_report"]
        )

        return results

    def check_health(self) -> LogHealthReport:
        """执行健康检查"""
        return self._check_health()

    def get_training_samples(self, max_samples: int = 100) -> List[TrainingSample]:
        """获取训练样本"""
        return self._generate_training_samples(max_samples)

    def inject_to_model(self, model, trainer) -> Dict[str, Any]:
        """注入日志数据到模型进行自我优化"""
        samples = self._generate_training_samples(max_samples=200)
        if not samples:
            return {"injected": 0, "status": "no_samples"}

        try:
            # 将样本转换为模型输入格式
            inputs = self._samples_to_model_inputs(samples)
            labels = self._samples_to_labels(samples)

            # 注入到训练器
            if hasattr(trainer, "inject_samples"):
                trainer.inject_samples(inputs, labels)
                logger.info("[日志注入] 成功注入 %d 个训练样本", len(samples))
                return {"injected": len(samples), "status": "success"}
            else:
                logger.warning("[日志注入] 训练器不支持注入样本")
                return {"injected": 0, "status": "not_supported"}

        except Exception as e:
            logger.error("[日志注入] 失败: %s", str(e)[:80])
            return {"injected": 0, "status": "error", "error": str(e)[:80]}

    # ═══════════════════════════════════════════════════════════
    # 内部实现：压缩
    # ═══════════════════════════════════════════════════════════

    def _compress_old_logs(self) -> Dict[str, Any]:
        """压缩超过指定大小或年龄的日志"""
        max_size = self._config.get("max_log_size_mb", 10) * 1024 * 1024
        max_age = self._config.get("max_log_age_days", 7) * 86400
        compress_level = self._config.get("compress_level", 6)
        now = time.time()

        compressed = 0
        freed_mb = 0.0

        for category, rel_path in self.LOG_DIRS.items():
            dir_path = os.path.join(self._root, rel_path)
            if not os.path.isdir(dir_path):
                continue

            for root, _, files in os.walk(dir_path):
                for fname in files:
                    if fname.endswith((".gz", ".zip")):
                        continue  # 跳过已压缩文件

                    fpath = os.path.join(root, fname)
                    try:
                        stat = os.stat(fpath)
                        age = now - stat.st_mtime
                        size = stat.st_size

                        # 条件：太大或太老
                        if size > max_size or (age > max_age and size > 1024):
                            # 压缩
                            gz_path = fpath + ".gz"
                            with open(fpath, "rb") as fin:
                                with gzip.open(gz_path, "wb", compresslevel=compress_level) as fout:
                                    shutil.copyfileobj(fin, fout)

                            # 删除原文件
                            os.remove(fpath)
                            freed_mb += size / 1024 / 1024
                            compressed += 1

                    except Exception as e:
                        logger.debug("_compress_old_logs 操作失败: %s", e)

        return {"compressed": compressed, "freed_mb": freed_mb}

    # ═══════════════════════════════════════════════════════════
    # 内部实现：摘要
    # ═══════════════════════════════════════════════════════════

    def _summarize_logs(self) -> Dict[str, Any]:
        """生成日志摘要"""
        summaries = []
        summarized = 0

        for category, rel_path in self.LOG_DIRS.items():
            dir_path = os.path.join(self._root, rel_path)
            if not os.path.isdir(dir_path):
                continue

            for root, _, files in os.walk(dir_path):
                for fname in files:
                    if fname.endswith(".gz"):
                        continue  # 跳过压缩文件

                    fpath = os.path.join(root, fname)
                    try:
                        summary = self._summarize_file(fpath, category)
                        if summary:
                            summaries.append(summary)
                            summarized += 1
                    except Exception as e:
                        logger.debug("_summarize_logs 操作失败: %s", e)

        # 保存摘要
        if summaries:
            self._save_summary(summaries)

        return {"summarized": summarized, "summaries": len(summaries)}

    def _summarize_file(self, fpath: str, category: str) -> Optional[Dict]:
        """摘要单个日志文件"""
        try:
            size = os.path.getsize(fpath)
            mtime = os.path.getmtime(fpath)

            # 读取文件（限制大小）
            max_read = min(size, 1024 * 1024)  # 最多读取1MB
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(max_read)

            # 统计日志级别
            level_counts = defaultdict(int)
            for line in content.split("\n"):
                match = self.LEVEL_PATTERN.search(line)
                if match:
                    level = match.group(1).upper()
                    level_counts[level] += 1

            # 提取错误模式
            error_patterns = []
            for line in content.split("\n")[-100:]:  # 只看最后100行
                if self.ERROR_PATTERN.search(line):
                    error_patterns.append(line.strip()[:200])

            # 生成摘要
            summary = {
                "file": os.path.relpath(fpath, self._root),
                "category": category,
                "size_bytes": size,
                "mtime": mtime,
                "level_counts": dict(level_counts),
                "error_count": level_counts.get("ERROR", 0) + level_counts.get("CRITICAL", 0),
                "warn_count": level_counts.get("WARN", 0) + level_counts.get("WARNING", 0),
                "error_patterns": error_patterns[:10],  # 最多10个错误模式
                "summary_text": self._generate_text_summary(content, level_counts),
            }

            return summary

        except Exception:
            return None

    def _generate_text_summary(self, content: str, level_counts: Dict) -> str:
        """生成文本摘要"""
        lines = content.split("\n")
        total = len(lines)

        summary_parts = []
        if total > 0:
            summary_parts.append(f"共{total}行")

        for level, count in sorted(level_counts.items()):
            summary_parts.append(f"{level}={count}")

        return " | ".join(summary_parts)

    def _save_summary(self, summaries: List[Dict]):
        """保存摘要到文件"""
        summary_dir = os.path.join(self._root, "logs", "refined")
        os.makedirs(summary_dir, exist_ok=True)

        summary_file = os.path.join(summary_dir, f"log_summary_{int(time.time())}.json")
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.time(),
                "summaries": summaries,
            }, f, ensure_ascii=False, indent=2)

    # ═══════════════════════════════════════════════════════════
    # 内部实现：清理
    # ═══════════════════════════════════════════════════════════

    def _clean_expired_logs(self) -> Dict[str, Any]:
        """清理过期日志"""
        max_age_days = self._config.get("keep_summary_days", 30)
        cutoff = time.time() - max_age_days * 86400

        cleaned = 0
        freed = 0

        # 清理摘要目录
        summary_dir = os.path.join(self._root, "logs", "refined")
        if os.path.isdir(summary_dir):
            for fname in os.listdir(summary_dir):
                fpath = os.path.join(summary_dir, fname)
                try:
                    if os.path.getmtime(fpath) < cutoff:
                        freed += os.path.getsize(fpath)
                        os.remove(fpath)
                        cleaned += 1
                except Exception as e:
                    logger.debug("_clean_expired_logs 操作失败: %s", e)

        # 空文件清理：遍历 logs/ 全部文件，空文件(<1KB)且非活跃(>1h)删除
        log_root = os.path.join(self._root, "logs")
        now_ts = time.time()
        for dirpath, _, filenames in os.walk(log_root):
            for fname in filenames:
                if fname.endswith(".gz"):
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    st = os.stat(fpath)
                    if st.st_size < 1024 and (now_ts - st.st_mtime) > 3600:
                        freed += st.st_size
                        os.remove(fpath)
                        cleaned += 1
                except Exception as e:
                    logger.debug("_clean_expired_logs 操作失败: %s", e)

        return {"cleaned": cleaned, "freed_bytes": freed}

    # ═══════════════════════════════════════════════════════════
    # 内部实现：健康检查
    # ═══════════════════════════════════════════════════════════

    def _check_health(self) -> LogHealthReport:
        """执行日志健康检查"""
        now = time.time()
        total_logs = 0
        total_size = 0
        error_count = 0
        warn_count = 0
        critical_issues = []
        trends = defaultdict(int)

        for category, rel_path in self.LOG_DIRS.items():
            dir_path = os.path.join(self._root, rel_path)
            if not os.path.isdir(dir_path):
                continue

            for root, _, files in os.walk(dir_path):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    try:
                        stat = os.stat(fpath)
                        total_logs += 1
                        total_size += stat.st_size

                        # 读取日志内容检查错误
                        if not fname.endswith((".gz", ".zip", ".jpg", ".png")):
                            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                                content = f.read(1024 * 100)  # 读100KB
                                errors = len(re.findall(r"\bERROR\b", content, re.I))
                                warns = len(re.findall(r"\bWARN(ING)?\b", content, re.I))
                                error_count += errors
                                warn_count += warns

                                if errors > 5:
                                    critical_issues.append(
                                        f"{category}/{fname}: {errors} errors"
                                    )

                    except Exception as e:
                        logger.debug("_check_health 操作失败: %s", e)

        # 计算健康分数
        health_score = 1.0
        if error_count > self._config.get("error_threshold", 10):
            health_score -= 0.3
        if total_size > 100 * 1024 * 1024:  # 超过100MB
            health_score -= 0.2
        if critical_issues:
            health_score -= 0.2 * min(len(critical_issues), 3)
        health_score = max(0.0, health_score)

        # 生成建议
        recommendations = []
        if error_count > 10:
            recommendations.append("错误数量过多，建议排查系统问题")
        if total_size > 100:
            recommendations.append("日志文件过大，建议增加压缩频率")
        if health_score < 0.7:
            recommendations.append("健康分数较低，建议进行全面检查")

        report = LogHealthReport(
            timestamp=now,
            total_logs=total_logs,
            total_size_mb=total_size / 1024 / 1024,
            error_count=error_count,
            warn_count=warn_count,
            critical_issues=critical_issues[:5],
            trends=dict(trends),
            recommendations=recommendations,
            health_score=health_score,
        )

        self._last_health_report = report
        return report

    # ═══════════════════════════════════════════════════════════
    # 内部实现：训练样本生成
    # ═══════════════════════════════════════════════════════════

    def _generate_training_samples(
        self, max_samples: int = 100
    ) -> List[TrainingSample]:
        """从日志生成训练样本"""
        samples = []

        # 从健康报告生成样本
        if self._last_health_report:
            if self._last_health_report.error_count > 0:
                samples.append(TrainingSample(
                    input_text=f"error_count={self._last_health_report.error_count} "
                              f"warn_count={self._last_health_report.warn_count}",
                    label_type="error_pattern",
                    metadata={"health_score": self._last_health_report.health_score},
                ))

        # 从摘要生成样本
        summary_dir = os.path.join(self._root, "logs", "refined")
        if os.path.isdir(summary_dir):
            summaries = sorted(
                Path(summary_dir).glob("log_summary_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )[:5]

            for summary_file in summaries:
                try:
                    with open(summary_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    for summary in data.get("summaries", []):
                        if len(samples) >= max_samples:
                            break

                        # 生成错误模式样本
                        if summary.get("error_count", 0) > 0:
                            samples.append(TrainingSample(
                                input_text=summary.get("summary_text", ""),
                                label_type="error_pattern",
                                metadata={
                                    "category": summary.get("category"),
                                    "error_count": summary.get("error_count"),
                                },
                            ))

                        # 生成优化动作样本
                        if summary.get("error_patterns"):
                            for pattern in summary["error_patterns"][:3]:
                                if len(samples) >= max_samples:
                                    break
                                samples.append(TrainingSample(
                                    input_text=pattern,
                                    label_type="optimization_action",
                                    metadata={"category": summary.get("category")},
                                ))

                except Exception as e:
                    logger.debug("_generate_training_samples 操作失败: %s", e)

        return samples[:max_samples]

    def _samples_to_model_inputs(self, samples: List[TrainingSample]) -> Any:
        """将样本转换为模型输入"""
        if np is None:
            return None

        # 生成简单的特征向量
        inputs = []
        for sample in samples:
            # 使用哈希生成固定长度的特征
            hash_val = hashlib.md5(sample.input_text.encode()).digest()
            features = list(hash_val[:32])
            inputs.append(features)

        return np.array(inputs, dtype=np.float32)

    def _samples_to_labels(self, samples: List[TrainingSample]) -> Any:
        """将样本转换为标签"""
        if np is None:
            return None

        label_map = {
            "error_pattern": 0,
            "health_trend": 1,
            "optimization_action": 2,
        }

        labels = [label_map.get(s.label_type, 0) for s in samples]
        return np.array(labels, dtype=np.int64)


# ═══════════════════════════════════════════════════════════════
# 日志自检器
# ═══════════════════════════════════════════════════════════════


class LogHealthChecker(BaseModule):
    """日志健康检查器 — 集成到系统自检"""

    def __init__(self, refinery: Optional[LogRefinery] = None, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._refinery = refinery or LogRefinery()

    def run_self_check(self) -> Dict[str, Any]:
        """执行系统自检"""
        health = self._refinery.check_health()

        # 检测异常
        anomalies = self._detect_anomalies(health)

        # 生成报告
        report = {
            "timestamp": datetime.now().isoformat(),
            "health_score": health.health_score,
            "summary": health.summary(),
            "error_count": health.error_count,
            "warn_count": health.warn_count,
            "critical_issues": health.critical_issues,
            "recommendations": health.recommendations,
            "anomalies": anomalies,
        }

        # 保存自检报告
        self._save_self_check_report(report)

        return report

    def _detect_anomalies(self, health: LogHealthReport) -> List[str]:
        """检测异常"""
        anomalies = []

        # 错误率异常
        if health.error_count > 50:
            anomalies.append(f"错误数量异常高: {health.error_count}")

        # 日志文件异常
        if health.total_logs > 200:
            anomalies.append(f"日志文件过多: {health.total_logs}")

        # 健康分数异常
        if health.health_score < 0.5:
            anomalies.append(f"健康分数过低: {health.health_score:.2f}")

        return anomalies

    def _save_self_check_report(self, report: Dict):
        """保存自检报告"""
        report_dir = os.path.join(self._refinery._root, "logs", "self_check")
        os.makedirs(report_dir, exist_ok=True)

        timestamp = int(time.time())
        report_file = os.path.join(report_dir, f"self_check_{timestamp}.json")

        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════
# 全局入口
# ═══════════════════════════════════════════════════════════════


_global_refinery: Optional[LogRefinery] = None
_global_health_checker: Optional[LogHealthChecker] = None


def get_log_refinery() -> LogRefinery:
    """获取全局日志提纯器"""
    global _global_refinery
    if _global_refinery is None:
        _global_refinery = LogRefinery()
    return _global_refinery


def get_log_health_checker() -> LogHealthChecker:
    """获取全局健康检查器"""
    global _global_health_checker
    if _global_health_checker is None:
        _global_health_checker = LogHealthChecker()
    return _global_health_checker


__all__ = [
    "LogRefinery",
    "LogHealthChecker",
    "LogFileInfo",
    "LogHealthReport",
    "TrainingSample",
    "get_log_refinery",
    "get_log_health_checker",
]
