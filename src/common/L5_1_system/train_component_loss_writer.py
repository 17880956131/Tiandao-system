# -*- coding: utf-8 -*-
"""
[P184] 组件级 loss 结构化观测写入器

把 whole_brain 训练循环中每组件每步的 loss 从"不可累积的日志行"落成
可追加、可统计的 CSV 文件。纯观测，不参与 loss/backward/优化器/批次。

设计铁律：
- 完全失败隔离：任何异常（路径/编码/磁盘满/权限）一律吞掉，绝不向上传播到训练主流程。
- 零重开销：打开即写即关，不 fsync、不 lock、不缓冲常驻；每步一次 append。
- 字段：run_id, step, component, status, loss, grad_ok, ts(ISO8601)。
- UTF-8 无 BOM；带表头（首次创建时写）。
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from typing import Any, Optional

# 项目根：基于本文件位置推导（src/common/L5_1_system/ -> 上四级到项目根）
_THIS = os.path.abspath(__file__)
# _this = src/common/L5_1_system/train_component_loss_writer.py
# up 4 = project root
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_THIS))))
_TRACE_PATH = os.path.join(_PROJECT_ROOT, "data", "audit", "train_component_loss_trace.csv")

_HEADER = "run_id,step,component,status,loss,grad_ok,ts\n"
_LOCK = threading.Lock()  # 进程内多线程安全（训练主循环单线程，lock 兜底）


import logging
_logger = logging.getLogger(__name__)
def _ensure_header(path: str) -> None:
    """文件不存在或为空时写表头。仅在写首行前调用一次（轻量 stat）。"""
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # UTF-8 无 BOM
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(_HEADER)
    except Exception as e:
        _logger.debug("_ensure_header 操作失败: %s", e)  # 失败隔离：表头写不进去就不写，后续 append 也会失败吞掉


def record(
    run_id: str,
    step: int,
    component: str,
    status: str,
    loss: float,
    grad_ok: bool,
) -> None:
    """追加一条组件 loss 观测记录。

    Args:
        run_id: 训练 run 标识（如 R0010）；拿不到传 "bootstrap"。
        step: 当前全局步；拿不到传 -1。
        component: 组件名（如 vision_encoder）。
        status: success / skip / fail。
        loss: 原始浮点 loss（失败时传 0.0 或异常值）。
        grad_ok: 本组件是否真实发生梯度回传（True=有 backward/优化器步，False=跳过/冻结/无梯度）。
    """
    try:
        # 标量清洗，防注入/异常值炸 CSV
        if run_id is None:
            run_id = "unknown"
        run_id = str(run_id).replace(",", "_").replace("\n", "_")[:64]
        component = str(component).replace(",", "_").replace("\n", "_")[:64]
        status = str(status).replace(",", "_")[:16]
        try:
            step_int = int(step)
        except Exception:
            step_int = -1
        try:
            loss_f = float(loss)
            if loss_f != loss_f or loss_f in (float("inf"), float("-inf")):  # NaN/Inf 清洗
                loss_f = 0.0
        except Exception:
            loss_f = 0.0
        grad_ok_b = bool(grad_ok)
        ts_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        line = f"{run_id},{step_int},{component},{status},{loss_f:.8f},{grad_ok_b},{ts_iso}\n"

        with _LOCK:
            _ensure_header(_TRACE_PATH)
            with open(_TRACE_PATH, "a", encoding="utf-8", newline="") as f:
                f.write(line)
    except Exception as e:
        # 绝对吞掉：观测写失败绝不影响训练主流程
        _logger.debug("record 操作失败: %s", e)


def trace_path() -> str:
    """返回 CSV 绝对路径（供测试/外部脚本使用）。"""
    return _TRACE_PATH
