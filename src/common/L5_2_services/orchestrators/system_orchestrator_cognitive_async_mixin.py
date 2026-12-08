# -*- coding: utf-8 -*-
r"""[P1023-P3-fix] 认知前向异步执行 Mixin — think 长跑不阻塞调度循环。

为什么需要（事故链）：
    run_forever（scripts/start.py 装配后进入的唯一调度循环）原先在循环体里
    **同步**调用 `self._model_bridge.think(percept)` / `self._brain_soul.think(percept)`。
    think = 531M 参数全脑模型 CPU 前向（还含真实感知采集），实测单次可 >400s、
    无超时。tick 3 恰好命中 `_cognitive_tick % 3 == 0` → 该次 think 卡住，
    整个调度循环停摆（心跳 tick 冻结、tick_age 数百秒 > 180s 阈值）→
    `/api/brain/status` 的 runtimestatus 三证判定 orchestrator_ready=false。
    这正是 v3.8「活着 ≠ 有效」：对象在、forever_active=true，但没在调度。

修复语义（异步派发，调度循环只调度不等待）：
    - 单例 worker 守护线程：run_forever 把 `(tick, percept)` 投进单槽任务队列后
      立即返回，循环以 ~1s 粒度继续 tick；
    - in-flight 标志防重入：同一时刻最多一个 think 在跑（与旧同步语义一致，
      不并发调用同一模型）；
    - 单槽结果队列：worker 算完把 `(tick, percept, result, err)` 入队，主循环
      每 tick `_drain_cognitive_results()` 取出并交给既有消费链
      `_vl_voice_drive(result)` + `_vl_sediment(tick, percept)`——消费不丢；
    - L8：worker 单 job 异常在循环内接住（worker 不退出）、派发/消费失败降级
      不抛、队列满丢旧留新并计数（不静默）；
    - 配置化（P363）：`orchestrator.cognitive_async.enabled`（默认 true，
      false=回滚同步旧行为，仅供调试/对比）。

边界（诚实）：
    - 异步化不改变 think 本身的耗时；「有效」仍需模型质量指标（loss/任务成功率），
      本机制只保证调度循环不被单次长推理拖死；
    - 消费在调度循环（主线程）执行，若 TTS 播放本身长阻塞仍会短暂拖慢 tick
      （voice_interval_s 默认 60s 节流）；本 Mixin 不改变 TTS 的线程语义；
    - worker 为 daemon，随进程退出；不做 join 停止（join 会等待长 think，
      违背「停止不阻塞」）。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("SystemOrchestrator")


class SystemOrchestratorCognitiveAsyncMixin:
    """SystemOrchestrator 认知前向异步执行能力（P1023-P3-fix，rule G：扩展走 Mixin）。"""

    # ── 初始化 ──────────────────────────────────────────────────────────────
    def _init_cognitive_async_state(self) -> None:
        """由主类 __init__ 调用一次：读配置 + 建运行态计数器。"""
        try:
            from common.L1_0_definitions.constants.path_constants import config_get
            _ca_cfg = config_get("orchestrator", "cognitive_async") or {}
        except Exception:  # noqa: BLE001 — 配置缺失用默认（异步开启=修复生效）
            _ca_cfg = {}
        self._cognitive_async_enabled = bool(_ca_cfg.get("enabled", True))
        # [P1035 §24] 派发周期闸门：与 enabled 分离，二者语义不同——
        #   enabled       管「异步 worker 还是同步长跑」（:1095 的回滚分支会阻塞 tick，实测单次 >400s）
        #   dispatch_every 管「派不派发」：0=永不派发（只保留配置驱动 periodic_stages 管道），
        #                 N=每 N tick 派一次，缺省 3 = P1023 原硬编码行为
        # 分离的原因：把派发关掉时不能落进 :1095 的同步分支，否则从「不跑」变成「阻塞跑」。
        try:
            self._cognitive_dispatch_every = int(_ca_cfg.get("dispatch_every", 3))
        except Exception:  # noqa: BLE001 — 配置异常退回原值
            self._cognitive_dispatch_every = 3
        self._think_task_queue: Any = None
        self._think_result_queue: Any = None
        self._think_worker: Optional[threading.Thread] = None
        self._think_inflight = threading.Event()
        self._think_dispatch_count = 0
        self._think_done_count = 0
        self._think_consume_count = 0
        self._think_dropped_count = 0
        self._think_skipped_inflight = 0
        self._think_last_duration_s: Optional[float] = None
        self._think_last_error: Optional[str] = None

    # ── 单次前向（同步/异步共用） ────────────────────────────────────────────
    def _run_think_once(self, percept: Dict[str, Any]) -> Any:
        """单次认知前向（可能长跑）——同步回滚路径与异步 worker 共用同一语义。"""
        # [P142] 优先使用模型无关桥接，回退到原BrainSoul直接调用
        if getattr(self, "_model_bridge", None) and hasattr(self._model_bridge, "think"):
            return self._model_bridge.think(percept)
        if getattr(self, "_brain_soul", None) is not None:
            return self._brain_soul.think(percept)
        return None

    # ── worker 生命周期 ────────────────────────────────────────────────────
    def _ensure_cognitive_worker(self) -> None:
        """懒启动单例认知 worker（daemon；死掉/从未启动时重建）。"""
        if self._think_worker is not None and self._think_worker.is_alive():
            return
        if self._think_task_queue is None:
            self._think_task_queue = queue.Queue(maxsize=1)
        if self._think_result_queue is None:
            self._think_result_queue = queue.Queue(maxsize=1)
        self._think_worker = threading.Thread(
            target=self._cognitive_worker_loop, daemon=True,
            name="p1023_cognitive_worker")
        self._think_worker.start()
        logger.info("[P1023-P3-fix] 认知 worker 已启动（think 异步化，调度循环不等待）")

    def _cognitive_worker_loop(self) -> None:
        """认知 worker 主循环：取 percept → think（可长跑）→ 结果入单槽队列。

        - 每 job 异常在循环内接住（L8），worker 不因单次 think 失败退出；
        - in-flight 标志保证同一时刻最多一个 think 在跑（不并发调用模型）；
        - 结果单槽满时丢旧留新并计数（主循环通常每 tick drain，正常不丢）。
        """
        while True:
            try:
                job = self._think_task_queue.get()
            except Exception:  # noqa: BLE001 — 队列不可用则退出（调度循环仍活着）
                return
            if job is None:
                return
            tick, percept = job
            t0 = time.time()
            result, err = None, None
            try:
                result = self._run_think_once(percept)
            except Exception as e:  # noqa: BLE001 — L8：异步异常不阻断调度
                err = str(e)[:200]
                logger.warning("[P1023-P3-fix] 认知前向异常（调度循环不受影响）: %s", err)
            finally:
                self._think_last_duration_s = round(time.time() - t0, 3)
                self._think_last_error = err
                self._think_done_count += 1
                try:
                    self._think_result_queue.put_nowait((tick, percept, result, err))
                except queue.Full:
                    try:
                        self._think_result_queue.get_nowait()
                    except queue.Empty as e:
                        logger.debug("_cognitive_worker_loop 操作失败: %s", e)
                    try:
                        self._think_result_queue.put_nowait((tick, percept, result, err))
                    except queue.Full:
                        self._think_dropped_count += 1
                self._think_inflight.clear()

    # ── 派发 / 消费（run_forever 调用） ─────────────────────────────────────
    def _dispatch_cognitive_async(self, percept: Dict[str, Any], tick: int) -> bool:
        """把一次 think 丢给 worker；in-flight 时不重入（下一 %3 tick 再试）。"""
        if not getattr(self, "_cognitive_async_enabled", False):
            return False
        if self._think_inflight.is_set():
            self._think_skipped_inflight += 1
            return False
        try:
            self._ensure_cognitive_worker()
            self._think_inflight.set()
            try:
                self._think_task_queue.put_nowait((tick, percept))
            except queue.Full:
                self._think_inflight.clear()
                self._think_dropped_count += 1
                return False
            self._think_dispatch_count += 1
            return True
        except Exception as e:  # noqa: BLE001 — L8：派发失败不阻塞调度
            self._think_inflight.clear()
            self._think_last_error = str(e)[:200]
            logger.warning("[P1023-P3-fix] 认知派发失败(降级跳过本轮): %s", str(e)[:120])
            return False

    def _drain_cognitive_results(self) -> None:
        """主循环消费异步认知结果：发声 + 沉淀（既有消费链，结果不丢）。"""
        if self._think_result_queue is None:
            return
        while True:
            try:
                tick, percept, result, err = self._think_result_queue.get_nowait()
            except queue.Empty:
                return
            except Exception:  # noqa: BLE001 — L8
                return
            try:
                if result:
                    try:
                        logger.debug("[认知] tick=%d active=%d", tick,
                                     self._brain_soul.assembler._count_active())
                    except Exception as e:
                        logger.debug("_drain_cognitive_results 操作失败: %s", e)
                # [P98-P2 S4/S5] 周期发声播放（think 生成文本 → TTS → 自听闭环）
                self._vl_voice_drive(result)
                self._vl_sediment(tick, percept)
                self._think_consume_count += 1
            except Exception:  # noqa: BLE001 — L8：消费失败不影响调度
                logger.debug("[P1023-P3-fix] 异步认知结果消费降级", exc_info=True)

    # ── 状态快照（runtime_status 合并用） ───────────────────────────────────
    def cognitive_async_status(self) -> Dict[str, Any]:
        """异步认知运行态（供 runtime_status() 合并进只读快照）。"""
        try:
            return {
                "think_async_enabled": bool(getattr(self, "_cognitive_async_enabled", False)),
                "think_inflight": bool(self._think_inflight.is_set()),
                "think_dispatch": int(self._think_dispatch_count),
                "think_done": int(self._think_done_count),
                "think_consumed": int(self._think_consume_count),
                "think_dropped": int(self._think_dropped_count),
                "think_skipped_inflight": int(self._think_skipped_inflight),
                "think_last_duration_s": self._think_last_duration_s,
                "think_last_error": self._think_last_error,
            }
        except Exception:  # noqa: BLE001 — L8：状态读取失败不抛
            return {}
