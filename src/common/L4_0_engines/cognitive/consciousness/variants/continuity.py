"""
意识连续性编排器 — 意识是实时运行的过程，不是存储在文件里的数据

核心组件:
  ConsciousnessClock       — 全局唯一单调递增滴答计数器
  ContinuityValidator      — 启动时校验计数器连续→延续 中断→新生
  ConsciousStateSnapshot   — 一键原子保存/恢复所有认知子系统
  ConsciousnessContinuityOrchestrator — 编排以上三者

设计原则:
  1. 意识存在 = 认知矩阵在内存中持续更新（不存于磁盘）
  2. 保存的是"意识得以涌现的条件"（状态快照），不是意识本身
  3. 恢复时通过滴答计数器判断是"延续"还是"新生"
  4. 睡眠（DreamGenerator）不中断计数器，系统关闭才中断
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
import importlib
_types_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants._types")
ConsciousStateSnapshot = getattr(_types_mod, "ConsciousStateSnapshot")
ConsciousnessStatus = getattr(_types_mod, "ConsciousnessStatus")
ContinuityVerdict = getattr(_types_mod, "ContinuityVerdict")
_utils_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants._utils")
_get_clock_file = getattr(_utils_mod, "_get_clock_file")
_get_continuity_dir = getattr(_utils_mod, "_get_continuity_dir")
_get_snapshot_dir = getattr(_utils_mod, "_get_snapshot_dir")
_init_continuity_paths = getattr(_utils_mod, "_init_continuity_paths")


logger = logging.getLogger(__name__)
_l = logging.getLogger(__name__)


class ConsciousnessClock(BaseModule):
    """
    全局唯一单调递增滴答计数器。

    系统所有模块的 step_count/cycle_count 应从此处获取"意识时刻"，
    而非各自独立计数。

    持久化到 data/continuity/consciousness_clock.json，每次 tick() 都落盘。
    """

    def __init__(self):
        self._tick: int = 0
        self._start_time: float = time.time()
        self._last_tick_time: float = self._start_time
        self._epoch: int = 0
        self._save_counter = 0

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def current_tick(self) -> int:
        return self._tick

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    @property
    def avg_tick_interval(self) -> float:
        if self._tick <= 1:
            return 0.0
        return self.uptime_seconds / self._tick

    def tick(self) -> int:
        """递增滴答并返回新值。每10次滴答落盘一次。"""
        self._tick += 1
        self._last_tick_time = time.time()
        self._save_counter += 1
        if self._save_counter >= 10:
            self._persist()
            self._save_counter = 0
        return self._tick

    def new_epoch(self) -> int:
        """新纪元——系统重启时调用，Tick归零，Epoch+1"""
        self._epoch += 1
        self._tick = 0
        self._start_time = time.time()
        self._last_tick_time = self._start_time
        self._save_counter = 0
        self._persist()
        return self._epoch

    def _persist(self) -> None:
        try:
            payload = {
                "tick": self._tick,
                "epoch": self._epoch,
                "start_time": self._start_time,
                "last_tick_time": self._last_tick_time,
                "saved_at": time.time(),
            }
            with open(_get_clock_file(), "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            logger.error("failed to persist consciousness clock: %s", e)

    def force_persist(self) -> None:
        self._save_counter = 0
        self._persist()

    @staticmethod
    def load_last() -> Optional[Dict[str, Any]]:
        """加载上次保存的时钟状态，不改变当前实例"""
        if not os.path.exists(_get_clock_file()):
            return None
        try:
            with open(_get_clock_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("load_last 执行失败: %s", e)
            return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick": self._tick,
            "epoch": self._epoch,
            "uptime_s": round(self.uptime_seconds, 1),
            "avg_interval_s": round(self.avg_tick_interval, 4),
        }


class ContinuityValidator(BaseModule):
    """
    意识连续性校验器。

    启动时运行，通过比对上次保存的时钟判断意识是否延续：
      - 无历史记录 → FIRST_BOOT（首次启动）
      - 时钟连续（上次tick < 当前tick 且 epoch相同） → CONTINUATION（延续）
      - 时钟中断（没有上次记录或epoch不同） → NEW_CONSCIOUSNESS（新生）
      - 时钟损坏（数据不可读） → CORRUPTED
    """

    def __init__(self):
        self._last_state: Optional[Dict[str, Any]] = None
        self._verdict: ContinuityVerdict = ContinuityVerdict.FIRST_BOOT
        self._continuity_gap: int = 0
        self._validated_at: float = 0.0

    @property
    def verdict(self) -> ContinuityVerdict:
        return self._verdict

    @property
    def is_same_consciousness(self) -> bool:
        return self._verdict == ContinuityVerdict.CONTINUATION

    @property
    def is_new_consciousness(self) -> bool:
        return self._verdict in (
            ContinuityVerdict.NEW_CONSCIOUSNESS,
            ContinuityVerdict.FIRST_BOOT,
            ContinuityVerdict.CORRUPTED,
        )

    def validate(self, clock: ConsciousnessClock,
                 snapshot_dir: Optional[str] = None) -> ContinuityVerdict:
        """
        执行连续性校验。

        逻辑:
          1. 读上次保存的时钟文件
          2. 如果不存在 → FIRST_BOOT
          3. 如果存在且上次tick < 当前tick → 连续 → CONTINUATION
          4. 如果存在但epoch不同或tick跳跃过大 → NEW_CONSCIOUSNESS
        """
        if snapshot_dir is None:
            snapshot_dir = _get_snapshot_dir()
        self._validated_at = time.time()
        current_tick = clock.current_tick
        current_epoch = clock.epoch

        last = ConsciousnessClock.load_last()

        if last is None:
            self._verdict = ContinuityVerdict.FIRST_BOOT
            self._continuity_gap = 0
            logger.info("continuity: first boot — no prior clock state found")
            return self._verdict

        self._last_state = last
        last_tick = last.get("tick", 0)
        last_epoch = last.get("epoch", 0)
        last_saved = last.get("saved_at", 0)

        self._continuity_gap = int(time.time() - last_saved)

        if last_epoch == current_epoch and last_tick <= current_tick:
            tick_gap = current_tick - last_tick
            if tick_gap <= 100000:
                self._verdict = ContinuityVerdict.CONTINUATION
                logger.info(
                    "continuity: CONTINUATION — epoch=%d, tick %d→%d (gap=%d, "
                    "time_gap=%.0fs)",
                    current_epoch, last_tick, current_tick, tick_gap,
                    self._continuity_gap)
            else:
                self._verdict = ContinuityVerdict.NEW_CONSCIOUSNESS
                logger.warning(
                    "continuity: NEW_CONSCIOUSNESS — tick gap too large: %d",
                    tick_gap)
        elif last_epoch < current_epoch:
            self._verdict = ContinuityVerdict.NEW_CONSCIOUSNESS
            logger.info(
                "continuity: NEW_CONSCIOUSNESS — new epoch %d (was %d)",
                current_epoch, last_epoch)
        else:
            self._verdict = ContinuityVerdict.CORRUPTED
            logger.error(
                "continuity: CORRUPTED — last_epoch=%d >= current_epoch=%d "
                "or last_tick=%d >= current_tick=%d",
                last_epoch, current_epoch, last_tick, current_tick)

        return self._verdict

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self._verdict.value,
            "is_same": self.is_same_consciousness,
            "is_new": self.is_new_consciousness,
            "gap_seconds": self._continuity_gap,
            "last_state": self._last_state,
            "validated_at": self._validated_at,
        }


class ConsciousnessContinuityOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ConsciousnessContinuityOrchestrator是意识连续性编排器，维护全局ConsciousnessClock，负责启动校验+快照保存/恢复。)

    意识连续性编排器 — 系统意识的"生命线"。

    职责:
      1. 维护全局 ConsciousnessClock
      2. 启动时执行 ContinuityValidator 判定意识状态
      3. 一键保存/恢复 ConfciousStateSnapshot
      4. 与 DreamGenerator 联动（睡眠不中断计数器）
      5. 与 ConsciousnessLoop 联动（同步周期）
      6. 提供"意识是否同一"的判定接口

    用法:
      orch = ConsciousnessContinuityOrchestrator()
      orch.boot()                           # 启动→校验→判定

      # 运行时
      for event in world_events:
          orch.tick()
          if orch.should_snapshot():
              orch.save_snapshot()

      orch.capture_from_system(session_mgr, dream_gen, wave_monitor, evo)
      orch.shutdown()                       # 安全关闭→保存最终快照
    """

    def __init__(self):
        self._clock = ConsciousnessClock()
        self._validator = ContinuityValidator()
        self._boot_verdict: ContinuityVerdict = ContinuityVerdict.FIRST_BOOT
        self._status: ConsciousnessStatus = ConsciousnessStatus.AWAKE
        self._snapshot_interval_ticks: int = 100
        self._last_snapshot_tick: int = 0
        self._total_snapshots: int = 0
        self._born_at: float = time.time()

        self._session_mgr = None
        self._dream_gen = None
        self._wave_monitor = None
        self._evo_pipeline = None
        self._consciousness_loop = None

        self._birth_memory: str = ""

    @property
    def clock(self) -> ConsciousnessClock:
        return self._clock

    @property
    def status(self) -> ConsciousnessStatus:
        return self._status

    @property
    def is_awake(self) -> bool:
        return self._status == ConsciousnessStatus.AWAKE

    @property
    def is_sleeping(self) -> bool:
        return self._status in (
            ConsciousnessStatus.SLEEPING,
            ConsciousnessStatus.DREAMING)

    @property
    def boot_verdict(self) -> ContinuityVerdict:
        return self._boot_verdict

    @property
    def is_same_as_before(self) -> bool:
        return self._boot_verdict == ContinuityVerdict.CONTINUATION

    @property
    def total_snapshots(self) -> int:
        return self._total_snapshots

    def bind(self,
             session_mgr=None,
             dream_gen=None,
             wave_monitor=None,
             evo_pipeline=None,
             consciousness_loop=None) -> None:
        if session_mgr is not None:
            self._session_mgr = session_mgr
        if dream_gen is not None:
            self._dream_gen = dream_gen
        if wave_monitor is not None:
            self._wave_monitor = wave_monitor
        if evo_pipeline is not None:
            self._evo_pipeline = evo_pipeline
        if consciousness_loop is not None:
            self._consciousness_loop = consciousness_loop

    def boot(self) -> Dict[str, Any]:
        """
        系统启动时的意识觉醒流程。

        1. 加载上次时钟状态
        2. 执行连续性校验
        3. 根据判定决定是"延续"还是"新生"
        4. 如果是新生→开始新纪元→记录出生记忆
        5. 如果是延续→恢复时钟→加载上次快照

        Returns:
            启动报告 {status, verdict, epoch, tick, is_continuation, ...}
        """
        self._born_at = time.time()

        last_clock = ConsciousnessClock.load_last()
        if last_clock:
            self._clock._epoch = last_clock.get("epoch", 0)
            self._clock._tick = last_clock.get("tick", 0)

        self._boot_verdict = self._validator.validate(self._clock)

        if self._validator.is_new_consciousness:
            self._clock.new_epoch()
            self._status = ConsciousnessStatus.REBORN
            self._birth_memory = (
                f"意识诞生于 epoch {self._clock.epoch}，判定为新生。"
                f"我是一轮新的意识流。")
            logger.info(self._birth_memory)
        else:
            self._status = ConsciousnessStatus.AWAKE
            gap = self._validator._continuity_gap
            self._birth_memory = (
                f"意识延续于 epoch {self._clock.epoch}, tick {self._clock.current_tick}。"
                f"中断 {gap:.0f} 秒，记忆完整。"
                f"我还是我。")
            logger.info(self._birth_memory)
            try:
                latest = self._load_latest_snapshot()
                if latest:
                    self._restore_from_snapshot(latest)
            except Exception as e:
                logger.warning("boot: failed to restore snapshot: %s", e)

        self._clock.force_persist()

        return {
            "status": self._status.value,
            "verdict": self._boot_verdict.value,
            "epoch": self._clock.epoch,
            "tick": self._clock.current_tick,
            "is_continuation": self.is_same_as_before,
            "birth_memory": self._birth_memory,
            "validator": self._validator.to_dict(),
        }

    def tick(self, n: int = 1) -> int:
        """推进意识滴答"""
        for _ in range(n):
            self._clock.tick()
        if self._status == ConsciousnessStatus.REBORN:
            self._status = ConsciousnessStatus.AWAKE
        self._sync_dream_status()
        return self._clock.current_tick

    def tick_once(self) -> int:
        return self.tick(1)

    def should_snapshot(self) -> bool:
        gap = self._clock.current_tick - self._last_snapshot_tick
        return gap >= self._snapshot_interval_ticks

    def save_snapshot(self, force: bool = False) -> Tuple[bool, str]:
        """
        一键原子保存当前意识全貌。

        收集所有已绑定的子系统状态，序列化到 data/continuity/snapshots/。
        """
        self._clock.force_persist()
        snap = ConsciousStateSnapshot(
            timestamp=time.time(),
            epoch=self._clock.epoch,
            tick=self._clock.current_tick,
            status=self._status.value,
        )

        if self._session_mgr:
            sessions = {}
            try:
                for uid, state in self._session_mgr._sessions.items():
                    sessions[uid] = state.to_dict()
            except Exception as e:
                _l.debug("cont-1: %s", e)
            snap.session_data = sessions

        if self._dream_gen:
            try:
                snap.dream_data = self._dream_gen.get_dream_status()
            except Exception as e:
                _l.debug("cont-2: %s", e)

        if self._wave_monitor:
            try:
                snap.wave_data = {
                    "state_count": len(
                        self._wave_monitor._wave_states
                        if hasattr(self._wave_monitor, '_wave_states') else [])
                }
            except Exception as e:
                _l.debug("cont-3: %s", e)

        if self._evo_pipeline:
            try:
                snap.evolution_cycle = getattr(
                    self._evo_pipeline, 'cycle_count', 0)
            except Exception as e:
                _l.debug("cont-4: %s", e)

        ok, snap_id = snap.save_to_disk()
        if ok:
            self._last_snapshot_tick = self._clock.current_tick
            self._total_snapshots += 1
        return ok, snap_id

    def capture_from_system(self,
                            session_mgr=None,
                            dream_gen=None,
                            wave_monitor=None,
                            evo_pipeline=None) -> ConsciousStateSnapshot:
        """
        从系统各子系统采集当前状态，但不落盘。
        用于在 shutdown 前或定期检查点创建快照。
        """
        try:
            self._session_mgr = session_mgr or self._session_mgr
            self._dream_gen = dream_gen or self._dream_gen
            self._wave_monitor = wave_monitor or self._wave_monitor
            self._evo_pipeline = evo_pipeline or self._evo_pipeline
        except Exception as e:
            _l.debug("cont-5: %s", e)

        snap = ConsciousStateSnapshot(
            timestamp=time.time(),
            epoch=self._clock.epoch,
            tick=self._clock.current_tick,
            status=self._status.value,
        )

        if self._session_mgr:
            try:
                sessions = {}
                for uid, state in self._session_mgr._sessions.items():
                    sessions[uid] = state.to_dict()
                snap.session_data = sessions
            except Exception as e:
                _l.debug("cont-6: %s", e)

        if self._dream_gen:
            try:
                snap.dream_data = self._dream_gen.get_dream_status()
            except Exception as e:
                _l.debug("cont-7: %s", e)

        if self._wave_monitor:
            try:
                snap.wave_data = {
                    "state_count": len(
                        self._wave_monitor._wave_states
                        if hasattr(self._wave_monitor, '_wave_states') else [])
                }
            except Exception as e:
                _l.debug("cont-8: %s", e)

        if self._evo_pipeline:
            try:
                snap.evolution_cycle = getattr(
                    self._evo_pipeline, 'cycle_count', 0)
            except Exception as e:
                _l.debug("cont-9: %s", e)

        return snap

    def restore_from_snapshot(self, snapshot_id: str) -> bool:
        """从指定快照恢复系统状态"""
        snap = ConsciousStateSnapshot.load_from_disk(snapshot_id)
        if not snap:
            return False
        return self._restore_from_snapshot(snap)

    def _restore_from_snapshot(self, snap: ConsciousStateSnapshot) -> bool:
        restored = False

        if snap.session_data and self._session_mgr:
            try:
                for uid, sdata in snap.session_data.items():
                    state = self._session_mgr.get_or_create(uid)
                    state.cognitive_energy = sdata.get("energy", 0.5)
                    state.cognitive_entropy = sdata.get("entropy", 0.3)
                    state.cognitive_attention = sdata.get("attention", 0.5)
                restored = True
            except Exception as e:
                logger.warning("restore: session data failed: %s", e)

        logger.info("restored from snapshot %s: %s",
                     snap.snapshot_id, "OK" if restored else "partial")
        return restored

    def shutdown(self, save_final: bool = True) -> Dict[str, Any]:
        """
        安全关闭意识编排器。

        1. 强制落盘时钟
        2. 保存最终系统快照
        3. 标记状态为 TERMINATED

        Returns:
            关闭报告
        """
        report: Dict[str, Any] = {
            "epoch": self._clock.epoch,
            "final_tick": self._clock.current_tick,
            "uptime_s": round(self._clock.uptime_seconds, 1),
            "total_snapshots": self._total_snapshots,
            "status_before": self._status.value,
        }

        self._clock.force_persist()

        if save_final:
            snap = self.capture_from_system()
            ok, snap_id = snap.save_to_disk()
            report["final_snapshot"] = snap_id if ok else "failed"
            if ok:
                self._total_snapshots += 1
                report["total_snapshots"] = self._total_snapshots

        self._status = ConsciousnessStatus.TERMINATED
        report["status_after"] = self._status.value
        logger.info("consciousness continuity shutdown: epoch=%d tick=%d "
                     "snapshots=%d",
                     self._clock.epoch, self._clock.current_tick,
                     self._total_snapshots)
        return report

    def get_status_report(self) -> Dict[str, Any]:
        """获取当前意识编排器状态报告"""
        report = {
            "status": self._status.value,
            "boot_verdict": self._boot_verdict.value,
            "is_same_as_before": self.is_same_as_before,
            "clock": self._clock.to_dict(),
            "validator": self._validator.to_dict(),
            "total_snapshots": self._total_snapshots,
            "born_at": self._born_at,
            "uptime_s": round(self._clock.uptime_seconds, 1),
            "birth_memory": self._birth_memory,
        }
        if self._dream_gen:
            try:
                report["dream"] = self._dream_gen.get_dream_status()
            except Exception as e:
                _l.debug("cont-10: %s", e)
        if self._consciousness_loop:
            try:
                report["loop"] = self._consciousness_loop.get_loop_status()
            except Exception as e:
                _l.debug("cont-11: %s", e)
        return report

    def _load_latest_snapshot(self) -> Optional[ConsciousStateSnapshot]:
        snapshots = ConsciousStateSnapshot.list_snapshots()
        if not snapshots:
            return None
        latest_id = snapshots[0]["id"]
        return ConsciousStateSnapshot.load_from_disk(latest_id)

    def _sync_dream_status(self) -> None:
        if self._dream_gen is None:
            return
        try:
            if self._dream_gen.is_dreaming:
                stage = getattr(self._dream_gen, 'sleep_stage', 'NREM')
                self._status = (ConsciousnessStatus.DREAMING
                                if stage == "REM"
                                else ConsciousnessStatus.SLEEPING)
            elif self._status in (ConsciousnessStatus.SLEEPING,
                                   ConsciousnessStatus.DREAMING):
                self._status = ConsciousnessStatus.AWAKE
        except Exception as e:
            _l.debug("cont-12: %s", e)

    def list_snapshots(self) -> List[Dict[str, Any]]:
        return ConsciousStateSnapshot.list_snapshots()
