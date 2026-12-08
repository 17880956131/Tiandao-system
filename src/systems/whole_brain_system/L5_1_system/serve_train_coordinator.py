# -*- coding: utf-8 -*-
"""
训练-服务协作调度器（魄侧）— Phase 10-补丁38

用户核心问题："一边服务、一边训练、一边学习，会不会冲突？"
答案：冲突真实存在（CPU 争用 / 权重不一致 / 状态共享），解法=训练与服务分离
+ 权重热切换周期同步 + 分时调度。本模块实现缺失的"协作调度器"一环。

魂魄体分工（SYSTEM_TREE_ARCHITECTURE.md v3.0）：
  魂 = 想什么：训练引擎（run_unified_step）、热切换（权重细节归魂）
  魄 = 怎么跑：分时调度、交互让位、同步节奏、节流、安全
  体 = 硬件层：推理/交互入口（魄采集交互标记）

本模块（魄侧，与 autonomous_loop.py 同层）职责：
  - 后台线程按 interval_s 循环 tick
  - 每 tick：用户交互让位（服务优先）→ 空闲窗口训练 train_steps_per_tick 步
    （步间检查交互让位，可中断）→ 累计 switch_after_steps 步触发权重热切换
  - 优先级：服务优先——训练可被交互打断
  - L8：训练引擎不可用 → 循环停用不 crash；热切换不可用 → 只训练不同步
  - L13：get_activation_report（tick/train/deferred/switch 统计）

边界原则：
  1. 魄不产生意图/不碰权重细节：训练步委托 run_unified_step，同步委托热切换
  2. 训练数据由引擎数据源实时取批（RealtimeTrainingData 四源），魄不注入
  3. 与批量重训不并存：协调器启用即替代批量训练（本机持续学习范式）
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_0_engines.hardware.compute_abstraction import get_backend_api  # [P502-v8] 驱动API抽象：禁直调 torch.xpu/cuda
from common.L4_0_engines.infra.scheduler_arbitration import SchedulerArbitration
from .serve_train_coordinator_dataset_mixin import ServeTrainCoordinatorDatasetMixin  # [P873] 真实数据集接入训练循环
from .serve_train_coordinator_orchestrator_mixin import ServeTrainCoordinatorOrchestratorMixin  # [P874] 真训练：编排器接入
from .serve_train_coordinator_checkpoint_prune_mixin import ServeTrainCoordinatorCheckpointPruneMixin  # [P888] checkpoint 保留上限

logger = logging.getLogger("ServeTrainCoordinator")

_LEGACY_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "serve_train_coordinator.yaml",
)

# P327: 优先走配置路由（配置文件已迁移到 configs/systems/）；
# 路由返回绝对路径，不存在时降级为旧根目录相对路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _DEFAULT_CONFIG_PATH = _get_cfg("serve_train_coordinator", required=False) or _LEGACY_CONFIG_PATH
except Exception:  # noqa: BLE001 — 路由不可用时保留旧路径降级
    _DEFAULT_CONFIG_PATH = _LEGACY_CONFIG_PATH

# [P500] 调度仲裁配置路径（引擎层 infra，独立配置文件）
_ARB_LEGACY_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "common", "infra", "scheduler_arbitration.yaml",
)
try:
    _ARB_CONFIG_PATH = _get_cfg("scheduler_arbitration", required=False) or _ARB_LEGACY_CONFIG_PATH
except Exception:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _ARB_CONFIG_PATH = _ARB_LEGACY_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("coordinator", {}) or {})
    except Exception as e:
        logger.warning("训练-服务协调器配置加载失败（用缺省）: %s", e)
    return {}


class ServeTrainCoordinator(ServeTrainCoordinatorDatasetMixin, ServeTrainCoordinatorOrchestratorMixin, ServeTrainCoordinatorCheckpointPruneMixin, BaseSingleton):
    """训练-服务协作调度器（魄侧单例）— 分时/优先级/权重同步节奏/L8/L13"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))
        # [运行拓扑单一决策点] 主载体=SelfEvolvingOrchestrator(配置 topology.active_carrier):
        # active_carrier!=serve_train 时本协调器自动不启训练 tick(纯备/降级), 避免双驱动竞争。
        self.active_carrier = "self_evolving"
        self._carrier_decision: Optional[str] = None
        try:
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as _f:
                _topo = (yaml.safe_load(_f) or {}).get("topology", {}) or {}
            self.active_carrier = str(_topo.get("active_carrier", "self_evolving"))
        except Exception as _e:
            logger.warning("训练-服务协调器: 载体决策读取失败(用 self_evolving): %s", _e)
        if self.active_carrier != "serve_train":
            self.enabled = False
            self._carrier_decision = (
                f"主载体={self.active_carrier} → 本协调器降级(纯备,不启训练tick)")
        self.interval_s = float(cfg.get("interval_s", 10))
        self.train_steps_per_tick = int(cfg.get("train_steps_per_tick", 5))
        self.switch_after_steps = int(cfg.get("switch_after_steps", 20))
        self.defer_after_interaction_s = float(cfg.get("defer_after_interaction_s", 30))
        self.phase = str(cfg.get("phase", "core_language"))

        # 运行态属性先初始化（enabled=false 时报告也应可读）
        self._trainer: Any = None
        self._hot_switcher: Any = None
        self._thread: Optional[threading.Thread] = None
        # [P907] 训练准入后置：P895-b 拦截后待命 watchdog 线程 + 重测参数
        self._standby_thread: Optional[threading.Thread] = None
        self.standby_retry_s = float(cfg.get("standby_retry_s", 30))
        self.standby_threshold = float(cfg.get("standby_threshold", 0.62))
        # [P1035 §36] 准入判据：百分比门→绝对 GB 门（配置驱动）。
        # standby_threshold(0.62) 数值锁死不动，语义降级为装配后/运行期硬崩保护。
        self.admission_required_free_gb = float(cfg.get("admission_required_free_gb", 4.0))
        self._danger_free_gb = self._read_danger_free_gb()
        # [P1035 §36] 准入期读 P881 optimizer 治理配置（纯配置，不依赖 engine）：
        # freeze_components 非空=已声明训练范围裁剪→走绝对 GB 门；
        # 为空=全量活动→准入退回 standby_threshold 百分比硬门，绝不放行撞红线。
        self._p881_policy = self._read_p881_policy_config()
        self._has_clip = bool(self._p881_policy.get("freeze_components"))
        self._stop_evt = threading.Event()
        self._last_interaction_at = 0.0
        self._steps_since_switch = 0
        self._total_trained_steps = 0  # [2026-08-21 训练配额] 累计训练步数（跨 tick）
        # [P464 训练日志] 最近 N 条 tick loss 历史（供 /console 训练日志面板 + 可观测）
        import collections
        self._loss_history: "collections.deque[dict]" = collections.deque(maxlen=40)
        self._last_loss: Optional[float] = None
        # [执行 A 2026-08-17 全脑统筹] orchestrator 运行时接入标记：
        # 系统装配顺序（协调器早于 SelfEvolvingOrchestrator）→ 训练 tick 前
        # 动态探测注入，成功即置位（避免每 tick 重复探测）。
        self._orch_attached = False
        # [P489 推理相位] 感知特征提取→非文字推理→痕迹→回流（配置 inference_phase.enabled 控制）
        # 注意：_load_config 只返回 coordinator 段 → 顶层 inference_phase 需单独读取。
        _inf_phase: Dict[str, Any] = {}
        try:
            if os.path.exists(_DEFAULT_CONFIG_PATH):
                with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as _f:
                    _inf_phase = (yaml.safe_load(_f) or {}).get("inference_phase", {}) or {}
        except Exception as _e:
            logger.debug("训练-服务协调器: 推理相位配置读取失败: %s", _e)
        self._inference_enabled = bool(_inf_phase.get("enabled", False))
        self._inference_logged = False
        self._call_stats = {"tick": 0, "deferred": 0, "train": 0, "skipped": 0,
                            "switch": 0, "engine_unavailable": 0}

        # [P500] 调度仲裁 + 状态转移规则（引擎层，配置驱动默认关；调度决策辅助，
        # 不改现有分时行为——启用时 winner 非 train 则让位，train 复用现有训练循环）
        self._arbitration: Any = None
        try:
            _arb_cfg: Dict[str, Any] = {}
            if os.path.exists(_ARB_CONFIG_PATH):
                with open(_ARB_CONFIG_PATH, "r", encoding="utf-8") as _f:
                    _arb_cfg = (yaml.safe_load(_f) or {}).get(
                        "scheduler_arbitration", {}) or {}
            self._arbitration = SchedulerArbitration(_arb_cfg)
            if self._arbitration.enabled:
                logger.info("[调度仲裁] 已装配: candidates=%s states=%s",
                            list(self._arbitration.candidates.keys()),
                            self._arbitration.states)
        except Exception as e:
            self._arbitration = None
            logger.debug("[调度仲裁] 装配降级: %s", e)

        # [P907 §7.4 修复] 训练准入完全后置到后台 watchdog：
        # 旧逻辑在 _on_init 内同步调 _init_trainer()（~20s 引擎构造，与
        # _p630_prewarm 后台线程竞争 WholeBrainTrainer 单例）。g 轮实测：
        # 该调用被并发预热阻塞/交错，_on_init 既未走完也未抛异常（无 traceback），
        # standby watchdog 从未启动 → 半初始化单例残留（ok=False /
        # failed_reason=None，L87-88 初值），被 start.py 兜底读到即"未启用: None"。
        # 现改为：_on_init 不阻塞，直接进后台 watchdog；watchdog 线程立即首次
        # 尝试 _init_trainer()（不等 standby_retry_s），成功即置 ok=True 并自启
        # tick 线程；失败（内存高/引擎未就绪）每 standby_retry_s 重测。
        # 任何失败路径 failed_reason 都有值，不再漏 None。
        if not self.enabled:
            self.failed_reason = "coordinator.enabled=false（默认关闭，安全）"
            logger.warning("训练-服务协调器未启用（默认关闭）")
            return

        # enabled=True：先给一个非 None 占位原因，再交给后台 watchdog 真正准入。
        self.failed_reason = "协调器后台准入中（P907 watchdog 首次尝试 _init_trainer）"
        self._start_standby_retry()

    # ── 懒加载 ──

    def _read_danger_free_gb(self) -> float:
        """[P1035 §36] 读 growth_policy.yaml hardware.danger_free_gb（默认 2.0）。

        走 config_router；路由不可达则按相对路径兜底。读不到/异常一律回退 2.0
        （与 growth_policy.yaml:55 既有口径一致），不阻断协调器初始化。"""
        try:
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path as _gcp)
                _p = _gcp("growth_policy", required=False)
            except Exception:  # noqa: BLE001 — 路由不可达→相对路径兜底
                _p = None
            if not _p or not os.path.exists(_p):
                # 相对项目根：本文件 src/systems/whole_brain_system/L5_1_system/ → 上5级
                _root = os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
                _p = os.path.join(_root, "configs", "systems", "architecture",
                                  "growth_policy.yaml")
            if os.path.exists(_p):
                with open(_p, "r", encoding="utf-8") as _f:
                    _hw = (yaml.safe_load(_f) or {}).get("hardware", {}) or {}
                _v = _hw.get("danger_free_gb")
                if _v is not None:
                    return float(_v)
        except Exception as _e:  # noqa: BLE001
            logger.debug("[P1035] danger_free_gb 读取失败(用默认2.0): %s", _e)
        return 2.0

    def _read_p881_policy_config(self) -> dict:
        """[P1035 §36] 准入期读 P881 optimizer 治理配置（纯配置读，不依赖 engine）。

        与 training_step_mixin._p881_read_optimizer_policy 同口径：走 config_router
        读 services_training_features_training_features，兼容 training_features.optimizer
        与顶层 optimizer 两种嵌套；仅当含 trainable_groups/freeze_components 才返回。
        异常/全缺 → 空 dict（=视为未裁剪，准入退回百分比硬门，保守不放行）。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            data = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
        except Exception as _e:  # noqa: BLE001
            logger.debug("[P1035] P881 治理配置读取失败(视为未裁剪): %s", _e)
            return {}
        if not isinstance(data, dict):
            return {}
        tf = data.get("training_features", {})
        opt = None
        if isinstance(tf, dict) and isinstance(tf.get("optimizer"), dict):
            opt = tf["optimizer"]
        elif isinstance(data.get("optimizer"), dict):
            opt = data["optimizer"]
        if opt and ("trainable_groups" in opt or "freeze_components" in opt):
            return opt
        return {}

    def _start_standby_retry(self) -> None:
        """[P907] 训练准入后置：P895-b 拦截后进入待命，后台 watchdog 定时重测。
        系统已用 < standby_threshold（红线 65% 预留训练 tick 余量）→ 重试
        _init_trainer 成功 → 自动启动训练线程。daemon 随主进程退出；任何异常
        不 crash（L8 降级）。"""
        if (getattr(self, "_standby_thread", None) is not None
                and self._standby_thread.is_alive()):
            return  # 已在待命重试中
        logger.info(
            "训练-服务协调器进入待命: %s（P907 后置准入，每 %.0fs 重测）",
            self.failed_reason or "内存未达标", self.standby_retry_s)

        def _standby_loop():
            # [P907] 首次立即尝试（不等 standby_retry_s）：引擎预热通常在 post_init
            # 后 20s 内完成，start.py 兜底在 ~26s 后读 ok，需在此之前完成激活。
            self._try_activate_once()
            while not self._stop_evt.is_set():
                time.sleep(self.standby_retry_s)
                if self.ok and self._thread is not None and self._thread.is_alive():
                    break  # 训练线程已启动
                self._try_activate_once()

        self._standby_thread = threading.Thread(target=_standby_loop, daemon=True,
                                                name="serve_train_standby")
        self._standby_thread.start()

    def _try_activate_once(self) -> bool:
        """[P907 §7.4] 后台 watchdog 单次激活尝试：内存达标 → _init_trainer() →
        置 ok=True 并自启 tick 线程。任何异常都落 failed_reason（不再漏 None）。
        成功返回 True，失败返回 False。"""
        try:
            if self.ok and self._thread is not None and self._thread.is_alive():
                return True  # 已激活，幂等
            # 内存门禁（与 P895-b 同口径 GlobalMemoryStatusEx）
            try:
                import ctypes
                class _MSB(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                _msb = _MSB()
                _msb.dwLength = ctypes.sizeof(_MSB)
                if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_msb)):
                    self.failed_reason = "内存探测失败（GlobalMemoryStatusEx），下次重测"
                    return False
                _used = _msb.dwMemoryLoad / 100.0
                _avail_gb = _msb.ullAvailPhys / (1024 ** 3)  # [P1035 §36] 绝对GB口径
            except Exception as _e:  # noqa: BLE001
                self.failed_reason = f"内存探测异常: {_e}，下次重测"
                return False
            # [P1035 §36] 准入闸分两路（门保护"准入后能否持续跑"，非"准入那一下"）：
            #  - 已声明训练范围裁剪（P881 freeze_components 非空）：绝对 GB 门
            #      avail >= max(admission_required_free_gb, danger_free_gb)
            #  - 未裁剪/全量（freeze_components 空）：退回 standby_threshold(0.62)
            #      百分比硬门——全量活动仍按旧口径保护，绝不放行撞红线。
            if self._has_clip:
                _required_gb = max(self.admission_required_free_gb, self._danger_free_gb)
                if _avail_gb < _required_gb:
                    self.failed_reason = (
                        f"准入拒绝(裁剪路径): avail={_avail_gb:.2f}GB "
                        f"required={_required_gb:.2f}GB danger={self._danger_free_gb:.2f}GB "
                        f"used={_used*100:.1f}%（P1035 绝对GB门，每 "
                        f"{self.standby_retry_s:.0f}s 重测）")
                    logger.warning("训练-服务协调器: %s", self.failed_reason)
                    return False
                logger.info(
                    "[P1035] 准入放行(裁剪路径): avail=%.2fGB required=%.2fGB "
                    "danger=%.2fGB used=%.1f%%",
                    _avail_gb, _required_gb, self._danger_free_gb, _used * 100)
            else:
                # 全量路径：保留原百分比硬门（standby_threshold 数值不动）
                if _used >= self.standby_threshold:
                    self.failed_reason = (
                        f"准入拒绝(全量路径): used={_used*100:.1f}% ≥ "
                        f"{self.standby_threshold*100:.0f}% avail={_avail_gb:.2f}GB "
                        f"（P1035 全量百分比硬门，每 {self.standby_retry_s:.0f}s 重测）")
                    logger.warning("训练-服务协调器: %s", self.failed_reason)
                    return False
                logger.info(
                    "[P1035] 准入放行(全量路径): used=%.1f%% < %.1f%% avail=%.2fGB",
                    _used * 100, self.standby_threshold * 100, _avail_gb)
            if not self._init_trainer():
                return False  # failed_reason 已由 _init_trainer 设置
            self.ok = True
            logger.info(
                "训练-服务协调器待命转启用: used=%.1f%% avail=%.2fGB（P1035 准入）",
                _used * 100, _avail_gb)
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="serve_train_coordinator")
            self._thread.start()
            return True
        except Exception as e:  # noqa: BLE001 — L8 兜底：异常落 failed_reason，不漏 None
            self.failed_reason = f"协调器后台激活异常: {e}"
            logger.warning("训练-服务协调器: %s", self.failed_reason)
            return False

    def _init_trainer(self) -> bool:
        # [P895-b] 装配前内存护栏（P484 护栏前置，补 prewarm 盲区）：
        # P895 事故：装配期无拦截，内存 21.2→29.2GB 击穿红线后才被动停止。
        # 装配前系统可用 < 3GB（与 P484-2 低水位一致）→ 拒绝初始化，防 OOM。
        try:
            import ctypes
            class _MSE_pre(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            _mse_pre = _MSE_pre()
            _mse_pre.dwLength = ctypes.sizeof(_MSE_pre)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_mse_pre)):
                _avail_gb = _mse_pre.ullAvailPhys / (1024 ** 3)
                if _avail_gb < 3.0:
                    self.failed_reason = (
                        f"装配前内存低水位（可用 {_avail_gb:.1f}GB < 3GB），"
                        "拒绝初始化（P895-b 护栏）")
                    logger.warning("训练-服务协调器: %s", self.failed_reason)
                    return False
        except Exception as e:
            logger.debug("_init_trainer 操作失败: %s", e)  # 内存探测失败不阻断（L8 降级）
        try:
            # [P463 修复] 用 P406 唯一入口 get_whole_brain_trainer（WholeBrainTrainer），
            # 替代此前裸 WholeBrainTrainingEngine()（缺统一配置属性，P462 已证不完整）。
            from whole_brain.training import get_whole_brain_trainer
            # [执行 A 2026-08-17 全脑统筹] 构造时不传 orchestrator：
            # 系统装配顺序协调器早于主驱动，此处必未就绪 → 由 _attach_orchestrator
            # 在训练 tick 前动态探测注入（接入后全脑前向每 forward_interval 步触发）。
            eng = get_whole_brain_trainer()
            if not eng.load_config():
                self.failed_reason = "训练引擎配置加载失败"
                logger.warning("训练-服务协调器: %s", self.failed_reason)
                return False
            # [P871] switch_phase 缺失 L8 降级：WholeBrainTrainingEngine 动态策略
            # Mixin 列表（_STRATEGY_MIXIN_CLASSES）未含 BuildOptimizerMixin（课程
            # 阶段切换 switch_phase）——此前此处直接调用致协调器整体不可用，热切换
            # 触发链（_sync_weights → check_and_switch）从未执行。降级：跳过阶段
            # 切换不阻断启用（load_config 已设默认阶段）；switch_phase 缺失本身
            # 是策略装配缺口，另行治理，不作为协调器可用性前提。
            if not hasattr(eng, "switch_phase"):
                logger.warning("训练-服务协调器: switch_phase 不可用（策略 Mixin 缺失）——跳过课程阶段切换（L8 降级）")
            elif not eng.switch_phase(self.phase):
                self.failed_reason = f"未知训练相位: {self.phase}"
                logger.warning("训练-服务协调器: %s", self.failed_reason)
                return False
            self._trainer = eng
            # [P907 §7.4] 懒构建补齐：lazy_build=true 时装配期 prewarm/bootstrap/Phase4a
            # 均不构造训练器，本协调器准入激活是首次 get_whole_brain_trainer()——此时
            # 单例刚 __init__（已 load_config→注册组件+反量化标准语言），但统一优化器未建。
            # 仅在尚无优化器时补建（非懒模式 prewarm 已建→跳过，幂等不重复）。
            try:
                if (getattr(eng, "optimizer", None) is None
                        and hasattr(eng, "build_unified_optimizer")):
                    eng.build_unified_optimizer()
                    logger.info("[P907] 协调器准入激活：懒构造训练器统一优化器已补建")
            except Exception as _opt_e:  # noqa: BLE001 — L8 降级不阻断启用
                logger.warning("[P907] 懒构造训练器统一优化器补建失败(不阻断启用): %s",
                               str(_opt_e)[:120])
        except Exception as e:
            self.failed_reason = f"训练引擎不可用: {e}"
            logger.warning("训练-服务协调器: %s", self.failed_reason)
            return False

        # 权重热切换（可选，L8：不可用 → 只训练不同步）
        try:
            from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher
            self._hot_switcher = WeightHotSwitcher.get_instance()
        except Exception as e:
            logger.warning("训练-服务协调器: 热切换不可用（只训练不同步）: %s", e)
            self._hot_switcher = None

        # [P893 R7] 启动期世代承接（一次性，装配完成 + 训练开始前）：
        # 运行期热切换被 P164 训练模式保护整体跳过（is_training_mode 恒 True），
        # 世代分片因此从未进入任何实例。此处直接走 brain_region_experts 源承接
        # 最近世代；P690 首次训练步会以 trainable_live（更鲜）覆盖同键 → 不会回退。
        if self._hot_switcher is not None:
            try:
                _br_ok = self._hot_switcher._apply_brain_region_source(None, None, None)
                _br_last = getattr(self._hot_switcher, "_bre_last_apply", None) or {}
                logger.info("[P893] 启动期世代承接: %s generation=%s task_mode=%s 组件=%s",
                            "成功" if _br_ok else "无可用世代",
                            _br_last.get("generation"), _br_last.get("task_mode"),
                            _br_last.get("components_applied"))
            except Exception as _br_e:  # noqa: BLE001 — L8
                logger.warning("[P893] 启动期世代承接失败(L8 保留原权重): %s", _br_e)

        # [P1035 §36] 装配后自保 + P881 三件套前置（降级存活线：把全脑砍到这台机器
        # 能实际跑起来的训练范围，不是"省内存装全脑"）。装配完成（get_whole_brain_trainer
        # + build_unified_optimizer）后立刻对 freeze_components 名单组件冻结+offload，
        # 释放常驻；再重测 free。offload 后 free 仍 < danger_free_gb → 降级待命
        # （不训练但不崩，绝不 raise）。
        _eng = getattr(self, "_trainer", None)
        if (_eng is not None and hasattr(_eng, "_p881_read_optimizer_policy")
                and hasattr(_eng, "_p881_freeze_and_offload")):
            try:
                import ctypes as _ct_p
                class _MFz(_ct_p.Structure):
                    _fields_ = [
                        ("dwLength", _ct_p.c_ulong), ("dwMemoryLoad", _ct_p.c_ulong),
                        ("ullTotalPhys", _ct_p.c_ulonglong), ("ullAvailPhys", _ct_p.c_ulonglong),
                        ("ullTotalPageFile", _ct_p.c_ulonglong), ("ullAvailPageFile", _ct_p.c_ulonglong),
                        ("ullTotalVirtual", _ct_p.c_ulonglong), ("ullAvailVirtual", _ct_p.c_ulonglong),
                        ("ullAvailExtendedVirtual", _ct_p.c_ulonglong),
                    ]

                def _probe_free():
                    try:
                        _m = _MFz()
                        _m.dwLength = _ct_p.sizeof(_MFz)
                        if _ct_p.windll.kernel32.GlobalMemoryStatusEx(_ct_p.byref(_m)):
                            return (_m.ullAvailPhys / (1024 ** 3),
                                    _m.dwMemoryLoad / 100.0)
                    except Exception as e:
                        logger.debug("_probe_free 操作失败: %s", e)
                    return -1.0, -1.0

                _free_before, _ = _probe_free()
                logger.info("[P1035] P881 offload 前 free=%.2fGB", _free_before)
                _pol = _eng._p881_read_optimizer_policy() or self._p881_policy or {}
                _fzn = _pol.get("freeze_components", []) or []
                _on = bool(_pol.get("offload_frozen", False))
                _omin = int(_pol.get("offload_min_params", 1_000_000))
                _eng._p881_freeze_and_offload(_eng, _fzn, _on, _omin)
                _free_after, _used_after = _probe_free()
                logger.info("[P1035] P881 offload 后 free=%.2fGB used=%.1f%%",
                            _free_after, _used_after * 100)
                if 0.0 <= _free_after < self._danger_free_gb:
                    self.failed_reason = (
                        f"装配后内存仍低于危险线（P881 offload 后 "
                        f"free={_free_after:.2f}GB < danger={self._danger_free_gb:.2f}GB），"
                        "降级待命（不训练但不崩）")
                    logger.warning("训练-服务协调器: %s", self.failed_reason)
                    return False
            except Exception as _p881e:  # noqa: BLE001 — L8：P881 异常不阻断启用
                logger.warning("[P1035] P881 冻结+offload 异常(不阻断启用): %s",
                               str(_p881e)[:120])

        # [P1035 §36] 装配后硬崩保护（分路径，避免把刚放行的裁剪路径重新拒掉）：
        #  - 全量路径（freeze_components 空）：沿用 standby_threshold(0.62) 百分比硬线，
        #    它本就是给全量算法活动校准的，数值不动。
        #  - 裁剪路径（P881 freeze_components 非空）：硬线=上面的 danger_free_gb 绝对线
        #    （已在本函数前段判过）。此处若再用百分比，会把「降级存活线」按「全量口径」
        #    否掉——实测现场 used≈80%，等于准入放行后立刻回滚，改动失效。
        if self._has_clip:
            return True
        try:
            import ctypes
            class _MSE_post(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            _mse_post = _MSE_post()
            _mse_post.dwLength = ctypes.sizeof(_MSE_post)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_mse_post)) and _mse_post.ullTotalPhys:
                _used_pct = _mse_post.dwMemoryLoad / 100.0
                _avail_post = _mse_post.ullAvailPhys / (1024 ** 3)
                if _used_pct >= self.standby_threshold:
                    self.failed_reason = (
                        f"装配后内存 {_used_pct*100:.1f}% ≥ "
                        f"{self.standby_threshold*100:.0f}%（P1035 硬崩保护, "
                        f"avail={_avail_post:.2f}GB），降级待命")
                    logger.warning("训练-服务协调器: %s", self.failed_reason)
                    return False
        except Exception as e:
            logger.debug("_init_trainer 操作失败: %s", e)  # L8 降级
        return True

    # ── 运行控制（魄侧服务接口） ──

    def start(self) -> Dict[str, Any]:
        if not self.ok:
            return {"ok": False, "reason": self.failed_reason or "协调器不可用"}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True, "already_running": True}
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="serve_train_coordinator")
        self._thread.start()
        logger.info("训练-服务协调器已启动（tick 间隔 %.0fs）", self.interval_s)
        return {"ok": True}

    def stop(self) -> Dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("训练-服务协调器已停止")
        return {"ok": True}

    def mark_interaction(self) -> None:
        """用户交互标记：之后 defer_after_interaction_s 内不训练（服务优先）"""
        self._last_interaction_at = time.time()

    # ── 内部循环 ──

    def _run(self) -> None:
        while not self._stop_evt.wait(self._tick_interval_s()):
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 — L8：单 tick 失败跳过
                logger.warning("训练-服务协调器 tick 失败(跳过): %s", e)

    def _tick_interval_s(self) -> float:
        """[P515] 底座保底降频：任务存在时训练 tick 间隔适度放大（保底，不归零）。

        无任务/调度器未装配 → 恒 self.interval_s（零回归）；L8：import 失败降级原间隔。
        """
        try:
            from common.L4_0_engines.infra.activity_task_scheduler import (
                get_activity_task_scheduler,
            )
            return self.interval_s * get_activity_task_scheduler().interval_scale("train")
        except Exception:  # noqa: BLE001 — L8 降级：调度器不可用不阻断训练节奏
            return self.interval_s

    def _tick(self) -> Dict[str, Any]:
        self._call_stats["tick"] += 1
        # [P485 修复] 内存水位跳步：物理驻留(RSS) 超物理 85% → 本 tick 不训练
        # （装配/训练峰值期暂停训练等内存降；RSS 基准避免虚拟内存换页误判，
        #  私有内存常 > 物理（模型驻留可换页）不代表系统爆）。
        try:
            if sys.platform == "win32":
                # [P515 修复] 去 psutil：GlobalMemoryStatusEx + GetProcessMemoryInfo
                # 直调（psutil 在 Job Object 环境下可触发静默退出，P490 实证；
                # 本 tick 高频运行，是运行期最高频 psutil 雷点之一）。
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                m = MEMORYSTATUSEX()
                m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                    c = PROCESS_MEMORY_COUNTERS()
                    c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                    _rss = None
                    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
                        ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                        ctypes.c_size_t)
                    hself = ctypes.windll.kernel32.GetCurrentProcess()
                    if ctypes.windll.psapi.GetProcessMemoryInfo(
                            hself, ctypes.byref(c), c.cb):
                        _rss = float(c.WorkingSetSize)
                    if m.ullTotalPhys > 0 and _rss \
                            and _rss > m.ullTotalPhys * 0.85:
                        self._call_stats["mem_throttle"] = self._call_stats.get(
                            "mem_throttle", 0) + 1
                        return {"mode": "mem_throttle"}
            else:
                import psutil
                _vm = psutil.virtual_memory()
                _rss = psutil.Process().memory_info().rss
                if _vm.total > 0 and _rss > _vm.total * 0.85:
                    self._call_stats["mem_throttle"] = self._call_stats.get("mem_throttle", 0) + 1
                    return {"mode": "mem_throttle"}
        except Exception as e:
            logger.debug("_tick 操作失败: %s", e)
        # 1. 用户交互让位（服务优先）
        if time.time() - self._last_interaction_at < self.defer_after_interaction_s:
            self._call_stats["deferred"] += 1
            return {"mode": "deferred_user"}
        # [P500] 调度仲裁（引擎层，默认关零回归）：候选环节裁决 winner，
        # winner 非 train → 让位（service/感知优先）；train 复用现有训练循环。
        if self._arbitration is not None and self._arbitration.enabled:
            # [P515-A1] 与任务-活动调度器联动：任务存在时，活动候选（decide/perceive）
            # 进仲裁 blocked 集 → 本 tick 不选活动环节执行（任务优先，消除叠加盲区）；
            # train/service 不受 block（底座保底 + 服务即任务本身）；无任务 → 原行为零回归。
            _blk = None
            try:
                from common.L4_0_engines.infra.activity_task_scheduler import (
                    get_activity_task_scheduler,
                )
                _ats = get_activity_task_scheduler()
                if _ats.task_active():
                    _blk = set(_ats.activity_roles) & set(self._arbitration.candidates.keys())
            except Exception as e:
                logger.debug("_tick 操作失败: %s", e)
            _winner = self._arbitration.arbitrate(blocked=_blk or None)
            if _winner and _winner != "train":
                self._call_stats["arbitrated"] = self._call_stats.get("arbitrated", 0) + 1
                # [P907 §十七] 仲裁让位可观测：坐实 §十六 推断（winner=service 静默阻断）
                logger.info("训练-服务协调器: 仲裁让位 winner=%s blocked=%s（train 未胜出，本 tick 不训练）",
                            _winner, sorted(_blk) if _blk else [])
                return {"mode": "arbitrated", "winner": _winner}
        # [执行 A 2026-08-17 全脑统筹] 训练前动态探测接入系统 orchestrator：
        # 装配晚于协调器 → 首 tick（interval_s 后）orchestrator 必已就绪；
        # 已接入后置位，后续 tick 零开销跳过。
        self._attach_orchestrator()
        # [P489 推理相位] 训练前：感知特征→非文字推理→痕迹→回流（组件未装配则静默跳过）
        self._run_inference_phase()
        # [P892 X3] 语言生成质量采样：standard_language_generate 此前仅定义无消费端，
        # 此处推理相位后按 tick 间隔配置驱动调用（纯观测，no_grad/不 backward/不训练）。
        # 独立 try/except，不复用他线变量；周期 engine.evaluate 由 adaptive_training
        # .maybe_check 闭环承担，本块不重复调用避免双采样。
        try:
            self._run_language_quality_sample()
        except Exception as _lqxe:  # noqa: BLE001 — L8 优雅降级不阻塞训练
            logger.debug("训练-服务协调器: 语言质量采样块异常: %s", str(_lqxe)[:80])
        # [P902] 训练 tick 前：mmap 直挂参数物化（推理态直挂 mmap → 训练前克隆为可训练副本）
        # enabled=false / 无直挂参数时 _p902_get_cfg 短路返回，零开销零回归。
        _p902_orch = getattr(self, "_p902_orch", None)
        if _p902_orch is not None:
            try:
                from common.L4_1_models.matrix.component_registry_mixin import (
                    _p902_get_cfg, p902_materialize_for_training,
                )
                _cfg = _p902_get_cfg()
                if _cfg.get("enabled") and _cfg.get("training_materialize", True):
                    p902_materialize_for_training(_p902_orch.model)
            except Exception as _me:  # noqa: BLE001 — L8
                logger.debug("训练-服务协调器: P902 物化钩子异常: %s", _me)
        # 2. 空闲窗口 → 训练 N 步（步间检查交互让位 + 训练配额，可中断）
        trained = 0
        for _ in range(self.train_steps_per_tick):
            if time.time() - self._last_interaction_at < self.defer_after_interaction_s:
                break  # 训练中交互来了 → 立即让位
            if self._stop_evt.is_set():
                break
            if not self._quota_ok():
                break  # [2026-08-21 训练配额] 步数/时长超限 → 停止本轮训练
            r = self._train_step()
            if r is None:
                break  # 引擎不可用 → 停
            if r.get("mode") == "unavailable":
                break  # [P562] 无真实训练数据 → 本轮停（stats 已计，不空转）
            if r.get("mode") == "orchestrator_skipped":
                # [P908-2] 门控/锁/控制器拒单：合法本步不学。
                # 不计 trained、不 +_total_trained_steps、不触发世代提交/权重落盘
                # （本步无 backward/step，落盘=保存未更新状态=假提交）。
                # 只记 stats 供可观测，循环继续下一批。
                self._call_stats["orchestrator_skipped"] = \
                    self._call_stats.get("orchestrator_skipped", 0) + 1
                continue
            trained += 1
            self._total_trained_steps += 1
            # [P882] 世代提交/权重落盘挂点上移 tick 层：每个成功训练步后统一检查
            # （原挂点只在 _train_via_orchestrator 的 orchestrator_real 分支，placeholder
            # 步恰逢提交点即静默丢失——实证 10 提交点仅 3/10 命中）。placeholder 步由
            # mixin 内顺延到下一真实步提交，不落盘假状态（L6 数据真实性闸门）。
            self._after_train_step_commit(r, self._total_trained_steps)
        self._call_stats["train"] += trained
        # [P902] 训练后对齐 P899 释放点：冷路径参数退回 mmap 映射视图（物化副本回收）
        if trained and _p902_orch is not None:
            try:
                from common.L4_1_models.matrix.component_registry_mixin import (
                    _p902_get_cfg, p902_dematerialize_after_training,
                )
                _cfg = _p902_get_cfg()
                if _cfg.get("enabled") and _cfg.get("training_materialize", True):
                    p902_dematerialize_after_training(_p902_orch.model)
            except Exception as _de:  # noqa: BLE001 — L8
                logger.debug("训练-服务协调器: P902 退还钩子异常: %s", _de)
        self._steps_since_switch += trained
        # 3. 权重同步节奏（累计步数达标 → 热切换，服务下次推理用新权重）
        if trained and self._steps_since_switch >= self.switch_after_steps:
            self._sync_weights()
            self._steps_since_switch = 0
        # [P899 训练后内存释放] 训练段结束 → 释放训练专用缓存（利用推理训练执行间隔：
        # 推理/空闲段保持轻量，tensor_pool≤4GB 等下次训练 tick 惰性重建）。
        self._release_train_caches()
        return {"mode": "trained" if trained else "idle", "steps": trained}

    def _release_train_caches(self) -> None:
        """[P899 训练后内存释放] 训练 tick 结束释放训练专用缓存（推理段轻量）。

        收敛单实例训练推理一体：tick 内推理优先 + 空闲窗口训练。训练段独占的
        纯缓存对象（tensor_pool/text_cache/memory_monitor）推理段不需要——
        置空并 delattr（惰性 _get_* 的 hasattr 检查 → 下次训练自动重建，零逻辑回归）。
        保守边界：kg_learning（跨 tick 学习状态）不释放，避免丢词汇习得进度。
        """
        try:
            import gc
            _target = getattr(self, "_trainer", None)
            if _target is None:
                return
            _released: list = []
            for _attr in ("_tensor_pool", "_text_cache"):
                if hasattr(_target, _attr):
                    _obj = getattr(_target, _attr)
                    if _obj is not None:
                        _clear = getattr(_obj, "clear", None) or getattr(_obj, "reset", None)
                        if callable(_clear):
                            try:
                                _clear()
                            except Exception as e:
                                logger.debug("_release_train_caches 操作失败: %s", e)
                    try:
                        delattr(_target, _attr)  # 删除 → 下次 _get_* 惰性重建
                        _released.append(_attr)
                    except Exception as e:
                        logger.debug("_release_train_caches 操作失败: %s", e)
            _mm = getattr(_target, "_memory_monitor", None)
            if _mm is not None:
                try:
                    _stop = getattr(_mm, "stop", None)
                    if callable(_stop):
                        _stop()
                except Exception as e:
                    logger.debug("_release_train_caches 操作失败: %s", e)
                try:
                    delattr(_target, "_memory_monitor")
                    _released.append("_memory_monitor")
                except Exception as e:
                    logger.debug("_release_train_caches 操作失败: %s", e)
            if _released:
                gc.collect()
                logger.info("训练-服务协调器: [P899] 训练段结束释放训练缓存(%s)，推理段轻量",
                            ",".join(_released))
        except Exception as _e:
            logger.debug("训练-服务协调器: [P899] 缓存释放异常(跳过): %s", _e)

    def _quota_ok(self) -> bool:
        """[2026-08-21 训练配额] 步数/时长上限检查（TrainingQuota，默认关零回归）
        L8：配额组件不可用/异常 → 放行（不阻断训练）。"""
        try:
            from common.L4_0_engines.cognitive.training_quota import TrainingQuota
            q = TrainingQuota.get_instance()
            if q is None or not q.enabled:
                return True
            r = q.check(self._total_trained_steps)
            if r.get("blocked"):
                self._call_stats["quota_blocked"] = self._call_stats.get("quota_blocked", 0) + 1
                logger.warning("训练配额超限，停止本轮训练: %s", r.get("reason"))
                return False
            return True
        except Exception:  # noqa: BLE001 — L8
            return True

    def _exec_memory_degradation(self, reason: str = "") -> None:
        """[P1001] 执行 memory_governance 降级链（原实现只打印建议、无动作）。

        按 assembly_budget.degradation_exec.steps 逐项执行：
          offload      → gc.collect + torch/xpu 缓存清空
          skip_unused  → 置位，后续装配/训练跳过未启用脑区
          reduce_batch → 置批缩减因子，_train_step 截断 batch 第 0 维时消费
        """
        try:
            from common.L5_0_core.memory_governance import _load_assembly_budget
            _ab = _load_assembly_budget()
            _steps = ((_ab.get("degradation_exec") or {}).get("steps") or {})
        except Exception:  # noqa: BLE001 — 配置缺失 → 只做 offload 基础动作
            _steps = {}
        _done = []
        _off = _steps.get("offload") or {}
        if _off.get("enabled", True):
            # [P1001-v2] 原实现 gc 与 empty_cache 共用一个 try 且未 import gc →
            # gc.collect 抛 NameError 被本函数 except 吞掉，offload 记不上账，
            # 降级链"看起来执行了"实则空转（活着≠有效）。改为分项独立执行上报。
            _ok_off = []
            if _off.get("gc_collect", True):
                try:
                    import gc
                    gc.collect()
                    _ok_off.append("gc")
                except Exception as _e:  # noqa: BLE001
                    logger.debug("[P1001] offload gc 异常(跳过): %s", _e)
            if _off.get("empty_cache", True):
                try:
                    get_backend_api("xpu").empty_cache()
                    get_backend_api("cuda").empty_cache()
                    _ok_off.append("cache")
                except Exception as _e:  # noqa: BLE001
                    logger.debug("[P1001] offload cache 异常(跳过): %s", _e)
            if _ok_off:
                _done.append("offload(" + "+".join(_ok_off) + ")")
        _sk = _steps.get("skip_unused") or {}
        if _sk.get("enabled", False):
            self._memory_skip_unused = True
            _done.append("skip_unused")
        _rb = _steps.get("reduce_batch") or {}
        if _rb.get("enabled", False):
            self._memory_batch_factor = max(float(_rb.get("factor", 0.5)), 0.1)
            self._memory_min_batch = int(_rb.get("min_batch", 1))
            _done.append("reduce_batch")
        if _done:
            logger.warning("[P1001] 内存降级链已执行: %s（%s）", _done, reason)

    def _apply_batch_factor(self, batch):
        """[P1001-v2] reduce_batch 执行体（抽成独立方法以便直接单测）。

        按 self._memory_batch_factor 截断 batch 中张量/数组的第 0 维，
        下限 self._memory_min_batch。因子 >=1.0 或非 dict 时原样返回。
        单键截断失败只跳过该键，不中断整批（与原实现等价）。
        """
        _bf = getattr(self, "_memory_batch_factor", 1.0)
        if _bf >= 1.0 or not isinstance(batch, dict):
            return batch
        _mb = getattr(self, "_memory_min_batch", 1)
        for _k, _v in list(batch.items()):
            _shp = getattr(_v, "shape", None)
            if _shp is None or len(_shp) == 0 or _shp[0] <= _mb:
                continue
            _n = max(int(_shp[0] * _bf), _mb)
            if _n >= _shp[0]:
                continue
            try:
                batch[_k] = _v[:_n]
            except Exception as e:
                logger.debug("_apply_batch_factor 操作失败: %s", e)
        return batch

    def _train_step(self) -> Optional[Dict[str, Any]]:
        if self._trainer is None:
            return None
        # [P463 修复] 训练步由 run_unified_step("") 改用 train_step(合成 batch)。
        # 历史根因：run_unified_step 的 e2e 前向依赖 CognitiveMatrixCore._decode_tokens_to_text /
        # compute_end_to_end_loss（768aa141 移出后全项目无 def）→ 返回 None → 协调器 tick 空转。
        # [P752] compute_end_to_end_loss / train_consciousness_step 已恢复到
        #   matrix_e2e_consciousness_mixin（挂回 CognitiveMatrixCore），4 处侧路调用点
        #   （matrix_bridge/dual_camera x2/brain_soul）接回；协调器主训练链仍走
        #   WholeBrainTrainer.train_step（P484 并发流纪律，不建独立训练器）。
        try:
            import torch
            # [P489+P562] 真实数据源优先：感知实时批 > 真实语料批 > 显式 unavailable。
            # 无真实数据（batch=None）→ 不学随机噪声（规则 R）：记录 stats 并
            # 返回 unavailable 标记（协调器本轮停，不把空转当训练步、不置 trainer 停用）。
            batch = self._build_training_batch()
            if batch is None:
                self._call_stats["unavailable"] = \
                    self._call_stats.get("unavailable", 0) + 1
                return {"mode": "unavailable", "steps": 0}
            # [P1001-v2] reduce_batch 降级消费（执行体见 _apply_batch_factor）
            batch = self._apply_batch_factor(batch)
            # [P874 真训练] 优先编排器（unified_forward 真模型 + backward + step），
            # 不可用才降级旧引擎（占位 MSE 算术——如实标注 engine_placeholder，禁假 L6）。
            result = self._train_via_orchestrator(batch)
            if result is None:
                # [P908-2] 仅"真不可用/异常"走旧引擎占位降级：
                # _ensure_language_model 失败 / brain/ids 缺失 / 编排器抛异常。
                result = self._trainer.train_step(batch)
                if isinstance(result, dict):
                    result["mode"] = "engine_placeholder"
            elif result.get("mode") == "orchestrator_skipped":
                # [P908-2] 门控/锁/控制器拒单：合法本步不学，不回落旧引擎、不伪装训练步。
                # result 原样透传，下方日志分支识别 orchestrator_skipped 打诚实措辞。
                pass
            # [P496 词表增长门控] 真实语料 OOV 候选 + 定时原子提交习得新词。
            # 复用 VocabGrowthHook（observe+maybe_learn+decoder 扩容+意识矩阵概念注册），
            # 从 e2e 假死相位解耦接入真实训练循环（词表习得是语言区本能，随训练涌现）。
            self._vocab_gate()
        except Exception as e:
            self._call_stats["engine_unavailable"] += 1
            logger.warning("训练-服务协调器: 训练步失败(引擎停用): %s", e)
            self._trainer = None
            return None
        # [世界模型接入] 训练后用世界模型做预测-校正，预测结果注入训练上下文
        # 形成"训练→预测→验证→再训练"的闭环（想象→预测→验证）
        try:
            from common.L4_0_engines.cognitive.world_model_gateway import WorldModelGateway
            wmg = WorldModelGateway.get_instance()
            # 从训练结果提取状态向量做预测
            if isinstance(result, dict):
                state_vec = result.get("state_vector") or result.get("semantic")
                if state_vec is not None:
                    import numpy as np
                    if hasattr(state_vec, "cpu"):
                        state_vec = state_vec.detach().cpu().numpy()
                    if isinstance(state_vec, np.ndarray):
                        state_vec = state_vec.flatten().tolist()[:64]
                    wm_pred = wmg.predict_correct(
                        current_state=state_vec,
                        action=None,
                        observation=state_vec,
                    )
                    if wm_pred is not None:
                        result["world_model_prediction"] = wm_pred.get("next_state")
                        result["world_model_uncertainty"] = wm_pred.get("uncertainty")
                        self._call_stats["world_model_predict"] = \
                            self._call_stats.get("world_model_predict", 0) + 1
        except Exception as wm_e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 世界模型预测降级: %s", wm_e)
        # [P464 诊断盲区修复] tick 训练埋点：此前 _train_step 成功不打日志，
        # 无法从日志确认运行时持续学习是否真正跑（诊断盲区）。加 INFO 供可观测。
        # [P464 训练日志] 同时记录 loss 历史（deque），供 /console 训练日志面板读取。
        if isinstance(result, dict):
            _total = result.get("total")
            _loss = float(_total) if _total is not None else None
            # [P879-3] tick 归因打点：loss 分量 / batch 来源 / 更新统计。
            # 只读本 tick 真实对象（result / batch / 已缓存 orchestrator），不可得项
            # 如实标 n/a，禁止伪造；纯观测，不改训练语义。L8：打点异常不阻断训练。
            _mode = result.get("mode", "unknown")
            _attr = ""
            try:
                # ── batch 来源 + 样本计数（_source 由各建批函数盖章；语料路径未盖章→unstamped）──
                _src = batch.get("_source") if isinstance(batch, dict) else None
                _bs = None
                if isinstance(batch, dict):
                    for _k in ("input_ids", "labels", "brain_state"):
                        _t = batch.get(_k)
                        if hasattr(_t, "shape") and _t.shape and _t.shape[0]:
                            _bs = int(_t.shape[0])
                            break
                # ── loss 分量 ──
                _comp_parts = []
                _orch = getattr(self, "_uo_orchestrator", None)
                _hist = {}
                if _orch is not None:
                    _lh = getattr(_orch, "_loss_history", None)
                    if _lh and isinstance(_lh[-1], dict):
                        _hist = _lh[-1]
                if _mode == "orchestrator_real":
                    # 编排器：consciousness/aux/ewc/脑区分量在 _loss_history[-1]（train_step
                    # 末尾追加，未跳过步即本步）；lm_loss 标量未透传（orchestrator 未写
                    # ctx["lm_loss_val"]，返回 lm_loss 恒 0）→ n/a 如实标注，不打印死值冒充。
                    for _k, _lbl in (("consciousness_loss", "c"),
                                     ("aux_loss", "aux"),
                                     ("ewc_loss", "ewc")):
                        _v = _hist.get(_k, result.get(_k))
                        if _v is not None:
                            _comp_parts.append("%s=%.4f" % (_lbl, float(_v)))
                    _auxd = _hist.get("aux_details") or {}
                    if isinstance(_auxd, dict) and _auxd:
                        _comp_parts.append("auxd=" + ",".join(
                            "%s:%.3f" % (k, float(v))
                            for k, v in list(_auxd.items())[:4]
                            if isinstance(v, (int, float))))
                    _bc = _hist.get("brain_component_losses") or {}
                    if isinstance(_bc, dict) and _bc:
                        _trained = [k for k, v in _bc.items()
                                    if isinstance(v, (int, float)) and v >= 0]
                        _comp_parts.append("brain=%d/%d" % (len(_trained), len(_bc)))
                    elif result.get("brain_components_trained") is not None:
                        _comp_parts.append(
                            "brain_trained=%s" % result.get("brain_components_trained"))
                    # [P893-9] lm_loss 真值：orchestrator 已在 unified_forward 分支
                    # 写入 ctx["lm_loss_val"]（此前全仓无写入点 → 恒 0.0，故只能标
                    # n/a）。现在读 result 的真值：>0 打印真值；为 0/缺失（前向未跑
                    # 成功或无语言目标）仍标 n/a，不用死值冒充（规则 R）。
                    _lmv = result.get("lm_loss")
                    if isinstance(_lmv, (int, float)) and float(_lmv) > 0.0:
                        _comp_parts.append("lm=%.4f" % float(_lmv))
                    else:
                        _comp_parts.append("lm=n/a(未产出)")
                    # [P1 可观测] 视觉重建损失真值（编排器 vision_recon 分支产出）
                    _vl = result.get("vision_loss")
                    if isinstance(_vl, (int, float)) and float(_vl) > 0.0:
                        _comp_parts.append("vis=%.4f" % float(_vl))
                    else:
                        _vr = result.get("vision_skip_reason")
                        if _vr:
                            _comp_parts.append("vis_skip=%s" % str(_vr)[:40])
                elif _mode == "orchestrator_skipped":
                    # [P908-2] 门控拒单：无 loss 分量、无梯度、无 backward/step。
                    # 不打 c/aux/ewc/brain/lm 分量（本步根本没跑前向），只记 reason。
                    _reason = result.get("reason", "unknown") if isinstance(result, dict) else "unknown"
                    _comp_parts.append("skipped=%s" % _reason)
                else:
                    # engine_placeholder：result 本身即分量表（vision_recon/audio_recon/
                    # lm_loss/cognitive_alignment），无 backward/step。
                    for _k in ("vision_recon", "audio_recon", "lm_loss",
                               "cognitive_alignment"):
                        if isinstance(result.get(_k), (int, float)):
                            _comp_parts.append("%s=%.4f" % (_k, float(result[_k])))
                # ── 更新统计（编排器主优化器：有梯度参数数 + step 后残差梯度 L2，
                # 来源=打点现场遍历 param_groups；clip 已作用，非 clip 前范数）──
                _upd_parts = []
                if _mode == "orchestrator_real" and _orch is not None:
                    _opt = getattr(_orch, "_optimizer", None)
                    if _opt is not None:
                        _tot_p = 0
                        _grad_p = 0
                        _sq = 0.0
                        for _pg in _opt.param_groups:
                            for _p in _pg.get("params", []):
                                if not getattr(_p, "requires_grad", False):
                                    continue
                                _tot_p += 1
                                if _p.grad is not None:
                                    _grad_p += 1
                                    _sq += float(
                                        _p.grad.detach().float().pow(2).sum())
                        _upd_parts.append("grad_params=%d/%d" % (_grad_p, _tot_p))
                        _upd_parts.append("grad_norm=%.4f(post-step)" % (_sq ** 0.5))
                        # [P1 可观测] 视觉组件逐项非零梯度（编排器回传，非整优化器口径）
                        _vg = result.get("vision_grad_params")
                        if _vg:
                            _upd_parts.append("vis_grad=%s" % _vg)
                    else:
                        _upd_parts.append("opt=n/a")
                elif _mode == "orchestrator_skipped":
                    # [P908-2] 门控拒单：本步无 backward/step，不得写 n/a(placeholder)
                    # 冒充——如实写 skipped(reason=...)，与真降级 engine_placeholder 区分。
                    _reason = result.get("reason", "unknown") if isinstance(result, dict) else "unknown"
                    _upd_parts.append("upd=skipped(%s)" % _reason)
                else:
                    _upd_parts.append("upd=n/a(placeholder 无 backward/step)")
                _attr = "[src=%s n=%s] [%s] [%s]" % (
                    _src or "unstamped",
                    _bs if _bs is not None else "?",
                    " ".join(_comp_parts) or "comp=n/a",
                    " ".join(_upd_parts))
            except Exception as _attr_e:  # noqa: BLE001 — L8：打点失败退回原日志
                # P543-包4b: 原 debug 级裸吞 —— 归因打点失败导致 info 日志里 _attr 为空，
                # 运维无法从日志判断每步梯度归属。升级为 warning 并写明降级面。
                logger.warning(
                    "[P543] P879-3 归因打点降级 degraded=attribution_telemetry impact=attr_str_empty err=%s",
                    str(_attr_e)[:200],
                )
                _attr = ""
            # [P908-2] 日志措辞按 mode 区分：门控拒单不是"训练步完成"，不得写
            # "tick 训练步完成 loss=-"冒充；也不写 loss_history（None loss 会污染
            # 质量门控的近期均值）。真降级 engine_placeholder 保持原措辞。
            if _mode == "orchestrator_skipped":
                _reason = result.get("reason", "unknown") if isinstance(result, dict) else "unknown"
                logger.info("训练-服务协调器: tick 门控拒单（reason=%s）——本步未学，无 loss/无 backward/step %s",
                            _reason, _attr)
            else:
                logger.info("训练-服务协调器: tick 训练步完成 loss=%s (累计训练步=%d, mode=%s) %s",
                            "%.2f" % _loss if _loss is not None else "-",
                            self._total_trained_steps,
                            _mode,
                            _attr)
                self._last_loss = _loss
                import time
                self._loss_history.append({
                    "step": self._total_trained_steps,
                    "loss": _loss,
                    "t": time.time(),
                })
        # [P484 修复] 训练循环内存保护：PyTorch allocator 缓存累积 → 私有内存暴涨
        # （实测 36.8GB 超物理 80% 触发优雅停机）。每 10 步释放缓存 + gc；
        # 水位超物理 70% 时强制释放（在 P484 停机阈值前主动降水位）。
        try:
            import gc
            # [P484-2] 系统可用内存低水位保护（三次静默死亡实证：主进程私有内存未达
            # 70% 但系统级可用已耗尽——XPU worker 等多子进程共享物理内存，且 %10 窗口
            # 在主训练步进慢时过长。每步测量一次，可用 < 3GB 立即强制回收）。
            try:
                if sys.platform == "win32":
                    import ctypes

                    class _MS2(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]

                    _ms2 = _MS2()
                    _ms2.dwLength = ctypes.sizeof(_MS2)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_ms2)):
                        _avail_gb = _ms2.ullAvailPhys / (1024 ** 3)
                        if _avail_gb < 3.0:
                            get_backend_api("xpu").empty_cache()
                            get_backend_api("cuda").empty_cache()
                            gc.collect()
                            logger.warning(
                                "训练-服务协调器: 系统可用内存 %.1fGB < 3GB 低水位 → 强制回收缓存",
                                _avail_gb)
                            try:
                                from common.L5_0_core.memory_governance import monitor as _mg2
                                _mg2 = _mg2()
                                if _mg2.get("status") == "critical":
                                    logger.warning(
                                        "训练-服务协调器: 内存超硬上限 %sGB → 降级建议 %s",
                                        _mg2.get("hard_limit_gb"), _mg2.get("degradation"))
                            except Exception as e:
                                logger.debug("_train_step 操作失败: %s", e)
            except Exception as e:
                logger.debug("_train_step 操作失败: %s", e)
            if self._total_trained_steps % 10 == 0:
                # [P502-v8] 驱动 API 抽象：统一走 get_backend_api（内部收敛 empty_cache）
                get_backend_api("xpu").empty_cache()
                get_backend_api("cuda").empty_cache()
                gc.collect()
                try:
                    if sys.platform == "win32":
                        # [P515 修复] 去 psutil：PagefileUsage（私有内存）+
                        # GlobalMemoryStatusEx（物理内存）ctypes 直调
                        import ctypes

                        class MEMORYSTATUSEX(ctypes.Structure):
                            _fields_ = [
                                ("dwLength", ctypes.c_ulong),
                                ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                            ]

                        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                            _fields_ = [
                                ("cb", ctypes.c_ulong),
                                ("PageFaultCount", ctypes.c_ulong),
                                ("PeakWorkingSetSize", ctypes.c_size_t),
                                ("WorkingSetSize", ctypes.c_size_t),
                                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                                ("PagefileUsage", ctypes.c_size_t),
                                ("PeakPagefileUsage", ctypes.c_size_t),
                            ]

                        m = MEMORYSTATUSEX()
                        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                        c = PROCESS_MEMORY_COUNTERS()
                        c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
                            ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                            ctypes.c_size_t)
                        hself = ctypes.windll.kernel32.GetCurrentProcess()
                        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) \
                                and ctypes.windll.psapi.GetProcessMemoryInfo(
                                    hself, ctypes.byref(c), c.cb):
                            pm = c.PagefileUsage / (1024 ** 3)
                            total = m.ullTotalPhys / (1024 ** 3)
                            if pm > total * 0.7:
                                logger.warning(
                                    "训练-服务协调器: 私有内存 %.1fGB 超物理 %.1fGB 的 70%%", pm, total)
                                # [P1001] 降级链真实执行（原实现只打印建议、无动作）
                                self._exec_memory_degradation(
                                    "私有大内存 %.1fGB > 物理 %.1fGB×70%%" % (pm, total))
                    else:
                        import psutil
                        proc = psutil.Process()
                        pm = proc.memory_info().private / (1024 ** 3)
                        total = psutil.virtual_memory().total / (1024 ** 3)
                        if pm > total * 0.7:
                            logger.warning(
                                "训练-服务协调器: 私有内存 %.1fGB 超物理 %.1fGB 的 70%%", pm, total)
                            # [P1001] 降级链真实执行（原实现只打印建议、无动作）
                            self._exec_memory_degradation(
                                "私有大内存 %.1fGB > 物理 %.1fGB×70%%" % (pm, total))
                except Exception as e:
                    logger.debug("_train_step 操作失败: %s", e)
        except Exception as e:
            logger.debug("_train_step 操作失败: %s", e)
        return result

    def _vocab_gate(self) -> None:
        """[P496] 词表增长门控：真实语料 observe 积累候选 + learn_interval 边界原子提交。

        系统层仅协调提交时机；习得逻辑复用 VocabGrowthHook（语言区本能）：
        observe 积累真实语料 OOV 候选，learn_interval 步边界 maybe_learn 原子习得
        （词表登记 + decoder 扩容 + 意识矩阵概念注册 + 词表落盘）。词表版本随
        checkpoint 固化 → 训练/推理一致（P96 词表漂移解）。
        """
        try:
            if not getattr(self, "_vg", None):
                from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                    VocabGrowthHook,
                )
                self._vg = VocabGrowthHook.get_instance()
            text = getattr(self, "_last_batch_text", "") or ""
            if not text:
                return
            core = getattr(self, "_vg_core", None)
            if core is None:
                # [P893-9] 语言模型真实来源：编排器 registry["model"]
                # （FourHeadLanguageModel，有 .embedding/.lm_head，与
                # VocabGrowth._extend_decoder 期望的接口一致）。
                # 旧取值 _trainer.concept_decoder 恒 None（WholeBrainTrainingEngine
                # 无该属性）→ maybe_learn(None) 只登记词表、不扩容权重，
                # 日志「词表习得」0 命中。且原代码把 None 也写进 _vg_core，永不重试。
                try:
                    _orch = getattr(self, "_uo_orchestrator", None)
                    _m = None
                    if _orch is not None:
                        try:
                            _c = _orch.registry.get("model")
                            _m = getattr(_c, "module", None) if _c is not None else None
                        except Exception:  # noqa: BLE001
                            _m = None
                    if _m is None or not hasattr(_m, "embedding"):
                        eng = getattr(self, "_trainer", None)
                        for _attr in ("concept_decoder", "_standard_language_model",
                                      "_language_model"):
                            _cand = (getattr(eng, _attr, None)
                                     if eng is not None else None)
                            if _cand is not None and hasattr(_cand, "embedding"):
                                _m = _cand
                                break
                    if _m is not None and hasattr(_m, "embedding"):
                        core = _m
                        self._vg_core = core  # 只在成功时缓存，失败不污染
                except Exception:  # noqa: BLE001 — L8 decoder 不可得 → 词表登记仍工作
                    core = None
            _new_words = self._vg.step(
                text, core, getattr(self, "_total_trained_steps", 0))
            # [P893-9] 扩容后必须重建优化器：_extend_decoder 会新建 nn.Embedding /
            # nn.Linear 对象覆盖 decoder.embedding / decoder.lm_head，旧优化器
            # param_group 仍持已失效的旧参数 → 新词行永远拿不到梯度
            # （这正是「词表增长后新词学不进去」的机制级原因）。
            # 词表增长是低频事件，重建代价=丢 Adam 动量，可接受。
            if core is not None and _new_words:
                try:
                    _orch2 = getattr(self, "_uo_orchestrator", None)
                    if _orch2 is not None:
                        _orch2.build_optimizer()
                        logger.info(
                            "训练-服务协调器: 词表扩容 %d 词后重建优化器（新行纳入梯度）",
                            len(_new_words))
                except Exception as _re:  # noqa: BLE001 — L8
                    logger.warning("训练-服务协调器: 扩容后重建优化器失败: %s", _re)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 词表习得门降级: %s", e)

    def _build_training_batch(self):
        """[P489+P562] 真实数据优先构造训练 batch。

        优先级：① 感知实时批（rtd 真实感知语义——感知循环每 tick 注入，
        真流式：最新感知直接进训练，无攒批等待、无 mock/噪声）→
        ①.5 数据集批（[P873] 静态真实数据集轮换——interval_ticks 配置，
        apple 文本/特征真实样本周期性进训练，替代语言恒定占位）→
        ② 真实语料批（RealtimeTrainingData 语料）→
        ③ 双源皆无 → None（显式 unavailable，不学随机噪声——规则 R）。
        """
        import torch
        # ── ①.5 数据集批（[P873] 轮换——interval_ticks 配置，真实静态数据）──
        try:
            if self._dataset_enabled():
                interval = max(1, int(self._dataset_cfg().get("interval_ticks", 3)))
                if self._total_trained_steps % interval == 0:
                    ds_batch = self._build_dataset_batch()
                    if ds_batch is not None:
                        self._call_stats["dataset_batch"] = \
                            self._call_stats.get("dataset_batch", 0) + 1
                        logger.info(
                            "训练-服务协调器: 数据集真实样本批接入训练（_source=dataset_real, "
                            "累计数据集批=%d）",
                            self._call_stats["dataset_batch"])
                        # [P893-9] 词表观察文本：dataset 路径此前从不设置 _last_batch_text，
                        # 走该路径时词表 observe 永远拿不到真实文本 → OOV 候选恒空 →
                        # maybe_learn 永不触发。这里把本批真实文本回灌观察通道。
                        try:
                            _dt = ds_batch.get("texts") or []
                            if _dt:
                                self._last_batch_text = "\n".join(str(t) for t in _dt)
                        except Exception as e:
                            logger.debug("_build_training_batch 操作失败: %s", e)
                        return ds_batch
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 数据集批不可用: %s", e)
        # ── ① 感知实时批（真流式主源）──
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
            rtd = RealtimeTrainingData.get_instance()
            if rtd is not None:
                # 先 perception_batch() 消费感知循环 feed 的 feedback 帧（→_last_pb），
                # 再 perception_semantic() 只读真实感知语义（B3：_is_real_frame 过滤
                # mock/模拟帧，非随机、无噪声兜底）
                rtd.perception_batch()
                sem = rtd.perception_semantic(128)
                if sem is not None:
                    self._call_stats["perception_batch"] = \
                        self._call_stats.get("perception_batch", 0) + 1
                    return self._build_perception_batch(sem)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 感知实时批不可用: %s", e)
        # ── ② 真实语料批（原 P489 路径）──
        real_batch = None
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
            rtd = RealtimeTrainingData.get_instance()
            # 仅当真实语料就绪才接入（_corpus_ok）——防感知占位/mock 文本当真实语料学
            # （P140 假收敛教训：占位符文本会替代真实语料 → 训练坍缩）。
            if rtd is not None and getattr(rtd, "ok", False) and getattr(rtd, "_corpus_ok", False):
                rb = rtd.corpus_batch_multi(n=2)
                if isinstance(rb, dict) and rb.get("texts"):
                    real_batch = self._adapt_real_batch(rb, rb["texts"])
                    # [P496 词表增长门控] 保存真实语料文本，供词表习得 observe 积累 OOV 候选
                    self._last_batch_text = "\n".join(rb["texts"])
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 真实语料不可用: %s", e)
        if real_batch is not None:
            self._call_stats["real_batch"] = self._call_stats.get("real_batch", 0) + 1
            return real_batch
        # ── ③ 双源皆无 → 显式 unavailable（规则 R：不学随机噪声）──
        self._last_batch_text = ""
        self._call_stats["unavailable"] = self._call_stats.get("unavailable", 0) + 1
        logger.info("训练-服务协调器: 无真实训练数据（感知/语料均缺）→ 本 tick 不训练（不学噪声）")
        return None

    # [P0-A 词表对齐] 语言区 vocab 上限统一取 get_vocab_capacity()（对齐 tokenizer 实测
    # 2896）；旧硬编码 2048 已移除（回退：下方 _encode_text_ids 内 limit 改回 2048）。
    # 保留类属性名仅为兼容外部反射引用。
    _LANGUAGE_VOCAB_LIMIT = None

    def _encode_text_ids(self, text: str, seq_len: int) -> list:
        """文本 → char tokenizer token ids（定长 seq_len，尾部 PAD）。

        P94/P96：语言区 char 词表恒 2048；tokenizer 词表内 id>=2048 的动态新词
        编码侧映射 UNK，不越界 embedding。L8：tokenizer 不可用/异常 → 回退字符
        哈希（现状口径），不阻断训练；回退路径不冒充真实编码。
        """
        text = text or ""
        try:
            from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            tok = get_tokenizer()
            raw = tok.encode(text, max_len=seq_len)
            unk = int(getattr(tok, "unk_token_id", 1))
            pad = int(getattr(tok, "pad_token_id", 0))
            limit = int(get_vocab_capacity())
            ids = [i if isinstance(i, int) and 0 <= i < limit else unk
                   for i in raw]
            if len(ids) < seq_len:
                ids += [pad] * (seq_len - len(ids))
            else:
                ids = ids[:seq_len]
            return ids
        except Exception as exc:  # noqa: BLE001 — L8 降级，回退现状哈希
            logger.debug("训练-服务协调器: tokenizer 不可用，回退字符哈希: %s", exc)
            ids = [(ord(ch) * 31 + 7) % 1000 for ch in text[:seq_len]]
            ids = ids[:seq_len]
            ids += [0] * (seq_len - len(ids))
            return ids

    def _read_perception_concepts(self) -> list:
        """[P562-真流式] 读感知循环最新检测概念（server_runtime.json，跨进程权威源）"""
        try:
            from common.L5_0_core.path_canon import path_canon
            import json as _json
            p = path_canon.canonicalize("data/states/server_runtime.json")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    j = _json.load(f)
                ap = (j or {}).get("autonomous_perception") or {}
                return [d.get("class", "") for d in (ap.get("last_detections") or [])
                        if d.get("class")]
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 感知概念读取失败: %s", e)
        return []

    def _read_real_rgb_tensor(self):
        """[VISION-WIRE] 从传感器池取最新真实摄像头帧 → [1,3,64,64] float32([0,1])。

        规则 R：仅取池内真实出帧；池空/帧空/形状非法 → None（不造假帧、不回放缓存）。
        口径对齐 GenerativeVisionEncoder 输入 [B,3,64,64]，归一化到 [0,1]。
        """
        try:
            import numpy as _np
            import torch as _torch
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool)
            _spool = UnifiedSensorPool.get_instance()
            _sf = (_spool.get_latest("camera/rgb")
                   or _spool.get_latest("camera/rgb_bgr"))
            if _sf is None or getattr(_sf, "data", None) is None:
                return None
            _f = _np.asarray(_sf.data)
            if _f.ndim not in (2, 3):
                return None
            try:
                import cv2 as _cv2
                if _f.shape[:2] != (64, 64):
                    _f = _cv2.resize(_f, (64, 64), interpolation=_cv2.INTER_AREA)
            except Exception as _e:  # noqa: BLE001 — 无 cv2 时按最近邻缩放兜底
                logger.debug("_read_real_rgb_tensor cv2 不可用: %s", _e)
            if _f.ndim == 2:
                _f = _np.stack([_f, _f, _f], axis=-1)
            if _f.shape[2] == 1:
                _f = _np.repeat(_f, 3, axis=2)
            _f = _f[:, :, :3].astype(_np.float32)
            if _f.max() > 1.5:  # uint8 口径归一化；已是 [0,1] 则跳过
                _f = _f / 255.0
            _t = _torch.from_numpy(_f).permute(2, 0, 1).unsqueeze(0).contiguous()
            # 黑帧/近零帧判空（与现有相机剔除口径一致）：避免近零假数据进门
            if _t.numel() and float(_t.std().item()) <= 1e-4:
                return None
            return _t
        except Exception as e:  # noqa: BLE001 — 取帧失败按无帧降级，不阻断
            logger.debug("_read_real_rgb_tensor 操作失败: %s", e)
            return None

    def _build_perception_batch(self, sem) -> Dict[str, Any]:
        """[P562-真流式] 感知语义向量 + 最新概念 → 训练批。

        真实感知语义（非随机）→ brain_state/latent/hidden（256D）；
        概念序列（检测到的对象名）→ char tokenizer token，labels 右移
        自监督（学"看到了什么"的语义序列）；images/mel 显式 None（P0-2 降级：
        视觉/音频编码器无真实像素帧时跳过，不硬凑占位）。
        """
        import numpy as np
        import torch
        concepts = self._read_perception_concepts() or ["未知"]
        B = max(1, min(2, len(concepts)))
        seq_len = 32
        ids = torch.zeros(B, seq_len, dtype=torch.long)
        for i in range(B):
            c = concepts[i % len(concepts)]
            ids[i] = torch.tensor(self._encode_text_ids(c, seq_len), dtype=torch.long)
        labels = ids.roll(-1, dims=1)  # 自监督：预测下一 token
        vec = np.asarray(sem, dtype=np.float32).reshape(-1)
        if vec.shape[0] < 256:
            vec = np.pad(vec, (0, 256 - vec.shape[0]), mode="constant")
        vec = vec[:256]
        state = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
        # [P893-9] 概念名回灌词表观察通道：感知路径此前不设置 _last_batch_text，
        # 走该路径时词表永远 observe 不到真实字符 → OOV 候选恒空。
        try:
            self._last_batch_text = "\n".join(str(c) for c in concepts)
        except Exception as e:
            logger.debug("_build_perception_batch 操作失败: %s", e)
        # [VISION-WIRE] 真实像素帧进批：池内真实出帧才入 batch["images"]；无帧=None。
        _real_img = self._read_real_rgb_tensor()
        return {
            "brain_state": state,
            "hidden_state": state.clone(),
            "latent_state": state.clone(),
            "images": _real_img,
            "mel_spectrogram": None,
            "input_ids": ids,
            "labels": labels,
            "_source": "perception_stream",
            "_simulated": False,
            "_has_physical": True,
        }

    def _adapt_real_batch(self, rb, texts):
        """[P489] 真实语料/感知批 → train_step 张量 batch。

        真实语料以确定性字符哈希编码 token（学真实文本而非随机噪声）；
        labels 右移一位作自监督语言目标（预测下一 token）。感知帧若为可用
        B×N float 数组则替换 images/mel 占位；尺寸不符/异常时保留占位（L8 不 crash）。
        """
        import torch
        B = max(1, min(2, len(texts)))
        seq_len = 32
        ids = torch.zeros(B, seq_len, dtype=torch.long)
        for i in range(B):
            t = texts[i] if i < len(texts) else texts[0]
            ids[i] = torch.tensor(self._encode_text_ids(t, seq_len), dtype=torch.long)
        labels = ids.roll(-1, dims=1)  # 自监督：预测下一 token
        # [VISION-WIRE/规则R] 视觉/音频无真实帧/波形时显式 None（原 torch.randn 占位
        # 已移除：randn 噪声不得冒充真实像素/音频进训练）。下方仅在 rb 带真实 vision/audio
        # 数组时覆盖为真实张量；brain_state 为语义向量占位，不视为视觉/音频学习信号。
        batch = {
            "brain_state": torch.zeros(B, 256),
            "hidden_state": torch.zeros(B, 256),
            "latent_state": torch.zeros(B, 256),
            "images": None,
            "mel_spectrogram": None,
            "input_ids": ids,
            "labels": labels,
        }
        vision = rb.get("vision")
        audio = rb.get("audio")
        if vision is not None:
            try:
                import numpy as np
                v = np.asarray(vision, dtype=np.float32)
                if v.size and v.shape[0] == B:
                    batch["images"] = torch.as_tensor(v[:B], dtype=torch.float32)
            except Exception as e:
                logger.debug("_adapt_real_batch 操作失败: %s", e)
        if audio is not None:
            try:
                import numpy as np
                a = np.asarray(audio, dtype=np.float32)
                if a.size and a.shape[0] == B:
                    batch["mel_spectrogram"] = torch.as_tensor(a[:B], dtype=torch.float32)
            except Exception as e:
                logger.debug("_adapt_real_batch 操作失败: %s", e)
        # [VISION-WIRE 回退接入] 语料路径默认 rb.vision=None（corpus_batch_multi 不带
        # 传感器帧），导致 images 恒 None、编排器视觉重建静默跳过。此处复用既有
        # _read_real_rgb_tensor() 从传感器池取最新真实 RGB 帧；池空/黑帧/异常仍 None，
        # 由编排器按无帧静默跳过（规则 R：不造假帧）。rb.vision 已可用时不覆盖。
        # 回退口径：删除本 fallback 段，images 即回到仅由 rb.vision 决定（无帧=None）。
        if batch["images"] is None:
            try:
                _fb_img = self._read_real_rgb_tensor()
                if _fb_img is not None:
                    batch["images"] = _fb_img
                    logger.info(
                        "_adapt_real_batch: 语料路径从传感器池回退注入真实帧 shape=%s",
                        tuple(_fb_img.shape))
            except Exception as e:
                logger.debug("_adapt_real_batch 视觉回退取帧失败: %s", e)
        return batch

    def _attach_orchestrator(self) -> None:
        """[执行 A 2026-08-17 全脑统筹] 运行时接入系统 orchestrator。

        装配顺序：serve_train_coordinator 早于 SelfEvolvingOrchestrator → 构造时
        不可用；此处每 tick 前从系统注册表动态探测 self_evol_orch（或全局
        orchestrator），具备 _whole_brain_forward 则注入引擎 → 全脑前向每
        forward_interval 步触发，22 脑区/129 组件获得梯度。
        L8：系统未装配/异常/无全脑前向 → 跳过注入（回退语言区域闭环训练）。
        """
        if self._trainer is None or self._orch_attached:
            return
        try:
            from common.L5_1_system.registry import get_system, get_orchestrator
            orch = getattr(get_system(), "self_evol_orch", None) or get_orchestrator()
            if orch is None or not hasattr(orch, "_whole_brain_forward"):
                return
            self._p902_orch = orch  # [P902] 缓存引用供训练 tick 物化/退还钩子
            # [P897 懒加载] 训练 tick 首次触发权重按需加载（种子/检查点/冷启动兜底）
            _lazy_loader = getattr(orch, "_ensure_lazy_weights", None)
            if _lazy_loader is not None:
                try:
                    _lazy_loader()
                except Exception as _le:  # noqa: BLE001 — L8
                    logger.debug("训练-服务协调器: 懒加载权重触发失败: %s", _le)
            self._trainer.attach_orchestrator(orch)
            self._orch_attached = True
            logger.info("训练-服务协调器: 全脑 orchestrator 已接入 → 全脑统筹训练启用")
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: orchestrator 探测跳过: %s", e)

    def _sync_weights(self) -> None:
        if self._hot_switcher is None:
            self._call_stats["skipped"] += 1
            return
        try:
            res = self._hot_switcher.check_and_switch(force=True)
            if res.get("switched"):
                self._call_stats["switch"] += 1
                logger.info("训练-服务协调器: 权重热切换完成")
        except Exception as e:
            logger.warning("训练-服务协调器: 热切换失败(保留旧权重): %s", e)
            self._call_stats["skipped"] += 1

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ServeTrainCoordinator (Phase 10-补丁38, 魄侧)",
            "ok": self.ok,
            "enabled": self.enabled,
            "interval_s": self.interval_s,
            "train_steps_per_tick": self.train_steps_per_tick,
            "switch_after_steps": self.switch_after_steps,
            "defer_after_interaction_s": self.defer_after_interaction_s,
            "phase": self.phase,
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "steps_since_switch": self._steps_since_switch,
            "whole_brain_attached": self._orch_attached,
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }

    def get_training_log(self) -> Dict[str, Any]:
        """[P464 训练日志] 控制台训练日志面板读取面：
        累计步数 + 最近 loss 历史（tick 训练产出）。"""
        history = list(self._loss_history)
        return {
            "total_trained_steps": self._total_trained_steps,
            "last_loss": self._last_loss,
            "tick": self._call_stats.get("tick", 0),
            "train": self._call_stats.get("train", 0),
            "skipped": self._call_stats.get("skipped", 0),
            "engine_unavailable": self._call_stats.get("engine_unavailable", 0),
            "loss_history": history[-30:],
        }

    def _run_inference_phase(self) -> None:
        """[P489/P490 推理相位] 感知数据→非文字推理→痕迹→回流训练缓冲。

        配置 serve_train_coordinator.yaml inference_phase.enabled 控制；
        数据流：训练器 DataBuffer（摄像头感知 visual_features/images）→
        空间感知/空间推理/物理推断/因果推理 组件（多源探测实例）→
        推理痕迹收集器（push_cognitive_cycle）→ 痕迹训练嵌入回流。
        L8：组件实例或感知数据不可用 → 逐项静默降级（不阻塞训练 tick）。
        首次激活打一条 INFO（就绪组件+感知+推理调用数），后续 tick 零日志。
        """
        if not self._inference_enabled:
            return
        try:
            from common.L5_1_system.registry import get_system
            system = get_system()
            comps = getattr(system, "components", None) or {}
            trainer = getattr(self, "_trainer", None)
            tcomps = getattr(trainer, "_trainable_components", None) or {}

            def _get_comp(rid):
                c = tcomps.get(rid)
                if c is not None:
                    return c
                c = comps.get(rid)
                if c is not None:
                    return c
                c = getattr(trainer, "_" + rid, None)
                if c is not None:
                    return c
                # 统一实例注册表（系统 module_registry——[P483] 元数据懒加载 resolve 触发实例化）
                try:
                    mreg = getattr(system, "module_registry", None)
                    if mreg is not None and hasattr(mreg, "resolve"):
                        return mreg.resolve(rid)
                except Exception as e:
                    logger.debug("_get_comp 操作失败: %s", e)
                # [P490] 模型统一注册表兜底：system.module_registry 实为服务注册表
                # （interface_registry），模型组件在 ConnectorModuleRegistry
                # （runtime_orchestrator 实例，未挂到 system）。此处惰性构造模型
                # 注册表（含 auto_generated 合并元数据）并缓存，resolve 推理组件。
                try:
                    if getattr(self, "_inference_mreg", None) is None:
                        from common.L2_0_tools.connectors.module_registry import (
                            ConnectorModuleRegistry)
                        _mreg = ConnectorModuleRegistry()
                        _mreg.collect_all()
                        self._inference_mreg = _mreg
                    return self._inference_mreg.resolve(rid)
                except Exception as e:
                    logger.debug("_get_comp 操作失败: %s", e)
                return None

            ready = []
            for rid in ("vision_encoder", "audio_encoder",
                        "spatial_perception_bridge", "spatial_reasoning_bridge",
                        "joint_physical_inference", "causal_reasoning_network",
                        "reasoning_trace_collector",
                        "wifi_csi", "multi_hypothesis_world_model"):  # [P512] 波段感知
                if _get_comp(rid) is not None:
                    ready.append(rid)

            # 感知数据（多源：训练器 DataBuffer → 硬件池 SensorPool 最新帧）
            sensory = None
            frame_np = None
            wifi_np = None   # [P512] 波段感知特征（wifi_csi 键）
            try:
                dbuf = getattr(trainer, "_data_buffer", None)
                if dbuf is not None and hasattr(dbuf, "sample"):
                    b = dbuf.sample(1)
                    if b is not None:
                        sensory = b.get("visual_features") or b.get("images")
                        _w = b.get("wifi_csi")   # [P512] 波段特征（合成/真实批均有此键）
                        if _w is not None and hasattr(_w, "shape"):
                            import numpy as _npw
                            wifi_np = _npw.asarray(_w.detach().cpu() if hasattr(_w, "detach") else _w,
                                                   dtype=_npw.float32).reshape(-1)
                        if b.get("images") is not None:
                            import numpy as _np
                            im = b["images"]
                            if hasattr(im, "shape") and getattr(im, "ndim", 0) >= 3:
                                frame_np = _np.asarray(im.permute(1, 2, 0).detach().cpu()
                                                      if hasattr(im, "permute") else im)
            except Exception:
                sensory = None

            # [P490] 感知源2：硬件池 SensorPool 最新摄像头帧（硬件池持续 push
            # "camera/rgb"——DataBuffer 无人写帧时此源兜底，保证感知数据真实可达）
            if sensory is None:
                try:
                    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                        UnifiedSensorPool)
                    _spool = UnifiedSensorPool.get_instance()
                    logger.info("[P490] 感知源2兜底: 进入 get_latest(camera/rgb)")
                    _sf = _spool.get_latest("camera/rgb") or _spool.get_latest("camera/rgb_bgr")
                    if _sf is None:
                        logger.info("[P490] 感知源2兜底: get_latest(camera/rgb) 无数据（池空/无人推）")
                    if _sf is not None and getattr(_sf, "data", None) is not None:
                        import numpy as _np2
                        _f = _sf.data
                        if hasattr(_f, "shape") and getattr(_f, "ndim", 0) >= 2:
                            frame_np = _np2.asarray(_f, dtype=_np2.uint8)
                            sensory = frame_np  # 原始帧即感知输入（HWC uint8）
                            logger.info("[P490] 感知源2兜底: get_latest(camera/rgb) 取到帧 shape=%s ts=%.3f",
                                        getattr(_f, "shape", None), getattr(_sf, "timestamp", 0))
                except Exception as e:
                    logger.debug("_run_inference_phase 操作失败: %s", e)

            # 真实推理调用（单组件 try/except 降级）
            calls = 0
            import numpy as np
            sp = _get_comp("spatial_perception_bridge")
            sr = _get_comp("spatial_reasoning_bridge")
            jpi = _get_comp("joint_physical_inference")
            crn = _get_comp("causal_reasoning_network")
            trc = _get_comp("reasoning_trace_collector")
            if sensory is not None:
                feat_np = None
                try:
                    feat_np = np.asarray(sensory.detach().cpu() if hasattr(sensory, "detach") else sensory,
                                         dtype=np.float32)
                except Exception:
                    feat_np = None
                if sp is not None and frame_np is not None and hasattr(sp, "perceive_visual"):
                    try:
                        sp.perceive_visual(frame_np)
                        calls += 1
                    except Exception as e:
                        logger.debug("_run_inference_phase 操作失败: %s", e)
                if sr is not None and feat_np is not None and hasattr(sr, "reason_by_embedding"):
                    try:
                        sr.reason_by_embedding(feat_np.reshape(-1)[:128])
                        calls += 1
                    except Exception as e:
                        logger.debug("_run_inference_phase 操作失败: %s", e)
                if jpi is not None and hasattr(jpi, "infer"):
                    try:
                        jpi.infer()
                        calls += 1
                    except Exception as e:
                        logger.debug("_run_inference_phase 操作失败: %s", e)
                if crn is not None and sensory is not None and hasattr(crn, "forward"):
                    try:
                        # [P490] 因果网络 input_dim=256——从感知特征扁平化取前 256 维
                        _st_np = (feat_np.reshape(1, -1)[:, :256].astype("float32")
                                  if feat_np is not None and feat_np.size >= 256
                                  else None)
                        if _st_np is not None:
                            import torch
                            crn.forward(torch.from_numpy(_st_np))
                            calls += 1
                    except Exception as e:
                        logger.debug("_run_inference_phase 操作失败: %s", e)
            # [P512 波段感知推理] CSI 特征 → 多假设编码（显式不确定性）→ 世界模型未来分布
            wifi_c = _get_comp("wifi_csi")
            mhw = _get_comp("multi_hypothesis_world_model")
            if wifi_np is not None and wifi_c is not None and hasattr(wifi_c, "__call__"):
                try:
                    import torch as _th
                    _x = _th.from_numpy(wifi_np.reshape(1, -1)[:, :64].astype("float32"))
                    _enc = wifi_c(_x)
                    # forward 返回 tuple (recon, mu, logvar, z)；兼容 dict（predict_hypotheses）
                    _mu = (_enc.get("mu") if isinstance(_enc, dict) else
                           (_enc[1] if isinstance(_enc, (tuple, list)) and len(_enc) >= 2 else None))
                    if _mu is not None:
                        _lv = (_enc.get("logvar") if isinstance(_enc, dict) else
                               (_enc[2] if isinstance(_enc, (tuple, list)) and len(_enc) >= 3 else None))
                        _st = _th.zeros(_mu.shape[0], 128)
                        if mhw is not None and hasattr(mhw, "forward"):
                            mhw.forward(_mu, _st, _lv)
                            calls += 1
                        else:
                            calls += 1
                except Exception as e:
                    logger.debug("_run_inference_phase 操作失败: %s", e)
            # 痕迹收集（推理过程留痕 → 训练嵌入回流）
            if trc is not None and hasattr(trc, "push_cognitive_cycle"):
                try:
                    trc.push_cognitive_cycle(verdict="inference_phase", drift_score=0.0,
                                             action={}, correction={})
                    calls += 1
                except Exception as e:
                    logger.debug("_run_inference_phase 操作失败: %s", e)

            self._call_stats["inference_phase"] = self._call_stats.get("inference_phase", 0) + 1
            if not self._inference_logged:
                self._inference_logged = True
                logger.info("训练-服务协调器: 推理相位激活 → 就绪: %s | 感知数据: %s | 推理调用: %d",
                            ", ".join(ready) if ready else "（组件源未命中）",
                            "有" if sensory is not None else "无", calls)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("训练-服务协调器: 推理相位跳过: %s", e)

    def _run_language_quality_sample(self) -> None:
        """[P892 X3] 语言生成质量采样（standard_language_generate 零消费端接通）。

        推理相位后按 language_quality_sample.interval_ticks 间隔对引擎标准语言层
        做一次生成采样并记账。纯观测：不 backward、不 step、不训练；不可用静默降级。
        engine.evaluate 周期评估由 adaptive_training.maybe_check 闭环承担，此处不重复。
        """
        try:
            cfg = getattr(self, "_lq_sample_cfg", None)
            if cfg is None:
                cfg = {}
                try:
                    if os.path.exists(_DEFAULT_CONFIG_PATH):
                        with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                            cfg = (yaml.safe_load(f) or {}).get(
                                "language_quality_sample", {}) or {}
                except Exception:  # noqa: BLE001 — L8 配置不可读→空（默认关）
                    cfg = {}
                self._lq_sample_cfg = cfg
            if not bool(cfg.get("enabled", False)):
                return
            trainer = getattr(self, "_trainer", None)
            if trainer is None or not hasattr(
                    trainer, "standard_language_generate"):
                return
            interval = max(1, int(cfg.get("interval_ticks", 10)))
            self._lq_tick = int(getattr(self, "_lq_tick", 0)) + 1
            if self._lq_tick % interval != 0:
                return
            prompt = str(cfg.get("prompt", "请用一句话描述你看到的环境。"))
            res = trainer.standard_language_generate(
                prompt,
                max_new_tokens=int(cfg.get("max_new_tokens", 32)),
                temperature=float(cfg.get("temperature", 0.8)),
                top_k=int(cfg.get("top_k", 20)))
            self._call_stats["lang_sample"] = \
                self._call_stats.get("lang_sample", 0) + 1
            if res and res.get("success"):
                txt = str(res.get("generated_text", "") or "")
                self._call_stats["lang_sample_ok"] = \
                    self._call_stats.get("lang_sample_ok", 0) + 1
                logger.info("[P892] 语言质量采样 #%d 成功: %s",
                            self._call_stats["lang_sample"], txt[:40])
            else:
                logger.debug("[P892] 语言质量采样降级: %s",
                             str((res or {}).get("error", ""))[:80])
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            logger.debug("训练-服务协调器: 语言质量采样跳过: %s", str(e)[:80])


__all__ = ["ServeTrainCoordinator"]
