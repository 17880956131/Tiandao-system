# -*- coding: utf-8 -*-
"""
UnifiedPipelineEngine — 配置驱动的统一管道引擎（P36）

系统身份: 参见 configs/common/registries/alias_registry.yaml
  本组件合并了动态脑区装配器（dynamic.py）、全脑训练器（WholeBrainTrainer）、
  意识守护进程（ConsciousnessDaemon）中重复的编排逻辑。

  设计：
    - 读 configs/model/cognitive/cognitive_matrix_assembly.yaml §information_flow 获取阶段定义
    - 三种模式：run（前向推理）/ train（训练循环）/ daemon_tick（后台 tick）
    - 通过回调注入外部依赖，不绑定任何特定类

  用法:
    engine = UnifiedPipelineEngine(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
    engine.set_registry(component_registry)
    engine.set_regions(regions_dict)
    engine.set_mode("runtime")  # or "training" or "daemon"
    result = engine.run(input_data, context)
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

_logger = get_logger("pipeline_engine")


class UnifiedPipelineEngine:
    """配置驱动的统一管道引擎"""

    def __init__(self, config_path: str = "configs/model/cognitive/cognitive_matrix_assembly.yaml"):
        self._config_path = config_path
        self._config: Dict[str, Any] = {}
        self._flow_config: Dict[str, Any] = {}
        self._mode: str = "runtime"
        self._registry: Any = None
        self._regions: Dict[str, Any] = {}

        # 回调钩子（运行时注入，替代 self.xxx 方法调用）
        self._hooks: Dict[str, Callable] = {}

        # [P1035 §13] 周期阶段（频率来自配置）与 last-run 追踪
        # 与 serial_stages 正交：周期阶段由独立线程以可配置频率泵入，
        # 不改变 run/train/daemon_tick 对 serial_stages 的现有行为。
        self._periodic_stages: List[Dict[str, Any]] = []
        self._periodic_last_run: Dict[str, float] = {}
        # [P1035 §14.7] 实例级锁：concept_growth/self_correction 两个泵线程并发 tick
        # 同一引擎时，due 判定 + handler 执行 + last_run 写入必须原子（否则同窗口重复执行）。
        self._periodic_lock = threading.Lock()
        # [P1035 §18] 分组锁：periodic_stages 可用 `stage_group` 声明独立锁组。
        # 依据实测（六层 consciousness_pipeline 单 tick avg 37.96ms / p95 103.17ms /
        # max 550.14ms，三条 2s 弱泵 handler 仅约 0.14s）：共锁会让慢阶段持续污染
        # 弱泵时序。未声明 stage_group 的 stage 一律落回 self._periodic_lock，
        # 使已迁移的三条泵行为零变化。
        self._periodic_group_locks: Dict[str, Any] = {}
        self._periodic_group_guard = threading.Lock()
        self._periodic_stage_group: Dict[str, str] = {}

        # [P164] 训练模式开关：True时保留可微Tensor，False时转Numpy（推理模式）
        self._training_mode: bool = False

        self._load_config()

    # ── 配置加载 ──

    def _load_config(self):
        """加载 YAML 配置"""
        try:
            # 支持相对路径和绝对路径
            path = self._config_path
            # P327 路由优先：默认装配配置优先经配置路由解析，失败回退 L8 旧路径
            if path == "configs/model/cognitive/cognitive_matrix_assembly.yaml":
                try:
                    from common.L3_0_base.config.config_router import get_config_path

                    routed = get_config_path("cognitive_matrix_assembly", required=False)
                    if routed and os.path.exists(routed):
                        path = routed
                except Exception as e:
                    _logger.warning("_load_config 执行失败: %s", e)
            if not os.path.isabs(path):
                # 从项目根目录查找
                for root in [".", "..", os.path.dirname(__file__)]:
                    candidate = os.path.join(root, path) if root != "." else path
                    if os.path.exists(candidate):
                        path = os.path.abspath(candidate)
                        break
            self._config = self._read_merged_yaml(path)
            self._flow_config = self._config.get("information_flow", {})
            _logger.info("管道配置加载完成: %d 阶段", len(self._flow_config.get("serial_stages", [])))
        except Exception as e:
            _logger.warning("管道配置加载失败，使用空配置: %s", e)
            self._flow_config = {"serial_stages": []}

    def _read_merged_yaml(self, path: str) -> Dict[str, Any]:
        """读取装配 YAML 并展开 `_includes` 分片。

        根因（实测）：cognitive_matrix_assembly.yaml 用 `_includes` 引用拆分文件，
        serial_stages 落在被包含的 information_flow 分片里；旧实现直接 safe_load
        不展开 `_includes`，导致默认装配路径 serial_stages=[]（全脑阶段装配为空）。
        这里复用 config_router 的聚合/深合并（与 component_registry 同源），配置名
        经路由解析；读取失败 L8 回退原始未展开字典，保持零回归。
        """
        with open(path, "r", encoding="utf-8-sig") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}
        includes = raw.get("_includes")
        if not includes:
            return raw
        try:
            from common.L2_0_tools.config.config_router import (
                _deep_merge,
                load_yaml_config,
            )

            merged: Dict[str, Any] = {}
            for inc_name in includes:
                inc_cfg = load_yaml_config(str(inc_name), required=False)
                if isinstance(inc_cfg, dict):
                    _deep_merge(merged, inc_cfg)
            overlay = {k: v for k, v in raw.items() if k not in ("_includes", "_inherits")}
            _deep_merge(merged, overlay)
            return merged
        except Exception as e:  # noqa: BLE001 — L8 降级：保留原始未展开字典
            _logger.warning("`_includes` 聚合失败，回退原始装配字典: %s", e)
            return raw

        # [P1035 §13] 解析周期阶段配置（独立于 serial_stages，不影响 run/train/daemon_tick）
        self._load_periodic_stages()

    def _load_periodic_stages(self) -> None:
        """[P1035 §13] 解析 periodic_stages。

        引擎不展开 _includes（实测：_load_config 直接 yaml.safe_load 装配文件），
        周期阶段块直接放在装配文件顶层 `information_flow.periodic_stages`，
        与 self._flow_config = self._config.get("information_flow", {}) 同源。
        非 list 一律置空并 warning，绝不抛出。不写 serial_stages，
        保持 run()/daemon_tick() 现有行为不变。
        """
        ps = self._flow_config.get("periodic_stages")
        if not isinstance(ps, list):
            self._periodic_stages = []
            _logger.warning("[P1035] periodic_stages 非 list 或缺失，置空")
            return
        self._periodic_stages = [s for s in ps if isinstance(s, dict)]
        # [P1035 §18] 解析分组：stage → group。缺省组为空串（落回默认锁）。
        self._periodic_stage_group = {}
        for _s in self._periodic_stages:
            _name = _s.get("stage")
            _grp = _s.get("stage_group")
            if isinstance(_name, str) and isinstance(_grp, str) and _grp:
                self._periodic_stage_group[_name] = _grp
        _logger.info(
            "[P1035] 周期阶段加载完成: %s",
            [(s.get("stage"), self._periodic_stage_group.get(s.get("stage"), "-")) for s in self._periodic_stages],
        )

    # ── 依赖注入 ──

    def set_registry(self, registry: Any):
        """注入组件注册表"""
        self._registry = registry

    def set_regions(self, regions: Dict[str, Any]):
        """注入脑区激活字典"""
        self._regions = regions

    def set_mode(self, mode: str):
        """设置运行模式: runtime | training | daemon"""
        self._mode = mode

    # ── [P164] 训练模式与双数组兼容 ──

    @property
    def training_mode(self) -> bool:
        """当前是否为训练模式（保留可微Tensor）"""
        return self._training_mode

    def enable_training_mode(self):
        """上下文管理器：临时启用训练模式，退出后自动恢复

        用法:
            with engine.enable_training_mode():
                result = engine.run(input_data, context)
                # result中的Tensor保留计算图，可用于反向传播

        [P164] 同时同步WeightHotSwitcher的训练模式标志，
        避免训练过程中inplace权重热切换破坏梯度计算图。
        """
        from contextlib import contextmanager

        @contextmanager
        def _training_mode_ctx():
            old_mode = self._training_mode
            self._training_mode = True
            # [P164] 同步WeightHotSwitcher训练模式（禁用inplace热切换）
            try:
                from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher

                WeightHotSwitcher.set_training_mode(True)
            except Exception as e:
                _logger.warning("_training_mode_ctx 执行失败: %s", e)
            try:
                yield
            finally:
                self._training_mode = old_mode
                # [P164] 恢复WeightHotSwitcher推理模式
                try:
                    from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher

                    WeightHotSwitcher.set_training_mode(False)
                except Exception as e:
                    _logger.warning("_training_mode_ctx 执行失败: %s", e)

        return _training_mode_ctx()

    # ── [P583] 组件模式同步（nn.Module .train()/.eval() 统一接线）──

    def _sync_component_mode(self, training: bool) -> None:
        """[P583] 把引擎可见的全部 nn.Module 子组件统一切到 train/eval 模式。

        背景（P582 诚实边界 a）：pipeline 推理路径 run()/daemon_tick() 此前从未对子组件
        调 eval()，而 nn.Module 默认 training=True，导致液态 multitau 等"训练/推理分离"
        组件的真递归分支被 self.training=True 短路（P582 实证：run 后 fast_state_norm=0.0）。
        本方法把引擎级 _training_mode 映射到 nn.Module.train()/eval()，对称管理供
        run/train/daemon_tick 调用。.train(mode) 会递归设置整棵子模块树，含子模块。

        覆盖两类组件来源（与 _execute_stages 收集口径一致）：
          a. self._regions 各脑区的 .components 实例；
          b. self._registry 的预加载实例（list_all()/get_preloaded(name)）。
        以 id(inst) 去重。非 nn.Module 对象（普通引擎对象/dict）不受影响。
        单组件切换失败不崩主链（L8 兜底，_logger.debug 记录），方法整体幂等。

        Args:
            training: True→train 模式；False→eval 模式（nn.Module.train(False) 等效 eval()）。
        """
        import torch

        seen: set = set()

        def _apply(inst: Any) -> None:
            if inst is None:
                return
            try:
                if id(inst) in seen:
                    return
                seen.add(id(inst))
                if isinstance(inst, torch.nn.Module):
                    inst.train(training)
            except Exception as e:  # noqa: BLE001 — L8 单组件模式切换失败不崩主链
                _logger.debug("[P583] 组件模式切换失败(training=%s): %s", training, e)

        # ── 来源 a：脑区 components ──
        for act in self._regions.values():
            for inst in getattr(act, "components", {}).values():
                _apply(inst)

        # ── 来源 b：registry 预加载实例（与 a 去重）──
        if self._registry is not None:
            try:
                listed = self._registry.list_all()
            except Exception as e:
                _logger.warning("_sync_component_mode 执行失败: %s", e)
                listed = None
            names = listed.keys() if isinstance(listed, dict) else (listed or [])
            for name in names:
                try:
                    inst = self._registry.get_preloaded(name)
                except Exception as e:
                    _logger.warning("_sync_component_mode 执行失败: %s", e)
                    inst = None
                _apply(inst)

    def _to_numpy_or_tensor(self, x):
        """[P164] 双数组兼容：训练模式保留可微Tensor，推理模式转Numpy

        Args:
            x: 输入Tensor

        Returns:
            训练模式: 原Tensor（保留计算图）
            推理模式: numpy数组（.detach().cpu().numpy()）
        """
        import torch

        if not isinstance(x, torch.Tensor):
            return x  # 非Tensor直接返回
        if self._training_mode:
            return x  # 训练模式：保留可微Tensor
        else:
            return x.detach().cpu().numpy()  # 推理模式：转Numpy（现有行为）

    def set_hook(self, name: str, callback: Callable):
        """注册回调钩子"""
        self._hooks[name] = callback

    # ── [P1035 §13] 周期阶段调度（与 serial_stages 正交）──

    def has_periodic(self, stage: str) -> bool:
        """该阶段是否为 enabled 且 interval_s>0 的周期阶段。"""
        for s in self._periodic_stages:
            if not isinstance(s, dict):
                continue
            if s.get("stage") != stage:
                continue
            if not s.get("enabled", True):
                return False
            try:
                return float(s.get("interval_s", 0)) > 0
            except Exception as e:
                _logger.warning("has_periodic 执行失败: %s", e)
                return False
        return False

    def tick_periodic(
        self, state: Optional[Dict[str, Any]] = None, now: Optional[float] = None, stages: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """对每个到期的周期阶段执行其 stage_handler 钩子。

        Args:
            state: 透传给 handler 的外部状态（可为 None）。
            now: 单调时钟值（秒），缺省 time.monotonic()；测试可显式传入以确定性调度。
                  首次调用即到期（与原线程"起来马上跑一次"等价）。
            stages: [P1035 §18] 只处理这些 stage 名（None=全部，兼容历史调用方）。
                  泵线程必须传自己负责的 stage，否则慢阶段会被任意泵顺带执行，
                  阻塞该泵自身节奏（六层实测 38ms/p95 103ms，见 P1035 §17.4）。

        Returns:
            {stage_name: {stage, status: ok|error|no_handler|pending, interval_s,
                          last_run, result|error?}}。异常被捕获置 status=error，绝不抛出。
        """
        import time as _time

        # [P1035 §16] 记录 now 是否由调用方显式给出：
        #   显式（测试确定性调度）→ last_run 仍写 now，语义不变；
        #   未显式（生产）→ last_run 写 handler **完成时刻**，使 next_periodic_sleep_s
        #   从"完成"起算间隔，与原线程"执行 → sleep(interval)"等价。
        #   原实现写入口 now：当 handler 耗时接近 interval，remain<=0 → 泵立即重 tick，
        #   而 due 判定仍用入口 now → 同一阶段同一秒内重复执行（实测 awakening 349 次
        #   中 9 次同秒双执行，narrative 数值不同，证实为两次真实执行而非日志重复）。
        explicit_now = now is not None
        if now is None:
            now = _time.monotonic()

        # [P1035 §18] 预过滤目标 stage（含 stages 限定），随后逐个持"所属组"的锁：
        # 同组内 due 判定→handler→last_run 原子，跨组并行。原实现用一把锁包住全部
        # stage，实测慢阶段会把三条 2s 弱泵串行化在同一个到期窗口后面。
        targets: List[Dict[str, Any]] = []
        for s in self._periodic_stages:
            if not isinstance(s, dict):
                continue
            stage_name = s.get("stage")
            if not stage_name:
                continue
            if not s.get("enabled", True):
                continue
            if stages is not None and stage_name not in stages:
                continue
            try:
                interval = float(s.get("interval_s", 0))
            except Exception as e:
                _logger.warning("tick_periodic 执行失败: %s", e)
                interval = 0.0
            if interval <= 0:
                continue
            targets.append({"stage": stage_name, "config": s, "interval": interval})

        results: Dict[str, Any] = {}
        for t in targets:
            stage_name = t["stage"]
            interval = t["interval"]
            with self._periodic_group_lock(stage_name):
                last = self._periodic_last_run.get(stage_name)
                due = (last is None) or ((now - last) >= interval)
                if not due:
                    results[stage_name] = {
                        "stage": stage_name,
                        "status": "pending",
                        "interval_s": interval,
                        "last_run": last,
                        "next_in": round(interval - (now - last), 3),
                    }
                    continue

                handler = self._hooks.get(f"stage_handler:{stage_name}")
                if handler is None:
                    self._periodic_last_run[stage_name] = now
                    results[stage_name] = {
                        "stage": stage_name,
                        "status": "no_handler",
                        "interval_s": interval,
                        "last_run": now,
                    }
                    continue

                ctx = {"stage": stage_name, "config": t["config"], "state": state}
                try:
                    result = handler(ctx)
                    self._periodic_last_run[stage_name] = now if explicit_now else _time.monotonic()
                    results[stage_name] = {
                        "stage": stage_name,
                        "status": "ok",
                        "interval_s": interval,
                        "last_run": self._periodic_last_run[stage_name],
                        "result": result,
                    }
                except Exception as e:  # noqa: BLE001 — 单阶段异常不阻断其他周期阶段
                    self._periodic_last_run[stage_name] = now if explicit_now else _time.monotonic()
                    results[stage_name] = {
                        "stage": stage_name,
                        "status": "error",
                        "interval_s": interval,
                        "last_run": self._periodic_last_run[stage_name],
                        "error": str(e)[:120],
                    }
        return results

    def _periodic_group_lock(self, stage_name: str):
        """[P1035 §18] 返回 stage 所属组的锁。

        未声明 stage_group（或声明为空）→ 落回 self._periodic_lock，
        使已迁移三条泵（concept_growth/self_correction/awakening）行为零变化。
        组锁按需惰性创建；创建过程用 _periodic_group_guard 保护，避免并发建两把。
        """
        group = self._periodic_stage_group.get(stage_name)
        if not group:
            return self._periodic_lock
        lock = self._periodic_group_locks.get(group)
        if lock is not None:
            return lock
        with self._periodic_group_guard:
            lock = self._periodic_group_locks.get(group)
            if lock is None:
                lock = threading.Lock()
                self._periodic_group_locks[group] = lock
        return lock

    def next_periodic_sleep_s(self, default_s: float = 1.0, stages: Optional[List[str]] = None) -> float:
        """所有 enabled 周期阶段中"距下次到期剩余秒"的最小值。

        Args:
            default_s: 无匹配阶段时返回该值。
            stages: [P1035 §18] 只统计这些 stage（None=全部，兼容历史调用方）。
                    泵必须传自己负责的 stage，否则会被别人的短周期牵着醒。

        结果 clamp 到 [0.05, 30.0]。

        [P1035 §18] 读取不再持锁：_periodic_last_run 的单键读写在 GIL 下是原子的，
        而跨组加锁会与 tick 的组锁形成锁序耦合（组锁 → 默认锁），得不偿失；
        读到旧值只造成一个 tick 级的多睡/少睡，下次 tick 会自愈。
        """
        import time as _time

        now = _time.monotonic()
        best: Optional[float] = None
        for s in self._periodic_stages:
            if not isinstance(s, dict):
                continue
            if not s.get("enabled", True):
                continue
            stage_name = s.get("stage")
            if not stage_name:
                continue
            if stages is not None and stage_name not in stages:
                continue
            try:
                interval = float(s.get("interval_s", 0))
            except Exception as e:
                _logger.warning("next_periodic_sleep_s 执行失败: %s", e)
                continue
            if interval <= 0:
                continue
            last = self._periodic_last_run.get(stage_name)
            remain = 0.0 if last is None else (interval - (now - last))
            if best is None or remain < best:
                best = remain
        if best is None:
            best = default_s
        return max(0.05, min(30.0, best))

    # ── 三模式入口 ──

    def run(self, input_data: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """运行时推理模式 — 完整 8 阶段前向传播

        调用链：
          感官输入 → 刺激计算 → 动态激活 → 模态路由 → 融合
          → 串行阶段调度 → 意识同步 → RL 奖励 → 自动训练

        Args:
            input_data: 输入数据字典（vision/audio/text/touch）
            context: 上下文信息（可选，用于注入 extra_hooks 等）

        Returns:
            包含各阶段计算结果的字典
        """
        import numpy as np

        context = context or {}
        stages = self._flow_config.get("serial_stages", [])
        if not stages:
            return {"stages": 0, "error": "no serial stages in config"}

        # ── tick 计数（如钩子提供）──
        if "tick" in self._hooks:
            self._hooks["tick"]()

        # ── 刺激强度计算 ──
        stimulus_intensity = self._compute_stimulus(input_data)
        modality_intensities = self._compute_modality_intensities(input_data)

        # ── 动态激活更新 ──
        eci_hook = self._hooks.get("get_eci")
        last_eci = eci_hook() if eci_hook else 0.5
        dyn_act = {}
        if "update_dynamic_activation" in self._hooks:
            dyn_act = self._hooks["update_dynamic_activation"](
                stimulus_intensity, list(input_data.keys()), modality_intensities, last_eci
            )

        # ── 构建 state ──
        state: Dict[str, Any] = dict(input_data)
        state["stimulus_intensity"] = stimulus_intensity
        state["dynamic_activation"] = dyn_act
        state["input_modalities"] = [m for m in input_data.keys() if not m.startswith("_")]
        state["modality_intensities"] = modality_intensities

        # ── 多模态路由 ──
        if "route_modalities" in self._hooks:
            self._hooks["route_modalities"](input_data, state)
        if "fuse_multimodal" in self._hooks:
            self._hooks["fuse_multimodal"](state)

        # [P583] 推理态约定：非训练模式下推理入口对子组件统一置 eval
        # （让液态 multitau 等"训练/推理分离"组件在推理路径走真递归分支；BatchNorm 单样本安全）
        if not self._training_mode:
            self._sync_component_mode(False)

        # ── 串行阶段调度（核心循环）──
        stage_results = self._execute_stages(stages, state)

        # ── 意识同步 ──
        if "sync_consciousness" in self._hooks:
            self._hooks["sync_consciousness"](stage_results, state)

        # ── RL 奖励信号 ──
        if "compute_rl_reward" in self._hooks:
            rl_reward = self._hooks["compute_rl_reward"](state, stimulus_intensity=stimulus_intensity)
            state["rl_reward_signal"] = rl_reward

        # ── 自动训练 tick ──
        if "auto_train_tick" in self._hooks:
            self._hooks["auto_train_tick"](stimulus_intensity, state)

        # ── GWT 广播 ──
        if "gwt_broadcast" in self._hooks:
            gwt_result = self._hooks["gwt_broadcast"](state)
            state["gwt"] = gwt_result

        return {
            "stages": len(stage_results),
            "stage_results": stage_results,
            "state": state,
            "stimulus_intensity": stimulus_intensity,
        }

    def daemon_tick(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """后台守护模式 — 轻量 tick（仅核心阶段）

        用于 ConsciousnessDaemon 的后台循环，
        跳过模态路由和多模态融合，只运行核心阶段。

        Args:
            state: 当前守护进程状态

        Returns:
            tick 结果
        """
        # [P484-3] 推理热路径低频内存保护：内存爬升主路径在 daemon_tick/run（训练步外，
        # P484 训练步尾回收跑不到——三次静默死亡实证）。每 50 tick（~40 秒）检查
        # 系统可用内存，< 2.5GB 立即 empty_cache+gc（torch C 侧池 + Python 对象双释放）。
        self._daemon_tick_cnt = getattr(self, "_daemon_tick_cnt", 0) + 1
        if self._daemon_tick_cnt % 50 == 0:
            try:
                import gc
                import sys

                if sys.platform == "win32":
                    import ctypes

                    class _MS3(ctypes.Structure):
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

                    _ms3 = _MS3()
                    _ms3.dwLength = ctypes.sizeof(_MS3)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_ms3)) and _ms3.ullAvailPhys < (
                        2.5 * 1024**3
                    ):
                        gc.collect()
                        try:
                            import torch

                            if hasattr(torch, "xpu") and hasattr(torch.xpu, "empty_cache"):
                                torch.xpu.empty_cache()
                            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                                torch.cuda.empty_cache()
                        except Exception as e:
                            _logger.warning("daemon_tick 执行失败: %s", e)
                        logging.getLogger("tiandao.pipeline_engine").warning(
                            "PipelineEngine 推理热路径: 系统可用内存 %.1fGB < 2.5GB → 低频回收",
                            _ms3.ullAvailPhys / (1024**3),
                        )
            except Exception as e:
                _logger.warning("daemon_tick 执行失败: %s", e)

        stages = self._flow_config.get("serial_stages", [])

        # 守护模式只运行核心阶段
        daemon_stages = [s for s in stages if s.get("stage") in {"matrix_core", "association", "feedback"}]
        if not daemon_stages:
            daemon_stages = [s for s in stages if s.get("stage") == "matrix_core"]

        # [P583] 推理态约定：后台守护推理同 run()，非训练模式下对子组件统一置 eval
        if not self._training_mode:
            self._sync_component_mode(False)

        stage_results = self._execute_stages(daemon_stages, state)

        # 意识同步
        if "sync_consciousness" in self._hooks:
            self._hooks["sync_consciousness"](stage_results, state)

        return {"stages": len(stage_results), "stage_results": stage_results, "state": state}

    def train(
        self,
        batch: Dict[str, Any],
        optimizer: Any = None,
        targets: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """[P1-3b 2026-08-01 扩展] 训练模式 — forward + loss + backward + [L18 双保险] + step

        使用对训练更关键的阶段子集（encoding/fusion/matrix_core/association/decision）。

        硬约束 L18：双保险梯度裁剪
          1) torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
          2) for p in all_trainable: if p.grad is not None: p.grad.clamp_(-1, 1)

        联合损失（§4.3）：当 state["brain_fluid_loss"] 是 finite 时，
          L_total = L_main + λ_bf * L_bf  （λ_bf 默认 0.1）

        Args:
            batch: 训练批次数据
            optimizer: PyTorch 优化器
            targets: 目标标签

        Returns:
            {"loss": float, "stage_results": [...], "state": {...}}
        """
        # [P583] 对称模式同步：run() 推理置 eval 后，训练入口显式复位 train（防组件停留在 eval）
        self._sync_component_mode(True)

        import torch

        stages = self._flow_config.get("serial_stages", [])
        train_stages = [
            s for s in stages if s.get("stage") in {"encoding", "fusion", "matrix_core", "association", "decision"}
        ]
        if not train_stages:
            train_stages = stages[:5]

        state: Dict[str, Any] = dict(batch)
        state["stimulus_intensity"] = self._compute_stimulus(batch)

        # 执行训练阶段
        stage_results = self._execute_stages(train_stages, state)

        # 计算损失（如果提供了 loss 钩子）
        loss = None
        if "compute_loss" in self._hooks:
            loss = self._hooks["compute_loss"](state, targets)
        elif targets is not None:
            # 简单 MSE（fallback）
            fused = state.get("fused")
            if fused is not None:
                import numpy as np

                if isinstance(fused, np.ndarray):
                    fused = torch.from_numpy(fused)
                target_t = torch.tensor(
                    list(targets.values())[0] if isinstance(targets, dict) else targets, dtype=torch.float32
                )
                if fused.ndim == 1:
                    target_t = target_t[: len(fused)]
                loss = torch.nn.functional.mse_loss(fused.float(), target_t.float())

        # ── [P1-3b 2026-08-01] 联合损失：合并 brain_fluid_loss（若 finite）
        #   λ_bf 通过 flow_config.λ_brain_fluid 注入，默认 0.1
        extra_loss_items = {}
        if loss is not None and torch.is_tensor(loss):
            λ_bf = float(self._flow_config.get("λ_brain_fluid", self._flow_config.get("lambda_brain_fluid", 0.1)))
            bf_loss_raw = state.get("brain_fluid_loss")
            if bf_loss_raw is not None:
                try:
                    bf_v = float(bf_loss_raw)
                    import math as _m

                    if _m.isfinite(bf_v) and bf_v >= 0.0:
                        bf_t = torch.as_tensor(bf_v, dtype=loss.dtype, device=loss.device)
                        extra_loss_items["brain_fluid"] = float(bf_v) * λ_bf
                        loss = loss + λ_bf * bf_t
                except Exception as e:
                    _logger.warning("train 执行失败: %s", e)

        # 反向传播 + [硬约束 L18 双保险] + 优化器步
        if loss is not None and optimizer is not None and torch.is_tensor(loss) and loss.requires_grad:
            # ── [硬约束 L18 前] NaN/Inf finite 检查（经验 #292793）
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                return {
                    "loss": float(loss.item()) if torch.is_tensor(loss) else 0.0,
                    "stage_results": stage_results,
                    "state": state,
                    "loss_items": extra_loss_items,
                    "grad_skipped_non_finite": True,
                    "grad_norm_before_clip": 0.0,
                }

            optimizer.zero_grad(set_to_none=True)
            # retain_graph=False：每步独立计算图，节省显存 #292793
            loss.backward(retain_graph=False)

            # ── [硬约束 L18] 裁剪双保险：收集所有 trainable params（含子模块）
            params_seen = set()
            trainable = []
            for param_group in getattr(optimizer, "param_groups", []):
                for p in param_group.get("params", []):
                    if id(p) not in params_seen and getattr(p, "requires_grad", False):
                        params_seen.add(id(p))
                        trainable.append(p)
            if len(trainable) == 0:
                # fallback：遍历 optimizer 关联的 state（有些优化器只存 state，无 param_groups 可见）
                try:
                    for p in list(getattr(optimizer, "state", {}).keys()):
                        if getattr(p, "requires_grad", False) and id(p) not in params_seen:
                            params_seen.add(id(p))
                            trainable.append(p)
                except Exception as e:
                    _logger.warning("train 执行失败: %s", e)

            grad_norm_before = float("nan")
            if len(trainable) > 0:
                # 第 0 步：记录 clip 前 norm（用于日志，调用 clip_norm=inf 不会破坏 grad）
                try:
                    grad_norm_before = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=float("inf")))
                except Exception as e:
                    _logger.warning("train 执行失败: %s", e)
                    grad_norm_before = float("nan")
                # 第 1 层：norm 裁剪
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                # 第 2 层：逐元素 clamp（硬上限，保证数值稳定）
                for p in trainable:
                    if p.grad is not None:
                        p.grad.clamp_(-1.0, 1.0)
                        # 再次 finite 检查：有 NaN 直接置 0 跳过步
                        if not torch.isfinite(p.grad).all():
                            p.grad = None

            optimizer.step()

            return {
                "loss": float(loss.item()) if torch.is_tensor(loss) else 0.0,
                "stage_results": stage_results,
                "state": state,
                "loss_items": extra_loss_items,
                "grad_skipped_non_finite": False,
                "grad_norm_before_clip": grad_norm_before,
                "num_trainable_params": len(trainable),
            }

        return {
            "loss": float(loss.item()) if (loss is not None and torch.is_tensor(loss)) else 0.0,
            "stage_results": stage_results,
            "state": state,
            "loss_items": extra_loss_items,
        }

    # ── 阶段调度核心 ──

    # ── [P594 承诺兑现] 运行期消费点 create_instance 懒加载兜底 ──

    def _lazy_region_component_names(self, act: Any, region_name: str) -> set:
        """某脑区的组件候选名单（仅名单，不实例化）：
        已实例化的 ∪ registry 声明 brain_region 归属该脑区的。verify_only 预加载下
        act.components 为空 → 靠 registry 名单兜底（不枚举消费之外组件）。"""
        names = set(getattr(act, "components", {}).keys()) if act is not None else set()
        if self._registry is not None:
            try:
                listed = self._registry.list_all() or {}
                for n, info in listed.items():
                    if getattr(info, "brain_region", None) == region_name:
                        names.add(n)
            except Exception as e:  # noqa: BLE001 — L8 降级不阻断
                _logger.debug("_lazy_region_component_names 执行失败: %s", e)
        return names

    def _lazy_get(self, act: Any, comp_name: str) -> Any:
        """[P594] 脑区 components 缺该 id → registry.create_instance 懒实例化并回填
        act.components（后续 tick 复用，不重复实例化）。只实例化管线实际消费的组件，
        不做全量回退；create_instance 自带预加载缓存，重复调用安全。"""
        if act is not None:
            inst = getattr(act, "components", {}).get(comp_name)
            if inst is not None:
                return inst
        if self._registry is None:
            return None
        try:
            inst = self._registry.create_instance(comp_name)
        except Exception as e:  # noqa: BLE001 — L8 降级不阻断
            _logger.debug("_lazy_get 执行失败: %s", e)
            inst = None
        if inst is not None and act is not None:
            try:
                getattr(act, "components", {})[comp_name] = inst
            except Exception as e:  # noqa: BLE001 — L8 回填失败仅少一次缓存
                _logger.warning("_lazy_get 执行失败: %s", e)
        return inst

    def _execute_stages(self, stages: List[Dict[str, Any]], state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """执行阶段列表 — 支持 YAML 中 parallel: true 并行执行同阶段组件

        流程：
          1. 检查脑区是否激活 → 跳过未激活阶段
          2. 收集阶段关联的组件实例
          3. 按阶段名分派 handler（钩子优先，回退 wiring dispatch）
          4. parallel=true 且组件级并行（ThreadPoolExecutor）
        """
        results: List[Dict[str, Any]] = []
        all_components = self._registry.list_all() if self._registry else {}

        for stage_cfg in stages:
            stage_name = stage_cfg["stage"]
            brain_regions = stage_cfg.get("brain_regions", [])
            parallel = stage_cfg.get("parallel", False)  # 读取 YAML 中的 parallel 字段

            # 检查激活：有输入数据时即使脑区未激活也运行管道
            has_input = bool(state.get("input_modalities"))
            any_active = not self._regions or has_input  # 无脑区配置或有输入数据时视为激活
            for r in brain_regions:
                act = self._regions.get(r) if self._regions else None
                if act and getattr(act, "is_active", lambda: False)():
                    any_active = True
                    break
            if not any_active:
                results.append({"stage": stage_name, "status": "skipped", "note": "no_active_regions"})
                continue

            stage_output: Dict[str, Any] = {"stage": stage_name, "status": "ok", "parallel": parallel}

            # 收集此阶段的组件实例
            stage_instances: Dict[str, Any] = {}
            if self._regions:
                # Step 1: 按brain_regions收集活跃脑区的组件
                for r in brain_regions:
                    act = self._regions.get(r)
                    if not act or not getattr(act, "is_active", lambda: False)():
                        continue
                    # [P594 兑现] act.components 缺失 → registry.create_instance 懒实例化并回填
                    for comp_name in self._lazy_region_component_names(act, r):
                        inst = self._lazy_get(act, comp_name)
                        if inst is not None:
                            stage_instances[comp_name] = inst

                # Step 2: 追加收集所有配置了该stage invoke契约的组件
                # （跨脑区收集，确保配置了invoke.stage的组件无论在哪个脑区都能被调用）
                if self._registry:
                    try:
                        invoke_contracts = self._registry.list_invoke_by_stage(stage_name)
                        for contract in invoke_contracts:
                            comp_name = contract.get("name", "")
                            if comp_name and comp_name not in stage_instances:
                                # 在所有脑区中查找该组件（缺实例→懒实例化回填）
                                for r, act in self._regions.items():
                                    if not getattr(act, "is_active", lambda: False)():
                                        continue
                                    inst = self._lazy_get(act, comp_name)
                                    if inst is not None:
                                        stage_instances[comp_name] = inst
                                        break
                    except Exception as e:
                        _logger.warning("_execute_stages 执行失败: %s", e)

                # Step 3: 回退：有输入但无活跃脑区时，只收集 core 级别脑区的组件
                # （修复 dormant 旁路 bug：不再收集 dormant 脑区，让激活级别机制真正生效）
                if not stage_instances and has_input:
                    for r, act in self._regions.items():
                        # 只收集 core 级别（永远激活）的脑区，dormant 脑区不参与
                        if getattr(act, "level", "dormant") == "core":
                            # [P594 兑现] core 脑区 components 空 → 懒实例化候选名单
                            for comp_name in self._lazy_region_component_names(act, r):
                                inst = self._lazy_get(act, comp_name)
                                if inst is not None:
                                    stage_instances[comp_name] = inst
                    # 如果 core 脑区也没有，记日志而非强行收集所有
                    if not stage_instances:
                        _logger.warning(f"[PipelineEngine] 阶段 {stage_name} 无活跃脑区也无 core 脑区组件，跳过")
                        results.append(
                            {
                                "stage": stage_name,
                                "status": "skipped",
                                "note": "no_active_or_core_regions",
                            }
                        )
                        continue
            else:
                # 无脑区配置：从注册表全局收集所有已预加载的实例
                if self._registry:
                    stage_instances = {
                        name: self._registry.get_preloaded(name)
                        for name in self._registry.list_all().keys()
                        if self._registry.get_preloaded(name) is not None
                    }

            stage_output["components"] = list(stage_instances.keys())

            # 派发 handler：handler 存在时优先（parallel 只作用于无专用 handler 的通用阶段）
            # [P521-修复] 此前 parallel=true 阶段直接走 _execute_stage_parallel，
            # 该分支只做组件级 wiring/forward 调用，完全绕过阶段专用 handler——
            # matrix_core 阶段 handler（矩阵状态演化 + 意识/概念流解码器）从未执行，
            # state["matrix_state"] 恒为 None（实测）。有 handler 的阶段必须走 handler。
            handler_hook = self._hooks.get(f"stage_handler:{stage_name}")
            if handler_hook:
                stage_output.update(handler_hook(stage_instances, state))
                # [P523-自动消费] handler 只消费核心组件 + invoke 契约组件；
                # 阶段内其余装配组件（脑区 components 里无契约的算法组件，
                # 如 basal_ganglia/cerebellum/amygdala_emotion_module 等）此前
                # 零消费路径 → 装配了但从不执行（实测 190/207 闲置）。
                # 追加通用消费：对 handler 未消费的组件做 wiring/invoke 契约
                # 优先、forward 兜底，让"装配即按序消费"自动成立。
                rest = {n: inst for n, inst in stage_instances.items() if inst is not None and n not in stage_output}
                if rest:
                    try:
                        extra = self._generic_invoke(stage_name, rest, state)
                        if extra:
                            stage_output["auto_consumed"] = list(extra.keys())
                            stage_output.update(extra)
                    except Exception as e:  # noqa: BLE001 — L8 兜底消费失败不影响主链
                        _logger.warning("_execute_stages 执行失败: %s", e)
            elif parallel and len(stage_instances) > 1:
                # 并行执行：对每个组件独立调用通用 invoke 的单组件逻辑
                stage_output.update(self._execute_stage_parallel(stage_name, stage_instances, state))
            else:
                # 串行执行（原逻辑）
                invoke_result = self._generic_invoke(stage_name, stage_instances, state)
                if invoke_result:
                    stage_output.update(invoke_result)

            state["_stage"] = stage_name
            results.append(stage_output)

        return results

    def _execute_stage_parallel(
        self, stage_name: str, instances: Dict[str, Any], state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """并行执行同阶段多个组件（ThreadPoolExecutor）

        每个组件独立调度：先尝试 wiring_dispatch → generic_invoke 的单组件 forward。
        """
        out: Dict[str, Any] = {"parallel_executed": True}
        # 读取硬件能力中的 max_workers（无则用 min(4, len)
        max_workers = min(4, max(1, len(instances)))

        def _run_one(name: str, inst: Any) -> Tuple[str, Any]:
            """单组件执行：优先走 wiring dispatch，回退到契约优先 forward
            [P575] 回退分支不再只认 state['fused']——改为与串行 _generic_invoke
            对齐的契约优先输入路由（invoke.input_key → state 张量自动探测），
            否则 parallel 阶段装配组件"收集到但从不执行"（实测 liquid 4 组件全 ok:False）。
            """
            local_state: Dict[str, Any] = {}
            try:
                dispatch_hook = self._hooks.get("wiring_dispatch")
                if dispatch_hook:
                    res = dispatch_hook(stage_name, {name: inst}, state)
                    if res:
                        return name, res
            except Exception as e:
                _logger.warning("_run_one 执行失败: %s", e)
            # 回退：契约优先输入路由 + forward
            try:
                import numpy as np, torch

                method = "forward"
                invoke_cfg: Dict[str, Any] = {}
                if self._registry:
                    _info = self._registry.get(name)
                    if _info and _info.invoke:
                        invoke_cfg = _info.invoke
                        method = invoke_cfg.get("method") or "forward"
                x = None
                ik = invoke_cfg.get("input_key")
                if ik and ik in state:
                    x = state[ik]
                else:
                    for _k in ("brain_state", "visual_features", "x", "fused", "encoded"):
                        if _k in state:
                            _v = state[_k]
                            if isinstance(_v, np.ndarray) or torch.is_tensor(_v):
                                x = _v
                                break
                if x is not None:
                    if isinstance(x, np.ndarray):
                        x = torch.from_numpy(x.astype(np.float32)).float()
                    if torch.is_tensor(x) and x.ndim == 1:
                        x = x.unsqueeze(0)
                    # [P586] 融合特征短向量按组件第一层期望输入维对齐（pad补零/crop截断），
                    #   与串行 _prepare_component_input._align_to_expected_dim 同口径。
                    #   此前此处只 unsqueeze 不对齐，(1,64) fused 喂 Linear(128,64) 维度不匹配，
                    #   子组件 forward 抛异常被 except 静默吞掉 → liquid 全链输出零张量（P583根因）。
                    if torch.is_tensor(x):
                        x = self._align_to_component_input_dim(inst, method, x)
                    result = getattr(inst, method)(x)
                    okey = invoke_cfg.get("output_key")
                    if okey:
                        state[okey] = result
                    return name, {"ok": True, "shape": self._safe_shape(result)}
            except Exception as e:
                _logger.warning("_run_one 执行失败: %s", e)
            return name, {"ok": False}

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_run_one, name, inst): name for name, inst in instances.items() if inst is not None
                }
                for fut in as_completed(futures):
                    name, result = fut.result()
                    out[name] = result
        except Exception as e:
            _logger.warning(f"[PipelineEngine] 阶段 {stage_name} 并行执行异常: {e}, 回退串行")
            # 并行失败时回退到串行通用 invoke
            fallback = self._generic_invoke(stage_name, instances, state)
            if fallback:
                out.update(fallback)
                out["fallback_to_serial"] = True

        return out

    @staticmethod
    def _safe_shape(x: Any) -> str:
        """安全提取 tensor/ndarray 形状，失败返回空字符串"""
        try:
            if hasattr(x, "shape"):
                return str(tuple(x.shape))
        except Exception as e:
            _logger.warning("_safe_shape 执行失败: %s", e)
        return ""

    @staticmethod
    def _align_to_component_input_dim(inst: Any, method: str, x: "torch.Tensor") -> "torch.Tensor":
        """[P586] 把融合特征张量末维对齐到组件第一层 concrete Linear 期望输入维（pad补零/crop截断）。

        与 io_input_mixin._align_to_expected_dim / ComponentIORouter._detect_expected_input_dim 同口径：
        跳过 lazy/未初始化 Linear（in_features<=0，如 ComposedComponent 的 fusion_proj LazyLinear），
        找到第一个 concrete Linear 的 in_features 作为目标维。探测失败/异常则原样返回（不阻塞主链）。
        """
        try:
            import torch
            import torch.nn as nn

            expected = None
            for m in inst.modules():
                if isinstance(m, nn.Linear):
                    inf = getattr(m, "in_features", 0)
                    if inf and inf > 0:
                        expected = int(inf)
                        break
            if not expected or expected <= 0:
                return x
            cur = x.shape[-1] if x.dim() >= 1 else 0
            if cur == expected or cur <= 0:
                return x
            if cur < expected:
                pad = torch.zeros(*x.shape[:-1], expected - cur, device=x.device)
                return torch.cat([x, pad], dim=-1)
            return x[..., :expected]
        except Exception as e:
            _logger.warning("_align_to_component_input_dim 执行失败: %s", e)
            return x

    # ── 刺激计算 ──

    def _compute_stimulus(self, input_data: Dict[str, Any]) -> float:
        """计算输入刺激强度"""
        import numpy as np

        if not input_data:
            return 0.0

        hook = self._hooks.get("compute_stimulus")
        if hook:
            return hook(input_data)

        # 默认：各模态信号范数的加权平均
        weighted_sum = 0.0
        total_weight = 0.0
        mod_weights = {"vision": 1.5, "audio": 1.2, "text": 1.0, "touch": 1.3}

        for mod, weight in mod_weights.items():
            val = input_data.get(mod)
            if val is not None and isinstance(val, (np.ndarray, list)):
                norm = float(np.linalg.norm(np.array(val, dtype=np.float32)))
                weighted_sum += norm * weight
                total_weight += weight

        if total_weight == 0:
            return 0.0

        return min(1.0, weighted_sum / (total_weight * 10.0))

    def _compute_modality_intensities(self, input_data: Dict[str, Any]) -> Dict[str, float]:
        """计算各模态独立强度"""
        import numpy as np

        hook = self._hooks.get("compute_modality_intensities")
        if hook:
            return hook(input_data)

        result = {}
        for mod in ["vision", "audio", "text", "touch"]:
            val = input_data.get(mod)
            if val is not None and isinstance(val, (np.ndarray, list)):
                result[mod] = float(np.linalg.norm(np.array(val, dtype=np.float32))) / 10.0
        return result

    # ── 通用 invoke 调度 ──

    def _generic_invoke(self, stage_name: str, instances: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """通用 invoke 调度（回退机制）

        当没有专用 handler 钩子时，用 invoke_component 逐个调用组件。
        """
        out: Dict[str, Any] = {}

        try:
            invoke_hook = self._hooks.get("generic_invoke")
            if invoke_hook:
                hook_result = invoke_hook(stage_name, instances, state)
                if hook_result:
                    return hook_result
                # [P523-修复] hook 存在但对 rest（无 wiring/无 invoke 契约组件）
                # 返回空 → 短路导致 forward 兜底不执行，闲置组件仍闲置。
                # hook 空结果必须落到 forward 兜底（装配即消费）。
        except Exception as e:
            _logger.warning("_generic_invoke 执行失败: %s", e)

        # 尝试 wiring dispatch
        dispatch_hook = self._hooks.get("wiring_dispatch")
        if dispatch_hook:
            try:
                result = dispatch_hook(stage_name, instances, state)
                if result:
                    return result
            except Exception as e:  # noqa: BLE001 — L8 wiring 失败落到 forward 兜底
                _logger.warning("_generic_invoke 执行失败: %s", e)

        # 最终回退：对每个组件尝试 forward
        import numpy as np

        for name, inst in instances.items():
            if inst is None:
                continue
            try:
                if hasattr(inst, "forward"):
                    fused = state.get("fused")
                    if fused is not None and isinstance(fused, np.ndarray):
                        import torch

                        t = torch.from_numpy(fused[:64]).float()
                        if t.ndim == 1:
                            t = t.unsqueeze(0)
                        result = inst.forward(t)
                        state[f"auto_{name}"] = result
                        out[name] = "ok"
            except Exception as e:
                _logger.warning("_generic_invoke 执行失败: %s", e)
                out[name] = "skip"
        return out

    # ── 属性 ──

    @property
    def config(self) -> Dict[str, Any]:
        return self._config

    @property
    def flow_config(self) -> Dict[str, Any]:
        return self._flow_config

    @property
    def mode(self) -> str:
        return self._mode
