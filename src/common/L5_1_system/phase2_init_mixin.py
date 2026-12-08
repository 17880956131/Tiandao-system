# -*- coding: utf-8 -*-
"""
Phase2 初始化 Mixin — 从 whole_brain_system_init.py 拆分

模块说明: TiandaoSystem Phase2 初始化逻辑（全脑模型构建+胼胝体注册+降级回退）。
基类来源: WholeBrainSystemInitMixin（原 whole_brain_system_init.py）
拆分日期: 2026-10-08

模块级全局变量 _corpus_callosum 定义在 init_globals.py，
本 Mixin 顶层单向导入访问（无循环依赖）。
"""
from __future__ import annotations

import logging
import os
import threading
import time

import common.L5_1_system.init_globals as _wbs
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger(__name__)


class Phase2InitMixin:
    """Phase2 初始化 Mixin（全脑模型构建+胼胝体注册+降级回退）"""

    def _init_phase2(self):
        """Phase 2：InitStrategyEngine 驱动的后台并行初始化"""
        try:
            self._phase2_start = time.time()
            self._logger.info("=" * 40)
            self._logger.info("   Phase 2 — InitStrategyEngine 并行/异步初始化")
            self._logger.info("=" * 40)

            try:
                from common.L4_0_engines.agents.strategy.init_engine import InitStrategyEngine
            except ImportError:
                raise ImportError("InitStrategyEngine not available")

            base = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(base))),
                "configs", "modules", "_init_strategy.yaml"
            )
            engine = InitStrategyEngine(config_path)
            self._init_engine = engine

            # 总超时：90s 内必须完成，否则回退
            import threading
            engine_started = threading.Event()
            engine_result = [None]

            def _run_engine():
                try:
                    hud = getattr(self, '_hud', None)

                    def _hud_progress(group_key, done, total, label):
                        if hud:
                            hud.update_phase("Phase2 并行初始化")
                            hud.progress(group_key, done, total, label)
                            hud.refresh()

                    engine_result[0] = engine.execute(
                        depth_groups=self._depth_groups,
                        exec_step_fn=self._exec_step,
                        model_build_fn=self._build_model,
                        post_init_fn=self._run_post_init,
                        start_time=self._phase2_start,
                        progress_cb=_hud_progress,
                    )
                finally:
                    engine_started.set()

            t = threading.Thread(target=_run_engine, daemon=True)
            t.start()
            timeout_sec = self._global_timeout or 90
            t.join(timeout=timeout_sec)

            if t.is_alive() or engine_result[0] is None:
                # [P494 修复] 超时回退前先通知后台 execute 线程停止，
                # 否则并行初始化线程继续跑，与串行回退重复装配（胼胝体左右半球反复覆盖根因）。
                try:
                    engine.stop()
                except Exception as e:  # noqa: BLE001
                    handle_init_error("phase2_init_mixin", e, logger=self._logger)
                    _logger.debug("_init_phase2 操作失败: %s", e)
                # [N5 假超时双跑治理] 把后台 daemon 线程与结果引用挂到 self，
                # 供 _init_phase2_fallback 在重跑 _run_post_init() 前 join 判断：
                # 若后台 execute（含 Phase C post_init）已完成，则跳过回退的 post_init，
                # 避免两套 post_init 并发 mutate self.*。stop() 仅置 Event，post_init 内部
                # 无协作检查，故后台线程不会立即死，必须 join 确认。
                self._phase2_bg_thread = t
                self._phase2_engine_result = engine_result
                raise TimeoutError(f"InitStrategyEngine 超时 ({timeout_sec}s)，回退串行")

            report = engine_result[0]

            self._startup_report = report
            self._startup_executed = report.total_ok
            self._startup_skipped = report.total_failed + sum(
                p.failed for p in report.phases
            )

            self._logger.info("  [Phase2] 完成: %s — %d ok, %d failed, %.1fs",
                            report.status, report.total_ok, report.total_failed,
                            report.total_elapsed_ms / 1000)

        except Exception as e:  # noqa: BLE001
            handle_init_error("phase2_init_mixin", e, logger=self._logger)
            self._logger.error("[Phase2] InitStrategyEngine 失败，回退: %s", e)
            self._phase2_error = str(e)
            # [P561] 失败原因可见化（此前仅落属性不回显——fallback 后原因不可查）
            self._logger.error("[Phase2] 失败详情: %s", str(e)[:200])
            self._init_phase2_fallback()
        else:
            # [P486+1] 正常装配路径也显式执行后处理（含训练-服务协调器/资源计量等装配）：
            # 原仅经 InitEngine post_init_fn 触发（engine 内部时序可能跳过/异常被吞），
            # 显式调用确保协调器装配不遗漏；协调器 start 幂等防重。
            try:
                self._run_post_init()
            except Exception as e:  # noqa: BLE001
                handle_init_error("phase2_init_mixin", e, logger=self._logger)
                self._logger.error("[Phase2] _run_post_init 失败: %s", e)
            self._log_startup_health()
        finally:
            self.is_fully_ready = True
            self._init_phase2_complete = True
            # [P561·日志树] 统一就绪标记（可 grep 定位启动完成）
            self._logger.info(
                "[Phase2] ✅ 系统完全就绪 is_fully_ready=True "
                "(phase2_complete=%s)", self._init_phase2_complete)

            # ── HUD 完成 ──
            if self._hud:
                try:
                    self._hud.set_ready(True, True)
                    self._hud.set_model(
                        len(self.model_architecture.layers) if self.model_architecture else 0,
                        sum(len(v) for v in self.model_architecture.layers.values())
                        if self.model_architecture else 0,
                    )
                    self._hud.update_phase("就绪", "全部完成")
                    self._hud.refresh()
                    self._hud.stop()
                except Exception as e:  # noqa: BLE001
                    handle_init_error("phase2_init_mixin", e, logger=self._logger)
                    _logger.debug("model build skip: %s", e)

    def _build_model(self):
        """模型架构装配回调（供 InitStrategyEngine 调用）"""
        try:
            from common.L4_0_engines.modeling.model.architecture_builder \
                import ModelArchitectureBuilder
            import os
            base = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(base))),
                "configs", "modules", "_model_architecture.yaml"
            )
            builder = ModelArchitectureBuilder(config_path)
            model = builder.build()
            self.model_architecture = model
            self._logger.info("[InitEngine] 模型架构: %d层, %d模块",
                            len(model.layers),
                            sum(len(v) for v in model.layers.values()))

            # ── 注册主模型到胼胝体 ──
            self._register_model_to_corpus_callosum()

            # [P494 修复] 模型装配完成即绑定全局 ModelSystemBridge（L5 系统访问全脑模型的唯一入口）。
            # 原桥接器从未被任何装配点 bind() → 模型永远不可用（写了≠接上）。
            try:
                from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge
                get_model_system_bridge().bind(model=self.model_architecture)
                self._logger.info("[InitEngine] ModelSystemBridge 已绑定全脑模型")
            except Exception as _be:  # noqa: BLE001
                handle_init_error("phase2_init_mixin", _be, logger=self._logger)
                self._logger.warning("[InitEngine] ModelSystemBridge 绑定失败: %s", _be)

            if self._hud:
                try:
                    self._hud.event(
                        f"模型构建完成: {len(model.layers)}层 "
                        f"{sum(len(v) for v in model.layers.values())}模块")
                    self._hud.refresh()
                except Exception as e:  # noqa: BLE001
                    handle_init_error("phase2_init_mixin", e, logger=self._logger)
                    _logger.debug("model build skip: %s", e)
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase2_init_mixin", e, logger=self._logger)
            self._logger.warning("[InitEngine] 模型构建跳过: %s", e)

    def _register_model_to_corpus_callosum(self):
        """将主模型注册到胼胝体作为左右半球

        关键连接：
        - 左半球：认知意识矩阵（ConsciousCognitiveMatrix）
        - 右半球：脉冲神经网络处理器（SNNProcessor）
        - 脉冲纤维束：SNN输出 → 认知意识矩阵输入（感知→认知）
        """
        # _wbs 从模块顶层导入（init_globals 单向依赖）
        if _wbs._corpus_callosum is None:
            return
        try:
            from common.L4_0_engines.modeling.corpus_callosum.hemisphere import Hemisphere

            left_hemi = Hemisphere(
                name="left_cognitive",
                lateralization=["language", "reasoning", "abstract_thinking",
                                "planning", "consciousness"],
            )

            right_hemi = Hemisphere(
                name="right_perceptual",
                lateralization=["vision", "audition", "spatial", "motor_planning", "spiking"],
            )

            # ── 连接认知意识矩阵到左半球 ──
            ccm = None
            if hasattr(self, 'dual_cognitive') and self.dual_cognitive:
                ccm = self.dual_cognitive
            elif hasattr(self, '_extension_modules'):
                ccm = self._extension_modules.get('dual_cognitive')

            # ── 连接 SNNProcessor 到右半球 ──
            snn_processor = None
            if hasattr(self, '_extension_modules'):
                snn_processor = self._extension_modules.get('snn_processor')
            if snn_processor is None and hasattr(self, 'model_architecture'):
                model_arch = self.model_architecture
                if hasattr(model_arch, 'main_module') and model_arch.main_module:
                    if hasattr(model_arch.main_module, 'snn'):
                        snn_processor = model_arch.main_module.snn

            # 设置处理器
            def left_processor(data):
                if ccm and hasattr(ccm, 'update'):
                    try:
                        if isinstance(data, dict):
                            spike_features = data.get('spike_features', [])
                            if spike_features:
                                sensory_input = (
                                    np.array(spike_features)
                                    if isinstance(spike_features, list)
                                    else spike_features)
                                return ccm.update(sensory_input)
                            return ccm.update(np.array([]))
                        return ccm.update(np.array(data) if data else np.array([]))
                    except Exception as e:
                        _logger.debug("post-init skip: %s", e)
                if hasattr(self, 'model_architecture') and self.model_architecture:
                    model_arch = self.model_architecture
                    if hasattr(model_arch, 'main_module') and model_arch.main_module:
                        if hasattr(model_arch.main_module, 'respond'):
                            if isinstance(data, str):
                                return model_arch.main_module.respond(data)
                            if isinstance(data, dict):
                                prompt = data.get('prompt', '')
                                if prompt:
                                    return model_arch.main_module.respond(prompt)
                        if hasattr(model_arch.main_module, 'forward'):
                            try:
                                import torch
                                if isinstance(data, torch.Tensor):
                                    return model_arch.main_module.forward(data)
                            except Exception as e:
                                _logger.debug("post-init skip: %s", e)
                return data

            def right_processor(data):
                if snn_processor and hasattr(snn_processor, 'process'):
                    try:
                        result = snn_processor.process(data)
                        spike_counts = []
                        activation_energy = 0.0
                        if isinstance(result, dict):
                            spike_counts = result.get('spike_counts', result.get('counts', []))
                            activation_energy = result.get(
                                'energy',
                                result.get('activation_energy', 0.0))
                        elif isinstance(result, (list, tuple)):
                            spike_counts = result
                            activation_energy = float(len(result))
                        return {
                            "spike_counts": spike_counts,
                            "spike_rates": [],
                            "spike_timings": [],
                            "activation_energy": activation_energy,
                        }
                    except Exception as e:
                        _logger.debug("post-init skip: %s", e)
                if hasattr(self, 'model_architecture') and self.model_architecture:
                    model_arch = self.model_architecture
                    if hasattr(model_arch, 'extract_vision_features'):
                        try:
                            return model_arch.extract_vision_features(data)
                        except Exception as e:
                            _logger.debug("post-init skip: %s", e)
                return data

            # [P494 修复] 幂等复用：基础结构先建（left_cognitive/right_perceptual），
            # 若已有半球（如 visual_memory 共建者先注册）则复用现有实例施加 processor，
            # 不再 new 后覆盖——覆盖会丢失 builder/reviewer 分工与另一处 lateralization。
            _exist_l = _wbs._corpus_callosum.get_hemisphere("left")
            if _exist_l is not None:
                left_hemi = _exist_l
                _logger.debug("   [胼胝体] 复用现有 left 半球(%s) 施加 processor", left_hemi.name)
            left_hemi.set_processor(left_processor)
            _exist_r = _wbs._corpus_callosum.get_hemisphere("right")
            if _exist_r is not None:
                right_hemi = _exist_r
                _logger.debug("   [胼胝体] 复用现有 right 半球(%s) 施加 processor", right_hemi.name)
            right_hemi.set_processor(right_processor)

            left_hemi.activate()
            right_hemi.activate()

            _wbs._corpus_callosum.register_hemisphere("left", left_hemi)
            _wbs._corpus_callosum.register_hemisphere("right", right_hemi)

            self._logger.info("   [胼胝体] 左右半球已注册: 左=认知(含意识矩阵), 右=感知(含SNN)")

            # ── 建立脉冲纤维束连接 ──
            if _wbs._corpus_callosum.has_tract("spike"):
                # 测试脉冲传递：SNN → 认知意识矩阵
                test_spike_data = {
                    "spike_counts": [1, 0, 1, 0, 1, 0, 1, 0],
                    "spike_rates": [0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0],
                    "activation_energy": 4.0,
                }
                transmit_result = _wbs._corpus_callosum.transmit(
                    source="right",
                    target="left",
                    data=test_spike_data,
                    tract_name="spike",
                )
                if transmit_result:
                    self._logger.info("   [脉冲纤维束] SNN→意识矩阵连接已建立")
                else:
                    self._logger.warning("   [脉冲纤维束] 传递测试失败")
            else:
                self._logger.warning("   [脉冲纤维束] 未找到 spike 纤维束")

        except Exception as e:  # noqa: BLE001
            handle_init_error("phase2_init_mixin", e, logger=self._logger)
            self._logger.warning("   [胼胝体] 半球注册失败: %s", e)

    def _init_phase2_fallback(self):
        """InitStrategyEngine 不可用时的回退方案"""
        executed = 0
        skipped = 0
        self._init_failed_steps.clear()
        self._init_completed_steps.clear()
        for depth, group in enumerate(self._depth_groups):
            if not group:
                continue
            for step in group:
                method_name = step.get("method", "?")
                try:
                    self._exec_step(step)
                    executed += 1
                except Exception as e:  # noqa: BLE001
                    handle_init_error("phase2_init_mixin", e, logger=self._logger)
                    self._init_failed_steps.append(f"{method_name}: {str(e)[:80]}")
                    skipped += 1
        self._startup_executed = executed
        self._startup_skipped = skipped

        if skipped > 0:
            self._logger.warning("[Phase2] 回退完成: %d/%d (跳过%d)",
                                executed, executed + skipped, skipped)
            for f in self._init_failed_steps[:5]:
                self._logger.warning("  失败: %s", f)
        else:
            self._logger.info("[Phase2] 回退完成: %d/%d", executed, executed + skipped)

        # [P561-循环解] 回退 33/33 完成即置就绪（服务先行）：此前就绪打印在
        # _build_model/_run_post_init 之后——语言树 merge 冷加载 13~16GB 卡住时
        # 就绪永远打不出 → 守护/外部状态长期"未就绪" → 反复重启。回退完成
        # = 启动链核心步已全部顺序执行，模型构建/装配随后后台继续。
        self.is_fully_ready = True
        self._init_phase2_complete = True
        self._logger.info(
            "[Phase2 fallback] ✅ 系统完全就绪 is_fully_ready=True "
            "(回退完成先行，模型构建随后)")
        try:
            self._build_model()
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase2_init_mixin", e, logger=self._logger)
            self._logger.error("[Phase2 fallback] _build_model 失败: %s", e)

        # [N5 假超时双跑治理] 回退重跑 post_init 前，先等后台 daemon 线程收尾。
        # 判据：join(300s) 返回后线程已死且 engine_result[0] 非 None
        #       → 后台 execute 已完成 Phase C post_init → 跳过回退的 _run_post_init()。
        # 否则（join 超时线程仍活 / 结果未就绪）→ 维持现状重跑 post_init。
        # 实测（PID 88520, 2026-11-07）：post_init 总耗时 9m38s，360s 超时后后台仍跑
        # 248s 才出横幅；join 120s 覆盖不到 248s 缺口（6cb4127f 教训），抬至 300s 覆盖
        # 248s + 52s 余量。主修复是 phase2_timeout 360→900（system.yaml），让主线程
        # 正常路径等后台跑完、不触发回退；本 join 仅作万一仍超时的兜底。
        bg_t = getattr(self, "_phase2_bg_thread", None)
        bg_res = getattr(self, "_phase2_engine_result", None)
        _skip_fallback_post = False
        if bg_t is not None:
            _wt0 = time.time()
            bg_t.join(timeout=300)
            _wait_s = time.time() - _wt0
            _alive = bg_t.is_alive()
            _res_ready = bool(bg_res) and bg_res[0] is not None
            if not _alive and _res_ready:
                _skip_fallback_post = True
                self._logger.info(
                    "[Phase2 fallback] 后台 execute 已完成 (join=%.1fs, alive=%s) → "
                    "跳过回退 _run_post_init()，避免双跑",
                    _wait_s, _alive)
            else:
                self._logger.info(
                    "[Phase2 fallback] 后台线程未在 120s 内收尾 (alive=%s, result_ready=%s, "
                    "join=%.1fs) → 维持回退重跑 _run_post_init()",
                    _alive, _res_ready, _wait_s)
        else:
            self._logger.info(
                "[Phase2 fallback] 无后台线程引用（非超时路径）→ 正常重跑 _run_post_init()")

        if not _skip_fallback_post:
            try:
                self._run_post_init()
            except Exception as e:  # noqa: BLE001
                handle_init_error("phase2_init_mixin", e, logger=self._logger)
                self._logger.error("[Phase2 fallback] _run_post_init 失败: %s", e)
