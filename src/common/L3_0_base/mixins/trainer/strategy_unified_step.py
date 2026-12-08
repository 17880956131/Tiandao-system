"""
[P344] 统一e2e单步策略Mixin

把training_engine.py里的统一端到端单步训练拆出来，
变成独立的可插拔策略。
"""

import logging
import os
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger(__name__)


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


def _diag_merge_log(tag: str, msg: str) -> None:
    """全脑梯度合并诊断日志（写盘 data/training_cache/gradient_merge_diag.log）。

    用于在完整装配下定位 `_compute_whole_brain_loss` 的降级路径
    （extra_feats 收集 / 全脑前向 / wb_loss 可用性）。
    L8：诊断失败仅静默跳过，绝不影响训练主流程。
    """
    try:
        import datetime
        _dir = os.path.join(_ROOT, "data", "cache")
        os.makedirs(_dir, exist_ok=True)
        _path = os.path.join(_dir, "gradient_merge_diag.log")
        _ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(_path, "a", encoding="utf-8") as _f:
            _f.write(f"[{_ts}] {tag}: {msg}\n")
    except Exception as e:
        _logger.debug("_diag_merge_log 操作失败: %s", e)


class UnifiedStepStrategyMixin:
    """[P344] 统一e2e单步策略Mixin

    提供功能：
    - run_unified_step()
    """

    def run_unified_step(self, text: str) -> Optional[Dict[str, Any]]:
        """[Phase 10-补丁8-2/补丁34] 统一 e2e 单步 — 供系统运行时调度与薄入口训练。

        [补丁34] 相位覆盖：默认仅 core_language（运行时兼容，非统一相位返回 None
        → orchestrator 原逻辑接管）；unified_training.yaml unified_engine.all_phases=true
        时五相位全部统一训练（正式训练薄入口）。

        与 train_step 的区别：e2e 不可用时直接返回 None（由调用方执行原逻辑），
        不递归委托 orchestrator.train_step（运行时调度者自身就是该 orchestrator）。
        补丁8-4：优先使用统一 e2e 专用优化器（仅四头+矩阵+全局态≈3.5M 参数，
        消除 454M 全参 zero_grad/step 遍历开销 → 落盘速率从数小时级降到分钟级）；
        专用优化器不可用时 L8 回退 self.optimizer。
        """
        # [补丁35] 全脑前向集成：间隔步切换全脑优化器（核心+全脑全参，L8 回退核心）
        use_wb = self._use_whole_brain_step()
        # [2026-10-09 全脑训练] 相位轮换：all_phases=true 时按 steps_per_epoch
        # 推进五相位（感知/语言/验证/知识/梦境），PhaseLossDispatcher 按
        # _current_phase 分发对应 loss。此前相位恒 core_language（配置声明≠执行）。
        try:
            adv = getattr(self, "_advance_phase", None)
            if callable(adv):
                adv()
        except Exception:  # noqa: BLE001 — L8 轮换失败不中断训练
            _logger.debug("相位轮换降级(跳过): 保持当前相位")
        # [修复 2026-08-17 全脑断点 P1-1] 懒加载组件（液态/体态/双通道视觉）参数
        # 延迟入优化器：首次激活后检测缺失 → 重建优化器（防梯度白算）
        self._sync_lazy_optimizer_params()
        opt = getattr(self, "_unified_optimizer", None) or self._ensure_unified_optimizer()
        _wb_opt = None
        if use_wb:
            _wb_opt = self._ensure_whole_brain_optimizer()
            if _wb_opt is not None:
                opt = _wb_opt
        if opt is None:
            if self.optimizer is None and not self.build_optimizer():
                return None
            opt = self.optimizer
        try:
            opt.zero_grad()
            # [2026-08-20 顺序反转·inplace 覆盖根治] 全脑步先算、主链后算：
            # soul.think（run_information_flow）与主链 e2e（E2ELanguageBridge）共享
            # CognitiveMatrixCore 实例——主链 bridge 前向 saved core 内部 [256,128]
            # 可复用 buffer（version N）后，全脑 think 二次驱动覆盖（version N+1）
            # → e2e_loss.backward() "AsStrided version N+1; expected N" 崩溃
            # （全脑步 None 死循环复现根因，diag 实测 version 6 expected 5）。
            # 反转后：全脑 think 写 buffer 在前（wb_loss 图不含 core——wb_state
            # 特征已 detach 参与融合），主链 bridge 后算 saved 为最新版本 →
            # backward 无后续覆盖，版本匹配。
            _wb_loss_pre = None
            if use_wb:
                try:
                    _wb_loss_pre = self._compute_whole_brain_loss()
                except Exception as _wbpe:  # noqa: BLE001 — L8
                    _diag_merge_log("wb_pre_error",
                                    f"{type(_wbpe).__name__}: {_wbpe}")
                    _wb_loss_pre = None
                # [并图 2026-08-23] 全脑前向成功（有 loss）但全脑优化器未接管
                # （_wb_opt is None）→ 本步 opt 是统一优化器，全脑全参不在其中，
                # 若仍并入 wb_loss 则梯度在算却从不 step（白算）。记失败触发隔离
                # 降级（≥2 次退纯语言 e2e），避免每个间隔步都做无收益的全脑前向。
                if _wb_loss_pre is not None and _wb_opt is None:
                    _logger.debug("全脑前向可用但全脑优化器不可用 → 跳过并图(记失败)")
                    self._mark_wb_failure()
            # 非统一相位 dispatcher 返回 None → 本方法返回 None 回退 orchestrator）
            try:
                from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
                    PhaseLossDispatcher,
                )
                e2e_loss = PhaseLossDispatcher.get_instance().compute_phase_loss(self)
            except Exception:  # noqa: BLE001 — L8
                e2e_loss = self._compute_unified_language_loss()
            if e2e_loss is not None:
                # [2026-08-19 系统论诊断②] 系统级任务目标：loss 源动态权重
                # （TaskGoalWeighting：映射效用源→短板补强；enabled=false 恒 1.0
                # 零回归；L8 异常回退 1.0）
                try:
                    from common.L4_0_engines.cognitive.task_goal_weighting import (
                        TaskGoalWeighting,
                    )
                    _tgw = TaskGoalWeighting.get_instance().weight_for
                except Exception:  # noqa: BLE001 — L8
                    _tgw = lambda _s: 1.0  # noqa: E731
                # [2026-08-19 系统论诊断③] loss 源数值健康监控（只读记录各源值/
                # 贡献占比/NaN 异常；enabled=false 零回归；L8 异常不阻塞）
                try:
                    from common.L4_0_engines.cognitive.loss_source_monitor import (
                        LossSourceMonitor,
                    )
                    _lsm = LossSourceMonitor.get_instance().record
                except Exception:  # noqa: BLE001 — L8
                    _lsm = lambda *_a, **_k: None  # noqa: E731
                try:
                    _e2e_v = (float(e2e_loss.detach().item())
                              if isinstance(e2e_loss, torch.Tensor)
                              else float(e2e_loss))
                    _lsm("e2e_language", _e2e_v)
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [读文本脑内多模态想象 2026-08-26 loss 入谱] 文本想象 grounding 损失项
                # 作为独立 loss 源登记进 LossSourceMonitor 谱（e2e_language 已含它，此处
                # 再单列便于定位想象通道是否真实参与训练；权重 0/未激活 → 桥不写该键 →
                # 跳过。只读登记不干预训练；L8 异常仅记录不阻塞主流程）。
                try:
                    from common.L4_0_engines.cognitive.e2e_language_bridge import (
                        E2ELanguageBridge,
                    )
                    _br = E2ELanguageBridge.get_instance()
                    _imag = getattr(_br, "_activation", {}).get("imagination", {})
                    _iw = (_imag or {}).get("last_weighted")
                    if _iw is not None:
                        _lsm("text_imagination", float(_iw))
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [Phase 10-补丁10] 世界模型预测误差并入统一训练（仅统一相位，L8 跳过；
                # 非统一相位 e2e_loss=None → 不并入，直接回退 orchestrator）
                # [2026-08-25 统一训练引擎·scope] 世界模型预测误差：full/video 并入
                # （多模态状态预测）；language/image 单独区训练禁用（只含该区域梯度）。
                try:
                    from common.L4_0_engines.cognitive.world_model_train import (
                        WorldModelTrainHook,
                    )
                    if self._scope() in ("full", "video"):
                        wm_loss = WorldModelTrainHook.get_instance().compute_loss()
                        if wm_loss is not None:
                            _lsm("world_model", float(wm_loss.detach().item())
                                 if isinstance(wm_loss, torch.Tensor)
                                 else float(wm_loss))
                            e2e_loss = e2e_loss + _tgw("world_model") * wm_loss
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [P80] 文字↔音频模态对齐 loss 并入（自研反向 STT 底座：SAPI5 合成
                # 配对+已知文本，训练中自训跨模态对齐，零第三方权重；L8：配对/TTS/
                # 编码器不可用 → None 跳过，不阻塞主训练）
                # [2026-08-25 统一训练引擎·scope] 文字↔感知参数扩散：全 scope 并入。
                # 它只用自身源（真实视频/合成字形·音频）与文本锚点，梯度只落在感知
                # 编码器 + _percept_proj + BPE embedding（正是要扩散的区域）；L8 降级返回
                # None 不阻塞。language/image scope 也跑→任何 scope 下持续"文本→感知"扩散。
                try:
                    from common.L4_0_engines.cognitive.modality_align_trainer import (
                        ModalityAlignTrainer,
                    )
                    if self._scope() in ("full", "language", "video", "image"):
                        ma_loss = ModalityAlignTrainer.get_instance().compute_loss(self)
                        if ma_loss is not None:
                            _lsm("modality_align", float(ma_loss.detach().item())
                                 if isinstance(ma_loss, torch.Tensor)
                                 else float(ma_loss))
                            e2e_loss = e2e_loss + _tgw("modality_align") * ma_loss
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [读文本脑内多模态想象 A 2026-08-25] 统一跨模态 latent 对齐 loss 并入：
                # 感知↔世界↔想象四通道对齐，梯度真实回传感知编码器+_percept_proj+
                # text_proj/decoder+BPE embedding+本层投影（正是要扩散的区域）；L8 降级
                # 返回 None 不阻塞。全 scope 并入（任何 scope 下持续"感知↔世界↔想象"扩散）。
                try:
                    from common.L4_0_engines.cognitive.unified_cross_modal_align import (
                        UnifiedCrossModalLatentAligner,
                    )
                    _ucma_loss = UnifiedCrossModalLatentAligner.get_instance().compute_loss(self)
                    if _ucma_loss is not None:
                        _lsm("unified_cross_modal", float(_ucma_loss.detach().item())
                             if isinstance(_ucma_loss, torch.Tensor)
                             else float(_ucma_loss))
                        e2e_loss = e2e_loss + _tgw("unified_cross_modal") * _ucma_loss
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [补丁35] 全脑前向 loss 并入（BrainSoul.think 全脑信息流梯度贯穿；
                # [2026-08-20 顺序反转] wb_loss 已在主链前预计算（_wb_loss_pre），
                # 此处仅并入——全脑 think 先驱动共享 core 写 buffer，主链 bridge
                # 后算 saved 最新版本，backward 无 inplace 覆盖；
                # [并图 2026-08-23] 仅当全脑优化器接管（_wb_opt 非空）才并入：
                # _wb_opt 为空意味着本步 opt 是统一优化器，全脑全参不在其中，
                # 并入 wb_loss 只会让全脑参数梯度"在算却不下"（白算）——跳过并记失败。
                # L8：全脑不可用跳过，不阻塞核心训练）
                if use_wb and _wb_opt is not None and _wb_loss_pre is not None:
                    _lsm("whole_brain", float(_wb_loss_pre.detach().item())
                         if isinstance(_wb_loss_pre, torch.Tensor)
                         else float(_wb_loss_pre))
                    e2e_loss = (e2e_loss
                                + float(self._wb_config().get("loss_weight", 0.5))
                                * _tgw("whole_brain") * _wb_loss_pre)
                # [2026-08-19 双链合一] 全脑 39 组件训练链单步窗口训练（按间隔调度，
                # 独立优化器，不影响主链 backward；L8：不可用记录降级不阻塞）
                try:
                    self._maybe_train_whole_brain_chain()
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [2026-08-19 系统论诊断⑧] 记忆→训练消费（天书→语料→低比例混入，
                # 默认关零回归；L8：天书不可用/沉淀失败记录降级不阻塞）
                try:
                    from common.L4_0_engines.cognitive.memory_to_corpus import (
                        MemoryToCorpusHook,
                    )
                    MemoryToCorpusHook.get_instance().maybe_consume(self._global_step)
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [2026-08-19 系统论诊断⑥] 自适应训练调节：间隔步评估→不达标自动
                # 续训→再评估（训练→评估→再训练自组织闭环；默认关零回归；
                # L8：评估/续训不可用记录降级不阻塞主训练）
                try:
                    from common.L4_0_engines.cognitive.adaptive_training import (
                        AdaptiveTrainingRegulator,
                    )
                    AdaptiveTrainingRegulator.get_instance().maybe_check(
                        self._global_step, self)
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
                # [P348-P0B] MTP 多 Token 预测损失并入统一训练图：权重>0 时读 e2e
                # 前向导出的隐藏态/目标 token 计算 MTP 头交叉熵，使 MTP 头梯度回传
                # 四头/认知矩阵（原为占位无梯度）。默认关
                # （unified_engine.mtp.enabled=false）→ _mtp_loss_weight=0 → 返回
                # None → 零回归（L8）。头参数由 _sync_lazy_optimizer_params 同步。
                try:
                    _mtp_loss = self._compute_mtp_loss(text)
                    if _mtp_loss is not None:
                        _lsm("mtp", float(_mtp_loss.detach().item())
                             if isinstance(_mtp_loss, torch.Tensor)
                             else float(_mtp_loss))
                        e2e_loss = e2e_loss + self._mtp_loss_weight * _mtp_loss
                except Exception as e:
                    _logger.debug("run_unified_step 操作失败: %s", e)
            if e2e_loss is None:
                # [P140-优化] e2e_loss None 自动重试：直接调用 _compute_unified_language_loss
                # （原 P139 只在异常时回退，PhaseLossDispatcher 正常返回None时不重试→成功率低）。
                # 先试 PhaseLossDispatcher（统一相位分发），失败/None 再直接调底层方法，双保险。
                try:
                    from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
                        PhaseLossDispatcher)
                    e2e_loss = PhaseLossDispatcher.get_instance().compute_phase_loss(self)
                except Exception:
                    e2e_loss = None
                if e2e_loss is None:
                    e2e_loss = self._compute_unified_language_loss()
            if e2e_loss is None:
                if use_wb:
                    self._mark_wb_failure()
                return None
            if isinstance(e2e_loss, torch.Tensor) and e2e_loss.requires_grad:
                # [2026-08-21 统一训练图] merge_loss_into_main：窗口 loss 并入主链
                # 同一张计算图 → 单次 backward + 统一优化器 step（组件参数已在
                # 统一优化器）——38 组件与主链真统一（非独立窗口 backward）
                _cwl = getattr(self, "_chain_window_loss", None)
                if _cwl is not None:
                    e2e_loss = e2e_loss + _cwl
                    self._chain_window_loss = None
                # [NaN/Inf 双闸门] loss 非有限不 backward；梯度范数非有限不 step，
                # 杜绝 NaN 经优化器写入权重。grad_norm 落 self 与返回 metrics。
                self._last_grad_norm = None
                self._last_skipped_nonfinite = False
                if bool(torch.isfinite(e2e_loss).all().item()):
                    e2e_loss.backward()
                    params = [p for pg in opt.param_groups
                              for p in pg["params"]]
                    if self._grad_clip > 0:
                        _gn = torch.nn.utils.clip_grad_norm_(params, self._grad_clip)
                    else:
                        _gn = torch.nn.utils.get_total_norm(params)
                    self._last_grad_norm = float(_gn.detach().cpu().item())
                    # [自动发现 2026-08-24] 运行时梯度白算诊断：backward 后检测"进了 e2e
                    # 损失图、产生了 .grad，但参数不在当前 step 优化器内"的梯度白算参数，
                    # 记审计清单并（auto_heal 开时）并入候选自愈——使任何漏登记机制在
                    # 运行被捕获后于下一步重建优化器时纳入，断点自动闭合，无需改白名单。
                    self._run_gradient_whitespace_diag(opt)
                    if bool(torch.isfinite(_gn).all().item()):
                        opt.step()
                    else:
                        self._last_skipped_nonfinite = True
                        _logger.warning(
                            "run_unified_step 跳过 optimizer.step(): 梯度非有限 grad_norm=%s",
                            self._last_grad_norm)
                else:
                    self._last_skipped_nonfinite = True
                    _logger.warning(
                        "run_unified_step 跳过 backward/step(): loss 非有限 loss=%s",
                        float(e2e_loss.item()))
                # [2026-09-13 三优化器并图] 合并优化器独占调度时推进其绑定调度器（修缺
                # P3：并图后 opt 非 self.optimizer，原守卫为假 → LR 冻结）。未开启并图
                # （_merged_optimizer 为 None）→ 落到原守卫，逻辑逐字不变（零回归）。
                if opt is self._merged_optimizer and self._merged_scheduler is not None:
                    self._merged_scheduler.step()
                elif opt is self.optimizer and self.scheduler is not None:
                    self.scheduler.step()
                loss_val = float(e2e_loss.item())
            else:
                loss_val = float(e2e_loss)
            # [2026-08-20 L8 防死循环] 单步成功（含全脑 loss 并入成功）→ 失败计数清零
            if use_wb:
                self._wb_fail_streak = 0
            self._global_step += 1
            phase_losses = self._phase_losses.setdefault(self._current_phase, [])
            phase_losses.append(loss_val)
            # [P274] 认知张量同步：bridge 四头语义向量 → 引擎（供 respond 路径 B 语言树生成）
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import (
                    E2ELanguageBridge,
                )
                _br_274 = E2ELanguageBridge.get_instance()
                _cv_274 = getattr(_br_274, "_last_cognitive_vec", None)
                if _cv_274 is not None:
                    self._last_cognitive_tensor = (_cv_274.detach()
                                                    if hasattr(_cv_274, "detach")
                                                    else _cv_274)
            except Exception as e:
                _logger.debug("run_unified_step 操作失败: %s", e)
            # [Phase 10-补丁24] 训练→压缩→再训练闭环：每 interval_steps 触发一轮压缩并回注
            # 配置驱动（unified_training.yaml compression 段），L8 降级：失败仅 warning
            try:
                from common.L4_0_engines.training.whole_brain.compression_hook import (
                    WholeBrainCompressionHook,
                )
                WholeBrainCompressionHook.get_instance().maybe_compress(self._global_step)
            except Exception as e:
                _logger.debug("run_unified_step 操作失败: %s", e)
            # [2026-08-28 权重治理] 持续稀疏化+剪枝+量化压缩+checkpoint清理（笔记本防膨胀）
            try:
                from common.L4_0_engines.training.whole_brain.weight_governance_hook import (
                    WeightGovernanceHook,
                )
                WeightGovernanceHook.get_instance().maybe_govern(self._global_step)
            except Exception as e:
                _logger.debug("run_unified_step 操作失败: %s", e)
            # [SIOF 方向2 2026-09-10] 自我递增优化框架运行态接入：真实 loss（LossSourceMonitor）
            # + 真实效用（UtilitySignal）驱动全脑各脑区增长闭环（配置驱动
            # self_incremental.enabled，默认关零回归；L8 异常记日志降级不中断训练）。
            # [P273] 对齐：统一走 _siof_step（与 train_joint_step 共用，防接入点脱节）。
            self._siof_step(self._global_step)
            # [补丁34] 统一产物落盘：checkpoint 节奏 = epoch_steps（P833 改造）
            # [P48-R20 世代定义整改]：世代=训练周期（epoch）末整体产物，不再每 50 步生成。
            # [P833 硬编码 %50→%epoch_steps]（P832 关键局限：AND 条件 LCM(50,epoch_steps)=50
            #   使 push_generation 实际触发间隔=50 而非 epoch_steps；本线将外层闸门改为
            #   %epoch_steps 配置驱动，push_generation 随 epoch_steps 真正生效）。
            #   kill switch：_get_epoch_steps() 异常/非正时回退 50（历史默认），不改变无配置行为。
            _epoch_steps_p833 = self._get_epoch_steps()
            try:
                _gate_p833 = int(_epoch_steps_p833) if _epoch_steps_p833 and int(_epoch_steps_p833) > 0 else 50
            except Exception:  # noqa: BLE001 — P833 kill switch
                _gate_p833 = 50
            if self._global_step % _gate_p833 == 0:
                self._persist_training_outputs(
                    loss_val,
                    push_generation=bool(_epoch_steps_p833 and self._global_step % _epoch_steps_p833 == 0))
                # [2026-08-23 7.6-B] 天阶清洗环 post_checkpoint 钩子（fail_soft）
                self._trigger_post_checkpoint_cleansing()
            return {"loss": loss_val, "phase": self._current_phase,
                    "step": self._global_step, "phase_step": len(phase_losses),
                    "grad_norm": self._last_grad_norm,
                    "skipped_nonfinite": self._last_skipped_nonfinite}
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            _logger.debug("统一 e2e 单步降级(回退原逻辑): %s", e)
            # [2026-08-20 崩溃栈诊断] 完整 traceback 写入 diag（此前仅一行错误
            # 信息无法定位 [256,128] AsStrided inplace 崩溃的组件/操作）
            try:
                import traceback as _tb
                _diag_merge_log("run_step_error",
                                f"{type(e).__name__}: {e} @step={self._global_step}\n"
                                + _tb.format_exc(limit=12))
            except Exception:  # noqa: BLE001
                _diag_merge_log("run_step_error",
                                f"{type(e).__name__}: {e} @step={self._global_step}")
            if use_wb:
                self._mark_wb_failure()
            return None
