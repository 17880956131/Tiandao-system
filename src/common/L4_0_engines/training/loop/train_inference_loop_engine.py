# -*- coding: utf-8 -*-
"""
TrainInferenceLoopEngine — 训练和推理循环配置引擎
================================================

根据配置文件来执行训练和推理的循环。

使用方式：
  engine = TrainInferenceLoopEngine(config_path)
  engine.run()

创建时间：2026-09-18
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)


# [P634] 模块级全局就绪标志（跨实例共享，非实例属性）
_P634_ENGINE_READY = False


class TrainInferenceLoopEngine:
    """训练和推理循环配置引擎"""

    def __init__(self, config_path: Optional[str] = None):
        """初始化配置引擎

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._scheduler = None  # [2026-10-08 下沉恢复] ContinuousBatchScheduler 惰性装配
        self._system = None

    def _load_config(self) -> Dict[str, Any]:
        """加载配置"""
        import yaml

        if self.config_path is None:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            # 修正配置路径！实际配置在 configs/services/training/unified/train_infer_loop.yaml
            self.config_path = PROJECT_ROOT / "configs" / "services" / "training" / "unified" / "train_infer_loop.yaml"

        if Path(self.config_path).exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            logger.info("训练和推理循环配置加载: %s", self.config_path)
            return config
        else:
            logger.warning("配置文件不存在，使用默认配置: %s", self.config_path)
            return self._default_config()

    def _default_config(self) -> Dict[str, Any]:
        """默认配置"""
        return {
            "loop": {
                "max_steps": 100,
                "train_step": {
                    "enabled": True,
                    "config": {
                        "batch_size": 4,
                        "modalities": ["vision", "auditory", "language"],
                        "loss_functions": [
                            "reconstruction_loss",
                            "alignment_loss",
                            "regularization_loss",
                        ],
                        "optimizer": "adamw",
                        "learning_rate": 1e-3,
                        "weight_decay": 1e-5,
                    },
                },
                "inference_step": {
                    "enabled": True,
                    "interval": 5,
                    "config": {
                        "input_type": "real_time",
                        "deterministic": True,
                    },
                },
            },
        }

    def run(self, system: Any) -> None:
        """运行训练和推理的循环

        Args:
            system: 天道系统实例
        """
        loop_config = self.config.get("loop", {})
        max_steps = loop_config.get("max_steps", 100)

        train_step_config = loop_config.get("train_step", {})
        train_enabled = train_step_config.get("enabled", True)

        inference_step_config = loop_config.get("inference_step", {})
        inference_enabled = inference_step_config.get("enabled", True)
        inference_interval = inference_step_config.get("interval", 5)

        self._system = system  # 供 submit_inference / 调度器装配使用
        # [P690] 跨会话合并：boot 后若存在 trainable_live_state.npy 则覆盖训练参数（向后兼容，缺失则跳过）
        try:
            import numpy as _np, os as _os
            from common.L5_0_core.path_canon import path_canon as _pc
            _side = _os.path.join(_pc.canonicalize("data/weights/current"), "trainable_live_state.npy")
            if _os.path.exists(_side):
                _saved = _np.load(_side, allow_pickle=True).item()
                _sd = dict(getattr(system, "named_parameters", lambda: [])())
                _hit = 0
                for _k, _v in _saved.items():
                    if _k in _sd:
                        try:
                            import torch as _th
                            with _th.no_grad():
                                _sd[_k].copy_(_th.as_tensor(_v, dtype=_sd[_k].dtype))
                            _hit += 1
                        except Exception as e:  # noqa: BLE001
                            logger.warning("run 执行失败: %s", e)
                logger.info("[P690] 跨会话加载: sidecar=%s 命中=%d/%d", _side, _hit, len(_saved))
        except Exception as _me:  # noqa: BLE001
            logger.warning("[P690] 跨会话合并失败(降级): %r", _me)
        logger.info("训练和推理循环开始: max_steps=%d", max_steps)

        for step in range(max_steps):
            logger.info("Step %d/%d", step + 1, max_steps)

            # 训练步
            if train_enabled:
                try:
                    metrics = system.unified_train_step()
                    logger.info("训练步完成: loss=%.4f", metrics.get("loss", 0.0))
                except Exception as e:
                    logger.error("训练步失败: %s", e)

            # 推理步
            if inference_enabled and (step + 1) % inference_interval == 0:
                # [2026-10-08 下沉恢复] 连续批调度器周期推进（P356 推理引擎优化）
                sched = self._get_inference_scheduler(system)
                if sched is not None:
                    try:
                        sched_stats = sched.step()
                        if sched_stats.get("tokens", 0) or sched_stats.get("completed", 0):
                            logger.info(
                                "[P356] 批调度: batched=%d completed=%d tokens=%d",
                                sched_stats.get("batched", 0),
                                sched_stats.get("completed", 0),
                                sched_stats.get("tokens", 0))
                    except Exception as e:
                        logger.warning("[P356] 批调度 step 失败(降级): %s", e)
                try:
                    result = system.inference_step()
                    logger.info("推理步完成")
                except Exception as e:
                    logger.error("推理步失败: %s", e)

        logger.info("训练和推理循环结束")
        self._p690_save_live(system, rid="bootstrap")  # [P690] bootstrap 路径训练后落盘

    def _p690_save_live(self, system, rid: str = "auto") -> None:
        """[P690] 把可训练组件权重原子落盘到 data/weights/current（best-effort）。"""
        try:
            import numpy as _np, os as _os
            from common.L5_0_core.path_canon import path_canon as _pc
            if system is None:
                return
            _cdir = _pc.canonicalize("data/weights/current")
            _live = {}
            _grad_ok = 0          # [P711] 诚实口径：实际 .grad is not None 的参数数
            _req_grad = 0         # [P711] 仅 requires_grad 计数（原误导口径，单独留痕）
            # 真参数源 = 引擎可训练组件 _trainable_components（system 顶层 named_parameters 为空）
            _comps = getattr(system, "_trainable_components", {}) or {}
            if not _comps:
                # [P866] P690 恒 0 空转根源之二：system(WholeBrainSystem) 无 _trainable_components 属性，
                # 真参数源在训练引擎（system._training_engine → orchestrator.training_engine →
                # whole_brain_trainer 单例，与 training_step_mixin 同链）。
                try:
                    _eng = getattr(system, "_training_engine", None)
                    if _eng is None:
                        _or = getattr(system, "_orchestrator", None)
                        _eng = getattr(_or, "training_engine", None) if _or is not None else None
                    if _eng is None:
                        # [P1038-R4] 落盘为 best-effort 只读快照：单例未构造时不越期构造引擎，
                        # peek 得 None → _comps 落空字典走既有"无可训练参数"跳过分支。
                        from whole_brain.training import peek_whole_brain_trainer
                        _eng = peek_whole_brain_trainer()
                    _comps = getattr(_eng, "_trainable_components", {}) or {}
                except Exception as e:  # noqa: BLE001
                    logger.warning("_p690_save_live 执行失败: %s", e)
            for _cname, _comp in _comps.items():
                try:
                    _params = _comp.get_trainable_params() if hasattr(_comp, "get_trainable_params") else []
                    for _i, _p in enumerate(_params or []):
                        if getattr(_p, "requires_grad", False):
                            _req_grad += 1
                            _live["%s.%d" % (_cname, _i)] = _p.detach().cpu().numpy()
                            if getattr(_p, "grad", None) is not None:
                                _grad_ok += 1
                except Exception as e:  # noqa: BLE001
                    logger.warning("_p690_save_live 执行失败: %s", e)
            if not _live:
                logger.warning("[P690] 落盘跳过: run_id=%s 组件=%d 无可训练参数", rid, len(_comps))
                return
            _tmpf = _os.path.join(_cdir, "trainable_live_state.npy.tmp.npy")
            _final = _os.path.join(_cdir, "trainable_live_state.npy")
            _np.save(_tmpf, _np.array(_live, dtype=object))
            _os.replace(_tmpf, _final)
            logger.info("[P690] 落盘完成: run_id=%s components=%d params=%d grad_ok=%d requires_grad=%d -> %s (%.1fMB)"
                        % (rid, len(_comps), len(_live), _grad_ok, _req_grad, _final,
                           _os.path.getsize(_final)/1e6))
        except Exception as _se:  # noqa: BLE001
            logger.warning("[P690] 落盘失败(降级不影响训练): %r", _se)

    # ── [2026-10-08 下沉恢复] 连续批调度器（ContinuousBatchScheduler）集成 ──

    def _get_inference_scheduler(self, system: Any) -> Any:
        """惰性装配连续批调度器。

        配置：``loop.inference_scheduler.enabled=true``（train_infer_loop.yaml）。
        model 从 system 探测（language_engine → _standard_language_model → model）；
        无可用模型或装配异常时返回 None（降级，不阻断主循环）。
        """
        if self._scheduler is not None:
            return self._scheduler
        sched_cfg = self.config.get("inference_scheduler", {})
        if not sched_cfg.get("enabled", False):
            self._scheduler = None
            return None
        if system is None:
            system = getattr(self, "_system", None)
        if system is None:
            return None
        model = None
        for attr in ("language_engine", "_standard_language_model", "model"):
            model = getattr(system, attr, None)
            if model is not None:
                break
        if model is None:
            logger.warning("[P356] 推理调度器未装配: system 上无可用模型")
            self._scheduler = None
            return None
        try:
            from common.L4_0_engines.training.loop.continuous_batch_scheduler import ContinuousBatchScheduler
            self._scheduler = ContinuousBatchScheduler(model, self.config)
            logger.info("[P356] 连续批调度器已装配 (max_batch=%d, kv_blocks=%d)",
                        self._scheduler.max_batch_size, self._scheduler.kv_pool.num_blocks)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P356] 推理调度器装配失败(降级): %s", e)
            self._scheduler = None
        return self._scheduler

    def submit_inference(self, prompt_ids: Any, **kwargs: Any) -> Optional[str]:
        """提交推理请求到连续批调度器（外部消费方：推理服务/API 接入点）。

        Args:
            prompt_ids: [1, seq_len] token 张量
            **kwargs: max_new_tokens / temperature / top_k

        Returns:
            request_id；调度器未装配时返回 None（调用方走原直接推理路径）。

        [P998] 推理验算接入：`inference_verification.enabled=true` 且验算器已装配时，
        走候选生成→验算打分→剪枝→回溯→选优路径（返回最优候选的已完成 request_id，
        调用方 wait_for 即取到结果）；否则保持原纯采样路径（零行为变化降级）。
        """
        sched = self._get_inference_scheduler(getattr(self, "_system", None))
        if sched is None:
            return None
        vcfg = self.config.get("inference_verification", {}) or {}
        if vcfg.get("enabled", False):
            system = getattr(self, "_system", None)
            verifier = self._get_inference_verifier(system)
            if verifier is not None:
                return self._verified_submit(system, sched, verifier, vcfg, prompt_ids, kwargs)
        return sched.submit(prompt_ids, **kwargs)

    # ── [P998] 推理验算机制（规则Y：调度=机械钢印，判别=景观组件）────────────

    _INFERENCE_VERIFIER_ATTRS = ("inference_verifier",)

    def _get_inference_verifier(self, system: Any) -> Any:
        """惰性探测验算器组件（景观，unified_training 注册，BaseTrainableComponent）。

        探测顺序：system.inference_verifier → 组件容器(trainable_components/components)。
        未装配返回 None（推理决策流降级纯采样，不阻断）。
        """
        if system is None:
            return None
        for attr in self._INFERENCE_VERIFIER_ATTRS:
            verifier = getattr(system, attr, None)
            if verifier is not None:
                return verifier
        container = getattr(system, "trainable_components", None) or getattr(system, "components", None)
        if isinstance(container, dict):
            return container.get("inference_verifier")
        return None

    def _extract_candidate_repr(self, system: Any, token_ids: Any) -> Optional[torch.Tensor]:
        """候选 token 序列 → 候选表示（[hidden_dim]，供验算器打分）。

        复用语言引擎前向输出（hidden_states_mean 近似：取输出张量 last dim 均值池化）。
        语义级 hidden 提取通道到位后替换此处；不可用返回 None（验算降级中性先验）。
        """
        try:
            if token_ids is None:
                return None
            if not torch.is_tensor(token_ids):
                tid = torch.as_tensor(token_ids, dtype=torch.long).unsqueeze(0)
            else:
                tid = token_ids
            model = None
            for attr in ("language_engine", "_standard_language_model", "model"):
                model = getattr(system, attr, None)
                if model is not None:
                    break
            if model is None:
                return None
            if hasattr(model, "lm_forward"):
                out = model.lm_forward(tid)
                if isinstance(out, tuple):
                    out = out[0]
                if hasattr(out, "detach"):
                    return out.detach().mean(dim=0)
            return None
        except Exception as e:  # noqa: BLE001 — 提取失败降级，不阻断推理
            logger.warning("[P998] 候选表示提取失败(降级中性先验): %s", e)
            return None

    def _verified_submit(
        self,
        system: Any,
        sched: Any,
        verifier: Any,
        vcfg: Dict[str, Any],
        prompt_ids: Any,
        kwargs: Any,
    ) -> Optional[str]:
        """验算推理路径：N 候选采样 → 验算打分 → 剪枝 → 全灭回溯 → 选优。

        返回最优候选的已完成 request_id（调用方 wait_for 即取结果）；
        全链路失败降级为原参数单次提交（fallback 后补 wait_for，返回已完成 rid）。

        [P99x 2026-11-05 修复]：
          - 4a：finish_reason=timeout/error 候选不计入选优（wait_for 超时收尾返回部分
            dict，原被照常打分参与 argmax）；
          - 4b：已打分候选跨轮全局累积（原 round_candidates 每轮重置，全灭兜底只见
            最后一轮，前几轮已打分候选被丢弃）；
          - 4d：失败槽位（rid None / res None / timeout / error）每槽 resubmit ≤2 次。
        """
        n = max(1, int(vcfg.get("candidate_n", 3)))
        threshold = float(vcfg.get("prune_threshold", 0.6))
        max_backtrack = max(0, int(vcfg.get("max_backtrack", 2)))
        cand_temp = float(vcfg.get("temperature", 0.9))
        max_resubmit = 2  # 失败槽位重投上限（钢印）
        # [P998 停止判据 2026-11-05] 验算得分提前停止（"算够就停"）：
        # 机制验证成立（tmp/verify_stop_experiment：等/更高正确率下省 token 26.56%，
        # A 可处理子集省 52.27%）。stop_enabled=true 时给调度器注入验算回调（每
        # block_tokens 个新 token 验算一次，得分>=阈值即 finish_reason="verifier_stop"
        # 提前终止），候选 max_new_tokens 放开到 stop_max_tokens（替代固定 64 兜底）。
        # 默认 false 零行为变化（数据真实性闸门：真实收益待转正验收再开启）。
        stop_cfg = vcfg.get("stop_by_verifier_score", {}) or {}
        stop_enabled = bool(stop_cfg.get("enabled", False))
        stop_threshold = float(stop_cfg.get("score_threshold", 0.8))
        stop_check_every = max(1, int(stop_cfg.get("block_tokens", 8)))
        stop_max_tokens = int(stop_cfg.get("max_new_tokens", 128))
        gen_kwargs = dict(kwargs)
        gen_kwargs.setdefault("temperature", cand_temp)
        gen_kwargs.setdefault("max_new_tokens", stop_max_tokens if stop_enabled else 64)

        # 注入验算停止回调（机械钩子由调度器持有，验算器实现由引擎闭包；函数结束复位）。
        # getattr 兜底：第三方 stub/旧版调度器可缺属性（如装配验收探针 StubSched），
        # stop disabled 时完全不触碰 sched（零行为变化）。
        _prev_callback = getattr(sched, "verifier_callback", None)
        _prev_check_every = getattr(sched, "stop_check_every", 8)
        _prev_threshold = getattr(sched, "stop_score_threshold", 0.8)
        if stop_enabled:

            def _verifier_stop_cb(token_ids):
                repr_ = self._extract_candidate_repr(system, token_ids)
                if repr_ is None:
                    return False, 0.5  # 表示不可得 → 不停止（中性先验，不阻断生成）
                with torch.no_grad():
                    score = float(verifier.verify_candidates(repr_).item())
                return (score >= stop_threshold, score)

            sched.verifier_callback = _verifier_stop_cb
            sched.stop_check_every = stop_check_every
            sched.stop_score_threshold = stop_threshold

        best_rid: Optional[str] = None
        best_score = -1.0
        all_candidates: list = []  # [P99x 4b] 跨轮累积已打分候选（全灭兜底用）

        for _round in range(max_backtrack + 1):
            round_candidates: list = []
            for _slot in range(n):
                # [P99x 4d] 失败槽位重投：首投 1 次 + ≤max_resubmit 次重投
                rid: Optional[str] = None
                res: Optional[Dict[str, Any]] = None
                for _attempt in range(1 + max_resubmit):
                    rid = sched.submit(prompt_ids, **gen_kwargs)
                    if rid is None:
                        continue
                    res = sched.wait_for(rid)
                    if res is None:
                        continue
                    # [P99x 4a] timeout/error 候选不计入选优，计失败槽位重投
                    if res.get("finish_reason") in ("timeout", "error"):
                        res = None
                        continue
                    break  # 拿到有效候选
                if res is None:
                    continue  # 重投耗尽仍无有效候选，跳过本槽
                score = 0.5  # 中性先验：表示不可得/打分失败时
                repr_ = self._extract_candidate_repr(system, res.get("token_ids"))
                if repr_ is not None:
                    try:
                        with torch.no_grad():
                            score = float(verifier.verify_candidates(repr_).item())
                    except Exception as e:  # noqa: BLE001
                        logger.warning("[P998] 验算打分失败(降级中性先验): %s", e)
                        score = 0.5
                round_candidates.append((score, rid))
                all_candidates.append((score, rid))
            kept = [(s, r) for s, r in round_candidates if s >= threshold]
            if kept:
                for s, r in kept:
                    if s > best_score:
                        best_score, best_rid = s, r
                break  # 有过阈值候选，不再回溯
            # 本轮全灭 → 进入下一轮回溯重采样（最多 max_backtrack 轮）
        # [P99x 4b] 全灭兜底：从跨轮累积的全部已打分候选中选最高分（原只见最后一轮）
        if best_rid is None and all_candidates:
            best_score, best_rid = max(all_candidates, key=lambda x: x[0])
        if best_rid is None:
            logger.warning("[P998] 候选采样全失败，降级原参数单次提交")
            # [P99x 4c] 原 fallback 直接 return sched.submit() 返回未完成 rid，与
            # docstring"调用方 wait_for 即取结果"矛盾：补 wait_for 推进至完成/超时
            # 收尾再返回，语义与 docstring 一致。
            fb_rid = sched.submit(prompt_ids, **kwargs)
            if fb_rid is not None:
                try:
                    sched.wait_for(fb_rid)
                except Exception as e:  # noqa: BLE001 — wait_for 异常不阻断，返回已入队 rid
                    logger.warning("_verified_submit 执行失败: %s", e)
            self._reset_stop_callback(sched, _prev_callback, _prev_check_every, _prev_threshold)
            return fb_rid
        logger.info("[P998] 验算选优完成 best_score=%.3f rid=%s", best_score, best_rid)
        self._reset_stop_callback(sched, _prev_callback, _prev_check_every, _prev_threshold)
        return best_rid

    def _reset_stop_callback(
        self,
        sched: Any,
        prev_callback: Any,
        prev_check_every: int,
        prev_threshold: float,
    ) -> None:
        """[P998 停止判据] 复位验算停止回调（防注入泄漏到后续请求/路径）。"""
        sched.verifier_callback = prev_callback
        sched.stop_check_every = prev_check_every
        sched.stop_score_threshold = prev_threshold

    # ── [P614] 主体A：模型自主低频触发（数据门 + 配置化，CPU，P145 unified_train_step）──

    # 训练锁：命令触发与自主触发互斥，防并发双训练
    _train_lock = __import__("threading").Lock()
    # [P646] run_id 自增序列（贯穿触发→采样→loss，严格配对锁死）
    _P646_RUN_SEQ = [0]
    # 最近一次触发记录（供 /api/system/status 暴露）——类属性（status 读类属性）
    last_trigger: Dict[str, Any] = {
        "last_trigger": None, "reason": None, "steps": 0,
        "duration_s": 0.0, "data_gate_open": False, "buffer_samples": 0,
        "run_id": None, "source": None}

    def autonomous_tick(self, system: Any) -> Dict[str, Any]:
        """单次自主触发轮询：数据门判定 → 过门则有界步训练。

        数据门：共享缓冲真实样本数 < min_buffer_samples → 静默不触发（防零向量假训练）。
        返回触发记录（无论是否触发）。P145：训练仍走 system.unified_train_step。
        """
        cfg = self.config.get("autonomous_trigger", {}) or {}
        if not cfg.get("enabled", False):
            return {"skipped": "disabled"}
        # [P634] 模块级全局就绪门（跨实例共享）
        if not globals().get("_P634_ENGINE_READY", False):
            logger.info("[P631] 引擎未就绪，本拍跳过 reason=prewarm")
            # [P1035-§12] 观测诚实化：prewarm 期仍读共享缓冲 write_count 填入 buffer_samples，
            # 避免心跳把"采集侧已在写入"报成 0（2026-11-13 PID 16712 误诊根因：
            # 缓冲 21:21:46 已 writes=1，但 prewarm 分支硬编码 0 → 心跳连续 6 拍报 0）。
            # 门控语义不变：data_gate_open 仍 False、steps/duration 仍 0、reason 仍 prewarm_skip；
            # buffer_samples 仅被 start.py:1223 心跳打印与 P614 记录消费，不参与任何判定。
            # 异常回落 0（缓冲未就绪/import 失败均按旧行为）。
            _prewarm_n = 0
            try:
                from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                    get_shared_data_buffer)
                _prewarm_buf = get_shared_data_buffer()
                _prewarm_raw = _prewarm_buf.stats().get("write_count")
                _prewarm_n = int(_prewarm_raw) if _prewarm_raw is not None else len(_prewarm_buf)
            except Exception as e:  # noqa: BLE001 — prewarm 观测失败不阻断门控
                logger.warning("autonomous_tick 执行失败: %s", e)
                _prewarm_n = 0
            return {"last_trigger": None, "reason": "prewarm_skip",
                    "steps": 0, "duration_s": 0.0,
                    "data_gate_open": False, "buffer_samples": _prewarm_n}
        min_n = int(cfg.get("min_buffer_samples", 32))
        max_steps = int(cfg.get("max_steps_per_trigger", 5))
        # 数据门（P618 修复：用累积 write_count 而非瞬时 len——
        # len 会被训练管线 sample/drain 消费，低频 add 下瞬时占用恒低导致门永不 open）
        try:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer)
            buf = get_shared_data_buffer()
            # [P787] write_count 可能为 None（stats 键存在但值 None）→ 防御 int() 防 %d TypeError
            n = buf.stats().get("write_count")
            if n is None:
                n = len(buf)
            n = int(n)
            logger.info("[P620] tick读 buf_id=%d writes=%d", id(buf), n)
        except Exception as e:  # noqa: BLE001
            logger.warning("[P614] 数据缓冲探测失败→门关闭: %r", e)
            n = 0
        gate_open = n >= min_n
        rec = {"last_trigger": None, "reason": None, "steps": 0,
               "duration_s": 0.0, "data_gate_open": gate_open, "buffer_samples": n}
        self.last_trigger = rec
        if not gate_open:
            return rec  # 静默等待（数据门关闭=正确行为）
        # 数据门开 → 有界步训练（抢锁防与命令/并发双训练）
        if not self._train_lock.acquire(blocking=False):
            rec["reason"] = "busy_skipped"
            return rec
        t0 = __import__("time").time()
        steps = 0
        _reason = cfg.get("reason", "auto_data_gate")
        # [P646] run_id 贯穿：本触发唯一标识，写入 system 上下文供采样/loss 日志携带
        self._P646_RUN_SEQ[0] += 1
        _rid = "R%04d" % self._P646_RUN_SEQ[0]
        try:
            system._current_run_id = _rid
            system._current_source = "autonomous"
        except Exception as e:  # noqa: BLE001
            logger.warning("autonomous_tick 执行失败: %s", e)
        try:
            logger.info("[P646] 触发 run_id=%s source=autonomous reason=%s buf_writes=%d max_steps=%d"
                        % (_rid, _reason, n, max_steps))
            for _ in range(max_steps):
                try:
                    # [P863] XPU worker 分发：kill switch=true 时走 worker 子进程 XPU bf16
                    _xpu_worker_enabled = False
                    try:
                        from common.L3_0_base.config.config_router import load_yaml_config
                        _cfg = load_yaml_config("unified_training")
                        _xpu_worker_enabled = bool(
                            _cfg.get("training_worker_xpu", False)
                        )
                    except Exception as e:
                        logger.warning("autonomous_tick 执行失败: %s", e)
                        _xpu_worker_enabled = False

                    if _xpu_worker_enabled:
                        # 走 XPU worker 子进程（隔离 SYCL 崩溃）
                        try:
                            from common.L4_0_engines.training.xpu_training_worker_client import (
                                XPUTrainingWorkerClient,
                            )
                            if not hasattr(self, "_p863_worker"):
                                self._p863_worker = XPUTrainingWorkerClient(enabled=True)
                            if not self._p863_worker.is_alive():
                                self._p863_worker.start()
                            self._p863_worker.train_step()
                        except Exception as _e:
                            logger.warning("[P863] XPU worker 失败回退 CPU: %s", _e)
                            system.unified_train_step()
                    else:
                        system.unified_train_step()
                    steps += 1
                except Exception as e:  # noqa: BLE001
                    logger.warning("[P622] 自主训练步失败(降级): %s", e)
                    break
        except Exception as e:  # noqa: BLE001
            import traceback as _tb
            logger.warning("[P622] 自主触发失败: %r\n%s", e, _tb.format_exc())
        finally:
            self._train_lock.release()
            try:  # [P646] 触发结束复位上下文，避免后续 bootstrap 步误带自主 run_id
                system._current_run_id = "bootstrap"
                system._current_source = "bootstrap"
            except Exception as e:  # noqa: BLE001
                logger.warning("autonomous_tick 执行失败: %s", e)
        rec.update({"last_trigger": __import__("time").strftime("%H:%M:%S"),
                    "reason": _reason,
                    "steps": steps, "duration_s": round(__import__("time").time() - t0, 2),
                    "run_id": _rid, "source": "autonomous"})
        self.last_trigger = rec
        type(self).last_trigger = rec  # [P646] 写类属性（status L129 读类属性，实例属性不暴露）
        logger.info("[P622] 自主触发完成: run_id=%s steps=%d duration=%.2fs"
                    % (_rid, steps, rec["duration_s"]))
        self._p690_save_live(system, rid=_rid)  # [P690] 自主路径训练后落盘
        return rec

