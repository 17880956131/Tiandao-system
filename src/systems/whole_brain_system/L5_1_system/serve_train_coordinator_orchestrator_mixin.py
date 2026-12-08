# -*- coding: utf-8 -*-
"""ServeTrainCoordinator 真训练 Mixin — [P874] 编排器接入（假训练→真训练）

背景（诚实归因）：协调器此前用 WholeBrainTrainingEngine.train_step（占位实现——
语言 loss 是 input_ids/labels 的确定性 MSE 算术（F.mse_loss(input_ids, labels)），
不经过任何模型 forward/backward——参数永不更新——同一批数据 loss 恒定=假训练，
数据进训练循环但模型没在学）。

本 Mixin 让协调器训练步优先走 UnifiedTrainingOrchestrator（P872 已修循环导入+
None 防御——unified_forward 真模型 forward → total_loss.backward() →
clip_grad_norm → optimizer.step()——真学习）；编排器不可用时降级旧引擎并如实
标注 mode（禁假 L6：不把占位计算当学习证据）。

接入点：主类 _train_step 的 `self._trainer.train_step(batch)` 替换为
`self._train_via_orchestrator(batch) or self._trainer.train_step(batch)`。
"""

import logging

logger = logging.getLogger("ServeTrainCoordinator")


class ServeTrainCoordinatorOrchestratorMixin:
    """编排器真训练接入 Mixin。仅新增方法，不重写主类方法。"""

    def _get_orchestrator(self):
        """懒加载 UnifiedTrainingOrchestrator（P872 已验证构造成功）。

        显式传入 training_features.yaml（完整 pipeline_steps 22 步——真训练管道）；
        默认构造读 unified_training.yaml 无该段 → 管道空转（历史根因之一）。
        [P874-2] 配置路径用项目根绝对路径（基于 __file__，不依赖运行时 cwd——
        协调器由 main.py/Watchdog 拉起时 cwd 不可控，相对路径曾致 cfg 空→loss=0）。
        """
        orch = getattr(self, "_uo_orchestrator", None)
        if orch is None:
            from common.L5_2_services.orchestrators.unified.training.orchestrator import UnifiedTrainingOrchestrator
            device = getattr(self, "device", None) or "cpu"
            import os
            _root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            _cfg_path = os.path.join(_root, "configs", "services", "training",
                                     "features", "training_features.yaml")
            orch = UnifiedTrainingOrchestrator(device=device, config_yaml_path=_cfg_path)
            self._uo_orchestrator = orch
        return orch

    def _ensure_language_model(self, orch) -> bool:
        """编排器 registry["model"] 空 → 装配轻量 FourHeadLanguageModel + 优化器。

        真训练链核心（P874）：编排器 unified_forward 依赖 registry["model"]
        （FourHeadLanguageModel.forward + lm_forward → CE loss）。此前编排器
        从未装配组件（registry 空 → optimizer None → train_step 返回 error）。

        轻量规格（P866 内存红线）：vocab=2048（数据集批 token %1000 匹配）、
        d_model=256、n_layers=2——最小可训练模型，先让真链活，后续权重对齐。
        """
        try:
            comp = orch.registry.get("model")
            if comp is not None and comp.module is not None:
                m = comp.module
                # [P875-5] 类型防护：历史 CompleteTrainer 漂移实锤（有 vocab_size+forward 可
                # 骗过属性检查，但 forward 内部调 train() 缺参 → 连锁异常 → loss 归零）。
                # 必须严格校验具体语言模型类（FourHeadLanguageModel），非该类一律重装配。
                if m.__class__.__name__ == "FourHeadLanguageModel":
                    return True
                logger.warning("训练-服务协调器: registry['model'] 漂移为 %s（非语言模型），重装配 FourHead（P875-5）",
                               m.__class__.__name__)
                # fall through 到装配，register 直接覆盖 _components[name]
            from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel
            # [P0-A 词表对齐] vocab 统一取 get_vocab_capacity()（对齐 tokenizer 实测 2896；
            # 回退：本行及下一行 vocab_size 改回字面量 2048）。
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            _vocab = int(get_vocab_capacity())
            model = FourHeadLanguageModel(
                vocab_size=_vocab, d_model=256, n_layers=2, n_heads=4,
                num_kv_heads=1, d_ff=1024, max_seq_len=256,
                cognitive_dim=128, d_intent=256, workspace_dim=256)
            orch.register("model", model)
            orch.build_optimizer()
            logger.info("训练-服务协调器: 编排器已装配语言模型（P874 真训练链，vocab=%d d_model=%d）",
                        model.vocab_size, model.d_model)
            return True
        except Exception as e:
            logger.warning("训练-服务协调器: 编排器语言模型装配失败: %s", e)
            return False

    def _ensure_consciousness_bridge(self, orch) -> bool:
        """[P879-12] 编排器 registry["consciousness_bridge"] 空 → 装配真实
        TrainableConsciousnessBridge，打通 _compute_consciousness_loss 分支
        （training_features.yaml pipeline priority 20）。

        背景：P879-8 仅放行分支可达；生产 _ensure_language_model 只注册 model，
        bridge 无注册点 → registry.get("consciousness_bridge")=None → 分支静默退出，
        tick c 分量恒 0。本方法配置驱动（config_router 读 training_features.yaml
        的 consciousness_bridge 段，P363），装配失败不阻断主训练链（降级 c=0，
        行为同现状，禁假：不伪造非零分量）。

        优化器时序：首次装配（optimizer=None）先于 _ensure_language_model 的
        build_optimizer 注册，参数自动入组；续训（optimizer 已构建）仅补挂
        参数组，不重置模型 AdamW 状态。
        """
        try:
            comp = orch.registry.get("consciousness_bridge")
            if comp is not None and comp.module is not None \
                    and hasattr(comp.module, "wave_delta_loss"):
                return True

            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
            spec = (cfg.get("training_features", {}) or {}) \
                .get("consciousness_bridge", {}) or {}
            if not spec.get("enabled", False):
                return False

            import importlib
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # 桥接模块自带 DeprecationWarning，不刷屏
                mod = importlib.import_module(spec["module_path"])
                cls = getattr(mod, spec["class_name"])
                bridge = cls(**(spec.get("init_kwargs") or {}))

            dev = getattr(orch, "device", "cpu")
            try:
                bridge.to(dev)
            except Exception as e:
                logger.debug("_ensure_consciousness_bridge 操作失败: %s", e)

            lr = float(spec.get("lr", 1e-3))
            priority = int(spec.get("priority", 40))
            orch.register("consciousness_bridge", bridge,
                          lr=lr, weight_decay=1e-5, priority=priority)

            opt = getattr(orch, "_optimizer", None)
            if opt is not None:
                # 续训路径：优化器已含模型参数，补挂 bridge 参数组（不重建、不清 AdamW 状态）
                try:
                    opt.add_param_group({
                        "params": [p for p in bridge.parameters() if p.requires_grad],
                        "lr": lr, "weight_decay": 1e-5,
                    })
                except Exception as e:
                    # P543-包4b: 原 debug 级 —— consciousness_bridge 参数组未补挂到优化器，
                    # 该 bridge 参数梯度白算（不更新权重）。升级为 warning。
                    logger.warning(
                        "[P543] consciousness_bridge 参数组补挂失败 degraded=bridge_param_group impact=bridge_grads_not_updated err=%s",
                        str(e)[:200],
                    )

            logger.info("训练-服务协调器: 编排器已装配 consciousness_bridge"
                        "（P879-12 真实波函数增量损失链，params=%d）",
                        sum(p.numel() for p in bridge.parameters() if p.requires_grad))
            return True
        except Exception as e:
            logger.warning("训练-服务协调器: consciousness_bridge 装配失败"
                           "（c 分量保持 0，不阻断训练）: %s", e)
            return False

    def _ensure_thalamus(self, orch) -> bool:
        """[P1043 批次八 B1 第二批] 编排器 registry["thalamus"] 空 → 装配真实
        Thalamus，打通 _compute_thalamus_loss 分支（training_features.yaml
        pipeline priority 25）。

        背景：register_brain_components specs 在生产无调用点，thalamus 无注册点
        → registry.get("thalamus")=None → 分支静默退出。本方法配置驱动
        （config_router 读 training_features.yaml 的 thalamus 段，P363），装配
        失败不阻断主训练链（降级 thalamus 分量=0，行为同现状，禁假）。

        规则 Y：丘脑投影/门控/中继为景观可学组件；现场 Adam 拆除归 B2 另批。
        优化器时序同 bridge：首次装配先于 _ensure_language_model 的 build_optimizer
        注册，参数自动入组；续训仅补挂参数组，不重置 AdamW 状态。
        """
        try:
            comp = orch.registry.get("thalamus")
            if comp is not None and comp.module is not None \
                    and hasattr(comp.module, "train_step"):
                return True

            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
            spec = (cfg.get("training_features", {}) or {}).get("thalamus", {}) or {}
            if not spec.get("enabled", False):
                return False

            import importlib
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = importlib.import_module(spec["module_path"])
                cls = getattr(mod, spec["class_name"])
                thal = cls(**(spec.get("init_kwargs") or {}))

            dev = getattr(orch, "device", "cpu")
            try:
                thal.to(dev)
            except Exception as e:
                logger.debug("_ensure_thalamus 操作失败: %s", e)

            lr = float(spec.get("lr", 1e-3))
            priority = int(spec.get("priority", 60))
            orch.register("thalamus", thal,
                          lr=lr, weight_decay=1e-5, priority=priority)

            opt = getattr(orch, "_optimizer", None)
            if opt is not None:
                try:
                    opt.add_param_group({
                        "params": [p for p in thal.parameters() if p.requires_grad],
                        "lr": lr, "weight_decay": 1e-5,
                    })
                except Exception as e:
                    logger.warning(
                        "[P1043] thalamus 参数组补挂失败 degraded=thalamus_param_group "
                        "impact=thalamus_grads_not_updated err=%s",
                        str(e)[:200],
                    )

            logger.info("训练-服务协调器: 编排器已装配 thalamus"
                        "（批次八 B1 第二批，params=%d）",
                        sum(p.numel() for p in thal.parameters() if p.requires_grad))
            return True
        except Exception as e:
            logger.warning("训练-服务协调器: thalamus 装配失败"
                           "（thalamus 分量保持 0，不阻断训练）: %s", e)
            return False

    def _ensure_vision_encoder(self, orch) -> bool:
        """[VISION-WIRE] 编排器 registry["vision_encoder"] 空 → 装配真实
        GenerativeVisionEncoder，打通 _compute_vision_recon_loss 分支。

        配置驱动（config_router 读 training_features.yaml 的 vision_encoder 段）；
        装配失败不阻断主链（视觉分量保持 0，禁假）。优化器时序同 bridge/thalamus：
        首次装配先于 _ensure_language_model 的 build_optimizer，参数自动入组；
        续训仅补挂参数组，不重置 AdamW 状态。
        """
        try:
            comp = orch.registry.get("vision_encoder")
            if comp is not None and comp.module is not None:
                return True

            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
            spec = (cfg.get("training_features", {}) or {}).get("vision_encoder", {}) or {}
            if not spec.get("enabled", False):
                return False

            import importlib
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = importlib.import_module(spec["module_path"])
                cls = getattr(mod, spec["class_name"])
                enc = cls(**(spec.get("init_kwargs") or {}))

            dev = getattr(orch, "device", "cpu")
            try:
                # [VISION-WIRE] 搬参数 + 同步 self._device 原子化（sync_device），
                # 避免权重在 orch.device、输入仍搬向陈旧 self._device 的设备失配。
                enc.sync_device(dev)
            except Exception as e:
                # 失配必须可见：由 debug 升级为 warning，标注 degraded=vision_device_mismatch
                logger.warning(
                    "[VISION-WIRE] vision_encoder 设备迁移失败 "
                    "degraded=vision_device_mismatch err=%s", str(e)[:200])

            lr = float(spec.get("lr", 5e-4))
            priority = int(spec.get("priority", 20))
            orch.register("vision_encoder", enc,
                          lr=lr, weight_decay=1e-5, priority=priority)

            opt = getattr(orch, "_optimizer", None)
            if opt is not None:
                try:
                    opt.add_param_group({
                        "params": [p for p in enc.parameters() if p.requires_grad],
                        "lr": lr, "weight_decay": 1e-5,
                    })
                except Exception as e:
                    logger.warning(
                        "[VISION-WIRE] vision_encoder 参数组补挂失败 "
                        "degraded=vision_param_group impact=vision_grads_not_updated err=%s",
                        str(e)[:200],
                    )

            logger.info("训练-服务协调器: 编排器已装配 GenerativeVisionEncoder"
                        "（真实像素重建自监督，params=%d）",
                        sum(p.numel() for p in enc.parameters() if p.requires_grad))
            return True
        except Exception as e:
            logger.warning("训练-服务协调器: vision_encoder 装配失败"
                           "（视觉分量保持 0，不阻断训练）: %s", e)
            return False

    def _after_train_step_commit(self, result, step) -> None:
        """[P882] 世代提交/权重落盘挂点上移 tick 层——结构性修复（提交点不再丢失）。

        缺陷实证（P882 定案）：提交挂点原唯一在 _train_via_orchestrator 内
        （orchestrator_real 分支），placeholder 步（engine_placeholder，无
        backward/optimizer.step）整链不触发——提交点恰逢 placeholder 即静默
        跳过（实证 10 个提交点仅 3/10=30% 命中，600/800/900/1100/1200/1400/
        1500 连跳）。本方法由主类 tick 层在每个成功训练步后统一调用
        （serve_train_coordinator.py run_training_tick 递增 _total_trained_steps
        后），real 与 placeholder 步皆到，判定 step=已完成累计训练步数。

        真实步（orchestrator_real）：权重是真实优化器更新产物，按闸门直接
        落盘/提交；顺延挂起（pending）点优先执行。
        placeholder 步：无真实优化器更新，其步内提交=落盘假状态（违反 L6
        数据真实性闸门，禁假）——不落盘不提交，恰逢闸门点记 pending 顺延到
        下一真实步完成（权重即真实产物），提交点不丢、世代号不跳。
        超窗告警：pending 挂超过 commit_interval 步仍无真实步 → 训练疑似
        降级 placeholder 空转（L6 禁静默暴露），告警一次但不丢弃（继续等真实步）。

        调度：pending 状态为实例内存态（_pending_commit_step/_pending_ckpt_step/
        _pending_commit_warned），重启清零——重启后从 ckpt 续训，提交点按
        _total_trained_steps 自然重新到达，无跨实例残留。
        """
        is_real = isinstance(result, dict) and result.get("mode") == "orchestrator_real"
        orch = getattr(self, "_uo_orchestrator", None)
        commit_interval = 100
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _gcfg = load_yaml_config("training_generation", required=False) or {}
            _tg = _gcfg.get("training_generation", {}) or {}
            commit_interval = int(_tg.get("commit_interval_steps", 100))
        except Exception as e:
            logger.debug("_after_train_step_commit 操作失败: %s", e)  # 配置读取失败 → 缺省 100（与 _register_orchestrator_generation 同源缺省）
        ckpt_interval = int(getattr(self, "_ckpt_interval", 20) or 20)

        if is_real and orch is not None:
            # ── 真实步：顺延挂起点优先，其次本步闸门点 ──
            _pc = getattr(self, "_pending_commit_step", None)
            if _pc is not None:
                self._register_orchestrator_generation(
                    orch, step, current_loss=result.get("total_loss"),
                    planned_step=_pc)
                self._pending_commit_step = None
                self._pending_commit_warned = False
            elif step % commit_interval == 0:
                self._register_orchestrator_generation(
                    orch, step, current_loss=result.get("total_loss"))
            _pk = getattr(self, "_pending_ckpt_step", None)
            if _pk is not None:
                self._maybe_save_checkpoint(orch, planned_step=_pk)
                self._pending_ckpt_step = None
            elif step % ckpt_interval == 0:
                self._maybe_save_checkpoint(orch)
        else:
            # ── placeholder 步：不落盘假状态，恰逢闸门点记 pending 顺延 ──
            if step % commit_interval == 0:
                self._pending_commit_step = step
                logger.info("训练-服务协调器: step=%d 恰逢世代提交点但为 placeholder——"
                            "不落盘假状态，顺延到下一真实步提交（P882）", step)
            if step % ckpt_interval == 0:
                self._pending_ckpt_step = step
        # ── 超窗告警（禁静默 L6）：pending 长期无真实步 → 疑似降级空转 ──
        _pc = getattr(self, "_pending_commit_step", None)
        if _pc is not None and step - _pc > commit_interval \
                and not getattr(self, "_pending_commit_warned", False):
            self._pending_commit_warned = True
            logger.warning("训练-服务协调器: 世代提交点 step=%d 已顺延超过 %d 步仍无真实步"
                           "——训练疑似降级 placeholder 空转（P882 禁静默），继续等待不丢弃",
                           _pc, commit_interval)

    def _maybe_save_checkpoint(self, orch, current_loss: float = None,
                               planned_step: int = None) -> None:
        """每 _ckpt_interval 步保存编排器权重（真训练产物落盘——禁假 L6 标注来源）。

        [P879-2] current_loss：本 tick 实际 total_loss（由 _train_via_orchestrator 透传），
        世代注册 loss 取它，不再读 orch._best_loss（历史最优，只降不升会冻结）。

        [P874-4] 训练不再空转后必须有产物落盘：编排器自身有 save_checkpoint
        （registry state_dict + optimizer + scheduler），协调器此前从未调用——
        训练 18 小时也不产出任何权重文件。此处按协调器累计训练步（主类
        _total_trained_steps，随每 tick 训练递增）定期保存到
        data/weights/orchestrator/step_N.pt——不用编排器内部 _step（其递增在
        条件分支内，非每次 train_step 都 +1，曾致保存不触发）。
        """
        interval = getattr(self, "_ckpt_interval", 20)
        step = getattr(self, "_total_trained_steps", 0)
        # [P882] 闸门上移 tick 层：顺延执行（planned_step 非 None）跳过步闸门；
        # 正常路径仍按 _ckpt_interval 步闸门（保持原落盘节奏）。
        if planned_step is None and (step <= 0 or step % interval != 0):
            return
        try:
            import os
            _root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            _dir = os.path.join(_root, "data", "weights", "orchestrator")
            os.makedirs(_dir, exist_ok=True)
            # [P906] 分片格式：step_{N}/ 目录（manifest.json + 逐组件分片 ≤500MB/片，
            # 可上传云端），取代单文件 step_N.pt（4.16GB 超云端单文件限制）。
            # 触发路径不变（每 _ckpt_interval 步 + P882 planned_step 顺延分支均走此路）。
            _ckpt_dir = os.path.join(_dir, f"step_{step}")
            orch.save_checkpoint_sharded(_ckpt_dir, extra={
                "source": "P874_orchestrator_real",
                "total_step": step,
            })
            # [P882] 世代提交已从本方法移除（挂点上移 tick 层 _after_train_step_commit
            # 统一调度）；此处仅 ckpt 落盘。顺延执行时在日志标注原提交点。
            if planned_step is not None:
                logger.info("训练-服务协调器: 编排器权重已落盘（P882 顺延，原提交点 step=%s → 实际 step=%s，P906 分片）: %s",
                            planned_step, step, _ckpt_dir)
            else:
                logger.info("训练-服务协调器: 编排器权重已落盘（P874 真训练产物，P906 分片）: %s", _ckpt_dir)
            # [P888] checkpoint 保留上限清理（配置驱动，缺省 3）：落盘成功后
            # 删除超出保留上限的历史 step_N.pt，防磁盘无限堆积（事故：52 个
            # checkpoint ~248GB 打爆 C 盘）。registry 引用文件自动保护不删。
            try:
                _keep = 3
                from common.L3_0_base.config.config_router import load_yaml_config
                _gcfg888 = load_yaml_config("training_generation", required=False) or {}
                _tg888 = _gcfg888.get("training_generation", {}) or {}
                _keep = int(_tg888.get("max_checkpoints_to_keep", 3) or 3)
                self._prune_old_checkpoints(_dir, _keep)
            except Exception as _e888:
                logger.warning("训练-服务协调器: P888 checkpoint 清理跳过: %s", _e888)
        except Exception as e:
            logger.warning("训练-服务协调器: 编排器权重保存失败: %s", e)

    def _save_component_shards(self, gen_dir: str, comp_name: str,
                               comp_tensors: dict, shard_mb: int = 500) -> list:
        """[2026-10-26] 单组件 >shard_mb 自动切 ≤shard_mb 分片落盘（对齐 P4-fix 空间分片）。

        项目初期设计：权重太大才分片——单代 >500MB 自动切分片（每片独立文件、可审计）。
        原 P879-13 逐组件单文件落盘（brain_fluid ~15.7GB 单 .pt 违反分片设计）。
        切分规则（对齐 cognitive_stack._shard_and_save）：sorted(keys) 字典序累计字节，
        整 tensor 不可跨片（单片由完整 tensor 组成）；单片即 ≤500MB 时单文件
        {comp}.pt，超限时 {comp}.part_{n:04d}.pt 序列。返回落盘文件名清单。
        """
        import torch as _torch
        limit = shard_mb * 1024 * 1024
        items = sorted(comp_tensors.items())
        shards, cur, cur_bytes = [], {}, 0
        for k, v in items:
            b = v.numel() * v.element_size()
            if cur and cur_bytes + b > limit:
                shards.append(cur)
                cur, cur_bytes = {}, 0
            cur[k] = v
            cur_bytes += b
        if cur:
            shards.append(cur)
        files = []
        if len(shards) == 1:
            fn = f"{comp_name}.pt"
            _torch.save(shards[0], os.path.join(gen_dir, fn))
            files.append(fn)
        else:
            for i, s in enumerate(shards):
                fn = f"{comp_name}.part_{i:04d}.pt"
                _torch.save(s, os.path.join(gen_dir, fn))
                files.append(fn)
        return files

    def _register_orchestrator_generation(self, orch, step: int,
                                           current_loss: float = None,
                                           planned_step: int = None) -> None:
        """[P879-13][P882] 编排器真训练产物 → 真实世代提交（stack.push + 分片落盘 + registry 登记）。

        [P879-13] 取代 [P875-8] 旧引用式登记：旧实现只在 WeightRegistry YAML 写一条
        引用 step_N.pt 的索引，从不压 CognitiveWeightStack、不落独立世代文件，且
        push_generation 内部 new_gen_num=len(gens)+1 在 max_generations=5 裁剪后恒为 6
        （编号冻结实锤：存量 5 条记录 generation 全为 6，末条混入 loss=8.924 异常值）。
        本方法在提交步（配置 training_generation.commit_interval_steps，缺省 100）执行
        真实提交，非提交步直接返回（每 20 步的普通 ckpt 不再刷世代索引）：

          ① loss 有限性校验：math.isfinite + 非负 + <1e6，NaN/Inf/越界 → 跳过提交
             只留日志（历史 loss=8.924 即异常值漏入索引）；
          ② [P883 内存修复] orch.registry.state_dict() 逐组件 detach().cpu().clone()
             分片落盘后即弃——不压 CognitiveWeightStack 内存栈（原 P879-13 的
             stack.push 把全量权重驻留栈内，push 即 append 驻留、无磁盘回退，
             15GB×N 累积打穿 31.4GB 物理内存；P883 定案：世代以磁盘为真源，
             推理侧消费端走 load_from_disk 磁盘懒加载，训练侧零栈驻留）；
          ③ 逐组件分片落盘 data/weights/generations/orchestrator_unified/gen_{N}_full/
             （P866：单组件级内存增量，逐片保存即释放，不整体拷贝大快照；
             [P883 增强] 可训练组件 clone 落盘，冻结组件从上一世代复制分片
             零内存——brain_fluid ~15GB 冻结组件 clone 是提交 OOM 瞬时峰值源）；
          ④ WeightRegistry.push_generation 登记，filename 指向真实世代目录 manifest。

        编号修正（调用侧完成，未改 weight_registry.py——本线改动范围限制）：
          push_generation 签名 (model_key, phase, loss, filename) 不接受世代号，内部
          new_gen_num=len(gens)+1 在裁剪到 max_generations 后冻结。调用侧在 push 前从
          list_generations 读现存最大 generation +1 得权威编号，push 后把刚追加记录的
          "generation" 字段改回权威编号并 _persist_config()。历史 5 条冻结为 6 的存量
          记录不回写（存量不动，范围纪律）；新提交从 max+1 单调递增。

        [P879-2] loss 取值：本 tick 实际 total_loss（current_loss 透传），缺参才回退
        orch._best_loss（只降不升的历史最优，回退分支不应到达，到达即告警）。

        L8：全程 try/except 包裹，任一环节失败只 warning，不阻断训练 tick 线程。
        """
        try:
            import math
            import os
            import json
            from datetime import datetime, timezone

            # ── [P363] 提交间隔/保留代数走配置路由（training_generation 段），缺省 100/5 ──
            commit_interval = 100
            max_gens = 5
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _gcfg = load_yaml_config("training_generation", required=False) or {}
                _tg = _gcfg.get("training_generation", {}) or {}
                commit_interval = int(_tg.get("commit_interval_steps", 100))
                max_gens = int(_tg.get("max_generations", 5))
            except Exception as e:
                logger.warning("P879-13: training_generation 配置读取失败，用缺省 interval=%d: %s",
                               commit_interval, e)

            # ── 提交闸门：非提交步直接返回（普通 ckpt 不再刷世代索引）。
            # [P882] planned_step 非 None = placeholder 顺延提交（调用侧已过闸），
            # 跳过本闸门直接执行——提交基于当前真实优化器状态（顺延后的实际步）。──
            if planned_step is None and (step <= 0 or step % commit_interval != 0):
                return

            # ── loss 取值 + 有限性校验（NaN/Inf/负/失控大值 → 跳过提交）──
            if current_loss is None:
                _loss = float(getattr(orch, "_best_loss", 0.0) or 0.0)
                logger.warning("P879-13: 世代提交缺本 tick current_loss，回退历史 best_loss=%s", _loss)
            else:
                _loss = float(current_loss)
            if not math.isfinite(_loss) or _loss < 0.0 or _loss > 1e6:
                logger.warning("P879-13: step=%d loss=%s 未通过有限性校验，跳过本次世代提交"
                               "（不压栈/不落盘/不登记）", step, _loss)
                return

            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            reg = WeightRegistry()
            # 防御：单例可能未 load（_config={}），直接 push 后 _persist_config 会全量
            # dump 空配置覆盖 YAML——未加载则先加载（L8 失败仅 warning，不阻断）。
            if not getattr(reg, "_loaded", False):
                try:
                    reg.load()
                except Exception as e:
                    logger.warning("P879-13: WeightRegistry 预加载失败: %s", e)

            MODEL_KEY = "orchestrator_unified"
            # ── 调用侧权威编号：现存最大 generation +1（修 len(gens)+1 冻结缺陷）──
            existing = reg.list_generations(MODEL_KEY) or []
            prev_max = max((int(g.get("generation", 0) or 0) for g in existing), default=0)
            commit_gen = prev_max + 1

            # ── 真实权重快照：逐组件分片落盘（P866 单组件级内存增量）。
            # [P883 增强·瞬时峰值修复] 可训练组件（优化器实际持有的参数）clone 落盘；
            # 冻结组件（P866 白名单外，权重不更新）从上一世代目录复制分片——零内存
            # 峰值。brain_fluid（~15GB 单组件）为冻结组件：原实现无条件 clone 落盘，
            # 提交窗口瞬时 +15GB，基础内存上涨后直接打穿（实锤：g10 提交 09:50 落盘
            # brain_fluid.pt 仅写出 23MB 即 0.1GB 内存耗尽崩溃——g7/g8/g9 时代基础
            # 内存更低故未炸）。复制语义：冻结组件权重与上一世代完全相同（白名单外
            # 无优化器更新），世代目录仍为完整快照，磁盘为真源。
            # [2026-10-26 修复] 冻结判定改用配置权威（unified_training 的
            # training_features/optimizer/freeze_components），替代原 id 匹配法——
            # registry.state_dict() 返回参数副本时 id 失效，导致全部组件误判冻结、
            # 可训练的 model/consciousness_bridge 也走复制路径、trainable_component_count=0
            # 假登记（grad_params=144/144 实测在学）。
            frozen_comps = []
            trainable_groups = []
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _ucfg = load_yaml_config("unified_training", required=False) or {}
                _feat = _ucfg.get("training_features", {}) or {}
                _optseg = _feat.get("optimizer", {}) or {}
                frozen_comps = list(_optseg.get("freeze_components", []) or [])
                # [P883 改正向白名单] trainable_groups=统一优化器持参组件白名单，
                # 与 freeze_components 同源 optimizer 段；空名单回退负向逻辑。
                trainable_groups = list(_optseg.get("trainable_groups", []) or [])
            except Exception as _e_frz:
                logger.warning("P879-13: freeze_components 配置读取失败，缺省仅冻结 brain_fluid: %s",
                               _e_frz)
                frozen_comps = ["brain_fluid"]
            frozen_set = set(frozen_comps)
            trainable_set = set(trainable_groups)
            raw = orch.registry.state_dict() or {}
            if not raw:
                logger.warning("P879-13: registry.state_dict() 为空，跳过世代提交（禁假：不压空 dict）")
                return
            import torch
            import shutil
            _root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            # [P908] 路径形状收敛到 WeightRegistry 单点（禁止本地再拼
            #   "generations/<model_key>/gen_N_full"，否则一处变三处瞎）
            gen_dir = reg.resolve_generation_dir(MODEL_KEY, commit_gen)
            prev_gen_dir = reg.resolve_generation_dir(MODEL_KEY, commit_gen - 1)
            os.makedirs(gen_dir, exist_ok=True)

            flat = {}
            component_files = []
            copied_files = []
            trainable_comps = 0
            for comp_name, comp_sd in raw.items():
                comp_tensors = {k: v for k, v in (comp_sd or {}).items()
                                if hasattr(v, "detach")}
                # [P883 改正向白名单] trainable_set 非空时仅白名单内组件走 clone
                # （统一优化器实际持参：model/consciousness_bridge）；空名单回退原
                # freeze_components 负向逻辑（零回归）。负向名单会把走局部 Adam
                # 回路、不在统一优化器的 world_model/jepa_encoder/spiking_cnn/
                # freq_decoder 误判 trainable 而 clone（MB 级，语义错）。
                comp_trainable = (comp_name in trainable_set) if trainable_set else (comp_name not in frozen_set)
                if comp_trainable:
                    trainable_comps += 1
                # 冻结组件且上一世代分片存在 → 磁盘复制（零内存）；否则 clone 兜底。
                # [2026-10-26] 支持分片集合复制：上一世代组件可能已按 >500MB 切分
                # （{comp}.part_*.pt 集合），复制须整集合复制（缺片=数据不完整）。
                if not comp_trainable and prev_gen_dir:
                    import glob as _glob
                    prev_parts = sorted(_glob.glob(
                        os.path.join(prev_gen_dir, f"{comp_name}.part_*.pt")))
                    prev_single = os.path.join(prev_gen_dir, f"{comp_name}.pt")
                    try:
                        if prev_parts:
                            for _p in prev_parts:
                                _fn = os.path.basename(_p)
                                shutil.copy2(_p, os.path.join(gen_dir, _fn))
                                component_files.append(_fn)
                                copied_files.append(_fn)
                            continue
                        elif os.path.isfile(prev_single):
                            shutil.copy2(prev_single,
                                         os.path.join(gen_dir, f"{comp_name}.pt"))
                            component_files.append(f"{comp_name}.pt")
                            copied_files.append(f"{comp_name}.pt")
                            continue
                    except Exception as e:
                        logger.warning("P883: 组件 %s 冻结分片复制失败，回退 clone: %s",
                                       comp_name, e)
                shard = {}
                for k, v in comp_tensors.items():
                    shard[f"{comp_name}/{k}"] = v.detach().cpu().clone()
                if not shard:
                    continue
                shard_name = f"{comp_name}.pt"
                try:
                    # [2026-10-26] 单组件 >500MB 自动分片（brain_fluid ~15.7GB →
                    # 33 片 ≤500MB）；components 清单记录实际文件名（分片含 part_*）
                    files = self._save_component_shards(gen_dir, comp_name, shard)
                    component_files.extend(files)
                    _shard_note = f"{len(files)} 片" if len(files) > 1 else "单片"
                    logger.debug("P879-13: 组件 %s 落盘 %s（%s）", comp_name, files, _shard_note)
                except Exception as e:
                    logger.warning("P879-13: 组件 %s 分片落盘失败（跳过该组件）: %s", comp_name, e)
                    continue
                flat.update(shard)

            if not flat and not component_files:
                logger.warning("P879-13: 权重快照为空，跳过世代提交")
                return

            # ── ② [P883 内存修复] 不压 CognitiveWeightStack——世代以磁盘为真源 ──
            # 原 P879-13 在此处把全量权重 flat（~15GB）push 进栈：push 即驻留
            # （cognitive_stack.py:227 _generations.append），无磁盘回退，5 代上限
            # 但每次提交 ~15GB → g7/g8/g9 三次累积 ~45GB 打穿 31.4GB 物理内存
            # （时间线实锤：06:06 第三次提交 → 07:05 起可用内存持续 <1.5GB）。
            # 定案（P883 方案 A）：训练侧提交只落盘分片 + manifest + registry 登记；
            # 全项目无 _uo_gen_stack 消费端（grep 实锤），推理侧（weight_hot_switch
            # 等）走 CognitiveWeightStack.load_from_disk 从磁盘懒加载——栈驻留零价值。
            # 保留 phase 语义供 manifest/registry 使用。
            phase = str(getattr(self, "phase", None) or "orchestrator_real")
            logger.info("训练-服务协调器: 世代 g%d 以磁盘为真源（%s）——不驻留内存栈（P883）",
                        commit_gen, os.path.relpath(gen_dir, _root))

            # ── [2026-11-07 时间溯源] 世代落盘自带完整绝对时间上下文 ──
            # 旧版 manifest 只有 "committed_at"（UTC ISO）：本地 15:35 要手算时区，
            # 且缺世代前后关系与产出它的进程身份——"分不清哪个世代产生的东西"
            # 正是这四个缺口造成。UTC/本地/epoch/日历 四口径 + 实例身份 + 前代
            # 引用 + 当时提交配置一起落盘，任何一项单独都能定位到唯一时刻。
            import socket as _socket_m
            _now_utc = datetime.now(timezone.utc)
            _now_local = datetime.now().astimezone()
            _iso_cal = _now_local.isocalendar()
            _prev_local = None
            try:
                _pm = os.path.join(prev_gen_dir, "manifest.json")
                if os.path.isfile(_pm):
                    with open(_pm, "r", encoding="utf-8") as _f:
                        _prev_local = (json.load(_f) or {}).get("committed_at_local")
            except Exception:
                _prev_local = None

            # ── ③ 世代目录 manifest（审计/恢复索引；非 stack.save_to_disk 全量重写）──
            manifest = {
                "generation": commit_gen,
                "phase": phase,
                "source_mode": "orchestrator_real",
                "loss": _loss,
                "total_step": step,
                "planned_step": planned_step,  # [P882] placeholder 顺延提交时记录原提交点
                "storage_mode": "full",
                "shard_mb": 500,  # [2026-10-26] 单组件 >500MB 自动分片阈值（P4-fix 对齐）
                "components": component_files,
                "copied_from_prev": copied_files,  # [P883] 冻结组件分片从上一世代复制（零内存），
                                                    # 非 clone 落盘的分片清单（审计/一致性说明）
                "trainable_component_count": trainable_comps,
                # ── 时间四口径（任一单独可定位唯一时刻）──
                "committed_at": _now_utc.isoformat(),  # 兼容旧消费端（= committed_at_utc）
                "committed_at_utc": _now_utc.isoformat(),
                "committed_at_local": _now_local.isoformat(),
                "committed_at_human": _now_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "timezone_name": _now_local.tzname() or "unknown",
                "timezone_offset": _now_local.strftime("%z"),
                "epoch_seconds": round(_now_utc.timestamp(), 6),
                "calendar": {
                    "year": _now_local.year,
                    "century": (_now_local.year - 1) // 100 + 1,
                    "quarter": (_now_local.month - 1) // 3 + 1,
                    "iso_week": _iso_cal[1],
                    "day_of_year": int(_now_local.strftime("%j")),
                },
                # ── 实例身份：同一世代号由不同进程产生时的唯一区分项 ──
                "instance": {
                    "pid": os.getpid(),
                    "hostname": _socket_m.gethostname(),
                },
                # ── 世代链与提交契约快照 ──
                "prev_generation": (commit_gen - 1) if commit_gen > 1 else None,
                "prev_committed_at_local": _prev_local,
                "commit_interval_steps": commit_interval,
                "max_generations": max_gens,
            }
            try:
                with open(os.path.join(gen_dir, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.warning("P879-13: manifest 写入失败（不阻断登记）: %s", e)

            # ── ④ WeightRegistry 登记 + 调用侧编号修正 ──
            rel_filename = f"gen_{commit_gen}_full/manifest.json"
            reg.push_generation(
                model_key=MODEL_KEY,
                phase=phase,
                loss=_loss,
                filename=rel_filename,
            )
            # push_generation 内部写冻结编号 → 改回权威编号并持久化
            gens = reg.list_generations(MODEL_KEY) or []
            if gens:
                gens[-1]["generation"] = commit_gen
                try:
                    reg._persist_config()
                except Exception as e:
                    logger.warning("P879-13: 编号修正持久化失败: %s", e)

            if planned_step is not None:
                logger.info("训练-服务协调器: 真实世代提交 g%d（step=%d, phase=%s, loss=%.4f, 组件=%d[clone=%d/copy=%d], 顺延自提交点 step=%d）——P882/P883",
                            commit_gen, step, phase, _loss, len(component_files),
                            len(component_files) - len(copied_files), len(copied_files),
                            planned_step)
            else:
                logger.info("训练-服务协调器: 真实世代提交 g%d（step=%d, phase=%s, loss=%.4f, 组件=%d[clone=%d/copy=%d]）——P879-13/P883",
                            commit_gen, step, phase, _loss, len(component_files),
                            len(component_files) - len(copied_files), len(copied_files))
            # [P883] 显式释放全量权重快照（不等 GC）：~15GB 级 dict 滞留会延长驻留
            # 窗口；落盘已完成、登记已完成，flat 不再被引用（异常路径靠引用计数释放）。
            flat.clear()

            # ── [P908] 磁盘侧世代保留上限清理（配置驱动，禁静默）──
            # 与 P888（step_N.pt 清理）并列：此处清 gen_*_full/ 正式世代快照。
            # 配置 training_generation.prune_on_commit（缺省 true）开关；
            # 保留数量复用 max_generations（已在上方 _tg 读取）。
            # 失败语义：独立 try/except，ERROR 级日志，不 raise、不阻断训练；
            # 下次提交时自然重试。
            try:
                if bool(_tg.get("prune_on_commit", True)):
                    _gen_root = reg.resolve_generation_dir(MODEL_KEY)
                    self._prune_disk_generations(_gen_root, max_gens)
            except Exception as _e908:
                logger.error(
                    "P908: 世代磁盘清理调用异常（不阻断训练，下次提交重试）: %s",
                    _e908)
        except Exception as e:
            logger.warning("训练-服务协调器: 世代提交失败（不阻断训练）: %s", e)

    def _resume_latest_orchestrator_ckpt(self, orch) -> None:
        """[P875-7] 训练恢复：_ensure_language_model 装配后自动加载最新 step_N.pt。

        编排器统一 checkpoint（全部注册组件 state_dict + optimizer + scheduler）——
        重启后续训而非从零；并把协调器 _total_trained_steps 同步为 ckpt 步数，
        步数续记（下次落盘 step_40/60... 不覆盖历史）。无 ckpt / 加载失败 →
        从零训练（不阻断训练主链）。[P875-6] EWC 异常权重已被有限性保护隔离，
        此处加载仅取权重续训，异常分量在训练中继续被按 0 处理。
        """
        import os
        _root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        _dir = os.path.join(_root, "data", "weights", "orchestrator")
        if not os.path.isdir(_dir):
            logger.info("训练-服务协调器: 无编排器权重目录，从零训练")
            return
        # [P906] 双形态同池扫描：旧 step_N.pt（单文件，回退旧逻辑）+
        # 新 step_N/ 目录（sharded-v1，manifest 索引）。按 step 号取最新。
        _candidates = []
        try:
            for name in os.listdir(_dir):
                full = os.path.join(_dir, name)
                if name.startswith("step_") and name.endswith(".pt") and name[5:-3].isdigit():
                    _candidates.append((int(name[5:-3]), "file", full))
                elif os.path.isdir(full) and name.startswith("step_") and name[5:].isdigit():
                    _candidates.append((int(name[5:]), "dir", full))
        except OSError as _e906:
            logger.warning("训练-服务协调器: 编排器权重目录扫描失败: %s", _e906)
            return
        if not _candidates:
            logger.info("训练-服务协调器: 无历史编排器权重，从零训练")
            return

        _ckpt_step, _kind, _latest = max(_candidates, key=lambda x: x[0])
        if _kind == "dir":
            _ok = orch.load_checkpoint_sharded(_latest)
        else:
            _ok = orch.load_checkpoint(_latest)
        if not _ok:
            logger.warning("训练-服务协调器: 恢复加载失败 %s——从零训练（不阻断）", _latest)
            return
        _ts = getattr(self, "_total_trained_steps", 0)
        if _ckpt_step > _ts:
            self._total_trained_steps = _ckpt_step
        logger.info("训练-服务协调器: 训练恢复成功 %s（step=%s，格式=%s）——续训非从零",
                    _latest, _ckpt_step, "sharded-v1" if _kind == "dir" else "single-file")

    def _train_via_orchestrator(self, batch):
        """编排器真训练（forward+backward+optimizer.step）。

        返回兼容主类日志的 dict（total 字段）并如实标注 mode="orchestrator_real"；
        编排器不可用/被门控跳过/异常 → None（主类降级占位，禁假标注）。
        """
        try:
            orch = self._get_orchestrator()
            # [P879-12] 先于语言模型装配注册 bridge：首次 build_optimizer 自动收录其参数组
            self._ensure_consciousness_bridge(orch)
            # [P1043 批次八] 丘脑景观组件装配：同 bridge 时序，先于语言模型 build_optimizer
            self._ensure_thalamus(orch)
            # [VISION-WIRE] 生成式视觉编码器装配：先于语言模型 build_optimizer，参数入统一优化器
            self._ensure_vision_encoder(orch)
            if not self._ensure_language_model(orch):
                return None
            if not getattr(self, "_resume_ckpt_done", False):
                # [P875-7] 训练恢复：装配完成后加载一次最新 step_N.pt（续训）
                self._resume_latest_orchestrator_ckpt(orch)
                self._resume_ckpt_done = True
            brain = batch.get("brain_state")
            ids = batch.get("input_ids")
            if brain is None or ids is None:
                return None
            sensory = brain.detach().cpu().numpy() if hasattr(brain, "detach") else brain
            text_tokens = ids
            # [VISION-WIRE] 真实像素帧透传编排器；无帧=None，编排器视觉分支静默跳过
            images = batch.get("images")
            result = orch.train_step(sensory, text_tokens, images=images)
            if not isinstance(result, dict):
                return None
            if result.get("skipped"):
                # [P908-2] 门控/锁/控制器拒单是合法的"本步不学"，与"编排器不可用/异常"
                # （_ensure_language_model 失败、brain/ids 缺失、抛异常）语义不同：
                # 不可用 → 主类回落旧引擎占位算术（engine_placeholder）；
                # 拒单   → 不得回落、不得伪装成一次训练步，返回 orchestrator_skipped
                #          让主类记为门控跳过（禁假 L6：旧引擎 2619/15646 这类无意义
                #          loss 不得冒充真实训练 loss 进入 loss_history）。
                reason = result.get("reason", "unknown")
                logger.info("训练-服务协调器: 编排器门控拒单（%s）——本步不学，不回落旧引擎", reason)
                return {
                    "mode": "orchestrator_skipped",
                    "skipped": True,
                    "reason": reason,
                    "total": None,
                    "total_loss": None,
                }
            total = float(result.get("total_loss", 0.0))
            # [P882] 落盘/世代提交挂点已上移 tick 层（_after_train_step_commit 统一
            # 调度，real/placeholder 步皆到），此处不再内嵌调用——提交点不随分支丢失。
            return {
                "total": total,
                "total_loss": total,
                "lm_loss": float(result.get("lm_loss", 0.0)),
                "mode": "orchestrator_real",
                "best_loss": float(result.get("best_loss", total)),
                "gate_rejects": result.get("gate_rejects"),
                "brain_components_trained": result.get("brain_components_trained"),
                # [VISION-WIRE] 视觉观测字段透传协调器（纯观测，不改训练行为）：
                # 回退口径：删除以下 5 行，步内即不再打印 vis=/vis_grad=（视觉分量仍并入 total_loss）。
                "vision_loss": result.get("vision_loss"),
                "vision_grad_fn": result.get("vision_grad_fn"),
                "vision_grad_params": result.get("vision_grad_params"),
                "vision_grad_slot": result.get("vision_grad_slot"),
                "vision_skip_reason": result.get("vision_skip_reason"),
            }
        except Exception as e:
            logger.warning("训练-服务协调器: 编排器真训练不可用（降级占位）: %s", e)
            return None
