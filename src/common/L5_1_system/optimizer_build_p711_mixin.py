# -*- coding: utf-8 -*-
"""[P1038/P168] P711 统一优化器构建/冻结/offload Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- [P758 ④-a-3] `build_unified_optimizer`：公开别名，转发 `_p711_build_unified_optimizer`；
- [P711/P366/P361] `_p711_build_unified_optimizer`：晚注册补注册 + registry 兜底补灌 →
  P881 白名单过滤注册优化器组 → 串联冻结/offload → engine.build_unified_optimizer() 赋 engine.optimizer；
- [P881] `_p881_read_optimizer_policy`：读 optimizer 治理段（trainable_groups/freeze_components/offload）；
- [P881] `_p881_freeze_and_offload`：名单组件冻结 + 可选大参数 offload 回收内存。

依赖：
- 运行时由宿主实例提供 self._logger；engine 为入参（WholeBrainTrainingEngine）；
- ComponentRegistry / config_router / torch / gc 均在方法内局部 import，避免循环导入；
- 不持有模型权重、不构成独立训练器/优化器；优化器本体仍由引擎侧 build_unified_optimizer 构造。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第四片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""


class OptimizerBuildP711Mixin:
    """P711 统一优化器装配：组注册 + P881 白名单/冻结/offload + 引擎侧优化器构建。"""

    def build_unified_optimizer(self, engine):
        """[P758 阶段④-a-3] 公开别名：P711 统一优化器构建入口（供 ComputeEngineFacade 走公开接口）。"""
        return self._p711_build_unified_optimizer(engine)

    def _p711_build_unified_optimizer(self, engine):
        """[P711] [P366]注册+[P361]构建独立实现（懒加载分支与兜底共用）。"""
        try:
            # [P726] 晚注册补注册（第二调用点）：P366 优化器组构建前兜底——
            # 所有初始化路径均已执行完，补注册必抓到装配遍历错过的组件。
            # [P741] 范围扩展：causal + 4 个生成侧就绪组件（imagination_drawing /
            # differentiable_brush_renderer / pet_avatar_brush / generative_vision_encoder），
            # 与 whole_brain_component_mixin._P741_BACKFILL_TARGETS 保持一致；
            # 其余 24 个 enabled 残留组件仍移交装配线 P722 裁决。
            try:
                _backfill = getattr(engine, '_backfill_trainable_components', None)
                if _backfill is not None:
                    _backfill(set(), {
                        "causal_reasoning_network",
                        "imagination_drawing",
                        "differentiable_brush_renderer",
                        "pet_avatar_brush",
                        "generative_vision_encoder",
                    })
            except Exception as _be:
                self._logger.warning("[P726] 优化器构建前晚注册补注册失败(降级): %s", str(_be)[:100])
            # [P866] 空组件/空参数组兜底：engine._trainable_components 空 **或** 优化器参数组空时，
            # 从全局 ComponentRegistry 补灌（P866 运行实证 79668 段：组件=63 非空但 [UnifiedOpt]
            # 0 参数组——组件已注册但未向优化器暴露参数，判定必须覆盖"非空但组空"）。
            # 背景：装配线（P722/P726）与训练引擎（get_whole_brain_trainer 单例）存在多实例/
            # 时序竞争——配置 load 未完成时 P711 构建 → 0 参数组 → 训练空转。registry 是全局
            # 唯一真源（P148/P726 注册的实例都在其中），补灌后优化器组可构建。
            _comps_now = getattr(engine, '_trainable_components', {})
            _groups_now = getattr(engine, '_optimizer_groups', {})
            if not _comps_now or not _groups_now:
                try:
                    from common.L3_0_base.base.registry.component_registry import ComponentRegistry
                    _reg_inst = ComponentRegistry.get_instance()
                    _tc = engine._trainable_components
                    _all = _reg_inst.get_all_instances()
                    _added = 0
                    for _rid, _rc in _all.items():
                        if _rid not in _tc:
                            _tc[_rid] = _rc
                            _added += 1
                    if _added:
                        self._logger.info("[P866] registry 兜底补灌: +%d 组件 (engine=%d)",
                                          _added, len(_tc))
                except Exception as _be2:
                    self._logger.warning("[P866] registry 补灌失败(降级): %s", str(_be2)[:100])
            _comp_to_group = {
                "test_self_supervised": "self_supervised",
                "vision_encoder": "vision",
                "audio_encoder": "audio",
                "language_model": "language",
                "tactile_encoder": "tactile",
                "world_model": "world_model",
            }
            _registered_groups = []
            # [P881] 配置驱动白名单：照搬 orchestrator._read_optimizer_policy 读法，
            # 兼容 training_features.optimizer / 顶层 optimizer 两种嵌套，仅当含治理键
            # （trainable_groups/freeze_components）才采用。异常/空名单 → 回退现状（零回归）。
            _p881_opt = self._p881_read_optimizer_policy()
            _p881_wl = _p881_opt.get("trainable_groups") or []
            _p881_fz = _p881_opt.get("freeze_components") or []
            _p881_oload = bool(_p881_opt.get("offload_frozen", False))
            _p881_omin = int(_p881_opt.get("offload_min_params", 50_000_000))
            if _p881_wl:
                self._logger.info(
                    "[P881] 白名单过滤注册: %s (全量组件=%d → 仅组名/comp_id 命中者注册)",
                    _p881_wl, len(getattr(engine, '_trainable_components', {})))
            for _comp_id, _comp in getattr(engine, '_trainable_components', {}).items():
                _group_name = _comp_to_group.get(_comp_id, _comp_id)
                # [P881] 白名单：组名或 comp_id 命中才注册，未命中 continue（不注册=不进 AdamW）
                if _p881_wl and _group_name not in _p881_wl and _comp_id not in _p881_wl:
                    continue
                try:
                    engine.register_group_from_config(_group_name, _comp)
                    _registered_groups.append(_group_name)
                except Exception as _ge:
                    self._logger.warning("[P366] 组件 %s 注册优化器组失败: %s", _comp_id, str(_ge)[:80])
            self._logger.info("[P366] 已注册 %d 个优化器组: %s", len(_registered_groups), _registered_groups)
            # [P881] 静默失效保护：白名单非空却命中 0 组 → 通常是配置名单与运行时 comp_id 不对齐
            # （例如配置写 model 而组件 id 是 language_model）。此时若继续走 build_unified_optimizer，
            # 会得到 optimizer=None 且日志只有一句 warning → 训练静默不跑。宁可回退全量（零回归）。
            if _p881_wl and not _registered_groups:
                self._logger.error(
                    "[P881] 白名单 %s 未命中任何组件（运行时 comp_id=%s）→ 回退全量注册（零回归，"
                    "请核对 training_features.optimizer.trainable_groups 与组件 id）",
                    list(_p881_wl), list(getattr(engine, '_trainable_components', {}).keys()))
                for _comp_id, _comp in getattr(engine, '_trainable_components', {}).items():
                    _group_name = _comp_to_group.get(_comp_id, _comp_id)
                    try:
                        engine.register_group_from_config(_group_name, _comp)
                        _registered_groups.append(_group_name)
                    except Exception as _ge:
                        self._logger.warning("[P366] 回退注册 %s 失败: %s", _comp_id, str(_ge)[:80])
                self._logger.info("[P881] 回退后已注册 %d 个优化器组: %s",
                                  len(_registered_groups), _registered_groups)
            # [P881] 串联冻结+offload：对 freeze_components 名单内组件逐参数 requires_grad=False，
            # offload_frozen=true 且总参数>=offload_min_params 时释放参数内存（p.data=empty(0)）。
            self._p881_freeze_and_offload(engine, _p881_fz, _p881_oload, _p881_omin)
            optimizer = engine.build_unified_optimizer()
            if optimizer is not None:
                stats = engine.get_optimizer_stats()
                self._logger.info(
                    "[P361] 统一优化器已构建: %d 组 / %d 参数",
                    stats['num_groups'], stats['total_params']
                )
                engine.optimizer = optimizer
        except Exception as e:
            import traceback as _tb
            self._logger.warning("[P361] 统一优化器构建失败: %s\n%s",
                                 str(e)[:150], _tb.format_exc()[-1200:])

    def _p881_read_optimizer_policy(self) -> dict:
        """[P881] 读取 optimizer 治理段（trainable_groups/freeze_components/offload_frozen）。

        照搬 orchestrator._read_optimizer_policy 读法（orchestrator.py:440-482）：
        走 config_router 读 services_training_features_training_features，兼容
        training_features.optimizer 与顶层 optimizer 两种嵌套；仅当含治理键才采用
        （避免误读引擎旧 optimizer 段 kind/base_lr/groups）。异常/全缺 → 空 dict
        （回退现状全量注册=零回归）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            data = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
        except Exception as _e:
            self._logger.warning("[P881] 治理配置读取失败(回退全量): %s", str(_e)[:100])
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

    def _p881_freeze_and_offload(self, engine, freeze_names, offload_on, offload_min):
        """[P881] 对 freeze_components 名单内组件冻结 + 可选 offload。

        照搬 orchestrator._apply_freeze_list 模式（orchestrator.py:484-554）：
        - 在 engine._trainable_components 里按 comp_id 找组件，找不到再查全局 registry；
        - 逐参数 requires_grad=False（日志打印组件名与参数量）；
        - offload_on 且总参数>=offload_min 时，跳过 _bound_upper/_bound_lower/
          liquid_bridge._bound_concept_storage/_bound_matrix/_bound_hardening 挂载的
          外部参数后 p.data=torch.empty(0, device=p.device)，随后 gc.collect()。

        安全依据（代码级）：
        - P690 落盘（training_step_p690_mixin.py:285-304）只写 requires_grad=True 参数，
          冻结组件 _comp_dict={} 自动 continue，不会写 shape[0] 空分片污染 trainable_live。
        - P883 世代提交（serve_train_coordinator_orchestrator_mixin.py:462-486）对冻结
          组件走 shutil.copy2 从磁盘复制上一世代分片，不依赖内存参数，清空 data 不缺片。
        - 故不摘除 engine._trainable_components（摘除会改变 unified_train_step 遍历结构
          引入新风险），照搬 orchestrator 冻结+offload 模式即可。
        """
        if not freeze_names:
            return
        try:
            import torch
            import gc as _gc
        except Exception:
            return
        tc = getattr(engine, '_trainable_components', {}) or {}
        frozen_log = []
        offloaded_log = []
        for name in freeze_names:
            comp = tc.get(name)
            if comp is None:
                try:
                    from common.L3_0_base.base.registry.component_registry import ComponentRegistry
                    _reg = ComponentRegistry.get_instance()
                    _ri = _reg.get(name)
                    comp = getattr(_ri, 'module', None) or _ri
                except Exception:
                    comp = None
            if comp is None:
                self._logger.debug("[P881] 冻结跳过：engine._trainable_components 无 %s", name)
                continue
            mod = getattr(comp, 'module', None) or comp
            if not isinstance(mod, torch.nn.Module):
                continue
            n_frozen = 0
            for p in mod.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    n_frozen += p.numel()
            total_params = sum(p.numel() for p in mod.parameters())
            frozen_log.append(f"{name}({total_params:,})")
            self._logger.info("[P881] 已冻结组件: %s (%d 参数, 本步冻结 %d)",
                              name, total_params, n_frozen)
            if offload_on and total_params >= offload_min:
                try:
                    _skip = set()
                    _lb = getattr(mod, "liquid_bridge", None)
                    for _m in (getattr(mod, "_bound_upper", None),
                               getattr(mod, "_bound_lower", None),
                               getattr(_lb, "_bound_concept_storage", None),
                               getattr(_lb, "_bound_matrix", None),
                               getattr(_lb, "_bound_hardening", None)):
                        if _m is not None and hasattr(_m, "parameters"):
                            _skip.update(id(p) for p in _m.parameters())
                    for p in mod.parameters():
                        if id(p) in _skip:
                            continue
                        p.data = torch.empty(0, device=p.device)
                    _gc.collect()
                    offloaded_log.append(f"{name}({total_params // 1_000_000}M)")
                    self._logger.info(
                        "[P881] 冻结组件 offload: %s (%d 参数) 内存已释放",
                        name, total_params)
                except Exception as _e:
                    self._logger.warning("[P881] offload %s 失败(不阻断): %s", name, str(_e)[:120])
        if frozen_log:
            self._logger.info("[P881] 冻结完成: %s", ", ".join(frozen_log))
        if offloaded_log:
            self._logger.info("[P881] offload 完成: %s", ", ".join(offloaded_log))
