# -*- coding: utf-8 -*-
"""[P1038/P168] P879-14 图文对齐 tick 链 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- 模块级 `_P879_14_ALIGN_TARGETS` 与 `_load_p879_14_targets()`：对齐装配目标集，
  配置缺失时回退代码默认（与现状一致）；
- `_p879_14_assemble_alignment`：配置驱动双注册对齐组件进生产训练图；
- `_p543_assemble_injected_components`：brain_regions 声明但未进实例表组件的三注册；
- `_p879_14_resolve_tick_engine`：只读解析已存在引擎单例，禁止缺省强建；
- `_p879_14_instantiate_from_config`：importlib 直例化单个对齐组件并双注册；
- `_p879_14_tick_assemble`：tick 域幂等装配，串联上述方法，实例缓存 self._p879_14_align_inst。

依赖：
- 模块级函数/常量随本片迁入本模块，方法内裸调用在本模块命名空间解析；
- 所有第三方/标准库均方法内局部 import；日志沿用 self._logger；
- 不持有模型权重、不构成独立训练器/优化器。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第七片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""

# [P879-14] 跨模态对齐装配目标集：声明（file/class/config_section/enabled）全部来自
# trainable_components.yaml，本常量仅作装配白名单（同 P726/P741 目标集先例），
# 不在此硬编码构造参数——实例化 kwargs 由 config_section 从 unified_training 读入。
# [P911 2026-10-29] 恢复：R8-C 四根因已修（no_grad 移除+side keys 改 bus canonical
# 真实语义特征 visual_features/audio_features/spk_seq+队列 B≥4 多负样本），
# 组件走主遍历路径真梯度（loss 返统一引擎 backward，P145 合规不独立 backward）。
_P879_14_ALIGN_TARGETS = ("neuro_visual_alignment", "neuro_align")


import logging
_logger = logging.getLogger(__name__)
def _load_p879_14_targets():
    """从 unified_training.yaml 读 p879_14_align_targets，缺省用代码默认（与现状一致）。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        ucfg = load_yaml_config("unified_training") or {}
        cfg = ucfg.get("p879_14_align_targets")
        if isinstance(cfg, list) and cfg:
            return tuple(cfg)
    except Exception as e:
        _logger.debug("_load_p879_14_targets 操作失败: %s", e)
    return _P879_14_ALIGN_TARGETS


class AlignTickP879Mixin:
    """P879-14 图文对齐 tick 链：配置驱动装配、引擎解析、直例化兜底与幂等 tick。"""
    def _p879_14_assemble_alignment(self, engine) -> None:
        """[P879-14] 配置驱动装配跨模态对齐组件进生产训练图（双注册）。

        背景：P879-14 已在 trainable_components.yaml / unified_training.yaml 声明
        neuro_visual_alignment（视觉↔文本双向 InfoNCE）与 neuro_align（音频↔语义
        双向 InfoNCE），但生产装配器 auto_register_all_trainable 唯一数据源 =
        cognitive_matrix_assembly.yaml（无此两条），P726 硬编码 backfill 目标集亦不含
        → 两组件从未进 engine._trainable_components，unified_train_step 遍历不到。
        本方法在 tick 域（unified_train_step 引擎解析后、优化器构建前）按配置声明
        importlib 真实实例化，三落位：
          ① trainable_component 全局 ComponentRegistry（P148 同源）；
          ② base/registry ComponentRegistry 实例表（P866 补灌同源）；
          ③ engine._trainable_components（统一训练调度表，unified_train_step 遍历源）。
        失败仅 warning 降级，不阻断主训练链；不喂假配对数据（组件自身无配对时诚实
        零损失 paired=False，禁 randn 假配对）。
        """
        tc = getattr(engine, "_trainable_components", None)
        if tc is None:
            return
        align_targets = _load_p879_14_targets()
        # 幂等且引擎可替换：两目标均已在表则直接返回（不依赖跨 tick 布尔标志，
        # 引擎热重建后表为空会自然重新装配）
        if all(c in tc for c in align_targets):
            return
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            import importlib

            tcfg = load_yaml_config("trainable_components") or {}
            ucfg = load_yaml_config("unified_training") or {}

            # 两个全局注册表均容错获取（任一不可用不阻断引擎表装配）
            reg_trainable = None
            reg_base = None
            try:
                from common.L3_0_base.base.trainer.trainable_component import (
                    ComponentRegistry as _TRegistry,
                )
                reg_trainable = _TRegistry.get_instance()
            except Exception:
                reg_trainable = None
            try:
                from common.L3_0_base.base.registry.component_registry import (
                    ComponentRegistry as _BRegistry,
                )
                reg_base = _BRegistry.get_instance()
            except Exception:
                reg_base = None

            filled = []
            for spec in tcfg.get("trainable_components", []):
                cid = spec.get("id")
                if cid not in align_targets:
                    continue
                if not spec.get("enabled", True):
                    continue
                if cid in tc:
                    continue  # 幂等：已在引擎表（懒加载/P363 路径已装）
                fp, cn = spec.get("file"), spec.get("class")
                if not fp or not cn:
                    self._logger.warning(
                        "[P879-14] 装配跳过 %s：缺 file/class 声明", cid)
                    continue
                try:
                    # config_section → unified_training 段读初始化参数（P363 配置化）
                    kwargs = {}
                    sec = spec.get("config_section")
                    if sec and isinstance(ucfg.get(sec), dict):
                        kwargs = dict(ucfg[sec])
                    # file（src/.../x.py）→ 点分模块路径，importlib 真实实例化
                    pp = fp.replace("\\", ".").replace("/", ".")
                    if pp.startswith("src."):
                        pp = pp[4:]
                    if pp.endswith(".py"):
                        pp = pp[:-3]
                    mod = importlib.import_module(pp)
                    cls = getattr(mod, cn)
                    inst = cls(**kwargs)
                    if not hasattr(inst, "train_step"):
                        self._logger.warning(
                            "[P879-14] 装配跳过 %s：无 train_step 接口", cid)
                        continue
                    # 双注册全局表（幂等，已注册则跳过）
                    try:
                        reg_trainable.register(inst)
                    except Exception as _re:
                        self._logger.debug(
                            "[P879-14] trainable registry 注册 %s: %s", cid, _re)
                    try:
                        reg_base.register_instance(inst, name=cid)
                    except Exception as _rb:
                        self._logger.debug(
                            "[P879-14] base registry 注册 %s: %s", cid, _rb)
                    # 进引擎调度表（unified_train_step 遍历源）
                    tc[cid] = inst
                    # 续训路径（optimizer 已构建）：补挂参数组，不重建、不清 AdamW 状态
                    # （P879-12 范式）；fresh build（optimizer=None）由 _p711 遍历注册。
                    opt = getattr(engine, "optimizer", None)
                    if opt is not None and hasattr(
                            engine, "register_group_from_config"):
                        try:
                            engine.register_group_from_config(cid, inst)
                            opt.add_param_group({
                                "params": [p for p in inst.parameters()
                                           if p.requires_grad],
                                "lr": 1e-3, "weight_decay": 1e-5,
                            })
                        except Exception as _og:
                            self._logger.debug(
                                "[P879-14] %s 参数组补挂跳过: %s", cid, _og)
                    filled.append(cid)
                except Exception as _ce:
                    self._logger.warning(
                        "[P879-14] 对齐组件 %s 装配失败(降级不阻断): %s",
                        cid, str(_ce)[:150])

            if filled:
                n_params = 0
                for _cid in filled:
                    _inst = tc.get(_cid)
                    if _inst is not None:
                        n_params += sum(
                            p.numel() for p in _inst.parameters()
                            if p.requires_grad)
                self._logger.info(
                    "[P879-14] 对齐组件已装配进训练图: %s (engine 表=%d, params=%d)",
                    ", ".join(filled), len(tc), n_params)
        except Exception as e:
            self._logger.warning(
                "[P879-14] 对齐装配块异常(降级不阻断主训练链): %s",
                str(e)[:150])

    def _p543_assemble_injected_components(self, engine) -> None:
        """[P543 包3] 配置驱动装配注入：把 brain_regions 已声明但未进 ComponentRegistry
        的组件三注册进训练图（trainable registry + base registry + engine._trainable_components）。

        背景（包1 取证线实证）：装配容器（_regions→优化器 76 组）与落盘容器
        （engine._trainable_components→P690 分片）是两个不同集合。auditory_encoder
        虽在 brain_regions/auditory.yaml 声明并注册到 central_registry（类表），但
        未进 ComponentRegistry（实例表）→ P690 不遍历 → 无落盘分片。本方法照
        _p879_14_assemble_alignment 同模式补实例表。

        配置源：brain_trainable_components.yaml → assembly_injection 段（config_router，禁硬编码路径）。
        幂等：已在 engine._trainable_components 的 id 跳过。失败仅 warning 降级不阻断。
        """
        tc = getattr(engine, "_trainable_components", None)
        if tc is None:
            return
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            import importlib
            cfg = load_yaml_config("brain_trainable_components") or {}
            inj = cfg.get("assembly_injection") or {}
            if not isinstance(inj, dict) or not inj:
                return

            reg_trainable = None
            reg_base = None
            try:
                from common.L3_0_base.base.trainer.trainable_component import (
                    ComponentRegistry as _TReg,
                )
                reg_trainable = _TReg.get_instance()
            except Exception:
                reg_trainable = None
            try:
                from common.L3_0_base.base.registry.component_registry import (
                    ComponentRegistry as _BReg,
                )
                reg_base = _BReg.get_instance()
            except Exception:
                reg_base = None

            filled = []
            for cid, spec in inj.items():
                if not isinstance(spec, dict):
                    continue
                if not spec.get("enabled", True):
                    continue
                if cid in tc:
                    continue  # 幂等
                cp, cn = spec.get("class_path"), spec.get("class_name")
                if not cp or not cn:
                    continue
                try:
                    kwargs = dict(spec.get("kwargs") or {})
                    mod = importlib.import_module(cp)
                    cls = getattr(mod, cn)
                    inst = cls(**kwargs)
                    # 显式置可训（不靠"收全部注册参数"全局回退）
                    if spec.get("trainable", True):
                        for p in inst.parameters():
                            p.requires_grad_(True)
                    n_params = sum(p.numel() for p in inst.parameters() if p.requires_grad)
                    try:
                        reg_trainable.register(inst) if reg_trainable else None
                    except Exception as _re:
                        self._logger.debug("[P543] trainable registry 注册 %s: %s", cid, _re)
                    try:
                        reg_base.register_instance(inst, name=cid) if reg_base else None
                    except Exception as _rb:
                        self._logger.debug("[P543] base registry 注册 %s: %s", cid, _rb)
                    tc[cid] = inst
                    # 续训路径补挂参数组（optimizer 已构建）
                    opt = getattr(engine, "optimizer", None)
                    if opt is not None and hasattr(engine, "register_group_from_config"):
                        try:
                            engine.register_group_from_config(cid, inst)
                            opt.add_param_group({
                                "params": [p for p in inst.parameters() if p.requires_grad],
                                "lr": float(spec.get("lr", 1e-4)),
                                "weight_decay": 1e-5,
                            })
                        except Exception as _og:
                            self._logger.debug("[P543] %s 参数组补挂跳过: %s", cid, _og)
                    filled.append((cid, n_params))
                except Exception as _ce:
                    self._logger.warning(
                        "[P543] 注入组件 %s 装配失败(降级不阻断): %s", cid, str(_ce)[:150])

            if filled:
                total = sum(n for _, n in filled)
                self._logger.info(
                    "[P543] 装配注入完成: %s (engine 表=%d, params=%d)",
                    ", ".join(f"{c}({n})" for c, n in filled), len(tc), total)
                # [P543 限定A] 验证注入组件参数确实在 optimizer.param_groups 中
                opt = getattr(engine, "optimizer", None)
                if opt is not None and hasattr(opt, "param_groups"):
                    for cid, _ in filled:
                        inst = tc.get(cid)
                        if inst is None:
                            continue
                        inst_param_ids = {id(p) for p in inst.parameters() if p.requires_grad}
                        found = 0
                        for grp in opt.param_groups:
                            for p in grp.get("params", []):
                                if id(p) in inst_param_ids:
                                    found += 1
                        self._logger.info(
                            "[P543] 优化器成员验证: %s 参数在 optimizer.param_groups 中=%d/%d",
                            cid, found, len(inst_param_ids))
        except Exception as e:
            self._logger.warning("[P543] 装配注入块异常(降级): %s", str(e)[:150])

    # ── [P879-14] P563 tick 域装配（生产实证：unified_train_step 在 P631 prewarm
    # 下从不执行，世代线 orchestrator 不遍历 engine 表；真实在跑路径 = neural-train-scheduler）──

    def _p879_14_resolve_tick_engine(self):
        """[P879-14] tick 域只读解析已存在的引擎单例，禁止 get_whole_brain_trainer()
        缺省强建（P631 prewarm 下会触发 1.7B 反量化/重装配，P866 内存红线）。"""
        eng = getattr(self, "_training_engine", None)
        if eng is None:
            orch = getattr(self, "_orchestrator", None)
            eng = getattr(orch, "training_engine", None) if orch is not None else None
        if eng is None:
            try:
                import whole_brain.training as _wt
                eng = _wt._WHOLE_BRAIN_TRAINER_SINGLETON.get("default")
            except Exception:
                eng = None
        return eng

    def _p879_14_instantiate_from_config(self, cid: str):
        """[P879-14] 按 trainable_components.yaml 声明 importlib 直例化单个对齐组件，
        并双注册两个全局表；引擎缺失（prewarm）时 tick 兜底使用。失败返回 None。"""
        try:
            import importlib
            from common.L3_0_base.config.config_router import load_yaml_config
            tcfg = load_yaml_config("trainable_components") or {}
            ucfg = load_yaml_config("unified_training") or {}
            spec = next(
                (s for s in tcfg.get("trainable_components", [])
                 if s.get("id") == cid), None)
            if not spec:
                return None
            fp, cn = spec.get("file"), spec.get("class")
            if not fp or not cn:
                return None
            kwargs = {}
            sec = spec.get("config_section")
            if sec and isinstance(ucfg.get(sec), dict):
                kwargs = dict(ucfg[sec])
            pp = fp.replace("\\", ".").replace("/", ".")
            if pp.startswith("src."):
                pp = pp[4:]
            if pp.endswith(".py"):
                pp = pp[:-3]
            inst = getattr(importlib.import_module(pp), cn)(**kwargs)
            if not hasattr(inst, "train_step"):
                return None
            try:
                from common.L3_0_base.base.trainer.trainable_component import (
                    ComponentRegistry as _TReg,
                )
                _TReg.get_instance().register(inst)
            except Exception as e:
                _logger.debug("_p879_14_instantiate_from_config 操作失败: %s", e)
            try:
                from common.L3_0_base.base.registry.component_registry import (
                    ComponentRegistry as _BReg,
                )
                _BReg.get_instance().register_instance(inst, name=cid)
            except Exception as e:
                _logger.debug("_p879_14_instantiate_from_config 操作失败: %s", e)
            return inst
        except Exception as _ie:
            self._logger.debug("[P879-14] tick 直例化 %s 失败: %s",
                               cid, str(_ie)[:100])
            return None

    def _p879_14_tick_assemble(self):
        """[P879-14] tick 域幂等装配：引擎存在→双注册进 engine 表（含晚出现/热重建）；
        引擎未建（P631 prewarm）→按配置直例化并注册全局表兜底。实例缓存
        self._p879_14_align_inst 供对齐分支调度。

        生产实证根因（52712）：prewarm 期引擎=None 时直例化填满 cache，旧实现仅凭
        cache 满即早返回，引擎随后在 23:52 出现后永久漏装 engine 表/统一优化器参数组。
        故禁止仅凭 cache 早返回——每拍都解析引擎，引擎表缺目标即补装。"""
        cache = getattr(self, "_p879_14_align_inst", None) or {}
        align_targets = _load_p879_14_targets()
        engine = self._p879_14_resolve_tick_engine()
        if engine is not None:
            tc = getattr(engine, "_trainable_components", None)
            if isinstance(tc, dict) and not all(
                    k in tc for k in align_targets):
                self._p879_14_assemble_alignment(engine)
                tc = getattr(engine, "_trainable_components", None) or {}
            # [P543 包3] 装配注入（auditory_encoder 等 brain_regions 声明但未进
            # ComponentRegistry 的组件）：补落盘容器，使 P690 分片遍历到。
            try:
                self._p543_assemble_injected_components(engine)
            except Exception as _p543e:
                self._logger.debug("[P543] tick 注入降级: %s", str(_p543e)[:80])
            tc = getattr(engine, "_trainable_components", None) or {}
            # 引擎表实例为准（晚出现/热重建替换兜底实例），刷新 cache
            for _cid in align_targets:
                if _cid in tc and cache.get(_cid) is not tc[_cid]:
                    cache[_cid] = tc[_cid]
        for _cid in align_targets:
            if _cid not in cache:
                # [P543-包4a] 装配前内存判据闸门：实例化之前判断放不放得下
                # site 锚定本行：training_step_mixin.py:572
                # memory_budget_exceeded 必须向外抛，禁止被外层 debug catch 吞掉。
                try:
                    from common.L4_0_engines.training.unified_bridge.memory_budget import (
                        assert_room as _mb_assert_room,
                    )
                    _mb_assert_room(
                        site="training_step_mixin.py:572",
                        component_id=_cid,
                        params=None,
                        trainable=True,
                    )
                except ImportError as _mb_imp_e:
                    self._logger.warning(
                        "[P543-MEMBUDGET] 闸门模块导入失败（放行）: %s", str(_mb_imp_e)[:200])
                inst = self._p879_14_instantiate_from_config(_cid)
                if inst is not None:
                    cache[_cid] = inst
        self._p879_14_align_inst = cache
        return cache
