# -*- coding: utf-8 -*-
"""[P1038/P168] P774 CognitiveMatrixCore 只读解析 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- `_p774_resolve_matrix_core`：按优先级穷尽 live CognitiveMatrixCore 合法落点
  （训练组件表 → _ent_model 多属性 → brain_soul._core canonical 通路 → self._core），
  返回 None 表示不可达，调用方据此降级，不抛异常。

依赖：
- 所有第三方/标准库均方法内局部 import；配置走 config_router，日志沿用 self._logger；
- 纯只读解析对象引用，不持有模型权重、不构成独立训练器/优化器、无独立 backward。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第八片抽取；纯结构搬迁，未改逻辑/签名）。
"""


import logging
_logger = logging.getLogger(__name__)
class MatrixCoreP774Mixin:
    """[P774] live CognitiveMatrixCore 解析器（P145 合规：只读，无新 optimizer/backward）。"""

    def _p774_resolve_matrix_core(self, engine):
        """[P774] 统一解析 live CognitiveMatrixCore 实例（修复 P767/P770/P768 查找缺口）。

        根因（P773 诚实缺口——matrix_compact 生产全程 randn_fallback）：
          P767 I1 块只扫 engine._trainable_components（CognitiveMatrixCore 是脑模型层，
          不是可训练组件→恒 miss）+ self._ent_model 的 4 个属性名
          （cognitive_matrix/matrix_core/brain_matrix/_matrix_core——live core 实际挂
          brain_soul._core，属性名不含 _core→恒 miss）。P767 探针态直接持有 core 实例
          故 real，生产同路径未坐实（探针 vs 生产差异）。post_init_mixin:222 已 canonical
          用 getattr(brain_soul,'_core',None) 取 live core——本解析器对齐该通路。

        按优先级穷尽 live core 合法落点；返回 None=不可达（调用方降级 randn，不炸）。
        P145 合规：只读解析对象引用，mutate 的只是 batch dict，无新 optimizer/backward。
        """
        try:
            # 1. 训练组件表（保留 P767 原查找——core 若未来注册为可训练组件仍命中）
            for _cn, _cc in getattr(engine, '_trainable_components', {}).items():
                if hasattr(_cc, '_get_compact_state'):
                    return _cc
            # 2. _ent_model 持有者（P758 三实体：brain_soul/brain_fluid）；
            #    扩属性名含 _core——brain_soul 把 core 存于 self._core（brain_soul.py:103）
            _em = getattr(self, '_ent_model', None)
            if _em is not None:
                for _attr in ('cognitive_matrix', 'matrix_core', 'brain_matrix',
                              '_matrix_core', '_core'):
                    _cand = getattr(_em, _attr, None)
                    if _cand is not None and hasattr(_cand, '_get_compact_state'):
                        return _cand
            # 3. brain_soul._core（canonical live core 通路，post_init_mixin:222 同款）
            #    [P774] 配置门控 core_resolve_brain_soul=false 可退回 P767 原两跳（零回归 kill switch）
            _bs = None
            try:
                from common.L3_0_base.config.config_router import load_yaml_config as _lc774
                _p774_on = bool(((_lc774("unified_training") or {}).get("p774", {}) or {})
                                .get("core_resolve_brain_soul", True))
            except Exception:
                _p774_on = True
            if _p774_on:
                _resolver = getattr(self, '_resolve_brain_soul', None)
                if callable(_resolver):
                    try:
                        _bs = _resolver()
                    except Exception:
                        _bs = None
                if _bs is None:
                    for _a in ('brain_soul', '_brain_soul'):
                        _bs = getattr(self, _a, None)
                        if _bs is not None:
                            break
            if _bs is not None:
                # brain_soul 自身不产 compact，其 ._core 才是 CognitiveMatrixCore
                _core_obj = getattr(_bs, '_core', None)
                if _core_obj is not None and hasattr(_core_obj, '_get_compact_state'):
                    return _core_obj
                if hasattr(_bs, '_get_compact_state'):
                    return _bs
            # 4. self._core 直挂（系统层直接持有 core 时）
            _c = getattr(self, '_core', None)
            if _c is not None and hasattr(_c, '_get_compact_state'):
                return _c
        except Exception as _e774:
            try:
                self._logger.debug("[P774] matrix core 解析异常(L8): %s", str(_e774)[:80])
            except Exception as e:
                _logger.debug("_p774_resolve_matrix_core 操作失败: %s", e)
        return None
