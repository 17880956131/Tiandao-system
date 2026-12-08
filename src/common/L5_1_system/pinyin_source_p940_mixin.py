"""[P1038 阶段化重构 第六片] P940 拼音源主链注入 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P940 拼音注入子段（原 L287-309）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p940_inject_pinyin(batch, batch_size) -> None
- batch["text"] 原始中文字符串 → pinyin_multihot() 现算多热特征；
- 配置关/无有效文本/异常 → 零注入静默降级；
- 就地写 batch["multi_source_inputs"]["pinyin"]；无跨步 self 状态。

创建时间：2026-11-19
依赖：config_router.load_yaml_config、torch、numpy、
      orchestrator.pinyin_multihot / PINYIN_DIM
"""


import logging
_logger = logging.getLogger(__name__)
class PinyinSourceP940Mixin:
    """P940 拼音多热特征注入多源输入；只读消费 batch 与配置，无独立
    optimizer/backward（P145 合规）。"""

    def _p940_inject_pinyin(self, batch, batch_size):
        """拼音源主链注入：batch["text"] → multi_source_inputs["pinyin"]；异常静默降级。"""
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config as _lcfg940)
            _py_cfg = (_lcfg940(
                "unified_training", required=False) or {}).get(
                    "pinyin_source", {})
            if bool(_py_cfg.get("enabled", True)):
                _raw = batch.get("text")
                # [P947] 注入点恢复纯消费：text 由 buffer 链物理写入（单一真源）；
                #   无 text 键 → 不激活（诚实断链，撤除 P945/P946 注入点兜底读盘）。
                if isinstance(_raw, str) and _raw.strip():
                    import torch as _t940
                    import numpy as _np940
                    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                        pinyin_multihot as _pm940, PINYIN_DIM as _pd940)
                    _v = _pm940(_raw)  # (62,)
                    _py_feats = _t940.tensor(
                        _np940.stack([_v] * batch_size),
                        dtype=_t940.float32)
                    _ms = batch.setdefault("multi_source_inputs", {})
                    if not isinstance(_ms, dict):
                        _ms = {}
                        batch["multi_source_inputs"] = _ms
                    _ms["pinyin"] = _py_feats
        except Exception as e:
            _logger.debug("_p940_inject_pinyin 操作失败: %s", e)
