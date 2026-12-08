"""
[P344] 语言区域训练策略Mixin

把training_engine.py里的语言区域训练方法拆出来，
变成独立的可插拔策略。
"""

import logging
from typing import Dict, Any, Optional

import torch

_logger = logging.getLogger(__name__)


class LanguageRegionStrategyMixin:
    """[P344] 语言区域训练策略Mixin

    提供功能：
    - train_language_region_step(): 语言区域真实语料训练步
    """

    def train_language_region_step(self, global_step: int) -> Optional[Dict[str, Any]]:
        """[P237] 语言区域真实语料训练步（配置驱动数据源，替代验证脚本硬编码）

        数据链路（配置驱动）：
            RealtimeTrainingData（语料源声明于 configs/services/training/realtime_training_data.yaml）
            → scope='language' 单句 / corpus_batch_multi(bs) 多句（bs 来自
              unified_training.yaml whole_brain_chain.language_batch_size，默认 1）
            → 标准 tokenizer（P226 QwenBPE）→ {"input_ids": [B,T]}（pad=0）
            → train_component_step('language_region')（P145 统一入口）

        L8：组件未注册 / 无语料 / tokenizer 缺失 / 异常 → None（不阻塞主循环）。
        """
        name = "language_region"
        try:
            self._register_trainable_components()  # 组件可能晚于引擎初始化注册（P235）
        except Exception as e:
            _logger.debug("train_language_region_step 操作失败: %s", e)
        comp = self._trainable_components.get(name)
        if comp is None:
            return None
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData,
            )
            rtd = RealtimeTrainingData.get_instance()
            tok = getattr(self, "_standard_language_tokenizer", None)
            if tok is None:
                return None
            wbc = self._wbc_config() or {}
            bs = max(1, int(wbc.get("language_batch_size", 1)))
            max_len = max(8, int(wbc.get("language_max_seq_len", 64)))
            if bs > 1:
                cb = rtd.corpus_batch_multi(bs)
                texts = list((cb or {}).get("texts") or [])
            else:
                cb = rtd.next_batch_for_scope("language")
                t = (cb or {}).get("text") or ""
                texts = [t] if t else []
            if not texts:
                return None
            seqs = [tok.encode(x)[:max_len] for x in texts if x]
            if not seqs:
                return None
            t_len = max(len(s) for s in seqs) or 1
            ids = torch.zeros((len(seqs), t_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            batch: Dict[str, Any] = {"input_ids": ids}
            if len(seqs) > 1:
                batch["pad_token_id"] = 0  # P48-R15：多句 batch pad 屏蔽
            return self.train_component_step(name, batch, global_step)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[P237] 语言区域训练步降级: %s", e)
            return None
