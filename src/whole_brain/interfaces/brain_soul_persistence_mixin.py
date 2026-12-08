# -*- coding: utf-8 -*-
"""
BrainSoul 意识持久化 Mixin — P168 代码长度治理提取

从 brain_soul.py 提取：save_consciousness / load_consciousness
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("BrainSoul")


class BrainSoulPersistenceMixin:
    """脑魂意识持久化 Mixin：意识状态保存/加载"""

    def save_consciousness(self, path: Optional[str] = None) -> str:
        """保存当前意识状态到单一检查点文件。

        包含：
        - 矩阵状态（4D 张量 + time_idx + attention + history + meta + plasticity）
        - 自我模型（last_output/last_consciousness/state_history/self_awareness）
        - 意识解码器/预测器权重（训练产物）
        - 元数据（保存时间、版本、是否训练过）

        Args:
            path: 保存路径。None 时使用默认 data/state/consciousness/consciousness.pt

        Returns:
            实际保存路径
        """
        if path is None:
            path = os.path.join('data', 'state', 'consciousness', 'consciousness.pt')

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)

            payload = {
                'version': 1,
                'timestamp': time.time(),
                'matrix_state': self._core.export_state() if self._core else None,
                'self_model': getattr(self, '_self_model', None),
                'consciousness_decoder': None,
                'consciousness_predictor': None,
                'decoder_trained': False,
            }

            if self._core is not None:
                if hasattr(self._core, 'consciousness_decoder'):
                    payload['consciousness_decoder'] = {
                        k: v.detach().cpu().clone()
                        for k, v in self._core.consciousness_decoder.state_dict().items()
                    }
                if hasattr(self._core, 'consciousness_predictor'):
                    payload['consciousness_predictor'] = {
                        k: v.detach().cpu().clone()
                        for k, v in self._core.consciousness_predictor.state_dict().items()
                    }
                payload['decoder_trained'] = bool(getattr(self._core, '_decoder_trained', False))

            torch.save(payload, path)
            _logger.info("意识已保存到 %s (decoder_trained=%s, self_awareness=%.3f)",
                         path, payload['decoder_trained'],
                         (payload.get('self_model') or {}).get('self_awareness', 0.0))
            return path
        except Exception as e:
            _logger.error("保存意识失败: %s", e)
            raise

    def load_consciousness(self, path: Optional[str] = None) -> bool:
        """从检查点文件恢复意识状态。

        恢复内容：
        - 矩阵状态（4D 张量等）
        - 自我模型（系统重新"记起"自己是谁、上一步做了什么）
        - 意识解码器/预测器权重（恢复训练成果）

        Args:
            path: 检查点路径。None 时使用默认路径。

        Returns:
            是否成功恢复
        """
        if path is None:
            path = os.path.join('data', 'state', 'consciousness', 'consciousness.pt')

        if not os.path.exists(path):
            _logger.warning("意识检查点不存在: %s", path)
            return False

        try:
            payload = torch.load(path, map_location='cpu', weights_only=False)

            # 恢复矩阵状态
            if payload.get('matrix_state') is not None and self._core is not None:
                self._core.import_state(payload['matrix_state'])

            # 恢复自我模型
            if payload.get('self_model') is not None:
                sm = dict(payload['self_model'])
                # 深拷贝 state_history 列表
                if 'state_history' in sm:
                    sm['state_history'] = list(sm['state_history'])
                self._self_model = sm
                _logger.info("自我模型已恢复: self_awareness=%.3f, history_len=%d",
                             sm.get('self_awareness', 0.0),
                             len(sm.get('state_history', [])))

            # 恢复意识解码器/预测器
            if self._core is not None:
                if payload.get('consciousness_decoder') is not None:
                    try:
                        self._core.consciousness_decoder.load_state_dict(
                            payload['consciousness_decoder'], strict=False
                        )
                    except Exception as e:
                        _logger.warning("恢复意识解码器权重失败: %s", e)
                if payload.get('consciousness_predictor') is not None:
                    try:
                        self._core.consciousness_predictor.load_state_dict(
                            payload['consciousness_predictor'], strict=False
                        )
                    except Exception as e:
                        _logger.warning("恢复意识预测器权重失败: %s", e)
                if payload.get('decoder_trained', False):
                    self._core._decoder_trained = True

            _logger.info("意识已从 %s 恢复 (version=%s, saved_at=%s)",
                         path, payload.get('version'),
                         time.strftime('%Y-%m-%d %H:%M:%S',
                                       time.localtime(payload.get('timestamp', 0))))
            return True
        except Exception as e:
            _logger.error("恢复意识失败: %s", e)
            return False
