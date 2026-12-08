# -*- coding: utf-8 -*-
"""StateUtilsMixin — 状态导出/导入/几何转换

从 CognitiveMatrixCore 拆分（2026-09-18），负责：
- export_state / import_state：状态序列化与反序列化
- _adapt_state_shape：旧存档形状自适应对齐
- save_state / load_state：磁盘持久化
- to_geometry：几何可视化数据导出
- get_spec：模型规格导出

依赖主类持有：state / plasticity / _state_param / _separation_manager /
time_steps / entity_dim / relation_dim / state_dim / list_components()
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import torch

logger = logging.getLogger("CognitiveMatrixCore.StateUtils")


class StateUtilsMixin:
    """状态工具 Mixin

    用法：主类继承本 Mixin，即可获得状态导出/导入/几何转换能力。
    依赖主类持有 state / plasticity / _state_param 等实例属性。
    """

    def export_state(self) -> Dict[str, Any]:
        s = self.state
        return {
            'tensor_shape': s.tensor.shape,
            'tensor': s.tensor.detach().cpu().numpy().copy(),
            'time_idx': s.time_idx,
            'attention_weights': s.attention_weights.detach().cpu().numpy().copy() if s.attention_weights is not None else None,
            'history': [h.copy() if isinstance(h, dict) else h for h in s.history],
            'meta': s.meta.copy(),
            'plasticity': {k: float(v.item()) for k, v in self.plasticity.items()},
        }

    def import_state(self, state_dict: Dict[str, Any]) -> None:
        s = self.state
        if isinstance(state_dict['tensor'], np.ndarray):
            state_dict['tensor'] = torch.from_numpy(state_dict['tensor'])
        with torch.no_grad():
            _t = state_dict['tensor'].to(torch.float32)
            # [P287] 形状自适应：旧存档(如 10,64,32,128)与当前(T,E,R,S)
            # 不符时按当前维度重建（截断/填充），避免 copy_ 形状不匹配崩溃。
            if tuple(_t.shape) != tuple(self._state_param.shape):
                logger.warning('状态存档形状 %s 与当前 %s 不符，自适应对齐',
                               tuple(_t.shape), tuple(self._state_param.shape))
                _t = self._adapt_state_shape(_t)
            s.tensor.copy_(_t)
        s.time_idx = state_dict.get('time_idx', 0)
        s.attention_weights = state_dict.get('attention_weights')
        _h = state_dict.get('history', [])
        s.history = list(_h) if not isinstance(_h, list) else _h
        _mt = state_dict.get('meta', {})
        s.meta = dict(_mt) if not isinstance(_mt, dict) else _mt
        if 'plasticity' in state_dict:
            for k, v in state_dict['plasticity'].items():
                if k in self.plasticity:
                    with torch.no_grad():
                        self.plasticity[k].copy_(torch.tensor(v, dtype=torch.float32))

    def _adapt_state_shape(self, src: torch.Tensor) -> torch.Tensor:
        """按当前 _state_param 形状自适应旧存档状态（截断或填充，逐维对齐）"""
        target = tuple(self._state_param.shape)
        for i, (ts, ss) in enumerate(zip(target, tuple(src.shape))):
            if ss > ts:
                src = torch.narrow(src, i, 0, ts)
        for i, (ts, ss) in enumerate(zip(target, tuple(src.shape))):
            if ss < ts:
                # F.pad 的 pad 序列从最后一维开始 (L,R) 逐维向前：
                # dim0 对应索引 2*(n-1), 2*(n-1)+1（尾填充用 +1 项）
                pad = [0] * (2 * len(target))
                pad[2 * (len(target) - 1 - i) + 1] = ts - ss
                src = torch.nn.functional.pad(src, tuple(pad))
        return src.clone()

    def save_state(self) -> bool:
        if self._separation_manager is not None:
            return self._separation_manager.save_matrix_state(self)

        try:
            import os
            state_dir = os.path.join('data', 'state', 'matrix')
            os.makedirs(state_dir, exist_ok=True)
            state_path = os.path.join(state_dir, 'matrix_state.npz')
            state_dict = self.export_state()
            np.savez_compressed(state_path, **state_dict)
            logger.info("矩阵状态已保存")
            return True
        except Exception as e:
            logger.error("矩阵状态保存失败: %s", e)
            return False

    def to_geometry(self) -> Dict[str, Any]:
        s = self.state
        tensor = s.tensor.detach()

        mean_over_time = torch.mean(tensor, dim=0)
        std_over_time = torch.std(tensor, dim=0)
        max_over_time = torch.max(tensor, dim=0).values
        min_over_time = torch.min(tensor, dim=0).values

        entity_activations = torch.mean(tensor, dim=(2, 3)).cpu().numpy()
        relation_activations = torch.mean(tensor, dim=(1, 3)).cpu().numpy()
        state_activations = torch.mean(tensor, dim=(1, 2)).cpu().numpy()

        temporal_pattern = torch.mean(torch.abs(torch.diff(tensor, dim=0)), dim=(1, 2, 3)).cpu().numpy()

        geometry_data = {
            "tensor_shape": list(tensor.shape),
            "statistics": {
                "mean": float(torch.mean(tensor).item()),
                "std": float(torch.std(tensor).item()),
                "min": float(torch.min(tensor).item()),
                "max": float(torch.max(tensor).item()),
                "norm": float(torch.norm(tensor).item()),
            },
            "activations": {
                "entity": entity_activations.tolist(),
                "relation": relation_activations.tolist(),
                "state": state_activations.tolist(),
            },
            "temporal": {
                "pattern": temporal_pattern.tolist(),
                "current_time_idx": s.time_idx,
                "total_time_steps": self.time_steps,
            },
            "meta": s.meta,
            "plasticity": {k: float(v.item()) for k, v in self.plasticity.items()},
        }
        return geometry_data

    def load_state(self) -> bool:
        if self._separation_manager is not None:
            return self._separation_manager.load_matrix_state(self)

        import os
        state_path = os.path.join('data', 'state', 'matrix', 'matrix_state.npz')
        if not os.path.exists(state_path):
            return False
        try:
            data = np.load(state_path, allow_pickle=True)
            state_dict = {}
            for key in data.keys():
                val = data[key]
                if hasattr(val, 'shape') and val.shape == ():
                    val = val.item()
                elif isinstance(val, np.ndarray) and val.dtype == object:
                    val = val.tolist()
                state_dict[key] = val
            self.import_state(state_dict)
            logger.info("矩阵状态已加载")
            return True
        except Exception as e:
            logger.error("矩阵状态加载失败: %s", e)
            return False

    def get_spec(self) -> Dict[str, Any]:
        return {
            'shape': {
                'time_steps': self.time_steps,
                'entity_dim': self.entity_dim,
                'relation_dim': self.relation_dim,
                'state_dim': self.state_dim,
            },
            'total_elements': self.time_steps * self.entity_dim * self.relation_dim * self.state_dim,
            'components': self.list_components(),
            'plasticity': {k: float(v.item()) for k, v in self.plasticity.items()},
            'state_meta': self.state.meta.copy(),
        }
