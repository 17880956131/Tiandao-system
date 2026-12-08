# -*- coding: utf-8 -*-
"""
SelfEvolvingOrchestrator 检查点模块 — save_checkpoint + _replay_weights_from_log
从 self_evolving_orchestrator_trainer.py 拆分。
"""
import os, time, json
import torch
import logging

_logger = logging.getLogger(__name__)
"""
天道自演化架构 — 训练逻辑
SelfEvolvingOrchestratorTrainerMixin: train_step, save_checkpoint, _replay_weights_from_log
"""
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import TrainingLogReplay

_logger = logging.getLogger("SelfEvolving")

from common.L3_0_base import BaseModule


class SelfEvolvingOrchestratorCheckpointMixin(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。SelfEvolvingOrchestratorCheckpointMixin是自进化编排器Checkpoint Mixin，负责完整系统检查点保存+四分离规范权重存储。)"""

    def save_checkpoint(self, path: str = None) -> bool:
        """[v4.2 重新设计] 保存完整系统 checkpoint

        [P1-2 改造] 通过 Bridge 获取模型规格用于日志记录，
        检查点保存逻辑保持不变（需直接访问 _trainable_parts）。

        同时将各组件权重按四分离规范保存到 data/weights/separated/
        """
        checkpoint_path = Path(path) if path else self.replay.data_dir / "tiandao_main.pt"
        try:
            # [P1-2] 通过 Bridge 获取模型规格（用于日志）
            _bridge = None
            try:
                from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge
                _bridge = get_model_system_bridge()
                if _bridge.is_ready:
                    spec = _bridge.get_model_spec()
                    _logger.debug("[checkpoint] Bridge 模型规格: %s 组件, %s 参数",
                                spec.get('component_count', '?'),
                                spec.get('trainable_params', '?'))
            except Exception as e:
                # P543-包4b: 原裸吞 pass —— Bridge 规格读取失败仅影响日志显示，
                # 不影响 checkpoint 本身。warning 记录原因。
                _logger.warning(
                    "[P543] Bridge 规格读取失败 degraded=bridge_spec_unavailable impact=checkpoint_log_missing err=%s",
                    str(e)[:160])

            checkpoint = {
                'step': self.replay.current_step,
                'seed': self.replay._seed,
                'timestamp': datetime.now().isoformat(),
                'loss_history': self.replay._recent_losses[-100:] if hasattr(self.replay, '_recent_losses') else [],
                'modules': {},
                'hilbert_state': None,
            }

            fsm = None
            try:
                from common.L4_1_models.matrix.four_separation_manager import get_four_separation_manager
                fsm = get_four_separation_manager()
            except Exception as e:
                _logger.warning("save_checkpoint 操作失败: %s", e)

            for name, obj in getattr(self, '_trainable_parts', []):
                try:
                    if isinstance(obj, torch.nn.Module):
                        sd = obj.state_dict()
                        checkpoint['modules'][name] = sd

                        if fsm is not None:
                            fsm.save_component_weights(
                                name, obj,
                                metadata={
                                    'step': self.replay.current_step,
                                    'timestamp': checkpoint['timestamp'],
                                    'source': 'checkpoint_sync',
                                    'param_count': sum(p.numel() for p in obj.parameters())
                                }
                            )
                except Exception as e:
                    # P543-包4b: 原裸吞 pass —— 该模块权重不进 checkpoint，重启后回到初始权重。
                    _logger.warning(
                        "[P543] checkpoint 模块 state_dict/四分离保存失败，该模块权重将不落盘: name=%s err=%s",
                        name, str(e)[:120],
                    )

            if getattr(self, 'optimizer', None) is not None:
                checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()

            if getattr(self, 'scheduler', None) is not None:
                try:
                    checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
                except Exception as e:
                    # P543-包4b: 原裸吞 pass —— 调度器状态不落盘，重启后从初始 lr 重新开始。
                    _logger.warning(
                        "[P543] checkpoint scheduler state_dict 失败，调度器状态将不落盘: err=%s",
                        str(e)[:120],
                    )

            if getattr(self, 'H', None) is not None:
                H = self.H
                try:
                    checkpoint['hilbert_state'] = {
                        'dim': getattr(H, 'dim', 64),
                        '_state_vec': getattr(H, '_state_vec', None),
                        '_density_mat': getattr(H, '_density_mat', None),
                        '_hamiltonian': getattr(H, '_hamiltonian', None),
                        '_basis': getattr(H, '_basis', {}),
                        '_inv_basis': getattr(H, '_inv_basis', {}),
                        '_next_auto_idx': getattr(H, '_next_auto_idx', 0),
                    }
                except Exception as e:
                    _logger.warning("save_checkpoint 操作失败: %s", e)

            torch.save(checkpoint, checkpoint_path)
            print(f"  💾 Checkpoint 已保存: step={self.replay.current_step}, "
                  f"{len(checkpoint['modules'])} 个模块, {checkpoint_path.name}")
            return True
        except Exception as e:
            # P543-包4b: 原 print —— 升级为 logger.warning 让运维日志可见，同时保留 return False。
            _logger.warning(
                "[P543] Checkpoint 保存失败: step=%s path=%s err=%s",
                self.replay.current_step, checkpoint_path, str(e)[:200],
            )
            return False

    def _replay_weights_from_log(self) -> bool:
        """[v4.2 新增] 从训练日志重放恢复权重

        [P1-2 改造] 优先通过 ModelSystemBridge 访问模型，
        回退到直接访问以保持兼容性。
        """
        if not self.replay.log or len(self.replay.log) == 0:
            return False

        print(f"  🔄 开始重放 {len(self.replay.log)} 步训练...")

        seed = self.replay.get_seed()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # [P1-2] 优先通过 Bridge 获取模型引用
        _bridge = None
        try:
            from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge
            _bridge = get_model_system_bridge()
            if _bridge.is_ready:
                # Bridge 已绑定，通过 Bridge 接口获取模型规格
                spec = _bridge.get_model_spec()
                print(f"  📋 通过 Bridge 获取模型规格: {spec.get('component_count', '?')} 组件, "
                      f"{spec.get('trainable_params', '?')} 参数")
        except Exception as e:
            _logger.warning("_replay_weights_from_log 操作失败: %s", e)

        # 获取模型（兼容模式：Bridge 未绑定时直接访问）
        model = self.model

        optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)

        for i, entry in enumerate(self.replay.log):
            torch.manual_seed(seed + entry.step)
            x = torch.randint(0, min(model.vocab_size, 500), (1, 32))
            target = x.clone()

            logits, hidden = model.lm_forward(x, return_hidden=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if (i + 1) % 100 == 0:
                print(f"    重放进度: {i+1}/{len(self.replay.log)} 步")

        print(f"  ✅ 重放完成, 权重已恢复到 step={len(self.replay.log)}")

        # [P1-2] 优先通过 Bridge 保存检查点
        if _bridge is not None and _bridge.is_ready:
            _bridge.save_checkpoint()
        else:
            self.save_checkpoint()
        return True


__all__ = [
]