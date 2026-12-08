# -*- coding: utf-8 -*-
"""CheckpointMixin — 全脑训练 checkpoint 核心保存/加载

从 WholeBrainTrainingEngine 拆分（2026-09-18），并经 P592 / P168 二次拆分
（单文件 <=500 行）后，本文件只保留核心：
- save_checkpoint / load_checkpoint：统一保存/加载全脑训练检查点
- get_weight_namespace / list_saved_components：权重命名空间与组件枚举
- _resolve_checkpoint_path / _get_timestamp：路径与时间戳工具

已拆出的同组 Mixin（主类一并继承，经 MRO 组合）：
- CheckpointQuantCodecMixin（checkpoint_quant_codec_mixin.py）：wnpz int8 量化编解码
- CheckpointPersistMixin（checkpoint_persist_mixin.py）：训练产物落盘 + post_checkpoint 清洗钩子

依赖主类持有：_orchestrator / _global_step / _current_phase /
_current_phase_idx / _phase_losses / optimizer / scheduler /
_merged_optimizer / _merged_scheduler / switch_phase() / _opt_merge_config() /
_ensure_merged_optimizer()，以及 Codec/Persist 两个兄弟 Mixin 的方法。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch import nn

logger = logging.getLogger(__name__)


class CheckpointMixin:
    """全脑训练 checkpoint 核心保存/加载 Mixin

    用法：主类继承本 Mixin（连同 CheckpointQuantCodecMixin / CheckpointPersistMixin），
    即可获得 checkpoint 保存/加载 + 产物落盘能力。
    """

    def save_checkpoint(self, path: Optional[str] = None,
                        include_hilbert: bool = True,
                        include_optimizer: bool = True) -> bool:
        """统一保存全脑训练检查点。

        命名空间规范:
          - model: 主模型参数
          - bridge: 意识桥接参数
          - H: Hilbert意识空间状态
          - ext.{name}: 扩展模块参数（如 ext.hippocampus）
          - optimizer: 优化器状态
          - scheduler: 调度器状态
          - global_step: 当前全局步数
          - phase: 当前训练阶段
          - seed: 随机种子

        Args:
            path: 保存路径，默认使用 unified_training.yaml 配置的路径
            include_hilbert: 是否保存 Hilbert 状态
            include_optimizer: 是否保存优化器状态

        Returns:
            bool: 保存成功返回 True
        """
        bt = self._orchestrator
        if bt is None:
            logger.warning("无法保存: 无 orchestrator")
            return False

        if path is None:
            path = self._resolve_checkpoint_path()
        if path is None:
            logger.warning("无法保存: 未指定路径且无默认配置")
            return False

        os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            "version": "wb_ccm_v1",
            "global_step": self._global_step,
            "phase": self._current_phase,
            "phase_idx": self._current_phase_idx,
            "seed": getattr(bt.replay, '_seed', 9999) if hasattr(bt, 'replay') else 9999,
            "timestamp": self._get_timestamp(),
        }

        # 保存主模型
        if hasattr(bt, 'model') and bt.model is not None:
            checkpoint["model"] = bt.model.state_dict()

        # 保存意识桥接
        if hasattr(bt, 'bridge') and bt.bridge is not None:
            checkpoint["bridge"] = bt.bridge.state_dict()

        # 保存 Hilbert 状态
        if include_hilbert and hasattr(bt, 'H') and bt.H is not None:
            checkpoint["H"] = {
                "_state_vec": getattr(bt.H, '_state_vec', None),
                "_density_mat": getattr(bt.H, '_density_mat', None),
                "_hamiltonian": getattr(bt.H, '_hamiltonian', None),
                "_basis": getattr(bt.H, '_basis', None),
                "_inv_basis": getattr(bt.H, '_inv_basis', None),
                "_next_auto_idx": getattr(bt.H, '_next_auto_idx', None),
                "dim": getattr(bt.H, 'dim', 64),
                "n_concepts": getattr(bt, 'n_concepts', 0),
            }

        # 保存扩展模块
        ext = getattr(bt, "_extension_modules", {})
        if isinstance(ext, dict):
            ext_states = {}
            for name, mod in ext.items():
                if mod is not None and isinstance(mod, nn.Module):
                    ext_states[name] = mod.state_dict()
            if ext_states:
                checkpoint["ext"] = ext_states

        # [P375] 保存所有可训练组件（统一计算图组件）
        trainable_comps = getattr(self, '_trainable_components', {})
        if isinstance(trainable_comps, dict) and trainable_comps:
            comp_states = {}
            for name, comp in trainable_comps.items():
                if comp is not None and hasattr(comp, 'state_dict'):
                    try:
                        comp_states[name] = comp.state_dict()
                    except Exception as e:
                        logger.warning("save_checkpoint 操作失败: %s", e)
            if comp_states:
                checkpoint["trainable_components"] = comp_states
                logger.info("[P375] checkpoint 保存了 %d 个可训练组件", len(comp_states))

        # 保存优化器和调度器
        if include_optimizer:
            if self.optimizer is not None:
                checkpoint["optimizer"] = self.optimizer.state_dict()
            if self.scheduler is not None:
                checkpoint["scheduler"] = self.scheduler.state_dict()
            # [2026-09-13 三优化器并图] 合并优化器 + 绑定调度器状态（按 persist_state，
            # 默认 true）。未开启并图时 _merged_optimizer 为 None → 不写入（零回归）。
            try:
                if (self._merged_optimizer is not None
                        and bool(self._opt_merge_config().get("persist_state", True))):
                    checkpoint["merged_optimizer"] = self._merged_optimizer.state_dict()
                    if self._merged_scheduler is not None:
                        checkpoint["merged_scheduler"] = self._merged_scheduler.state_dict()
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("合并优化器状态保存跳过(L8): %s", e)

        # 保存相位损失记录
        checkpoint["phase_losses"] = self._phase_losses

        try:
            compress = getattr(self, "_checkpoint_compress", True)
            if compress:
                saved_path = self._save_checkpoint_wnpz(checkpoint, path)
                logger.info("检查点保存成功(wnpz压缩): %s", saved_path)
                print(f"  ✅ 检查点保存成功(wnpz): {saved_path}")
            else:
                torch.save(checkpoint, path)
                logger.info("检查点保存成功: %s", path)
                print(f"  ✅ 检查点保存成功: {path}")
            return True
        except Exception as e:
            logger.error("检查点保存失败: %s", e)
            print(f"  ⚠ 检查点保存失败: {e}")
            return False

    def load_checkpoint(self, path: Optional[str] = None,
                        include_hilbert: bool = True,
                        include_optimizer: bool = True) -> bool:
        """统一加载全脑训练检查点。

        Args:
            path: 加载路径，默认使用 unified_training.yaml 配置的路径
            include_hilbert: 是否恢复 Hilbert 状态
            include_optimizer: 是否恢复优化器状态

        Returns:
            bool: 加载成功返回 True
        """
        bt = self._orchestrator
        if bt is None:
            logger.warning("无法加载: 无 orchestrator")
            return False

        if path is None:
            path = self._resolve_checkpoint_path()
        load_path = self._checkpoint_load_path(path)
        if not os.path.exists(load_path):
            logger.warning("无法加载: 路径不存在: %s", load_path)
            return False

        try:
            if load_path.endswith(".wnpz"):
                checkpoint = self._load_checkpoint_wnpz(load_path)
            else:
                checkpoint = torch.load(load_path, map_location='cpu', weights_only=False)
        except Exception as e:
            logger.error("检查点加载失败: %s", e)
            return False

        # 恢复全局步数和阶段
        if "global_step" in checkpoint:
            self._global_step = int(checkpoint["global_step"])
        if "phase" in checkpoint:
            self._current_phase = checkpoint["phase"]
            self.switch_phase(self._current_phase)
        if "phase_idx" in checkpoint:
            self._current_phase_idx = int(checkpoint["phase_idx"])

        # 恢复主模型
        if "model" in checkpoint and hasattr(bt, 'model') and bt.model is not None:
            bt.model.load_state_dict(checkpoint["model"], strict=False)
            logger.info("主模型权重恢复成功")

        # 恢复意识桥接
        if "bridge" in checkpoint and hasattr(bt, 'bridge') and bt.bridge is not None:
            bt.bridge.load_state_dict(checkpoint["bridge"], strict=False)
            logger.info("意识桥接权重恢复成功")

        # 恢复 Hilbert 状态
        if include_hilbert and "H" in checkpoint and hasattr(bt, 'H') and bt.H is not None:
            hd = checkpoint["H"]
            h = bt.H
            for key in ['_state_vec', '_density_mat', '_basis', '_inv_basis']:
                val = hd.get(key)
                if val is not None:
                    try:
                        setattr(h, key, val)
                    except AttributeError as e:
                        logger.debug("load_checkpoint 操作失败: %s", e)
            if isinstance(hd.get('_next_auto_idx'), int):
                try:
                    setattr(h, '_next_auto_idx', hd['_next_auto_idx'])
                except AttributeError as e:
                    logger.debug("load_checkpoint 操作失败: %s", e)
            logger.info("Hilbert 状态恢复成功")

        # 恢复扩展模块
        if "ext" in checkpoint:
            ext = getattr(bt, "_extension_modules", {})
            restored_count = 0
            for name, state_dict in checkpoint["ext"].items():
                if name in ext and ext[name] is not None:
                    try:
                        ext[name].load_state_dict(state_dict, strict=False)
                        restored_count += 1
                    except Exception as e:
                        logger.warning("load_checkpoint 操作失败: %s", e)
            logger.info("扩展模块权重恢复成功: %d/%d", restored_count, len(checkpoint["ext"]))

        # [P375] 恢复所有可训练组件（统一计算图组件）
        if "trainable_components" in checkpoint:
            trainable_comps = getattr(self, '_trainable_components', {})
            restored = 0
            for name, state_dict in checkpoint["trainable_components"].items():
                if name in trainable_comps and trainable_comps[name] is not None:
                    try:
                        trainable_comps[name].load_state_dict(state_dict, strict=False)
                        restored += 1
                    except Exception as e:
                        logger.debug("[P375] 组件 %s 恢复失败: %s", name, e)
            logger.info("[P375] 可训练组件权重恢复成功: %d/%d", restored, len(checkpoint["trainable_components"]))

        # 恢复优化器和调度器
        if include_optimizer:
            if "optimizer" in checkpoint and self.optimizer is not None:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                    logger.info("优化器状态恢复成功")
                except Exception as e:
                    logger.warning("优化器状态恢复失败: %s", e)
            if "scheduler" in checkpoint and self.scheduler is not None:
                try:
                    self.scheduler.load_state_dict(checkpoint["scheduler"])
                    logger.info("调度器状态恢复成功")
                except Exception as e:
                    logger.warning("调度器状态恢复失败: %s", e)
            # [2026-09-13 三优化器并图] 恢复合并优化器 + 调度器（仅当 checkpoint 含该键，
            # 即保存时并图已开启）。先懒确保合并优化器构建，再载入状态。L8 不阻塞。
            if "merged_optimizer" in checkpoint:
                try:
                    if self._merged_optimizer is None:
                        self._ensure_merged_optimizer()
                    if self._merged_optimizer is not None:
                        self._merged_optimizer.load_state_dict(
                            checkpoint["merged_optimizer"])
                        logger.info("合并优化器状态恢复成功")
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("合并优化器状态恢复失败: %s", e)
            if "merged_scheduler" in checkpoint:
                try:
                    if self._merged_scheduler is None:
                        self._ensure_merged_optimizer()
                    if self._merged_scheduler is not None:
                        self._merged_scheduler.load_state_dict(
                            checkpoint["merged_scheduler"])
                        logger.info("合并调度器状态恢复成功")
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("合并调度器状态恢复失败: %s", e)

        # 恢复相位损失记录
        if "phase_losses" in checkpoint:
            self._phase_losses = checkpoint["phase_losses"]

        logger.info("检查点加载完成: %s", path)
        print(f"  ✅ 检查点加载成功: {path}")
        return True

    # ── 权重命名空间与路径工具 ──

    def get_weight_namespace(self, name: str) -> str:
        """获取统一的权重命名空间。

        命名空间映射:
          - model → model
          - bridge → bridge
          - H → H
          - 扩展模块 → ext.{name}

        Args:
            name: 组件名称

        Returns:
            str: 标准化的命名空间路径
        """
        reserved = {"model", "bridge", "H", "optimizer", "scheduler"}
        if name in reserved:
            return name
        return f"ext.{name}"

    def list_saved_components(self, path: Optional[str] = None) -> List[str]:
        """列出检查点中保存的所有组件名称。"""
        if path is None:
            path = self._resolve_checkpoint_path()
        if path is None or not os.path.exists(path):
            return []

        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        except Exception:
            return []

        components = []
        if "model" in checkpoint:
            components.append("model")
        if "bridge" in checkpoint:
            components.append("bridge")
        if "H" in checkpoint:
            components.append("H")
        if "ext" in checkpoint and isinstance(checkpoint["ext"], dict):
            components.extend([f"ext.{name}" for name in checkpoint["ext"].keys()])
        return components

    def _resolve_checkpoint_path(self) -> Optional[str]:
        """从配置中解析检查点路径。"""
        cfg = self._load_yaml_config()
        if cfg is None:
            return None

        save_cfg = cfg.get("checkpoint", {})
        path = save_cfg.get("path")
        if path:
            return path

        default_dir = save_cfg.get("directory", "data/checkpoints")
        default_name = save_cfg.get("filename", "wb_ccm_checkpoint.pt")
        if not os.path.isabs(default_dir):
            default_dir = str(getattr(self, "_PROJECT_ROOT", ".") / default_dir)
        return os.path.join(default_dir, default_name)

    @staticmethod
    def _get_timestamp() -> str:
        from datetime import datetime
        return datetime.now().isoformat()
