# -*- coding: utf-8 -*-
"""
双模式切换管理器 — 第三方权重加载 / 从零自训练

[P171] 管理全脑模型的两种运行模式：
- 模式A：第三方权重模式（pretrained）— 加载第三方预训练权重作为冷启动基底
- 模式B：自训练模式（self_trained）— 从零开始训练，自己生产、自己积累权重

功能：
1. 模式切换和状态管理
2. 权重版本跟踪和进化记录
3. 增量学习（在第三方权重基础上继续训练）
4. 权重合并和导出
5. 模式切换时的权重保存和加载
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import torch
import torch.nn as nn
import os
import json
import logging
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelMode(Enum):
    """模型运行模式"""
    PRETRAINED = "pretrained"  # 第三方权重模式
    SELF_TRAINED = "self_trained"  # 自训练模式
    HYBRID = "hybrid"  # 混合模式（第三方基底 + 自训练上层）


@dataclass
class WeightVersion:
    """权重版本信息"""
    version: int
    mode: str  # pretrained / self_trained / hybrid
    created_at: str
    source: str  # 权重来源（第三方模型名 / 自训练步数）
    total_params: int = 0
    trainable_params: int = 0
    frozen_params: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'version': self.version,
            'mode': self.mode,
            'created_at': self.created_at,
            'source': self.source,
            'total_params': self.total_params,
            'trainable_params': self.trainable_params,
            'frozen_params': self.frozen_params,
            'metrics': self.metrics,
            'description': self.description,
        }


@dataclass
class ModeConfig:
    """模式配置"""
    current_mode: ModelMode = ModelMode.SELF_TRAINED
    pretrained_weights_path: Optional[str] = None
    self_trained_weights_path: Optional[str] = None
    freeze_pretrained_layers: bool = True  # 是否冻结第三方基础层
    enable_incremental_learning: bool = True  # 是否启用增量学习
    save_interval: int = 1000  # 保存间隔（步数）
    max_versions: int = 10  # 最大版本数
    weights_dir: str = path_canon.canonicalize("data/weights")
    version_file: str = path_canon.canonicalize("data/weights/version_history.json")


class DualModeManager:
    """双模式切换管理器
    
    管理全脑模型在第三方权重模式和自训练模式之间的切换。
    """
    
    def __init__(
        self,
        config: Optional[ModeConfig] = None,
        device: str = 'cpu',
    ):
        self.config = config or ModeConfig()
        self.device = device
        self.version_history: List[WeightVersion] = []
        self.current_version: Optional[WeightVersion] = None
        
        # 确保目录存在
        os.makedirs(self.config.weights_dir, exist_ok=True)
        
        # 加载版本历史
        self._load_version_history()
    
    def switch_mode(
        self,
        model: nn.Module,
        target_mode: ModelMode,
        pretrained_path: Optional[str] = None,
        verbose: bool = True,
    ) -> Tuple[bool, str]:
        """切换模型运行模式
        
        Args:
            model: 全脑模型
            target_mode: 目标模式
            pretrained_path: 第三方权重路径（切换到pretrained模式时需要）
            verbose: 是否打印详细信息
            
        Returns:
            (success, message)
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"模式切换: {self.config.current_mode.value} → {target_mode.value}")
            print(f"{'='*60}")
        
        try:
            # 保存当前模式的权重
            self._save_current_weights(model)
            
            if target_mode == ModelMode.PRETRAINED:
                success, msg = self._switch_to_pretrained(model, pretrained_path)
            elif target_mode == ModelMode.SELF_TRAINED:
                success, msg = self._switch_to_self_trained(model)
            elif target_mode == ModelMode.HYBRID:
                success, msg = self._switch_to_hybrid(model, pretrained_path)
            else:
                return False, f"Unknown mode: {target_mode}"
            
            if success:
                self.config.current_mode = target_mode
                self._save_version_history()
                if verbose:
                    print(f"✅ 模式切换成功: {target_mode.value}")
                    print(f"   {msg}")
            
            return success, msg
            
        except Exception as e:
            logger.error(f"Failed to switch mode: {e}")
            return False, str(e)
    
    def _switch_to_pretrained(
        self,
        model: nn.Module,
        pretrained_path: Optional[str],
    ) -> Tuple[bool, str]:
        """切换到第三方权重模式"""
        if not pretrained_path and not self.config.pretrained_weights_path:
            return False, "No pretrained weights path provided"
        
        weight_path = pretrained_path or self.config.pretrained_weights_path
        
        if not os.path.exists(weight_path):
            return False, f"Pretrained weights not found: {weight_path}"
        
        # 加载第三方权重
        try:
            state_dict = torch.load(weight_path, map_location=self.device)
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            
            model.load_state_dict(state_dict, strict=False)
            
            # 冻结基础层
            if self.config.freeze_pretrained_layers:
                frozen = self._freeze_pretrained_layers(model)
            else:
                frozen = 0
            
            # 记录版本
            self._record_version(
                model=model,
                mode=ModelMode.PRETRAINED,
                source=os.path.basename(weight_path),
                description=f"Loaded pretrained weights from {weight_path}",
            )
            
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            
            return True, (f"Loaded pretrained weights: {weight_path}\n"
                         f"  Total params: {total:,}\n"
                         f"  Frozen: {frozen:,}\n"
                         f"  Trainable: {trainable:,}")
            
        except Exception as e:
            return False, f"Failed to load pretrained weights: {e}"
    
    def _switch_to_self_trained(
        self,
        model: nn.Module,
    ) -> Tuple[bool, str]:
        """切换到自训练模式"""
        # 检查是否有自训练权重
        if self.config.self_trained_weights_path and os.path.exists(
            self.config.self_trained_weights_path
        ):
            try:
                state_dict = torch.load(
                    self.config.self_trained_weights_path,
                    map_location=self.device,
                )
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                model.load_state_dict(state_dict, strict=False)
                source = f"self_trained_{os.path.basename(self.config.self_trained_weights_path)}"
            except Exception as e:
                logger.warning(f"Failed to load self-trained weights: {e}, using random init")
                source = "random_init"
        else:
            # 重新初始化（从零开始）
            self._reset_model_weights(model)
            source = "random_init"
        
        # 解冻所有参数
        for param in model.parameters():
            param.requires_grad = True
        
        # 记录版本
        self._record_version(
            model=model,
            mode=ModelMode.SELF_TRAINED,
            source=source,
            description="Switched to self-trained mode",
        )
        
        total = sum(p.numel() for p in model.parameters())
        return True, f"Self-trained mode ready ({source}), total params: {total:,}"
    
    def _switch_to_hybrid(
        self,
        model: nn.Module,
        pretrained_path: Optional[str],
    ) -> Tuple[bool, str]:
        """切换到混合模式（第三方基底 + 自训练上层）"""
        # 先加载第三方权重
        success, msg = self._switch_to_pretrained(model, pretrained_path)
        if not success:
            return False, msg
        
        # 确保上层可训练（认知/意识层）
        trainable_keywords = ['cognitive_', 'intent_', 'awareness_', 'loop_', 'adapter_']
        trainable_count = 0
        
        for name, param in model.named_parameters():
            if any(kw in name for kw in trainable_keywords):
                param.requires_grad = True
                trainable_count += param.numel()
        
        # 记录版本
        self._record_version(
            model=model,
            mode=ModelMode.HYBRID,
            source="pretrained_base + trainable_top",
            description=f"Hybrid mode: pretrained base + trainable cognitive layers",
        )
        
        return True, (f"{msg}\n"
                     f"  Hybrid mode: pretrained base frozen, "
                     f"cognitive layers trainable ({trainable_count:,} params)")
    
    def _save_current_weights(self, model: nn.Module):
        """保存当前模式的权重"""
        if self.current_version is None:
            return
        
        mode = self.config.current_mode.value
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{mode}_v{self.current_version.version}_{timestamp}.pt"
        filepath = os.path.join(self.config.weights_dir, filename)
        
        try:
            torch.save({
                'state_dict': model.state_dict(),
                'version': self.current_version.to_dict(),
                'mode': mode,
            }, filepath)
            
            if mode == 'pretrained':
                self.config.pretrained_weights_path = filepath
            elif mode == 'self_trained':
                self.config.self_trained_weights_path = filepath
            
            logger.info(f"Saved current weights: {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save current weights: {e}")
    
    def _reset_model_weights(self, model: nn.Module):
        """重置模型权重（随机初始化）"""
        def init_weights(m):
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        
        model.apply(init_weights)
    
    def _freeze_pretrained_layers(self, model: nn.Module) -> int:
        """冻结第三方基础层，保留认知/意识层可训练"""
        frozen_count = 0
        freeze_keywords = ['layers.', 'embed_tokens.', 'output_norm.', 'patch_embed.',
                          'blocks.', 'audio_encoder.', 'feature_extractor.']
        trainable_keywords = ['cognitive_', 'intent_', 'awareness_', 'loop_',
                            'adapter_', 'mm_proj', 'head']
        
        for name, param in model.named_parameters():
            should_freeze = any(kw in name for kw in freeze_keywords)
            should_train = any(kw in name for kw in trainable_keywords)
            
            if should_freeze and not should_train:
                param.requires_grad = False
                frozen_count += 1
            else:
                param.requires_grad = True
        
        return frozen_count
    
    def _record_version(
        self,
        model: nn.Module,
        mode: ModelMode,
        source: str,
        description: str = "",
    ):
        """记录权重版本"""
        version_num = len(self.version_history) + 1
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total - trainable
        
        version = WeightVersion(
            version=version_num,
            mode=mode.value,
            created_at=datetime.now().isoformat(),
            source=source,
            total_params=total,
            trainable_params=trainable,
            frozen_params=frozen,
            description=description,
        )
        
        self.version_history.append(version)
        self.current_version = version
        
        # 限制版本数
        if len(self.version_history) > self.config.max_versions:
            self.version_history = self.version_history[-self.config.max_versions:]
    
    def _load_version_history(self):
        """加载版本历史"""
        if os.path.exists(self.config.version_file):
            try:
                with open(self.config.version_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.version_history = [
                    WeightVersion(**v) for v in data.get('versions', [])
                ]
                if self.version_history:
                    self.current_version = self.version_history[-1]
            except Exception as e:
                logger.error(f"Failed to load version history: {e}")
    
    def _save_version_history(self):
        """保存版本历史"""
        try:
            data = {
                'versions': [v.to_dict() for v in self.version_history],
                'current_mode': self.config.current_mode.value,
                'updated_at': datetime.now().isoformat(),
            }
            with open(self.config.version_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save version history: {e}")
    
    def get_current_mode(self) -> ModelMode:
        """获取当前模式"""
        return self.config.current_mode
    
    def get_version_history(self) -> List[WeightVersion]:
        """获取版本历史"""
        return self.version_history
    
    def print_status(self):
        """打印当前状态"""
        print(f"\n{'='*60}")
        print(f"双模式管理器状态")
        print(f"{'='*60}")
        print(f"当前模式: {self.config.current_mode.value}")
        print(f"权重目录: {self.config.weights_dir}")
        print(f"版本数: {len(self.version_history)}")
        
        if self.current_version:
            print(f"\n当前版本:")
            print(f"  版本号: {self.current_version.version}")
            print(f"  模式: {self.current_version.mode}")
            print(f"  来源: {self.current_version.source}")
            print(f"  总参数: {self.current_version.total_params:,}")
            print(f"  可训练: {self.current_version.trainable_params:,}")
            print(f"  已冻结: {self.current_version.frozen_params:,}")
            print(f"  创建时间: {self.current_version.created_at}")
        
        if self.version_history:
            print(f"\n版本历史:")
            for v in self.version_history[-5:]:
                print(f"  v{v.version}: {v.mode} - {v.source} - {v.created_at[:19]}")
        
        print(f"{'='*60}\n")

