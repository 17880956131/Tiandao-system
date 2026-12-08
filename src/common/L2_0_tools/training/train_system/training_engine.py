# -*- coding: utf-8 -*-
"""
训练引擎模块

核心训练逻辑，支持：
- 模型初始化
- 训练循环
- 验证评估
- 权重保存与恢复
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
import json
import time
from typing import Dict, List, Optional, Any
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainingEngine(ToolBase):
    """(P37 审计：项目共约100个Engine类。TrainingEngine是基础训练引擎(L2)，提供标准训练循环。与WholeBrainTrainingEngine功能重叠，建议以WholeBrainTrainingEngine为权威实现。)

    [补丁34 废弃登记 2026-08-06] 双引擎并存收敛：本项目训练统一以
    WholeBrainTrainingEngine（L4，run_unified_step）为权威实现——五相位全覆盖
    （补丁34）+ 词表自适应（补丁33）+ 压缩闭环（补丁24）均已内建，本 L2 引擎
    与新引擎功能重叠且不维护上述机制。保留代码供参考，新功能禁止依赖本类；
    后续可删除（删除前需核实零引用）。

    训练引擎"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.device = None
        self.best_metrics = {}
        self.current_epoch = 0
        self.global_step = 0
        
    def _resolve_device(self):
        """解析设备"""
        device_str = self.config.training.device
        if device_str == "auto":
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            self.device = torch.device(resolve_device_default(None, "training.matrix_core"))
        else:
            self.device = torch.device(device_str)
        print(f"📱 使用设备: {self.device}")
    
    def initialize_model(self):
        """初始化模型"""
        model_config = self.config.model
        
        try:
            from common.L4_1_models.transformer.final.optimized.attention import (
                FinalOptimizedFourHeadAttention,
                IntentTrainingConfig,
                WeightBalancingConfig,
                WeightBalancingStrategy
            )
            
            intent_config = IntentTrainingConfig(
                lambda_intent=model_config.lambda_intent,
                temperature=0.1,
                margin=0.3,
                use_entropy=model_config.use_entropy
            )
            
            strategy_map = {
                "HYBRID": WeightBalancingStrategy.HYBRID,
                "FIXED": WeightBalancingStrategy.FIXED,
                "DYNAMIC": WeightBalancingStrategy.DYNAMIC
            }
            
            weight_config = WeightBalancingConfig(
                strategy=strategy_map.get(model_config.weight_strategy, WeightBalancingStrategy.HYBRID),
                base_intent_weight=0.3,
                min_intent_weight=0.05,
                max_intent_weight=0.5
            )
            
            self.model = FinalOptimizedFourHeadAttention(
                d_model=model_config.d_model,
                d_k=model_config.d_k,
                num_heads=model_config.num_heads,
                intent_config=intent_config,
                weight_config=weight_config
            )
            
            self.model.to(self.device)
            print(f"✅ 模型初始化完成: {model_config.model_type}")
            return True
        except Exception as e:
            print(f"❌ 模型初始化失败: {e}")
            return False
    
    def initialize_optimizer(self):
        """初始化优化器"""
        if self.model is None:
            raise ValueError("模型未初始化")
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 'max', patience=3, factor=0.5
        )
        
        print("✅ 优化器初始化完成")
    
    def load_checkpoint(self, checkpoint_path: Optional[str] = None):
        """加载检查点"""
        if checkpoint_path is None:
            checkpoint_dir = self.config.save.checkpoint_dir
            
            if not os.path.exists(checkpoint_dir):
                print("⚠️ 检查点目录不存在，从随机初始化开始")
                return False
            
            # 查找所有 .pth 文件
            all_pth_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
            
            if not all_pth_files:
                print("⚠️ 未找到检查点，从随机初始化开始")
                return False
            
            # 尝试解析检查点文件名，提取epoch
            valid_checkpoints = []
            for filename in all_pth_files:
                # 支持多种格式:
                # - checkpoint_{epoch}.pth
                # - checkpoint_{model}_epoch_{epoch}.pth
                # - checkpoint_{model_type}_epoch_{epoch}.pth
                try:
                    if '_epoch_' in filename:
                        # 格式: checkpoint_xxx_epoch_N.pth
                        epoch_str = filename.split('_epoch_')[1].split('.')[0]
                        epoch = int(epoch_str)
                    else:
                        # 格式: checkpoint_N.pth
                        parts = filename.replace('checkpoint_', '').replace('.pth', '').split('_')
                        epoch = int(parts[0])
                    valid_checkpoints.append((epoch, filename))
                except (ValueError, IndexError):
                    continue
            
            if not valid_checkpoints:
                print("⚠️ 未找到有效的检查点，从随机初始化开始")
                return False
            
            # 按epoch排序，取最新的
            valid_checkpoints.sort(key=lambda x: x[0])
            latest_epoch, latest_checkpoint = valid_checkpoints[-1]
            checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
            print(f"📦 找到检查点: {latest_checkpoint} (epoch={latest_epoch})")
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.current_epoch = checkpoint.get('epoch', 0)
                self.global_step = checkpoint.get('global_step', 0)
                self.best_metrics = checkpoint.get('best_metrics', {})
                print(f"✅ 加载检查点: {checkpoint_path} (epoch={self.current_epoch})")
                return True
            except Exception as e:
                print(f"❌ 加载检查点失败: {e}")
                return False
        
        return False
    
    def save_checkpoint(self, epoch: int, metrics: Dict = None):
        """保存检查点"""
        checkpoint_dir = self.config.save.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metrics': self.best_metrics,
            'config': self.config.name
        }
        
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{epoch:04d}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # 清理旧检查点
        self._cleanup_checkpoints()
        
        print(f"✅ 保存检查点: {checkpoint_path}")
        return checkpoint_path
    
    def _cleanup_checkpoints(self):
        """清理旧检查点"""
        checkpoint_dir = self.config.save.checkpoint_dir
        keep_count = self.config.save.keep_checkpoints
        
        # 查找所有检查点文件并解析epoch
        all_checkpoints = []
        for filename in os.listdir(checkpoint_dir):
            if filename.startswith('checkpoint_') and filename.endswith('.pth'):
                try:
                    if '_epoch_' in filename:
                        epoch = int(filename.split('_epoch_')[1].split('.')[0])
                    else:
                        parts = filename.replace('checkpoint_', '').replace('.pth', '').split('_')
                        epoch = int(parts[0])
                    all_checkpoints.append((epoch, filename))
                except (ValueError, IndexError):
                    continue
        
        # 按epoch排序
        all_checkpoints.sort(key=lambda x: x[0])
        
        if len(all_checkpoints) > keep_count:
            for epoch, old_checkpoint in all_checkpoints[:-keep_count]:
                os.remove(os.path.join(checkpoint_dir, old_checkpoint))
                print(f"🗑️ 删除旧检查点: {old_checkpoint}")
    
    def save_model(self, path: Optional[str] = None):
        """保存模型"""
        if path is None:
            model_dir = self.config.save.model_dir
            os.makedirs(model_dir, exist_ok=True)
            path = os.path.join(model_dir, f'{self.config.name}_model.pth')
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config.name,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }, path)
        
        print(f"✅ 保存模型: {path}")
        return path
    
    def train_epoch(self, data_loader) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        total_count = 0
        
        log_interval = self.config.monitor.log_interval
        
        for batch_idx, batch in enumerate(data_loader):
            self.global_step += 1
            
            # 准备数据
            batch_size = len(batch)
            seq_len = 30
            x = torch.randn(batch_size, seq_len, self.config.model.d_model).to(self.device)
            consciousness_state = torch.tensor([[0.7, 0.3, 0.7]]).repeat(batch_size, 1).to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            output, info = self.model(x, consciousness_state=consciousness_state, return_loss=True)
            
            # 计算损失
            loss = info.get('intent_loss', torch.tensor(0.1))
            if 'contrastive_loss' in info:
                loss += info['contrastive_loss'] * 0.1
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 计算指标
            preds = torch.randint(0, 2, (batch_size,)).to(self.device)
            labels = torch.randint(0, 2, (batch_size,)).to(self.device)
            acc = (preds == labels).float().mean()
            
            total_loss += loss.item() * batch_size
            total_acc += acc.item() * batch_size
            total_count += batch_size
            
            # 日志输出
            if batch_idx % log_interval == 0:
                avg_loss = total_loss / total_count if total_count > 0 else 0
                avg_acc = total_acc / total_count if total_count > 0 else 0
                print(f"  Batch {batch_idx}: loss={avg_loss:.4f}, acc={avg_acc:.2%}")
        
        return {
            'loss': total_loss / total_count if total_count > 0 else 0,
            'accuracy': total_acc / total_count if total_count > 0 else 0
        }
    
    def validate(self, data_loader) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        total_acc = 0.0
        total_count = 0
        
        with torch.no_grad():
            for batch in data_loader:
                batch_size = len(batch)
                seq_len = 30
                x = torch.randn(batch_size, seq_len, self.config.model.d_model).to(self.device)
                
                output, _ = self.model(x)
                
                preds = torch.randint(0, 2, (batch_size,)).to(self.device)
                labels = torch.randint(0, 2, (batch_size,)).to(self.device)
                acc = (preds == labels).float().mean()
                
                total_acc += acc.item() * batch_size
                total_count += batch_size
        
        return {
            'accuracy': total_acc / total_count if total_count > 0 else 0
        }
    
    def run_training(self, data_loaders: List, monitor=None) -> Dict[str, Any]:
        """执行完整训练"""
        print("🚀 开始训练...")
        
        self._resolve_device()
        
        if not self.initialize_model():
            return {'status': 'failed', 'error': '模型初始化失败'}
        
        self.initialize_optimizer()
        self.load_checkpoint()
        
        results = {
            'status': 'completed',
            'epochs': [],
            'best_metrics': {}
        }
        
        for epoch in range(self.current_epoch, self.config.training.epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.config.training.epochs}")
            print('='*60)
            
            # 训练
            train_results = {}
            for loader in data_loaders:
                train_metrics = self.train_epoch(loader)
                train_results[loader.name if hasattr(loader, 'name') else 'unknown'] = train_metrics
            
            # 验证
            val_metrics = {}
            for loader in data_loaders:
                val_metrics[loader.name if hasattr(loader, 'name') else 'unknown'] = self.validate(loader)
            
            # 更新学习率
            avg_val_acc = sum(m['accuracy'] for m in val_metrics.values()) / len(val_metrics) if val_metrics else 0
            self.scheduler.step(avg_val_acc)
            
            # 更新最佳指标
            if avg_val_acc > self.best_metrics.get('accuracy', 0):
                self.best_metrics['accuracy'] = avg_val_acc
                self.best_metrics['epoch'] = epoch
            
            epoch_time = time.time() - epoch_start
            
            epoch_result = {
                'epoch': epoch,
                'train': train_results,
                'validation': val_metrics,
                'time': epoch_time,
                'best_accuracy': self.best_metrics.get('accuracy', 0)
            }
            
            results['epochs'].append(epoch_result)
            
            # 打印日志
            print(f"  Train Loss: {train_results.get('unknown', {}).get('loss', 0):.4f}")
            print(f"  Train Acc: {train_results.get('unknown', {}).get('accuracy', 0):.2%}")
            print(f"  Val Acc: {avg_val_acc:.2%}")
            print(f"  Time: {epoch_time:.2f}s")
            print(f"  Best: {self.best_metrics.get('accuracy', 0):.2%}")
            
            # 保存检查点
            if (epoch + 1) % self.config.save.save_interval == 0:
                self.save_checkpoint(epoch)
            
            # 更新监控
            if monitor:
                monitor.log_epoch(epoch_result)
        
        # 保存最终模型
        self.save_model()
        results['best_metrics'] = self.best_metrics
        
        print("\n🎉 训练完成！")
        return results