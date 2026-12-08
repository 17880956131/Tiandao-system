# -*- coding: utf-8 -*-
"""
[P328 2026-09-17] 训练触发阈值Mixin
功能：智能判断什么时候该训练，什么时候只推理，省算力
核心原则：平时只推理积累经验，达到阈值才批量训练，防止碎片化对话直接改参数
"""

from typing import Optional, Dict, Any, Tuple
import logging
_logger = logging.getLogger(__name__)


class TrainingTriggerMixin:
    """[P328] 训练触发阈值Mixin
    在WholeBrainTrainingEngine上扩展，不新建独立模块
    """

    def _init_training_trigger(self):
        """初始化P328训练触发机制（在__init__里调用）"""
        # [P328] 训练触发阈值机制
        self._training_trigger_enabled: bool = True
        self._train_interval_base: int = 8
        self._train_interval_current: int = 8
        self._last_train_step: int = 0
        self._cooldown_after_train: int = 10
        self._feedback_buffer: list = []
        self._feedback_threshold: int = 10
        self._hardware_aware_interval: bool = True
        self._gpu_high_load_threshold: float = 0.85
        self._gpu_low_load_threshold: float = 0.30

    def should_train(self, feedback: Optional[dict] = None) -> Tuple[bool, str]:
        """[P328] 智能训练触发判断
        
        Args:
            feedback: 本次推理的反馈
                {
                    "user_says_correct": bool,
                    "system_confidence": float,
                    "error_detected": bool,
                }
        
        Returns:
            (是否训练, 原因说明)
        """
        if not self._training_trigger_enabled:
            return True, "触发机制关闭"
        
        current_step = self._global_step
        steps_since_last_train = current_step - self._last_train_step
        
        # 1. 冷却期检查：刚训练完，不马上再训练
        if steps_since_last_train < self._cooldown_after_train:
            return False, f"冷却期内（{steps_since_last_train}/{self._cooldown_after_train}）"
        
        # 2. 反馈缓冲区记录
        if feedback is not None:
            self._feedback_buffer.append(feedback)
            # 缓冲区满了就清一半
            if len(self._feedback_buffer) > self._feedback_threshold * 2:
                self._feedback_buffer = self._feedback_buffer[-self._feedback_threshold:]
        
        # 3. 硬件感知动态调节间隔
        if self._hardware_aware_interval:
            self._adjust_interval_by_hardware()
        
        # 4. 基础间隔判断：到了间隔步数就训练
        if steps_since_last_train >= self._train_interval_current:
            # 5. 反馈样本量检查：积累足够反馈才训练
            if len(self._feedback_buffer) >= self._feedback_threshold:
                # 计算错误率
                error_count = sum(1 for f in self._feedback_buffer if f.get("error_detected", False))
                error_rate = error_count / len(self._feedback_buffer)
                
                # 错误率高 → 必须训练
                if error_rate > 0.3:
                    self._feedback_buffer.clear()
                    self._last_train_step = current_step
                    return True, f"错误率高（{error_rate:.1%}），触发批量训练"
                
                # 错误率不高，但到了间隔 → 也训练（定期巩固）
                self._feedback_buffer.clear()
                self._last_train_step = current_step
                return True, f"到了训练间隔（{steps_since_last_train}步），定期巩固"
            else:
                # 样本不够，继续积累
                return False, f"反馈样本不够（{len(self._feedback_buffer)}/{self._feedback_threshold}）"
        else:
            return False, f"还没到间隔（{steps_since_last_train}/{self._train_interval_current}）"
    
    def _adjust_interval_by_hardware(self):
        """[P328] 根据硬件负载动态调节训练间隔
        GPU负载高 → 加大间隔（少训练，省资源）
        GPU负载低 → 减小间隔（多训练，充分利用）
        """
        try:
            import torch
            if torch.cuda.is_available():
                gpu_util = torch.cuda.utilization() / 100.0
            elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                # Intel Arc GPU - 默认中等负载
                gpu_util = 0.5
            else:
                gpu_util = 0.5  # CPU模式，默认中等负载
            
            # 负载高 → 间隔翻倍
            if gpu_util > self._gpu_high_load_threshold:
                self._train_interval_current = min(self._train_interval_base * 2, 64)
            # 负载低 → 间隔减半
            elif gpu_util < self._gpu_low_load_threshold:
                self._train_interval_current = max(self._train_interval_base // 2, 2)
            # 中等负载 → 用基础间隔
            else:
                self._train_interval_current = self._train_interval_base
        except Exception as e:
            _logger.warning("_adjust_interval_by_hardware 执行失败: %s", e)
            # 探测失败，用默认间隔
            self._train_interval_current = self._train_interval_base
