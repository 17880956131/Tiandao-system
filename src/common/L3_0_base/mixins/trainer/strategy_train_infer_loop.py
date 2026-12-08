"""
[P344] 训练推理循环策略Mixin

把training_engine.py里的训练推理循环相关方法拆出来，
变成独立的可插拔策略。

设计原则：
1. 不改变原有功能，只是把方法移到这里
2. 主引擎通过继承这个Mixin来使用这些功能
3. 后续可以通过配置文件来选择是否启用这个策略
"""

import logging
from typing import Dict, Any, Optional

import numpy as np

_logger = logging.getLogger(__name__)


class TrainInferLoopStrategyMixin:
    """[P344] 训练推理循环策略Mixin

    提供功能：
    - run_train_infer_loop(): 运行完整的训练推理循环
    - get_train_infer_stats(): 获取训练推理循环的统计信息
    """

    def run_train_infer_loop(self, camera_index=0, num_cycles=10, frames_per_cycle=8):
        """运行完整的训练推理循环（从摄像头采集数据→自监督训练→更新权重）"""
        stats = {"cycles_completed": 0, "total_frames_collected": 0, "total_train_steps": 0, "losses": [], "final_loss": None, "initial_loss": None}
        if not hasattr(self, '_replay_buffer'):
            stats["error"] = "训练推理循环未初始化"
            return stats
        try:
            import cv2
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                cap = cv2.VideoCapture(1)
            if not cap.isOpened():
                cap = None
        except ImportError:
            cap = None
        try:
            for cycle in range(num_cycles):
                cycle_losses = []
                for _ in range(frames_per_cycle):
                    if cap is not None:
                        ret, frame = cap.read()
                        if not ret:
                            frame = np.random.rand(64, 64, 3).astype(np.float32)
                    else:
                        frame = np.zeros((64, 64, 3), dtype=np.float32)
                        t = cycle * frames_per_cycle + _
                        x = int(32 + 20 * np.sin(t * 0.3))
                        y = int(32 + 20 * np.cos(t * 0.3))
                        frame[max(0,y-4):min(64,y+4), max(0,x-4):min(64,x+4), :] = 1.0
                    infer_result = self.infer_and_collect(visual_frame=frame)
                    stats["total_frames_collected"] += 1
                    if infer_result.get("train_executed"):
                        cycle_losses.append(infer_result.get("train_loss", 0.0))
                        stats["total_train_steps"] += 1
                        if stats["initial_loss"] is None:
                            stats["initial_loss"] = infer_result.get("train_loss", 0.0)
                if not cycle_losses and len(self._replay_buffer) >= self._train_infer_config["batch_size"]:
                    train_result = self.train_from_replay()
                    if train_result.get("trained"):
                        cycle_losses.append(train_result.get("loss", 0.0))
                        stats["total_train_steps"] += 1
                        if stats["initial_loss"] is None:
                            stats["initial_loss"] = train_result.get("loss", 0.0)
                if cycle_losses:
                    avg_loss = float(np.mean(cycle_losses))
                    stats["losses"].append(avg_loss)
                    stats["final_loss"] = avg_loss
                    _logger.info("循环 %d/%d: avg_loss=%.6f, frames=%d, buffer=%d", cycle+1, num_cycles, avg_loss, stats["total_frames_collected"], len(self._replay_buffer))
                stats["cycles_completed"] += 1
            if stats["initial_loss"] is not None and stats["final_loss"] is not None and stats["initial_loss"] > 0:
                stats["loss_change_pct"] = ((stats["final_loss"] - stats["initial_loss"]) / stats["initial_loss"] * 100)
        except Exception as e:
            _logger.error("训练推理循环运行失败: %s", e)
            stats["error"] = str(e)
        finally:
            if cap is not None:
                cap.release()
        return stats

    def get_train_infer_stats(self):
        """获取训练推理循环的统计信息"""
        if not hasattr(self, '_replay_buffer'):
            return {"initialized": False}
        stats = {"initialized": True, "buffer_size": len(self._replay_buffer), "buffer_capacity": self._replay_buffer.maxlen, "replay_stats": dict(self._replay_buffer_stats), "config": dict(self._train_infer_config), "loss_history": {k: v[-100:] for k, v in self._train_infer_loss_history.items()}}
        if len(self._train_infer_loss_history["total"]) >= 10:
            recent = self._train_infer_loss_history["total"][-10:]
            stats["recent_avg_loss"] = float(np.mean(recent))
            stats["recent_loss_trend"] = "decreasing" if recent[-1] < recent[0] else "increasing"
        return stats
