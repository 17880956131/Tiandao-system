# -*- coding: utf-8 -*-
"""
Trainer 检查点 Mixin — P168 代码长度治理提取

从 trainer.py 提取：_init_async_checkpoint / _async_checkpoint_worker /
  _update_checkpoint_stats / save_checkpoint_async / _build_checkpoint_data /
  stop_async_checkpoint / get_checkpoint_stats / _replay_weights_from_log
"""
from __future__ import annotations

import logging
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

_logger = logging.getLogger("SelfEvolvingTrainer")


class TrainerCheckpointMixin:
    """自演化训练器检查点 Mixin：同步/异步保存 + 权重重放"""

    def _init_async_checkpoint(self):
        """初始化异步检查点保存线程（惰性初始化）"""
        if hasattr(self, '_async_checkpoint_initialized') and self._async_checkpoint_initialized:
            return
        import threading
        import queue
        self._checkpoint_queue: queue.Queue = queue.Queue(maxsize=2)
        self._checkpoint_thread: Optional[threading.Thread] = None
        self._checkpoint_stop_event = threading.Event()
        self._checkpoint_stats = {
            "sync_saves": 0,
            "async_saves": 0,
            "async_drops": 0,
            "avg_save_time_ms": 0.0,
            "total_save_time_ms": 0.0,
        }
        self._async_checkpoint_initialized = True

    def _async_checkpoint_worker(self):
        """后台线程：消费队列中的检查点保存任务"""
        import queue
        while not self._checkpoint_stop_event.is_set():
            try:
                task = self._checkpoint_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                checkpoint_data, path = task
                t0 = time.time()
                torch.save(checkpoint_data, path)
                elapsed_ms = (time.time() - t0) * 1000
                self._update_checkpoint_stats(elapsed_ms, async_save=True)
                _logger.debug("异步检查点已保存: %s (%.1fms)", path, elapsed_ms)
            except Exception as e:
                _logger.warning("异步检查点保存失败: %s", e)
            finally:
                self._checkpoint_queue.task_done()

    def _update_checkpoint_stats(self, elapsed_ms: float, async_save: bool = False):
        """更新检查点保存统计"""
        stats = self._checkpoint_stats
        if async_save:
            stats["async_saves"] += 1
        else:
            stats["sync_saves"] += 1
        stats["total_save_time_ms"] += elapsed_ms
        n = stats["sync_saves"] + stats["async_saves"]
        stats["avg_save_time_ms"] = stats["total_save_time_ms"] / max(n, 1)

    def save_checkpoint_async(self, path: str = None) -> bool:
        """异步保存检查点 — 将任务放入后台队列，不阻塞训练

        如果队列已满，回退到同步保存（保证数据不丢失）
        """
        self._init_async_checkpoint()
        import queue

        checkpoint_path = Path(path) if path else self.replay.data_dir / "tiandao_main.pt"

        try:
            checkpoint = self._build_checkpoint_data()
        except Exception as e:
            _logger.warning("构建检查点数据失败: %s", e)
            return False

        try:
            self._checkpoint_queue.put_nowait((checkpoint, str(checkpoint_path)))
            _logger.debug("检查点任务已入队: step=%s", self.replay.current_step)

            if self._checkpoint_thread is None or not self._checkpoint_thread.is_alive():
                self._checkpoint_stop_event.clear()
                self._checkpoint_thread = threading.Thread(
                    target=self._async_checkpoint_worker,
                    name="async-checkpoint",
                    daemon=True,
                )
                self._checkpoint_thread.start()
            return True
        except queue.Full:
            self._checkpoint_stats["async_drops"] += 1
            _logger.warning("异步检查点队列已满，回退到同步保存")
            return self.save_checkpoint(path)

    def _build_checkpoint_data(self) -> Dict[str, Any]:
        """构建检查点数据字典（供同步/异步保存共用）"""
        checkpoint = {
            'step': self.replay.current_step,
            'seed': self.replay._seed,
            'timestamp': datetime.now().isoformat(),
            'loss_history': self.replay._recent_losses[-100:] if hasattr(self.replay, '_recent_losses') else [],
            'modules': {},
            'hilbert_state': None,
        }

        for name, obj in getattr(self, '_trainable_parts', []):
            try:
                if isinstance(obj, torch.nn.Module):
                    checkpoint['modules'][name] = obj.state_dict()
            except Exception as e:
                # P543-包4b: 原裸吞 pass —— 模块 state_dict 失败会让该模块权重从 checkpoint 丢失，
                # 重启后该模块权重回到初始值。改为 WARNING 记录模块名与异常，让运维可见。
                _logger.warning(
                    "[P543] checkpoint 模块 state_dict 失败，该模块权重将不落盘: name=%s err=%s",
                    name, str(e)[:120],
                )

        if getattr(self, 'optimizer', None) is not None:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()

        if getattr(self, 'scheduler', None) is not None:
            try:
                checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            except Exception as e:
                # P543-包4b: 原裸吞 pass —— scheduler 状态不落盘，重启后调度器从初始 lr 重新开始。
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
                _logger.warning("_build_checkpoint_data 操作失败: %s", e)

        return checkpoint

    def stop_async_checkpoint(self):
        """停止异步检查点线程（优雅关闭）"""
        if hasattr(self, '_checkpoint_stop_event'):
            self._checkpoint_stop_event.set()
        if hasattr(self, '_checkpoint_thread') and self._checkpoint_thread is not None:
            self._checkpoint_thread.join(timeout=5.0)

    def get_checkpoint_stats(self) -> Dict[str, Any]:
        """获取检查点保存统计"""
        if not hasattr(self, '_checkpoint_stats'):
            return {"status": "not_initialized"}
        return {
            **self._checkpoint_stats,
            "queue_size": getattr(self, '_checkpoint_queue', None).qsize() if hasattr(self, '_checkpoint_queue') else 0,
        }

    def _replay_weights_from_log(self) -> bool:
        """[v4.2 新增] 从训练日志重放恢复权重"""
        if not self.replay.log or len(self.replay.log) == 0:
            return False

        _logger.info("开始重放 %d 步训练...", len(self.replay.log))

        seed = self.replay.get_seed()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0003)

        for i, entry in enumerate(self.replay.log):
            torch.manual_seed(seed + entry.step)
            x = torch.randint(0, min(self.model.vocab_size, 500), (1, 32))
            target = x.clone()

            logits, hidden = self.model.lm_forward(x, return_hidden=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            if (i + 1) % 100 == 0:
                _logger.info("重放进度: %d/%d 步", i + 1, len(self.replay.log))

        _logger.info("重放完成, 权重已恢复到 step=%d", len(self.replay.log))

        self.save_checkpoint()
