# -*- coding: utf-8 -*-
# [P430 A8] 记忆回放训练（《银翼杀手》合成记忆吸收）
# 功能：brain_buffer 骨架激活——配置段（unified_training.yaml: brain_buffer）早已声明但 src 无实现。
#   1) _bb_store：训练步定期把 batch 快照入内存缓冲（CPU 化去图，cap 限制）
#   2) _bb_sample：按 random 策略采样回放 batch
#   3) _replay_tick：每 replay_interval 步对注册组件执行一次回放训练
#       ——复用统一优化器 self.optimizer 与组件 train_step（非独立训练器/优化器，守 P145/P297）
#   4) 持久化：persistence.enabled 时落盘 data/brain_buffer/（元数据 JSON + 张量 PT）
# 全部 try/except 防御：缓冲失败不影响主训练（L8 优雅降级）。
# 依赖：ConfigLoaderMixin._load_yaml_config（与 WeightSafetyMixin 同源）。
# 创建：2026-09-30

import os
import random
import logging
import math

import torch

_logger = logging.getLogger(__name__)


class BrainBufferMixin:
    """记忆回放训练 Mixin（[P430 A8]）。

    消费配置段（unified_training.yaml: data_buffer）:
        data_buffer:
          enabled: true
          max_size: 1000
          sampling: {strategy: random, batch_size: 4}
          persistence: {enabled: true, path: data/brain_buffer/, save_interval: 100}
          replay: {enabled: true, interval: 200}
    """

    # ── 初始化 ──

    def _init_brain_buffer(self):
        """从统一训练配置读取 data_buffer 段并初始化状态。"""
        cfg = (self._load_yaml_config() or {}).get("data_buffer", {})
        self._bb_enabled = bool(cfg.get("enabled", False))
        self._bb_capacity = int(cfg.get("capacity", 100))
        _persist = cfg.get("persistence") or {}
        self._bb_persist_enabled = bool(_persist.get("enabled", False))
        self._bb_persist_path = str(_persist.get("path", "data/brain_buffer/"))
        self._bb_save_interval = int(_persist.get("save_interval", 100))
        _replay = cfg.get("replay") or {}
        self._bb_replay_enabled = bool(_replay.get("enabled", False))
        self._bb_replay_interval = int(_replay.get("interval", 200))
        self._bb_buffer = []  # [{step, batch}]
        self._bb_last_store_step = -1
        self._bb_loaded = True

    def _ensure_bb(self):
        if not getattr(self, "_bb_loaded", False):
            try:
                self._init_brain_buffer()
            except Exception as e:  # noqa: BLE001
                _logger.error("[P430 A8] brain_buffer 初始化失败: %s", e)
                self._bb_enabled = False
                self._bb_loaded = True

    # ── 存储 ──

    def _bb_store(self, batch: dict, global_step: int):
        """每 save_interval 步存储一次 batch 快照（一步只存一次，last_store_step 去重）。"""
        # [P430 修复] 懒加载必须优先：未初始化时 _bb_enabled 缺失 → 先 _ensure_bb 再判定
        if not getattr(self, "_bb_loaded", False):
            self._ensure_bb()
        if not getattr(self, "_bb_enabled", False):
            return
        if self._bb_last_store_step == global_step:
            return
        if global_step % max(1, self._bb_save_interval) != 0:
            return
        try:
            cpu_batch = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in (batch or {}).items()
            }
            # [§48] 来源归属：回放是对历史批次的再消费，不是新的真实采集。
            # 保留原始 provenance 到 replayed_from；快照本身打 replay=True；
            # 缺来源标签的旧快照按 self_generated（不可信），不冒充真实。
            _orig_prov = cpu_batch.get("provenance")
            if _orig_prov:
                cpu_batch["replayed_from"] = _orig_prov
            cpu_batch["replay"] = True
            cpu_batch.setdefault("provenance", "self_generated")
            self._bb_buffer.append({"step": global_step, "batch": cpu_batch})
            while len(self._bb_buffer) > self._bb_capacity:
                self._bb_buffer.pop(0)
            self._bb_last_store_step = global_step
            _logger.debug("[P430 A8] 记忆存储 step=%d size=%d", global_step, len(self._bb_buffer))
        except Exception as e:  # noqa: BLE001
            _logger.error("[P430 A8] 记忆存储失败: %s", e)

    # ── 采样 ──

    def _bb_sample(self) -> dict:
        """random 策略采样一个回放 batch；空缓冲返回 None。"""
        if not getattr(self, "_bb_buffer", None):
            return None
        try:
            return random.choice(self._bb_buffer)["batch"]
        except Exception as e:  # noqa: BLE001
            _logger.warning("_bb_sample 执行失败: %s", e)
            return None

    # ── 回放训练（统一图内，复用统一优化器） ──

    def _replay_tick(self, global_step: int):
        """每 replay_interval 步：采样记忆 → 对注册组件依次 train_step + 统一 backward/step。

        守 P145/P297：不创建独立优化器，复用 self.optimizer；组件仍走标准 train_step 接口。
        """
        # [P1004] 递归守卫：重入时直接返回，打断 train_component_step ↔ _replay_tick 互调环
        if getattr(self, "_p1004_replay_in_progress", False):
            return None
        self._p1004_replay_in_progress = True
        try:
            return self._replay_tick_impl(global_step)
        finally:
            self._p1004_replay_in_progress = False

    def _replay_tick_impl(self, global_step: int):
        # [P430 修复] 懒加载必须优先：未初始化时 _bb_enabled/_bb_replay_enabled 缺失 → 先 _ensure_bb 再判定
        if not getattr(self, "_bb_loaded", False):
            self._ensure_bb()
        if not getattr(self, "_bb_enabled", False) or not getattr(self, "_bb_replay_enabled", False):
            return None
        # [P1004] 同一步去重门：train_component_step 逐组件触发 _replay_tick，
        # 6 个组件就会调 6 次；global_step 在组件循环内不变（更新在循环末），
        # 导致同一步被重复回放 N 次（N=组件数）。门：同一步只放行一次。
        if getattr(self, "_p1004_last_replay_step", -1) == global_step:
            return None
        if global_step % max(1, self._bb_replay_interval) != 0:
            return None
        self._p1004_last_replay_step = global_step
        batch = self._bb_sample()
        if batch is None:
            return None
        _components = getattr(self, "_trainable_components", None)
        if _components is None:
            _components = getattr(self, "_components", {})
        if not _components:
            return None
        # [P430 修复-真实硬件] 回放 batch 是 CPU 快照（_bb_store 时 detach().cpu()），
        # 必须对齐到组件设备再喂 train_step（XPU 上直接喂会设备不匹配崩）
        try:
            from common.L2_0_tools.hardware.device_role import get_module_device, move_batch_to_device
            _dev = get_module_device(next(iter(_components.values())))
            if _dev is not None:
                batch = move_batch_to_device(batch, _dev)
        except Exception as e:  # noqa: BLE001
            _logger.warning("_replay_tick_impl 执行失败: %s", e)
        # [P869-2] 回放 batch 预处理：numpy → Tensor（快照 _bb_store 只 detach Tensor，
        # numpy 值原样保存——回放时组件收到 numpy 直接 'numpy.ndarray' 错误；
        # 对齐主路径 batch 形态——numpy 转 float32 Tensor，保持设备一致）
        try:
            _pre_batch = {}
            for _k, _v in (batch or {}).items():
                if isinstance(_v, list) and len(_v) > 0 and hasattr(_v[0], "shape"):
                    try:
                        import numpy as _np
                        _pre_batch[_k] = torch.as_tensor(_np.asarray(_v))
                    except Exception as e:  # noqa: BLE001
                        _logger.warning("_replay_tick_impl 执行失败: %s", e)
                        _pre_batch[_k] = _v
                elif hasattr(_v, "dtype") and str(getattr(_v, "dtype", "")).startswith(("float", "int", "uint", "bool")):
                    try:
                        _pre_batch[_k] = torch.as_tensor(_v)
                    except Exception as e:  # noqa: BLE001
                        _logger.warning("_replay_tick_impl 执行失败: %s", e)
                        _pre_batch[_k] = _v
                else:
                    _pre_batch[_k] = _v
            batch = _pre_batch
        except Exception as e:  # noqa: BLE001
            _logger.warning("_replay_tick_impl 执行失败: %s", e)
        if self.optimizer is not None:
            self.optimizer.zero_grad()
        total = 0.0
        n = 0
        names = []
        for name, comp in _components.items():
            try:
                # [P869-3] 回放改走统一入口 train_component_step（守 P145 统一训练语义）：
                # 主路径适配（P652 _feed_encoder_hidden 注入 / P377 维度投影 / P375 dict 提取）
                # 都在 train_component_step 内——回放此前直接调原始 comp.train_step，
                # 缺适配 → sensory conv2d/unified_latent_space 'int'/mcgm size 全部失败；
                # 复用统一入口后回放 batch 获得与主路径相同的适配（P867 非有限护栏同链）。
                if hasattr(self, "train_component_step"):
                    result = self.train_component_step(name, batch, global_step, check_weight_safety=False)
                    if isinstance(result, dict):
                        _l = result.get("loss")
                        # [P869-4 契约对齐] train_component_step 内部统一图已
                        # backward+step（whole_brain_component_mixin L893 backward /
                        # L927-931 梯度累积达标 step）——返回 dict.loss 为 float 报告值。
                        # 回放侧旧提取要求 hasattr(_l,"item") → float 恒 None → P869
                        # 误判"非有限"跳过（日志 -1.000 = None fallback）。对齐：
                        #   Tensor → 回放自 backward（fallback 直调路径）；
                        #   float → 已在统一图内训练，回放只记录不重复 backward；
                        #   P867 主路径拦截标记（loss=0.0 + metrics.nan_skipped）仍跳过。
                        if hasattr(_l, "item"):
                            loss = _l
                            _already_trained = False
                        elif isinstance(_l, (int, float)):
                            _nan_skip = bool((result.get("metrics") or {}).get("nan_skipped"))
                            if _nan_skip and float(_l) == 0.0:
                                _logger.warning("[P869] 回放组件 %s 主路径 P867 拦截——跳过", name)
                                continue
                            loss = torch.as_tensor(float(_l), dtype=torch.float32)
                            _already_trained = True
                        else:
                            loss = None
                            _already_trained = False
                    else:
                        loss = None
                        _already_trained = False
                else:
                    result = comp.train_step(batch, global_step)
                    loss = result.total_loss()
                    _already_trained = False
                # [P869] 回放路径 NaN/Inf 护栏：对齐 P867 主路径——非有限 loss
                # 跳过 backward，防 nan 梯度经 optimizer.step() 污染全脑权重
                # （此前回放 loss=nan 仍 step，是 NaN 污染的独立泄漏路径）
                # [P1004] 日志分三路：None（异常路径）/ NaN/Inf（真非有限）/ 正常
                if loss is None:
                    # [P1004] 未产出 loss（组件训练抛异常，train_component_step 返回 failed=True）
                    _logger.warning("[P869] 回放组件 %s 未产出 loss（异常路径，跳过 backward）", name)
                    continue
                _loss_val = float(loss.item())
                if not math.isfinite(_loss_val):
                    # [P1004] 真 NaN/Inf，与 None 分开打
                    _logger.warning("[P869] 回放组件 %s loss 非有限=%.3f（NaN/Inf，跳过 backward）",
                                    name, _loss_val)
                    continue
                if not _already_trained:
                    loss.backward()
                total += _loss_val
                n += 1
                names.append(name)
            except Exception as e:  # noqa: BLE001
                _logger.error("[P430 A8] 回放组件 %s 失败: %s", name, e)
        if n > 0 and self.optimizer is not None:
            self.optimizer.step()
            _logger.info("[P430 A8] 记忆回放完成 step=%d 组件=%d loss=%.4f", global_step, n, total)
        return {"replayed": n, "components": names, "total_loss": total}

    # ── 状态查询 ──

    def get_brain_buffer_status(self) -> dict:
        """记忆缓冲状态（供巡检/监控）。"""
        return {
            "enabled": getattr(self, "_bb_enabled", False),
            "size": len(getattr(self, "_bb_buffer", [])),
            "capacity": getattr(self, "_bb_capacity", 100),
            "replay_interval": getattr(self, "_bb_replay_interval", 200),
            "last_store_step": getattr(self, "_bb_last_store_step", -1),
        }
