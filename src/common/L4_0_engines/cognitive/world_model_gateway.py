# -*- coding: utf-8 -*-
"""
世界模型网关（Phase 10-补丁9 P0-1）

统一世界模型可调用入口：认知预测基座。
- predict_next(current_state, action)：预测执行动作后的下一状态
  —— 优先认知意识矩阵 imagine_next_state（真实视觉 latent 预测），
     不可用/失败回退内置规则世界模型（L8 逐级降级）
- imagine(current_snapshot, intended_action)：桌面 IMAGINE 模拟
  —— 内置规则世界模型（轻量状态转移 + 置信度），输出结构与
     认知闭环（IMAGINE→DRAW→CHECK→CORRECT）兼容；
     [P348-P0①] 附加视觉解码器接线：predicted_image（像素级 [C,H,W]），
     解码器从 ComponentRegistry 按注册名解析（不再硬编码配置路径）

审计背景：现有 WorldModelSimulator 为 pass 占位（lecun_types.py）、
桌面闭环依赖类均为占位——本网关提供真实可调用的世界模型基座。
L8：任一环节不可用 → 日志降级 + 跳过，不 crash；L13：激活报告。
"""
from __future__ import annotations

import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.world_model_gateway")

# [线程治理-2026-11-09] 常驻单 worker 执行 torch 前向（JEPA GEMM）。
# 实测根因：操作系统级线程数线性增长 84/分 = werkzeug 线程-per-请求 × 每次新线程
# 首次进入 torch intra-op 并行区即拉起一整队 worker（实测 13/线程，线上 7/请求），
# master 线程退出后该 worker 组不回收。把 torch 前向固定在同一条长驻线程上执行，
# worker 组只分配一次、后续复用，增长即收敛为常数。
_WM_EXEC_LOCK = threading.Lock()
_WM_EXEC: Optional[ThreadPoolExecutor] = None
_WM_EXEC_TIMEOUT_S = 5.0


def _get_wm_executor() -> ThreadPoolExecutor:
    """懒加载长驻单 worker 执行器（进程级唯一，禁止按请求新建）。"""
    global _WM_EXEC
    if _WM_EXEC is None:
        with _WM_EXEC_LOCK:
            if _WM_EXEC is None:
                _WM_EXEC = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="wm-correct")
    return _WM_EXEC


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("world_model_gateway")
        if isinstance(cfg, dict):
            return cfg.get("world_model_gateway", {}) or cfg
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class _RuleWorldModel:
    """轻量规则世界模型：向量状态 + 动作 → 确定性转移 + 置信度。

    状态向量（默认 8 维）：[x, y, vx, vy, energy, attention, coherence, intent]
    动作类型 → 转移算子（对状态各维的叠加效应）。
    无训练量依赖，机制闭环可测（规则引擎，明确标注非神经网络）。
    """

    # 动作类型 → 状态增量（8 维）
    ACTION_EFFECTS: Dict[str, np.ndarray] = {
        "tap":   np.array([0.0, 0.0, 0.5, 0.5, -0.10, 0.30, 0.00, 0.00]),
        "move":  np.array([0.8, 0.0, 0.0, 0.0, -0.05, 0.00, 0.00, 0.00]),
        "drag":  np.array([1.0, 1.0, 0.2, 0.2, -0.15, 0.10, 0.00, 0.00]),
        "type":  np.array([0.0, 0.0, 0.0, 0.0, -0.20, 0.40, 0.10, 0.05]),
        "wait":  np.array([0.0, 0.0, 0.0, 0.0,  0.10, 0.00, 0.00, 0.00]),
        "look":  np.array([0.0, 0.0, 0.0, 0.0, -0.02, 0.20, 0.05, 0.05]),
        "think": np.array([0.0, 0.0, 0.0, 0.0, -0.05, 0.10, 0.15, 0.20]),
    }

    def __init__(self, state_dim: int = 8, seed: int = 42):
        self.state_dim = max(4, int(state_dim))
        self._rng = random.Random(seed)
        self._stats: Dict[str, int] = {"imagine": 0, "predict": 0,
                                       "unknown_action": 0}

    # ── 动作归一化：int / str / dict → (action_type, params) ──

    def _normalize_action(self, action: Any) -> str:
        if isinstance(action, dict):
            return str(action.get("action_type", "tap"))
        if isinstance(action, str):
            return action
        if isinstance(action, (int, np.integer)):
            keys = list(self.ACTION_EFFECTS)
            idx = int(action) % len(keys)
            return keys[idx]
        return "tap"

    # ── 状态归一化：dict 快照 / ndarray → ndarray ──

    def _normalize_state(self, state: Any) -> np.ndarray:
        if isinstance(state, np.ndarray):
            vec = state.astype(np.float32).flatten()
        elif isinstance(state, dict):
            vec = np.zeros(self.state_dim, dtype=np.float32)
            for i, k in enumerate(["x", "y", "vx", "vy", "energy",
                                  "attention", "coherence", "intent"][:self.state_dim]):
                vec[i] = float(state.get(k, 0.0))
        else:
            vec = np.zeros(self.state_dim, dtype=np.float32)
        if len(vec) < self.state_dim:
            vec = np.pad(vec, (0, self.state_dim - len(vec)))
        return vec[:self.state_dim]

    # ── 主接口 ──

    def predict_next(self, current_state: Any, action: Any) -> Optional[np.ndarray]:
        """预测执行动作后的下一状态（确定性转移 + 小噪声）"""
        self._stats["predict"] += 1
        try:
            vec = self._normalize_state(current_state)
            act = self._normalize_action(action)
            effect = self.ACTION_EFFECTS.get(act)
            if effect is None:
                self._stats["unknown_action"] += 1
                effect = self.ACTION_EFFECTS["wait"]
            noise = np.array([self._rng.uniform(-0.02, 0.02)
                              for _ in range(self.state_dim)],
                             dtype=np.float32)
            nxt = np.clip(vec + effect[:self.state_dim] + noise, -1.0, 1.0)
            return nxt.astype(np.float32)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("规则世界模型 predict_next 降级: %s", e)
            return None

    def imagine(self, current_snapshot: Any, intended_action: Any) -> SimpleNamespace:
        """桌面 IMAGINE 模拟：返回与认知闭环兼容的结构（predicted_screen/confidence）"""
        self._stats["imagine"] += 1
        vec = self._normalize_state(current_snapshot)
        nxt = self.predict_next(vec, intended_action)
        if nxt is None:
            nxt = vec
        # 转移确定性 → 置信度（未知动作降置信）
        act = self._normalize_action(intended_action)
        confidence = 0.6 if act in self.ACTION_EFFECTS else 0.3
        return SimpleNamespace(
            predicted_screen=nxt,
            confidence=float(confidence),
            state=vec,
            action=act,
            stats=dict(self._stats),
        )


class WorldModelGateway(BaseSingleton):
    """世界模型统一入口（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.state_dim = int(cfg.get("state_dim", 8))
        self.matrix_priority = bool(cfg.get("matrix_priority", True))
        self._wm = _RuleWorldModel(state_dim=self.state_dim,
                                   seed=int(cfg.get("seed", 42)))
        self._matrix = None
        self._matrix_ok = False
        self._stats: Dict[str, int] = {"predict": 0, "imagine": 0,
                                       "matrix_hit": 0, "fallback": 0,
                                       "kan_hit": 0, "jepa_hit": 0,
                                       "pixel_hit": 0}
        # [补丁24-落点1] KAN 可解释预测后端（配置驱动，L8 构建失败降级）
        from common.L4_0_engines.cognitive.world_model_kan import build_kan_backend
        self._kan = build_kan_backend(cfg)
        # [JEPA世界模型后端] 神经网络动力学预测：8维状态→256维嵌入→JEPA预测→8维
        # 配置驱动（jepa_backend.enabled），默认关零回归；L8 构建失败降级。
        self._jepa = None
        self._jepa_ok = False
        try:
            jb = (cfg.get("jepa_backend", {}) or {})
            if jb.get("enabled", False):
                self._jepa = self._build_jepa_backend(jb)
                self._jepa_ok = self._jepa is not None
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关: JEPA后端不可用(回退KAN/规则): %s", e)
            self._jepa = None
            self._jepa_ok = False
        # [P325] 像素世界模型后端（图像级预测，认知矩阵之后、JEPA之前）
        self._pixel = None
        try:
            from common.L4_0_engines.cognitive.world_model_pixel_backend import (
                build_pixel_wm_backend,
            )
            self._pixel = build_pixel_wm_backend(cfg)
            if self._pixel is not None:
                logger.info("世界模型网关: 像素世界模型后端已启用")
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关: 像素后端不可用(回退JEPA/KAN/规则): %s", e)
            self._pixel = None
        # [P348-P0①] 视觉解码器接线：imagine() 时把预测状态解码为像素图。
        # 走 ComponentRegistry 按注册名解析（不硬编码配置路径，P327）；
        # 解码器不存在时静默降级（L8），不改变 predicted_screen 既有契约。
        pd_cfg = (cfg.get("pixel_decode", {}) or {})
        self._pixel_decode_enabled = bool(pd_cfg.get("enabled", True))
        self._pixel_decode_component = str(
            pd_cfg.get("component_name", "vision_generative_model"))
        self._decoder = None
        self._pixel_decode_stats: Dict[str, int] = {"attempt": 0, "hit": 0,
                                                    "miss": 0}
        # [补丁34-卡尔曼落点1] 卡尔曼预测-校正后端（配置驱动，L8 构建失败降级）
        self._kalman = None
        try:
            kb = (cfg.get("kalman_backend", {}) or {})
            if kb.get("enabled", False):
                from common.L4_0_engines.cognitive.world_model_kalman import (
                    WorldModelKalmanFilter,
                )
                self._kalman = WorldModelKalmanFilter.get_instance(kb)
                self._kalman_ok = bool(getattr(self._kalman, "ok", False))
            else:
                self._kalman_ok = False
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关: 卡尔曼后端不可用(回退纯预测): %s", e)
            self._kalman = None
            self._kalman_ok = False
        if self.matrix_priority:
            self._matrix = self._try_get_matrix()
        logger.info("世界模型网关激活: state_dim=%d matrix_priority=%s matrix=%s",
                    self.state_dim, self.matrix_priority,
                    "可用" if self._matrix_ok else "不可用(回退规则模型)")

    def _try_get_matrix(self):
        """[P444] CognitiveMatrixCore 无 imagine_next_state，矩阵后端未启用，由 P443 桥替代。

        历史：本方法原以 hasattr(core, "imagine_next_state") 判定"矩阵优先"后端，
        但 CognitiveMatrixCore（matrix/core.py:63）并未实现该方法
        （imagine_next_state 仅存在于 matrix/variants/multimodal_components.py:340，
        并非 CognitiveMatrixCore 基类方法），故 hasattr 恒 False、矩阵后端从未命中。
        "世界模型↔认知矩阵"的可微双向回传已由 P443 CognitiveWorldFeedbackBridge 承担。
        现直接返回 None：self._matrix_ok 保持 False（__init__ 置位），predict_next 走
        像素/JEPA/KAN/规则 fallback，不再保留"矩阵优先"的虚假分支。
        """
        return None

    def _build_jepa_backend(self, jb: Dict[str, Any]):
        """构建JEPA世界模型后端（8维状态→256维嵌入→JEPA预测→8维）

        JEPA预测器在嵌入空间做动力学预测，比规则模型有更强的非线性表达能力。
        由于当前state_dim=8而JEPA默认embedding_dim=256，用线性投影做维度适配。
        L8：torch不可用或JEPA导入失败 → 返回None。
        """
        try:
            import torch
            from common.L4_1_models.cognitive.jepa.world_model.jepa_predictor import (
                JEPADynamicsPredictor,
            )
            embedding_dim = int(jb.get("embedding_dim", 256))
            action_dim = int(jb.get("action_dim", 64))
            hidden_dims = jb.get("hidden_dims", [512, 256])
            predictor = JEPADynamicsPredictor(
                embedding_dim=embedding_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                dropout=float(jb.get("dropout", 0.1)),
            )
            predictor.eval()
            # 维度适配投影：state_dim → embedding_dim，embedding_dim → state_dim
            state_dim = self.state_dim
            proj_in = torch.nn.Linear(state_dim, embedding_dim, bias=False)
            proj_out = torch.nn.Linear(embedding_dim, state_dim, bias=False)
            torch.nn.init.xavier_uniform_(proj_in.weight, gain=0.1)
            torch.nn.init.xavier_uniform_(proj_out.weight, gain=0.1)
            proj_in.eval()
            proj_out.eval()
            logger.info("JEPA世界模型后端激活: %d→%d→JEPA→%d→%d",
                        state_dim, embedding_dim, embedding_dim, state_dim)
            return {
                "predictor": predictor,
                "proj_in": proj_in,
                "proj_out": proj_out,
                "embedding_dim": embedding_dim,
                "action_dim": action_dim,
            }
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("JEPA后端构建失败: %s", e)
            return None

    def _jepa_predict(self, current_state: Any, action: Any) -> Optional[np.ndarray]:
        """用JEPA预测器做下一状态预测（8维→256维→JEPA→8维）"""
        if not self._jepa_ok or self._jepa is None:
            return None
        try:
            import torch
            vec = self._wm._normalize_state(current_state)  # (8,)
            act_str = self._wm._normalize_action(action)
            # 动作 → 64维one-hot风格向量（动作索引位置为1）
            action_dim = self._jepa["action_dim"]
            act_idx = hash(act_str) % action_dim
            act_vec = np.zeros(action_dim, dtype=np.float32)
            act_vec[act_idx] = 1.0
            with torch.no_grad():
                z_t = self._jepa["proj_in"](
                    torch.from_numpy(vec).float().unsqueeze(0))  # (1, 256)
                a_t = torch.from_numpy(act_vec).float().unsqueeze(0)  # (1, 64)
                z_pred, _uncertainty = self._jepa["predictor"](z_t, a_t)
                nxt = self._jepa["proj_out"](z_pred).squeeze(0).numpy()  # (8,)
            nxt = np.clip(nxt, -1.0, 1.0).astype(np.float32)
            return nxt
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("JEPA预测失败(回退KAN/规则): %s", e)
            return None

    # ── 主接口 ──

    def predict_next(self, current_state: Any, action: Any) -> Optional[np.ndarray]:
        """预测执行动作后的下一状态。

        ①认知矩阵 imagine_next_state（视觉 latent 预测，矩阵单例）
        ②规则世界模型（确定性转移，兜底）
        L8：全部不可用返回 None，不 crash。
        """
        self._stats["predict"] += 1
        if self._matrix_ok and self._matrix is not None:
            try:
                if isinstance(current_state, np.ndarray) \
                        and current_state.ndim >= 2:
                    nxt = self._matrix.imagine_next_state(
                        current_state, int(action) if isinstance(action, (int, np.integer)) else 0)
                    if nxt is not None:
                        self._stats["matrix_hit"] += 1
                        return nxt
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("世界模型网关: 矩阵预测失败(回退规则): %s", e)
        self._stats["fallback"] += 1
        # [P325] 像素世界模型后端（矩阵之后、JEPA之前）
        if self._pixel is not None:
            nxt = self._pixel.predict_next(current_state, action)
            if nxt is not None:
                self._stats["pixel_hit"] += 1
                return nxt
        # [JEPA世界模型后端] 神经网络动力学预测（矩阵之后、KAN之前）
        if self._jepa_ok:
            nxt = self._jepa_predict(current_state, action)
            if nxt is not None:
                self._stats["jepa_hit"] += 1
                return nxt
        # [补丁24-落点1] KAN 可解释预测后端（规则兜底前，L8 预测失败降级规则）
        if self._kan is not None:
            nxt = self._kan.predict_next(current_state, action)
            if nxt is not None:
                self._stats["kan_hit"] += 1
                return nxt
        return self._wm.predict_next(current_state, action)

    def _predict_correct_impl(self, current_state: Any, action: Any,
                              observation: Any = None) -> Optional[Dict[str, Any]]:
        """预测-校正闭环：世界模型预测 → 卡尔曼融合真实观测。

        [补丁34-卡尔曼落点1] 返回结构：
          next_state   校正后状态（list）
          covariance   协方差矩阵（不确定度量）
          uncertainty  平均标准差（可解释不确定度）
          prior_state  校正前（世界模型纯预测）状态
          gain_used    是否使用了观测增益（True=有观测校正）
        无观测 → 纯预测 + 协方差膨胀（预测校正闭环的预测步）。
        卡尔曼禁用/不可用 → L8 降级返回纯预测结构（零回归）。
        """
        if not self._kalman_ok or self._kalman is None:
            nxt = self.predict_next(current_state, action)
            if nxt is None:
                return None
            return {
                "next_state": [float(v) for v in nxt],
                "covariance": None,
                "uncertainty": None,
                "prior_state": [float(v) for v in nxt],
                "gain_used": False,
            }
        try:
            nxt = self.predict_next(current_state, action)
            if nxt is None:
                return None
            return self._kalman.step(nxt, observation)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关 预测-校正降级: %s", e)
            return None

    def predict_correct(self, current_state: Any, action: Any,
                        observation: Any = None) -> Optional[Dict[str, Any]]:
        """预测-校正闭环对外入口（线程治理-2026-11-09）。

        与 `_predict_correct_impl` 行为完全一致，唯一差别：实现体固定投递到
        进程级常驻单 worker 线程执行，使 torch intra-op worker 组只分配一次。
        超时/投递失败/执行异常 → 就地同步执行同一实现体（结果语义不变）。
        """
        try:
            fut = _get_wm_executor().submit(
                self._predict_correct_impl, current_state, action, observation)
            return fut.result(timeout=_WM_EXEC_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — L8 执行器不可用就地回退
            logger.debug("世界模型网关 常驻线程执行回退: %s", e)
            return self._predict_correct_impl(current_state, action, observation)

    def _get_vision_decoder(self):
        """按注册名从 ComponentRegistry 解析视觉解码器（P348-P0① / P327 不硬编码路径）"""
        if self._decoder is not None:
            return self._decoder
        try:
            from common.L3_0_base.base.trainer.trainable_component import (
                ComponentRegistry,
            )
            dec = ComponentRegistry.get_instance().get(
                self._pixel_decode_component)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关: 视觉解码器解析降级: %s", e)
            return None
        if dec is not None:
            self._decoder = dec
        return dec

    @staticmethod
    def _decoder_in_dim(decoder: Any) -> int:
        """解码器状态输入维度（state_to_vision_proj 首层 in_features，取不到为 0）"""
        try:
            proj = getattr(decoder, "state_to_vision_proj", None)
            return int(getattr(proj[0], "in_features", 0))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_decoder_in_dim 执行失败: %s", e)
            return 0

    @staticmethod
    def _decoder_device(decoder: Any):
        """解码器所在设备（VisionGenerativeModel 非 nn.Module，需遍历子模块取参）"""
        try:
            import torch
            for name in dir(decoder):
                if name.startswith("_"):
                    continue
                attr = getattr(decoder, name, None)
                if isinstance(attr, torch.nn.Module):
                    p = next(attr.parameters(), None)
                    if p is not None:
                        return p.device
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_decoder_device 执行失败: %s", e)
        try:
            import torch
            return torch.device("cpu")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_decoder_device 执行失败: %s", e)
            return None

    def _decode_predicted_pixels(self, state: Any) -> Optional[np.ndarray]:
        """预测状态 → 像素图（复用 VisionGenerativeModel.imagine_frame，L8 降级 None）"""
        self._pixel_decode_stats["attempt"] += 1
        dec = self._get_vision_decoder()
        if dec is None or not hasattr(dec, "imagine_frame"):
            self._pixel_decode_stats["miss"] += 1
            return None
        try:
            import torch
            vec = np.asarray(state, dtype=np.float32).reshape(-1)
            in_dim = self._decoder_in_dim(dec)
            if in_dim:
                if vec.size < in_dim:
                    vec = np.pad(vec, (0, in_dim - vec.size))
                vec = vec[:in_dim]
            dev = self._decoder_device(dec)
            tensor = torch.from_numpy(vec).float()
            if dev is not None:
                tensor = tensor.to(dev)
            with torch.no_grad():
                img = dec.imagine_frame(tensor)
            self._pixel_decode_stats["hit"] += 1
            if isinstance(img, np.ndarray):
                return img
            return img.detach().cpu().numpy()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关: 像素解码降级(跳过图像): %s", e)
            self._pixel_decode_stats["miss"] += 1
            return None

    def imagine(self, current_snapshot: Any,
                intended_action: Any) -> Optional[SimpleNamespace]:
        """桌面 IMAGINE 模拟（规则世界模型 + 视觉解码器接线，兼容认知闭环）

        [P348-P0①] 在 predicted_screen（状态级）之外附加 predicted_image
        （像素级 [C,H,W]）；解码器不可用则该字段缺省（L8 零回归）。
        """
        self._stats["imagine"] += 1
        try:
            result = self._wm.imagine(current_snapshot, intended_action)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型网关 imagine 降级: %s", e)
            return None
        if result is not None and self._pixel_decode_enabled:
            img = self._decode_predicted_pixels(result.predicted_screen)
            if img is not None:
                result.predicted_image = img
                result.image_source = "vision_generative_model.imagine_frame"
        return result

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "WorldModelGateway (Phase 10-补丁9 P0-1 + JEPA后端)",
            "ok": self.ok,
            "active": self.ok,
            "matrix_ok": self._matrix_ok,
            "jepa_ok": bool(getattr(self, "_jepa_ok", False)),
            "kalman_ok": bool(getattr(self, "_kalman_ok", False)),
            "state_dim": self.state_dim,
            "stats": dict(self._stats),
            "pixel_decode": {
                "enabled": bool(getattr(self, "_pixel_decode_enabled", False)),
                "decoder": ("已解析" if self._decoder is not None
                            else "未解析"),
                "stats": dict(getattr(self, "_pixel_decode_stats", {})),
            },
            "detail": ("矩阵优先" if self._matrix_ok
                       else "矩阵不可用→JEPA→KAN→规则世界模型"),
        }
