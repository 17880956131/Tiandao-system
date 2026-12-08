# -*- coding: utf-8 -*-
"""智能核心迭代压缩管线（Phase 10-补丁18）

统一路径：本地蒸馏压缩(C) → QAT 训练(B) → 量化压缩(A) → 世代入栈 → 精度验收。
三条路线融合为一条闭环，逐轮递减位宽压出"智能核心"（最小可接受精度量化快照世代）。

复用：
  - CognitiveWeightStack（世代栈 push / blend / save_to_disk delta 模式）
  - 配置驱动 configs/services/training/iterative_compression.yaml（经 P327 路由名 "iterative_compression"）
量化：内置对称 min-max 量化（QAT fake-quant 与真实量化同算法，保证 QAT 有效性）；
      可替换为 TurboQuant（quant/core.py，配置 quantizer 扩展点）。
蒸馏：本地 KD（教师=世代栈上一世代权重克隆模型，不依赖 Ollama）。

用法：
  pipe = IterativeCompressionPipeline(model_factory=my_model_factory)
  report = pipe.run()          # 一轮或多轮压缩闭环
  latest = pipe.restore_latest()  # 读取最新智能核世代
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import copy
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
import yaml

logger = logging.getLogger("IterativeCompression")

PROJECT_ROOT = Path(__file__).resolve().parents[4]

_DEFAULT_CONFIG_PATH = str(PROJECT_ROOT / "configs" / "iterative_compression.yaml")
# P327: 优先走配置路由（iterative_compression.yaml 已迁移到 configs/training/）；
# 路由不可用时降级为 configs/ 根目录默认路径（L8 自护）。
_CONFIG_PATH = _DEFAULT_CONFIG_PATH
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("iterative_compression", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:
    logger.warning("模块操作失败: %s", e)


def _default_model_factory() -> torch.nn.Module:
    """默认演示模型：从维度注册中心拿维度（P381）。

    真实组件接入时由调用方提供 model_factory，这里只是兜底演示。
    """
    import torch.nn as nn
    # [P381] 从维度注册中心拿维度，不硬编码
    try:
        from common.L4_1_models.matrix.dim_registry import ArchitectureDims
        dims = ArchitectureDims.get_instance()
        input_dim = dims.get_dim("core", "state_dim", 128)
        hidden_dim = dims.get_dim("four_head", "d_model", 128)
    except Exception:
        input_dim = 128
        hidden_dim = 128
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))


class _StableKDDivFn(torch.autograd.Function):
    """软目标 KL 蒸馏高精度梯度路径（arXiv 2610.31642 式(9)，C10 修复）。

    forward 数值与原公式完全一致：F.kl_div(log_softmax(s/T), softmax(t/T),
    reduction="batchmean") * T²（teacher=上一世代权重克隆、冻结）。

    backward 不走 softmax(s)−softmax(t) 相减（z_S≈z_T 时 fp32 Cancellation 残留
    非零梯度，使学生持续漂移、loss 假性收敛），而由 δ=(s−t)/T 在 log 空间直接算
    q−p：
        log q_i − log p_i = δ_i − (LSE_S − LSE_T)（LSE 各自稳定计算）
        q_i − p_i = p_i · expm1(log q_i − log p_i)
    z_S=z_T 时 δ=0、LSE_S=LSE_T，expm1(0)=0 精确成立 → z_S 梯度精确为零。
    teacher 侧返回 None（冻结，不回传）。
    """

    @staticmethod
    def forward(ctx, s_logits, t_logits, T):
        u_s = s_logits / T
        u_t = t_logits / T
        p = torch.softmax(u_t, dim=-1)              # teacher 分布（与原公式同源）
        log_q = torch.log_softmax(u_s, dim=-1)      # student log 分布
        # KL(p‖q) 每行 = Σ_i p_i·(log p_i − log q_i)；batchmean = /N
        kl_rows = (p * (p.log() - log_q)).sum(dim=-1)
        loss = kl_rows.mean() * (T * T)
        ctx.save_for_backward(u_s, u_t, p)
        ctx.T = float(T)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        u_s, u_t, p = ctx.saved_tensors
        T = ctx.T
        n = u_s.shape[0]
        lse_s = torch.logsumexp(u_s, dim=-1, keepdim=True)
        lse_t = torch.logsumexp(u_t, dim=-1, keepdim=True)
        # log q_i − log p_i = (u_s−u_t) − (LSE_S − LSE_T)
        logq_minus_logp = (u_s - u_t) - (lse_s - lse_t)
        # q_i − p_i = p_i · expm1(log q_i − log p_i)，小差值下不丢精度
        q_minus_p = p * torch.expm1(logq_minus_logp)
        # dL/d u_s = T²/N·(q−p)；u_s=s_logits/T → dL/d s_logits = T/N·(q−p)
        grad_s = grad_output * (T / n) * q_minus_p
        return grad_s, None, None


def _stable_kd_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float) -> torch.Tensor:
    """软目标 KL 蒸馏 loss（forward 同原公式，backward 走 expm1/log1p 高精度路径）。"""
    return _StableKDDivFn.apply(s_logits, t_logits, float(T))


class E2ECompressionContainer(nn.Module):
    """e2e 训练产物压缩容器：语义特征 → 四头 → 认知矩阵 → 概念解码器 → logits。

    [修复 2026-08-17 压缩架构对接] 自 compression_hook 迁移至压缩管线（内聚）：
    默认路径（无 model_factory）与训练循环 compression_hook 路径共用同一容器，
    保证压缩对象与真实全脑训练产物（四头+认知矩阵+概念解码器）同构，strict
    load_state_dict 可正确加载。

    与 WholeBrainTrainingEngine 的 e2e 训练图同构（compute_e2e_loss 路径）：
      forward(x): x[B,S,D] 语义 → 四头 attention → sem_vec → core.forward
      → compact → concept_decoder(ids, compact) → logits[B,S-1,vocab]

    deep=False（默认）持真实组件引用——用于捕获/回注；
    deep=True 深拷贝组件——用于压缩训练副本（避免污染真实组件）。
    """

    def __init__(self, bridge: Any, core: Any, deep: bool = False):
        super().__init__()
        if deep:
            self._four_head = self._safe_deepcopy_module(bridge._four_head)
            self._core = self._safe_deepcopy_core(core)
        else:
            self._four_head = bridge._four_head
            self._core = core
        # [P381] 四头注意力兜底：如果是 None，创建一个简单的线性层代替
        if self._four_head is None:
            import torch.nn as nn
            _d = getattr(self._core, "entity_dim", 128)
            self._four_head = nn.Linear(_d, _d)
        self._vocab = int(getattr(getattr(core, "concept_decoder", None),
                                  "vocab_size", 2048))

    @staticmethod
    def _safe_deepcopy_module(module: Any) -> Any:
        """安全深拷贝任意 nn.Module：递归 detach 所有 tensor 属性（含非
        parameter/buffer 的包装张量，如 midline/intent_gate 中的视图张量），
        避免 'Only Tensors created explicitly by the user (graph leaves) support
        the deepcopy protocol' 错误。拷贝后不恢复 requires_grad（压缩副本
        不需要梯度，蒸馏/QAT 阶段会重新创建优化器）。"""
        if module is None:
            return None
        import io
        # 方式1：torch.save/load 克隆（比 copy.deepcopy 更宽容，不依赖 graph leaves）
        try:
            buffer = io.BytesIO()
            torch.save(module, buffer)
            buffer.seek(0)
            return torch.load(buffer, weights_only=False, map_location="cpu")
        except Exception as e:
            logger.warning("_safe_deepcopy_module 操作失败: %s", e)
        # 方式2：递归 detach 后 deepcopy（兜底）
        def _detach_all(obj):
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu().clone()
            if isinstance(obj, dict):
                return {k: _detach_all(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_detach_all(v) for v in obj)
            if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
                for k, v in list(obj.__dict__.items()):
                    if isinstance(v, torch.Tensor):
                        obj.__dict__[k] = v.detach().cpu().clone()
            return obj
        # 先 detach parameters/buffers
        for p in module.parameters():
            p.requires_grad_(False)
        for b in module.buffers():
            if b is not None:
                b.detach_()
        # 递归 detach 子模块的 __dict__ 中的 tensor
        for sub in module.modules():
            _detach_all(sub)
        return copy.deepcopy(module)

    @staticmethod
    def _safe_deepcopy_core(core: Any) -> Any:
        """深拷贝 core：剥离 OpenVINO 调度器引用后，用 torch.save/load 克隆
        （比 copy.deepcopy 更宽容，避免非 graph leaves 张量 deepcopy 失败）。"""
        dec = getattr(core, "concept_decoder", None)
        saved = {}
        if dec is not None:
            for _k in ("_ov_dispatcher", "_ov_wrapper"):
                if getattr(dec, _k, None) is not None:
                    saved[_k] = getattr(dec, _k)
                    object.__setattr__(dec, _k, None)
        try:
            import io
            buffer = io.BytesIO()
            torch.save(core, buffer)
            buffer.seek(0)
            return torch.load(buffer, weights_only=False, map_location="cpu")
        except Exception:
            # 兜底：detach 所有参数后 deepcopy
            for p in core.parameters():
                p.requires_grad_(False)
            for b in core.buffers():
                if b is not None:
                    b.detach_()
            return copy.deepcopy(core)
        finally:
            for _k, _v in saved.items():
                object.__setattr__(dec, _k, _v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, S, D] 语义特征 → logits [B, S-1, vocab]。"""
        attn_out, _ = self._four_head(x)                     # (B,S,D)
        sem_vec = attn_out.mean(dim=1)                       # (B,D)
        core = self._core
        fwd = core.forward(visual_feat=sem_vec.reshape(-1)[: core.entity_dim]
                           if sem_vec.numel() >= core.entity_dim
                           else sem_vec.reshape(-1))
        compact = fwd.get("compact")
        if compact is None:
            compact = fwd.get("prediction")
        batch = sem_vec.size(0)
        if compact.dim() == 1:
            compact = compact.unsqueeze(0).expand(batch, -1)
        ids = torch.zeros(batch, x.size(1) - 1, dtype=torch.long, device=x.device)
        # [P151修复] 兼容不同类型concept_decoder：LSTM返回tuple，freq_prob返回dict
        decoder_out = core.concept_decoder(ids, compact)
        if isinstance(decoder_out, dict):
            logits = decoder_out.get('logits')
        elif isinstance(decoder_out, (tuple, list)):
            logits = decoder_out[0]
        else:
            logits = decoder_out
        return logits


class IterativeCompressionPipeline:
    """智能核心迭代压缩管线（蒸馏→QAT→量化→入栈→验收 五环节闭环）。"""

    def __init__(self,
                 config_path: Optional[str] = None,
                 model_factory: Optional[Callable[[], torch.nn.Module]] = None,
                 device: Optional[str] = None):
        self._cfg_path = config_path or _CONFIG_PATH
        with open(self._cfg_path, "r", encoding="utf-8") as f:
            self._cfg = yaml.safe_load(f).get("iterative_compression", {}) or {}
        # 真实组件接入：配置驱动构建 factory（mlp 默认 / language_component 真实语言中枢）
        if model_factory is not None:
            self._model_factory = model_factory
            self._model_kind = "custom"
        else:
            self._model_factory, self._model_kind = self._build_factory()
        self._task = self._cfg.get(
            "task", "language" if self._model_kind == "language_component" else "mlp")
        self._quantizer = self._cfg.get("quantizer", "builtin") or "builtin"
        if device is None:
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            device = resolve_device_default(None, "training")
        self._device = device
        self._stack = self._init_stack()
        self._report: Dict[str, Any] = {"rounds": [], "status": "pending"}

    # ── 真实组件工厂（配置驱动，L8 降级） ──────────────────────────────
    def _build_factory(self) -> tuple:
        """按配置构建 model_factory：language_component=真实全脑 e2e 容器。

        [修复 2026-08-17 压缩架构对接] 原实现构建 SelfAssemblingModel
        （d_model=256/n_heads=8/n_layers=2/vocab=20000 硬编码）与真实全脑语言
        中枢（ModularAttention 128/4/1 + 概念解码器 2048）键结构/维度脱节，
        压缩真实权重必 strict load_state_dict 失败。改为构建与真实训练产物
        同构的 E2ECompressionContainer（四头+认知矩阵+概念解码器），维度从
        统一维度注册中心 ArchitectureDims 读取（与训练/装配三方同源，单一来源）。

        构建失败 → L8 降级默认 MLP（log warning 不中断）。
        """
        mf = self._cfg.get("model_factory", "mlp")
        if mf == "language_component":
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import (
                    E2ELanguageBridge,
                )
                from common.L4_1_models.matrix.core import CognitiveMatrixCore
                from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                _dims = ArchitectureDims.get_instance()
                d_model = int(getattr(_dims, "d_model", 128))
                d_k = int(getattr(_dims, "d_k", 0) or max(8, d_model // 4))
                n_heads = int(getattr(_dims, "num_heads", 4))
                n_layers = max(1, int(getattr(_dims, "num_layers", 1)))
                bridge = E2ELanguageBridge.get_instance()
                if getattr(bridge, "_four_head", None) is None:
                    bridge._init_four_head()  # noqa: SLF001 懒加载四头
                core = CognitiveMatrixCore.get_instance()
                vocab = int(getattr(getattr(core, "concept_decoder", None),
                                    "vocab_size", 2048))
                self._dims_hint = {"d_model": d_model, "d_k": d_k,
                                   "num_heads": n_heads, "num_layers": n_layers,
                                   "vocab_size": vocab}

                def _factory() -> torch.nn.Module:
                    return E2ECompressionContainer(bridge, core, deep=True)

                _factory()  # 预热验证可构建（失败 → 外层 L8 降级）
                logger.info("压缩对象: 真实全脑 e2e 容器（四头+矩阵+解码器, "
                            "d_model=%d heads=%d layers=%d vocab=%d）",
                            d_model, n_heads, n_layers, vocab)
                return _factory, "language_component"
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("language_component 构建失败，降级默认 MLP: %s",
                               str(e)[:80])
        return _default_model_factory, "mlp"

    # ── 世代栈 ─────────────────────────────────────────────────────────
    def _init_stack(self):
        from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack
        s = self._cfg.get("stack", {}) or {}
        return CognitiveWeightStack(
            max_generations=s.get("max_generations", 10),
            blend_method=s.get("blend_method", "weighted_sum"),
            alpha_decay=s.get("alpha_decay", 0.8),
        )

    def _push(self, state: Dict[str, Any], phase: str, bits: int, noise: float) -> int:
        return self._stack.push(
            state, phase=phase, loss=float(noise),
            metadata={"bits": bits, "noise": float(noise), "pipeline": "iterative_compression"},
        )

    # ── 量化（QAT fake-quant 与真实量化同算法） ───────────────────────
    def _quantize_tensor(self, w: torch.Tensor, bits: int) -> torch.Tensor:
        """量化→反量化（float 保持，供世代栈/推理兼容）。

        quantizer 扩展点（配置驱动，补丁24-预引转正）：
          - builtin（默认）：内置对称 min-max 量化
          - turboquant：TurboQuant 两阶段最优量化（PolarStateQuantizer 权重适配）
        QAT fake-quant 与真实量化走同一 _quantize_tensor，保证 QAT 有效性。
        """
        if bits >= 32:
            return w
        if getattr(self, "_quantizer", "builtin") == "turboquant":
            return self._quantize_tensor_turbo(w, bits)
        return self._quantize_tensor_builtin(w, bits)

    @staticmethod
    def _quantize_tensor_builtin(w: torch.Tensor, bits: int) -> torch.Tensor:
        """内置对称 min-max 量化→反量化。"""
        w = w.detach().float()
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().max().item()
        if scale == 0:
            return w
        scale = scale / qmax
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return q * scale

    # [P556 阶段2] 真量化能力：存储=真 int8（1 字节/参），计算时还原 = int8 域值
    @staticmethod
    def _quantize_tensor_real(w: torch.Tensor, bits: int) -> tuple:
        """真量化：返回 (int8 张量, scale)。存储真 int8，非 float 模拟。

        QAT fake-quant 与真实量化走同一量化算法（min-max 对称），本方法
        不反量化回 float——产物/交付保持 int8 真量化态（"压无可压"的存储层）。
        """
        w = w.detach().float()
        if bits >= 32:
            return w, 0.0
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().max().item()
        if scale == 0:
            return torch.zeros_like(w, dtype=torch.int8), 0.0
        sv = scale / qmax
        q = torch.clamp(torch.round(w / sv), -qmax, qmax).to(torch.int8)
        return q, sv

    def quantize_real(self, state: Dict[str, Any], bits: int) -> Dict[str, Any]:
        """state → 真 int8 量化态 {"q": int8, "scale": float}（交付/存储用）"""
        return {k: dict(zip(("q", "scale"),
                            self._quantize_tensor_real(v, bits)))
                for k, v in (state or {}).items()}

    @staticmethod
    def dequantize_real(qstate: Dict[str, Any]) -> Dict[str, Any]:
        """int8 量化态 → float 还原（内存栈/下游消费；分块反量化=正常低精度推理）"""
        out: Dict[str, Any] = {}
        for k, v in (qstate or {}).items():
            if isinstance(v, dict) and "q" in v:
                sv = float(v.get("scale") or 0.0)
                out[k] = (v["q"].float() * sv) if sv > 0 else v["q"].float()
            else:
                out[k] = v
        return out

    def _quantize_tensor_turbo(self, w: torch.Tensor, bits: int) -> torch.Tensor:
        """TurboQuant 权重适配：权重张量分块为 d 维向量 → PolarStateQuantizer
        两阶段最优量化（MSE 最优码本 + 范数保持）→ 反量化还原张量。

        复用 L3/L4 TurboQuant 现有实现（不重造轮子）；失败 L8 降级内置量化。
        量化器实例按 (d, bits, seed) 缓存（旋转矩阵+Lloyd 码本构建开销大，
        QAT 每步逐参数量化时复用避免重复构建）。
        """
        try:
            import numpy as np
            from common.L4_0_engines.research.turboquant.engine_core import (
                PolarStateQuantizer,
            )
            tq = self._cfg.get("turboquant", {}) or {}
            d = int(tq.get("vector_dim", 64))
            seed = int(tq.get("seed", 42))
            cache = getattr(self, "_turbo_cache", None)
            if cache is None:
                cache = self._turbo_cache = {}
            key = (d, bits, seed)
            quant = cache.get(key)
            if quant is None:
                quant = PolarStateQuantizer(d, bit_width=bits, seed=seed)
                cache[key] = quant
            orig = w.detach().cpu().float()
            flat = orig.reshape(-1).numpy()
            # 补零到 d 的整数倍（PolarQuant 要求 d 维向量）
            pad = (d - flat.size % d) % d
            if pad:
                flat = np.concatenate([flat, np.zeros(pad)])
            mat = flat.reshape(-1, d).astype(np.float32)
            pc = quant.compress(mat)
            rec = quant.decompress(pc)
            rec = rec.reshape(-1)[: orig.numel()].reshape(orig.shape)
            return torch.from_numpy(rec.astype(np.float32))
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.warning("TurboQuant 量化失败，降级内置对称量化: %s", str(e)[:80])
            return self._quantize_tensor_builtin(w, bits)

    def quantize(self, state: Dict[str, Any], bits: int) -> Dict[str, Any]:
        return {k: self._quantize_tensor(v, bits) for k, v in state.items()}

    # ── 任务适配（mlp 演示 / language 真实语言中枢 / e2e 全脑训练产物） ─────
    def _make_batch(self) -> tuple:
        """按任务生成 (x, y, vocab) 批次。"""
        if self._task == "language":
            lang = self._cfg.get("language", {}) or {}
            v = int(lang.get("vocab_size", 20000))
            sl = int(lang.get("seq_len", 32))
            b = int(lang.get("batch", 8))
            x = torch.randint(0, v, (b, sl), device=self._device)
            y = torch.randint(0, v, (b, sl), device=self._device)
            return x, y, v
        if self._task == "e2e":
            # e2e 容器：输入语义特征 [B,S,D]，输出 logits [B,S,vocab]
            # [P381] 维度全部从维度注册中心拿，不再读配置里的硬编码维度
            # 配置里只保留训练超参数（seq_len/batch），模型维度统一走注册中心
            e2e = self._cfg.get("e2e", {}) or {}
            try:
                from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                _dims = ArchitectureDims.get_instance()
                v = _dims.get_dim("core", "vocab_size", 2048)
                d = _dims.get_dim("four_head", "d_model", 128)
            except Exception:
                v = 2048
                d = 128
            sl = int(e2e.get("seq_len", 16))
            b = int(e2e.get("batch", 4))
            x = torch.randn(b, sl, d, device=self._device)
            y = torch.randint(0, v, (b, sl), device=self._device)
            return x, y, v
        x = torch.randn(16, 32, device=self._device)
        y = torch.randint(0, 32, (16,), device=self._device)
        return x, y, 32

    @staticmethod
    def _flatten_logits(out: torch.Tensor, vocab: int) -> torch.Tensor:
        """语言组件输出 [B, seq, vocab] → [-1, vocab]；MLP 输出直接返回。"""
        if out.dim() == 3:
            return out.reshape(-1, vocab)
        return out

    def _forward_loss(self, out: torch.Tensor, y: torch.Tensor, vocab: int) -> torch.Tensor:
        logits = self._flatten_logits(out, vocab)
        if out.dim() == 3 and logits.size(0) != y.reshape(-1).numel():
            # e2e 容器输出 S-1 位置（预测下一 token），目标对齐 y[:, 1:]（与
            # E2ELanguageBridge.compute_e2e_loss 语义一致）
            y = y[:, 1:]
        return torch.nn.functional.cross_entropy(logits, y.reshape(-1))

    def _compression_ratio(self, bits: int, orig_bits: int = 32) -> float:
        return orig_bits / bits if bits > 0 else 1.0

    # ── ① 本地蒸馏（C）────────────────────────────────────────────────
    def _distill_step(self, teacher_state: Dict[str, Any], bits: int) -> tuple:
        """本地 KD：教师=世代权重克隆；学生初始化为教师权重，KD 软标签训练。"""
        kd = self._cfg.get("kd", {}) or {}
        T = float(kd.get("temperature", 3.0))
        kd_w = float(kd.get("kd_weight", 9.0))
        steps = int(kd.get("distill_steps", 30))
        lr = float(self._cfg.get("qat", {}).get("lr", 1e-4))

        teacher = self._model_factory().to(self._device).eval()
        student = self._model_factory().to(self._device)
        teacher.load_state_dict(teacher_state)
        student.load_state_dict(teacher_state)  # student_scale=1.0 继承；<1 由工厂缩放架构
        opt = torch.optim.Adam(student.parameters(), lr=lr)

        loss_val = 0.0
        for _ in range(steps):
            x, y, vocab = self._make_batch()
            with torch.no_grad():
                t_out = teacher(x)
            s_out = student(x)
            t_logits = self._flatten_logits(t_out, vocab)
            s_logits = self._flatten_logits(s_out, vocab)
            # [C10 修复] 软目标 KL：forward 数值同原公式（batchmean ×T²），
            # backward 经 expm1/log1p 由 δ=(s−t)/T 直接算 q−p（arXiv 2610.31642 式(9)），
            # z_S=z_T 时梯度精确为零，消除 Softmax Cancellation 残留漂移。
            kd_loss = _stable_kd_loss(s_logits, t_logits, T)
            ce_loss = torch.nn.functional.cross_entropy(s_logits, t_logits.argmax(dim=-1))
            loss = kd_loss * kd_w + ce_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        logger.info("蒸馏完成: loss=%.4f", loss_val)
        return state, loss_val

    # ── ② QAT 训练（B）────────────────────────────────────────────────
    def _qat_step(self, state: Dict[str, Any], bits: int, fake_bits: int) -> tuple:
        """fake-quant 模拟训练：forward 前注入量化噪声（量化→反量化），backward 全精度。"""
        qat = self._cfg.get("qat", {}) or {}
        steps = int(qat.get("steps", 50))
        lr = float(qat.get("lr", 1e-4))

        model = self._model_factory().to(self._device)
        model.load_state_dict(state)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        loss_val = 0.0
        for _ in range(steps):
            x, y, vocab = self._make_batch()
            with torch.no_grad():
                for p in model.parameters():
                    p.data = self._quantize_tensor(p.data, fake_bits)  # 注入量化噪声
            out = model(x)
            loss = self._forward_loss(out, y, vocab)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        logger.info("QAT 完成: loss=%.4f", loss_val)
        return state, loss_val

    # ── ⑤ 精度验收 ────────────────────────────────────────────────────
    def _eval_noise(self, q_state: Dict[str, Any], base_state: Dict[str, Any]) -> float:
        """量化噪声 = ‖Q−G‖/‖G‖（相对误差）。"""
        num = den = 0.0
        for k, b in base_state.items():
            q = q_state.get(k)
            if q is None or b.numel() != q.numel():
                continue
            bf, qf = b.float(), q.float()
            num += torch.norm(qf - bf).item() ** 2
            den += torch.norm(bf).item() ** 2
        if den == 0:
            return 0.0
        return math.sqrt(num / den)

    # ── 主循环 ────────────────────────────────────────────────────────
    def compress_once(self, state: Dict[str, Any], bits: int) -> Dict[str, Any]:
        """单轮压缩：蒸馏→QAT→量化→验收（供全脑训练循环每 interval_steps 调用）。

        与 run() 的差异：不重建 foundation，直接用给定权重做一轮压缩，
        压缩态作为返回值供训练循环回注（G_r = Q_r 闭环），同时世代栈入栈。
        """
        max_retry = int((self._cfg.get("noise", {}) or {}).get("max_retry", 3))
        max_ratio = float((self._cfg.get("noise", {}) or {}).get("max_ratio", 0.1))
        # [P556 阶段2] QAT 位宽对齐：fake_quant_bits<=0 → 跟随目标位宽，
        # 消除"8 位模拟 4 位交付"的 QAT 失效（训练噪声与交付位宽脱节）
        fake_bits = int((self._cfg.get("qat", {}) or {}).get("fake_quant_bits", 0))
        qat_bits = bits if fake_bits <= 0 else fake_bits
        result: Dict[str, Any] = {"bits": bits,
                                  "compression_ratio": self._compression_ratio(bits)}
        try:
            s_state, distill_loss = self._distill_step(state, bits)
            q_state, qat_loss = self._qat_step(s_state, bits, qat_bits)
            q_state = self.quantize(q_state, bits)
            noise = self._eval_noise(q_state, state)
            retries = 0
            while noise > max_ratio and retries < max_retry:
                q_state, qat_loss = self._qat_step(q_state, bits, qat_bits)
                q_state = self.quantize(q_state, bits)
                noise = self._eval_noise(q_state, state)
                retries += 1
            # [P556 阶段2] 交付真 int8 量化态（存储=int8 常驻），float 还原仅供栈内消费
            q_state_int8 = self.quantize_real(q_state, bits)
            result.update({"state": q_state, "state_int8": q_state_int8,
                           "noise": noise, "qat_retries": retries,
                           "qat_bits_used": qat_bits,
                           "distill_loss": distill_loss, "qat_loss": qat_loss})
            gen = self._push(q_state, phase="train_compress", bits=bits, noise=noise)
            result["generation"] = gen
            result["status"] = "ok"
            self._report["rounds"].append(result)
            logger.info("单轮压缩完成: bits=%d noise=%.4f gen=%d qat_bits=%d",
                        bits, noise, gen, qat_bits)
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.warning("单轮压缩失败（L8 降级）: %s", e)
            result["status"] = "failed"
            result["error"] = str(e)
        return result

    def run(self) -> Dict[str, Any]:
        """执行迭代压缩闭环。"""
        bit_widths = [int(b) for b in (self._cfg.get("bit_widths", [8, 4, 2]) or [8, 4, 2])]
        rounds = int(self._cfg.get("rounds", len(bit_widths)))
        max_retry = int((self._cfg.get("noise", {}) or {}).get("max_retry", 3))
        max_ratio = float((self._cfg.get("noise", {}) or {}).get("max_ratio", 0.1))
        # [P556 阶段2] QAT 位宽跟随目标位宽（fake_quant_bits<=0 时）
        fake_bits = int((self._cfg.get("qat", {}) or {}).get("fake_quant_bits", 0))

        # G0：初始世代（foundation）
        base_model = self._model_factory().to(self._device)
        G = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        self._push(G, phase="foundation", bits=32, noise=0.0)
        logger.info("初始世代入栈 g1（foundation, 32-bit）")

        for r in range(1, rounds + 1):
            bits = bit_widths[min(r - 1, len(bit_widths) - 1)]
            entry: Dict[str, Any] = {"round": r, "bits": bits,
                                     "compression_ratio": self._compression_ratio(bits)}
            try:
                # ① 蒸馏压缩（C）
                s_state, distill_loss = self._distill_step(G, bits)
                entry["distill_loss"] = distill_loss
                # ② QAT 训练（B）——[P556 阶段2] QAT 位宽跟随目标位宽
                qat_bits = bits if fake_bits <= 0 else fake_bits
                q_state, qat_loss = self._qat_step(s_state, bits, qat_bits)
                entry["qat_loss"] = qat_loss
                entry["qat_bits_used"] = qat_bits
                # ③ 量化（A）
                q_state = self.quantize(q_state, bits)
                # ⑤ 验收：噪声超阈值回 QAT 重试
                noise = self._eval_noise(q_state, G)
                retries = 0
                while noise > max_ratio and retries < max_retry:
                    q_state, qat_loss = self._qat_step(q_state, bits, qat_bits)
                    q_state = self.quantize(q_state, bits)
                    noise = self._eval_noise(q_state, G)
                    retries += 1
                entry["noise_ratio"] = noise
                entry["qat_retries"] = retries
                # ④ 世代入栈
                gen = self._push(q_state, phase=f"compress_r{r}", bits=bits, noise=noise)
                entry["generation"] = gen
                entry["status"] = "ok"
                G = q_state
                logger.info("round %d 完成: bits=%d noise=%.4f gen=%d qat_bits=%d",
                            r, bits, noise, gen, qat_bits)
            except Exception as e:  # noqa: BLE001 — L8 降级：单环节失败跳过继续
                logger.warning("round %d 失败（L8 降级）: %s", r, e)
                entry["status"] = "failed"
                entry["error"] = str(e)
            self._report["rounds"].append(entry)

        self._report["status"] = "ok"
        self._report["total_generations"] = len(self._stack._generations)  # noqa: SLF001
        self._save()
        self._evict_stack_memory()  # [P866] 世代已 delta 落盘，弃栈内历史代权重（磁盘真源）
        self._write_report()
        return self._report

    # ── 世代栈内存释放（[P883] 磁盘真源定案，2026-10-27） ─────────────
    def _evict_stack_memory(self) -> None:
        """世代已 delta 落盘（磁盘真源），释放栈内历史代全量权重防内存打穿。

        背景：g1-gN 全量 state_dict 驻留栈内（每代数 GB），与训练装配叠加打穿
        31.4GB 物理内存（P866 两次原生崩溃 0xC06D007F 实证）；P883 已定案消费端
        走 load_from_disk 磁盘懒加载。此处保留最新代 weights（latest()/blend 可消费），
        历史代置空释放。失败 L8 跳过不阻断。
        """
        try:
            gens = getattr(self._stack, "_generations", [])
            evicted = 0
            for gen in list(gens)[:-1]:
                w = getattr(gen, "weights", None)
                if isinstance(w, dict) and w:
                    gen.weights = {}
                    evicted += 1
            if evicted:
                logger.info("世代栈内存释放: %d 代历史权重已弃（磁盘真源在 %s）",
                            evicted, self._cfg.get("output", {}).get("dir", "data/weights/intelligent_core"))
        except Exception as e:  # noqa: BLE001 — L8 自护
            logger.warning("世代栈内存释放失败（L8 跳过）: %s", e)

    # ── 持久化 ────────────────────────────────────────────────────────
    def _save(self) -> None:
        out_dir = PROJECT_ROOT / (self._cfg.get("output", {}) or {}).get(
            "dir", "data/weights/intelligent_core")
        s = self._cfg.get("stack", {}) or {}
        n = self._stack.save_to_disk(
            str(out_dir),
            storage_mode=s.get("storage_mode", "delta"),
            delta_dtype=s.get("delta_dtype", "float16"),
        )
        logger.info("世代栈落盘: %s（%d 代）", out_dir, n)

    def _write_report(self) -> None:
        rep_path = PROJECT_ROOT / (self._cfg.get("output", {}) or {}).get(
            "report", "data/cache/iterative_compression_report.json")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(self._report, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        logger.info("压缩报告落盘: %s", rep_path)

    # ── 恢复（供推理端/意识上传） ─────────────────────────────────────
    def restore_latest(self) -> Dict[str, Any]:
        """从落盘目录恢复最新智能核世代（state_dict）。"""
        from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack
        out_dir = PROJECT_ROOT / (self._cfg.get("output", {}) or {}).get(
            "dir", "data/weights/intelligent_core")
        stack = CognitiveWeightStack.load_from_disk(str(out_dir))
        latest = stack.latest()
        return latest.weights if latest else {}

    def report(self) -> Dict[str, Any]:
        return self._report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s [%(name)s] %(message)s")
    pipe = IterativeCompressionPipeline()
    rep = pipe.run()
    print(json.dumps(rep, ensure_ascii=False, indent=2))







