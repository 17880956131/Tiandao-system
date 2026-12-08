# -*- coding: utf-8 -*-
"""
训练→世代快照（训练侧世代叠加闭环）— Phase 10-补丁4 P0-1

审计实锤（Phase 10-补丁3）：training_engine._generational_stack 存在但后台训练
走临时脚本（E2ELanguageBridge）绕过 → 训练不产生世代快照，"训练→世代"链条
当前未实际运行。

本模块：复用 CognitiveWeightStack（不重造），把训练产出（四头/矩阵/全局意识态
权重）push 为世代快照，保留世代（L24/L31），认知梯度=相邻世代差（L25/L27）、
方向余弦（L27）可算——迭代世代叠加从"种子链路"扩展到"训练链路"。

边界：
  - 本模块只做"训练产物→世代快照"薄封装，无训练引擎（L16）
  - 快照落盘 data/training_cache/generations/（可审计）
  - L8：权重提取任一键失败 → 跳过该键，不 crash
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("TrainingGenerationStack")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))),
    "configs", "training_generation.yaml",
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))


def _load_config() -> Dict[str, Any]:
    # [2026-10-01 P327 修复] 优先走配置路由（routes.yaml 已注册 training_generation
    #   → services/training/unified/training_generation.yaml v1.2.0 full 模式）。
    #   此前硬编码根 configs/training_generation.yaml（不存在）→ 世代栈全默认 delta，
    #   v1.2.0（storage_mode: full）永远读不到，世代快照按错误模式落盘。
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        data = load_yaml_config("training_generation", required=False)
        if data is not None:
            return (data.get("training_generation", {}) or {})
    except Exception as e:
        logger.warning("训练世代配置路由加载失败（回退旧路径）: %s", e)
    # 兜底：旧硬编码路径（兼容历史部署，不删除）
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("training_generation", {}) or {})
    except Exception as e:
        logger.warning("训练世代配置加载失败（用缺省）: %s", e)
    return {}


class TrainingGenerationStack(BaseSingleton):
    """训练→世代快照（单例，复用 CognitiveWeightStack）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.max_generations = int(cfg.get("max_generations", 5))
        # [v1.1.0] 存储模式：full=每代全量 / delta=baseline+相邻差稀疏（越往后越薄）
        self.storage_mode = str(cfg.get("storage_mode", "delta"))
        self.delta_threshold = float(cfg.get("delta_threshold", 1e-5))
        # [P48-R20] 世代落盘量化位宽（int8 对称 min-max；0/None/缺省=不量化或默认8）。世代=周期末全量。
        # [P805 修复 L77 bug] 原 `int(cfg.get("quantization_bits",8) or 8)`：0 是 falsy，
        # `0 or 8 == 8`，导致"不量化"配置无法表达（永远走量化）。修复语义：
        #   - 缺省（未配置）→ 8（保持历史默认行为不变）
        #   - 显式 0 / false / null → None（走 L273 非量化分支）
        #   - 显式 >=8（如 8）→ 该位宽（int8 量化）
        q = cfg.get("quantization_bits", 8)
        self.quantization_bits = None if (q is None or int(q) == 0) else int(q)
        # [P358] 稀疏剪裁是必须项——剪掉 |w| 最小的 X%（magnitude pruning）
        self.sparsity_prune_ratio = float(cfg.get("sparsity_prune_ratio", 0.2))
        # [P1050 权重存储契约] 唯一权重根 = data/weights；旧 data/generations 第二根
        # 已并入 data/weights。save_dir 仅用于历史 delta/重建元数据，权重本体统一走
        # data/weights/shards 的 .nshard（见 weight_save_contract）。
        save_dir = cfg.get("save_dir", "data/weights/generations/training_generation/")
        self._legacy_dir = os.path.join(_PROJECT_ROOT, "data/cache/generations/")
        self.save_dir = save_dir if os.path.isabs(save_dir) \
            else os.path.join(_PROJECT_ROOT, save_dir)
        if not self.enabled:
            self.failed_reason = "training_generation.enabled=false（L8 降级）"
            logger.warning("训练世代栈未启用（配置关闭）")
            return
        try:
            from common.L2_0_tools.modeling.weights.cognitive_stack import (
                CognitiveWeightStack,
            )
            self._stack = CognitiveWeightStack(max_generations=self.max_generations)
        except Exception as e:
            self.failed_reason = f"世代栈不可用: {e}"
            logger.warning("训练世代栈: %s", self.failed_reason)
            return
        os.makedirs(self.save_dir, exist_ok=True)
        self._prev_full: Optional[Dict[str, Any]] = None  # delta 模式：上一代全量（计算相邻差）
        self._call_stats: Dict[str, int] = {
            "push": 0, "capture": 0, "gradient": 0,
            "full_saved": 0, "delta_saved": 0,
        }
        self.ok = True
        logger.info("训练世代栈激活: max=%d save=%s mode=%s thresh=%.1e",
                    self.max_generations, self.save_dir,
                    self.storage_mode, self.delta_threshold)
        # [P684] 加载证据日志：实证走新结构主路径（读取 shard 清单/切片数，不静默）
        try:
            import glob as _g
            _shards = _g.glob(os.path.join(self.save_dir, "**", "*.pt"), recursive=True)
            logger.info("[P684] 世代主路径加载: dir=%s shard_count=%d 文件=%s",
                        self.save_dir, len(_shards),
                        [os.path.basename(x) for x in sorted(_shards)][:8])
        except Exception as _e:  # noqa: BLE001
            logger.warning("[P684] 世代主路径清单读取失败: %s", _e)

    # ── 训练产物提取（E2E 训练三来源，L8 单键缺失跳过） ──

    @staticmethod
    def _detach(v: Any) -> Any:
        if hasattr(v, "detach"):
            return v.detach().clone()
        return v

    def capture_training_outputs(self, bridge: Any, core: Any,
                                 gs: Any) -> Dict[str, Any]:
        """提取训练产物权重：四头 state_dict + 矩阵 state_dict + 全局意识态"""
        self._call_stats["capture"] += 1
        result: Dict[str, Any] = {}
        # 四头（E2ELanguageBridge._four_head）
        try:
            if bridge is not None and hasattr(bridge, "_four_head"):
                fh = getattr(bridge._four_head, "state_dict", None)
                if fh is not None:
                    for k, v in fh().items():
                        result[f"four_head.{k}"] = self._detach(v)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 四头提取失败(跳过): %s", e)
        # 认知意识矩阵
        try:
            if core is not None and hasattr(core, "state_dict"):
                for k, v in core.state_dict().items():
                    result[f"matrix.{k}"] = self._detach(v)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 矩阵提取失败(跳过): %s", e)
        # 全局意识态（state_vec/hamiltonian/input_proj）
        try:
            if gs is not None:
                if hasattr(gs, "_state_vec_param"):
                    result["gs.state_vec"] = self._detach(gs._state_vec_param)
                if hasattr(gs, "_hamiltonian_param"):
                    result["gs.hamiltonian"] = self._detach(gs._hamiltonian_param)
                ip = getattr(gs, "_input_proj", None)
                if ip is not None:
                    result["gs.input_proj.weight"] = self._detach(ip.weight)
                    result["gs.input_proj.bias"] = self._detach(ip.bias)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 全局意识态提取失败(跳过): %s", e)
        # 感知编码器 + 融合投影（R4 预引：地形 D1/D2 轴解锁——感知链路入世代快照）
        # 否则感知编码器不随训练世代保存，认知地形"环境响应/状态自指"轴恒低维。
        try:
            if bridge is not None:
                encs = getattr(bridge, "_percept_encoders", None) or {}
                _pkeys = getattr(bridge, "_PERCEPT_MODAL_KEYS",
                                 ("vision", "audio", "touch"))
                for name, enc in encs.items():
                    if name not in _pkeys:
                        continue  # [容器化] 跳过 proj/auto_blocks（proj 下方单独捕获）
                    sd = getattr(enc, "state_dict", None)
                    if sd is None:
                        continue
                    for k, v in sd().items():
                        result[f"percept.{name}.{k}"] = self._detach(v)
                proj = getattr(bridge, "_percept_proj", None)
                if proj is not None and hasattr(proj, "state_dict"):
                    for k, v in proj.state_dict().items():
                        result[f"percept.proj.{k}"] = self._detach(v)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 感知编码器捕获失败(跳过): %s", e)
        return result

    # [预引转正] 可解释调节/预测函数捕获（KAN 样条系数 → 世代快照）
    def capture_spline_functions(self, brainstem: Any = None,
                                 world_model_kan: Any = None) -> Dict[str, Any]:
        """提取可解释函数（KAN 样条系数）作世代快照权重——"调节/预测规律演化"可度量

        来源：脑干 RAS/脑桥/延髓（BrainstemRegulator.*_k 样条层）+ 世界模型预测
        （KanWorldModelBackend.layers）。L8：任一源不可用 → 跳过该源不 crash。
        """
        import numpy as np
        import torch
        result: Dict[str, Any] = {}
        try:
            if brainstem is not None:
                for name in ("ras_k", "pons_k", "medulla_k"):
                    layer = getattr(brainstem, name, None)
                    if layer is not None:
                        result[f"spline.brainstem.{name}"] = torch.from_numpy(
                            np.asarray(layer.coef, dtype=np.float32).copy())
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 脑干样条捕获失败(跳过): %s", e)
        try:
            if world_model_kan is not None:
                layers = getattr(world_model_kan, "layers", None) or []
                for i, layer in enumerate(layers):
                    result[f"spline.wm.{i}.coef"] = torch.from_numpy(
                        np.asarray(layer.coef, dtype=np.float32).copy())
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代: 世界模型样条捕获失败(跳过): %s", e)
        return result

    # ── 世代 push ──

    def push_training_generation(self, name: str, weights: Dict[str, Any],
                                 loss: float = 0.0,
                                 metadata: Optional[Dict[str, Any]] = None) -> int:
        """训练产出 → 世代快照（逐代 push，保快照 L24/L31）"""
        if not self.ok:
            return 0
        clean = {k: self._detach(v) for k, v in (weights or {}).items()
                 if v is not None}
        if not clean:
            logger.warning("训练世代: 权重为空，未 push")
            return 0
        meta = dict(metadata or {})
        # [2026-10-09 训练推理循环] 跨进程世代号对齐：内存栈冷启动
        # _current_gen=0 → push 得 gen=1，会覆盖磁盘同名世代文件（如
        # gen_001_system_core_language_full.pt 4.1GB 被 34.1MB 覆盖事故）。
        # push 前把内存计数对齐到磁盘最大 gen 号（文件名解析，不读大文件）。
        try:
            import glob as _glob
            import re as _re
            _disk_max = 0
            for _f in _glob.glob(os.path.join(self.save_dir, "gen_*.pt")):
                _m = _re.search(r"gen_(\d+)", os.path.basename(_f))
                if _m:
                    _disk_max = max(_disk_max, int(_m.group(1)))
            _cur = getattr(self._stack, "_current_gen", 0)
            if _disk_max >= _cur:
                self._stack._current_gen = _disk_max
        except Exception as e:
            logger.warning("push_training_generation 操作失败: %s", e)
        gen = self._stack.push(weights=clean, phase=f"train_{name}",
                               loss=float(loss), metadata=meta)
        # [v1.1.0] 薄世代存储：delta 模式存相邻差（越往后越薄），full 模式存全量
        if self.storage_mode == "delta" and self._prev_full is not None:
            self._save_snapshot_delta(gen, name, clean, self._prev_full, loss)
        else:
            self._save_snapshot_full(gen, name, clean, loss)
        self._prev_full = clean
        self._call_stats["push"] += 1
        logger.info("训练世代 push: g%d (train_%s, %d 键, loss=%.4f, mode=%s)",
                    gen, name, len(clean), loss, self.storage_mode)
        return gen

    def _save_snapshot_full(self, gen: int, name: str, weights: Dict[str, Any],
                            loss: float) -> None:
        """[P48-R20] 周期末世代落盘：full + 可选 int8 对称量化压缩（远低于 500MB 上限）
        存储格式：量化时 weights 值为 {"q": int8 tensor, "scale": float}，重建时反量化。
        L8：量化失败 → 降级原 full 落盘（不 crash）。
        [2026-10-10 切片机制自动消费] 量化后单世代 >500MB（bridge 全量含 896MB 级
        embedding/lm_head，int8 后仍 ~1GB）→ 自动分片保存到 gen_{gen:03d}_{name}_full/
        子目录（part_*.pt，每 part ≤500MB）；≤500MB 保持原单文件（兼容旧路径）。
        加载侧 reconstruct_weights 分片优先、单文件回退——"世代切片储存"从设计变自动执行。
        """
        self._call_stats["full_saved"] += 1
        try:
            import torch
            path = os.path.join(self.save_dir, f"gen_{gen:03d}_{name}_full.pt")
            stored, mode, qbits = weights, "full", 0
            if self.quantization_bits and self.quantization_bits >= 8:
                try:
                    qbits = self.quantization_bits
                    qmax = 2 ** (qbits - 1) - 1
                    quant: Dict[str, Any] = {}
                    for k, v in weights.items():
                        if not hasattr(v, "float"):
                            quant[k] = v  # 非张量（标量/元数据）原样保留
                            continue
                        w = v.detach().float()
                        # [2026-10-08 修复] 空张量（numel=0，如未初始化的可训练头）会令
                        # w.abs().max() 抛 "Expected reduction dim" → 整个世代量化降级
                        # full（4.1GB）。空张量原样零量化跳过。
                        if w.numel() == 0:
                            quant[k] = {"q": torch.zeros_like(w, dtype=torch.int8),
                                        "scale": 0.0}
                            continue
                        # [P358] 稀疏剪裁（必须项）：剪掉 |w| 最小的 X%
                        if self.sparsity_prune_ratio > 0 and w.numel() > 100:
                            _kth = int(w.numel() * self.sparsity_prune_ratio)
                            if _kth > 0:
                                _flat = w.abs().flatten()
                                _thresh = torch.kthvalue(_flat, _kth).values.item()
                                w = w * (w.abs() > _thresh).float()
                        scale = w.abs().max().item()
                        if scale == 0:
                            quant[k] = {"q": torch.zeros_like(w, dtype=torch.int8),
                                        "scale": 0.0}
                        else:
                            sv = scale / qmax
                            q = torch.clamp(torch.round(w / sv), -qmax, qmax)
                            # [P358] 稀疏度>30% 时存稀疏格式（索引+值），否则存 dense int8
                            _nz = q != 0
                            if _nz.sum().item() < q.numel() * 0.7:
                                quant[k] = {"idx": _nz.nonzero(),
                                            "val": q[_nz].to(torch.int8),
                                            "shape": list(q.shape),
                                            "scale": sv, "sparse": True}
                            else:
                                quant[k] = {"q": q.to(torch.int8), "scale": sv, "sparse": False}
                    stored, mode = quant, f"full_quant{qbits}"
                except Exception as _qe:  # noqa: BLE001 — L8 降级原 full
                    logger.warning("世代量化降级(原 full): %s", _qe)
                    stored, mode, qbits = weights, "full", 0
            # [P1050 权重存储契约] 唯一保存入口：无论体积，一律走 .nshard（data/weights/
            # shards），废弃 part_*.pt 与本地 torch.save 权重路径。用全量 weights 落盘，
            # 由 WeightSharder 自行按 500MB 切分；save_dir 仅作历史元数据，不再写权重。
            from common.L4_0_engines.infra.storage.weight_save_contract import (
                save_contract_state_dict,
            )
            save_contract_state_dict(
                f"training_generation_{name}",
                weights,
                step=gen,
                loss=float(loss),
                extra_meta={
                    "gen": gen, "name": name, "mode": mode,
                    "quantization_bits": qbits,
                },
            )
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代全量快照落盘失败(继续): %s", e)

    # ── [2026-10-10] 世代切片机制（自动消费） ──────────────────
    # 设计（用户定义 + P48R2）：一个世代 = 一个 epoch 末整体权重，int8 量化压缩后
    # 仍可能 >500MB（bridge 全量 1GB 级）→ 自动切成多个 ≤500MB 分片储存，
    # 世代加载时按分片合并重建。"切片储存/世代加载"由此真正自动执行，不再
    # 依赖手工切片脚本；超限世代不再是 GB 级单文件（上传/加载/校验都受困）。

    _gen_part_limit = 500 * 1024 * 1024  # 一个分片 ≤500MB

    def _estimate_stored_bytes(self, stored: Dict[str, Any]) -> int:
        """预估量化后世代 payload 字节（q/val/idx 张量 + 元数据），决定是否分片"""
        total = 0
        for v in stored.values():
            if isinstance(v, dict):
                for _sub in v.values():
                    total += _sub.nbytes if hasattr(_sub, "nbytes") else 64
            elif hasattr(v, "nbytes"):
                total += v.nbytes
            else:
                total += 64  # 标量/元数据
        return total

    def _save_full_sharded(self, gen: int, name: str, stored: Dict[str, Any],
                           loss: float, mode: str, qbits: int) -> None:
        """[P1050 已废弃·转发 shim] 不再写 part_*.pt。

        历史上本方法把世代快照直接 torch.save 成 part_*.pt，绕过 WeightSharder。
        现统一转发到权重存储契约（.nshard + registry）。注意：``stored`` 可能是
        int8 量化字典（{"q"/"idx"/"scale"}），这类非裸张量条目无法直接还原，故
        仅转发裸张量/ndarray 条目；调用方应在量化前用全量 weights 直接调用
        save_contract_state_dict（_save_snapshot_full 已按此改造）。
        """
        import numpy as _np

        logger.warning(
            "_save_full_sharded 已废弃（P1050 存储契约），转发 .nshard 入口，"
            "不再产生 part_*.pt: g%d %s", gen, name)
        tensors = {
            k: v for k, v in (stored or {}).items()
            if hasattr(v, "detach") or isinstance(v, _np.ndarray)
        }
        if not tensors:
            logger.warning(
                "转发 shim 无裸张量条目（量化字典需在量化前走全量入口），跳过: g%d %s",
                gen, name)
            return
        from common.L4_0_engines.infra.storage.weight_save_contract import (
            save_contract_state_dict,
        )
        save_contract_state_dict(
            f"training_generation_{name}",
            tensors,
            step=gen,
            loss=float(loss),
            extra_meta={
                "gen": gen, "name": name, "mode": mode,
                "quantization_bits": qbits, "forwarded_from": "_save_full_sharded",
            },
        )

    @staticmethod
    def _dequant_weights(raw: Dict[str, Any]) -> Dict[str, Any]:
        """世代权重反量化（full_quant/稀疏格式 → float）。分片与单文件共用。

        [P680] QAT 语义守卫：本方法仅限推理/导出/兼容展示路径调用。
        训练侧（可训练量化世代=QAT）加载 quant8 切片后**直接可训练、梯度可反传**，
        不经过本反量化前置；与 DeepSeek GGUF 推理只读量化严格区分。
        """
        import torch
        out: Dict[str, Any] = {}
        for k, v in raw.items():
            # [P48-R20] full_quant：反量化 {"q": int8, "scale": float} → float
            if isinstance(v, dict) and v.get("sparse") is True:
                # [P358] 稀疏格式反解：{"idx", "val", "shape", "scale"} → dense float
                # [2026-10-09 修复] 原实现只支持 1-2D 索引（dense[idx0, idx1]），
                # 四头注意力等多维权重（3D+）反解崩 IndexError → 世代重建失败，
                # "量化→反量化→再训练"循环断在重建层。改通用索引展开。
                sv = float(v.get("scale") or 0.0)
                shape = tuple(v["shape"])
                # [resume设备迁移修复] 引擎装配期 torch 默认设备被设为 xpu，
                # torch.zeros 不带 device 会建在 xpu，而 idxs/val 经
                # map_location="cpu" 加载在 cpu → 原地赋值跨设备崩溃。
                # 显式 device="cpu"，使稀疏反解产物恒在 cpu（出口恒 CPU 约定）。
                dense = torch.zeros(shape, dtype=torch.float32, device="cpu")
                if sv > 0:
                    idxs = v["idx"]  # (n, ndim)
                    if hasattr(idxs, "to"):
                        idxs = idxs.to("cpu")
                    _val = v["val"]
                    if hasattr(_val, "to"):
                        _val = _val.to("cpu").to(torch.float32)
                    else:
                        _val = _val.to(torch.float32)
                    if idxs.shape[1] == 1:
                        dense[idxs[:, 0]] = _val * sv
                    else:
                        dense[tuple(idxs.T.tolist())] = _val * sv
                out[k] = dense
            elif isinstance(v, dict) and "q" in v:
                sv = float(v.get("scale") or 0.0)
                out[k] = (v["q"].to(torch.float32) * sv) if sv > 0 \
                    else torch.zeros_like(v["q"], dtype=torch.float32)
            elif hasattr(v, "clone"):
                out[k] = v.clone()
            else:
                out[k] = v
        return out

    def _save_snapshot_delta(self, gen: int, name: str,
                             weights: Dict[str, Any],
                             prev_weights: Dict[str, Any],
                             loss: float) -> None:
        """薄世代：只存相邻差 delta（|Δ|>阈值稀疏化），越往后越薄"""
        self._call_stats["delta_saved"] += 1
        delta: Dict[str, Any] = {}
        total_elems = 0
        kept_elems = 0
        for k, v in weights.items():
            p = prev_weights.get(k)
            if p is None or p.shape != v.shape:
                delta[k] = self._detach(v)  # 新键 → 全量
                kept_elems += v.numel()
                total_elems += v.numel()
                continue
            d = v.float() - p.float()
            total_elems += d.numel()
            mask = d.abs() > self.delta_threshold
            kept = d[mask]
            if kept.numel() == 0:
                continue  # 该键无显著变化 → 不存
            delta[k] = {"idx": mask.nonzero(), "val": self._detach(kept)}
            kept_elems += kept.numel()
        if not delta:
            logger.info("训练世代 g%d: 相对上一代无显著变化，跳过落盘", gen)
            return
        sparse_ratio = kept_elems / max(total_elems, 1)
        try:
            import torch
            path = os.path.join(self.save_dir, f"gen_{gen:03d}_{name}_delta.pt")
            torch.save({"gen": gen, "name": name, "loss": loss, "mode": "delta",
                        "delta": delta, "sparse_ratio": round(sparse_ratio, 6),
                        "threshold": self.delta_threshold}, path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("训练世代 delta 快照落盘失败(继续): %s", e)

    # [v1.1.0] 薄世代重建：baseline + Σ delta → 全量（验证用，可审计）
    def reconstruct_weights(self, up_to_gen: int) -> Dict[str, Any]:
        """重建指定世代全量权重（baseline + 按序应用各代 delta）

        [2026-10-10 切片机制自动消费] 分片优先：gen_*_full/ 子目录（part_*.pt，
        单世代切多片 ≤500MB）→ 合并反量化；无分片回退旧单文件 *_full.pt。
        """
        import glob
        import torch
        full: Dict[str, Any] = {}
        base_gen = 0
        # 分片优先：世代子目录 gen_{gen:03d}_{name}_full/part_*.pt
        for d in sorted(glob.glob(os.path.join(self.save_dir, "gen_*_full"))):
            if not os.path.isdir(d):
                continue
            parts = sorted(glob.glob(os.path.join(d, "part_*.pt")))
            if not parts:
                continue
            first = torch.load(parts[0], map_location="cpu", weights_only=False)
            g = first.get("gen")
            if not isinstance(g, int):  # [P274] 非标准世代文件跳过
                continue
            if g <= up_to_gen and g > base_gen:
                raw: Dict[str, Any] = {}
                for p in parts:
                    pd = torch.load(p, map_location="cpu", weights_only=False)
                    raw.update(pd.get("weights", {}))
                full = self._dequant_weights(raw)
                base_gen = g
        # 单文件回退：旧世代/小世代（gen_*_full.pt）
        for f in sorted(glob.glob(os.path.join(self.save_dir, "*_full.pt"))):
            d = torch.load(f, map_location="cpu", weights_only=False)
            g = d.get("gen")
            if not isinstance(g, int):  # [P274] 非标准世代文件（无 gen 键）跳过，不阻断热切换
                continue
            if g <= up_to_gen and g > base_gen:
                raw = d.get("weights", {})
                full = self._dequant_weights(raw)
                base_gen = g
        if not full:
            return {}
        for f in sorted(glob.glob(os.path.join(self.save_dir, "*_delta.pt"))):
            d = torch.load(f, map_location="cpu", weights_only=False)
            g = d.get("gen")
            if not isinstance(g, int):  # [P274] 非标准世代文件跳过
                continue
            if g <= up_to_gen and g > base_gen:
                for k, sp in (d.get("delta") or {}).items():
                    if isinstance(sp, dict):  # 稀疏 delta：应用 idx/val
                        t = full.get(k)
                        if t is None:
                            continue
                        full[k] = t.clone()
                        idxs = sp["idx"]  # (n, ndim)
                        val = sp["val"]  # (n,)
                        # [resume设备迁移修复] full[k] 在 cpu，稀疏 delta 的 idxs/val
                        # 可能残留 xpu → 原地 += 前显式迁 cpu，避免混合设备 RuntimeError。
                        if hasattr(idxs, "to"):
                            idxs = idxs.to("cpu")
                        if hasattr(val, "to"):
                            val = val.to("cpu")
                        if idxs.shape[0] == 1:
                            full[k][tuple(int(i) for i in idxs[0])] += val[0]
                        else:
                            full[k][tuple(idxs.T.tolist())] += val
                    else:  # 新键全量
                        full[k] = sp.clone()
        # [resume设备迁移修复] 出口显式归一化恒 CPU：原"重建后恒 cpu"只是隐式约定
        # （torch.load(map_location="cpu")），但若世代文件残留 xpu 张量混入出口，注入
        # 运行实例（bridge/core 在 xpu）时裸 copy_/load_state_dict 会跨设备报
        # "Expected all tensors to be on the same device"。此处显式保证出口全在 cpu，
        # 注入方再按目标参数设备统一迁移（_apply_compatible / gs 子路径），杜绝混合设备操作。
        for _k, _v in full.items():
            if (hasattr(_v, "to") and hasattr(_v, "device")
                    and _v.device != torch.device("cpu")):
                full[_k] = _v.to("cpu")
        return full

    # ── 认知梯度（L25/L27，委托 stack 不重造） ──

    def cognitive_gradient(self, gen_from: int = -2,
                           gen_to: int = -1) -> Dict[str, Any]:
        self._call_stats["gradient"] += 1
        if not self.ok:
            return {}
        return self._stack.cognitive_gradient(gen_from, gen_to)

    def gradient_norm(self) -> float:
        if not self.ok:
            return 0.0
        return self._stack.gradient_norm()

    def gradient_direction_cosine(self) -> float:
        """两组相邻梯度间的方向余弦（L27）；世代 <3 时不可算 → 0.0（L8 不 crash）"""
        if not self.ok or self.generation_count() < 3:
            return 0.0
        return self._stack.gradient_direction_cosine()

    # ── [P807] 世代间目标向量距离（认知损失度量） ──────────────────────────
    # push 时在 metadata["p807_target_vector"] 记录本世代生效的 loss_weight 查表行；
    # 相邻世代目标向量的 L2 差范数 + 余弦 = "目标是否跃迁" 的可观测指纹
    # （与方向余弦 P804/P805 并列：目标变化时两指标同时出现可观测差异）。

    def target_vector_distance(self) -> Dict[str, float]:
        """相邻世代目标向量的 L2 距离 + 余弦相似度（纯读 metadata，不碰权重张量）。

        Returns:
            {"norm": float, "cosine": float, "ok": bool, "keys": [...]}.
            世代<2 / 无目标向量记录 → ok=False, norm=0.0, cosine=1.0（L8 不 crash）。
        """
        if not self.ok:
            return {"norm": 0.0, "cosine": 1.0, "ok": False, "keys": []}
        snaps = self.snapshots()
        if len(snaps) < 2:
            return {"norm": 0.0, "cosine": 1.0, "ok": False, "keys": []}
        try:
            import math
            prev = (snaps[-2].get("metadata") or {}).get("p807_target_vector") or {}
            cur = (snaps[-1].get("metadata") or {}).get("p807_target_vector") or {}
            if not isinstance(prev, dict) or not isinstance(cur, dict):
                return {"norm": 0.0, "cosine": 1.0, "ok": False, "keys": []}
            keys = sorted(set(str(k) for k in prev) | set(str(k) for k in cur))
            if not keys:
                return {"norm": 0.0, "cosine": 1.0, "ok": False, "keys": []}
            v_prev = [float(prev.get(k, 1.0)) for k in keys]
            v_cur = [float(cur.get(k, 1.0)) for k in keys]
            diff = [a - b for a, b in zip(v_cur, v_prev)]
            norm = math.sqrt(sum(d * d for d in diff))
            dot = sum(a * b for a, b in zip(v_cur, v_prev))
            n_prev = math.sqrt(sum(a * a for a in v_prev))
            n_cur = math.sqrt(sum(b * b for b in v_cur))
            cosine = dot / (n_prev * n_cur) if n_prev > 0 and n_cur > 0 else 1.0
            return {"norm": round(norm, 6), "cosine": round(cosine, 6),
                    "ok": True, "keys": keys}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("目标向量距离降级: %s", e)
            return {"norm": 0.0, "cosine": 1.0, "ok": False, "keys": []}

    # ── [P445-G1] 带参世代梯度查询（补缺失方法，向后兼容无参版） ──
    # 背景：consciousness_upload._capture_l2_generations 遍历世代 i 时调用
    #   get_cognitive_gradient_norm(i) / get_direction_cosine(i, i+1)，但 TGS 此前
    #   只有无参薄封装 → AttributeError 被外层 except 吞掉 → gradient_norms /
    #   direction_cosines 恒 append 0.0（意识上传演化轨迹假闭环）。
    # 此处补带参方法，委托底层 CognitiveWeightStack（列表索引语义）；无参版
    # gradient_norm()/gradient_direction_cosine() 保留不变（=最近单值）。

    def get_cognitive_gradient_norm(self, index: int = -1) -> float:
        """第 index 个列表索引世代处的认知梯度 L2 范数（进入该代的步长 norm）。

        Args:
            index: ``_generations`` 列表索引（0=最早）。默认 -1=最近一代，
                   等价无参 gradient_norm()（即 grad(-2→-1) 范数），向后兼容。
                   index<=0 时无前序世代可算 → 0.0（L8 降级）。

        Returns:
            梯度范数 float；无世代/不可算 → 0.0。
        """
        if not self.ok:
            return 0.0
        n = self.generation_count()
        if n < 2:
            return 0.0
        if index < 0:
            index = n + index
        if index <= 0 or index >= n:
            return 0.0
        try:
            return float(self._stack.gradient_norm(index - 1, index))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("带参梯度范数降级(g%d): %s", index, e)
            return 0.0

    def get_direction_cosine(self, i: int, j: int) -> float:
        """相邻两步梯度间的方向余弦（演化方向一致性）。

        cosine(grad(i-1→i), grad(i→j))：i,j 为 ``_generations`` 列表索引，
        调用方传 j=i+1。需 i>=1（前一步梯度存在）且 n>=3；否则不可算 → 0.0。

        Returns:
            方向余弦 [-1,1]；不可算 → 0.0。
        """
        if not self.ok:
            return 0.0
        n = self.generation_count()
        if n < 3 or i < 1 or j <= i:
            return 0.0
        if i >= n or j >= n:
            return 0.0
        try:
            return float(self._stack.gradient_direction_cosine(i - 1, i, i, j))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("带参方向余弦降级(%d,%d): %s", i, j, e)
            return 0.0

    def generation_count(self) -> int:
        return len(getattr(self._stack, "_generations", [])) if self.ok else 0

    def disk_generation_count(self) -> int:
        """磁盘上已落盘的世代数（glob *_full.pt，跨进程可见）。

        [清账 2026-08-10] generation_count() 返回内存栈世代数——新进程启动
        时内存栈为空 → 磁盘 48 代被判"无可加载"→ 热切换 generation 源永不生效。
        磁盘口径供热切换判定/恢复使用（L8：异常返回 0）。
        """
        if not self.ok:
            return 0
        try:
            import glob
            return len(glob.glob(os.path.join(self.save_dir, "*_full.pt")))
        except Exception:  # noqa: BLE001 — L8
            return 0

    def snapshots(self) -> List[Dict[str, Any]]:
        gens = getattr(self._stack, "_generations", []) if self.ok else []
        return [g.to_dict() for g in gens]

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        # [P2-B3 联动断点修复] 演化度量完整入报告（此前仅 gradient_norm，
        # 方向余弦/认知梯度无人消费——接 HUD/上传报告即"演化可观测"）
        n = self.generation_count()
        cosine = None
        if n >= 3:
            try:
                cosine = round(self.gradient_direction_cosine(), 4)
            except Exception:  # noqa: BLE001 — L8
                cosine = None
        return {
            "module": "TrainingGenerationStack (Phase 10-补丁4 P0-1)",
            "ok": self.ok,
            "enabled": self.enabled,
            "max_generations": self.max_generations,
            "save_dir": self.save_dir,
            "generation_count": n,
            "snapshots": self.snapshots(),
            "gradient_norm": round(self.gradient_norm(), 4),
            "gradient_direction_cosine": cosine,
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["TrainingGenerationStack"]

