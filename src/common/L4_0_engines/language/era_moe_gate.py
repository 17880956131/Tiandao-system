# -*- coding: utf-8 -*-
"""[P507] EraMoEGate — 世代 MoE 路由门（多时代多品牌语言模型专家按需加载）

设计意图（P507 专项）：
- 语言模型树（language_model_tree.yaml）12 模型中 5 个语言模型（qwen2.5/3/3.5 +
  deepseek + laya 系），同架构 qwen 系 4 个注册为世代专家。
- 路由：输入 hidden → gate 线性层 + softmax → 选 top-k 世代专家。
- 加载：选中专家按需加载其区域切片缓存（model 维度，`assembly_cache/<model>/`），
  用完可释放（16GB 显存预算，一次驻留 1 专家为主）。
- 认知统筹：训练循环喂各专家 loss_dict → cognitive_orchestration → dominant 世代
  排到加载候选最前（loss_dict 缺省 None 零回归）。

落地边界（诚实）：专家模型计算（反量化+适配+切片装配）为大实现，本组件先落地
路由框架 + 专家注册 + 切片加载接口；专家切片数据待多模型装配专项生成。
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

_logger = logging.getLogger("EraMoEGate")


class EraMoEGate(nn.Module):
    """世代 MoE 路由门"""

    def __init__(
        self,
        gate_hidden: int = 1024,
        top_k: int = 1,
        cache_dir: str = "data/weights/assembly_cache",
        config_path: Optional[str] = None,
        orchestration_enabled: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.top_k = max(1, int(top_k))
        self.cache_dir = cache_dir
        self.orchestration_enabled = bool(orchestration_enabled)
        # 计算设备（默认 cpu——历史 0xc06d007f 全链崩溃降级；调用方显式传 "xpu"
        # 可启用 Arc GPU 单点加速，小步实测稳定；全链仍默认关）
        self.device = device if device else "cpu"
        # 专家注册表：{name: {brand, generation, weights_path, hidden_dim,
        #                      num_layers, vocab_size, file_format, quantization}}
        self.experts: Dict[str, Dict[str, Any]] = {}
        # 专家索引（注册顺序）
        self.expert_names: List[str] = []
        # 专家驻留缓存（循环加载：按需重建 + 复用；预算内保留最近 max_resident 个）
        self._expert_models: Dict[str, nn.Module] = {}
        self._resident_order: List[str] = []
        self.max_resident = 2  # 驻留预算（默认 2 个专家，内存安全）
        self._expert_proj: Dict[str, nn.Module] = {}
        # 路由门：输入 hidden → 专家 logits（初始 1 专家占位，注册后重建为 num_experts；
        # 用 0 会触发 zero-element tensor no-op warning）
        self.gate_proj = nn.Linear(gate_hidden, 1)
        # [P511] Phase 2 认知监控状态
        self.config_path: Optional[str] = None
        self._gate_train_count = 0
        self._cognition_cfg_cache: Optional[Dict[str, Any]] = None
        if config_path:
            self.register_experts_from_config(config_path)

    # ── 专家注册 ────────────────────────────────────────────
    def register_experts_from_config(self, config_path: str) -> int:
        """从 language_model_tree.yaml 注册语言模型专家（direct_inject 语言模型）

        model_type=language_model 且 load_mode=direct_inject 且文件存在 → 注册为专家。
        bridge 模式（laya 决策/视觉/音频等）与待适配（minimax）不注册（非 direct 语言专家）。
        """
        import yaml

        self.config_path = config_path
        cfg_path = os.path.join(os.getcwd(), config_path) if not os.path.isabs(
            config_path) else config_path
        if not os.path.exists(cfg_path):
            _logger.warning("[P507] 语言模型树配置不存在: %s", cfg_path)
            return 0
        with open(cfg_path, "r", encoding="utf-8") as _f:
            cfg = yaml.safe_load(_f) or {}
        added = 0
        for m in cfg.get("models", []):
            if m.get("model_type", "language_model") != "language_model":
                continue  # bridge/世界模型/视觉/音频不注册为语言世代专家
            if m.get("load_mode", "direct_inject") != "direct_inject":
                continue
            wpath = m.get("weights_path", "")
            if not os.path.exists(wpath):
                _logger.warning("[P507] 专家权重文件缺失, 跳过注册: %s -> %s",
                                m.get("name"), wpath)
                continue
            self.experts[m["name"]] = {
                "brand": m.get("brand", "?"),
                "generation": m.get("generation", "?"),
                "weights_path": wpath,
                "hidden_dim": m.get("hidden_dim", 1024),
                "num_layers": m.get("num_layers", 24),
                "vocab_size": m.get("vocab_size", 2048),
                "file_format": m.get("file_format", "gguf"),
                "quantization": m.get("quantization"),
            }
            self.expert_names.append(m["name"])
            added += 1
        # 重建路由门（num_experts = 专家数）
        if added:
            self.gate_proj = nn.Linear(self.gate_proj.in_features, added)
            _logger.info("[P507] EraMoEGate 注册 %d 个世代专家: %s",
                         added, ", ".join(self.expert_names))
            # [P511] Phase 3：注册后打印认知状态（若有持久矩阵——闭环反馈可见）
            _dom = self._cognitive_dominant()
            if _dom:
                _logger.info("[P511] 认知闭环: 上次 dominant=%s（将优先作为路由源）",
                             _dom)
        return added

    @property
    def num_experts(self) -> int:
        return len(self.expert_names)

    # ── 路由 ────────────────────────────────────────────────
    def forward(self, hidden: torch.Tensor) -> Dict[str, Any]:
        """路由选 top-k 专家

        Args:
            hidden: [B, T, gate_hidden] 输入表示（如标准语言层 hidden_states）

        Returns:
            {"expert_logits": [B, T, num_experts], "top_k": [B, T, k],
             "top_k_indices": [B, T, k], "routing_weights": [B, T, k],
             "expert_names": 对应 top_k 索引的专家名}
        """
        if self.num_experts == 0:
            return {"expert_logits": None, "top_k": None,
                    "top_k_indices": None, "routing_weights": None,
                    "expert_names": []}
        logits = self.gate_proj(hidden)  # [B, T, num_experts]
        probs = torch.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=min(self.top_k, self.num_experts),
                                       dim=-1)
        names = [[self.expert_names[int(i)] for i in row]
                 for row in top_idx.reshape(-1, top_idx.shape[-1]).tolist()]
        return {
            "expert_logits": logits,
            "routing_weights": top_vals,
            "top_k_indices": top_idx,
            "expert_names": names,
        }

    # ── 按需切片加载 ────────────────────────────────────────
    def load_expert_regions(self, expert_name: str) -> Dict[str, Any]:
        """按需加载专家区域切片缓存（model 维度）

        缓存目录: <cache_dir>/<expert_name>/lang_layer_assembly.pt.<region>.pt
        切片不存在 → 返回空（待多模型装配专项生成切片后生效），不抛错。
        """
        import glob

        expert_dir = os.path.join(self.cache_dir, expert_name)
        region_files = sorted(glob.glob(
            os.path.join(expert_dir, "lang_layer_assembly.pt.*.pt")))
        if not region_files:
            _logger.info("[P507] 专家 %s 无区域切片（待装配生成）, 跳过按需加载",
                         expert_name)
            return {"regions": [], "loaded": False}
        loaded = {}
        for _rf in region_files:
            _region = os.path.basename(_rf).rsplit(".", 2)[-2]
            _data = torch.load(_rf, map_location="cpu")
            _sd = {_k: (_v.to(torch.float32) if _data.get("dtype") == "bfloat16" else _v)
                   for _k, _v in _data.get("state", {}).items()}
            loaded[_region] = _sd
        _logger.info("[P507] 专家 %s 区域切片按需加载: %d 区域",
                     expert_name, len(loaded))
        return {"regions": list(loaded.keys()), "loaded": True,
                "state_dict": loaded}

    # ── 写侧：专家装配 + 区域切片生成 ─────────────────────────
    def generate_expert_regions(
        self,
        expert_name: str,
        model_path: Optional[str] = None,
        format_hint: str = "auto",
    ) -> Dict[str, Any]:
        """装配专家模型并生成区域切片（写侧，按模型目录落盘）

        复用 inject_pretrained_weights（反量化 + 架构适配）；目标模型按专家自身
        model_spec 完整构建（28 层专家不截断——MoE 专家是完整模型，独立前向），
        区域分组复用 v3 逻辑（embedding / layer_{i} / lm_head / misc）写入
        `<cache_dir>/<expert_name>/lang_layer_assembly.pt.<region>.pt`。

        CPU 装配（gpu_type=none，避免 GPU DLL 崩溃历史干扰），单专家耗时
        反量化 ~40-90s + 适配，4 专家可串行批量生成（显存预算内）。
        """
        import hashlib
        import json

        import torch as _t

        if expert_name not in self.experts:
            return {"success": False, "error": f"未知专家: {expert_name}"}
        path = model_path or self.experts[expert_name]["weights_path"]
        try:
            from common.L2_0_tools.seeds.pretrained_inject import (
                extract_model_spec, inject_pretrained_weights,
            )
            from common.L4_0_engines.modeling.self.assembling.model import (
                SelfAssemblingModel,
            )
            from common.L1_0_definitions.types.self.evolving.types import (
                HardwareProfile,
            )

            spec = extract_model_spec(path, format_hint=format_hint)
            hw = HardwareProfile(
                cpu_cores=14, ram_mb=32000, gpu_type="none", gpu_mem_mb=16000,
                npu_available=True, has_xpu=False,
            )
            target = SelfAssemblingModel(hardware=hw, task="language",
                                         model_spec=spec)
            _logger.info("[P507] 专家装配 %s: spec=%s (注入中...)",
                         expert_name, {k: spec.get(k) for k in
                                       ("arch_family", "n_layers", "dim")})
            rep = inject_pretrained_weights(target, path, format_hint=format_hint)
            if not rep.get("success"):
                return {"success": False, "error": rep.get("error")}

            # 区域分组（复用 v3：embedding / layer_{i} / lm_head / misc）
            sd = target.state_dict()
            regions: Dict[str, Dict[str, Any]] = {}
            for _k, _v in sd.items():
                if _k.startswith("layers.embedding."):
                    _r = "embedding"
                elif _k.startswith("layers.core_encoder."):
                    _parts = _k.split(".")
                    _r = f"layer_{_parts[2]}" if len(_parts) > 2 else "misc"
                elif _k.startswith("layers.lm_head."):
                    _r = "lm_head"
                else:
                    _r = "misc"
                regions.setdefault(_r, {})[_k] = _v.detach().to(_t.bfloat16)

            import os
            expert_dir = os.path.join(self.cache_dir, expert_name)
            os.makedirs(expert_dir, exist_ok=True)
            # spec 落盘（expert_forward 重建专家模型用**完整 spec**——裁剪 core 键
            # 会缺 n_kv_heads/ffn 等 → 重建架构与装配不一致（实测 loop_controller
            # 448→256 size mismatch）。完整 spec 可 json 化直接存；不可 json 化降级 core。
            try:
                json.dumps(spec)
                _spec_core = spec
            except (TypeError, ValueError) as e:
                _logger.warning("generate_expert_regions 执行失败: %s", e)
                _spec_core = {_k: spec.get(_k) for _k in (
                    "arch_family", "arch", "n_layers", "block_count", "n_heads",
                    "head_count", "n_kv_heads", "dim", "n_embd", "hidden_size",
                    "vocab_size", "vocab_only") if spec.get(_k) is not None}
            with open(os.path.join(expert_dir, "spec.json"), "w",
                      encoding="utf-8") as _sf:
                json.dump(_spec_core, _sf, ensure_ascii=False)
            for _r, _r_sd in regions.items():
                _fp = hashlib.sha256(json.dumps(
                    {_k: list(_v.shape) for _k, _v in _r_sd.items()},
                    sort_keys=True).encode()).hexdigest()[:16]
                _t.save({"region_fp": _fp, "state": _r_sd, "dtype": "bfloat16"},
                        os.path.join(expert_dir,
                                     f"lang_layer_assembly.pt.{_r}.pt"))
            _logger.info("[P507] 专家 %s 区域切片生成: %d 区域 (loaded=%d)",
                         expert_name, len(regions), rep.get("loaded_count", 0))
            return {"success": True, "regions": list(regions.keys()),
                    "loaded_count": rep.get("loaded_count", 0)}
        except Exception as _e:
            _logger.warning("[P507] 专家 %s 装配失败: %s", expert_name, _e)
            return {"success": False, "error": str(_e)}

    # ── 专家驻留缓存（循环加载复用，预算内切换）──────────────
    def _get_expert_model(self, expert_name: str) -> nn.Module:
        """按需重建专家模型并驻留（缓存命中复用；超预算释放最久未用的）"""
        import json

        model = self._expert_models.get(expert_name)
        if model is not None:
            return model  # 驻留命中，直接复用
        expert_dir = os.path.join(self.cache_dir, expert_name)
        spec_path = os.path.join(expert_dir, "spec.json")
        if not os.path.exists(spec_path):
            raise FileNotFoundError(
                f"专家 {expert_name} 未装配（无 spec.json，需 generate_expert_regions）")
        with open(spec_path, "r", encoding="utf-8") as _f:
            spec = json.load(_f)
        from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
        from common.L4_0_engines.modeling.self.assembling.model import (
            SelfAssemblingModel,
        )

        hw = HardwareProfile(
            cpu_cores=14, ram_mb=32000, gpu_type="none", gpu_mem_mb=16000,
            npu_available=True, has_xpu=False,
        )
        _logger.info("[P507] 循环加载专家 %s: 重建(%s层/%sD)...",
                     expert_name,
                     spec.get("n_layers") or spec.get("block_count"),
                     spec.get("dim") or spec.get("hidden_size"))
        model = SelfAssemblingModel(hardware=hw, task="language",
                                    model_spec=spec)
        regs = self.load_expert_regions(expert_name)
        if not regs.get("loaded"):
            raise FileNotFoundError(f"专家 {expert_name} 无区域切片")
        sd = {}
        for _r_sd in regs["state_dict"].values():
            sd.update(_r_sd)
        model.load_state_dict(sd, strict=False)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
            _logger.info("[P507] 专家 %s 已转移到 %s", expert_name, self.device)
        # 驻留管理：预算内保留最近 max_resident 个（超预算释放最久未用的）
        self._expert_models[expert_name] = model
        if expert_name in self._resident_order:
            self._resident_order.remove(expert_name)
        self._resident_order.append(expert_name)
        while len(self._resident_order) > self.max_resident:
            _old = self._resident_order.pop(0)
            self._expert_models.pop(_old, None)
            _logger.info("[P507] 专家 %s 释放（驻留预算 %d）", _old,
                         self.max_resident)
        return model

    def release_expert(self, expert_name: str) -> bool:
        """显式释放驻留专家（显存/内存预算紧张时调用）"""
        if expert_name in self._expert_models:
            self._expert_models.pop(expert_name, None)
            if expert_name in self._resident_order:
                self._resident_order.remove(expert_name)
            _logger.info("[P507] 专家 %s 已显式释放", expert_name)
            return True
        return False

    # ── 循环加载：第三方模型多品牌/多时代层数维度不同，按需重建+前向 ──
    def expert_forward(
        self,
        expert_name: str,
        input_ids,
        return_hidden: bool = True,
    ) -> Dict[str, Any]:
        """循环加载专家前向（层数/维度不一致的多品牌多时代第三方模型）

        从装配时保存的 spec.json 重建专家模型（SelfAssemblingModel 完整架构：
        qwen2.5 24层896D / qwen3/3.5 28层1024D / deepseek 28层1536D）→ 按需加载
        区域切片 → load_state_dict(strict=False) → 前向（embedding+core_encoder+
        lm_head）→ logits + hidden（专家原生维度）。hidden 跨专家维度不同 →
        `project_expert_hidden` 统一到目标空间（跨架构特征投影）。
        """
        import json

        if expert_name not in self.experts:
            raise KeyError(f"未知专家: {expert_name}")
        expert_dir = os.path.join(self.cache_dir, expert_name)
        spec_path = os.path.join(expert_dir, "spec.json")
        if not os.path.exists(spec_path):
            raise FileNotFoundError(
                f"专家 {expert_name} 未装配（无 spec.json，需 generate_expert_regions 重装配）")
        with open(spec_path, "r", encoding="utf-8") as _f:
            spec = json.load(_f)
        # 驻留缓存复用（首次重建，后续命中零重建）
        model = self._get_expert_model(expert_name)
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if self.device != "cpu":
            input_ids = input_ids.to(self.device)
        with torch.no_grad():
            out = model(input_ids, return_hidden=return_hidden)
        _d_model = spec.get("dim") or spec.get("hidden_size")
        _n_layers = spec.get("n_layers") or spec.get("block_count")
        _logger.info("[P507] 专家 %s 前向完成: logits%s, hidden%s (%s层/%sD)",
                     expert_name,
                     tuple(out[0].shape) if return_hidden else tuple(out.shape),
                     tuple(out[1].shape) if return_hidden else None,
                     _n_layers, _d_model)
        return {
            "expert": expert_name,
            "logits": out[0] if return_hidden else out,
            "hidden": out[1] if return_hidden else None,
            "d_model": _d_model,
            "n_layers": _n_layers,
        }

    def project_expert_hidden(
        self,
        expert_name: str,
        hidden: torch.Tensor,
        target_dim: int = 1024,
    ) -> torch.Tensor:
        """专家 hidden 维度统一（896/1024/1536 → target_dim，跨架构特征投影）

        懒创建线性投影（每专家每目标维度一个）；维度相同直接返回（零开销）。
        """
        if hidden is None or hidden.shape[-1] == target_dim:
            return hidden
        _proj_map = getattr(self, "_expert_proj", None)
        if _proj_map is None:
            _proj_map = {}
            self._expert_proj = _proj_map
        _key = f"{expert_name}->{target_dim}"
        _proj = _proj_map.get(_key)
        if _proj is None:
            _proj = nn.Linear(hidden.shape[-1], target_dim)
            _proj_map[_key] = _proj
            _logger.info("[P507] 专家 %s 特征投影 %sD→%sD 创建",
                         expert_name, hidden.shape[-1], target_dim)
        return _proj(hidden)

    # ── MoE 融合前向：gate 路由 → 选中专家前向 → 投影统一 → 加权融合 ──
    def forward_moe(
        self,
        input_ids,
        top_k: Optional[int] = None,
        target_dim: int = 1024,
    ) -> Dict[str, Any]:
        """gate 路由真正驱动选择专家：top-k 专家前向 + 维度投影统一 + 加权融合

        - gate.forward(hidden) 选 top-k 专家（路由权重 softmax）
        - 各选中专家 expert_forward（驻留缓存复用）→ hidden 投影到 target_dim
        - 融合：routing_weights 加权和 → logits 用 dominant 专家（加权融合 logits
          需同 vocab 空间，跨专家 vocab 适配不同——诚实：logits 取 dominant 专家，
          hidden 做加权融合进统一空间）
        """
        if self.num_experts == 0:
            return {"expert_names": [], "routing_weights": None,
                    "hidden": None, "logits": None}
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        # 路由源表示：用 dominant 专家 hidden（先跑 dominant 专家取 hidden 路由——
        # [P511] Phase 3：认知矩阵 dominant 优先（跨会话认知结论驱动），其余按注册序）
        _dom_rep = None
        _dom_name = None
        _candidates = []
        _cog_dom = self._cognitive_dominant()
        if _cog_dom:
            _candidates.append(_cog_dom)
        for _n in self.expert_names:
            if _n not in _candidates:
                _candidates.append(_n)
        for _n in _candidates:
            try:
                _rep = self.expert_forward(_n, input_ids, return_hidden=True)
                _dom_rep = _rep["hidden"]
                _dom_name = _n
                break
            except Exception as _e:
                _logger.warning("[P507] 路由源专家 %s 前向失败: %s", _n, _e)
        if _dom_rep is None:
            return {"expert_names": [], "routing_weights": None,
                    "hidden": None, "logits": None}
        # gate 路由（输入 = dominant 专家 hidden 投影到 gate 输入维度——
        # 路由源 hidden 维度各异 896/1024/768，gate_proj 固定 in_features）
        _g = self.forward(
            self.project_expert_hidden(_dom_name, _dom_rep,
                                       self.gate_proj.in_features))
        _top_idx = _g["top_k_indices"]  # [B, T, k]
        _top_w = _g["routing_weights"]  # [B, T, k]
        _k = _top_idx.shape[-1]
        # 选中专家（batch 展平后取众数——本轮简化：取全体序列 top-1 频次最高者）
        _flat_idx = _top_idx.reshape(-1, _k)
        _chosen = []
        for _ki in range(_k):
            _cnt = {}
            for _i in _flat_idx[:, _ki].tolist():
                _n = self.expert_names[_i]
                _cnt[_n] = _cnt.get(_n, 0) + 1
            _chosen.append(max(_cnt, key=_cnt.get))
        _chosen = list(dict.fromkeys(_chosen))  # 去重保序
        _logger.info("[P507] MoE 路由选中专家: %s (top-k=%d)", _chosen, _k)
        # 各专家前向 + 投影 + 融合 hidden（权重=该专家作为 top-1 的平均路由权重）
        _hidden_sum = None
        _w_sum = 0.0
        for _n in _chosen:
            _rep = self.expert_forward(_n, input_ids, return_hidden=True)
            _h = self.project_expert_hidden(_n, _rep["hidden"], target_dim)
            _w = 0.0
            _cnt = 0
            for _bi in range(_top_idx.shape[0]):
                for _ti in range(_top_idx.shape[1]):
                    if self.expert_names[int(_top_idx[_bi, _ti, 0])] == _n:
                        _w += float(_top_w[_bi, _ti, 0].detach())
                        _cnt += 1
            _w = _w / _cnt if _cnt else 1.0
            _hidden_sum = _h if _hidden_sum is None else _hidden_sum + _h * _w
            _w_sum += _w
        _fused = _hidden_sum / _w_sum if _w_sum else None
        # logits：dominant 专家（跨专家 vocab 适配不同，加权 logits 无语义）
        _dom_rep = self.expert_forward(_dom_name, input_ids, return_hidden=True)
        return {
            "expert_names": _chosen,
            "routing_weights": _g["routing_weights"],
            "hidden": _fused,
            "logits": _dom_rep["logits"],
            "dominant_expert": _dom_name,
        }

    # ── gate 训练（监督式：路由学"低 loss 专家"，与认知统筹 dominant 语义一致）──
    def train_gate_step(
        self,
        hidden: torch.Tensor,
        expert_losses: Dict[str, float],
        temperature: float = 1.0,
        lr: float = 0.01,
    ) -> Dict[str, Any]:
        """gate 一步监督训练（只更新 gate_proj，专家模型冻结只读）

        - 目标分布 = softmax(-loss_i / temperature)——专家 loss 越低目标概率越高
        - gate loss = KL(目标 || gate 平均路由概率)——输入 hidden 需已投影到
          gate_proj.in_features（调用方负责，维度不匹配时本地临时投影不驻留）
        - 返回 gate_loss + 训练后路由概率（验证 gate 是否偏向低 loss 专家）
        """
        import torch.nn.functional as F

        if self.num_experts == 0 or not expert_losses:
            return {"gate_loss": None, "applied": False}
        if not isinstance(hidden, torch.Tensor):
            hidden = torch.tensor(hidden, dtype=torch.float32)
        hidden = hidden.detach()
        if hidden.shape[-1] != self.gate_proj.in_features:
            # 调用方需先把路由源 hidden 投影到 gate in_features（forward_moe 已做）；
            # 维度不匹配跳过本步（不随机投影——会破坏输入语义）
            _logger.warning(
                "[P507] gate 训练输入维度 %s != gate in %s（调用方需先投影）——跳过本步",
                hidden.shape[-1], self.gate_proj.in_features)
            return {"gate_loss": None, "applied": False}
        # 目标分布（专家顺序对齐 expert_names）
        _losses = torch.tensor(
            [float(expert_losses.get(n, 1e9)) for n in self.expert_names],
            dtype=torch.float32)
        _target = torch.softmax(-_losses / max(float(temperature), 1e-6), dim=-1)
        # gate 平均路由概率（全序列平均 → 专家级分布）
        _probs = torch.softmax(self.gate_proj(hidden), dim=-1).mean(dim=(0, 1))
        _gate_loss = F.kl_div(_probs.clamp(min=1e-6).log(), _target,
                              reduction="batchmean")
        _opt = torch.optim.Adam(self.gate_proj.parameters(), lr=lr)
        _opt.zero_grad()
        _gate_loss.backward()
        _opt.step()
        return {
            "gate_loss": float(_gate_loss.item()),
            "target": _target.detach().tolist(),
            "gate_probs": _probs.detach().tolist(),
            "applied": True,
        }

    # ── 多专家前向集成训练：批次 → 各专家 loss → gate 实时学 ──
    def expert_batch_losses(self, input_ids) -> Dict[str, float]:
        """多专家前向批次损失（自回归自监督，无需 labels）

        批次 input_ids → 各专家前向 logits（vocab 适配不同）→ 自回归
        cross_entropy（shift logits 预测下一 token）→ {expert_name: loss}。
        专家只读（no_grad——循环加载冻结）；gate 训练用它当目标信号。
        """
        import torch.nn.functional as F

        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if self.device != "cpu":
            input_ids = input_ids.to(self.device)
        losses: Dict[str, float] = {}
        for name in self.expert_names:
            try:
                rep = self.expert_forward(name, input_ids, return_hidden=True)
                logits = rep["logits"]
                shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
                shift_ids = input_ids[:, 1:].reshape(-1)
                if shift_ids.numel() == 0 or shift_logits.shape[0] == 0:
                    losses[name] = 1e9
                    continue
                loss = F.cross_entropy(shift_logits.float(), shift_ids)
                losses[name] = float(loss.item())
            except Exception as _e:
                _logger.warning("[P507] 专家 %s 批次前向失败: %s", name, _e)
                losses[name] = 1e9
        return losses

    def train_gate_from_batch(
        self,
        input_ids,
        temperature: float = 1.0,
        lr: float = 0.01,
    ) -> Dict[str, Any]:
        """批次级 gate 训练：路由源 hidden（首位专家）→ 各专家批次 loss → 监督步

        返回 gate_loss + 各专家 loss + 训练后路由概率（验证 gate 实时偏向
        本批表现最好的专家）。
        """
        if self.num_experts == 0:
            return {"gate_loss": None, "applied": False}
        losses = self.expert_batch_losses(input_ids)
        # 路由源 hidden（首位专家前向，投影到 gate in_features）
        try:
            hidden = self.expert_forward(
                self.expert_names[0], input_ids, return_hidden=True)["hidden"]
        except Exception as _e:
            _logger.warning("[P507] 批次 gate 训练路由源前向失败: %s", _e)
            return {"gate_loss": None, "applied": False, "expert_losses": losses}
        hidden = self.project_expert_hidden(
            self.expert_names[0], hidden, self.gate_proj.in_features)
        r = self.train_gate_step(hidden, losses, temperature=temperature, lr=lr)
        r["expert_losses"] = losses
        # [P511] Phase 2 认知监控（复用 losses——零额外成本测量）+ 间隔世代评估
        self._gate_train_count += 1
        try:
            self.update_cognition(losses)
            eval_interval = int(self._cognition_cfg().get("eval_interval", 20))
            if self._gate_train_count % max(1, eval_interval) == 0:
                self.evaluate_generations()
        except Exception as _e:
            _logger.warning("[P511] 认知监控失败: %s", _e)
        return r

    # ── [P511] Phase 2 认知监控：模型认知矩阵 + 世代评估 ──────────
    def _cognitive_dominant(self) -> Optional[str]:
        """[P511] Phase 3：读认知矩阵 dominant（跨会话——上次认知结论驱动本次加载）

        闭环关键：认知监控（Phase 2 测量）→ 决策（dominant 优先路由源/加载顺序）
        → 执行（本次运行）→ 下次测量再更新。"""
        try:
            cog = self._load_cognition()
            dom = cog.get("dominant")
            if dom and dom in self.experts:
                return dom
        except Exception as e:
            _logger.warning("_cognitive_dominant 执行失败: %s", e)
        return None

    def _cognition_cfg(self) -> Dict[str, Any]:
        """读语言模型树配置 cognition 段（懒加载缓存——避免每次训练读 yaml）"""
        if self._cognition_cfg_cache is not None:
            return self._cognition_cfg_cache
        cfg: Dict[str, Any] = {}
        try:
            import yaml
            if self.config_path:
                cfg_path = os.path.join(os.getcwd(), self.config_path) if not os.path.isabs(
                    self.config_path) else self.config_path
                with open(cfg_path, "r", encoding="utf-8") as _f:
                    _cfg = yaml.safe_load(_f) or {}
                cfg = _cfg.get("parameter_diffusion", {}).get(
                    "era_moe_gate", {}).get("cognition", {})
        except Exception as e:
            _logger.warning("_cognition_cfg 执行失败: %s", e)
        self._cognition_cfg_cache = cfg
        return cfg

    def _cognition_file(self) -> str:
        cfg = self._cognition_cfg()
        return os.path.join(os.getcwd(), cfg.get(
            "file", "data/state/model_cognition.json"))

    def _load_cognition(self) -> Dict[str, Any]:
        try:
            with open(self._cognition_file(), encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            _logger.warning("_load_cognition 执行失败: %s", e)
            return {"models": {}, "dominant": None, "last_eval": None}

    def _save_cognition(self, cog: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self._cognition_file()), exist_ok=True)
        with open(self._cognition_file(), "w", encoding="utf-8") as f:
            json.dump(cog, f, ensure_ascii=False, indent=2)

    def update_cognition(self, losses: Dict[str, float]) -> Dict[str, Any]:
        """[P511] 专家批次损失 → 认知矩阵更新（复用 expert_batch_losses——零额外成本）

        - 首次测量 = 基线（baseline_loss）
        - current_loss EMA 平滑（alpha 配置）
        - gain = baseline - current（正 = 认知提升；负 = 退步）
        - dominant = current_loss 最低专家（认知最佳）
        """
        cfg = self._cognition_cfg()
        if not cfg.get("enabled", True) or not losses:
            return self._load_cognition()
        cog = self._load_cognition()
        models = cog.setdefault("models", {})
        alpha = float(cfg.get("ema_alpha", 0.3))
        now = time.time()
        for name, loss in losses.items():
            if name not in self.experts:
                continue
            ent = models.setdefault(name, {
                "generation": self.experts[name].get("generation"),
                "brand": self.experts[name].get("brand"),
                "baseline_loss": None, "current_loss": None, "gain": None,
                "samples": 0, "last_measured": None, "status": "active",
                "underperforming": False})
            if ent["baseline_loss"] is None:
                ent["baseline_loss"] = float(loss)   # 首次 = 基线
            prev = ent["current_loss"]
            ent["current_loss"] = (float(loss) if prev is None
                                   else alpha * float(loss) + (1 - alpha) * prev)
            ent["gain"] = (ent["baseline_loss"] - ent["current_loss"]
                           if ent["baseline_loss"] is not None else None)
            ent["samples"] += 1
            ent["last_measured"] = now
        if models:
            cog["dominant"] = min(
                models, key=lambda n: models[n].get("current_loss") or 1e9)
        self._save_cognition(cog)
        return cog

    def evaluate_generations(self) -> Dict[str, Any]:
        """[P511] 世代评估——dominant 追踪 + 落后标记（保守——不自动 retired）

        underperforming：current_loss > dominant × underperform_factor
        且 samples ≥ min_samples（避免早期误判）。世代更替（retire_expert）
        为显式操作（模型稀缺——不自动废弃）。
        """
        cfg = self._cognition_cfg()
        if not cfg.get("enabled", True):
            return self._load_cognition()
        cog = self._load_cognition()
        models = cog.get("models", {})
        if not models:
            return cog
        best = min(models, key=lambda n: models[n].get("current_loss") or 1e9)
        best_loss = models[best].get("current_loss")
        factor = float(cfg.get("underperform_factor", 1.15))
        min_samples = int(cfg.get("min_samples", 20))
        for name, ent in models.items():
            cl = ent.get("current_loss")
            if (cl and best_loss and name != best
                    and ent.get("samples", 0) >= min_samples):
                ent["underperforming"] = cl > best_loss * factor
            else:
                ent["underperforming"] = False
        cog["dominant"] = best
        cog["last_eval"] = time.time()
        self._save_cognition(cog)
        return cog

    def retire_expert(self, expert_name: str) -> bool:
        """[P511] 世代更替——释放驻留 + 标记 retired（显式调用——不自动）"""
        released = self.release_expert(expert_name)
        try:
            cog = self._load_cognition()
            ent = cog.get("models", {}).get(expert_name)
            if ent:
                ent["status"] = "retired"
                self._save_cognition(cog)
            else:
                cog.setdefault("models", {})[expert_name] = {
                    "generation": self.experts.get(expert_name, {}).get("generation"),
                    "brand": self.experts.get(expert_name, {}).get("brand"),
                    "status": "retired", "underperforming": False}
                self._save_cognition(cog)
            _logger.info("[P511] 世代更替: %s → retired（驻留已释放）", expert_name)
        except Exception as _e:
            _logger.warning("[P511] 世代更替写矩阵失败: %s", _e)
        return released

    # ── 认知统筹（P445 S2 语义：dominant 世代排加载候选最前）──
    def cognitive_orchestration(
        self,
        loss_dict: Dict[str, float],
        gradient_dict: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """按各专家 loss 统筹选 dominant 世代

        与 language_model_tree.cognitive_orchestration 语义一致；loss_dict 缺省
        空 → 零回归（返回 dominant=None，不改变加载顺序）。
        """
        result = {
            "expert_losses": {},
            "total_cognitive_loss": 0.0,
            "dominant_expert": None,
            "applied": False,
        }
        if not loss_dict or not self.experts:
            # [P511] Phase 3：无实时 loss_dict 时回退持久认知矩阵 dominant
            # （跨会话认知结论——上次测量的 dominant 驱动本次加载顺序）
            _dom = self._cognitive_dominant()
            if _dom:
                result["dominant_expert"] = _dom
                result["applied"] = self.orchestration_enabled
                _logger.info("[P511] 认知统筹（持久回退）: dominant=%s（认知矩阵）",
                             _dom)
            return result
        for name, exp in self.experts.items():
            if name in loss_dict:
                result["expert_losses"][name] = float(loss_dict[name])
                result["total_cognitive_loss"] += float(loss_dict[name])
        if result["expert_losses"]:
            dom = min(result["expert_losses"], key=result["expert_losses"].get)
            result["dominant_expert"] = dom
            result["applied"] = self.orchestration_enabled
            _logger.info("[P507] 认知统筹: dominant=%s (loss=%.4f), total=%.4f",
                         dom, result["expert_losses"][dom],
                         result["total_cognitive_loss"])
        return result


def get_era_moe_gate(**kwargs) -> EraMoEGate:
    """模块级单例（配置化入口，供引擎/编排复用）

    惰性补注册：实例已构造但无专家（早期无配置调用先构造过），后续调用带
    config_path 时补注册专家并重建路由门（幂等，不影响已装配状态）。
    """
    inst = getattr(get_era_moe_gate, "_instance", None)
    if inst is None:
        inst = EraMoEGate(**kwargs)
        get_era_moe_gate._instance = inst
    elif inst.num_experts == 0 and kwargs.get("config_path"):
        inst.register_experts_from_config(kwargs["config_path"])
    return inst
