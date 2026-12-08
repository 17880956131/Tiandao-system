r"""
意识集合统一编排器 (Consciousness Ensemble Orchestrator)

架构:
  64个意识/认知组件 → 10层管道 → 统一训练循环
  ├─ Layer1: 认知核心 (4D矩阵 + 涌现矩阵)
  ├─ Layer2: 希尔伯特量子 (叠加/幺正/Born)
  ├─ Layer3: 频率波动 (编码/解码/记忆)
  ├─ Layer4: 可训练桥接器 (8个PyTorch模块)
  ├─ Layer5: 量子认知 (认知+意识模块)
  ├─ Layer6: 元认知 (自省/优化/深度思考)
  ├─ Layer7: 自我模型 (身份/目标/价值观)
  ├─ Layer8: 递归认知 (五层存在→四神)
  ├─ Layer9: 监控告警 (漏洞/惯性/波形)
  └─ Layer10: 连续性 (时钟/快照/生命周期)

训练:
  感知输入 → 全部10层逐层forward → 收集每层损失 → 交叉一致性损失
  → 统一backward → 各层各自optimizer.step()
  
保存:
  data/checkpoints/ensemble/
    layer4_trainable.pt     (所有PyTorch可训练参数)
    ensemble_state.json     (所有NumPy运行时状态)
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.consciousness_ensemble_types import LayerState
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import os, json, logging, time, yaml, re
from typing import Any, Dict, List, Optional, Tuple


_logger = get_logger("ensemble")


class ConsciousnessEnsemble(BaseModule):
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            # [P208] 修复：使用 PROJECT_ROOT 锚定配置路径，避免相对路径解析错误
            _default = str(PROJECT_ROOT / "configs" / "cognitive" / "consciousness_ensemble.yaml")
            # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path as _get_cfg,
                )
                config_path = _get_cfg("consciousness_ensemble", required=False) or _default
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                _logger.debug("__init__ 执行失败: %s", e)
                config_path = _default

        self.config = self._load_config(config_path)
        self.layers: Dict[str, LayerState] = {}
        self._concept_dim = self.config.get("meta", {}).get("concept_dim", 128)
        self._frequency_dim = self.config.get("meta", {}).get("frequency_dim", 2048)
        self._total_steps = 0
        self._loss_history: List[Dict] = []
        self._cross_consistency = True

    def _load_config(self, path: str) -> dict:
        if not os.path.exists(path):
            _logger.warning("Config not found: %s, using defaults", path)
            return {"meta": {"concept_dim": 128, "frequency_dim": 2048}}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    # ─────────────────────────────────────────────────────────
    # BOOT: 初始化所有10层
    # ─────────────────────────────────────────────────────────

    def boot(self, teacher_adapter: Any = None) -> int:
        """
        配置驱动启动 — 遍历 YAML 中所有 `layer*` 键, 动态加载启用组件
        [P208-2b] 重构: 移除 11 个硬编码 _boot_layerN_xxx 方法, 改为统一通用流程
        [P208-2c] 增强: 支持 `@component_name` 引用语法, 用于跨层依赖注入 (H/hub)
        遵循 L13 优雅降级: 失败组件 log warning + 跳过, 不阻塞整体启动

        两阶段加载:
          Pass 1: 加载无 `@xxx` 引用的组件 (standalone)
          Pass 2: 加载有 `@xxx` 引用的组件, 从已加载组件解析引用
        """
        loaded = 0
        failed = 0
        skipped_disabled = 0
        deferred = []  # 待 pass 2 处理的组件

        layer_keys = sorted(
            [k for k in self.config.keys() if k.startswith("layer")],
            key=lambda x: (int(x.split("_")[0].replace("layer", "")), x),
        )
        _logger.info("Ensemble boot: %d layers in config", len(layer_keys))

        # === Pass 1: 加载无 @xxx 引用的组件 ===
        for layer_key in layer_keys:
            layer_cfg = self.config.get(layer_key, {})
            if not layer_cfg.get("enabled", True):
                continue
            # 从 layer_key 提取短名: layer2_hilbert → hilbert, layer11_meditation → meditation
            m = re.match(r'^layer\d+_(.+)$', layer_key)
            short_name = m.group(1) if m else layer_key
            layer = LayerState(name=short_name)
            layer_count = 0
            layer_failed = 0

            for comp_name, comp in layer_cfg.get("components", {}).items():
                if not comp.get("enabled", True):
                    skipped_disabled += 1
                    continue
                init_args = comp.get("init_args", {}) or {}
                # 检测是否有 @xxx 引用 → 延迟到 pass 2
                has_ref = any(isinstance(v, str) and v.startswith("@")
                              for v in init_args.values())
                if has_ref:
                    deferred.append({
                        "layer_key": layer_key,
                        "short_name": short_name,
                        "comp_name": comp_name,
                        "comp_cfg": comp,
                    })
                    continue
                # 无引用 — 直接加载
                ok = self._instantiate_component(short_name, comp_name, comp, layer)
                if ok:
                    layer_count += 1
                else:
                    layer_failed += 1
                    failed += 1

            if layer_count:
                self.layers[short_name] = layer
                loaded += layer_count
            if layer_failed:
                _logger.info("  [%s] pass1 summary: %d ok / %d failed",
                             short_name, layer_count, layer_failed)

        # === Pass 2: 加载有 @xxx 引用的组件 ===
        if deferred:
            _logger.info("Pass 2: resolving %d deferred components with @xxx references",
                         len(deferred))
            for d in deferred:
                short_name = d["short_name"]
                layer = self.layers.get(short_name)
                if layer is None:
                    layer = LayerState(name=short_name)
                # 解析 @xxx 引用
                init_args = dict(d["comp_cfg"].get("init_args", {}) or {})
                resolved_args = {}
                ref_missing = False
                for k, v in init_args.items():
                    if isinstance(v, str) and v.startswith("@"):
                        ref_name = v[1:]
                        ref_obj = self._find_loaded_component(ref_name)
                        if ref_obj is None:
                            _logger.warning("  ❌ [%s] %s: 引用 %s 未找到, 跳过",
                                           short_name, d["comp_name"], v)
                            failed += 1
                            ref_missing = True
                            break
                        resolved_args[k] = ref_obj
                    else:
                        resolved_args[k] = v
                if ref_missing:
                    continue
                # 用解析后的参数覆盖 init_args
                d["comp_cfg"] = dict(d["comp_cfg"])  # 浅拷贝避免修改原配置
                d["comp_cfg"]["init_args"] = resolved_args
                ok = self._instantiate_component(short_name, d["comp_name"],
                                                  d["comp_cfg"], layer)
                if ok:
                    self.layers[short_name] = layer
                    loaded += 1
                else:
                    failed += 1

        if teacher_adapter:
            self._teacher = teacher_adapter

        _logger.info("Ensemble booted: %d active, %d failed, %d disabled",
                     loaded, failed, skipped_disabled)
        return loaded

    def _instantiate_component(self, short_name: str, comp_name: str,
                                comp: Dict, layer: LayerState) -> bool:
        """通用组件实例化逻辑 — 返回 True 表示成功"""
        try:
            mod = __import__(comp["path"], fromlist=[comp["class"]])
            cls = getattr(mod, comp["class"])
            instance = cls(**comp.get("init_args", {}))
            layer.components[comp_name] = instance

            # PyTorch 可训练模块 → 注册优化器
            if isinstance(instance, nn.Module):
                layer.trainable_modules.append(instance)
                lr_scale = float(comp.get("lr_scale", 1.0))
                lr_key = short_name if short_name in self.config.get(
                        "training", {}).get("learning_rates", {}) else "default"
                lr = float(self.config.get("training", {}).get(
                    "learning_rates", {}).get(lr_key, 5e-4)) * lr_scale
                layer.optimizers.append(torch.optim.AdamW(
                    instance.parameters(), lr=lr))
                layer.loss_weights[comp_name] = float(comp.get("loss_weight", 0.1))
                n_params = sum(p.numel() for p in instance.parameters())
                _logger.info("  ✅ [%s] %s: %s (torch, %d params, lr=%.1e)",
                             short_name, comp_name, comp["class"], n_params, lr)
            else:
                _logger.info("  ✅ [%s] %s: %s (numpy/runtime)",
                             short_name, comp_name, comp["class"])
            return True
        except Exception as e:
            _logger.warning("  ❌ [%s] %s skip: %s", short_name, comp_name, str(e)[:120])
            return False

    def _find_loaded_component(self, name: str) -> Any:
        """在所有已加载层中查找指定名称的组件"""
        for layer in self.layers.values():
            if name in layer.components:
                return layer.components[name]
        return None

    # [P208-2b] 旧的 11 个 _boot_layerN_xxx 方法已删除
    # boot() 现在是配置驱动, 自动遍历 YAML 中所有 layer* 键

    # ─────────────────────────────────────────────────────────
    # TRAIN: 统一训练步骤
    # ─────────────────────────────────────────────────────────

    def train_step(self, perception: np.ndarray, concept_embeddings: List[np.ndarray],
                   consciousness_epochs: int = 50) -> Dict[str, float]:
        """
        单步训练: 感知→10层→收集损失→统一反向传播

        perception: 感知向量 (256维)
        concept_embeddings: 该步骤涉及的概念嵌入列表
        """
        step_losses = {}

        # 1. 认知核心更新 (NumPy, 无梯度)
        self._update_cognitive_core(perception)
        self._update_hilbert(perception)

        # 2. 训练 PyTorch 可训练层 (Layer2 HilbertTorch, Layer3-5)
        torch_losses = self._train_torch_layers(concept_embeddings, consciousness_epochs)
        step_losses.update(torch_losses)

        # 3. 交叉一致性损失
        cross = self._compute_cross_consistency()
        step_losses.update(cross)

        # 4. 元认知/自我/递归/监控 (NumPy, 只读)
        self._run_numpy_layers()

        # 5. [P208-9] FSEAM 灵魂工程闭环 — 产生真实数值 + 监控损失
        fseam_result = self.fseam_cycle()
        if fseam_result.get("cycle_active"):
            for check_name, loss_val in fseam_result.get("consistency_losses", {}).items():
                step_losses[check_name] = loss_val

        # 5.5 [P214] 统一 backward 真模型损失 (带梯度)
        # PredictiveCodingLayer 等真模型产生的 loss 在此处统一反传
        if hasattr(self, '_pending_real_losses') and self._pending_real_losses:
            try:
                total_real_loss = sum(self._pending_real_losses)
                total_real_loss.backward(retain_graph=True)
                self._pending_real_losses.clear()
                step_losses["real_total_backward"] = round(float(total_real_loss.item()), 5)
            except Exception as e:
                _logger.debug("[P214] 真模型 backward 失败 (降级): %s", e)
                self._pending_real_losses.clear()

        self._total_steps += 1
        self._loss_history.append(step_losses)
        return step_losses

    def _update_cognitive_core(self, perception: np.ndarray):
        layer = self.layers.get("cognitive_core")
        if not layer:
            return
        cm = layer.components.get("cognitive_consciousness_matrix")
        if cm:
            try:
                cm.update(perception, residual=True, residual_weight=0.3)
            except Exception as e:
                _logger.warning("_update_cognitive_core 执行失败: %s", e)

    def _update_hilbert(self, perception: np.ndarray):
        layer = self.layers.get("hilbert")
        if not layer:
            return
        hs = layer.components.get("hilbert_consciousness_space")
        if hs:
            try:
                weights = perception[:hs._dim] if hasattr(hs, '_dim') else perception[:64]
                hs.encode_superposition(weights.astype(np.complex64) if hasattr(
                    weights, 'astype') else np.array(weights, dtype=np.complex64))
                hs.evolve(dt=0.1)
            except Exception as e:
                _logger.warning("_update_hilbert 执行失败: %s", e)

    def _train_torch_layers(self, concept_embeddings: List[np.ndarray],
                            inner_epochs: int) -> Dict[str, float]:
        losses = {}
        if not concept_embeddings:
            return losses

        emb = concept_embeddings[0]  # 取第一个概念

        # Layer 4: 桥接器 — 自编码训练
        bridges = self.layers.get("bridges")
        if bridges:
            adapter = bridges.components.get("emergent_consciousness_adapter")
            if adapter and bridges.trainable_modules:
                # 找到adapter对应的optimizer
                adapter_idx = None
                for i, m in enumerate(bridges.trainable_modules):
                    if m is adapter:
                        adapter_idx = i
                        break
                if adapter_idx is not None and adapter_idx < len(bridges.optimizers):
                    opt = bridges.optimizers[adapter_idx]
                else:
                    opt = bridges.optimizers[0] if bridges.optimizers else None

                if opt is not None:
                    fd = getattr(adapter, 'frequency_dim', self._frequency_dim)
                    for e in range(inner_epochs):
                        tot = 0.0
                        for c_emb_np in concept_embeddings:
                            opt.zero_grad(set_to_none=True)
                            c_emb = torch.tensor(c_emb_np[:128], dtype=torch.float32).unsqueeze(0)
                            out = adapter.forward(c_emb)
                            r = (fd + 127) // 128
                            tgt = torch.tensor(np.tile(c_emb_np[:128], r)[:fd],
                                               dtype=torch.float32).unsqueeze(0)
                            loss = F.mse_loss(out["frequency_spectrum"], tgt)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                            opt.step()
                            tot += loss.item()
                        if e % 10 == 0:
                            _logger.debug("  adapter epoch %d: loss=%.5f", e, tot / len(concept_embeddings))
                    losses["cs_adapter_loss"] = round(tot / len(concept_embeddings), 5)

            # TCB: wave_delta_loss
            tcb = bridges.components.get("trainable_consciousness_bridge")
            if tcb and bridges.trainable_modules:
                tcb_idx = None
                for i, m in enumerate(bridges.trainable_modules):
                    if m is tcb:
                        tcb_idx = i
                        break
                if tcb_idx is not None and tcb_idx < len(bridges.optimizers):
                    opt2 = bridges.optimizers[tcb_idx]
                    opt2.zero_grad(set_to_none=True)
                    try:
                        c_loss = tcb.wave_delta_loss(0.5, 0.3, 1.0)
                        if c_loss.item() > 0:
                            c_loss.backward()
                            opt2.step()
                            losses["cs_tcb_loss"] = round(c_loss.item(), 5)
                    except Exception as e:
                        _logger.warning("_train_torch_layers 执行失败: %s", e)

        return losses

    def _compute_cross_consistency(self) -> Dict[str, float]:
        losses = {}
        if not self._cross_consistency:
            return losses

        cross_cfg = self.config.get("cross_consistency", {})
        if not cross_cfg.get("enabled", True):
            return losses

        for check in cross_cfg.get("checks", []):
            try:
                sw = check.get("loss_weight", 0.02)
                parts_s = check["source"].split(".")
                parts_t = check["target"].split(".")

                src_layer = self.layers.get(
                    {"hilbert": "hilbert", "cognitive": "cognitive_core",
                     "bridges": "bridges", "quantum": "quantum",
                     "self_model": "self_model", "metacognition": "metacognition"
                     }.get(parts_s[0], parts_s[0]))
                tgt_layer = self.layers.get(
                    {"hilbert": "hilbert", "cognitive": "cognitive_core",
                     "bridges": "bridges", "quantum": "quantum",
                     "self_model": "self_model", "metacognition": "metacognition"
                     }.get(parts_t[0], parts_t[0]))

                if not src_layer or not tgt_layer:
                    continue

                src_comp = src_layer.components.get(parts_s[0] if len(parts_s) == 2 else parts_s[0])
                tgt_comp = tgt_layer.components.get(parts_t[0] if len(parts_t) == 2 else parts_t[0])

                if src_comp is None or tgt_comp is None:
                    continue

                # 尝试读取属性
                sv = getattr(src_comp, parts_s[-1], None)
                tv = getattr(tgt_comp, parts_t[-1], None)

                if sv is not None and tv is not None:
                    sv = float(sv) if not isinstance(sv, (list, np.ndarray)) else sv
                    tv = float(tv) if not isinstance(tv, (list, np.ndarray)) else tv
                    if isinstance(sv, (int, float)) and isinstance(tv, (int, float)):
                        losses["cross_{}".format(check["name"])] = round(
                            abs(sv - tv) * sw * 100, 5)
            except Exception as e:
                _logger.warning("_compute_cross_consistency 执行失败: %s", e)

        return losses

    def _run_numpy_layers(self):
        for lname in ["metacognition", "self_model", "recursive", "monitoring", "continuity"]:
            layer = self.layers.get(lname)
            if not layer:
                continue
            # 自省运行
            for name, comp in layer.components.items():
                try:
                    if hasattr(comp, "tick"):
                        comp.tick()
                    if hasattr(comp, "introspect"):
                        comp.introspect({})
                except Exception as e:
                    _logger.warning("_run_numpy_layers 执行失败: %s", e)

    # ─────────────────────────────────────────────────────────
    # FSEAM 灵魂工程闭环 (Self → Experience → Affect → Memory → Self)
    # [P208-4/5] 配置驱动 — 从 YAML fseam 段读取支柱映射, 不硬编码
    # 参考: 抖音"小凌灵魂工程" + Pachocki 对齐框架
    # ─────────────────────────────────────────────────────────

    def fseam_cycle(self, perception: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        执行一次 FSEAM 灵魂因果闭环:
          Self(身份/目标) → Experience(感知/编码) → Affect(价值评估)
          → Memory(巩固) → (回注 Self)

        配置驱动: 从 self.config["fseam"]["pillars"] 读取每个支柱的组件列表,
        收集每个组件的 output_attr, 计算跨支柱一致性损失.

        Returns:
          {
            "pillar_outputs": {self: val, experience: val, affect: val, memory: val},
            "consistency_losses": {check_name: loss_val, ...},
            "cycle_active": bool
          }
        """
        fseam_cfg = self.config.get("fseam", {})
        if not fseam_cfg.get("enabled", False):
            return {"pillar_outputs": {}, "consistency_losses": {},
                    "cycle_active": False}

        pillars_cfg = fseam_cfg.get("pillars", {})
        flow = fseam_cfg.get("causal_flow", ["self", "experience", "affect", "memory"])
        pillar_outputs: Dict[str, float] = {}
        pillar_components: Dict[str, List[str]] = {}

        # === 1. 按因果流顺序收集每个支柱的输出 ===
        for pillar_name in flow:
            pillar = pillars_cfg.get(pillar_name, {})
            comp_names = pillar.get("components", [])
            output_attr = pillar.get("output_attr", "coherence")
            active_components = []
            values = []

            for cn in comp_names:
                comp = self._find_loaded_component(cn)
                if comp is None:
                    continue
                active_components.append(cn)
                # 尝试读取 output_attr
                val = getattr(comp, output_attr, None)
                # [P208-8] 如果是 callable (如 coherence() 方法), 调用它
                if callable(val):
                    try:
                        val = val()
                    except Exception as e:
                        _logger.warning("fseam_cycle 执行失败: %s", e)
                        val = None
                if val is None:
                    # 回退到通用属性
                    for fallback in ["coherence", "energy", "entropy", "novelty"]:
                        fb = getattr(comp, fallback, None)
                        if callable(fb):
                            try:
                                fb = fb()
                            except Exception as e:
                                _logger.warning("fseam_cycle 执行失败: %s", e)
                                fb = None
                        val = fb
                        if val is not None:
                            break
                if val is not None:
                    try:
                        if isinstance(val, (int, float)):
                            values.append(float(val))
                        elif isinstance(val, (np.ndarray, torch.Tensor)):
                            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else val
                            values.append(float(np.mean(arr)))
                    except Exception as e:
                        _logger.warning("fseam_cycle 执行失败: %s", e)

            pillar_components[pillar_name] = active_components
            pillar_outputs[pillar_name] = (float(np.mean(values)) if values else 0.5)

        # === 2. 跨支柱一致性损失 (Pachocki 对齐) ===
        # [P212 修复] 移除 *100 放大系数 — 不同支柱本就有数值差异,
        # 放大 100 倍会导致损失虚假膨胀 (0.45 差异 → 1.8 损失, 无意义)
        # 正确做法: 损失 = 不对齐程度 × 权重 (0-1 范围)
        losses: Dict[str, float] = {}
        for check in fseam_cfg.get("consistency_checks", []):
            try:
                src_pillar = check.get("source_pillar", "")
                tgt_pillar = check.get("target_pillar", "")
                w = float(check.get("loss_weight", 0.02))
                sv = pillar_outputs.get(src_pillar, 0.5)
                tv = pillar_outputs.get(tgt_pillar, 0.5)
                # 对齐度 = 1 - |sv - tv| (越接近越好)
                # 损失 = 不对齐程度 × 权重 (范围 0-w, 不放大)
                alignment = 1.0 - abs(sv - tv)
                loss = (1.0 - alignment) * w  # [P212] 移除 *100
                losses[check["name"]] = round(loss, 5)
            except Exception as e:
                _logger.warning("fseam_cycle 执行失败: %s", e)
                continue

        # === 2.5 [P214] 接入真模型训练损失 (带梯度) ===
        # PredictiveCodingLayer.train_step() 产生真实梯度, 可回传到 HilbertConsciousnessSpace
        real_model_losses = self._run_real_model_training(pillar_outputs)
        losses.update(real_model_losses)

        # === 3. [P210] LLM Wiki: 深度阅读环节 (Experience → Memory 之间) ===
        # 计算重心前置: 在 Experience 输出后, Memory 输入前, 执行深度阅读
        # 将感知输入深度总结为知识, 而非只存权重
        deep_read_result = self._deep_read_experience(perception, pillar_outputs, flow)

        # === 4. 因果传递: 前一支柱调制后一支柱 (state 增益) ===
        # 简单实现: 后一支柱的输出 += 前一支柱输出 × 0.1 (弱耦合)
        # 真实训练时由 train_step 的 backward 完成梯度传递
        for i in range(1, len(flow)):
            prev = pillar_outputs.get(flow[i - 1], 0.5)
            curr = pillar_outputs.get(flow[i], 0.5)
            pillar_outputs[flow[i]] = curr * 0.9 + prev * 0.1  # 弱因果耦合

        cycle_active = sum(len(v) for v in pillar_components.values()) > 0

        _logger.debug("FSEAM cycle: %s | losses: %s | deep_read: %s",
                       {k: round(v, 3) for k, v in pillar_outputs.items()},
                       losses, deep_read_result.get('read_count', 0))

        return {
            "pillar_outputs": pillar_outputs,
            "pillar_components": pillar_components,
            "consistency_losses": losses,
            "cycle_active": cycle_active,
            # [P210] LLM Wiki 深度阅读结果
            "deep_read": deep_read_result,
        }

    def _run_real_model_training(self, pillar_outputs: Dict[str, float]) -> Dict[str, float]:
        """[P214] 接入真模型训练 — 产生带梯度的损失

        之前 FSEAM 循环只读 output_attr (numpy 标量), 不产生梯度
        现在调用真模型的 train_step(), 产生可 backward 的损失

        接入的真模型:
          - PredictiveCodingLayer.train_step() → 真实预测编码损失 (梯度→HilbertConsciousnessSpace)

        Returns:
            Dict[str, float]: 损失字典 (供 train_step 统一 backward)
        """
        losses = {}

        # 1. PredictiveCodingLayer (Affect 支柱) — 真实预测编码损失
        pcl = self._find_loaded_component("predictive_coding_layer")
        hs = self._find_loaded_component("hilbert_consciousness_space")

        if pcl is not None and hs is not None:
            try:
                # 调用可训练版本的 train_step (带梯度)
                if hasattr(pcl, 'train_step'):
                    result = pcl.train_step(hs, dt=0.1)
                    if isinstance(result, dict) and "loss" in result:
                        loss_tensor = result["loss"]
                        # 存储带梯度的 loss (供 ensemble train_step 统一 backward)
                        if not hasattr(self, '_pending_real_losses'):
                            self._pending_real_losses = []
                        self._pending_real_losses.append(loss_tensor)
                        losses["real_predictive_coding_loss"] = round(float(loss_tensor.item()), 5)
                        _logger.debug("[P214] PredictiveCodingLayer 真训练损失: %.5f",
                                     float(loss_tensor.item()))
            except Exception as e:
                _logger.debug("[P214] PredictiveCodingLayer 真训练失败 (降级): %s", e)

        return losses

    def _deep_read_experience(self, perception: Optional[np.ndarray],
                              pillar_outputs: Dict[str, float],
                              flow: List[str]) -> Dict[str, Any]:
        """[P210] LLM Wiki 深度阅读: 在 Experience → Memory 之间执行

        计算重心前置: 将感知输入深度总结为知识 (概念+文章+链接)
        不只存权重, 还存人类可读的维基文章

        Returns:
            Dict: 深度阅读统计 (概念数/文章数/链接数)
        """
        try:
            # 找到 DynamicConceptHub 组件 (Memory 支柱)
            concept_hub = self._find_loaded_component("dynamic_concept_hub")
            if concept_hub is None:
                # 优雅降级: 无 concept hub, 跳过深度阅读
                return {"active": False, "reason": "no concept hub"}

            # 延迟导入 DeepReader (避免硬依赖)
            try:
                from common.L4_0_engines.cognitive.concepts.deep_reader import (
                    DeepReader, DeepReaderIntegrator
                )
            except ImportError as e:
                _logger.debug("_deep_read_experience 执行失败: %s", e)
                return {"active": False, "reason": "DeepReader import failed"}

            # 初始化集成器 (惰性)
            if not hasattr(self, "_deep_reader_integrator"):
                reader = DeepReader(concept_dim=self._concept_dim)
                self._deep_reader_integrator = DeepReaderIntegrator(
                    concept_hub=concept_hub,
                    deep_reader=reader,
                )

            # 获取 Experience 支柱的输出作为深度阅读输入
            experience_value = pillar_outputs.get("experience", 0.5)
            # 如果有 perception 输入, 用它作为深度阅读的素材
            if perception is not None:
                experience_input = perception
            else:
                # 无 perception 时, 用 pillar_outputs 构造伪输入
                experience_input = np.array(
                    [experience_value * 2.0 - 1.0], dtype=np.float32
                )

            # 执行深度阅读 + 集成到知识库
            result = self._deep_reader_integrator.integrate(experience_input)

            return {
                "active": True,
                "read_count": result.get('read_count', 0),
                "concepts_added": result.get('concepts_added', 0),
                "relations_added": result.get('relations_added', 0),
                "article_generated": result.get('article_generated', False),
                "stats": result.get('stats', {}),
            }

        except Exception as e:
            _logger.warning("[P210] 深度阅读失败, 优雅降级: %s", e)
            return {"active": False, "reason": str(e)}

    # ─────────────────────────────────────────────────────────
    # 批量训练（配合distill_step使用）
    # ─────────────────────────────────────────────────────────

    def train_consciousness_batch(self, all_embeddings: List[np.ndarray],
                                   inner_epochs: int = 50) -> Dict[str, float]:
        """
        批量训练: 桥接器自编码 + 三元涌现核心 (时间累积→自指涉→吸引子)
        """
        results = {}

        # 1. 桥接器自编码训练
        bridge_loss = self._train_torch_layers(all_embeddings, inner_epochs).get(
            "cs_adapter_loss", 0.0)
        results["bridge_loss"] = round(bridge_loss, 5)

        # 2. 意识涌现三元训练
        emg = self.layers.get("emergence")
        if emg and all_embeddings:
            results.update(self._train_emergence_triad(all_embeddings, 20))

        return results

    def _train_emergence_triad(self, embeddings: List[np.ndarray],
                                epochs: int = 5) -> Dict[str, float]:
        """
        三元核心训练:
          sensory_seq → temporal.reset → 逐帧喂入temporal → 获取意识流
          → self_ref.forward(cons_flow) → 闭环自指涉
          → attractor.forward(cons_state) → 吸引子动力学

        每epoch遍历所有embedding, 按时间顺序模拟10帧序列
        """
        emg = self.layers.get("emergence")
        if not emg:
            return {}

        temporal = emg.components.get("temporal_accumulator")
        self_ref = emg.components.get("self_referential_loop")
        attractor = emg.components.get("attractor_dynamics")

        if not temporal or not self_ref or not attractor:
            return {}

        # 找到每个模块对应的 optimizer
        mod_to_opt = {}
        for i, m in enumerate(emg.trainable_modules):
            if i < len(emg.optimizers):
                mod_to_opt[id(m)] = emg.optimizers[i]

        all_losses = {}
        for epoch in range(epochs):
            for opt in emg.optimizers:
                opt.zero_grad(set_to_none=True)

            if hasattr(temporal, 'reset'):
                temporal.reset()
            if hasattr(self_ref, 'reset'):
                self_ref.reset()
            if hasattr(attractor, 'reset'):
                attractor.reset()

            total_loss = torch.tensor(0.0, device=torch.device('cpu'))
            count = 0

            for emb in embeddings:
                s = torch.tensor(emb[:128], dtype=torch.float32).unsqueeze(0)
                count += 1

                temp_out = temporal.forward(s)
                temp_loss = temp_out["novelty"].mean()

                flow = temp_out["flow"]
                ref_loss = self_ref.compute_self_reference_loss(flow)

                cons = self_ref.get_current_consciousness()
                if cons is None:
                    cons = flow.detach()
                att_losses = attractor.compute_attractor_loss(cons)

                step_loss = temp_loss + ref_loss + att_losses["attractor_total"]
                total_loss = total_loss + step_loss / len(embeddings)

            total_loss.backward()

            for opt in emg.optimizers:
                torch.nn.utils.clip_grad_norm_(
                    [p for pg in opt.param_groups for p in pg["params"]
                     if p.grad is not None], 2.0)
                opt.step()

            if epoch == 0 or epoch == epochs - 1:
                lyap = attractor.get_lyapunov_estimate() if hasattr(attractor, 'get_lyapunov_estimate') else 0.0
                _logger.debug("  emergence epoch %d: loss=%.5f  lyapunov=%.4f",
                             epoch, total_loss.item() / max(1, count), lyap)

        all_losses["emergence_loss"] = round(float(total_loss.item() / max(1, count)), 5)
        return all_losses

    # ─────────────────────────────────────────────────────────
    # 保存/加载
    # ─────────────────────────────────────────────────────────

    def save_all(self, base_dir: str = path_canon.canonicalize("data/checkpoints/ensemble")):
        if not os.path.isabs(base_dir):
            base_dir = str(PROJECT_ROOT / base_dir)
        os.makedirs(base_dir, exist_ok=True)

        # 保存所有PyTorch可训练模块
        torch_state = {}
        for lname, layer in self.layers.items():
            for i, m in enumerate(layer.trainable_modules):
                key = "{}_{}".format(lname, i)
                torch_state[key] = m.state_dict()

        torch.save(torch_state, os.path.join(base_dir, "all_trainable.pt"))
        _logger.info("Saved %d trainable modules to ensemble/", len(torch_state))

        # 保存涌现三元模块
        emg = self.layers.get("emergence")
        if emg and emg.components:
            emg_dir = os.path.join(base_dir, "emergence")
            os.makedirs(emg_dir, exist_ok=True)
            for name, comp in emg.components.items():
                if isinstance(comp, nn.Module):
                    torch.save(comp.state_dict(),
                              os.path.join(emg_dir, "{}.pt".format(name)))
            _logger.info("Saved emergence triad to ensemble/emergence/")

        # 保存运行时状态摘要
        runtime = {
            "steps": self._total_steps,
            "last_loss": self._loss_history[-5:] if self._loss_history else [],
        }
        with open(os.path.join(base_dir, "runtime_state.json"), "w") as f:
            json.dump(runtime, f, indent=2, ensure_ascii=False)

    def load_all(self, base_dir: str = path_canon.canonicalize("data/checkpoints/ensemble")) -> bool:
        path = os.path.join(base_dir, "all_trainable.pt")
        if not os.path.exists(path):
            return False
        state = torch.load(path, map_location="cpu", weights_only=False)
        for lname, layer in self.layers.items():
            for i, m in enumerate(layer.trainable_modules):
                key = "{}_{}".format(lname, i)
                if key in state:
                    m.load_state_dict(state[key])
        _logger.info("Loaded ensemble from %s", path)
        return True

    # ─────────────────────────────────────────────────────────
    # 状态查询
    # ─────────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        components = []
        for lname, layer in self.layers.items():
            for cname in layer.components:
                is_trainable = any(isinstance(
                    layer.components[cname], m.__class__)
                    for m in layer.trainable_modules)
                components.append("{}::{} ({})".format(
                    lname, cname, "torch" if is_trainable else "numpy"))

        return {
            "total_layers": len(self.layers),
            "total_components": len(components),
            "trainable_params": sum(
                sum(p.numel() for p in m.parameters())
                for layer in self.layers.values() for m in layer.trainable_modules),
            "steps": self._total_steps,
            "components": components[:10],
        }

