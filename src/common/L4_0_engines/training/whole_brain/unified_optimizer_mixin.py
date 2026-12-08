# -*- coding: utf-8 -*-
"""
UnifiedOptimizerMixin — 统一优化器 Mixin

[P361] 升级统一优化器，为未来模态留接口

设计理念：
- 按模态/角色分组注册参数，每组保留自己的 lr/wd
- 支持动态添加新模态（视觉/听觉/语言/触觉/自监督/...）
- 自动去重，避免同一个参数被多个组重复收集
- 配置驱动：从 unified_training.yaml 读取各组的 lr/wd

使用方式：
    # 注册参数组
    engine.register_optimizer_group("vision", vision_encoder.parameters(), lr=1e-3)
    engine.register_optimizer_group("audio", audio_encoder.parameters(), lr=1e-4)
    
    # 构建统一优化器
    optimizer = engine.build_unified_optimizer()
    
    # 训练时用统一优化器
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

创建时间：2026-09-21
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.optim as optim

logger = logging.getLogger(__name__)


class UnifiedOptimizerMixin:
    """统一优化器 Mixin — 支持多模态分组注册"""

    def _ensure_unified_opt_initialized(self):
        """[P361] 确保统一优化器 Mixin 已初始化（lazy 模式）"""
        if not hasattr(self, '_optimizer_groups'):
            self._optimizer_groups: Dict[str, Dict[str, Any]] = {}
        if not hasattr(self, '_unified_optimizer'):
            self._unified_optimizer: Optional[optim.Optimizer] = None
        if not hasattr(self, '_unified_scheduler'):
            self._unified_scheduler = None

    def register_optimizer_group(
        self,
        name: str,
        params,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
    ) -> bool:
        """注册一个优化器参数组

        Args:
            name: 组名（如 "vision", "audio", "language", "self_supervised"）
            params: 参数列表或模型参数
            lr: 学习率
            weight_decay: 权重衰减

        Returns:
            是否注册成功
        """
        # [P361] 确保已初始化
        self._ensure_unified_opt_initialized()

        # 处理 nn.Module 的情况
        if hasattr(params, 'parameters'):
            params = list(params.parameters())
        elif hasattr(params, 'get_trainable_params'):
            # [P711] 非 nn.Module 但实现 TrainableComponent 接口：用 get_trainable_params 提取
            try:
                params = list(params.get_trainable_params())
            except Exception as _e:
                logger.warning("[P711] 组 %s get_trainable_params 提取失败: %r", name, _e)
                return False

        # 过滤掉不需要梯度的参数
        # [P711] 显式捕获不可迭代异常（原静默 debug 吞掉导致"注册产出0组"根因难定位）
        try:
            trainable_params = [p for p in params if p.requires_grad]
        except TypeError as _te:
            logger.warning(
                "[P711] 组 %s 参数不可迭代（类型=%s，实现 get_trainable_params 或 nn.Module 后可注册）: %s",
                name, type(params).__name__, str(_te)[:120])
            return False
        except Exception as _e:  # noqa: BLE001
            logger.warning("[P711] 组 %s 参数过滤异常（类型=%s）: %r", name, type(params).__name__, _e)
            return False
        if not trainable_params:
            logger.warning("[UnifiedOpt] 组 %s 没有可训练参数，跳过", name)
            return False

        self._optimizer_groups[name] = {
            "params": trainable_params,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
        }
        logger.info("[UnifiedOpt] 注册组 %s: %d 参数, lr=%.2e",
                     name, len(trainable_params), lr)
        return True

    def register_group_from_config(self, name: str, params) -> bool:
        """从配置文件注册优化器参数组（配置化）

        从 unified_training.yaml 的 optimizer.groups.<name> 读取 lr 和 weight_decay。

        Args:
            name: 组名（如 "vision", "audio", "language"）
            params: 参数列表或模型参数

        Returns:
            是否注册成功
        """
        # 从配置读取
        cfg = self._load_optimizer_group_config(name)
        if cfg is None:
            # [P866-调参] 配置未命中时按组件名关键词推断 lr（配置显式优先，推断兜底——
            #   128 优化器组仅 13 组显式配置，其余全走默认 1e-3 导致量纲失衡：语言 loss 6-9
            #   与感知 loss 0.02-0.14 同 lr，低 loss 组件被高 loss 组件梯度淹没）。运行实证：
            #   57892 段 R0009——language_four_head loss=8.71 vs attention 0.02~0.14。
            cfg = {"lr": self._infer_group_lr(name), "weight_decay": 1e-5}

        return self.register_optimizer_group(
            name, params,
            lr=cfg.get("lr", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-5),
        )

    def _infer_group_lr(self, name: str) -> float:
        """[P866-调参] 按组件名关键词推断学习率（量纲分层兜底）。

        推断层级（由低到高 loss 量纲反向设计）：
          - 语言/RL/SNN 类：loss 量纲高（语言 6-9；RL/SNN 稀疏），需低 lr 稳定 → 1e-4 / 2e-4
          - 感知/编码/注意力：loss 低（0.0x-0.15），可中 lr 快速收敛 → 5e-4
          - 认知/图/知识/记忆：loss 中（0.4-0.5），中 lr → 3e-4
          - 生成/世界模型/VAE/JEPA：重建类 loss 中高，中高 lr → 1e-3
          - 默认 3e-4
        """
        n = (name or "").lower()
        # 语言/文本（loss 高 6-9，低 lr 稳定）
        if any(k in n for k in ("language", "hermes", "sft", "semantic", "text", "tokenizer",
                                "multimodal_language", "cognitive_language", "kv_merge")):
            return 1e-4
        # RL/动作/决策（策略梯度不稳定，低 lr）
        if any(k in n for k in ("rl", "ppo", "reward", "action", "motor", "basal",
                                "cerebellum", "vla", "intrinsic", "dopamine")):
            return 1e-4
        # SNN/脉冲/液态/STDP（稀疏脉冲，低 lr）
        if any(k in n for k in ("snn", "spike", "liquid", "stdp", "lif", "pulse", "neuron")):
            return 2e-4
        # 生成/世界模型/VAE/JEPA（重建 loss 中高，中高 lr）
        if any(k in n for k in ("vae", "jepa", "world_model", "generative", "brush",
                                "drawing", "render", "latent", "ae", "universal_subspace")):
            return 1e-3
        # 感知/编码/注意力（loss 低，中 lr 快速收敛）
        if any(k in n for k in ("perception", "attention", "encoder", "vision", "audio",
                                "touch", "tactile", "wifi", "multimodal", "sensory",
                                "visual", "shared_vision", "cross_modal", "fusion")):
            return 5e-4
        # 认知/图/知识/记忆/推理（loss 中，中 lr）
        if any(k in n for k in ("graph", "knowledge", "memory", "hippocampus", "cognitive",
                                "reasoning", "consciousness", "distill", "emergence",
                                "causal", "recursive", "thalamus", "mind_map")):
            return 3e-4
        return 3e-4  # 默认

    def _load_optimizer_group_config(self, group_name: str) -> Optional[Dict[str, Any]]:
        """从配置文件读取指定组的优化器配置"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training")
            if cfg is None:
                return None
            opt_cfg = cfg.get("optimizer", {})
            groups = opt_cfg.get("groups", {})
            return groups.get(group_name)
        except Exception as e:
            logger.debug("[UnifiedOpt] 读取配置失败: %s", str(e)[:100])
            return None

    def get_configured_group_names(self) -> List[str]:
        """获取配置文件里定义的所有组名"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training")
            if cfg is None:
                return []
            opt_cfg = cfg.get("optimizer", {})
            groups = opt_cfg.get("groups", {})
            return list(groups.keys())
        except Exception as e:
            logger.warning("get_configured_group_names 执行失败: %s", e)
            return []

    def auto_discover_and_register(self) -> Dict[str, bool]:
        """自动发现所有模型组件并注册到统一优化器

        扫描 self 上的属性，找到所有模型组件，
        按配置文件里的组名匹配，自动注册。

        Returns:
            每个组的注册结果 {组名: 是否成功}
        """
        results = {}

        # 组件属性名 → 组名 映射
        # 格式: (属性名, 组名)
        component_mapping = [
            ("_visual_encoder", "vision"),
            ("_audio_encoder", "audio"),
            ("_tactile_encoder", "tactile"),        # 触觉编码器（已接入）
            ("_language_model", "language"),
            ("_standard_language_model", "language"),  # 复用 language 组
            ("_world_model", "world_model"),        # 世界模型（待接入）
            ("_world_model_simulator", "world_model"),  # 复用 world_model 组
            ("_self_supervised_component", "self_supervised"),  # 自监督组件
        ]

        for attr_name, group_name in component_mapping:
            component = getattr(self, attr_name, None)
            if component is None:
                results[group_name] = False
                continue

            # 检查是不是 nn.Module
            if not hasattr(component, 'parameters'):
                results[group_name] = False
                continue

            # 从配置注册
            success = self.register_group_from_config(group_name, component)
            results[group_name] = success

        # 同时注册所有 trainable_components
        for comp_name, comp in getattr(self, '_trainable_components', {}).items():
            # 把 trainable_components 也加进来
            try:
                self.register_group_from_config(comp_name, comp)
                results[comp_name] = True
            except Exception as e:
                logger.warning("auto_discover_and_register 执行失败: %s", e)
                results[comp_name] = False

        registered = sum(1 for v in results.values() if v)
        logger.info(
            "[UnifiedOpt] 自动发现完成: %d/%d 个组件已注册",
            registered, len(results),
        )
        return results

    def unregister_optimizer_group(self, name: str) -> bool:
        """移除一个优化器参数组"""
        if name in self._optimizer_groups:
            del self._optimizer_groups[name]
            logger.info("[UnifiedOpt] 移除组 %s", name)
            return True
        return False

    def get_optimizer_group_names(self) -> List[str]:
        """获取所有已注册的组名"""
        return list(self._optimizer_groups.keys())

    def build_unified_optimizer(
        self,
        optimizer_type: str = "AdamW",
        base_lr: float = 1e-3,
    ) -> Optional[optim.Optimizer]:
        """构建统一优化器

        把所有注册的参数组合并成一个优化器，每组保留自己的 lr/wd。

        Args:
            optimizer_type: 优化器类型（AdamW / Adam / SGD）
            base_lr: 默认学习率（用于没有指定 lr 的组）

        Returns:
            统一优化器实例
        """
        # [P361] 确保已初始化
        self._ensure_unified_opt_initialized()

        if not self._optimizer_groups:
            logger.warning("[UnifiedOpt] 没有注册任何参数组，无法构建优化器")
            return None

        # 按 id 去重
        seen: set = set()
        param_groups: List[Dict[str, Any]] = []

        for group_name, group_cfg in self._optimizer_groups.items():
            unique_params = []
            for p in group_cfg["params"]:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                unique_params.append(p)

            if unique_params:
                param_groups.append({
                    "params": unique_params,
                    "lr": group_cfg["lr"],
                    "weight_decay": group_cfg["weight_decay"],
                    "name": group_name,
                })

        if not param_groups:
            logger.warning("[UnifiedOpt] 去重后没有剩余参数")
            return None

        # 创建优化器
        # [P711] torch._dynamo 探针兼容：本 torch 版本的 optimizer 构造会触发
        # import torch._dynamo，其 trace_rules 构建器对候选名单做 find_spec 探测
        # （名单含 onnxruntime/cv2 等）——P608 闸门 find_spec 直接 raise → 构建失败
        # （P711 实测：[P608-native-gate] 禁入原生模块 'onnxruntime' 出自
        # torch/_dynamo/trace_rules.py add()→find_spec）。探测只查 spec、不装载任何
        # 原生库（P608 闸门语义=禁装载），故在构造窗口临时挂起闸门 finder，构造后
        # finally 立即恢复——闸门对真实 import 的拦截语义不变。
        _gates = [m for m in sys.meta_path if getattr(m, "_p608_gate", False)]
        try:
            if _gates:
                for _g in _gates:
                    sys.meta_path.remove(_g)
            if optimizer_type == "AdamW":
                self._unified_optimizer = optim.AdamW(param_groups, lr=base_lr)
            elif optimizer_type == "Adam":
                self._unified_optimizer = optim.Adam(param_groups, lr=base_lr)
            elif optimizer_type == "SGD":
                self._unified_optimizer = optim.SGD(param_groups, lr=base_lr, momentum=0.9)
            else:
                self._unified_optimizer = optim.AdamW(param_groups, lr=base_lr)
        finally:
            if _gates:
                for _g in reversed(_gates):
                    sys.meta_path.insert(0, _g)

        total_params = sum(len(g["params"]) for g in param_groups)
        # [P543 第2轮] 汇总口径：持有量 vs 可训量分开
        _trainable_count = sum(
            1 for g in param_groups for p in g["params"] if getattr(p, "requires_grad", False))
        _source = "whitelist" if param_groups else "fallback"
        logger.info(
            "[UnifiedOpt] 统一优化器构建完成: %d 组 / %d 参数 / %s",
            len(param_groups), total_params, optimizer_type,
        )
        logger.info(
            "[WEIGHTSET] optimizer_summary: param_groups=%d total_params=%d trainable_params=%d source=%s",
            len(param_groups), total_params, _trainable_count, _source,
        )

        # 同时赋值给 self.optimizer（兼容旧代码）
        # 不管原来有没有，都设置成统一优化器
        self.optimizer = self._unified_optimizer

        # [P866 P2] 梯度检查点接线（复用既有 GradientCheckpointManager/apply_checkpoint，
        # 禁新实现、禁装饰器 P340）：配置门控 performance.gradient_checkpointing
        # （unified_training.yaml，P363）；checkpoint_layers=[] 时 apply_checkpointing
        # 选择性清单零命中=不包装任何层；幂等（_p866_gcp_applied 守卫，重复 build 不重复包装）；
        # 异常全吞降级。包装只改前向重计算路径，参数张量对象不变，优化器参数引用不受影响。
        try:
            if not getattr(self, "_p866_gcp_applied", False):
                from common.L2_0_tools.training.train_system.gradient_checkpoint import (
                    GradientCheckpointManager,
                    apply_checkpointing,
                )
                _gcp_cfg: Dict[str, Any] = {}
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config
                    _gcp_cfg = ((load_yaml_config("unified_training", required=False) or {})
                                .get("performance", {}) or {})
                    _gcp_cfg = _gcp_cfg.get("gradient_checkpointing", {}) or {}
                except Exception as _ce:  # noqa: BLE001
                    logger.debug("[P866-P2] gradient_checkpointing 配置读取失败(降级=不包装): %s", _ce)
                if _gcp_cfg.get("enabled", False):
                    # [P1004] 契约修复：区分"未配置/null"与"显式空清单"
                    #   None/缺失 → 传 None 给 apply_checkpointing = 自动扫描模式
                    #              （GradientCheckpointManager.should_checkpoint 按全局 enabled 判定）
                    #   []        → 传 [] = 显式不接线（保持原语义：不包装任何层）
                    #   非空列表  → 传列表 = 只包装指定层名
                    # 根因：原代码 list(cfg.get("checkpoint_layers") or []) 把 None 和 []
                    #       都归一为 []，导致"想自动扫描"被当成"显式不接线"，零命中。
                    _gcp_layers_raw = _gcp_cfg.get("checkpoint_layers", "MISSING")
                    if _gcp_layers_raw == "MISSING" or _gcp_layers_raw is None:
                        _gcp_layers = None  # 自动扫描
                    else:
                        _gcp_layers = list(_gcp_layers_raw)
                    _gcp_mgr = GradientCheckpointManager()
                    _gcp_mgr.enable()
                    _gcp_scanned = 0
                    _gcp_wrapped = 0
                    for _gcp_name, _gcp_comp in getattr(self, "_trainable_components", {}).items():
                        try:
                            if isinstance(_gcp_comp, torch.nn.Module):
                                apply_checkpointing(_gcp_comp, _gcp_mgr, _gcp_layers)
                                _gcp_scanned += 1
                                # [P1006] 数实际包装层数（CheckpointWrapper 直接子模块），
                                # 不再只打配置原值——cfg=[] 时 wrapped=0 即诚实报零，不冒充生效。
                                _gcp_wrapped += sum(
                                    1 for _c in _gcp_comp.children()
                                    if type(_c).__name__ == "CheckpointWrapper")
                        except Exception as _we:  # noqa: BLE001
                            logger.debug("[P866-P2] 组件 %s 包装跳过: %s", _gcp_name, _we)
                    self._p866_gcp_applied = True
                    logger.info(
                        "[P866-P2] 梯度检查点: 扫描 %d 组件, 实际包装 %d 层, cfg=%s",
                        _gcp_scanned, _gcp_wrapped,
                        "auto_scan" if _gcp_layers is None else (_gcp_layers or "[]"))
        except Exception as _e:  # noqa: BLE001
            logger.debug("[P866-P2] 梯度检查点接线失败(降级=不包装): %s", _e)

        # [P430 A9 修复] 统一图路径初始化 weight_safety（P356 接线缺口修复：
        # _init_weight_safety 原先只在 build_optimizer_mixin 路径调用，统一图 build_unified_optimizer
        # 未初始化 → C1/C2 退化检测+回滚与 [P430 A9] 行为哨兵在统一图下从未生效）
        if hasattr(self, "_init_weight_safety") and not hasattr(self, "_ws_enabled"):
            try:
                self._init_weight_safety()
            except Exception as e:  # noqa: BLE001
                logger.warning("[P356] weight_safety 初始化失败: %s", e)

        # [P738] lr 调度（warmup/decay——收敛显著性最后手段）
        # 配置化（P363）：unified_training.yaml lr_schedule 段；enabled=false/缺省 → 不建
        # scheduler（self.scheduler 保持 None → 训练循环 L645-646 跳过 → 原 lr 行为零回归）。
        # 实现：LambdaLR 按全局调度步更新各组 lr = 组初始 lr × 因子（warmup 线性升到
        # peak_ratio，之后线性 decay 到 final_ratio）。peak 用相对 ratio（各组注册 lr 不同，
        # 绝对 peak_lr 会破坏组间 lr 差异）。scheduler 挂 self.scheduler（训练循环已调）。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lr_cfg = (load_yaml_config("unified_training", required=False) or {}).get(
                "lr_schedule", {}) or {}
        except Exception as _e:  # noqa: BLE001
            logger.debug("[P738] lr_schedule 配置读取失败(用默认=关): %s", _e)
            _lr_cfg = {}
        if _lr_cfg.get("enabled"):
            _ws = max(1, int(_lr_cfg.get("warmup_steps", 10) or 10))
            _pk = float(_lr_cfg.get("peak_ratio", 1.0) or 1.0)
            _ds = max(0, int(_lr_cfg.get("decay_steps", 100) or 100))
            _fr = float(_lr_cfg.get("final_ratio", 0.3) or 0.3)

            def _lr_lambda(_step: int, _ws=_ws, _pk=_pk, _ds=_ds, _fr=_fr) -> float:
                if _step < _ws:
                    return (_step + 1) / _ws * _pk
                if _ds <= 0:
                    return _pk
                if _step < _ws + _ds:
                    _t = (_step - _ws) / _ds
                    return _pk - (_pk - _fr) * _t
                return _fr

            try:
                _sched = optim.lr_scheduler.LambdaLR(
                    self._unified_optimizer, _lr_lambda, last_epoch=-1)
                self.scheduler = _sched
                self._unified_scheduler = _sched
                logger.info(
                    "[P738] lr 调度已启用: warmup=%d peak_ratio=%.2f decay=%d final=%.2f",
                    _ws, _pk, _ds, _fr)
            except Exception as _e:  # noqa: BLE001
                logger.warning("[P738] lr 调度构建失败(降级=原 lr 行为): %s", _e)

        # [P748-3] 优化器构建收尾：为已 cast fp16 的参数预填 fp32 Adam state
        # （防止 torch 懒初始化跟随参数 dtype 落成 fp16；未开治理时 casted 集合为空→no-op）
        try:
            self._precision_governance_ensure_fp32_state()
        except Exception as _e:  # noqa: BLE001
            logger.debug("[P748-3] state fp32 预填跳过(L8): %s", _e)

        return self._unified_optimizer

    def get_unified_optimizer(self) -> Optional[optim.Optimizer]:
        """获取统一优化器（如果还没构建就自动构建）"""
        if self._unified_optimizer is None:
            return self.build_unified_optimizer()
        return self._unified_optimizer

    def rebuild_optimizer_state_after_growth(
        self, component, region_id: str = "") -> Dict[str, Any]:
        """[P912] SIOF grow 后重建 AdamW 状态：形状变化的参数冷启动（零动量）。

        背景（P912 §2.1）：grow_* 改 Parameter 形状后，统一 AdamW 的 exp_avg/exp_avg_sq
        仍按旧形状、按 param 对象 keyed。两种 grow 形态：
          - 替换 Parameter 对象：新对象无 state，AdamW 下一步自动零初始化（本就安全）；
          - in-place 改形状（同对象 data 被 cat/pad）：旧 exp_avg 形状 != 新 param 形状，
            下一步 optimizer step 必抛 RuntimeError（形状错位）。
        本方法显式做后者防护：凡已存 state 的 param，若其旧动量张量形状与当前 param.shape
        不一致，删除该 param 的旧 state（下一步 step 自动 zeros_like 重建=冷启动零动量）。
        禁止 in-place 形状错位、不做 padding（避免旧动量硬塞新形状）。

        L8：无优化器/组件不可枚举参数 → 降级计数 0，不中断训练。
        """
        report: Dict[str, Any] = {
            "region": region_id, "checked": 0, "rebuilt": 0, "reason": ""}
        opt = getattr(self, "_unified_optimizer", None)
        if opt is None:
            opt = getattr(self, "optimizer", None)
        if opt is None or not hasattr(opt, "state"):
            report["reason"] = "no_optimizer"
            return report
        params_fn = getattr(component, "parameters", None)
        if not callable(params_fn):
            report["reason"] = "no_parameters"
            return report
        try:
            for p in list(params_fn() or []):
                report["checked"] += 1
                st = opt.state.get(p)
                if not st:
                    continue  # 新参数对象：AdamW 下一步自动零初始化
                exp_avg = st.get("exp_avg")
                if exp_avg is not None and tuple(exp_avg.shape) != tuple(p.shape):
                    del opt.state[p]  # 下次 step 重建为零动量（冷启动）
                    report["rebuilt"] += 1
        except Exception as e:  # noqa: BLE001 — L8
            report["reason"] = f"error:{str(e)[:60]}"
        if report["rebuilt"]:
            logger.info(
                "[P912] SIOF grow 优化器重建: region=%s 检查 %d 参数, %d 个形状变化已冷启动",
                region_id, report["checked"], report["rebuilt"])
        return report

    def optimizer_zero_grad(self):
        """统一清零梯度"""
        opt = self.get_unified_optimizer()
        if opt is not None:
            opt.zero_grad()

    def optimizer_step(self):
        """统一优化器步进"""
        opt = self.get_unified_optimizer()
        if opt is not None:
            opt.step()

    def get_optimizer_stats(self) -> Dict[str, Any]:
        """获取优化器统计信息"""
        opt = self.get_unified_optimizer()
        if opt is None:
            return {"status": "not_built"}

        return {
            "status": "ok",
            "type": type(opt).__name__,
            "num_groups": len(opt.param_groups),
            "group_names": [g.get("name", f"group_{i}") for i, g in enumerate(opt.param_groups)],
            "total_params": sum(len(g["params"]) for g in opt.param_groups),
            "groups": {
                g.get("name", f"group_{i}"): {
                    "num_params": len(g["params"]),
                    "lr": g.get("lr", 0),
                    "weight_decay": g.get("weight_decay", 0),
                }
                for i, g in enumerate(opt.param_groups)
            },
        }
