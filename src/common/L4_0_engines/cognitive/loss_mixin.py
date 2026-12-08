# -*- coding: utf-8 -*-
"""LossMixin — E2E 损失计算与激活报告

从 E2ELanguageBridge 拆分（2026-09-18），负责：
- _global_consciousness_loss：全局意识态梯度贯穿损失
- _init_kan / _kan_aux_loss：KAN 可解释映射辅助损失
- _text_imagination_loss：读文本脑内想象 grounding 损失
- compute_e2e_loss：语义→四头→矩阵→概念流→token 交叉熵
- get_activation_report：激活状态报告

依赖主类持有：_matrix_bridge / _activation / _kan_layer / _kan_cfg /
_text_imagination_weight / _tib / _enabled / _four_head / d_model /
_hud / _acoustic / _cond_sem_loss / _last_cognitive_vec /
_ensure_decoder_protocol() / _hud_enhanced_semantic() / _perception_to_semantic()
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("E2ELanguageBridge.Loss")


class LossMixin:
    """E2E 损失计算 Mixin

    用法：主类继承本 Mixin，即可获得 compute_e2e_loss + 各种辅助损失能力。
    依赖主类持有 _four_head / _activation / _kan_layer 等实例属性。
    """

    def _global_consciousness_loss(self, core: Any, input_semantic: torch.Tensor,
                                   target_token_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """[Phase 10-意识态反向接通] 全局意识态贯穿训练损失项（懒加载，L8 降级）

        复用 MatrixBridge.compute_global_train_loss：概念流损失梯度贯穿到
        全局态矢/哈密顿量（修复审计 A4/A5：训练反向未接通全局意识态）。
        懒加载避免启动期创建 385 万参数矩阵单例；失败/不可用 → None（主链路不变）。
        """
        try:
            if self._matrix_bridge is None:
                from common.L4_1_models.hilbert.matrix_bridge import MatrixBridge
                self._matrix_bridge = MatrixBridge.get_instance()
            if self._matrix_bridge is None:
                return None
            # [XPU] 设备对齐：全局空间与认知矩阵迁移到输入设备（xpu 训练路径）
            try:
                _dev = input_semantic.device
                _mb = self._matrix_bridge
                _gs = _mb._registry.get_global_space() if _mb._registry is not None else None
                for _m in (_gs, _mb._matrix):
                    if _m is not None and hasattr(_m, "to"):
                        _cur = next(_m.parameters()).device
                        if _cur != _dev:
                            _m.to(_dev)
            except Exception as _de:  # noqa: BLE001 — L8
                logger.warning("矩阵桥设备对齐失败(降级跳过): %s", _de)
            rep = self._matrix_bridge.get_activation_report() if hasattr(
                self._matrix_bridge, "get_activation_report") else {}
            self._activation["consciousness"] = {
                "ok": bool(getattr(self._matrix_bridge, "ok", False)),
                "global_loss_weight": getattr(
                    self._matrix_bridge, "_global_loss_weight", 0.0),
                "error": getattr(self._matrix_bridge, "failed_reason", None),
                "global_metrics": rep.get("global_metrics", {}),
            }
            if not getattr(self._matrix_bridge, "ok", False):
                return None
            return self._matrix_bridge.compute_global_train_loss(
                core, input_semantic, target_token_ids)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["consciousness"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("全局意识态贯穿损失项激活失败(降级): %s", e)
            return None

    # ── KAN 可解释映射层（治理收尾 v1.2.0：KANLayer torch 化进 e2e 梯度） ──

    def _init_kan(self, out_dim: int = 1) -> None:
        """懒加载 KANTorchLayer（B-spline 样条，coef 可微分进 autograd）

        L8：KAN 不可用/配置关闭 → 保持 None（compute_e2e_loss 跳过辅助项）。
        """
        if self._kan_layer is not None:
            return
        try:
            import os
            import yaml
            from common.L2_0_tools.modeling.kan_layer import KANTorchLayer
            cfg: Dict[str, Any] = {}
            cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(
                        __file__)))))),
                "configs", "kan_e2e.yaml")
            # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
            # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path as _get_cfg,
                )
                _routed = _get_cfg("kan_e2e", required=False)
                if _routed:
                    cfg_path = _routed
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                logger.debug("_init_kan 执行失败: %s", e)
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                cfg = data.get("kan_e2e", {}) or {}
            if not cfg.get("enabled", True):
                self._kan_cfg = {"enabled": False}
                self._activation["kan"] = {"ok": False, "error": "配置关闭"}
                return
            self._kan_cfg = {
                "enabled": True,
                "loss_weight": float(cfg.get("loss_weight", 0.05)),
                "n_grid": int(cfg.get("n_grid", 8)),
                "seed": int(cfg.get("seed", 42)),
            }
            self._kan_layer = KANTorchLayer(
                in_dim=self.d_model, n_grid=self._kan_cfg["n_grid"],
                out_dim=max(1, int(out_dim)),
                seed=self._kan_cfg["seed"])
            self._activation["kan"] = {"ok": True, "error": None}
            logger.info("KAN 可解释映射层已激活（%d→%d, grid=%d）",
                        self.d_model, max(1, int(out_dim)),
                        self._kan_cfg["n_grid"])
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["kan"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}"}
            logger.warning("KAN 可解释映射层激活失败(降级跳过): %s", e)

    def _kan_aux_loss(self, sem_vec: torch.Tensor,
                      compact: torch.Tensor) -> Optional[torch.Tensor]:
        """KAN 可解释映射辅助损失：KAN 学习 f(sem_vec)≈compact（矩阵状态）

        设计：KAN 为可解释旁路——输入 sem_vec detach（不干扰四头/主链语义），
        目标 compact detach（KAN 单向逼近矩阵状态），KAN 参数经本损失项真实
        参与 e2e 反向传播（B-spline 曲线可审计"哪个语义维→矩阵状态"）。
        L8：KAN 未激活/维度异常 → None 跳过。
        """
        try:
            if not self._kan_cfg.get("enabled", True):
                return None
            cdim = int(compact.size(-1)) if compact.dim() >= 1 else 1
            if self._kan_layer is None or self._kan_layer.out_dim != cdim:
                self._init_kan(out_dim=cdim)
            kan = self._kan_layer
            if kan is None:
                return None
            # [P141-修复] KAN层设备对齐：KAN懒加载在CPU创建，输入sem_vec/compact在XPU，
            # 导致 "Expected all tensors to be on the same device" 降级跳过。
            try:
                _kan_dev = next(kan.parameters()).device
                _in_dev = sem_vec.device
                if _kan_dev != _in_dev:
                    kan.to(_in_dev)
                    logger.info("KAN层设备对齐: %s → %s", _kan_dev, _in_dev)
            except Exception as _kan_dev_e:
                logger.debug("KAN层设备对齐失败(降级): %s", _kan_dev_e)
            tgt = compact.detach()
            if tgt.dim() == 1:
                tgt = tgt.unsqueeze(0).expand(sem_vec.size(0), -1)
            sem = sem_vec.detach()
            # [治理收尾 v1.3.0 修复-归一化] KAN 样条基定义域 x∈[0,1]，但 sem_vec（注意力
            # 输出，值域可超 [0,1]）与 compact（矩阵状态，大值域）均不满足 → 输入被 clamp
            # 到边界失真、大值域目标致 MSE 巨大淹没主链（首训实证 loss 2.6→10324）。
            # tanh 重标定到 [0,1]：KAN 学习 f(tanh(sem_vec))≈tanh(compact)，曲线语义不变
            # （语义维→矩阵状态增益），loss 项量级回到 ≈0.05*MSE∈[0,0.05] 不干扰主链。
            sem = torch.tanh(sem) * 0.5 + 0.5
            tgt = torch.tanh(tgt) * 0.5 + 0.5
            return float(self._kan_cfg.get("loss_weight", 0.05)) * kan.compute_loss(
                sem, tgt)
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("KAN 辅助损失降级(跳过): %s", e)
            return None

    def _text_imagination_loss(self, sem_vec: torch.Tensor) -> Optional[torch.Tensor]:
        """[读文本脑内多模态想象 2026-08-25] 文本语义→脑内多模态想象 grounding 损失项

        复用 TextImaginationBridge（懒加载，L8 降级）：把本损失项计算出的 sem_vec（文本
        注意力输出、训练侧文本语义向量）注入想象力——sem_vec→text_to_latent→decoder 生成
        脑内画卷→encoder 感知确认回环锚（grounding_loss）。text_proj/decoder 参数经本损失项
        真实参与 e2e 反向传播，实现"读文本时在脑内预想画面并感知确认"的训练侧落地。

        零回归纪律：权重 text_imagination_weight 默认 0（跳过，不浪费 compute 也不干扰
        主链）；配置 > 0 才构建桥并并入 loss。任何异常 → None（主链路不变）。
        """
        # [2026-08-26 loss 入谱·零回归] 每次进入先清空想象通道观测位，避免跨步脏读：
        # 权重≤0/空损失/降级时 last_weighted 保持 None → 引擎谱登记跳过；否则上一
        # 步的成功值会在本步被误记入谱（scoped 只读观测，不干预训练）。
        self._activation["imagination"] = {
            "ok": False, "error": "pending", "last_loss": None, "last_weighted": None,
        }
        try:
            if self._text_imagination_weight <= 0.0:
                return None
            if self._tib is None:
                from common.L4_0_engines.cognitive.imagination.text_imagination import (
                    TextImaginationBridge,
                )
                self._tib = TextImaginationBridge.get_instance()
            tib = self._tib
            if tib is None or not getattr(tib, "ok", False):
                return None
            # [XPU] 设备对齐：桥组件为懒加载（首调时 _ensure_components 仍在配置
            # self.device(cpu) 上构建 decoder/encoder），先强制构建再统一迁移到输入设备
            try:
                _ensure = getattr(tib, "_ensure_components", None)
                if callable(_ensure):
                    _ensure()
                _dev = sem_vec.device
                for _m in (getattr(tib, "text_proj", None),
                           getattr(tib, "decoder", None),
                           getattr(tib, "encoder", None)):
                    if _m is not None and hasattr(_m, "to"):
                        try:
                            _cur = next(_m.parameters()).device
                        except StopIteration as e:  # noqa: PERF203 — 无参数组件跳过
                            logger.warning("_text_imagination_loss 执行失败: %s", e)
                            continue
                        if _cur != _dev:
                            _m.to(_dev)
            except Exception as _de:  # noqa: BLE001 — L8
                logger.warning("文本想象桥设备对齐失败(降级跳过): %s", _de)
            # [批量感知] 桥 text_to_latent 对 dim>1 输入会 reshape(-1) 混叠批次，故逐样本
            # 生成脑内画卷并取 grounding（每样本独立 _active_latent，图保留不覆盖），
            # 最后批次平均 → 与 e2e 主链 batch 对齐（避免 sem_dim 误设为 B·D）。
            sem = sem_vec.reshape(sem_vec.size(0), -1) if sem_vec.dim() > 1 \
                else sem_vec.unsqueeze(0)
            losses = []
            canvas_shape = None
            for i in range(sem.size(0)):
                proto = tib.forward(sem[i])  # 设置该样本活动 latent（脑内画卷）
                if proto is not None and canvas_shape is None:
                    canvas_shape = list(proto.shape)
                extra = tib.get_extra_loss()  # 感知确认回环锚（grounding_loss）
                if extra is not None and getattr(extra, "requires_grad", False):
                    losses.append(extra)
            if not losses:
                return None
            rep = tib.get_activation_report() if hasattr(
                tib, "get_activation_report") else {}
            _raw = torch.stack(losses).mean()
            self._activation["imagination"] = {
                "ok": bool(getattr(tib, "ok", False)),
                "weight": float(self._text_imagination_weight),
                "batch": int(sem.size(0)),
                "canvas_shape": canvas_shape,
                "marker": rep.get("marker", "text_to_canvas"),
                "error": None,
                "last_loss": round(float(_raw.detach()), 6),
                "last_weighted": round(
                    float(self._text_imagination_weight) * float(_raw.detach()), 6),
            }
            return float(self._text_imagination_weight) * _raw
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["imagination"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("读文本脑内想象损失项激活失败(降级): %s", e)
            return None

    def compute_e2e_loss(self, core: Any,
                         input_semantic: torch.Tensor,
                         target_token_ids: torch.Tensor,
                         perception: Optional[Dict[str, Any]] = None,
                         entropy_reg: float = 0.0) -> Optional[torch.Tensor]:
        """语义→四头→矩阵→概念流→token 交叉熵（可反向传播）

        [Phase 8-耦合-感知] perception 传入时：感知帧 → 脉冲特征 → 融合投影，
        与输入语义加权融合——训练时感知参与，让矩阵学到"感知特征 ↔ 语言符号"绑定。

        [P43-v4] entropy_reg > 0 时：对 logits 施加熵奖励（-β·H），
        惩罚模型坍缩到低熵平凡解（纯标点/单字复读）。

        Returns:
            loss 张量（可 backward）或 None（降级）
        """
        if not self._enabled or self._four_head is None or core is None:
            return None
        # [P43-v2] 确保 decoder 协议通道已激活
        self._ensure_decoder_protocol(core)
        try:
            # [XPU/DeviceRole 修复] 数据张量对齐模型设备：混合分工后 input_semantic
            # 随 four_head 迁 xpu，而 target_token_ids 来自数据侧（cpu）→
            # decoder index_select/logits 与 tgt 设备错配，e2e loss 整体降级。
            # 统一对齐到 input_semantic 设备（训练路径真实缺陷修复）。
            _dev = input_semantic.device
            if target_token_ids.device != _dev:
                target_token_ids = target_token_ids.to(_dev)
            batch = target_token_ids.size(0)
            sem_seq = input_semantic.reshape(batch, -1, self.d_model)
            # [Phase 8-耦合-感知/HUD] 感知语义融合（batch 维度广播）
            device = sem_seq.device
            percept_sem = self._hud_enhanced_semantic(perception, device)
            if percept_sem is None:
                percept_sem = self._perception_to_semantic(perception, device)
            if percept_sem is not None:
                sem_seq = 0.5 * sem_seq + 0.5 * percept_sem.unsqueeze(0).unsqueeze(0)
            # [P44 已弃] 条件模式适配保留：intent_from_condition=False 时不生效
            attn_kwargs = {}
            if getattr(self._four_head, "intent_from_condition", False):
                cond_sem = input_semantic.reshape(batch, -1).mean(dim=1)  # (B,D)
                attn_kwargs["intent_condition"] = cond_sem
            attn_out, attn_info = self._four_head(sem_seq, **attn_kwargs)  # (B,S,D)
            # [P43-v2] 提取全局意图协议（训练路径注入）
            intent_protocol = attn_info.get("intent_protocol", None) if attn_info else None
            sem_vec = attn_out.mean(dim=1)                           # (B,D)
            # [补丁34] 语义向量适配 core.entity_dim（真实缺陷修复：四头 d_model=64 而
            # 统一引擎 core 默认 entity_dim=128，仅截断不补齐 → input_proj 维度不匹配
            # (384 vs 448) 致 compute_e2e_loss 一直失败；补齐/截断到 entity_dim）
            # [P48-R15] batch 修正：core.forward 为单向量语义（_flatten_feat），
            # 多批次逐条取 compact 再堆叠 (B, ·)；batch=1 与原行为等价（零回归）。
            def _adapt_feat(v: torch.Tensor) -> torch.Tensor:
                # [P72] 统一维度适配（替代手写截断/pad；target 取注册中心 core.entity_dim）
                from common.L4_0_engines.cognitive.e2e_language_bridge import adapt_to_dim
                target = int(getattr(core, "entity_dim", 128))
                return adapt_to_dim(v.reshape(-1), target)

            if batch == 1:
                fwd = core.forward(visual_feat=_adapt_feat(sem_vec))
                compact = fwd.get("compact")
                if compact is None:
                    compact = fwd.get("prediction")
                if compact.dim() == 1:
                    compact = compact.unsqueeze(0)
            else:
                compacts = []
                for i in range(batch):
                    _fwd = core.forward(visual_feat=_adapt_feat(sem_vec[i]))
                    _c = _fwd.get("compact")
                    if _c is None:
                        _c = _fwd.get("prediction")
                    if _c.dim() == 1:
                        _c = _c.unsqueeze(0)
                    compacts.append(_c)
                compact = torch.cat(compacts, dim=0)  # (B, compact_dim)
            # [P43-v2] 训练路径：协议条件注入（FiLM+AdaLN-lite）
            input_ids = target_token_ids[:, :-1]
            tgt = target_token_ids[:, 1:]
            dec_kwargs = dict()
            if intent_protocol is not None and hasattr(core.concept_decoder, "protocol_proj"):
                dec_kwargs["intent_protocol"] = intent_protocol
            # [2026-08-29] FreqProb解码器forward返回dict，用forward_compat返回tuple
            if hasattr(core.concept_decoder, 'forward_compat'):
                logits, _ = core.concept_decoder.forward_compat(input_ids, compact)
            else:
                logits, _ = core.concept_decoder(input_ids, compact, **dec_kwargs)
            # [Phase 9-词汇 P0-2] 词表容量配置驱动（缺省 500 兼容）→ 用解码器实际 vocab_size
            # [2026-10-08] 以融合后 logits 实际维度为准（防御四头/lm_head 维度错位截断）
            vocab = int(logits.shape[-1]) if logits.dim() > 1 else int(
                getattr(core.concept_decoder, "vocab_size", 500))
            # [补丁42] pad mask：ignore_index=0（PAD 保留位），忽略 pad 位置 loss——
            # 修复补丁40/41 实证的 loss 震荡（BPE 64 序列真实 ~30 token + pad ~34，
            # pad 预测是平凡低 loss，稀释真实 token 学习信号且掩盖真 token 学习状态）。
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, vocab), tgt.reshape(-1), ignore_index=0)
            # [P43-v4] 熵正则（平凡解惩罚）：坍缩=输出低熵（纯标点/单字）。
            # 奖励 logits 熵高 → 阻止概率集中于少数标点 token。
            if entropy_reg > 0.0:
                logp = torch.log_softmax(logits.reshape(-1, vocab), dim=-1)
                prob = torch.exp(logp)
                ent = -(prob * logp).sum(dim=-1)
                valid = (tgt.reshape(-1) != 0)  # 非 pad 位置
                if valid.any():
                    loss = loss - entropy_reg * ent[valid].mean()
            # [Phase 10-意识态反向接通] 全局意识态梯度贯穿（MatrixBridge 训练损失项，L8 降级）
            gb_loss = self._global_consciousness_loss(core, input_semantic, target_token_ids)
            if gb_loss is not None:
                loss = loss + gb_loss
            # [治理收尾 v1.2.0] KAN 可解释映射辅助损失（KANLayer torch 化进 e2e 梯度）
            kan_loss = self._kan_aux_loss(sem_vec, compact)
            if kan_loss is not None:
                loss = loss + kan_loss
            # [读文本脑内多模态想象 2026-08-25] 文本语义→脑内多模态想象 grounding 损失项
            # （TextImaginationBridge 懒加载，L8 降级；权重默认 0 关零回归，配置开启）。
            imagination_loss = self._text_imagination_loss(sem_vec)
            if imagination_loss is not None:
                loss = loss + imagination_loss
            # [P71-T2] compact 语义一致性辅助 loss（D 层核心：显式逼矩阵状态响应输入语义）
            if self._cond_sem_loss > 0.0 and compact is not None and sem_vec is not None:
                try:
                    c = compact.reshape(compact.size(0), -1)
                    s = sem_vec.reshape(sem_vec.size(0), -1)
                    align = min(c.size(1), s.size(1))
                    from common.L4_0_engines.cognitive.e2e_language_bridge import adapt_to_dim
                    c = adapt_to_dim(c, align)
                    s = adapt_to_dim(s, align)
                    cos_pos = torch.nn.functional.cosine_similarity(c, s, dim=-1).mean()
                    disp = 0.0
                    if c.size(0) > 1:
                        cn = torch.nn.functional.normalize(c, dim=-1)
                        sim = cn @ cn.t()
                        mask = 1.0 - torch.eye(c.size(0), device=c.device)
                        disp = (sim * mask).abs().mean()
                    cond_loss = -cos_pos + disp
                    loss = loss + self._cond_sem_loss * cond_loss
                    self._activation.setdefault("cond_sem_loss", {})["last"] = \
                        round(float(cond_loss.detach()), 4)
                except Exception as _ce:  # noqa: BLE001 — L8 降级跳过
                    logger.warning("P71 条件一致性 loss 降级跳过: %s", str(_ce)[:100])
            # [P274] 保存四头语义向量（认知张量源，供 respond 路径 B / 引擎热同步）
            try:
                if sem_vec is not None:
                    self._last_cognitive_vec = (sem_vec.detach()
                                                if hasattr(sem_vec, "detach") else sem_vec)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("compute_e2e_loss 执行失败: %s", e)
            # [P348-P0B 2026-09-20] MTP 隐藏态/目标导出（生产者侧，仅成功路径）。
            # 训练步紧接本函数计算 MTP 损失（whole_brain_training_step_strategy），
            # 复用本次前向的语义向量与目标 token：保留计算图 → MTP 头梯度可回传。
            self._last_mtp_hidden = sem_vec
            self._last_mtp_target_ids = target_token_ids
            return loss
        except Exception as e:  # noqa: BLE001 — 降级
            # [P140-诊断] 添加完整traceback，定位感知帧/组件不稳定根因
            import traceback as _tb
            logger.warning("端到端 loss 计算失败(降级): %s\n%s", e, _tb.format_exc(limit=8))
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        hud_report = {}
        if self._hud is not None and hasattr(self._hud, "get_activation_report"):
            hud_report = self._hud.get_activation_report()
        acoustic_report = {}
        if self._acoustic is not None and hasattr(self._acoustic, "get_activation_report"):
            acoustic_report = self._acoustic.get_activation_report()
        return {
            "module": "E2ELanguageBridge (Phase 8-耦合 + 感知 + HUD + 声学回路)",
            "enabled": self._enabled,
            "ok": self._activation["four_head"]["ok"],
            "four_head": self._activation["four_head"],
            "perception": self._activation["perception"],
            "hud": self._activation["hud"],
            "hud_detail": hud_report,
            "acoustic": self._activation["acoustic"],
            "acoustic_detail": acoustic_report,
            "mcp": self._activation["mcp"],
            "action": self._activation["action"],
            "consciousness": self._activation["consciousness"],
            "decision": self._activation["decision"],
            "body_self_ref": self._activation.get(
                "body_self_ref", {"ok": False, "error": "未初始化"}),
        }
