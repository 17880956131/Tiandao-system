# -*- coding: utf-8 -*-
"""
端到端语言耦合桥 — Phase 8-耦合 生产落地补丁模块

定位：让四头（Q/K/V/I）从"游离组件"变为"参与语言生成调制"的在岗组件，
打通 语义 → 四头(意图调制) → 认知意识矩阵 → 概念流解码器 → 文本 的完整因果链。

背景（Phase 8-耦合 诊断实锤）：
  - 训练侧组件独立 MSE(0.5)，语义梯度不进四头/矩阵
  - 推理侧 run_information_flow 无 four_head_attention 调用点（游离）
  - P0-1/P0-2 验证：端到端链路梯度全通（loss 下降 + W_I grad 非零）

本模块（扩展型补丁，用户方法论）：
  - 补丁逻辑全在本文件
  - dynamic.py 仅插 import + 调用接线（≤5 行）
  - 配置驱动（enabled/d_model 可配置）+ L8 优雅降级（四头/矩阵不可用 → 返回 None，调用方回退原链路）

能力：
  1. generate_with_intent(core, text)：推理——文本语义经四头调制，与矩阵状态融合 → 概念流自回归输出
  2. compute_e2e_loss(core, input_semantic, target_ids)：训练——端到端交叉熵（P0-2 验证链路）
  3. L13 激活报告
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.config.vocab_config import get_vocab_capacity  # [Phase 10-补丁5] 词表统一配置

# [P168] E2E 损失计算 Mixin
from common.L4_0_engines.cognitive.loss_mixin import LossMixin

logger = get_logger("e2e_language_bridge")

# [P72] 统一维度映射注册中心（全链路维度单一来源；L8：导入失败 → 降级等价适配，不 crash）
try:
    from common.L4_1_models.matrix.dim_registry import ArchitectureDims, adapt_to_dim
    _DIMS = ArchitectureDims.get_instance()
except Exception as _e:  # noqa: BLE001 — L8 优雅降级
    logger.warning("P72 维度注册中心不可用(降级内置适配): %s", str(_e)[:100])
    _DIMS = None

    def adapt_to_dim(v, target_dim):
        if v is None or not hasattr(v, "size"):
            return v
        if v.size(-1) == target_dim:
            return v
        if v.size(-1) > target_dim:
            return v[..., :target_dim]
        return torch.nn.functional.pad(v, (0, target_dim - v.size(-1)))


# 默认配置（与 cognitive_matrix_assembly.yaml four_head_attention 对齐）
# [P48-R28] 模型扩容：d_model 64→128、d_k 16→32（用户拍板"d_model 翻倍"突破
# 语言质量天花板——R25+R27 六段合并 desc≈0.456 为 64 维小模型上限，接近未过 0.5 线）
# [P48-R32 回退] 全链路 256 验证未过线（desc_1000=0.429<0.5，波动 0→0.7→0→0.429；
# 300 步窗口对 256 维太短 desc=0），生产回退 128（R28 最优：300 步稳定 0.597）。
# 256 潜力实证：500 步峰值 desc 0.7（历史最高）+ 1000 步 0.429>R29 的 0.3
# （容量越大长训退化越缓解 64→0.0/128→0.3/256→0.429），待训练量匹配再启用。
DEFAULT_D_MODEL = 128
DEFAULT_D_K = 32
DEFAULT_N_HEADS = 4
# [Phase 10-补丁5] 消灭硬编码 500 → 统一读 language_vocab.yaml（initial_capacity=2048）
VOCAB_SIZE = get_vocab_capacity()

# 感知编码默认配置（感知帧 → 脉冲特征 → 语义）
PERCEPT_SPIKE_DIM = 64       # 脉冲编码器输出 dim（与 d_model 对齐，便于融合）
PERCEPT_SPIKE_STEPS = 8      # 时间步（脉冲序列长度）
PERCEPT_RAVEL_LIMIT = 512    # 感知帧展平后截断长度（控制计算量）
PERCEPT_FEATURE_LIMIT = 64   # 展平帧送入编码器前的长度（SpikeTrain 内部 pad/trunc）
PERCEPT_AUDIO_ENV_FRAMES = 32  # 音频每通道帧数（32 RMS + 32 ZCR = 64 维，对齐 SpikeTrain.dim）
SELF_SPEECH_ERROR_THRESHOLD = 0.5  # 言语自我监控失配阈值（意图 vs 自听语义误差超过即触发修正）


# [P168] 配置辅助函数提取到 e2e_config_helpers.py（纯函数，无 self 状态）
from common.L4_0_engines.cognitive.e2e_perception_mixin import E2EPerceptionMixin
from common.L4_0_engines.cognitive.e2e_subsystem_init_mixin import E2ESubsystemInitMixin
from common.L4_0_engines.cognitive.e2e_config_helpers import (
    _load_p71_config,
    _load_p109_config,
    _load_p87_config,
    _load_percept_autonomy_config,
    _elastic_generate_params,
    _load_quality_gate_config,
    _quality_gate_check,
)



class E2ELanguageBridge(E2EPerceptionMixin, E2ESubsystemInitMixin, LossMixin, torch.nn.Module):
    """端到端语言耦合桥 — 四头在岗载体"""

    _instance: Optional["E2ELanguageBridge"] = None

    # [感知编码器容器化 2026-09-13] 容器内纯编码器三键（与 proj/auto_blocks 区分）
    _PERCEPT_MODAL_KEYS = ("vision", "audio", "touch")

    @property
    def _percept_proj(self) -> Optional[torch.nn.Module]:
        """容器内三模态融合投影（只读兼容属性；未就绪 → None）"""
        return self._percept_submodule("proj")

    @property
    def _percept_auto_blocks(self) -> Optional[torch.nn.ModuleList]:
        """容器内块对角自治块（只读兼容属性；未启用 → None）"""
        return self._percept_submodule("auto_blocks")

    @property
    def is_enabled(self) -> bool:
        """只读：桥是否启用（外部经公开属性访问，避免 getattr 读私有 _enabled，P592 O3）"""
        return self._enabled

    def _percept_submodule(self, key: str) -> Optional[torch.nn.Module]:
        """从容器的 ModuleDict 取子模块（L8：缺失/异常 → None）"""
        _enc = getattr(self, "_percept_encoders", None)
        if not _enc:
            return None
        try:
            return _enc[key]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_percept_submodule 执行失败: %s", e)
            return None

    def __init__(self, d_model: int = DEFAULT_D_MODEL, d_k: int = DEFAULT_D_K,
                 num_heads: int = DEFAULT_N_HEADS, enabled: bool = True):
        super().__init__()
        # [统一维度 2026-08-10] 默认值以 arch_dims 注册中心为权威（unified_training.yaml
        # arch_dims.four_head）：显式传参优先；未显式传参（走默认）→ 跟随注册中心，
        # 与训练/装配三方同源。L8：注册中心异常回退硬编码默认（128/32/4）。
        try:
            from common.L4_1_models.matrix.dim_registry import ArchitectureDims
            _dims = ArchitectureDims.get_instance()
            if getattr(_dims, "ok", False):
                if d_model == DEFAULT_D_MODEL:
                    d_model = _dims.d_model
                if d_k == DEFAULT_D_K:
                    d_k = _dims.d_k
                if num_heads == DEFAULT_N_HEADS:
                    num_heads = _dims.num_heads
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("__init__ 执行失败: %s", e)
        self._enabled = enabled
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self._four_head = None
        # [感知编码器容器化 2026-09-13] 单一容器 ModuleDict：vision/audio/touch 纯编码器
        # + proj（三模态融合投影）+ auto_blocks（块对角自治，仅启用时存在该键）。
        # proj/auto_blocks 经只读属性 _percept_proj/_percept_auto_blocks 暴露，
        # 兼容既有 getattr 读取点（零改动）；bridge.parameters() 亦可递归覆盖。
        self._percept_encoders: torch.nn.ModuleDict = torch.nn.ModuleDict()
        self._percept_auto_latent: Optional[torch.Tensor] = None  # 当前前向的自治 latent（供逆映射/重建）
        self._percept_autonomy_cfg: Dict[str, Any] = {}
        self._hud: Any = None
        self._acoustic: Any = None
        self._mcp: Any = None
        self._action: Any = None
        self._vocab_growth: Any = None  # [补丁39 P0-2] 预初始化：registry 未加载时防 AttributeError
        self._matrix_bridge: Any = None  # [Phase 10-意识态反向接通] 懒加载（首次训练激活）
        self._tib: Any = None            # [读文本脑内多模态想象 2026-08-25] 懒加载（首次训练激活）
        self._decision: Any = None       # [Phase 10-意识态决策] 懒加载（首次感知处理激活）
        self._kan_layer: Any = None      # [治理收尾 v1.3.0] KAN 可解释映射层（torch 化进 e2e 梯度）
        self._kan_cfg: Dict[str, Any] = {"enabled": True, "loss_weight": 0.05}
        # [P111 2026-08-17] 生成端解码质量闸统计（默认关零回归；开启后记录降级次数）
        self._quality_gate_stats: Dict[str, Any] = {
            "checks": 0, "degraded": 0, "last_metrics": None}
        self._liquid_integrator: Any = None  # [Phase 10-补丁27] 液态突触感知时序整合层
        self._liquid_cfg: Dict[str, Any] = {"enabled": True}
        # [P71] T1/T2 配置驱动（unified_training.yaml p71 段；默认关零回归，正式重训开启）
        _p71 = _load_p71_config()
        self._token_seq_norm: bool = bool(_p71.get("token_seq_norm", False))
        self._cond_sem_loss: float = float(_p71.get("cond_sem_loss", 0.0) or 0.0)
        # [读文本脑内多模态想象 2026-08-25] 文本想象 grounding 损失权重（默认 0 关零回归，
        # 与 cond_sem_loss 同纪律：正式重训开启后想象力进训练图）。
        self._text_imagination_weight: float = float(
            _p71.get("text_imagination_weight", 0.0) or 0.0)
        self._self_monitor: Optional[Dict[str, Any]] = None  # 言语自我监控（说→听→纠）
        self._self_correction: Optional[torch.Tensor] = None  # 自我校正信号（反向调制向量）
        self._activation: Dict[str, Dict[str, Any]] = {
            "four_head": {"ok": False, "error": "未初始化"},
            "perception": {"ok": False, "error": "未初始化"},
            "hud": {"ok": False, "error": "未初始化"},
            "acoustic": {"ok": False, "error": "未初始化"},
            "mcp": {"ok": False, "error": "未初始化"},
            "action": {"ok": False, "error": "未初始化"},
            "consciousness": {"ok": False, "error": "懒加载：首次训练时激活"},
            "decision": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "imagination": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "vocab_growth": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "knowledge_extraction": {"ok": False, "error": "懒加载：首次训练时激活"},
            "dual_camera": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "self_questioning": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "component_registry": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "kan": {"ok": False, "error": "懒加载：首次训练时激活"},
            "liquid_synapse": {"ok": False, "error": "懒加载：首次感知处理激活"},
            "body_self_ref": {"ok": False, "error": "懒加载：首次感知处理激活"},
        }
        self._last_cognitive_vec = None  # [P274] 最近一次训练的四头语义向量（认知张量源）
        # [P348-P0B 2026-09-20] MTP 多 Token 预测损失的生产者侧导出：最近一次成功
        # e2e 前向的语义隐藏态（保留计算图）与目标 token 序列。训练步在 e2e loss 之后
        # 读取它们计算 MTP 头交叉熵，使 MTP 头梯度回传四头/矩阵（原为占位无梯度）。
        self._last_mtp_hidden = None
        self._last_mtp_target_ids = None
        self._init_four_head()
        self._init_perception_encoders()
        # [P607 依赖分层] HUD/声学/MCP/动作 四个原生子系统不在 __init__ 串连 eager 构造。
        # 此前 _init_hud(→PerceptionHud 六原生链 YOLO/STT/OCR/video)/_init_acoustic(SAPI5)/
        # _init_mcp(spawn 外部 server subprocess)/_init_action 在装配期同步构造，并发原生
        # 加载 → 0xc0000005/0xc06d007f 崩溃窗口。现改为首次感知 _hud_enhanced_semantic
        # 调用 _ensure_subsystems_activated() 才激活（幂等；失败由各 _init_* 内部降级）。
        self._subsystems_activated: bool = False

    def _ensure_subsystems_activated(self) -> None:
        """[P607] L1 服务/原生子系统首次感知时懒激活（幂等，不进 __init__ eager 链）。"""
        if getattr(self, "_subsystems_activated", False):
            return
        self._subsystems_activated = True
        try:
            self._init_hud()
            self._init_acoustic()
            self._init_mcp()
            self._init_action()
        except Exception as e:  # noqa: BLE001 — 懒激活失败不阻断主链路
            logger.warning("[P607] 子系统懒激活失败(降级): %s", e)

    # ── 动态激活（L8） ──

    def _init_four_head(self) -> None:
        """懒加载四头注意力（失败降级，不 crash）

        [P42 回退] 四头恢复稳定模式（intent_from_midline=False，独立投影 A 模式，
        8ep×600 CJK 0.97 稳定）。P43 概率中线 / P44 条件注入经 4ep×300 长训
        确认全部坍缩（avg_len 65→1.5），不再启用。
        """
        try:
            from common.L1_0_definitions.types.modeling.transformer.attention_variant import (
                AttentionVariant,
            )
            from common.L4_1_models.transformer.variants.modular_attention import (
                ModularAttention, StackedModularAttention,
            )
            # [P48-R23] 四头层数配置驱动（unified_training.yaml four_head.num_layers；
            # 默认 1=单层旧行为零回归；>1 走 StackedModularAttention 多层堆叠）
            # [统一维度 2026-08-10] 层数统一走 arch_dims 注册中心（num_layers 单一来源）
            num_layers = 1
            try:
                from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                _dims = ArchitectureDims.get_instance()
                if getattr(_dims, "ok", False):
                    num_layers = max(1, int(_dims.num_layers or 1))
            except Exception as e:  # noqa: BLE001 — L8 配置缺失降级单层
                logger.debug("_init_four_head 执行失败: %s", e)
                num_layers = 1
            # [P48-R25 转正] 概率中线+加性门控（R19/R22/R23/R24/R25 五连验证最优：
            # desc 峰值 0.625 / 3 段方差 0.105 可控 / 全程无塌缩）替代 P42 非中线叠加。
            _attn_kwargs = dict(
                intent_from_midline=True, midline_layers=2,
                dual_path_midline=True, intent_gate_qkv=True, topo_aggregate=True)
            if num_layers > 1:
                self._four_head = StackedModularAttention(
                    num_layers=num_layers,
                    d_model=self.d_model, d_k=self.d_k, num_heads=self.num_heads,
                    variant=AttentionVariant.FOUR_HEAD, use_flash=False,
                    **_attn_kwargs)
            else:
                self._four_head = ModularAttention(
                    d_model=self.d_model, d_k=self.d_k, num_heads=self.num_heads,
                    variant=AttentionVariant.FOUR_HEAD, use_flash=False,
                    **_attn_kwargs)
            self._activation["four_head"] = {"ok": True, "error": None,
                                              "mode": f"P48-R25 中线+门控（转正）多层{num_layers}",
                                              "num_layers": num_layers,
                                              "note": "R19/R22/R23/R24/R25 五连验证最优，替代 P42 非中线叠加"}
            logger.info("四头注意力已激活（E2ELanguageBridge, P48-R25 中线+门控, "
                        "d_model=%d, heads=%d, num_layers=%d）",
                        self.d_model, self.num_heads, num_layers)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["four_head"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("四头注意力激活失败(降级原链路): %s", e)

    def _ensure_decoder_protocol(self, core) -> None:
        """[P43-v2] 懒初始化 decoder 的全局意图协议通道

        如果 decoder 是 ConceptStreamDecoderTransformer 且尚未有 protocol 通道，
        动态添加 protocol_proj / protocol_gate / layer_proto_scales。
        新参数自动注册到 core.parameters()，被 optimizer 捕获。
        """
        decoder = getattr(core, "concept_decoder", None)
        if decoder is None or hasattr(decoder, "protocol_proj"):
            return
        if not hasattr(decoder, "embed_dim"):
            return  # LSTM 版不支持
        try:
            import torch.nn as nn
            ed = decoder.embed_dim
            pd = self.d_model
            dev = next(decoder.parameters()).device
            decoder.protocol_dim = pd
            decoder.protocol_proj = nn.Linear(pd, ed).to(dev)
            decoder.protocol_gate = nn.Sequential(
                nn.Linear(pd, ed), nn.Sigmoid()).to(dev)
            # [P137-修复] FreqProbConceptStreamDecoder 无 num_layers 属性兼容
            _n_layers = int(getattr(decoder, "num_layers", 1) or 1)
            decoder.layer_proto_scales = nn.Parameter(
                torch.zeros(_n_layers, device=dev))
            nn.init.xavier_uniform_(decoder.protocol_proj.weight, gain=0.1)
            nn.init.xavier_uniform_(decoder.protocol_gate[0].weight, gain=0.1)
            logger.info("[P43-v2] decoder 协议通道已激活（protocol_dim=%d, embed_dim=%d, layers=%d）",
                        pd, ed, _n_layers)
        except Exception as e:  # noqa: BLE001
            logger.warning("[P43-v2] decoder 协议通道激活失败(降级): %s", e)

    # [P168] 感知编码器方法已提取到 e2e_perception_mixin.py\n
    # [P168] 子系统初始化方法已提取到 e2e_subsystem_init_mixin.py

    # [P168] 语义增强方法已提取到 e2e_perception_mixin.py
    @classmethod
    def get_instance(cls) -> "E2ELanguageBridge":
        if cls._instance is None:
            if getattr(cls, "_initializing", False):
                # [修复] 初始化中守卫：get_instance → __init__ → _init_hud →
                # PerceptionHud → _init_stt → self_stt_available → get_instance
                # 单例构造期间嵌套调用自身会造成无限递归（real recursion，raise
                # recursionlimit 直接栈溢出崩溃）。L8：初始化中返回 None，调用方
                # 按"不可用"降级（self_stt_available 等已带 None 判定），不缓存。
                return None  # type: ignore[return-value]
            cls._initializing = True
            try:
                cls._instance = cls()
            finally:
                cls._initializing = False
        return cls._instance

    # ── 文本 → 语义向量（确定性，无新依赖） ──

    def _text_to_semantic(self, text: str, device: torch.device) -> torch.Tensor:
        """字符级确定性投影：ord 累加 hash → d_model 维稀疏向量 → 归一化"""
        vec = torch.zeros(self.d_model, dtype=torch.float32, device=device)
        for ch in str(text)[:64]:
            h = sum(ord(c) for c in ch)
            idx = (h * 2654435761) % self.d_model
            vec[idx] += 1.0
        n = vec.norm()
        if n > 0:
            vec = vec / n
        return vec

    def text_to_token_seq(self, text: str, device: torch.device,
                          core: Any, max_len: int = 24,
                          trainable: bool = True) -> torch.Tensor:
        """[P49/P50] token 级语义序列：(1, n, d_model)，四头输入带真实 token 位置结构

        P49-A2 M5 发现：真实训练路径整句复制序列（`_text_to_semantic` → repeat）
        使 I 头无 token 级位置结构来源。P49 验证：token embedding 序列直入四头
        pos_std 9× 达标；**语义编码可训（trainable=True）是决定性因素**
        （不可训 4.9× vs 可训 9×，P49-E1 结论）。

        与整句复制相比：序列保留 token 位置/差异 → 序列协议流逐位注入解码器
        可兑现因果保留（P48-V V3 已证）。embedding 梯度回传要求优化器含
        core.parameters()（统一 e2e 优化器已含，训练引擎 `_build_unified_optimizer`）。

        L8 降级：tokenize/embedding 不可用 → 回退整句复制序列（行为不变）。
        """
        try:
            from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                VocabGrowthHook)
            vg = VocabGrowthHook.get_instance()
            ids = list(vg.tokenize(text or "")) or [0]
            ids = ids[:max_len]
            # [P118-修复] 从core实际设备获取，避免传入device与core设备不一致（cpu vs xpu）
            try:
                actual_device = core.concept_decoder.embedding.weight.device
            except Exception as e:
                logger.warning("text_to_token_seq 执行失败: %s", e)
                actual_device = device
            # [P995 维度守卫] 运行期 embedding.weight 被压扁（历史事故：整夜
            # "'weight' must be 2-D" 530 条，权重 2D→1D 注入点未闭合）时：
            # numel 与 (vocab, embed_dim) 一致 → 重塑自愈；否则落形状证据告警。
            try:
                _ew = core.concept_decoder.embedding.weight
                if _ew.ndim != 2:
                    _vocab = getattr(core.concept_decoder.embedding, "num_embeddings", None)
                    _edim = getattr(core.concept_decoder.embedding, "embedding_dim", None)
                    if _vocab and _edim and _ew.numel() == int(_vocab) * int(_edim):
                        with torch.no_grad():
                            _ew.data = _ew.data.reshape(int(_vocab), int(_edim))
                        logger.warning(
                            "P995: embedding.weight 维度异常(shape=%s) 已自愈重塑为 (%s,%s)",
                            tuple(_ew.shape), _vocab, _edim)
                    else:
                        logger.warning(
                            "P995: embedding.weight 维度异常不可自愈: shape=%s numel=%s vocab=%s embed_dim=%s",
                            tuple(_ew.shape), _ew.numel(), _vocab, _edim)
            except Exception as _we:  # noqa: BLE001 — L8 守卫失败不阻断
                logger.warning("P995: embedding.weight 维度守卫失败: %s", str(_we)[:80])
            emb = core.concept_decoder.embedding(
                torch.tensor([ids], device=actual_device))  # (1,n,emb_dim)
            if not trainable:
                emb = emb.detach()  # 语义编码不可训（对照模式）
            d = self.d_model
            # [P72] 统一维度适配（替代手写 pad/slice；目标 d_model 与注册中心装配校验一致）
            emb = adapt_to_dim(emb, d)
            # [P71-T1] token 序列输入归一化（P69-R2 根因②：BPE embedding norm≈11.3
            # 大尺度输入 → 四头 softmax 尖锐、条件学习效率低；归一化到 norm=1 缓解。
            # 训练/推理走同一函数 → 一致。默认关（_token_seq_norm=False 零回归）。
            if self._token_seq_norm and emb.numel() > 0:
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            return emb
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            logger.warning("token 级序列语义编码失败(降级整句复制): %s", e)
            sem = self._text_to_semantic(text or "", device)
            return sem.unsqueeze(0).repeat(1, 4, 1)

    # ── [Phase 8-耦合-感知] 感知帧 → 语义向量（脉冲编码 + 融合投影） ──

    # [P168] 感知帧→特征方法已提取到 e2e_perception_mixin.py
    def _perception_to_semantic(self, perception: Any,
                                device: torch.device) -> Optional[torch.Tensor]:
        """感知帧（vision/audio/touch）→ 脉冲特征 → d_model 语义向量

        Returns:
            (d_model,) 张量（可反传）或 None（无感知帧 / 编码器不可用 → 纯文本降级）
        """
        if not self._percept_encoders or self._percept_proj is None:
            return None
        if not isinstance(perception, dict):
            return None
        self._ensure_percept_device(device)
        # [Phase 8-耦合-感知-声学回路] 软件回环：模型自声注入 audio（无外部声时）
        # [P140-修复] loopback 异常不阻塞感知语义提取（L8：单组件失败降级）
        if self._acoustic is not None:
            try:
                self._acoustic.loopback(perception)
            except Exception as _lb_e:
                logger.debug("声学回环失败(降级跳过): %s", _lb_e)
        feat_list: list = []
        body_vec: Optional[torch.Tensor] = None  # [P70] 体态通道向量（touch/本体）
        for modal, enc in self._percept_encoders.items():
            if modal not in self._PERCEPT_MODAL_KEYS:
                continue  # [容器化] 跳过 proj/auto_blocks 等非编码器键
            frame = perception.get(modal)
            if frame is None:
                frame = perception.get(f"{modal}_frame")
            # [Phase 8-耦合-闭环补齐-具身自我认知] 屏幕自视→视觉通路（"照屏幕"），
            # 本体感觉(硬件状态5维)→躯体/触觉通路——让模型感知"我是什么/我状态如何"
            if frame is None and modal == "vision":
                frame = perception.get("screen")
            if frame is None and modal == "touch":
                frame = perception.get("body")
            # [Phase 10-补丁14] 双通道视觉编码优先（帧细节 + YOLO 语义标签，L8 回退原 SpikeTrain 路径）
            if modal == "vision" and frame is not None:
                dc_vec = self._dual_channel_vision_vec(frame, perception, device)
                if dc_vec is not None:
                    feat_list.append(dc_vec)
                    continue
            feat = None
            if modal == "audio" and frame is not None:
                # 音频：AGC + 能量包络（弱/非语言信号也能触发脉冲）
                env = self._audio_to_envelope(frame)
                if env is not None:
                    feat = env.to(device)
            if feat is None:
                feat = self._frame_to_features(frame, device)
            if feat is None:
                continue
            try:
                # 编码器 forward: (1, F) → (1, steps, dim) 脉冲
                spk, _ = enc(feat.unsqueeze(0))
                # [Phase 10-补丁27] 液态突触感知时序整合（节奏在突触级编码，L8 回退原池化）
                modal_vec = self._liquid_temporal_vec(spk, device)
                if modal_vec is None:
                    # 时间步平均池化 → (dim,)
                    modal_vec = spk.mean(dim=1).reshape(-1)
                # [P70] 捕获体态通道向量（touch/本体）→ 供自指旁路
                if modal == "touch":
                    body_vec = modal_vec
                feat_list.append(modal_vec)
            except Exception as e:  # noqa: BLE001 — 单模态失败降级
                logger.debug("感知模态 %s 编码失败(降级): %s", modal, e)
        if not feat_list:
            return None
        # 拼接三模态 → 融合投影 → (d_model,)
        fused = torch.cat(feat_list, dim=-1)
        pad = PERCEPT_SPIKE_DIM * 3 - fused.numel()
        if pad > 0:
            fused = torch.cat([fused, torch.zeros(pad, device=fused.device)])
        # [感知子空间自治 2026-08-26] 块对角满秩分层映射：保留 192 维自治 code（可逆），
        # 128 维 sem 仅作语言外部接口，不再独占歼灭 33.3% 输入自由度。
        if self._percept_auto_blocks is not None:
            _slices = fused[:PERCEPT_SPIKE_DIM * 3].chunk(3, dim=-1)
            auto_latent = torch.cat(
                [_blk(_s) for _blk, _s in zip(self._percept_auto_blocks, _slices)],
                dim=-1)
            self._percept_auto_latent = auto_latent
            sem = self._percept_proj(auto_latent)
        else:
            self._percept_auto_latent = fused[:PERCEPT_SPIKE_DIM * 3]
            sem = self._percept_proj(fused[:PERCEPT_SPIKE_DIM * 3])
        # [P70] 体态自指旁路：sem += bypass_weight * proj(body_vec)（配置驱动 + L8）
        if body_vec is not None:
            try:
                from common.L4_0_engines.cognitive.body_self_ref_patch import (
                    body_self_ref_enhance)
                sem = body_self_ref_enhance(self, sem, body_vec)
            except Exception as e:  # noqa: BLE001 — L8 降级原语义
                logger.warning("P70 体态旁路异常(降级原语义): %s", str(e)[:80])
        elif getattr(self, "proprioception_vec", None) is not None:
            # [P561] 本体感数据源：系统 proprioception_vec（感知循环反馈池化）→ 增强
            try:
                from common.L4_0_engines.cognitive.body_self_ref_patch import (
                    body_self_ref_enhance)
                sem = body_self_ref_enhance(self, sem, self.proprioception_vec)
            except Exception as e:  # noqa: BLE001 — L8 降级原语义
                logger.warning("P561 本体感旁路异常(降级原语义): %s", str(e)[:80])
        else:
            # [P561] 本体感数据源（系统实例）：感知循环反馈池化写入系统
            try:
                from common.L5_2_services.orchestrators.integration_orchestrator import (
                    IntegrationOrchestrator,
                )
                _sys = IntegrationOrchestrator.get_system()
                _pv = getattr(_sys, "proprioception_vec", None) if _sys is not None else None
                if _pv is not None:
                    from common.L4_0_engines.cognitive.body_self_ref_patch import (
                        body_self_ref_enhance)
                    sem = body_self_ref_enhance(self, sem, _pv)
            except Exception as e:  # noqa: BLE001 — L8 降级原语义
                logger.warning("P561 系统本体感旁路异常(降级原语义): %s", str(e)[:80])
        return sem

    def percept_augmented_generate(
            self, latent: Optional[torch.Tensor] = None,
            modal: Optional[str] = None) -> Optional[Dict[str, torch.Tensor]]:
        """[感知子空间自治 2026-08-26] 从自治 code 逆映射重建多模态内容（增强生成）。

        海马体"压缩→检索→增强生成"的"增强生成"前提是通道可逆/按需重建：本方法把
        _perception_to_semantic 存下的 _percept_auto_latent（192 维，块对角满秩，可逆）
        按 3×64 切回每模态 code，并用对应自治块逆矩阵回馈原生模态特征——从"种子"
        重建"读到的生成内容"，与存的就是种子、读的是生成对齐。

        Args:
            latent: 自治 code（192 维）；None 时取最近一次前向的 _percept_auto_latent
            modal: 仅取某模态（vision/audio/touch）；None 全量
        Returns:
            {"auto_latent", "per_modal", "reconstructed", "modal_order"}；不可用 → None
        """
        if self._percept_auto_blocks is None:
            return None
        _latent = latent if latent is not None else self._percept_auto_latent
        if _latent is None:
            return None
        _latent = _latent.detach().float()
        _modal_order = self._percept_auto_blocks.keys() if isinstance(
            self._percept_auto_blocks, dict) else None
        _blocks = self._percept_auto_blocks if isinstance(
            self._percept_auto_blocks, dict) else {
                "vision": self._percept_auto_blocks[0],
                "audio": self._percept_auto_blocks[1],
                "touch": self._percept_auto_blocks[2]}
        _slices = _latent.chunk(3, dim=-1)
        per_modal: Dict[str, torch.Tensor] = {}
        reconstructed: Dict[str, torch.Tensor] = {}
        for i, (mk, _blk) in enumerate(_blocks.items()):
            if modal is not None and mk != modal:
                continue
            _code = _slices[i]
            per_modal[mk] = _code
            try:
                _w = _blk.weight  # (64,64) 满秩
                _inv = torch.linalg.solve(_w, _code.unsqueeze(-1)).squeeze(-1)
                reconstructed[mk] = _inv
            except Exception as _e:  # noqa: BLE001 — L8 奇异回退伪逆
                logger.debug("autonomy 块 %s 逆映射失败(用伪逆): %s", mk, str(_e)[:80])
                try:
                    reconstructed[mk] = torch.linalg.pinv(_blk.weight) @ _code.unsqueeze(-1)
                    reconstructed[mk] = reconstructed[mk].squeeze(-1)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("percept_augmented_generate 执行失败: %s", e)
                    reconstructed[mk] = _code
        return {
            "auto_latent": _latent,
            "per_modal": per_modal,
            "reconstructed": reconstructed,
            "modal_order": _modal_order,
        }

    # ── 推理：四头调制 + 概念流生成 ──

    def generate_with_intent(self, core: Any, text: str,
                             max_len: int = 64,   # [补丁40] 32→64：BPE 子词≈0.5 字/词
                             temperature: float = 0.7,
                             top_k: int = 20,
                             repetition_penalty: float = 1.2,  # [补丁41] 防复读坍缩（TF-4 实证 0.98 CJK 零复读）
                             min_len: int = 0,  # [P93] 最小生成长度（防低温度早停；0=不限制）
                             perception: Optional[Dict[str, Any]] = None,
                             condition: Optional[str] = None,
                             working_memory_slot: Optional[Any] = None  # MEM1第二阶段：工作记忆slot注入I头
                             ) -> Optional[Dict[str, Any]]:
        """文本语义（+感知语义）经四头（intent 调制）融合矩阵状态 → 概念流自回归输出

        [Phase 8-耦合-感知] perception 传入时：感知帧 → 脉冲特征 → 融合投影，
        与文本语义加权融合后进四头——语言生成真正"感知到什么 → 表达什么"。

        [P87-生成侧] condition 传入时（配置 p87.enabled=true 生效）：按条件采样——
        条件语义替代 text 语义作生成条件（与训练侧条件化头对齐：context 语义作
        条件、text 作目标前缀），text 仍作解码器前缀（P95 纪律）。默认关零回归。

        Args:
            perception: think() 的输入字典（vision/audio/touch/text 帧）；None 时纯文本
            condition: 生成条件文本（如任务目标/上下文）；None 时纯 text 生成

        Returns:
            {"token_ids", "text", "logits", "num_tokens"} 或 None（降级，调用方回退原链路）
        """
        if not self._enabled or self._four_head is None:
            return None
        # [P109] 推理期算力弹性：按输入复杂度弹性分配生成算力（快/慢双路径）
        # 配置驱动（unified_training.yaml p109.enabled），默认关 → 原参数零回归
        _p109 = _load_p109_config()
        if _p109.get("enabled", False):
            max_len, temperature, top_k = _elastic_generate_params(
                _p109, text, max_len, temperature, top_k)
        # [P87-生成侧] 条件化推理：condition 存在且配置开启 → 条件语义替换 text 语义
        # 作生成条件（L8：配置缺失/异常/未传 → 原 text 语义零回归）
        _p87 = _load_p87_config()
        _cond_text: Optional[str] = None
        if _p87.get("enabled", False) and condition:
            _cond_text = condition
        # [补丁24-热切换] 推理懒加载热检查：训练/压缩产物落盘→自动生效（节流+L8）
        from common.L4_0_engines.cognitive.weight_hot_switch import hot_switch_check
        hot_switch_check(bridge=self, core=core)
        # [DeviceRole-B1] 推理生成设备对齐：角色注册表 inference.generate_decoder 驱动。
        # 目标为算力设备且模型未就位 → 临时迁移四头 + core（含 concept_decoder），
        # 生成结束 finally 迁回（保持调用方模型状态不变）；解析失败/迁移失败 → 原设备零回归。
        _gen_dev, _gen_moved, _gen_backup = self._align_generate_device(core)
        _result: Optional[Dict[str, Any]] = None
        try:
            if core is None or not hasattr(core, "concept_decoder"):
                return None
            # [P69-补] 1fa01e3 仅在 generate 前解 core.concept_decoder 子树（见本文件下方
            #   :_unwrap 调用），漏了本路径更早的 core.forward(visual_feat=...)（P69 分支）
            #   ——其内部对被 apply_checkpointing 包进 CheckpointWrapper 的可下标容器做
            #   [i] 即抛 '...object is not subscriptable' → 94 行/次刷屏并降级静态态。
            #   按既定契约把 core 整树幂等解包一次：遇包装器即 .module 原地 setattr
            #   重挂同一 nn.Module（Parameter 不复制、权重联动不断）。按对象 id 去重，
            #   每个 core 在本进程只走一次递归；此处是 no_grad 推理路径，eval 下包装层
            #   本就是透传，解包不改变 forward 数值。边界：只解 core，不扩 four_head
            #   （self._four_head(...) 在 P69 之前调用未报错）；训练侧根因在
            #   apply_checkpointing 连容器一起包，gradient_checkpoint.py 他线在途未动。
            # [N2] 去掉按 id(core) 一次性守卫：训练装配 apply_checkpointing 在推理首调
            #   之后才执行（PID 88520 实测 17:14:48 二次 enable 重包装），首调已记
            #   id → 重包后不再解，P69 core.forward(...)["compact"] 内容器[i] 抛
            #   not subscriptable（17:15:32 实测）。_unwrap 幂等，无包装器时仅走一遍
            #   named_children，eval/no_grad 透传，微秒级开销可忽略。
            self._unwrap_checkpoint_wrappers(core)
            # [P77 外部魂] 魂(自研)未跑通前，配置 external_soul.enabled=true 用第三方
            # 模型(阿里 Qwen via Ollama)替代生成；成功后仍走 tool_call_gateway 真实
            # 工具操作；L8：不可用/失败 → 回退自研生成。
            ext_text = None
            try:
                from common.L4_0_engines.cognitive.external_soul_bridge import (
                    maybe_external_generate)
                # [源码精读-优化④/工具 schema 注入] 外部魂 system_prompt 携带可用工具
                # （默认开启 TIANDAO_TOOLSCHEMA_INJECT=1，用户拍板 2026-08-14；=0 关闭 → 空 prompt）
                from common.L4_0_engines.cognitive.tool_call_patch import (
                    build_tool_system_prompt)
                ext_text = maybe_external_generate(
                    text, perception, system_prompt=build_tool_system_prompt())
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("generate_with_intent 执行失败: %s", e)
                ext_text = None
            if ext_text is not None:
                from common.L4_0_engines.cognitive.tool_call_patch import tool_call_gateway
                text_out = tool_call_gateway(
                    self, core, text, ext_text, max_len=max_len,
                    temperature=temperature, top_k=top_k)
                return {"token_ids": [], "text": text_out, "logits": None,
                        "num_tokens": 0, "soul": "external"}
            # [P43-v2] 确保 decoder 协议通道已激活
            self._ensure_decoder_protocol(core)
            # [DeviceRole-B1] 生成设备 = 角色注册表解析值（_align_generate_device 已就位）
            device = _gen_dev
            # [P50/P51] token 级序列输入（与训练分布一致：I 头位置结构来源；整句复制 → (1,1,D)
            # 单向量在训练 token 级后推理坍缩——P51 复测实证）
            # [P87-生成侧] 条件化：condition 语义作生成条件（text 保持前缀 P95 纪律）
            _sem_src = _cond_text if _cond_text is not None else (text or "")
            sem_seq = self.text_to_token_seq(_sem_src, device, core)  # (1,n,D)
            # [Phase 8-耦合-闭环补齐] 应用言语自我校正信号（上次失配 → 本次修正）
            sem_seq = self._apply_self_correction(sem_seq, device)
            # [Phase 8-耦合-感知/HUD] 感知语义融合：HUD 转译提示优先，降级原始感知
            # （percept (D,) 经 unsqueeze 广播到 token 序列，与训练路径 compute_e2e_loss 一致）
            percept_sem = self._hud_enhanced_semantic(perception, device)
            if percept_sem is None:
                percept_sem = self._perception_to_semantic(perception, device)
            if percept_sem is not None:
                # [P561-设备对齐] 防御：感知语义强制对齐生成设备（混设备触发
                # Expected all tensors to be on the same device——338 次/晚降级根因候选）
                if not self._same_device(percept_sem.device, device):
                    percept_sem = percept_sem.to(device)
                sem_seq = 0.5 * sem_seq + 0.5 * percept_sem.unsqueeze(0).unsqueeze(0)
            # [世界模型预测调制] 从perception提取world_model_pred（8维预测状态），
            # 投影到d_model后与sem_seq加权融合——语言生成受对下一状态的预测引导，
            # 实现想到什么说什么的预测驱动表达。L8：缺失/异常 -> 零回归不调制。
            if isinstance(perception, dict) and perception.get("world_model_pred") is not None:
                try:
                    import numpy as np
                    _wm_pred = perception["world_model_pred"]
                    if isinstance(_wm_pred, np.ndarray):
                        _wm_pred = _wm_pred.flatten().tolist()
                    if isinstance(_wm_pred, list) and len(_wm_pred) > 0:
                        _wm_tensor = torch.tensor(
                            _wm_pred[:8], dtype=torch.float32, device=device)
                        if not hasattr(self, "_wm_pred_proj") or self._wm_pred_proj is None:
                            self._wm_pred_proj = torch.nn.Linear(
                                8, self.d_model, bias=False).to(device)
                            torch.nn.init.xavier_uniform_(
                                self._wm_pred_proj.weight, gain=0.1)
                            self._wm_pred_proj.eval()
                        _wm_sem = self._wm_pred_proj(_wm_tensor)
                        sem_seq = 0.85 * sem_seq + 0.15 * _wm_sem.unsqueeze(0).unsqueeze(0)
                except Exception as _wm_e:  # noqa: BLE001 - L8
                    logger.debug("world model pred modulation degraded: %s", _wm_e)
            with torch.no_grad():
                # [P44 已弃] 条件模式适配保留：intent_from_condition=False 时不生效
                # （P42 稳定模式走默认注意力路径）。若经配置重新启用 P44，
                # 此标志自动接通外部任务条件 = 语义向量（用户意图）。
                attn_kwargs = {}
                if getattr(self._four_head, "intent_from_condition", False):
                    attn_kwargs["intent_condition"] = sem_seq.mean(dim=1)
                # ── MEM1第二阶段：工作记忆slot注入I头（接口预留，L8降级）──
                if working_memory_slot is not None:
                    attn_kwargs["working_memory_slot"] = working_memory_slot
                attn_out, attn_info = self._four_head(sem_seq, **attn_kwargs)
                # [P43-v2] 提取全局意图协议供 decoder 条件注入
                intent_protocol = attn_info.get("intent_protocol", None) if attn_info else None
                sem_vec = attn_out.mean(dim=1).reshape(-1)            # (D,)
                # [P69] 推理条件注入修复：compact 必须由语义驱动（与训练路径一致）
                # 训练（compute_e2e_loss L1086）：core.forward(visual_feat=sem_vec) → 语义演化 compact
                # 原推理：core._get_compact_state()（静态内部状态）→ 条件几乎不进入矩阵状态
                # → 训练学到的"条件→生成"映射在推理时失效（补丁42 条件词命中 3/8 根因）
                # 修复：推理同样走 core.forward(sem_vec) 获得语义驱动 compact，L8 失败回退静态态
                compact = None
                try:
                    compact = core.forward(visual_feat=sem_vec.unsqueeze(0))["compact"].reshape(-1)
                    if not self._same_device(compact.device, device):
                        compact = compact.to(device)
                except Exception as _e:  # noqa: BLE001 — L8 降级原路径
                    logger.warning("P69 语义驱动 compact 失败(降级静态态): %s", str(_e)[:80])
                    compact = None
                if compact is None:
                    compact = core._get_compact_state()
                if compact.dim() == 1:
                    compact = compact.unsqueeze(0)
                # [P561-设备对齐] 防御：compact 强制对齐生成设备（静态态可能在原设备）
                if not self._same_device(compact.device, device):
                    compact = compact.to(device)
                # [P69] 条件注入与训练路径完全一致：训练喂 decoder(input_ids, compact)
                # （compute_e2e_loss L1098 无 0.3 叠加），推理也必须直接喂 compact——
                # 原推理 cond = compact + 0.3*sem_proj（训练中不存在的叠加项）→ 推理分布偏离训练
                # 修复：去掉 0.3 叠加，推理条件 = 训练条件（forward 语义驱动 compact）
                cond = compact[0].unsqueeze(0)
                # [P95] GPT 前缀：prompt tokens 作为解码器可见前缀（与训练 tokenize
                # 同源）。根因修复——此前 prompt 仅在四头池化为单向量作常数调制，
                # token 级信息全丢（"你好，你在做什么？"→ 128 维向量），生成与输入
                # 无关；现在解码器自回归时能"看到" prompt 具体内容（对齐 LLM 范式）。
                prefix_ids = None
                try:
                    from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                        VocabGrowthHook)
                    _vg = VocabGrowthHook.get_instance()
                    prefix_ids = list(_vg.tokenize(text or ""))
                except Exception as e:  # noqa: BLE001 — L8 无前缀（退化为原常数调制）
                    logger.warning("generate_with_intent 执行失败: %s", e)
                    prefix_ids = None
                # [P43-v2] 协议直接传给 decoder（条件注入增强：FiLM+AdaLN-lite）
                gen_kwargs = dict(
                    state_condition=cond, max_len=max_len,
                    temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    min_len=min_len,  # [P93] 防低温度早停
                    prefix_ids=prefix_ids,  # [P95] prompt tokens 前缀
                )
                if intent_protocol is not None and hasattr(core.concept_decoder, "protocol_proj"):
                    gen_kwargs["intent_protocol"] = intent_protocol
                    # [P43-v3] 叠加态坍缩：温度控制协议注入强度（与采样温度一致）
                    gen_kwargs["protocol_temperature"] = temperature
                # [P-ckpt-unwrap] 训练装配 apply_checkpointing 把 fourhead 子树（含
                # head_freq_modulators 这个 nn.ParameterList）包成 CheckpointWrapper；
                # 该包装器无 __getitem__，FrequencyEncoding.forward 对
                # head_freq_modulators[i] 下标即抛 'CheckpointWrapper' object is not
                # subscriptable → 整链降级原链路。按契约解包 .module（同一 nn.Module
                # 对象，权重联动不断；eval 下包装层本就是 no-op 透传）。
                self._unwrap_checkpoint_wrappers(core.concept_decoder)
                token_ids, logits = core.concept_decoder.generate(**gen_kwargs)
            text_out = core._decode_tokens_to_text(token_ids)
            # [P111 2026-08-17] 生成端解码质量闸（太初2号对照吸收——"宁可沉默
            # 不语，不可字粉成篇"）：生成后校验 CJK 占比/复读占比/长度，不达标 →
            # 降级简短回复 + 记录 stats。配置驱动默认关（unified_training.yaml
            # quality_gate.enabled）；L8：配置异常跳过闸门零回归；不阻塞生成。
            _qg_cfg = _load_quality_gate_config()
            _qg_degraded = False
            if _qg_cfg.get("enabled", False) and text_out:
                self._quality_gate_stats["checks"] += 1
                _qg_ok, _qg_metrics = _quality_gate_check(text_out, _qg_cfg)
                if not _qg_ok:
                    _qg_degraded = True
                    text_out = str(_qg_cfg.get("degrade_text", "…")) or "…"
                    self._quality_gate_stats["degraded"] += 1
                    self._quality_gate_stats["last_metrics"] = _qg_metrics
                    logger.warning("P111 质量闸降级: 指标=%s 输出=%r",
                                   _qg_metrics, str(text_out)[:20])
            # [补丁-DSH①] PTC 程序化工具调用桥接：脚本标记优先（沙箱执行→回注→重生成）；
            # 未启用/无脚本标记 → 原样返回，自然回落补丁30 单步工具桥接（L8 降级）
            from common.L4_0_engines.cognitive.tool_script_patch import tool_script_gateway
            text_out = tool_script_gateway(self, core, text, text_out,
                                           max_len=max_len, temperature=temperature,
                                           top_k=top_k)
            # [Phase 2-路径B-补丁30] 工具调用桥接：检测标记→执行→回注重生成（L8 降级）
            from common.L4_0_engines.cognitive.tool_call_patch import tool_call_gateway
            text_out = tool_call_gateway(self, core, text, text_out,
                                         max_len=max_len, temperature=temperature,
                                         top_k=top_k)
            # [Phase 8-耦合-感知-声学回路] 发声：模型说出的话进入自听回路
            # （TTS 合成 + 记录自声；失败不阻塞生成，L8 降级）
            if self._acoustic is not None and text_out:
                self._acoustic.speak(text_out, play=False)
            # [Phase 8-耦合-闭环补齐] 言语自我监控：说→听→纠
            # 意图（输入 text）vs 自听（text_out）一致性误差 → 反向修正信号
            monitor = None
            if text_out:
                monitor = self._monitor_self_speech(text, text_out)
            # [B2 闭环] 输出反馈回流：说→听→纠得到的自听失配信号入学习侧感官
            # （RealtimeTrainingData），使言语反馈真正进入梯度下降（修复"只有推理侧纠错、
            # 训练侧无反馈"的断点）。反馈向量=反向校正向量（128D）或误差标量平铺；
            # modal="audio" 走音频通路消费。L8：无反馈/异常 → 零回归不阻塞生成。
            if monitor is not None:
                try:
                    from common.L4_0_engines.cognitive.realtime_training_data import (
                        RealtimeTrainingData)
                    _rtd = RealtimeTrainingData.get_instance()
                    if _rtd is not None and getattr(_rtd, "ok", False):
                        _fb_vec = None
                        if self._self_correction is not None:
                            _fb_vec = self._self_correction.detach().cpu().numpy()
                        elif monitor.get("error") is not None:
                            _fb_vec = [float(monitor["error"])] * 128
                        if _fb_vec is not None:
                            _rtd.feed_output_feedback(
                                "audio", _fb_vec,
                                meta={"source": "self_listen",
                                      "intent_text": text,
                                      "spoken_text": text_out,
                                      "error": monitor.get("error"),
                                      "consistent": monitor.get("consistent")})
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("generate_with_intent 执行失败: %s", e)
            # [Phase 10-补丁15 P0] 语言幻觉率评估（后置质量门，L8 降级不阻塞生成）
            hallucination = {}
            try:
                from common.L4_0_engines.cognitive.hallucination.evaluator import (
                    LanguageHallucinationEvaluator)
                _he = LanguageHallucinationEvaluator.get_instance()
                if _he.ok and text_out:
                    hallucination = _he.evaluate(text_out)
                elif not _he.ok:
                    hallucination = {"error": _he.failed_reason or "评估器不可用"}
            except Exception as e:
                logger.warning("generate_with_intent 执行失败: %s", e)
            # [P0-B4 联动断点修复] KAN 可解释幻觉判定接入生成后置（L8 降级不阻塞）
            kan_hallucination = {}
            try:
                from common.L4_0_engines.cognitive.hallucination_kan import (
                    HallucinationKanJudge)
                _hkj = HallucinationKanJudge.get_instance()
                if _hkj and _hkj.ok and text_out:
                    kan_hallucination = _hkj.evaluate_claim(text_out)
            except Exception as e:
                logger.warning("generate_with_intent 执行失败: %s", e)
            # [P85/P86] 推理经验捕获：三元组（上下文+输出+结果信号）落盘 + 结果门控
            # 沉淀进自生成语料池（一致+无幻觉 → 低比例回流训练）。
            # 推理产物回流训练；L8：失败/门控不过 → 不影响推理。
            try:
                from common.L4_0_engines.cognitive.experience_recorder import (
                    ExperienceRecorder)
                _er = ExperienceRecorder.get_instance()
                if _er is not None and _er.ok and text_out:
                    _er.capture(text, text_out, perception=perception,
                                monitor=monitor, hallucination=hallucination)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("generate_with_intent 执行失败: %s", e)
            # [读文本脑内想象] 文本语义 → 脑内预想画卷 → 感知确认（非阻塞，L8 降级不阻塞生成）
            imagination = None
            try:
                from common.L4_0_engines.cognitive.imagination.text_imagination import (
                    TextImaginationBridge)
                _tib = TextImaginationBridge.get_instance()
                imagination = (_tib.maybe_imaginate(sem_vec, text=text)
                               if _tib is not None else None)
            except Exception as e:  # noqa: BLE001 — L8 降级：组件缺失/异常 → None，零回归
                logger.debug("generate_with_intent 执行失败: %s", e)
                imagination = None
            _result = {
                "token_ids": token_ids,
                "text": text_out,
                "logits": logits,
                "num_tokens": len(token_ids),
                "self_monitor": monitor,
                "hallucination": hallucination,
                "kan_hallucination": kan_hallucination,
                # [P111] 质量闸标记（degraded=已降级 / ok=通过或闸门关）
                "quality_gate": "degraded" if _qg_degraded else "ok",
                # [读文本脑内想象] 脑内预想画卷（ok=False/None 表示未触发或降级）
                "imagination": imagination,
            }
            return _result
        except Exception as e:  # noqa: BLE001 — 降级原链路
            logger.warning("四头调制生成失败(降级原链路): %s", e, exc_info=True)
            return None
        finally:
            # [DeviceRole-B1] 生成结束：模型与返回张量迁回原设备（调用方状态不变）
            if _gen_moved:
                try:
                    for _m, _od in _gen_moved:
                        if hasattr(_m, "to"):
                            _m.to(_od)
                    if _result is not None:
                        for _k in ("token_ids", "logits"):
                            _v = _result.get(_k)
                            if isinstance(_v, torch.Tensor):
                                _result[_k] = _v.to(_gen_backup)
                except Exception as _re:  # noqa: BLE001 — L8
                    logger.warning("[DeviceRole-B1] 生成后设备迁回失败: %s", str(_re)[:100])

    def _unwrap_checkpoint_wrappers(self, module: Any) -> None:
        """递归解包 fourhead 子树上的 CheckpointWrapper（推理生成路径专用）。

        训练装配期（orchestrator/trainer/unified_optimizer_mixin 调 apply_checkpointing）
        把命中 checkpoint_layers 的子模块包成 CheckpointWrapper。该包装器是
        nn.Module 子类，真实模块挂在 ``.module``，但**未定义 __getitem__**。
        FrequencyEncoding.forward 对 ``self.head_freq_modulators``（本是
        nn.ParameterList，可下标）做 ``[i]``；当该 ParameterList 被一并包进
        CheckpointWrapper 时即抛 ``TypeError: 'CheckpointWrapper' object is not
        subscriptable``，整条四头调制生成降级到原链路（日志刷屏根因）。

        契约修法：遍历子模块树，遇 CheckpointWrapper 即用 ``.module`` 原地替换
        （setattr 重新挂载同一 nn.Module 对象，nn.Parameter 不复制、权重联动不断），
        再递归进内层。不 try/except 吞错；结构不符由外层既有 except 兜底。
        eval/no_grad 下 CheckpointWrapper.forward 本就透传 .module，解包无行为差异。
        """
        from common.L2_0_tools.training.train_system.gradient_checkpoint import (
            CheckpointWrapper,
        )
        if not isinstance(module, torch.nn.Module):
            return
        for name, child in list(module.named_children()):
            if isinstance(child, CheckpointWrapper):
                inner = child.module
                setattr(module, name, inner)
                self._unwrap_checkpoint_wrappers(inner)
            else:
                self._unwrap_checkpoint_wrappers(child)

    # ── 训练：端到端 loss（P0-2 验证链路） ──

    def _align_generate_device(self, core: Any):
        """[DeviceRole-B1] 推理生成设备对齐：角色注册表 inference.generate_decoder 驱动。

        解析目标设备（异常/缺失 → 回退四头当前设备，原行为零回归）；目标为算力
        设备且模型未就位 → 临时迁移四头 + core（含 concept_decoder）；迁移失败 →
        回滚并保持原设备。返回 (gen_dev, [(module, orig_dev)...], backup_dev)。
        """
        cur = next(self._four_head.parameters()).device
        dev_str = ""
        try:
            from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
            dev_str = DeviceRoleResolver.get_instance().resolve("inference.generate_decoder")
        except Exception as _e:  # noqa: BLE001 — L8
            logger.warning("[DeviceRole-B1] 角色解析失败(回退四头设备): %s", str(_e)[:100])
        if dev_str not in ("cpu", "cuda", "xpu", "mps"):
            return cur, [], cur
        target = torch.device(dev_str)
        if self._same_device(target, cur):
            return cur, [], cur
        moved: list = []
        try:
            for _m in (self._four_head, core):
                if _m is not None and hasattr(_m, "to") and hasattr(_m, "parameters"):
                    _md = next(_m.parameters()).device
                    if not self._same_device(_md, target):
                        _m.to(target)
                        moved.append((_m, _md))
        except Exception as _de:  # noqa: BLE001 — L8 迁移失败 → 回滚原设备
            logger.warning("[DeviceRole-B1] 生成设备迁移失败(回滚原设备): %s", str(_de)[:100])
            for _m, _od in moved:
                try:
                    _m.to(_od)
                except Exception as e:  # noqa: BLE001
                    logger.warning("_align_generate_device 执行失败: %s", e)
            return cur, [], cur
        return target, moved, cur

    @staticmethod
    def _same_device(a, b) -> bool:
        """设备相等判断（归一化 index）。

        torch 2.13 的 device 相等性不归一化 index：device('xpu') != device('xpu:0')
        （cuda 同理）。直接 == 会把"同一设备"误判为不同 → 每次调用重复 .to()。
        统一比较 (type, index or 0)。
        """
        try:
            if not isinstance(a, torch.device):
                a = torch.device(str(a))
            if not isinstance(b, torch.device):
                b = torch.device(str(b))
            return a.type == b.type and (a.index or 0) == (b.index or 0)
        except Exception as e:  # noqa: BLE001 — L8 兜底
            logger.warning("_same_device 执行失败: %s", e)
            return str(a) == str(b)

__all__ = ["E2ELanguageBridge"]



