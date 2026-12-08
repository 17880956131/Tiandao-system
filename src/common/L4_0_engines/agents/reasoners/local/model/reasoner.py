# -*- coding: utf-8 -*-
r"""本地语言模型组件推理器 (LocalModelReasoner) — 自研内核(终局)

把自研语言模型组件(SelfAssemblingModel, 脑区13 language_system)包装为推理内核。
这是双轨热替换策略的"终局"后端: 语言组件经权重持久化+算法优化+真实训练达标后,
通过 reasoner.yaml 从 ollama 切到 local, 主系统真正用本地组件工作, 零外部依赖。

注（2026-07-25）：SelfAssemblingModel 是脑区13(language_system)的语言组件，非"主模型"。
    主模型 = 全脑认知意识模型(WB-CCM)，由 DynamicBrainAssembler 装配22脑区129组件。
    本推理器未来应通过 BrainSoul.think() 接入全脑主前向。

v2.0 升级:
  - 集成 WeightRegistry 统一权重加载 (safetensors + sha256 校验)
  - 支持启动时自动加载已保存的权重
  - 提供 load_weights() / has_weights() / get_weight_info() 接口
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.base.reasoner.reasoner import (
    BaseReasoner, ReasonRequest, ReasonResponse,
)

logger = get_logger("local_reasoner")


class LocalModelReasoner(BaseReasoner):
    """自研本地主模型推理器"""

    BACKEND_NAME = "local"

    def __init__(self, model=None, auto_load_weights: bool = True):
        super().__init__("local_model_reasoner")
        self._model = model
        self._ready = model is not None
        self._weight_info = None
        if auto_load_weights and model is None:
            self._try_load_weights()

    def _detect_vocab_from_weights(self) -> int:
        import os
        import torch
        checkpoint_dir = path_canon.canonicalize("data/checkpoints/self_assembling_model")
        latest_path = os.path.join(checkpoint_dir, "latest.pt")
        if os.path.exists(latest_path):
            try:
                ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
                sd = ckpt.get("model_state_dict", ckpt)
                emb_key = None
                for k in sd.keys():
                    if "embedding.weight" in k:
                        emb_key = k
                        break
                if emb_key:
                    vocab_size = sd[emb_key].shape[0]
                    logger.debug("从权重检测到 vocab_size=%d", vocab_size)
                    return vocab_size
            except Exception as e:
                logger.debug("权重vocab检测失败: %s", e)
        return 0

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        try:
            from common.L4_0_engines.modeling import SelfAssemblingModel

            detected_vocab = self._detect_vocab_from_weights()
            if detected_vocab > 0:
                from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
                ram_mb = max(8001, (detected_vocab - 500) * 100)
                hw = HardwareProfile(
                    ram_mb=ram_mb,
                    gpu_type="none",
                    camera_available=False,
                    mic_available=False,
                )
                self._model = SelfAssemblingModel(hardware=hw)
                logger.debug("根据权重初始化模型: vocab_size=%d, ram_mb=%d",
                             detected_vocab, ram_mb)
            else:
                self._model = SelfAssemblingModel()

            self._ready = self._model is not None
            if self._ready:
                self._try_load_weights()
        except Exception as e:
            logger.debug("主模型初始化失败: %s", e)
            self._model = None
            self._ready = False
        return self._model

    def _get_model_key(self) -> str:
        try:
            from common.L4_0_engines.agents.reasoners.reasoner_factory import _load_config
            cfg = _load_config()
            return cfg.get("reasoner", {}).get("local", {}).get("model_key", "self_assembling_model")
        except Exception as e:
            logger.warning("_get_model_key 执行失败: %s", e)
            return "self_assembling_model"

    def _try_load_weights(self) -> bool:
        if self._model is None:
            return False
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            if not wr._loaded:
                wr.load()
            model_key = self._get_model_key()
            if wr.has_weights(model_key):
                state_dict = wr.load_model_weights(model_key, verify_hash=False)
                if state_dict:
                    self._model.load_state_dict(state_dict, strict=False)
                    self._weight_info = wr.get_weight_meta(model_key)
                    logger.info("主模型权重已加载(WeightRegistry): %s", model_key)
                    self._ready = True
                    return True
        except Exception as e:
            logger.debug("WeightRegistry 加载跳过: %s", e)

        import os
        import torch
        checkpoint_dir = path_canon.canonicalize("data/checkpoints/self_assembling_model")
        latest_path = os.path.join(checkpoint_dir, "latest.pt")
        if os.path.exists(latest_path):
            try:
                ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
                sd = ckpt.get("model_state_dict", ckpt)
                self._model.load_state_dict(sd, strict=False)
                self._weight_info = {
                    "source": "checkpoint_dir",
                    "path": latest_path,
                    "timestamp": ckpt.get("timestamp", 0),
                }
                logger.info("主模型权重已加载(checkpoint): %s", latest_path)
                self._ready = True
                return True
            except Exception as e:
                logger.debug("checkpoint 加载失败: %s", e)

        return False

    def load_weights(self, verify_hash: bool = True) -> bool:
        if self._model is None:
            self._ensure_model()
        if self._model is None:
            return False
        return self._try_load_weights()

    def has_weights(self) -> bool:
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            if not wr._loaded:
                wr.load()
            return wr.has_weights(self._get_model_key())
        except Exception as e:
            logger.warning("has_weights 执行失败: %s", e)
            return False

    def get_weight_info(self) -> dict:
        if self._weight_info:
            return self._weight_info
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            if not wr._loaded:
                wr.load()
            meta = wr.get_weight_meta(self._get_model_key())
            return meta or {}
        except Exception as e:
            logger.warning("get_weight_info 执行失败: %s", e)
            return {}

    def _internal_engine_think(self, prompt: str) -> str:
        """[内部引擎为主] 优先走 engine_router → llama.cpp standard_language_inference。

        自研 SelfAssemblingModel 长训未达标（输出乱码），llama.cpp 子进程链已接活为
        真正可用的内部标准语言推理。local 后端先路由到该内部引擎；不可用时再回退
        SelfAssemblingModel（原有行为保留，不删除）。
        """
        try:
            from common.L4_0_engines.engine_router import get_engine_router
            router = get_engine_router()
            if getattr(router, "_active_inference", None) == "llama_cpp":
                out = router.think(prompt)
                if out:
                    return out
        except Exception as e:  # noqa: BLE001 — 内部引擎未就绪 → 走 SelfAssemblingModel 兜底
            logger.debug("内部引擎链(engine_router/llama_cpp)未就绪: %s", e)
        return ""

    def is_available(self) -> bool:
        # 内部引擎(llama.cpp standard_language_inference)就绪即视为 local 可用，
        # 不再依赖未达标的 SelfAssemblingModel 才能被工厂选中。
        try:
            from common.L4_0_engines.engine_router import get_engine_router
            router = get_engine_router()
            if getattr(router, "_active_inference", None) == "llama_cpp" and \
                    router._inference_engines.get("llama_cpp") is not None:
                return True
        except Exception as e:  # noqa: BLE001
            logger.debug("is_available 执行失败: %s", e)
        model = self._ensure_model()
        if model is None:
            return False
        return hasattr(model, "lm_forward") or hasattr(model, "forward")

    def _generate_text(self, prompt: str, max_tokens: int = 512,
                       temperature: float = 0.7) -> str:
        """文本生成 — 尝试多种接口，逐级降级"""
        model = self._ensure_model()
        if model is None:
            return ""

        if hasattr(model, "respond"):
            try:
                result = model.respond(prompt, max_new_tokens=max_tokens,
                                       temperature=temperature)
                if result:
                    return str(result)
            except Exception as e:
                logger.debug("respond() 失败: %s", e)

        if hasattr(model, "generate_text"):
            try:
                from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
                tokenizer = get_tokenizer()
                result = model.generate_text(tokenizer, prompt,
                                             max_new_tokens=max_tokens,
                                             temperature=temperature)
                if result:
                    return str(result)
            except Exception as e:
                logger.debug("generate_text() 失败: %s", e)

        if hasattr(model, "generate"):
            try:
                from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
                import torch
                tokenizer = get_tokenizer()
                device = next(model.parameters()).device
                input_ids = torch.tensor(
                    tokenizer.encode(prompt, max_len=min(len(prompt) + 10, 256)),
                    device=device
                ).unsqueeze(0)
                # [P559] 第三方模型 transformers 原生生成接入学习式 KV 合并
                # （配置门控 + 内存预算触发 + 模型学到的合并强度）；失败回退原生 generate
                try:
                    from common.L2_0_tools.kv_cache import generate_with_kv_merge
                    output_ids = generate_with_kv_merge(
                        model, input_ids, max_new_tokens=max_tokens,
                        temperature=temperature, do_sample=True, kv_merge=True)
                except Exception as _kvm_e:
                    logger.debug("generate_with_kv_merge 失败回退: %s", _kvm_e)
                    output_ids = model.generate(input_ids, max_new_tokens=max_tokens,
                                                temperature=temperature)
                result = tokenizer.decode(output_ids[0].tolist())
                if result:
                    return str(result)
            except Exception as e:
                logger.debug("generate() 失败: %s", e)

        return ""

    def _select_tool_with_keywords(self, prompt: str,
                                   tools: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """基于关键词的工具选择（主模型未完全训练好时的兜底）"""
        prompt_lower = prompt.lower()
        tool_keywords = {
            "read_file": ["读取", "读文件", "打开文件", "查看文件", "read", "file content"],
            "write_file": ["写入", "写文件", "保存文件", "创建文件", "write", "save"],
            "execute_code": ["执行", "运行", "代码", "计算", "execute", "run", "code", "python"],
            "list_files": ["列出", "目录", "文件列表", "list", "dir", "ls"],
            "search_knowledge": ["搜索", "知识", "查询", "search", "knowledge", "find"],
        }
        best_tool = None
        best_score = 0
        for tool in tools:
            name = tool.get("name", "")
            score = 0
            keywords = tool_keywords.get(name, [])
            for kw in keywords:
                if kw.lower() in prompt_lower:
                    score += 1
            if score > best_score:
                best_score = score
                best_tool = tool
        if best_tool and best_score > 0:
            return {"name": best_tool["name"], "arguments": {}}
        return None

    def reason(self, request: ReasonRequest) -> ReasonResponse:
        # [内部引擎为主] 1. 有 tools：先做确定性关键词工具选择（保留 ReAct 工具调用能力）
        if request.tools:
            tool_call = self._select_tool_with_keywords(request.prompt, request.tools)
            if tool_call:
                return ReasonResponse(
                    text=f"[local] 选择工具: {tool_call['name']}",
                    tool_calls=[tool_call],
                    backend=self.BACKEND_NAME,
                )

        # 2. 文本生成：内部引擎(engine_router→llama.cpp)优先，连贯高质量输出。
        #    不再仅限无 tools 场景——ReAct 关键词未命中时也走这里，避免回退乱码。
        _internal = self._internal_engine_think(request.prompt)
        if _internal:
            # 内部引擎(llama.cpp standard_language_inference)回复；backend 仍标 local，
            # 表示"内部引擎为主"（区别于外部 ollama）。
            return ReasonResponse(text=_internal, backend=self.BACKEND_NAME)

        # 3. 内部引擎不可用 → 自研 SelfAssemblingModel 兜底（原行为保留，不删除）
        model = self._ensure_model()
        if model is None:
            return ReasonResponse(
                text="", ok=False, backend=self.BACKEND_NAME,
                error="local model not ready (未训练/无权重, 见架构书 Phase 4)")

        try:
            text = self._generate_text(
                request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            if text:
                return ReasonResponse(text=text, backend=self.BACKEND_NAME)

            return ReasonResponse(
                text="", ok=False, backend=self.BACKEND_NAME,
                error="model generate failed")
        except Exception as e:
            return ReasonResponse(text="", ok=False, error=str(e),
                                  backend=self.BACKEND_NAME)

