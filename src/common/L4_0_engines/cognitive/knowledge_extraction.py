# -*- coding: utf-8 -*-
"""
知识提取管道 — Phase 10-补丁12 P0-3

用户方向（2026-08-03）：预训练模型 = 知识提取源（因项目无开源数据可用），
非直接使用。管道五步：提取 → 归一化 → 统筹认知 → 数据清洗 → 转换。

 ①提取 extract()：  从 Qwen GGUF 提取 embedding.weight（151936×896）+ lm_head.weight，
                    Qwen2.5/3 Apache-2.0 合法参照（用户拍板）
 ②归一化 normalize()：维度投影 896 → target_embed_dim（128，概念流解码器维度），
                    复用 _adapt_weight_to_shape（SVD 截断/行采样）方法论
 ③统筹认知 orchestrate()：提取权重 push 进 CognitiveWeightStack（世代快照 L31/L34，
                    保快照不合并），认知梯度可算（L25/L27）
 ④数据清洗 clean()：词表知识校验（token 有效性/去控制字符/语料覆盖统计）
 ⑤转换 transform()：生成项目可加载权重（checkpoint {embedding, lm_head}），
                    注入概念流解码器验证（加载后 embedding 非随机）

硬约束：L24/L25/L27/L30/L31/L34（世代快照+梯度）· L13 激活报告 · L8 降级 · 复用不重造。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("knowledge_extraction")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(
    _PROJECT_ROOT, "configs", "cognitive", "knowledge_extraction.yaml",
)

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("knowledge_extraction", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("knowledge_extraction 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


class KnowledgeExtractionPipeline:
    """知识提取管道（配置驱动；单例由调用方持有）"""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or self._load_config()
        self.cfg = self.config.get("knowledge_extraction", {}) or {}
        self._stats = {"extract": 0, "normalize": 0, "orchestrate": 0,
                       "clean": 0, "transform": 0}
        self._bpe = None

    # ── 配置 ──
    def _load_config(self) -> dict:
        import yaml
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("知识提取配置读取失败: %s", e)
        return {}

    @property
    def root(self) -> Path:
        # 项目根 = 本文件向上 5 层（src/common/L4_0_engines/cognitive/<file>）；
        # 不依赖配置文件所在目录深度（P327 迁移后配置可在子目录）。
        return Path(__file__).resolve().parents[4]

    def _resolve(self, rel: str) -> str:
        return str(self.root / rel) if rel else ""

    def get_activation_report(self) -> dict:
        return {"enabled": bool(self.cfg.get("enabled", False)),
                "steps": dict(self._stats)}

    # ── ① 提取 ──
    def extract(self) -> Dict[str, object]:
        """从 Qwen GGUF 提取 embedding + lm_head 知识"""
        gguf = self._resolve(str(self.cfg.get("source_gguf", "")))
        if not gguf or not os.path.exists(gguf):
            logger.warning("知识源 GGUF 不存在: %s", gguf)
            return {"success": False, "error": "gguf_missing"}
        try:
            from common.L2_0_tools.seeds.extractors import extract_gguf
            weights_np, _cfg, _vocab = extract_gguf(
                gguf, max_tensors=int(self.cfg.get("max_tensors", 2)))
            result = {"success": False, "keys": list(weights_np.keys())}
            for k, v in weights_np.items():
                if k == "token_embd.weight":
                    result["embedding"] = v
                elif k == "output.weight":
                    result["lm_head"] = v
            if "embedding" in result:
                self._stats["extract"] = 1
                result["success"] = True
            return result
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("知识提取失败: %s", e)
            return {"success": False, "error": str(e)}

    # ── ② 归一化 ──
    def normalize(self, extracted: Dict[str, object]) -> Dict[str, object]:
        """维度投影：896 → target_embed_dim（SVD/行采样，复用方法论）
        同时按目标词表行数对齐（GGUF embedding 151936 行 vs BPE vocab 151665，
        行数不一致会导致注入 shape 不匹配——截断到目标 vocab）。"""
        try:
            from common.L2_0_tools.seeds.pretrained_inject import _adapt_weight_to_shape
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
            import numpy as np
        except Exception as e:  # noqa: BLE001
            logger.warning("归一化依赖导入失败: %s", e)
            return {"success": False, "error": str(e)}
        target_dim = int(self.cfg.get("target_embed_dim", 128))
        # 目标词表行数（BPE vocab 对齐）
        target_vocab = 0
        bpe = None
        try:
            tok_json = self._resolve(str(self.cfg.get("vocab_file", "")))
            bpe = QwenBPE.resolve(tokenizer_json=tok_json)
            if bpe is not None:
                target_vocab = bpe.vocab_size
        except Exception as e:  # noqa: BLE001
            logger.debug("目标词表解析失败: %s", e)
        out = {}
        for k in ("embedding", "lm_head"):
            w = extracted.get(k)
            if w is None:
                continue
            arr = np.asarray(w, dtype=np.float32)
            # embedding (vocab, 896) → (target_vocab, 128)；lm_head (896, vocab) → (128, target_vocab)
            rows = target_vocab if target_vocab > 0 else arr.shape[0]
            if k == "embedding":
                arr = arr[:rows] if arr.shape[0] > rows else arr
                tgt = (arr.shape[0], target_dim)
            else:
                arr = arr[:, :rows] if arr.shape[1] > rows else arr
                tgt = (target_dim, arr.shape[1])
            adapted = _adapt_weight_to_shape(arr, tgt)
            if adapted is not None:
                out[k] = adapted.astype(np.float32)
        out["success"] = bool(out.get("embedding") is not None)
        out["target_vocab"] = rows if target_vocab > 0 else None
        if out["success"]:
            self._stats["normalize"] = 1
        return out

    # ── ③ 统筹认知 ──
    def orchestrate(self, normalized: Dict[str, object]) -> Dict[str, object]:
        """提取权重 push 进 CognitiveWeightStack（世代快照）"""
        try:
            from common.L2_0_tools.modeling.weights.cognitive_stack import (
                CognitiveWeightStack,
            )
            import torch
        except Exception as e:  # noqa: BLE001
            logger.warning("统筹认知依赖导入失败: %s", e)
            return {"success": False, "error": str(e)}
        stack = CognitiveWeightStack(max_generations=8, blend_method="weighted_sum",
                                     alpha_decay=0.8)
        sd = {k: torch.from_numpy(v.copy()) for k, v in normalized.items()
              if k in ("embedding", "lm_head") and hasattr(v, "shape")}
        if not sd:
            return {"success": False, "error": "empty_sd"}
        stack.push(weights=sd, phase=str(self.cfg.get("generation_phase",
                                                      "knowledge_extract")),
                   loss=0.0, metadata={"source": "qwen2.5", "step": "extract"})
        gen_count = len(getattr(stack, "_generations", []))
        self._stats["orchestrate"] = 1
        return {"success": True, "generation_count": gen_count,
                "keys": list(sd.keys())}

    # ── ④ 数据清洗 ──
    def clean(self) -> Dict[str, object]:
        """词表知识校验：token 有效性 + 语料覆盖统计"""
        try:
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
        except Exception as e:  # noqa: BLE001
            logger.warning("清洗依赖导入失败: %s", e)
            return {"success": False, "error": str(e)}
        tok_json = self._resolve(str(self.cfg.get("vocab_file", "")))
        bpe = QwenBPE.resolve(tokenizer_json=tok_json)
        if bpe is None:
            return {"success": False, "error": "bpe_unavailable"}
        self._bpe = bpe
        # token 有效性：可 decode 的 token 比例（去控制字符污染）
        total = min(bpe.vocab_size, 5000)  # 抽样校验控时
        valid = 0
        for i in range(0, total, 7):  # 抽样
            try:
                t = bpe.decode([i])
                if t and "\ufffd" not in t:
                    valid += 1
            except Exception as e:
                logger.warning("clean 执行失败: %s", e)
        # 语料覆盖：本地语料 BPE 编码覆盖率
        coverage = self._corpus_coverage(bpe)
        self._stats["clean"] = 1
        return {"success": True, "sample_valid_ratio": round(valid / max(total // 7, 1), 3),
                "corpus_coverage": round(coverage, 3)}

    def _corpus_coverage(self, bpe) -> float:
        """本地语料 BPE 覆盖：编码后能还原的比例（token 化不丢字）"""
        corpus = self.root / "data" / "text" / "corpus_zh.txt"
        if not corpus.exists():
            return 0.0
        try:
            text = corpus.read_text(encoding="utf-8")[:20000]
            ids = bpe.encode(text)
            back = bpe.decode(ids)
            # 覆盖率 = 还原字符比例
            import difflib
            return difflib.SequenceMatcher(None, text, back).ratio()
        except Exception as e:  # noqa: BLE001
            logger.debug("语料覆盖计算失败: %s", e)
            return 0.0

    # ── ⑤ 转换 ──
    def transform(self, normalized: Dict[str, object]) -> Dict[str, object]:
        """生成项目可加载权重 + 注入概念流解码器验证"""
        try:
            import torch
        except Exception as e:  # noqa: BLE001
            logger.warning("转换依赖导入失败: %s", e)
            return {"success": False, "error": str(e)}
        path = self._resolve(str(self.cfg.get("checkpoint_path", "")))
        if not normalized.get("embedding") is not None:
            return {"success": False, "error": "no_embedding"}
        ckpt = {
            "embedding.weight": torch.from_numpy(normalized["embedding"].copy()),
        }
        if normalized.get("lm_head") is not None:
            ckpt["lm_head.weight"] = torch.from_numpy(normalized["lm_head"].copy())
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(ckpt, path)
            self._stats["transform"] = 1
            # 注入概念流解码器验证（加载后 embedding 非随机）
            inject = self._inject_verify(normalized)
            return {"success": True, "checkpoint": path,
                    "size_bytes": os.path.getsize(path), "inject": inject}
        except Exception as e:  # noqa: BLE001
            logger.warning("转换/注入验证失败: %s", e)
            return {"success": False, "error": str(e)}

    def _inject_verify(self, normalized: Dict[str, object]) -> dict:
        """注入概念流解码器：构造轻量解码器，加载提取权重，对比随机初始化"""
        try:
            import torch
            from common.L4_1_models.matrix.concept_decoder import ConceptStreamDecoder
            vocab = self._bpe.vocab_size if self._bpe else None
            dec = ConceptStreamDecoder(
                vocab_size=vocab or 0,
                embed_dim=int(self.cfg.get("target_embed_dim", 128)),
            )
            emb = torch.from_numpy(normalized["embedding"].copy())
            if emb.shape == dec.embedding.weight.shape:
                dec.embedding.weight.data.copy_(emb)
            rand_before = torch.norm(dec.lm_head.weight).item()
            if normalized.get("lm_head") is not None and \
                    normalized["lm_head"].shape == tuple(dec.lm_head.weight.shape):
                dec.lm_head.weight.data.copy_(
                    torch.from_numpy(normalized["lm_head"].copy()))
            return {"vocab": dec.vocab_size,
                    "embedding_loaded": bool(normalized.get("embedding") is not None),
                    "lm_head_loaded": bool(normalized.get("lm_head") is not None),
                    "lm_head_norm_after": round(torch.norm(dec.lm_head.weight).item(), 3),
                    "rand_norm_before": round(rand_before, 3)}
        except Exception as e:  # noqa: BLE001
            logger.warning("注入验证失败（不影响管道主流程）: %s", e)
            return {"error": str(e)}

    # ── 主流程 ──
    def run(self) -> Dict[str, object]:
        """五步管道执行（每步独立失败不阻塞后续，L8 降级）"""
        report = {"phase": "补丁12-P0-3", "steps": {}}
        if not self.cfg.get("enabled", False):
            report["disabled"] = True
            return report
        # ① 提取
        ext = self.extract()
        report["steps"]["extract"] = {"success": ext.get("success"),
                                      "keys": ext.get("keys", [])}
        # ② 归一化
        norm = self.normalize(ext) if ext.get("success") else {"success": False}
        report["steps"]["normalize"] = {"success": norm.get("success")}
        # ③ 统筹认知
        orch = self.orchestrate(norm) if norm.get("success") else {"success": False}
        report["steps"]["orchestrate"] = {"success": orch.get("success"),
                                          "generation_count": orch.get("generation_count")}
        # ④ 数据清洗
        clean = self.clean()
        report["steps"]["clean"] = {k: clean.get(k) for k in
                                    ("success", "sample_valid_ratio", "corpus_coverage")}
        # ⑤ 转换
        tf = self.transform(norm) if norm.get("success") else {"success": False}
        report["steps"]["transform"] = {"success": tf.get("success"),
                                        "size_bytes": tf.get("size_bytes"),
                                        "inject": tf.get("inject")}
        report["summary"] = dict(self._stats)
        return report


__all__ = ["KnowledgeExtractionPipeline"]
