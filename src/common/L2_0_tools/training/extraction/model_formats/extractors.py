from __future__ import annotations
import json
import os
from typing import Any, Dict

import numpy as np

from common.L3_0_base.base.feature.extraction_base import BaseExtractor


import logging
_logger = logging.getLogger(__name__)
class PyTorchExtractor(BaseExtractor):
    def extract_config(self) -> Dict[str, Any]:
        config_path = os.path.join(self.model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)
        return {}

    def extract_weights(self) -> Dict[str, np.ndarray]:
        weights: Dict[str, np.ndarray] = {}
        try:
            import torch
        except ImportError:
            return weights

        pth_files = [f for f in os.listdir(self.model_path)
                      if f.endswith((".pth", ".pt"))
                      and "optimizer" not in f.lower()
                      and "checkpoint" not in f.lower()]

        for pf in pth_files:
            full_path = os.path.join(self.model_path, pf)
            try:
                data = torch.load(full_path, map_location="cpu")
                if isinstance(data, dict):
                    if "state_dict" in data:
                        data = data["state_dict"]
                    if "model_state_dict" in data:
                        data = data["model_state_dict"]
                    for key, val in data.items():
                        if hasattr(val, "detach"):
                            weights[key] = np.asarray(
                                val.detach().cpu().numpy(), dtype=np.float32)
                        elif hasattr(val, "numpy"):
                            weights[key] = np.asarray(val, dtype=np.float32)
            except Exception:
                continue
        return weights

    def extract_vocab(self) -> Dict[str, int]:
        return {}


class LLaMAExtractor(BaseExtractor):
    def extract_config(self) -> Dict[str, Any]:
        params_path = os.path.join(self.model_path, "params.json")
        if os.path.exists(params_path):
            with open(params_path, "r") as f:
                return json.load(f)
        return {}

    def extract_weights(self) -> Dict[str, np.ndarray]:
        weights: Dict[str, np.ndarray] = {}
        try:
            import torch
        except ImportError:
            return weights

        pth_files = sorted([
            f for f in os.listdir(self.model_path)
            if f.endswith(".pth") and (
                "consolidated" in f or "pytorch_model" in f)
        ])

        for pf in pth_files:
            full_path = os.path.join(self.model_path, pf)
            try:
                data = torch.load(full_path, map_location="cpu")
                if isinstance(data, dict):
                    for key, val in data.items():
                        if hasattr(val, "detach"):
                            weights[key] = np.asarray(
                                val.detach().cpu().numpy(), dtype=np.float32)
            except Exception:
                continue
        return weights

    def extract_vocab(self) -> Dict[str, int]:
        vocab: Dict[str, int] = {}
        model_path = os.path.join(self.model_path, "tokenizer.model")
        if os.path.exists(model_path):
            try:
                import sentencepiece as spm
                sp = spm.SentencePieceProcessor()
                sp.Load(model_path)
                for i in range(sp.GetPieceSize()):
                    vocab[sp.IdToPiece(i)] = i
                return vocab
            except ImportError as e:
                _logger.debug("extract_vocab 操作失败: %s", e)

        vocab_json = os.path.join(self.model_path, "vocab.json")
        if os.path.exists(vocab_json):
            with open(vocab_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {str(k): int(v) for k, v in data.items()}
        return vocab

    def extract_tokenizer_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        model_path = os.path.join(self.model_path, "tokenizer.model")
        if os.path.exists(model_path):
            cfg["tokenizer_type"] = "sentencepiece"
            cfg["tokenizer_file"] = "tokenizer.model"
            try:
                fsize = os.path.getsize(model_path)
                cfg["tokenizer_model_size_mb"] = round(fsize / (1024 * 1024), 2)
            except OSError as e:
                _logger.debug("extract_tokenizer_config 操作失败: %s", e)

        config_path = os.path.join(self.model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg["model_max_length"] = data.get("max_position_embeddings")
            cfg["bos_token"] = data.get("bos_token_id")
            cfg["eos_token"] = data.get("eos_token_id")
            cfg["pad_token"] = data.get("pad_token_id")

        params_path = os.path.join(self.model_path, "params.json")
        if os.path.exists(params_path):
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            cfg["model_max_length"] = cfg.get(
                "model_max_length") or params.get("dim")
            cfg["vocab_size"] = params.get("vocab_size", -1)
            cfg["n_layers"] = params.get("n_layers")
            cfg["n_heads"] = params.get("n_heads")

        return cfg

    def extract_training_meta(self) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        params_path = os.path.join(self.model_path, "params.json")
        if os.path.exists(params_path):
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            meta["architecture"] = "llama"
            meta["dim"] = params.get("dim")
            meta["n_layers"] = params.get("n_layers")
            meta["n_heads"] = params.get("n_heads")
            meta["hidden_dim"] = params.get("hidden_dim")
            meta["norm_eps"] = params.get("norm_eps")

        return meta


class TFExtractor(BaseExtractor):
    def extract_config(self) -> Dict[str, Any]:
        config_path = os.path.join(self.model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)
        return {}

    def extract_weights(self) -> Dict[str, np.ndarray]:
        weights: Dict[str, np.ndarray] = {}
        if os.path.isdir(self.model_path):
            var_dir = os.path.join(self.model_path, "variables")
            if os.path.exists(var_dir):
                for root, _, files in os.walk(var_dir):
                    for fname in files:
                        if fname.endswith((".data-00000-of-00001", ".index")):
                            continue
                        try:
                            fp = os.path.join(root, fname)
                            if os.path.getsize(fp) < 10 * 1024 * 1024:
                                val = np.load(fp)
                                key = os.path.relpath(fp, var_dir).replace(
                                    os.sep, "/").replace(".npy", "")
                                weights[key] = np.asarray(val, dtype=np.float32)
                        except Exception:
                            continue
        return weights

    def extract_vocab(self) -> Dict[str, int]:
        return {}


class GGUFExtractor(BaseExtractor):
    def extract_config(self) -> Dict[str, Any]:
        return {}

    def extract_weights(self) -> Dict[str, np.ndarray]:
        return {}

    def extract_vocab(self) -> Dict[str, int]:
        return {}


__all__ = ["PyTorchExtractor", "LLaMAExtractor", "TFExtractor", "GGUFExtractor"]
