from __future__ import annotations
import json
import os
from typing import Any, Dict

import numpy as np

from common.L3_0_base.base.feature.extraction_base import BaseExtractor
import logging
_logger = logging.getLogger(__name__)


class HFExtractor(BaseExtractor):
    def extract_config(self) -> Dict[str, Any]:
        config_path = os.path.join(self.model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)
        return {}

    def extract_weights(self) -> Dict[str, np.ndarray]:
        weights: Dict[str, np.ndarray] = {}
        use_safe = any(f.endswith(".safetensors") for f in os.listdir(
            self.model_path)) if os.path.isdir(self.model_path) else False

        if use_safe:
            try:
                from safetensors.numpy import load_file as safe_load
                for fname in sorted(os.listdir(self.model_path)):
                    if fname.endswith(".safetensors"):
                        fp = os.path.join(self.model_path, fname)
                        tensors = safe_load(fp)
                        for key, val in tensors.items():
                            weights[key] = np.asarray(val, dtype=np.float32)
                if weights:
                    return weights
            except ImportError as e:
                _logger.debug("extract_weights 执行失败: %s", e)
        else:
            weight_files = [f for f in os.listdir(self.model_path)
                             if f.endswith(".bin") and "pytorch_model" in f]
            if os.path.isdir(self.model_path) and weight_files:
                try:
                    import torch
                    for wf in weight_files:
                        data = torch.load(os.path.join(
                            self.model_path, wf), map_location="cpu")
                        for key, val in data.items():
                            weights[key] = np.asarray(
                                val.detach().cpu().numpy(), dtype=np.float32)
                    if weights:
                        return weights
                except ImportError as e:
                    _logger.debug("extract_weights 执行失败: %s", e)
        return weights

    def extract_vocab(self) -> Dict[str, int]:
        vocab: Dict[str, int] = {}
        tokenizer_paths = [
            ("tokenizer.json", self._parse_tokenizer_json),
            ("vocab.txt", self._parse_vocab_txt),
            ("vocab.json", self._parse_vocab_json),
        ]
        for fname, parser in tokenizer_paths:
            fp = os.path.join(self.model_path, fname)
            if os.path.exists(fp):
                try:
                    return parser(fp)
                except Exception as e:
                    _logger.warning("extract_vocab 执行失败: %s", e)
                    continue
        return vocab

    def extract_tokenizer_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        tc_path = os.path.join(self.model_path, "tokenizer_config.json")
        if os.path.exists(tc_path):
            with open(tc_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg["model_max_length"] = data.get("model_max_length", None)
            cfg["bos_token"] = data.get("bos_token", None)
            cfg["eos_token"] = data.get("eos_token", None)
            cfg["unk_token"] = data.get("unk_token", None)
            cfg["pad_token"] = data.get("pad_token", None)
            cfg["sep_token"] = data.get("sep_token", None)
            cfg["cls_token"] = data.get("cls_token", None)
            cfg["mask_token"] = data.get("mask_token", None)
            cfg["tokenizer_class"] = data.get("tokenizer_class", None)
            cfg["lowercase"] = data.get("do_lower_case", None)

        st_path = os.path.join(self.model_path, "special_tokens_map.json")
        if os.path.exists(st_path):
            with open(st_path, "r", encoding="utf-8") as f:
                st_data = json.load(f)
            cfg["special_tokens"] = {}
            for key, val in st_data.items():
                if isinstance(val, dict):
                    cfg["special_tokens"][key] = val.get("content", str(val))
                elif isinstance(val, str):
                    cfg["special_tokens"][key] = val

        merges_path = os.path.join(self.model_path, "merges.txt")
        if os.path.exists(merges_path):
            with open(merges_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            cfg["bpe_merges"] = lines[:1000]
            cfg["bpe_merge_count"] = len(lines)

        return cfg

    def extract_generation_config(self) -> Dict[str, Any]:
        gen_path = os.path.join(self.model_path, "generation_config.json")
        if not os.path.exists(gen_path):
            return {}
        with open(gen_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "temperature": data.get("temperature"),
            "top_p": data.get("top_p"),
            "top_k": data.get("top_k"),
            "max_length": data.get("max_length"),
            "max_new_tokens": data.get("max_new_tokens"),
            "do_sample": data.get("do_sample"),
            "repetition_penalty": data.get("repetition_penalty"),
            "num_beams": data.get("num_beams"),
            "bos_token_id": data.get("bos_token_id"),
            "eos_token_id": data.get("eos_token_id"),
            "pad_token_id": data.get("pad_token_id"),
        }

    def extract_preprocessor_config(self) -> Dict[str, Any]:
        pp_path = os.path.join(self.model_path, "preprocessor_config.json")
        if not os.path.exists(pp_path):
            feature_extractor_dir = os.path.join(
                self.model_path, "preprocessor_config.json")
            if not os.path.exists(feature_extractor_dir):
                feature_extractor_dir = os.path.join(
                    self.model_path, "feature_extractor_config.json")
            if not os.path.exists(feature_extractor_dir):
                return {}
            pp_path = feature_extractor_dir

        with open(pp_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        result: Dict[str, Any] = {}
        if "size" in data or "image_size" in data:
            size = data.get("size") or data.get("image_size", {})
            if isinstance(size, dict):
                result["image_size"] = (
                    size.get("height") or size.get("shortest_edge"),
                    size.get("width") or size.get("shortest_edge"))
            elif isinstance(size, (list, tuple)):
                result["image_size"] = tuple(size)
            else:
                result["image_size"] = (size, size)
        elif "crop_size" in data:
            result["image_size"] = (
                data["crop_size"].get("height", 224),
                data["crop_size"].get("width", 224))

        if "image_mean" in data:
            result["image_mean"] = data["image_mean"]
        if "image_std" in data:
            result["image_std"] = data["image_std"]
        if "do_normalize" in data:
            result["do_normalize"] = data["do_normalize"]
        if "do_resize" in data:
            result["do_resize"] = data["do_resize"]
        if "do_center_crop" in data:
            result["do_center_crop"] = data["do_center_crop"]
        if "resample" in data:
            result["resample"] = data.get("resample")
        if "feature_extractor_type" in data:
            result["extractor_type"] = data["feature_extractor_type"]
        elif "feature_size" in data:
            result["feature_size"] = data["feature_size"]

        return result

    def extract_training_meta(self) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}

        ts_path = os.path.join(self.model_path, "trainer_state.json")
        if os.path.exists(ts_path):
            with open(ts_path, "r", encoding="utf-8") as f:
                ts_data = json.load(f)
            meta["training_steps"] = ts_data.get("global_step")
            if "log_history" in ts_data and ts_data["log_history"]:
                last_log = ts_data["log_history"][-1]
                meta["final_train_loss"] = last_log.get("loss")
                meta["final_eval_loss"] = last_log.get("eval_loss")
                metrics = {}
                for k, v in last_log.items():
                    if k.startswith("eval_") and k != "eval_loss":
                        metrics[k] = v
                if metrics:
                    meta["eval_metrics"] = metrics
            meta["best_metric"] = ts_data.get("best_metric")
            meta["best_model_checkpoint"] = ts_data.get(
                "best_model_checkpoint")

        ta_path = os.path.join(self.model_path, "training_args.bin")
        if os.path.exists(ta_path):
            try:
                import torch
                ta_data = torch.load(ta_path, map_location="cpu")
            except ImportError as e:
                _logger.debug("extract_training_meta 执行失败: %s", e)
                ta_data = {}
            meta["learning_rate"] = getattr(
                ta_data, "learning_rate", None) if not isinstance(ta_data, dict) else ta_data.get("learning_rate")
            meta["per_device_train_batch_size"] = (
                getattr(ta_data, "per_device_train_batch_size", None)
                if not isinstance(ta_data, dict)
                else ta_data.get("per_device_train_batch_size"))
            meta["num_train_epochs"] = (
                getattr(ta_data, "num_train_epochs", None)
                if not isinstance(ta_data, dict)
                else ta_data.get("num_train_epochs"))
            meta["warmup_steps"] = (
                getattr(ta_data, "warmup_steps", None)
                if not isinstance(ta_data, dict)
                else ta_data.get("warmup_steps"))

        return meta

    def extract_model_card(self) -> Dict[str, Any]:
        card: Dict[str, Any] = {}

        readme_path = os.path.join(self.model_path, "README.md")
        if os.path.exists(readme_path):
            try:
                with open(readme_path, "r", encoding="utf-8") as f:
                    card["readme_preview"] = f.read(4096)[:2000]
            except UnicodeDecodeError as e:
                _logger.warning("extract_model_card 执行失败: %s", e)
                card["readme_preview"] = "<binary readme>"

        license_path = os.path.join(self.model_path, "LICENSE")
        if not os.path.exists(license_path):
            license_path = os.path.join(self.model_path, "LICENSE.txt")
        if not os.path.exists(license_path):
            license_path = os.path.join(self.model_path, "LICENSE.md")
        if os.path.exists(license_path):
            try:
                with open(license_path, "r", encoding="utf-8") as f:
                    license_text = f.read(2048)[:1000]
                card["license_text_preview"] = license_text
                card["license_type"] = self._guess_license(license_text)
            except UnicodeDecodeError as e:
                _logger.warning("extract_model_card 执行失败: %s", e)
                card["license_type"] = "unknown"

        if "license_type" not in card:
            card["license_type"] = "unknown"

        return card

    def _guess_license(self, text: str) -> str:
        t = text.lower()
        if "apache" in t and "2.0" in t:
            return "Apache-2.0"
        if "mit license" in t:
            return "MIT"
        if "bsd" in t and "clause" in t:
            return "BSD-3-Clause"
        if "llama" in t and "community" in t:
            return "Llama Community"
        if "rail" in t and "v1.0" in t:
            return "RAIL v1.0"
        return "unknown"

    def _parse_tokenizer_json(self, path: str) -> Dict[str, int]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model_data = data.get("model", {})
        vocab_data = model_data.get("vocab", {})
        if not vocab_data:
            added = model_data.get("added_tokens", [])
            for entry in added:
                vocab_data[entry.get("content", "")] = entry.get("id", 0)
        result = {}
        for token, tid in vocab_data.items():
            if isinstance(tid, (int, float)):
                result[str(token)] = int(tid)
        return result

    def _parse_vocab_txt(self, path: str) -> Dict[str, int]:
        result = {}
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                token = line.strip()
                if token:
                    result[token] = i
        return result

    def _parse_vocab_json(self, path: str) -> Dict[str, int]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): int(v) for k, v in data.items()
                    if isinstance(v, (int, float))}
        elif isinstance(data, list):
            return {str(token): i for i, token in enumerate(data)}
        return {}


__all__ = ["HFExtractor"]
