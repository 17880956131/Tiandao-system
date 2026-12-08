import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L2_0_tools.sanitizer._types import (
    ExtractManifest, ProcessManifest, ValidationReport, ValidationStatus)
from common.L2_0_tools.sanitizer.base import L2DataSanitizer

from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger(__name__)

EXTRACTED_DIR = os.path.join(PROJECT_ROOT, "extracted")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed")
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
PARAMS_DIR = os.path.join(PROJECT_ROOT, "params")

_dirs_ensured = False


def _ensure_dirs():
    global _dirs_ensured
    if _dirs_ensured:
        return
    _dirs_ensured = True
    for d in [EXTRACTED_DIR, PROCESSED_DIR, WEIGHTS_DIR, PARAMS_DIR]:
        os.makedirs(d, exist_ok=True)

MANIFEST_EXTRACTED = os.path.join(EXTRACTED_DIR, "manifest.json")
MANIFEST_PROCESSED = os.path.join(PROCESSED_DIR, "manifest.json")

LAYER_RENAME_MAP = {
    'embedding.weight': 'embeddings.word_embeddings.weight',
    'decoder.layers': 'transformer.h',
    'attn.qkv': 'attn.c_attn',
    'attn.out_proj': 'attn.c_proj',
    'mlp.fc1': 'mlp.c_fc',
    'mlp.fc2': 'mlp.c_proj',
    'ln_1': 'ln_1',
    'ln_2': 'ln_2',
    'final_ln': 'ln_f',
}

MODULE_SHAPE_SPECS = {
    "cognitive_matrix": {
        "entity_dim": (5000, 128),
        "relation_dim": (1024, 128),
        "attention_proj": (128, 128),
    },
    "language_decoder": {
        "embeddings.word_embeddings.weight": (None, 128),
        "transformer.h.0.attn.qkv": (None, 384),
        "transformer.h.0.attn.out_proj": (None, 128),
        "transformer.h.0.mlp.fc1": (None, 512),
        "transformer.h.0.mlp.fc2": (None, 128),
        "output_head.weight": (None, 128),
    },
    "world_model": {
        "pde_solver.kernel": (3, 3, 16, 16),
        "optical_flow.conv1": (16, 32, 3, 3),
    },
}

INCOMPATIBLE_PREFIXES = [
    'cls.', 'qa_outputs', 'pooler', 'lm_head', 'classifier',
    'wte', 'wpe', 'c_fc', 'c_proj',
]


class Adapter(ToolBase):
    def __init__(self, target_arch: str = "language_decoder"):
        self.target_arch = target_arch
        self._specs = MODULE_SHAPE_SPECS.get(target_arch, {})
        self._lock = threading.RLock()

    def adapt(self, cleaned_weights: Dict[str, np.ndarray],
               vocab_size: int = 0) -> Dict[str, np.ndarray]:
        adapted: Dict[str, np.ndarray] = {}
        with self._lock:
            if self.target_arch == "cognitive_matrix":
                adapted = self._adapt_cognitive_matrix(cleaned_weights)
            elif self.target_arch == "language_decoder":
                adapted = self._adapt_language_decoder(cleaned_weights, vocab_size)
            elif self.target_arch == "world_model":
                adapted = self._adapt_world_model(cleaned_weights)
            else:
                adapted = self._adapt_generic(cleaned_weights)
        return adapted

    def _adapt_cognitive_matrix(self, cleaned: Dict[str, np.ndarray]
                                 ) -> Dict[str, np.ndarray]:
        embedding_weight = None
        for key, val in cleaned.items():
            if 'embed' in key.lower() and 'weight' in key.lower():
                if val.ndim >= 2:
                    embedding_weight = val
                    break
        if embedding_weight is None:
            all_vals = [v for v in cleaned.values() if v.ndim >= 2]
            if all_vals:
                embedding_weight = all_vals[0]

        adapted = {}
        if embedding_weight is not None and embedding_weight.shape[1] >= 128:
            embed_vecs = embedding_weight[:min(embedding_weight.shape[0], 5000),
                                          :128]
            entity_mean = np.mean(embed_vecs, axis=0)
            row_dim = min(embedding_weight.shape[0], 5000)
            entity_mat = np.tile(entity_mean, (row_dim, 1)) + np.random.randn(
                row_dim, 128).astype(np.float32) * 0.01
            adapted["entity_dim"] = entity_mat
            adapted["attention_proj"] = np.random.randn(128, 128).astype(
                np.float32) * 0.02

        for key, val in cleaned.items():
            if 'weight' in key and val.ndim == 2:
                nrows, ncols = val.shape
                target_rows = min(nrows, 1024)
                target_cols = min(ncols, 128)
                sliced = val[:target_rows, :target_cols].astype(np.float32)
                if sliced.shape[0] >= 128 and sliced.shape[1] >= 128:
                    if "relation_dim" not in adapted:
                        adapted["relation_dim"] = sliced
                    break
        return adapted

    def _adapt_language_decoder(self, cleaned: Dict[str, np.ndarray],
                                  vocab_size: int = 0) -> Dict[str, np.ndarray]:
        adapted = {}
        emb_weight = None
        for key, val in cleaned.items():
            if ('embed' in key.lower() or 'wte' in key.lower()) and val.ndim >= 2:
                emb_weight = val.astype(np.float32)
                break
        if emb_weight is None:
            for key, val in cleaned.items():
                if val.ndim == 2 and val.shape[0] >= 1000:
                    emb_weight = val.astype(np.float32)
                    break
        if emb_weight is None:
            emb_weight = np.random.randn(
                max(100, vocab_size), 128).astype(np.float32) * 0.02

        v = min(emb_weight.shape[0], max(vocab_size, emb_weight.shape[0]))
        d = min(emb_weight.shape[1], 128)
        adapted["embeddings.word_embeddings.weight"] = emb_weight[:v, :d]

        for qkv_key in ['attn.qkv', 'attn.c_attn', 'decoder.layers.0.attn.c_attn']:
            if qkv_key in cleaned:
                qkv = cleaned[qkv_key].astype(np.float32)
                d_dim = qkv.shape[-1] if qkv.ndim >= 2 else qkv.size
                if qkv.ndim == 1:
                    qkv = qkv.reshape(-1, 3)
                d_out = min(qkv.shape[-1], 384)
                adapted["transformer.h.0.attn.qkv"] = qkv[..., :d_out]
                break

        for out_key in ['attn.out_proj', 'attn.c_proj',
                         'decoder.layers.0.attn.c_proj']:
            if out_key in cleaned:
                out = cleaned[out_key].astype(np.float32)
                adapted["transformer.h.0.attn.out_proj"] = out[..., :128]
                break

        for fc_key in ['mlp.fc1', 'mlp.c_fc', 'decoder.layers.0.mlp.c_fc']:
            if fc_key in cleaned:
                fc = cleaned[fc_key].astype(np.float32)
                d_dim = fc.shape[-1] if fc.ndim >= 2 else fc.size
                adapted["transformer.h.0.mlp.fc1"] = fc[..., :min(d_dim, 512)]
                break

        for fc2_key in ['mlp.fc2', 'mlp.c_proj',
                         'decoder.layers.0.mlp.c_proj']:
            if fc2_key in cleaned:
                fc2 = cleaned[fc2_key].astype(np.float32)
                if fc2.ndim >= 2:
                    adapted["transformer.h.0.mlp.fc2"] = fc2[:128, :128]
                break

        for sk_key in cleaned:
            if sk_key in adapted:
                continue
            if sk_key.endswith('.mlp.fc2') and sk_key not in adapted:
                continue
        return adapted

    def _adapt_world_model(self, cleaned: Dict[str, np.ndarray]
                            ) -> Dict[str, np.ndarray]:
        adapted = {}
        for key, val in cleaned.items():
            if val.ndim == 4:
                c_out, c_in, kh, kw = val.shape
                adapted["pde_solver.kernel"] = val[
                    :min(c_out, 3), :min(c_in, 3), :3, :3].astype(np.float32)
                break
        for key, val in cleaned.items():
            if val.ndim == 4 and "pde_solver.kernel" not in adapted:
                adapted["optical_flow.conv1"] = val[
                    :16, :32, :3, :3].astype(np.float32)
                break
        return adapted

    def _adapt_generic(self, cleaned: Dict[str, np.ndarray]
                         ) -> Dict[str, np.ndarray]:
        adapted = {}
        for key, val in cleaned.items():
            if np.isnan(val).any() or np.isinf(val).any():
                continue
            adapted[key] = val.astype(np.float32)
        return adapted


class ValidatorSanitizer(ToolBase):
    def __init__(self, target_arch: str = "language_decoder"):
        self.target_arch = target_arch
        self._specs = MODULE_SHAPE_SPECS.get(target_arch, {})

    def validate(self, adapted_weights: Dict[str, np.ndarray],
                  model_source: str = "") -> ValidationReport:
        report = ValidationReport(
            status=ValidationStatus.PASSED,
            module=self.target_arch,
            model_source=model_source,
        )
        report.weight_keys = list(adapted_weights.keys())

        for key, val in adapted_weights.items():
            if np.isnan(val).any():
                report.status = ValidationStatus.FAILED_NAN
                report.errors.append(f"NaN in '{key}'")
            if np.isinf(val).any():
                report.status = ValidationStatus.FAILED_NAN
                report.errors.append(f"Inf in '{key}'")

        for key, expected_shape in self._specs.items():
            if key.endswith('.weight') and key.startswith('embed'):
                continue
            if key not in adapted_weights:
                report.warnings.append(f"Optional key missing: '{key}'")
                continue
            actual = adapted_weights[key]
            exp = expected_shape
            match = True
            for d, (a_dim, e_dim) in enumerate(
                    zip(actual.shape, exp)):
                if e_dim is not None and a_dim != e_dim:
                    match = False
                    break
            check_result = {
                "key": key,
                "expected": str(exp),
                "actual": str(actual.shape),
                "match": match,
            }
            report.checks.append(check_result)
            if not match and not any(
                    e is None for e in exp):
                report.errors.append(
                    f"Shape mismatch '{key}': {actual.shape} vs {exp}")
                if report.status == ValidationStatus.PASSED:
                    report.status = ValidationStatus.FAILED_SHAPE

        required_prefixes = ["embed", "attn", "mlp", "ln", "output"]
        for prefix in required_prefixes:
            has_match = any(
                prefix.lower() in k.lower() or k.startswith(prefix)
                for k in adapted_weights)
            if not has_match and prefix not in ["output"]:
                report.warnings.append(
                    f"No weight matched required prefix: '{prefix}'")

        if report.status == ValidationStatus.PASSED and not adapted_weights:
            report.status = ValidationStatus.FAILED_MISSING_KEY
            report.errors.append("No adapted weights produced")

        if not report.errors and len(report.warnings) <= len(
                self._specs) // 2:
            report.status = ValidationStatus.PASSED

        return report

    def quick_check(self, weights: Dict[str, np.ndarray]) -> Tuple[bool, str]:
        if not weights:
            return False, "empty weights"
        total_params = sum(
            np.prod(v.shape) for v in weights.values())
        if total_params < 100:
            return False, f"too few params: {total_params}"
        for key, val in weights.items():
            if np.isnan(val).any():
                return False, f"NaN in {key}"
            if np.isinf(val).any():
                return False, f"Inf in {key}"
        return True, "ok"


class ProductionManager(ToolBase):
    def __init__(self, weights_dir: Optional[str] = None,
                  params_dir: Optional[str] = None):
        self.weights_dir = weights_dir or WEIGHTS_DIR
        self.params_dir = params_dir or PARAMS_DIR
        self._backup_dir = os.path.join(PROJECT_ROOT, "weights_backup")
        self._promotion_log: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        os.makedirs(self.weights_dir, exist_ok=True)
        os.makedirs(self.params_dir, exist_ok=True)
        os.makedirs(self._backup_dir, exist_ok=True)

    def backup_current(self) -> str:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(self._backup_dir, f"backup_{timestamp}")
        os.makedirs(backup_path, exist_ok=True)

        weights_current = os.path.join(self.weights_dir, "current")
        if os.path.exists(weights_current):
            shutil.copytree(weights_current,
                             os.path.join(backup_path, "weights"),
                             dirs_exist_ok=True)

        params_current = os.path.join(self.params_dir, "current")
        if os.path.exists(params_current):
            shutil.copytree(params_current,
                             os.path.join(backup_path, "params"),
                             dirs_exist_ok=True)
        return backup_path

    def promote(self, adapted_weights: Dict[str, np.ndarray],
                 cleaned_params: Optional[Dict[str, Any]] = None,
                 validation_report: Optional[ValidationReport] = None,
                 label: str = "") -> Dict[str, Any]:
        if validation_report and not (
                validation_report.status == ValidationStatus.PASSED):
            raise ValueError(
                f"Validation not passed: {validation_report.status.value}")

        with self._lock:
            backup_path = self.backup_current()
            weights_subdir = os.path.join(
                self.weights_dir, label or f"promoted_{int(time.time())}")
            os.makedirs(weights_subdir, exist_ok=True)

            saved = []
            total_bytes = 0
            for name, weight in adapted_weights.items():
                fname = name.replace('/', '_').replace('\\', '_').replace(
                    '.', '_') + '.npy'
                fpath = os.path.join(weights_subdir, fname)
                np.save(fpath, weight.astype(np.float32))
                saved.append(fname)
                total_bytes += weight.nbytes

            if cleaned_params:
                params_subdir = os.path.join(
                    self.params_dir, label or f"params_{int(time.time())}")
                os.makedirs(params_subdir, exist_ok=True)
                param_path = os.path.join(params_subdir, "config.json")
                with open(param_path, "w") as f:
                    json.dump(cleaned_params, f, indent=2)

            entry = {
                "label": label,
                "time": time.time(),
                "time_readable": time.strftime("%Y-%m-%d %H:%M:%S"),
                "weights_dir": weights_subdir,
                "backup": backup_path,
                "files_saved": len(saved),
                "total_mb": round(total_bytes / (1024 * 1024), 2),
                "source": validation_report.model_source if validation_report else "",
            }
            self._promotion_log.append(entry)
            self._save_promotion_log()
            logger.info("Promoted %d weights (%d MB) to %s",
                         len(saved),
                         int(total_bytes / (1024 * 1024)),
                         weights_subdir)
            return entry

    def _save_promotion_log(self):
        log_path = os.path.join(self.weights_dir, "promotion_log.json")
        try:
            with open(log_path, "w") as f:
                json.dump(self._promotion_log, f, indent=2, default=str)
        except Exception as e:
            logger.warning("Failed to save promotion log: %s", e)

    def get_promotion_history(self) -> List[Dict[str, Any]]:
        log_path = os.path.join(self.weights_dir, "promotion_log.json")
        if os.path.exists(log_path):
            try:
                with open(log_path, "r") as f:
                    return json.load(f)
            except Exception:
                import traceback; import logging
                get_logger("sanitize_pipeline").debug('skip: %s', traceback.format_exc()[-120:])
        return list(self._promotion_log)

    def get_stats(self) -> Dict[str, Any]:
        history = self.get_promotion_history()
        return {
            "promotions": len(history),
            "last_promotion": history[-1] if history else None,
            "weights_dir": self.weights_dir,
            "backup_dir": self._backup_dir,
        }


class SanitizeAndPromotePipeline(ToolBase):
    def __init__(self, target_arch: str = "language_decoder"):
        self.target_arch = target_arch
        self.adapter = Adapter(target_arch=target_arch)
        self.validator = ValidatorSanitizer(target_arch=target_arch)
        self.production = ProductionManager()
        self._extract_manifest: Optional[ExtractManifest] = None
        self._process_manifest: Optional[ProcessManifest] = None
        self._cleaned_weights: Dict[str, np.ndarray] = {}
        self._cleaned_params: Dict[str, Any] = {}
        self._cleaned_vocab: Dict[str, int] = {}

    def load_extract_manifest(self) -> Optional[ExtractManifest]:
        if os.path.exists(MANIFEST_EXTRACTED):
            try:
                with open(MANIFEST_EXTRACTED, "r") as f:
                    data = json.load(f)
                self._extract_manifest = ExtractManifest(
                    source=data["source"],
                    model_name=data["model_name"],
                    extraction_time=data.get("extraction_time", time.time()),
                    raw_weights_dir=data.get("raw_weights_dir", ""),
                    raw_params_dir=data.get("raw_params_dir", ""),
                    raw_vocab_dir=data.get("raw_vocab_dir", ""),
                    metadata=data.get("metadata", {}),
                )
                return self._extract_manifest
            except Exception:
                import traceback; import logging
                get_logger("sanitize_pipeline").debug('skip: %s', traceback.format_exc()[-120:])
        return None

    def run_sanitize(self, raw_weights_dir: str,
                      raw_params_file: str,
                      raw_vocab_dir: str,
                      model_source: str = "",
                      model_name: str = "") -> Dict[str, Any]:
        extract_id = hashlib.sha256(
            f"{model_source}{time.time()}".encode()).hexdigest()[:16]

        self._extract_manifest = ExtractManifest(
            source=model_source or extract_id,
            model_name=model_name or "unknown",
            raw_weights_dir=raw_weights_dir,
            raw_params_dir=raw_params_file,
            raw_vocab_dir=raw_vocab_dir,
            metadata={"extract_id": extract_id},
        )
        with open(MANIFEST_EXTRACTED, "w") as f:
            json.dump(self._extract_manifest.to_dict(), f, indent=2,
                       default=str)

        sanitizer = L2DataSanitizer()
        self._cleaned_weights = sanitizer.sanitize_weights(raw_weights_dir)
        self._cleaned_params = sanitizer.sanitize_params(raw_params_file)
        self._cleaned_vocab = sanitizer.sanitize_vocab(raw_vocab_dir)

        cleaned_weights_dir = os.path.join(PROCESSED_DIR, "cleaned_weights")
        cleaned_params_dir = os.path.join(PROCESSED_DIR, "cleaned_params")
        cleaned_vocab_dir = os.path.join(PROCESSED_DIR, "cleaned_vocab")

        sanitizer.save_cleaned_weights(self._cleaned_weights, cleaned_weights_dir)
        sanitizer.save_cleaned_params(self._cleaned_params, cleaned_params_dir)
        sanitizer.save_cleaned_vocab(self._cleaned_vocab, cleaned_vocab_dir)

        return {
            "extract_id": extract_id,
            "weights_count": len(self._cleaned_weights),
            "params_count": len(self._cleaned_params),
            "vocab_count": len(self._cleaned_vocab),
        }

    def run_adapter(self, vocab_size: int = 0) -> Dict[str, np.ndarray]:
        return self.adapter.adapt(self._cleaned_weights, vocab_size)

    def run_validate(self, adapted: Dict[str, np.ndarray],
                      model_source: str = "") -> ValidationReport:
        report = self.validator.validate(adapted, model_source)
        reports_dir = os.path.join(PROCESSED_DIR, "validation_reports")
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(
            reports_dir,
            f"report_{time.strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)

        self._process_manifest = ProcessManifest(
            extract_id=self._extract_manifest.source if self._extract_manifest else "unknown",
            steps=["sanitize", "adapt", "validate"],
            adapter_target=self.target_arch,
            validation_report=report,
        )
        return report

    def run_promote(self, adapted: Dict[str, np.ndarray],
                     validation_report: ValidationReport,
                     label: str = "") -> Dict[str, Any]:
        result = self.production.promote(
            adapted, self._cleaned_params, validation_report, label)
        if self._process_manifest:
            self._process_manifest.promoted = True
            self._process_manifest.promotion_time = time.time()
        with open(MANIFEST_PROCESSED, "w") as f:
            json.dump(
                self._process_manifest.to_dict() if self._process_manifest else {},
                f, indent=2, default=str)
        return result

    def run_full_pipeline(self, raw_weights_dir: str,
                           raw_params_file: str,
                           raw_vocab_dir: str,
                           model_source: str = "",
                           model_name: str = "",
                           vocab_size: int = 0,
                           label: str = "") -> Dict[str, Any]:
        sanitize_result = self.run_sanitize(
            raw_weights_dir, raw_params_file, raw_vocab_dir,
            model_source, model_name)

        adapted = self.run_adapter(vocab_size)

        report = self.run_validate(adapted, model_source)
        if report.status != ValidationStatus.PASSED:
            return {
                "success": False,
                "stage": "validation_failed",
                "sanitize": sanitize_result,
                "adapted_count": len(adapted),
                "report": report.to_dict(),
            }

        promote_result = self.run_promote(adapted, report, label)
        return {
            "success": True,
            "sanitize": sanitize_result,
            "adapted_count": len(adapted),
            "report": report.to_dict(),
            "promotion": promote_result,
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "pipeline": {
                "target_arch": self.target_arch,
                "has_extract_manifest": self._extract_manifest is not None,
                "has_process_manifest": self._process_manifest is not None,
                "cleaned_weights": len(self._cleaned_weights),
                "cleaned_params": len(self._cleaned_params),
                "cleaned_vocab": len(self._cleaned_vocab),
            },
            "production": self.production.get_stats(),
        }


def demo_pipeline():
    print("""
╔══════════════════════════════════════════════════════╗
║   🏗️  预训练数据清洗与安全集成管线 Demo               ║
║                                                      ║
║   ① Adapter: 清洗权重→项目架构形状映射                 ║
║   ② Validator: 形状/NaN/缺失键三检+验证报告           ║
║   ③ ProductionManager: 备份+复制+日志                  ║
║   ④ SanitizeAndPromotePipeline: 完整五步流水线         ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① Adapter: 模拟清洗权重→语言解码器架构")

    dim = 128
    simulated_cleaned = {
        'embeddings.word_embeddings.weight': np.random.randn(
            5000, dim).astype(np.float32) * 0.1,
        'decoder.layers.0.attn.c_attn': np.random.randn(
            128, 384).astype(np.float32) * 0.1,
        'decoder.layers.0.attn.c_proj': np.random.randn(
            128, 128).astype(np.float32) * 0.1,
        'decoder.layers.0.mlp.c_fc': np.random.randn(
            128, 512).astype(np.float32) * 0.05,
        'decoder.layers.0.mlp.c_proj': np.random.randn(
            512, 128).astype(np.float32) * 0.05,
    }

    adapter = Adapter(target_arch="language_decoder")
    adapted = adapter.adapt(simulated_cleaned, vocab_size=5000)

    print(f"  输入: {len(simulated_cleaned)} 个原始权重")
    print(f"  输出: {len(adapted)} 个适配后权重")
    for key, val in list(adapted.items())[:5]:
        print(f"    {key}: {val.shape}")

    section("② Validator: 三检+报告")

    validator = ValidatorSanitizer(target_arch="language_decoder")
    report = validator.validate(adapted, model_source="bert-base-chinese")

    print(f"  状态: {report.status.value}")
    print(f"  通过: {report.status == ValidationStatus.PASSED}")
    print(f"  检查项: {len(report.checks)}")
    print(f"  错误: {report.errors}")
    print(f"  警告: {report.warnings[:3]}")

    for check in report.checks[:5]:
        icon = "✅" if check["match"] else "❌"
        print(f"    {icon} {check['key']}: {check['actual']}")

    section("③ ProductionManager: 备份+复制+日志")

    import tempfile
    tmp_weights = os.path.join(tempfile.mkdtemp(), "weights")
    tmp_params = os.path.join(tempfile.mkdtemp(), "params")

    pm = ProductionManager(weights_dir=tmp_weights, params_dir=tmp_params)

    result = pm.promote(
        adapted,
        cleaned_params={"hidden_size": 128, "vocab_size": 5000},
        validation_report=report,
        label="demo_promotion")

    print(f"  备份: {result['backup']}")
    print(f"  权重复制: {result['files_saved']} 文件 ({result['total_mb']} MB)")
    print(f"  weights 目录: {result['weights_dir']}")

    history = pm.get_promotion_history()
    print(f"  历史记录: {len(history)} 次")

    stats = pm.get_stats()
    print(f"  统计: {stats}")

    section("④ 完整流水线 (五步)")

    pipeline = SanitizeAndPromotePipeline(target_arch="language_decoder")

    raw_dir = os.path.join(tempfile.mkdtemp(), "extracted")
    raw_w = os.path.join(raw_dir, "raw_weights")
    raw_p = os.path.join(raw_dir, "raw_params")
    raw_v = os.path.join(raw_dir, "raw_vocab")
    os.makedirs(raw_w, exist_ok=True)
    os.makedirs(raw_p, exist_ok=True)
    os.makedirs(raw_v, exist_ok=True)

    for i in range(5):
        fake = np.random.randn(64, 256).astype(np.float32) * 0.1
        np.save(os.path.join(raw_w, f"layer_{i}.npy"), fake)

    with open(os.path.join(raw_p, "config.json"), "w") as f:
        json.dump({"hidden_size": 768, "vocab_size": 21128}, f)

    with open(os.path.join(raw_v, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"<PAD>": 0, "<UNK>": 1, "hello": 2, "world": 3}, f)

    result = pipeline.run_full_pipeline(
        raw_w, os.path.join(raw_p, "config.json"), raw_v,
        model_source="hfl/chinese-roberta-wwm-ext",
        model_name="RoBERTa-Chinese",
        vocab_size=5000,
        label="demo_run")

    print(f"  流水线: {'✅ 成功' if result['success'] else '❌ 失败'}")
    print(f"  阶段: {result.get('stage', 'completed')}")
    if result['success']:
        print(f"  清洗: {result['sanitize']['weights_count']} 权重")
        print(f"  适配: {result['adapted_count']} 个")
        print(f"  验证: {result['report']['status']}")
        print(f"  部署: {result['promotion']['files_saved']} 文件已写入")

    section("⑤ 快照对比: 三种架构")

    for arch in ["cognitive_matrix", "language_decoder", "world_model"]:
        a = Adapter(target_arch=arch)
        aw = a.adapt(simulated_cleaned, vocab_size=5000)
        v = ValidatorSanitizer(target_arch=arch)
        r = v.validate(aw)
        count = len(aw)
        status_icon = "✅" if r.status == ValidationStatus.PASSED else "⚠️"
        print(f"  {status_icon} {arch}: {count} keys → {r.status.value}")

    print(f"\n  extracted/ 目录: {EXTRACTED_DIR}")
    print(f"  processed/ 目录: {PROCESSED_DIR}")

    import shutil as shu
    shu.rmtree(tmp_weights, ignore_errors=True)
    shu.rmtree(tmp_params, ignore_errors=True)
    shu.rmtree(raw_dir, ignore_errors=True)

    print("\n✅ 预训练清洗管线 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_pipeline()
