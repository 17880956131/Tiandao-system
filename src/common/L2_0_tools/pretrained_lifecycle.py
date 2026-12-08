# -*- coding: utf-8 -*-
"""预训练提取产物的生命周期管理 - 自动清理过期临时文件

from common.L2_0_tools.tools_core.tool_base import ToolBase
状态机:
  extracted → cleaned → adapted → integrated → (学习产生新权重) → expired

文件分类:
  extracted/  原始提取物 (raw_weights/raw_params/raw_vocab) → 集成后可清理
  processed/  中间清洗产物 (cleaned_weights/cleaned_params/cleaned_vocab) → 集成后可清理
  archive/    安全备份目录 (删除前移入, 保留30天后物理删除)
"""

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from common.L2_0_tools._types import LifecycleEntry, ModelStatus
from common.L2_0_tools.tools_core.tool_base import ToolBase

logger = get_logger("pretrained_lifecycle")


class ManifestManager(ToolBase):
    """manifest.json 管理器 - 追踪每个导入模型的完整生命周期"""

    def __init__(self, manifest_dir: str = ""):
        if not manifest_dir:
            manifest_dir = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))), "data", "extraction")
        self._dir = os.path.abspath(manifest_dir)
        os.makedirs(self._dir, exist_ok=True)
        self._manifest_path = os.path.join(self._dir, "manifest.json")
        self._lock = threading.RLock()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        try:
            if os.path.exists(self._manifest_path):
                with open(self._manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.debug("manifest.json 加载失败: %s", e)
        return {}

    def _save(self, data: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            with open(self._manifest_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    def get(self, model_id: str) -> Optional[LifecycleEntry]:
        data = self._load()
        raw = data.get(model_id)
        if raw is None:
            return None
        return self._dict_to_entry(model_id, raw)

    def _dict_to_entry(self, model_id: str, raw: Dict[str, Any]) -> LifecycleEntry:
        raw_status = raw.get("status", "extracted")
        if isinstance(raw_status, str):
            try:
                raw_status = ModelStatus(raw_status)
            except ValueError:
                raw_status = ModelStatus.EXTRACTED
        return LifecycleEntry(
            model_id=model_id,
            status=raw_status,
            imported_at=raw.get("imported_at", 0.0),
            cleaned_at=raw.get("cleaned_at"),
            adapted_at=raw.get("adapted_at"),
            integrated_at=raw.get("integrated_at"),
            expired_at=raw.get("expired_at"),
            last_access=raw.get("last_access", 0.0),
            new_weights_generated=raw.get("new_weights_generated", False),
            new_weights_count=raw.get("new_weights_count", 0),
            extracted_paths=raw.get("extracted_paths", {}),
            processed_paths=raw.get("processed_paths", {}),
            auxiliary_files=raw.get("auxiliary_files", {}),
            weight_manager_names=raw.get("weight_manager_names", []),
            weight_provenance_ids=raw.get("weight_provenance_ids", []),
            model_source=raw.get("model_source", ""),
            license_tier=raw.get("license_tier", ""),
            license_url=raw.get("license_url", ""),
            attribution=raw.get("attribution", ""),
            commercial_use_allowed=raw.get("commercial_use_allowed", False),
            derivative_works_allowed=raw.get("derivative_works_allowed", False),
            compliance_checked=raw.get("compliance_checked", False),
            compliance_approved=raw.get("compliance_approved", False),
            parent_model_id=raw.get("parent_model_id", ""),
            label=raw.get("label", ""),
            retry_count=raw.get("retry_count", 0),
            error_log=raw.get("error_log", []),
            extracted_summary=raw.get("extracted_summary", {}),
        )

    def _entry_to_dict(self, entry: LifecycleEntry) -> Dict[str, Any]:
        return {
            "status": entry.status.value,
            "imported_at": entry.imported_at,
            "cleaned_at": entry.cleaned_at,
            "adapted_at": entry.adapted_at,
            "integrated_at": entry.integrated_at,
            "expired_at": entry.expired_at,
            "last_access": entry.last_access,
            "new_weights_generated": entry.new_weights_generated,
            "new_weights_count": entry.new_weights_count,
            "extracted_paths": entry.extracted_paths,
            "processed_paths": entry.processed_paths,
            "auxiliary_files": entry.auxiliary_files,
            "weight_manager_names": entry.weight_manager_names,
            "weight_provenance_ids": entry.weight_provenance_ids,
            "model_source": entry.model_source,
            "license_tier": entry.license_tier,
            "license_url": entry.license_url,
            "attribution": entry.attribution,
            "commercial_use_allowed": entry.commercial_use_allowed,
            "derivative_works_allowed": entry.derivative_works_allowed,
            "compliance_checked": entry.compliance_checked,
            "compliance_approved": entry.compliance_approved,
            "parent_model_id": entry.parent_model_id,
            "label": entry.label,
            "retry_count": entry.retry_count,
            "error_log": entry.error_log,
            "extracted_summary": entry.extracted_summary,
        }

    def register(self, model_id: str, model_source: str = "",
                 license_tier: str = "", label: str = "",
                 extracted_paths: Optional[Dict[str, str]] = None,
                 auxiliary_files: Optional[Dict[str, List[str]]] = None,
                 extracted_summary: Optional[Dict[str, Any]] = None) -> LifecycleEntry:
        with self._lock:
            data = self._load()
            now = time.time()
            existing = data.get(model_id, {})
            entry_dict = {
                "status": ModelStatus.EXTRACTED.value,
                "imported_at": existing.get("imported_at", now),
                "cleaned_at": existing.get("cleaned_at"),
                "adapted_at": existing.get("adapted_at"),
                "integrated_at": existing.get("integrated_at"),
                "expired_at": existing.get("expired_at"),
                "last_access": now,
                "new_weights_generated": existing.get("new_weights_generated", False),
                "new_weights_count": existing.get("new_weights_count", 0),
                "extracted_paths": extracted_paths or existing.get("extracted_paths", {}),
                "processed_paths": existing.get("processed_paths", {}),
                "auxiliary_files": auxiliary_files or existing.get("auxiliary_files", {}),
                "weight_manager_names": existing.get("weight_manager_names", []),
                "model_source": model_source or existing.get("model_source", ""),
                "license_tier": license_tier or existing.get("license_tier", ""),
                "label": label or existing.get("label", ""),
                "retry_count": existing.get("retry_count", 0),
                "error_log": existing.get("error_log", []),
                "extracted_summary": extracted_summary or existing.get("extracted_summary", {}),
            }
            data[model_id] = entry_dict
            self._save(data)
            return self._dict_to_entry(model_id, entry_dict)

    def update_status(self, model_id: str, status: ModelStatus,
                      extra: Optional[Dict[str, Any]] = None) -> Optional[LifecycleEntry]:
        with self._lock:
            data = self._load()
            if model_id not in data:
                return None
            now = time.time()
            entry = data[model_id]
            entry["status"] = status.value
            entry["last_access"] = now
            if status == ModelStatus.CLEANED:
                entry["cleaned_at"] = now
            elif status == ModelStatus.ADAPTED:
                entry["adapted_at"] = now
            elif status == ModelStatus.INTEGRATED:
                entry["integrated_at"] = now
            elif status == ModelStatus.EXPIRED:
                entry["expired_at"] = now
            if extra:
                entry.update(extra)
            self._save(data)
            return self._dict_to_entry(model_id, entry)

    def mark_new_weights(self, model_id: str, weight_count: int = 1,
                         weight_names: Optional[List[str]] = None) -> Optional[LifecycleEntry]:
        with self._lock:
            data = self._load()
            if model_id not in data:
                return None
            entry = data[model_id]
            entry["new_weights_generated"] = True
            entry["new_weights_count"] = entry.get("new_weights_count", 0) + weight_count
            entry["last_access"] = time.time()
            if weight_names:
                existing = entry.get("weight_manager_names", [])
                existing.extend(weight_names)
                entry["weight_manager_names"] = existing
            self._save(data)
            return self._dict_to_entry(model_id, entry)

    def record_error(self, model_id: str, error: str) -> None:
        with self._lock:
            data = self._load()
            if model_id not in data:
                return
            entry = data[model_id]
            entry["retry_count"] = entry.get("retry_count", 0) + 1
            errors = entry.get("error_log", [])
            errors.append(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {error}")
            entry["error_log"] = errors[-50:]
            entry["last_access"] = time.time()
            self._save(data)

    def list_by_status(self, status: Optional[ModelStatus] = None) -> List[LifecycleEntry]:
        data = self._load()
        entries = []
        for mid, raw in data.items():
            entry = self._dict_to_entry(mid, raw)
            if status is None or entry.status == status:
                entries.append(entry)
        return entries

    def list_expired_candidates(self, retention_days: int = 7) -> List[LifecycleEntry]:
        candidates = []
        for entry in self.list_by_status():
            if entry.can_clean(retention_days):
                candidates.append(entry)
        return candidates

    def remove(self, model_id: str) -> bool:
        with self._lock:
            data = self._load()
            if model_id in data:
                del data[model_id]
                self._save(data)
                return True
            return False

    def get_stats(self) -> Dict[str, Any]:
        data = self._load()
        status_counts: Dict[str, int] = {}
        for raw in data.values():
            s = raw.get("status", "unknown")
            status_counts[s] = status_counts.get(s, 0) + 1
        return {
            "total_models": len(data),
            "by_status": status_counts,
            "expired_candidates": len(self.list_expired_candidates()),
        }


class PretrainedCleaner(ToolBase):
    """预训练产物安全清理器 - 先归档后删除"""

    def __init__(self, manifest: Optional[ManifestManager] = None,
                 archive_dir: str = "", retention_days: int = 7):
        self.manifest = manifest or ManifestManager()
        if not archive_dir:
            archive_dir = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))), "data", "extraction", "archive")
        self.archive_dir = os.path.abspath(archive_dir)
        os.makedirs(self.archive_dir, exist_ok=True)
        self.retention_days = retention_days
        self._lock = threading.RLock()
        self._delete_log: List[Dict[str, Any]] = []
        self._delete_log_path = os.path.join(
            os.path.dirname(self.archive_dir), "deletion_log.json")

    def safe_delete(self, path: str, model_id: str) -> bool:
        p = Path(path)
        if not p.exists():
            logger.debug("路径不存在，跳过: %s", path)
            return False
        try:
            archive_subdir = os.path.join(
                self.archive_dir, f"{model_id}_{int(time.time())}_{p.name}")
            os.makedirs(os.path.dirname(archive_subdir), exist_ok=True)
            shutil.move(str(p), archive_subdir)
            self._log_deletion(model_id, str(p), archive_subdir, "archived")
            logger.info("已归档: %s → %s", path, archive_subdir)
            return True
        except Exception as e:
            logger.error("归档失败 %s: %s", path, e)
            return False

    def safe_delete_permanently(self, path: str) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        try:
            if p.is_dir():
                shutil.rmtree(str(p))
            else:
                p.unlink()
            return True
        except Exception as e:
            logger.error("永久删除失败 %s: %s", path, e)
            return False

    def cleanup_model(self, model_id: str, force: bool = False) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "model_id": model_id, "cleaned": False,
            "extracted_deleted": False, "processed_deleted": False,
            "archive_paths": [],
        }

        with self._lock:
            entry = self.manifest.get(model_id)
            if entry is None:
                result["error"] = f"模型 {model_id} 未在 manifest 中注册"
                return result

            if entry.status == ModelStatus.EXPIRED:
                result["cleaned"] = True
                result["note"] = "模型已过期，无需重复清理"
                return result

            if not force and not entry.can_clean(self.retention_days):
                result["error"] = (
                    f"模型 {model_id} 不满足清理条件: "
                    f"status={entry.status.value}, "
                    f"new_weights={entry.new_weights_generated}, "
                    f"days_since_integrated={entry.days_since_integrated():.1f}"
                )
                return result

            for key_name, path in entry.extracted_paths.items():
                if path and os.path.exists(path):
                    if self.safe_delete(path, model_id):
                        result["archive_paths"].append(path)

            for key_name, path in entry.processed_paths.items():
                if path and os.path.exists(path):
                    if self.safe_delete(path, model_id):
                        result["archive_paths"].append(path)

            extracted_dir = os.path.join(
                os.path.dirname(self.manifest._manifest_path),
                f"extract_{model_id}")
            if os.path.exists(extracted_dir):
                if self.safe_delete(extracted_dir, model_id):
                    result["extracted_deleted"] = True
                    result["archive_paths"].append(extracted_dir)

            processed_base = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))), "data", "processed")
            processed_dir = os.path.join(processed_base, model_id)
            if os.path.exists(processed_dir):
                if self.safe_delete(processed_dir, model_id):
                    result["processed_deleted"] = True
                    result["archive_paths"].append(processed_dir)

            if result["archive_paths"]:
                self.manifest.update_status(model_id, ModelStatus.EXPIRED)
                result["cleaned"] = True
                logger.info("模型 %s 清理完成, 归档 %d 个路径",
                            model_id, len(result["archive_paths"]))

        return result

    def cleanup_all_expired(self) -> List[Dict[str, Any]]:
        results = []
        for entry in self.manifest.list_expired_candidates(self.retention_days):
            r = self.cleanup_model(entry.model_id)
            results.append(r)
        return results

    def cleanup_archive_older_than(self, archive_retention_days: int = 30) -> int:
        cutoff = time.time() - archive_retention_days * 86400
        deleted = 0
        if not os.path.exists(self.archive_dir):
            return 0
        for name in os.listdir(self.archive_dir):
            full_path = os.path.join(self.archive_dir, name)
            try:
                st = os.stat(full_path)
                if st.st_mtime < cutoff:
                    if self.safe_delete_permanently(full_path):
                        deleted += 1
            except OSError:
                continue
        if deleted > 0:
            logger.info("清理归档文件: %d 个超过 %d 天", deleted, archive_retention_days)
        return deleted

    def _log_deletion(self, model_id: str, original_path: str,
                      archive_path: str, action: str) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_id": model_id,
            "original_path": original_path,
            "archive_path": archive_path,
            "action": action,
        }
        self._delete_log.append(entry)
        try:
            with open(self._delete_log_path, "w", encoding="utf-8") as f:
                json.dump(self._delete_log[-500:], f, ensure_ascii=False, indent=2,
                          default=str)
        except IOError as e:
            logger.debug("_log_deletion 操作失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        archive_count = 0
        archive_size_mb = 0.0
        if os.path.exists(self.archive_dir):
            for name in os.listdir(self.archive_dir):
                archive_count += 1
                try:
                    fp = os.path.join(self.archive_dir, name)
                    if os.path.isdir(fp):
                        for root, _, files in os.walk(fp):
                            for f in files:
                                archive_size_mb += os.path.getsize(
                                    os.path.join(root, f)) / (1024 * 1024)
                    else:
                        archive_size_mb += os.path.getsize(fp) / (1024 * 1024)
                except OSError as e:
                    logger.debug("get_stats 操作失败: %s", e)
        return {
            "archive_count": archive_count,
            "archive_size_mb": round(archive_size_mb, 2),
            "retention_days": self.retention_days,
            "delete_log_entries": len(self._delete_log),
        }


class PretrainedLifecycleManager(ToolBase):
    """预训练产物生命周期管理器 - 统一入口

    用法:
        mgr = PretrainedLifecycleManager()
        mgr.register_extraction("bert-chinese", source="bert-base-chinese")

        # 清洗完成
        mgr.mark_cleaned("bert-chinese",
                          processed_paths={"weights": "processed/.../cleaned_weights"})

        # 适配完成
        mgr.mark_adapted("bert-chinese")

        # 集成完成
        mgr.mark_integrated("bert-chinese", weight_names=["imported_bert"])

        # 新权重产生（通过实时学习）
        mgr.mark_new_weights("bert-chinese", weight_count=3,
                             weight_names=["iter_v1", "iter_v2", "iter_v3"])

        # 自动检查并清理过期产物
        mgr.auto_cleanup()
    """

    def __init__(self, retention_days: int = 7,
                 archive_retention_days: int = 30):
        self.manifest = ManifestManager()
        self.cleaner = PretrainedCleaner(
            manifest=self.manifest, retention_days=retention_days)
        self._archive_retention_days = archive_retention_days
        self._lock = threading.RLock()
        self._on_cleanup_callbacks: List[Callable[[str, Dict[str, Any]], None]] = []

    def register_extraction(self, model_id: str, model_source: str = "",
                            license_tier: str = "", label: str = "",
                            extracted_paths: Optional[Dict[str, str]] = None,
                            auxiliary_files: Optional[Dict[str, List[str]]] = None,
                            extracted_summary: Optional[Dict[str, Any]] = None) -> LifecycleEntry:
        return self.manifest.register(
            model_id, model_source=model_source, license_tier=license_tier,
            label=label, extracted_paths=extracted_paths,
            auxiliary_files=auxiliary_files,
            extracted_summary=extracted_summary)

    def mark_cleaned(self, model_id: str,
                     processed_paths: Optional[Dict[str, str]] = None) -> Optional[LifecycleEntry]:
        extra = {}
        if processed_paths:
            extra["processed_paths"] = processed_paths
        return self.manifest.update_status(model_id, ModelStatus.CLEANED, extra)

    def mark_adapted(self, model_id: str) -> Optional[LifecycleEntry]:
        return self.manifest.update_status(model_id, ModelStatus.ADAPTED)

    def mark_integrated(self, model_id: str,
                        weight_names: Optional[List[str]] = None) -> Optional[LifecycleEntry]:
        extra = {}
        if weight_names:
            extra["weight_manager_names"] = weight_names
        return self.manifest.update_status(model_id, ModelStatus.INTEGRATED, extra)

    def mark_new_weights(self, model_id: str, weight_count: int = 1,
                         weight_names: Optional[List[str]] = None) -> Optional[LifecycleEntry]:
        entry = self.manifest.mark_new_weights(
            model_id, weight_count=weight_count, weight_names=weight_names)
        if entry is not None and entry.can_clean(self.cleaner.retention_days):
            result = self.cleaner.cleanup_model(model_id)
            for cb in self._on_cleanup_callbacks:
                try:
                    cb(model_id, result)
                except Exception:
                    import traceback; import logging
                    get_logger("pretrained_lifecycle").debug('skip: %s', traceback.format_exc()[-120:])
        return entry

    def record_error(self, model_id: str, error: str) -> None:
        self.manifest.record_error(model_id, error)

    def auto_cleanup(self) -> List[Dict[str, Any]]:
        results = self.cleaner.cleanup_all_expired()
        self.cleaner.cleanup_archive_older_than(self._archive_retention_days)
        return results

    def cleanup_model(self, model_id: str, force: bool = False) -> Dict[str, Any]:
        return self.cleaner.cleanup_model(model_id, force=force)

    def cleanup_all_expired(self) -> List[Dict[str, Any]]:
        return self.cleaner.cleanup_all_expired()

    def list_models(self, status: Optional[ModelStatus] = None) -> List[LifecycleEntry]:
        return self.manifest.list_by_status(status)

    def list_expired_candidates(self) -> List[LifecycleEntry]:
        return self.manifest.list_expired_candidates(self.cleaner.retention_days)

    def on_cleanup(self, callback: Callable[[str, Dict[str, Any]], None]) -> None:
        self._on_cleanup_callbacks.append(callback)

    def get_model(self, model_id: str) -> Optional[LifecycleEntry]:
        return self.manifest.get(model_id)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "manifest": self.manifest.get_stats(),
            "cleaner": self.cleaner.get_stats(),
        }


def demo_lifecycle():
    """生命周期管理演示"""
    import tempfile

    print("=" * 60)
    print("  🔄 天道系统 - 预训练产物生命周期管理演示")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        orig_dir = os.getcwd()
        try:
            os.chdir(tmpdir)
            os.makedirs("data/extraction", exist_ok=True)
            os.makedirs("data/extraction/extract_bert-chinese", exist_ok=True)
            os.makedirs("data/processed/bert-chinese", exist_ok=True)

            with open("data/extraction/extract_bert-chinese/config.json", "w") as f:
                json.dump({"hidden_size": 768, "num_layers": 12}, f)
            with open("data/processed/bert-chinese/validation_report.json", "w") as f:
                json.dump({"status": "PASSED"}, f)

            mgr = PretrainedLifecycleManager(retention_days=0)
            mgr.register_extraction(
                "bert-chinese", model_source="bert-base-chinese",
                license_tier="Apache-2.0", label="bert_import",
                extracted_paths={"raw_dir": "data/extraction/extract_bert-chinese"})

            mgr.mark_cleaned("bert-chinese",
                             processed_paths={"cleaned": "data/processed/bert-chinese"})
            mgr.mark_adapted("bert-chinese")
            mgr.mark_integrated("bert-chinese", weight_names=["imported_bert"])

            entry = mgr.get_model("bert-chinese")
            print(f"\n📋 模型: {entry.model_id}")
            print(f"  状态: {entry.status.value}")
            print(f"  可清理: {entry.can_clean(0)}")

            mgr.mark_new_weights("bert-chinese", weight_count=2,
                                 weight_names=["iter_v1", "iter_v2"])

            entry2 = mgr.get_model("bert-chinese")
            print(f"\n📋 学习后: {entry2.model_id}")
            print(f"  状态: {entry2.status.value}")
            print(f"  新权重已产生: {entry2.new_weights_generated}")
            print(f"  权重数量: {entry2.new_weights_count}")

            result = mgr.cleanup_model("bert-chinese", force=True)
            print(f"\n🧹 清理结果: cleaned={result['cleaned']}")
            print(f"  归档路径: {len(result.get('archive_paths', []))}")

            stats = mgr.get_stats()
            print(f"\n📊 统计: {stats}")

        finally:
            os.chdir(orig_dir)

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_lifecycle()
