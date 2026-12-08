# -*- coding: utf-8 -*-
"""MediaCorpusPipeline — 媒体语料离线管线（采集→转写→清洗/去重→三件套落盘）。

第二层服务层（P372）：不进模型内部、不持训练优化器；配置经 config_router 读取，
数据路径经 path_canon.canonicalize + path_constants.resolve 锚定项目根。

装配范式（对齐 fetcher_corpus_patch.py）:
  - 模块级懒加载单例 get_media_pipeline()；enabled=false 仅构建不接线（零回归）。
  - 经 service_locator.register_service 注册懒工厂，编排器按需 get_service 取实例。
  - 限流/去重/开关/路径/站点全在 configs/services/data/media_corpus_pipeline.yaml。

产物三件套:
  - jsonl: 分段 + 文本-音频配对 pair（schema 见 _build_record）
  - manifest.json: 源音频 sha256 增量账本（原子写）
  - txt:   训练直喂纯文本（追加写）

L8 自护：任一环节异常不抛出，记入 stats.notes；ASR 整批结束按配置释放句柄。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L3_0_base.config.config_router import load_yaml_config

from .asr_provider import SegmentASR
from .collector import MediaCollector

logger = logging.getLogger("media_corpus.pipeline")

_CONFIG_ROUTE = "media_corpus_pipeline"

_DEFAULT_CFG: Dict[str, Any] = {
    "enabled": False,
    "collector": {
        "provider": "local_file",
        "sites": ["local_file"],
        "vpn_required_sites": ["youtube"],
        "require_vpn": False,
        "max_files_per_round": 5,
        "min_fetch_interval_sec": 2.0,
        "max_duration_sec": 600,
        "archive": "data/extraction/media_corpus",
        "ytdlp_module": "yt_dlp",
    },
    "asr": {
        "provider": "faster_whisper",
        "model_dir": "data/models/whisper/small",
        "fallback_model_size": "tiny",
        "device": "cpu",
        "compute_type": "int8",
        "language": "zh",
        "keep_segments": True,
        "lazy_load": True,
        "release_after_batch": True,
        "beam_size": 1,
        "vad_filter": True,
    },
    "clean": {
        "min_segment_len": 2,
        "max_segment_len": 128,
        "min_printable_ratio": 0.85,
        "normalize_whitespace": True,
        "drop_silence": True,
        "traditional_to_simplified": True,
    },
    "dedup": {
        "by": "normalized_text",
        "id_hash": "md5",
        "id_prefix": 12,
        "source_hash": "sha256",
        "cross_run_in_memory": True,
    },
    "outputs": {
        "jsonl": "data/datasets/media_corpus/segments.jsonl",
        "manifest": "data/datasets/media_corpus/manifest.json",
        "txt": "data/datasets/text/corpus_media.txt",
        "ensure_parent_dirs": True,
        "jsonl_append": True,
        "txt_append": True,
        "jsonl_ensure_ascii": False,
    },
    "buffer_docking": {"enabled": False, "buffer_config": "unified_training",
                       "inject_runtime": False, "modality_tag": "media_corpus",
                       "include_segments": True},
    "scheduling": {"mode": "manual", "dry_run_scan_only": False},
}

_WS_RE = re.compile(r"\s+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """嵌套 dict 浅合并：overlay 覆盖 base，缺省键保留。"""
    out = dict(base)
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class MediaCorpusPipeline:
    """采集→转写→清洗/结构化→落盘 离线管线。"""

    def __init__(self, cfg: Dict[str, Any], project_root: Path,
                 buffer: Optional[Any] = None) -> None:
        from common.L5_0_core.path_canon import path_canon
        from common.L1_0_definitions.constants import path_constants

        self.cfg = _deep_merge(_DEFAULT_CFG, cfg or {})
        self.project_root = Path(project_root)
        self._path_canon = path_canon
        self._pc = path_constants
        self._asr: Optional[SegmentASR] = None
        self._cc: Optional[Any] = None
        self._cc_failed = False
        # 测试/离线注入位：显式传入缓冲区实例；缺省走共享单例（get_shared_data_buffer）
        self._buffer_override = buffer

    # ── 构造/路由 ────────────────────────────────────────────────
    @classmethod
    def from_config(cls, config_name: str = _CONFIG_ROUTE) -> "MediaCorpusPipeline":
        """load_yaml_config + path_constants 定 project_root。"""
        from common.L1_0_definitions.constants import path_constants

        data = load_yaml_config(config_name, required=False) or {}
        section = data.get(config_name) if isinstance(data, dict) else None
        cfg = section if isinstance(section, dict) else data
        return cls(cfg, path_constants.PROJECT_ROOT)

    def _resolve(self, rel: str) -> Path:
        norm = self._path_canon.canonicalize(rel)
        return self._pc.resolve(norm)

    # ── 配置快取 ─────────────────────────────────────────────────
    def _collector_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("collector", {})

    def _asr_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("asr", {})

    def _clean_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("clean", {})

    def _dedup_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("dedup", {})

    def _outputs(self) -> Dict[str, Any]:
        return self.cfg.get("outputs", {})

    # ── 清洗/质量 ────────────────────────────────────────────────
    def _to_simplified(self, text: str) -> str:
        """繁体→简体归一化（opencc t2s，懒加载；L8 失败回退原文）。

        必须在记录 id 计算之前执行：同一句的简/繁两种转写经此归一到同一
        normalized_text，从而得到同一 md5 id 被跨形态去重。
        """
        if not self._clean_cfg().get("traditional_to_simplified", True):
            return str(text or "")
        if self._cc is None and not self._cc_failed:
            try:
                from opencc import OpenCC
                self._cc = OpenCC("t2s")
            except Exception as e:  # noqa: BLE001 — 转换器缺失/损坏降级为不转换
                logger.warning("opencc 不可用，跳繁简归一化: %s", str(e)[:120])
                self._cc_failed = True
        if self._cc_failed or self._cc is None:
            return str(text or "")
        try:
            return str(self._cc.convert(str(text or "")))
        except Exception as e:  # noqa: BLE001 — 单条转换失败不炸穿
            logger.warning("_to_simplified 执行失败: %s", e)
            return str(text or "")

    @staticmethod
    def _normalize_text(text: str) -> str:
        return _WS_RE.sub(" ", str(text or "")).strip()

    @staticmethod
    def _quality(text: str) -> Dict[str, float]:
        if not text:
            return {"printable_ratio": 0.0, "cjk_ratio": 0.0}
        printable = sum(1 for ch in text if not ch.isspace())
        cjk = len(_CJK_RE.findall(text))
        return {
            "printable_ratio": round(printable / len(text), 4),
            "cjk_ratio": round(cjk / len(text), 4),
        }

    def _clean_segments(self, segments: List[Dict[str, Any]]
                        ) -> List[Dict[str, Any]]:
        c = self._clean_cfg()
        min_len = int(c.get("min_segment_len", 2))
        max_len = int(c.get("max_segment_len", 128))
        min_print = float(c.get("min_printable_ratio", 0.85))
        kept: List[Dict[str, Any]] = []
        for seg in segments or []:
            text = self._normalize_text(self._to_simplified(seg.get("text", "")))
            if c.get("drop_silence", True) and not text:
                continue
            if len(text) < min_len or len(text) > max_len:
                continue
            q = self._quality(text)
            if q["printable_ratio"] < min_print:
                continue
            kept.append({"start": seg.get("start", 0.0),
                         "end": seg.get("end", 0.0), "text": text})
        return kept

    # ── 去重 ─────────────────────────────────────────────────────
    def _record_id(self, normalized_text: str) -> str:
        d = self._dedup_cfg()
        prefix = int(d.get("id_prefix", 12))
        return hashlib.md5(normalized_text.encode("utf-8")).hexdigest()[:prefix]

    def _load_existing_ids(self) -> set:
        if not bool(self._dedup_cfg().get("cross_run_in_memory", True)):
            return set()
        path = self._resolve(self._outputs()["jsonl"])
        ids: set = set()
        if not path.is_file():
            return ids
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        if row.get("id"):
                            ids.add(row["id"])
                    except json.JSONDecodeError as e:
                        logger.warning("_load_existing_ids 执行失败: %s", e)
                        continue
        except OSError as e:
            logger.warning("_load_existing_ids 执行失败: %s", e)
        return ids

    # ── manifest 增量账本（原子写）───────────────────────────────
    def _load_manifest(self) -> Dict[str, Any]:
        path = self._resolve(self._outputs()["manifest"])
        if not path.is_file():
            return {"version": 1, "files": {}}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return data
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("_load_manifest 执行失败: %s", e)
        return {"version": 1, "files": {}}

    def _save_manifest_atomic(self, manifest: Dict[str, Any]) -> None:
        path = self._resolve(self._outputs()["manifest"])
        if self._outputs().get("ensure_parent_dirs", True):
            path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    # ── 记录构建 ─────────────────────────────────────────────────
    def _build_record(self, asset: Dict[str, Any], asr_result: Dict[str, Any],
                      segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 纵深归一化：即便调用方绕过 _clean_segments，记录文本/id 仍先过繁简+空白归一
        raw_text = "".join(s["text"] for s in segments).strip()
        text = self._normalize_text(self._to_simplified(raw_text))
        normalized = self._normalize_text(text)
        q = self._quality(normalized)
        return {
            "id": self._record_id(normalized),
            "source": asset.get("source", "local_file"),
            "source_url": asset.get("source_url", ""),
            "source_id": asset.get("source_id", ""),
            "audio_ref": asset.get("audio_ref", ""),
            "video_ref": asset.get("video_ref"),
            "duration": asset.get("duration", 0.0),
            "language": asr_result.get("language", self._asr_cfg().get("language", "zh")),
            "segments": segments,
            "text": text,
            "pair": {"text": text, "audio_ref": asset.get("audio_ref", "")},
            "source_hash": asset.get("source_hash", ""),
            "collected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "asr_engine": asr_result.get("asr_engine", ""),
            "quality": q,
        }

    # ── 落盘 ─────────────────────────────────────────────────────
    def _write_record(self, record: Dict[str, Any], existing_ids: set) -> str:
        if record["id"] in existing_ids:
            return "dup"
        out = self._outputs()
        jsonl_path = self._resolve(out["jsonl"])
        txt_path = self._resolve(out["txt"])
        if out.get("ensure_parent_dirs", True):
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            txt_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=bool(
            out.get("jsonl_ensure_ascii", False)))
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(record["text"] + "\n")
        existing_ids.add(record["id"])
        return "new"

    # ── ASR 懒加载/释放 ──────────────────────────────────────────
    def _get_asr(self) -> SegmentASR:
        if self._asr is None:
            a = self._asr_cfg()
            self._asr = SegmentASR(
                model_dir=a.get("model_dir", "data/models/whisper/small"),
                fallback_model_size=a.get("fallback_model_size", "tiny"),
                device=a.get("device", "cpu"),
                compute_type=a.get("compute_type", "int8"),
                language=a.get("language", "zh"),
                beam_size=a.get("beam_size", 1),
                vad_filter=a.get("vad_filter", True),
            )
        return self._asr

    def _release_asr(self) -> None:
        if self._asr is not None and self._asr_cfg().get("release_after_batch", True):
            self._asr.release()
            self._asr = None

    # ── 缓冲区接线（消费层；默认关闭，零回归）──────────────────────
    def _dock_cfg(self) -> Dict[str, Any]:
        return self.cfg.get("buffer_docking", {})

    def _get_buffer(self) -> Optional[Any]:
        """取缓冲区实例：测试注入位优先，否则共享单例；L8 失败返回 None。"""
        if self._buffer_override is not None:
            return self._buffer_override
        try:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer,
            )
            return get_shared_data_buffer()
        except Exception as e:  # noqa: BLE001 — 缓冲不可用不阻断落盘
            logger.warning("共享缓冲区获取失败（不落缓冲，仅落盘）: %s", str(e)[:120])
            return None

    def _dock_provenance(self, record: Dict[str, Any]) -> str:
        """[§48] 来源可信度标签：采集/转写的外部真实音频默认 real_external；
        可由 record 显式覆盖或配置 `buffer_docking.provenance` 覆盖；非法标签归 untrusted，
        不静默冒充真实。
        """
        _valid = ("real_external", "self_generated", "untrusted")
        tag = record.get("provenance") or self._dock_cfg().get(
            "provenance", "real_external")
        return tag if tag in _valid else "untrusted"

    def _dock_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """把规范化后的记录对齐到缓冲区 batch 键并 add。

        键映射（基于 WholeBrainDataBuffer.sample 真实分组键，不臆造）:
          - language 组命中键 = input_ids/labels/lang_text_len；本轮不持有分词器，
            不臆造 token id，故挂 `lang_text_len`（文本长度）使其归入 language 组，
            原始文本以 `lang_text` 字符串随行（sample 字符串键保留为 list[str]）。
          - 音频不加载波形张量，仅保留可解析 `audio_ref` 相对路径（hw 组语义）；
            音频特征张量属下一步。
          - `pair`(dict) 经 sample dict 分支保留为 list[dict]；`segments` 为
            list[dict]，sample flatten 不保留 list 型键，原始分段仍在缓冲条目内，
            供原始条目读取校验。
        """
        out: Dict[str, Any] = {"docked": False, "note": ""}
        dock = self._dock_cfg()
        if not bool(dock.get("enabled", False)):
            out["note"] = "docking_disabled"
            return out
        buffer = self._get_buffer()
        if buffer is None:
            out["note"] = "buffer_unavailable"
            return out
        normalized = self._normalize_text(record.get("text", ""))
        data: Dict[str, Any] = {
            "lang_text_len": len(normalized),
            "lang_text": record.get("text", ""),
            "pair": record.get("pair", {}),
            "audio_ref": record.get("audio_ref", ""),
            "source": record.get("source", ""),
            "source_id": record.get("source_id", ""),
            "source_hash": record.get("source_hash", ""),
            "provenance": self._dock_provenance(record),
            "duration": record.get("duration", 0.0),
            "language": record.get("language", ""),
            "asr_engine": record.get("asr_engine", ""),
            "_modality": dock.get("modality_tag", "media_corpus"),
        }
        if bool(dock.get("include_segments", True)):
            data["segments"] = record.get("segments", [])
        try:
            ok = bool(buffer.add(data))
            out["docked"] = ok
            out["note"] = "docked" if ok else "buffer_add_rejected"
        except Exception as e:  # noqa: BLE001 — 入缓冲失败不炸穿主链
            out["note"] = f"dock_error:{str(e)[:100]}"
        return out

    # ── 主入口 ───────────────────────────────────────────────────
    def run(self, inputs: List[Any], dry_run: bool = False) -> Dict[str, Any]:
        """离线批处理：inputs 为本地路径 str 或采集 spec dict 列表。

        返回 stats: {inputs, collected, skipped_sources, rows_new, rows_dup,
        rows_filtered, notes, dry_run}
        """
        stats: Dict[str, Any] = {
            "inputs": len(inputs), "collected": 0, "skipped_sources": 0,
            "rows_new": 0, "rows_dup": 0, "rows_filtered": 0,
            "rows_docked": 0, "notes": [], "dry_run": dry_run,
        }
        if not inputs:
            return stats

        collector = MediaCollector(self._collector_cfg(), self.project_root)
        existing_ids = self._load_existing_ids()
        manifest = self._load_manifest()
        files = manifest.setdefault("files", {})
        cap = int(self._collector_cfg().get("max_files_per_round", 5))
        batch = list(inputs)[:cap]

        for raw in batch:
            spec = raw if isinstance(raw, dict) else {"source_path": str(raw)}
            asset = collector.collect(spec)
            if asset.get("skipped"):
                stats["skipped_sources"] += 1
                stats["notes"].append(f"{spec.get('source_path') or spec.get('source_url')}: "
                                      f"{asset.get('note')}")
                continue

            audio_path = self._resolve(asset["audio_ref"])
            prev = files.get(asset["audio_ref"])
            if (not dry_run and prev and prev.get("sha256") == asset["source_hash"]):
                stats["skipped_sources"] += 1
                stats["notes"].append(f"{asset['audio_ref']}: unchanged_skipped")
                continue

            asr_result = self._get_asr().transcribe(str(audio_path))
            if asr_result.get("error"):
                stats["rows_filtered"] += 1
                stats["notes"].append(f"{asset['audio_ref']}: asr_error="
                                      f"{asr_result['error']}")
                continue

            segments = self._clean_segments(asr_result.get("segments", []))
            if not segments:
                stats["rows_filtered"] += 1
                stats["notes"].append(f"{asset['audio_ref']}: no_clean_segments")
                continue

            record = self._build_record(asset, asr_result, segments)
            if dry_run:
                stats["rows_new"] += 1
                continue

            state = self._write_record(record, existing_ids)
            if state == "dup":
                stats["rows_dup"] += 1
                stats["notes"].append(f"{asset['audio_ref']}: duplicate_skipped")
            else:
                stats["rows_new"] += 1
                files[asset["audio_ref"]] = {
                    "sha256": asset["source_hash"],
                    "rows": 1,
                    "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                dock = self._dock_record(record)
                if dock["docked"]:
                    stats["rows_docked"] += 1
                else:
                    stats["notes"].append(
                        f"{asset['audio_ref']}: dock_{dock['note']}")
            stats["collected"] += 1

        if not dry_run:
            self._save_manifest_atomic(manifest)
        self._release_asr()
        return stats

    def read_records(self) -> List[Dict[str, Any]]:
        """读回 jsonl 全部记录（供校验/下游读取）。"""
        path = self._resolve(self._outputs()["jsonl"])
        rows: List[Dict[str, Any]] = []
        if not path.is_file():
            return rows
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning("read_records 执行失败: %s", e)
                        continue
        return rows


# ── 模块级懒加载单例 + 服务注册（对齐 fetcher_corpus_patch 范式）──────────────
_pipeline: Optional[MediaCorpusPipeline] = None
_pipeline_lock = threading.Lock()


def get_media_pipeline() -> MediaCorpusPipeline:
    """管线单例装配入口（模块级懒加载守卫）。

    enabled=false 时仍返回管道，但不接入编排器自动接线；离线显式 run 不受影响。
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = MediaCorpusPipeline.from_config()
            logger.info("媒体语料管线装配: enabled=%s docking=%s",
                        _pipeline.cfg.get("enabled", False),
                        _pipeline.cfg.get("buffer_docking", {}).get("enabled", False))
    return _pipeline


def register_media_service() -> None:
    """经服务定位器注册懒工厂（编排器按需 get_service 取实例，单向依赖）。"""
    from common.L3_0_base.base.service.service_locator import register_service
    register_service("media_corpus_pipeline", lambda: get_media_pipeline())


__all__ = ["MediaCorpusPipeline", "get_media_pipeline", "register_media_service"]
