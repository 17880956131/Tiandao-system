# -*- coding: utf-8 -*-
"""MediaCollector — 媒体采集档位（provider 可替换，离线优先，单向输出 asset dict）。

支持档位:
  - local_file: 本地/局域网已有音频文件（本轮最小验证链路使用，零网络）。
  - ytdlp:      yt-dlp 下载档位（代码分发位已预留；本轮不联网、不实测，
                命中 require_vpn 站点或离线护栏时直接 skipped 并记原因）。

输出统一 asset 契约（下游 pipeline 只认这份 dict，不绑定采集实现）:
  {source, source_id, source_url, audio_ref, video_ref, duration,
   source_hash, skipped, note}
audio_ref 为相对项目根的 posix 路径；大二进制不落 jsonl，仅路径引用。
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("media_corpus.collector")


class MediaCollector:
    """按配置 provider 分发采集；local_file 已实现，ytdlp 为护栏预留位。"""

    def __init__(self, cfg: Dict[str, Any], project_root: Path) -> None:
        self.cfg = cfg or {}
        self.project_root = Path(project_root)
        self.vpn_required_sites: List[str] = list(
            self.cfg.get("vpn_required_sites", []) or [])
        self.require_vpn = bool(self.cfg.get("require_vpn", False))

    # ── 路径/指纹工具 ────────────────────────────────────────────
    def _resolve(self, rel: str) -> Path:
        from common.L5_0_core.path_canon import path_canon
        from common.L1_0_definitions.constants import path_constants
        norm = path_canon.canonicalize(rel)
        return path_constants.resolve(norm)

    def _rel_posix(self, abs_path: Path) -> str:
        try:
            return abs_path.resolve().relative_to(
                self.project_root.resolve()).as_posix()
        except ValueError as e:
            logger.warning("_rel_posix 执行失败: %s", e)
            return abs_path.as_posix()

    @staticmethod
    def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                buf = f.read(chunk)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()

    @staticmethod
    def _audio_duration(path: Path) -> float:
        try:
            import soundfile as sf
            return round(float(sf.info(str(path)).duration), 3)
        except Exception as e:  # noqa: BLE001 — L8 时长不可读不阻断
            logger.warning("_audio_duration 执行失败: %s", e)
            return 0.0

    # ── 分发入口 ─────────────────────────────────────────────────
    def collect(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """按 spec.provider 采集；spec 可覆盖配置默认档位。

        spec: {provider?, source_path, source_url, source_id?, site?}
        """
        provider = str(spec.get("provider") or self.cfg.get("provider")
                       or "local_file")
        if provider == "local_file":
            return self._collect_local(spec)
        if provider == "ytdlp":
            return self._collect_ytdlp(spec)
        return {"skipped": True, "note": f"unknown_provider:{provider}"}

    # ── local_file ───────────────────────────────────────────────
    def _collect_local(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        asset: Dict[str, Any] = {
            "source": "local_file", "source_id": "", "source_url": "",
            "audio_ref": "", "video_ref": None, "duration": 0.0,
            "source_hash": "", "skipped": False, "note": "",
        }
        raw = str(spec.get("source_path") or "").strip()
        if not raw:
            asset["skipped"] = True
            asset["note"] = "empty_source_path"
            return asset
        path = self._resolve(raw)
        if not path.is_file():
            asset["skipped"] = True
            asset["note"] = f"file_not_found:{raw}"
            return asset
        try:
            asset["source_hash"] = self._sha256_file(path)
            asset["duration"] = self._audio_duration(path)
            asset["audio_ref"] = self._rel_posix(path)
            asset["source_id"] = str(spec.get("source_id") or path.stem)
            asset["source_url"] = str(spec.get("source_url") or "")
            return asset
        except Exception as e:  # noqa: BLE001 — L8 采集失败不抛
            asset["skipped"] = True
            asset["note"] = f"local_read_error:{str(e)[:120]}"
            return asset

    # ── ytdlp（护栏预留，本轮不联网）─────────────────────────────
    def _collect_ytdlp(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        asset: Dict[str, Any] = {
            "source": "ytdlp", "source_id": "", "source_url": "",
            "audio_ref": "", "video_ref": None, "duration": 0.0,
            "source_hash": "", "skipped": True,
            "note": "ytdlp_provider_offline_guard",
        }
        site = str(spec.get("site") or "").lower()
        url = str(spec.get("source_url") or "").strip()
        if not url:
            asset["note"] = "empty_source_url"
            return asset
        # VPN 站点护栏：未确认 VPN 就绪时直接跳过（本轮不拨 VPN）
        if site in self.vpn_required_sites or self.require_vpn:
            asset["note"] = "vpn_required_site_skipped"
            return asset
        # 国内站档位本轮只编码不实测：下载提取器留待真实站点联调阶段接入，
        # 此处不触发任何网络请求（L8 零外部流量）。
        asset["source_url"] = url
        asset["source_id"] = str(spec.get("source_id") or "")
        asset["note"] = "ytdlp_download_not_enabled_offline"
        return asset


__all__ = ["MediaCollector"]
