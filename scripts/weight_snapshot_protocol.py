# -*- coding: utf-8 -*-
"""
P736 验证快照协议——防复发（硬盘 324GB 教训固化）

验证证据从"全量权重副本"（4.4GB×2/轮）→"hash 摘要+关键差异统计"（KB 级——
够 hash 链 / 数值级对比用）。确需全量副本的场景（回滚验证）→ 限制数量+自动清理。
验证完成自动清理（或生成即标记可清理）。

创建时间：2026-10-16
所属包：scripts（项目工具脚本——非验证脚本，P145 合规）
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MANIFEST_NAME = "snapshot_manifest.json"


def snapshot_hash(weights_dir: str) -> Dict[str, Any]:
    """对权重目录生成 hash 摘要（每文件 sha256+大小——KB 级）。

    全量副本（GB 级）→ 摘要清单（KB 级）：够 hash 链（文件级变化检测）
    与数值级对比的索引。
    """
    manifest: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weights_dir": weights_dir,
        "files": {},
        "total_bytes": 0,
    }
    for root, _dirs, files in os.walk(weights_dir):
        for _f in sorted(files):
            if _f.startswith(".") or _f == MANIFEST_NAME:
                continue
            _p = os.path.join(root, _f)
            try:
                _size = os.path.getsize(_p)
                _h = hashlib.sha256()
                with open(_p, "rb") as _fh:
                    for _chunk in iter(lambda: _fh.read(1 << 20), b""):
                        _h.update(_chunk)
                rel = os.path.relpath(_p, weights_dir)
                manifest["files"][rel] = {"sha256": _h.hexdigest(), "size": _size}
                manifest["total_bytes"] += _size
            except OSError as _e:
                logger.debug("快照 hash 跳过 %s: %s", _p, _e)
    manifest["manifest_kb"] = round(
        len(json.dumps(manifest, ensure_ascii=False).encode("utf-8")) / 1024.0, 2)
    return manifest


def save_manifest(manifest: Dict[str, Any], out_path: str) -> None:
    """摘要落盘（KB 级 JSON）。"""
    with open(out_path, "w", encoding="utf-8") as _f:
        json.dump(manifest, _f, ensure_ascii=False, indent=1)


def load_manifest(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as _f:
        return json.load(_f)


def compare_manifests(pre: Dict[str, Any], post: Dict[str, Any]) -> Dict[str, Any]:
    """hash 链比较——验证证据（KB 级，够 hash 链闭环）。

    Returns: {changed, added, removed, same, total}
    """
    _pre_files = pre.get("files", {})
    _post_files = post.get("files", {})
    changed, added, removed, same = [], [], [], []
    for _f, _meta in _post_files.items():
        if _f not in _pre_files:
            added.append(_f)
        elif _pre_files[_f]["sha256"] != _meta["sha256"]:
            changed.append(_f)
        else:
            same.append(_f)
    for _f in _pre_files:
        if _f not in _post_files:
            removed.append(_f)
    return {"changed": changed, "added": added, "removed": removed,
            "same": same, "total": len(_post_files)}


def diff_stats(pre_dir: str, post_dir: str, sample_files: Optional[List[str]] = None) -> Dict[str, Any]:
    """关键差异统计（数值级——抽样文件，pre/post 字节级对比）。

    对 .nshard/.pt 二进制不做解码（避免 GB 级加载），用字节级差异做数值级索引：
    变化文件已有 hash 差异——如需 tensor 值级统计，用 WeightSharder.load_module 抽样（可选）。
    """
    _pre = snapshot_hash(pre_dir)["files"]
    _post = snapshot_hash(post_dir)["files"]
    _stats = {"byte_changed_files": [], "total_changed_bytes": 0}
    for _f, _meta in _post.items():
        if _f in _pre and _pre[_f]["sha256"] != _meta["sha256"]:
            _d = abs(_meta["size"] - _pre[_f]["size"]) if _meta["size"] != _pre[_f]["size"] else None
            _stats["byte_changed_files"].append({"file": _f, "size": _meta["size"],
                                                 "size_delta": _d})
            _stats["total_changed_bytes"] += _meta["size"]
    return _stats


def cleanup_full_snapshots(weights_dir: str, keep: int = 0,
                           marker: str = "_p7") -> Dict[str, Any]:
    """清理全量副本——验证完成自动清理（限数量+自动删）。

    Args:
        weights_dir: 父目录（如 data/weights/shards）
        keep: 保留份数（回滚验证场景可设 1；默认 0——验证完成即清）
        marker: 快照副本目录名标记（如 _p718cmp）

    Returns: {freed_mb, removed: [dirs]}
    """
    _freed = 0
    _removed = []
    _snapshots = sorted(
        [d for d in os.listdir(weights_dir)
         if os.path.isdir(os.path.join(weights_dir, d)) and marker in d])
    _to_delete = _snapshots[:-keep] if keep > 0 else _snapshots
    for _d in _to_delete:
        _p = os.path.join(weights_dir, _d)
        _size = 0
        for _root, _dirs, _files in os.walk(_p):
            for _f in _files:
                try:
                    _size += os.path.getsize(os.path.join(_root, _f))
                except OSError as e:
                    logger.debug("cleanup_full_snapshots 操作失败: %s", e)
        try:
            for _root, _dirs, _files in os.walk(_p, topdown=False):
                for _f in _files:
                    os.remove(os.path.join(_root, _f))
                for _d2 in _dirs:
                    os.rmdir(os.path.join(_root, _d2))
            os.rmdir(_p)
            _freed += _size
            _removed.append(_d)
            logger.info("[P736] 快照副本已清理: %s (%.2f MB)", _d, _size / 1048576.0)
        except OSError as _e:
            logger.warning("[P736] 快照清理失败 %s: %s", _d, _e)
    return {"freed_mb": round(_freed / 1048576.0, 2), "removed": _removed}


def run_verification_snapshot(weights_dir: str, tmp_dir: str,
                              pre_only: bool = False) -> Dict[str, Any]:
    """验证协议主流程——验证前后 hash 摘要 + hash 链闭环 + 清理提示。

    Returns:
        {pre_manifest_kb, post_manifest_kb, diff, freed_mb, note}
    """
    os.makedirs(tmp_dir, exist_ok=True)
    _pre = snapshot_hash(weights_dir)
    _pre_path = os.path.join(tmp_dir, "pre_" + MANIFEST_NAME)
    save_manifest(_pre, _pre_path)
    _result: Dict[str, Any] = {
        "pre_manifest_kb": _pre["manifest_kb"],
        "pre_path": _pre_path,
        "post_manifest_kb": None, "post_path": None,
        "diff": None, "freed_mb": 0,
        "note": "pre 摘要已生成（KB 级）。验证执行后调 post 侧生成 post 摘要对比。",
    }
    if not pre_only:
        _post = snapshot_hash(weights_dir)
        _post_path = os.path.join(tmp_dir, "post_" + MANIFEST_NAME)
        save_manifest(_post, _post_path)
        _result["post_manifest_kb"] = _post["manifest_kb"]
        _result["post_path"] = _post_path
        _result["diff"] = compare_manifests(_pre, _post)
        _result["note"] = "hash 链闭环（KB 级）——无全量权重副本生成。"
    return _result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    import sys
    _weights = sys.argv[1] if len(sys.argv) > 1 else "data/weights/shards/trainable_live"
    _tmp = sys.argv[2] if len(sys.argv) > 2 else "tmp/p736_snapshot"
    _r = run_verification_snapshot(_weights, _tmp)
    print(json.dumps(_r, ensure_ascii=False, indent=1))
