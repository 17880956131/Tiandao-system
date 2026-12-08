# -*- coding: utf-8 -*-
"""
CheckpointManager — 训练周期多文件原子保存 + manifest校验 + 一致性加载

一个训练周期产生的所有权重/嵌入/参数/知识图谱——尽管分散在多个文件中，
但在逻辑上属于同一个checkpoint。本模块通过 manifest.json 将分散文件维系为整体。

用法:
  mgr = CheckpointManager()
  mgr.save("step_1000", weights=w1, embeddings=emb, optimizer_state=opt)
  mgr.save("step_2000", weights=w2, embeddings=emb, optimizer_state=opt)

  # 加载时自动校验: manifest.json列出预期文件→哈希验证→一致性断言
  snapshot = mgr.load("step_1000")
  # → {"weights": array(...), "embeddings": array(...), "optimizer": {...}, "verified": True}

  # 列出所有checkpoint
  for ckpt in mgr.list_checkpoints():
      print(ckpt["id"], ckpt["file_count"], ckpt["verified"])

  # 仅校验不加载 (快速完整性扫描)
  errors = mgr.verify("step_1000")
  # → [] 或 ["file_x.npy: hash mismatch", "file_y.npy: missing"]

设计原则:
  - 每个checkpoint一个子目录: checkpoints/step_1000/
  - manifest.json 记录: {files: {name: {hash, shape, dtype, size_bytes}}}
  - 加载时: 文件存在检查→哈希校验→形状校验→错误则拒绝加载
  - 支持分片权重: 通过 WeightSharder 透明处理 (ShardedWeightStore 已废弃)
  - 原子性: save() 先写入→后写manifest.json→manifest不存在视作无效checkpoint
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("CheckpointManager")


class CheckpointIntegrityError(Exception):
    """checkpoint完整性校验失败"""


class ModelingCheckpointMgr(ToolBase):
    """训练周期多文件原子保存 + manifest一致性校验"""

    def __init__(self, root_dir: str = path_canon.canonicalize("data/checkpoints"),
                 max_shard_mb: int = 500):
        self.root = Path(root_dir)
        self.max_shard_mb = max_shard_mb
        self._ensure_dir()

    def _ensure_dir(self):
        self.root.mkdir(parents=True, exist_ok=True)

    # ══════ 保存 ══════

    def save(self, ckpt_id: str, **components: Any) -> str:
        """
        原子保存一个checkpoint的所有组件。

        components: 命名参数, 每个值可以是:
          - np.ndarray → 存为 .npy
          - dict → 存为 .json
          - Path/str → 复制文件

        返回 checkpoint目录路径。

        示例:
          mgr.save("step_1000",
                   visual_encoder=vis_weights,       # ndarray
                   concept_embeddings=emb_matrix,     # ndarray
                   optimizer={"step": 1000, "lr": 1e-4},  # dict
                   cognitive_projection=proj_weights, # ndarray
                   kg_snapshot=Path("data/knowledge_graph.json"),  # 文件
          )
        """
        if not components:
            raise ValueError("至少需要提供一个组件")

        ckpt_dir = self.root / ckpt_id
        # 删除旧同ID checkpoint (覆盖)
        import shutil
        if ckpt_dir.exists():
            shutil.rmtree(str(ckpt_dir), ignore_errors=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        manifest: Dict[str, Any] = {
            "checkpoint_id": ckpt_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {},
        }

        saved_count = 0
        for comp_name, comp_value in components.items():
            if isinstance(comp_value, np.ndarray):
                info = self._save_ndarray(ckpt_dir, comp_name, comp_value, manifest)
                if info:
                    saved_count += 1
            elif isinstance(comp_value, dict):
                info = self._save_dict(ckpt_dir, comp_name, comp_value, manifest)
                if info:
                    saved_count += 1
            elif isinstance(comp_value, (str, Path)):
                info = self._copy_file(ckpt_dir, comp_name, comp_value, manifest)
                if info:
                    saved_count += 1
            else:
                logger.warning("  [checkpoint] 跳过 %s (不支持的类型: %s)",
                               comp_name, type(comp_value).__name__)

        # 写入manifest (最后一步 → 原子性保证)
        manifest["file_count"] = saved_count
        manifest_path = ckpt_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        total_kb = self._dir_size_kb(ckpt_dir)
        logger.info("  [checkpoint] %s: %d 文件, %.0fKB",
                     ckpt_id, saved_count, total_kb)
        return str(ckpt_dir)

    def _save_ndarray(self, ckpt_dir: Path, name: str,
                      arr: np.ndarray, manifest: Dict[str, Any]) -> Optional[Dict]:
        size_bytes = arr.nbytes
        if size_bytes > self.max_shard_mb * 1024 * 1024:
            return self._save_sharded_ndarray(ckpt_dir, name, arr, manifest)

        fname = f"{name}.npy"
        path = ckpt_dir / fname
        np.save(str(path), arr)

        entry = {
            "file": fname,
            "hash": self._hash_file(path),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "size_bytes": size_bytes,
        }
        manifest["files"][name] = entry
        return entry

    def _save_sharded_ndarray(self, ckpt_dir: Path, name: str,
                               arr: np.ndarray, manifest: Dict[str, Any]
                               ) -> Optional[Dict]:
        max_bytes = self.max_shard_mb * 1024 * 1024
        elements_per_shard = max_bytes // arr.itemsize
        total_elements = arr.size
        num_shards = max(1, (total_elements + elements_per_shard - 1) // elements_per_shard)

        flat = arr.flatten()
        shard_dir = ckpt_dir / name
        shard_dir.mkdir(parents=True, exist_ok=True)

        shard_hashes: List[str] = []
        for i in range(num_shards):
            start = i * elements_per_shard
            end = min(start + elements_per_shard, total_elements)
            part = flat[start:end]
            part_path = shard_dir / f"part_{i:04d}.npy"
            np.save(str(part_path), part)
            shard_hashes.append(self._hash_file(part_path))

        # 分片元数据
        meta = {
            "original_shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "num_shards": num_shards,
            "total_elements": int(total_elements),
        }
        meta_path = shard_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        entry = {
            "file": f"{name}/metadata.json",
            "hash": self._hash_file(meta_path),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "size_bytes": int(arr.nbytes),
            "sharded": True,
            "num_shards": num_shards,
            "shard_hashes": shard_hashes,
        }
        manifest["files"][name] = entry
        return entry

    def _save_dict(self, ckpt_dir: Path, name: str,
                   data: Dict, manifest: Dict[str, Any]) -> Optional[Dict]:
        fname = f"{name}.json"
        path = ckpt_dir / fname
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        entry = {
            "file": fname,
            "hash": self._hash_file(path),
            "size_bytes": path.stat().st_size,
            "type": "json",
        }
        manifest["files"][name] = entry
        return entry

    def _copy_file(self, ckpt_dir: Path, name: str,
                   src: Any, manifest: Dict[str, Any]) -> Optional[Dict]:
        src_path = Path(src)
        if not src_path.exists():
            logger.warning("  [checkpoint] 源文件不存在: %s", src_path)
            return None

        import shutil
        fname = f"{name}{src_path.suffix}"
        dest = ckpt_dir / fname
        shutil.copy2(str(src_path), str(dest))

        entry = {
            "file": fname,
            "hash": self._hash_file(dest),
            "size_bytes": dest.stat().st_size,
            "source": str(src_path),
        }
        manifest["files"][name] = entry
        return entry

    # ══════ 加载 ══════

    def load(self, ckpt_id: str) -> Dict[str, Any]:
        """
        加载指定checkpoint, 自动校验完整性。

        返回: {"visual_encoder": array, "concept_embeddings": array,
                "optimizer": dict, ..., "verified": True,
                "checkpoint_id": "step_1000"}
        """
        ckpt_dir = self.root / ckpt_id
        if not ckpt_dir.is_dir():
            raise CheckpointIntegrityError(f"Checkpoint不存在: {ckpt_id}")

        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.exists():
            raise CheckpointIntegrityError(
                f"Checkpoint损坏 (缺manifest): {ckpt_id}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files_info = manifest.get("files", {})

        if not files_info:
            raise CheckpointIntegrityError(
                f"Checkpoint manifest为空: {ckpt_id}")

        # 第一步: 校验所有文件
        errors = self.verify(ckpt_id)
        if errors:
            raise CheckpointIntegrityError(
                f"Checkpoint校验失败 ({len(errors)}个错误): {'; '.join(errors[:5])}")

        # 第二步: 加载所有组件
        result: Dict[str, Any] = {
            "verified": True,
            "checkpoint_id": ckpt_id,
            "created_at": manifest.get("created_at", ""),
            "file_count": manifest.get("file_count", 0),
        }

        for comp_name, info in files_info.items():
            if info.get("sharded"):
                arr = self._load_sharded(ckpt_dir, comp_name, info)
                if arr is not None:
                    result[comp_name] = arr
            elif info.get("type") == "json":
                data = self._load_json(ckpt_dir, info)
                if data is not None:
                    result[comp_name] = data
            else:
                fpath = ckpt_dir / info["file"]
                if fpath.suffix == ".npy":
                    arr = np.load(str(fpath))
                    # 形状二次校验
                    expected = info.get("shape")
                    if expected and list(arr.shape) != expected:
                        raise CheckpointIntegrityError(
                            f"{comp_name}: 形状不匹配 {list(arr.shape)} ≠ {expected}")
                    result[comp_name] = arr
                elif fpath.suffix in (".json",):
                    result[comp_name] = json.loads(fpath.read_text(encoding="utf-8"))
                else:
                    result[comp_name] = str(fpath)

        logger.info("  [checkpoint] %s 加载完成: %d 组件",
                     ckpt_id, len(result) - 3)
        return result

    def _load_sharded(self, ckpt_dir: Path, name: str,
                      info: Dict) -> Optional[np.ndarray]:
        shard_dir = ckpt_dir / name
        meta_path = shard_dir / "metadata.json"
        if not meta_path.exists():
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        num_shards = meta["num_shards"]
        parts = []
        for i in range(num_shards):
            part_path = shard_dir / f"part_{i:04d}.npy"
            if not part_path.exists():
                logger.warning("  [checkpoint] 分片缺失: %s", part_path)
                return None
            # 校验分片哈希
            actual_hash = self._hash_file(part_path)
            expected_hash = info.get("shard_hashes", [""] * num_shards)[i]
            if expected_hash and actual_hash != expected_hash:
                raise CheckpointIntegrityError(
                    f"{name}/part_{i:04d}.npy: 哈希不匹配")
            parts.append(np.load(str(part_path)))

        flat = np.concatenate(parts)
        expected_shape = info.get("shape", meta.get("original_shape"))
        if expected_shape:
            return flat.reshape(expected_shape)
        return flat

    def _load_json(self, ckpt_dir: Path, info: Dict) -> Optional[Dict]:
        fpath = ckpt_dir / info["file"]
        if fpath.exists():
            return json.loads(fpath.read_text(encoding="utf-8"))
        return None

    # ══════ 校验 ══════

    def verify(self, ckpt_id: str) -> List[str]:
        """
        校验checkpoint完整性 (不加载数据, 仅检查文件+哈希)。

        返回错误列表; 空列表表示完好。
        """
        ckpt_dir = self.root / ckpt_id
        if not ckpt_dir.is_dir():
            return [f"目录不存在: {ckpt_dir}"]

        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.exists():
            return [f"manifest缺失: {manifest_path}"]

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            return [f"manifest解析失败: {e}"]

        errors: List[str] = []
        files_info = manifest.get("files", {})

        for comp_name, info in files_info.items():
            if info.get("sharded"):
                shard_dir = ckpt_dir / comp_name
                if not shard_dir.is_dir():
                    errors.append(f"{comp_name}: 分片目录缺失")
                    continue
                for i in range(info.get("num_shards", 0)):
                    part = shard_dir / f"part_{i:04d}.npy"
                    if not part.exists():
                        errors.append(f"{comp_name}/part_{i:04d}.npy: 缺失")
                        continue
                    actual = self._hash_file(part)
                    expected = (info.get("shard_hashes", []) or [""] * (i + 1))[i]
                    if expected and actual != expected:
                        errors.append(
                            f"{comp_name}/part_{i:04d}.npy: 哈希不匹配")
            else:
                fpath = ckpt_dir / info["file"]
                if not fpath.exists():
                    errors.append(f"{info['file']}: 文件缺失")
                    continue
                actual = self._hash_file(fpath)
                expected = info.get("hash", "")
                if expected and actual != expected:
                    errors.append(
                        f"{info['file']}: 哈希不匹配 ({actual[:12]} ≠ {expected[:12]})")

        return errors

    # ══════ 查询 ══════

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """列出所有checkpoint (按时间排序)"""
        result = []
        for d in sorted(self.root.iterdir(),
                        key=lambda x: x.stat().st_mtime,
                        reverse=True):
            if not d.is_dir():
                continue
            manifest_path = d / "manifest.json"
            if not manifest_path.exists():
                continue

            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                errors = self.verify(d.name)
                result.append({
                    "id": d.name,
                    "created_at": manifest.get("created_at", ""),
                    "file_count": manifest.get("file_count", 0),
                    "total_kb": round(self._dir_size_kb(d)),
                    "verified": len(errors) == 0,
                    "error_count": len(errors),
                })
            except Exception:
                result.append({
                    "id": d.name, "verified": False,
                    "error_count": 1,
                })

        return result

    def get_latest(self) -> Optional[str]:
        """返回最新checkpoint的ID, 无则返回None"""
        ckpts = self.list_checkpoints()
        if not ckpts:
            return None
        for ckpt in ckpts:
            if ckpt.get("verified", False):
                return ckpt["id"]
        return ckpts[0]["id"]

    def delete(self, ckpt_id: str) -> bool:
        """删除指定checkpoint"""
        d = self.root / ckpt_id
        if d.is_dir():
            import shutil
            shutil.rmtree(str(d), ignore_errors=True)
            return True
        return False

    # ══════ 工具 ══════

    @staticmethod
    def _hash_file(path: Path) -> str:
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                sha.update(chunk)
        return sha.hexdigest()

    @staticmethod
    def _dir_size_kb(d: Path) -> float:
        total = 0
        for f in d.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total / 1024


# ══════ 演示 ══════

def demo_checkpoint_manager():
    print("=" * 64)
    print("CheckpointManager — 训练周期多文件原子保存+一致性加载")
    print("=" * 64)

    mgr = CheckpointManager()

    # 模拟三个训练周期的数据
    for step in [100, 200, 300]:
        ckpt_id = f"step_{step}"

        visual_encoder = np.random.randn(64, 256).astype(np.float32)
        concept_embeddings = np.random.randn(50, 128).astype(np.float32)
        optimizer_state = {
            "step": step, "lr": 1e-4, "momentum": 0.9,
            "loss": 0.5 - step * 0.001,
        }

        mgr.save(ckpt_id,
                 visual_encoder=visual_encoder,
                 concept_embeddings=concept_embeddings,
                 optimizer=optimizer_state)

    # 列出所有checkpoint
    print("\n[Checkpoint列表]")
    for c in mgr.list_checkpoints():
        print(f"  {c['id']:12s} {c['file_count']}文件 {c['total_kb']:6.0f}KB "
              f"{'✅' if c['verified'] else '❌'}")

    # 加载特定checkpoint
    print("\n[加载 step_200]")
    snapshot = mgr.load("step_200")
    print(f"  组件: {[k for k in snapshot if k not in ('verified','checkpoint_id','created_at','file_count')]}")
    print(f"  visual_encoder shape: {snapshot['visual_encoder'].shape}")
    print(f"  concept_embeddings shape: {snapshot['concept_embeddings'].shape}")
    print(f"  optimizer step: {snapshot['optimizer']['step']}")
    print(f"  verified: {snapshot['verified']}")

    # 校验 (不加载)
    print("\n[仅校验 step_100]")
    errors = mgr.verify("step_100")
    if errors:
        for e in errors:
            print(f"  ❌ {e}")
    else:
        print("  ✅ 所有文件完整")

    # 模拟损坏
    print("\n[模拟: 损坏 step_300 的 optimizer.json]")
    opt_path = mgr.root / "step_300" / "optimizer.json"
    if opt_path.exists():
        opt_path.write_text("corrupted!", encoding="utf-8")
    errors = mgr.verify("step_300")
    for e in errors:
        print(f"  ❌ {e}")

    print(f"\n[最新checkpoint] {mgr.get_latest()}")

    # 验证拒绝加载损坏的checkpoint
    print("\n[尝试加载损坏的 step_300]")
    try:
        mgr.load("step_300")
        print("  ❌ 应该报错但没报!")
    except CheckpointIntegrityError as e:
        print(f"  ✅ 正确拒绝: {e}")

    # 清理
    mgr.delete("step_100")
    mgr.delete("step_200")
    mgr.delete("step_300")

    print("\n" + "=" * 64)
    print("✅ CheckpointManager 完整: save→verify→load→损坏→拒绝→delete")
    print("=" * 64)


__all__ = [
    "CheckpointIntegrityError",
    "demo_checkpoint_manager",
]

