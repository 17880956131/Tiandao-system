# -*- coding: utf-8 -*-
"""
CognitiveWeightStack 持久化 Mixin — P168 代码长度治理提取

从 cognitive_stack.py 提取：
  - _shard_and_save / _load_and_merge_shards / _agg_sha256
  - save_to_disk / _load_generation_files / load_from_disk / stream_push_from_disk
"""
from __future__ import annotations

import logging
import os
import hashlib
import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger("CognitiveWeightStack")


class CognitiveStackPersistMixin:
    """认知权重栈持久化 Mixin：分片保存/加载 + 流式推送"""

    @classmethod
    def _shard_and_save(cls,
                        sd_to_save: Dict[str, Any],
                        directory: str,
                        prefix: str,
                        use_safetensors: bool) -> Tuple[List[Dict[str, Any]], int, int]:
        """对 state_dict 分片保存 → 返回(分片元数据列表, 总tensor数, 总字节数)

        分片规则: 按参数字典序累计字节, 每片 ≤ SHARD_MB.
        单代 < SHARD_MB 时返回 1 片 (文件名: prefix.safetensors / .pt)
        单代 > SHARD_MB 时返回 N 片 (文件名: prefix.part_0000.safetensors 等)
        """
        import os

        shard_limit = cls.SHARD_MB * 1024 * 1024
        total_bytes_est = sum(cls._estimate_nbytes(v) for v in sd_to_save.values())
        keys = sorted(sd_to_save.keys())

        need_shard = total_bytes_est > shard_limit

        parts: List[Dict[str, Any]] = []
        part_buf: Dict[str, Any] = {}
        part_bytes = 0
        part_idx = 0
        total_tensors = 0

        def _flush(buf: Dict[str, Any], idx: int):
            nonlocal total_tensors
            if use_safetensors:
                ext = ".safetensors"
                from safetensors.torch import save_file
            else:
                ext = ".pt"
                import torch

            if need_shard:
                fname = f"{prefix}.part_{idx:04d}{ext}"
            else:
                fname = f"{prefix}{ext}"
            fpath = os.path.join(directory, fname)

            if use_safetensors:
                save_file(buf, fpath)
            else:
                import torch
                torch.save(buf, fpath)

            sz = os.path.getsize(fpath)
            h = cls._sha256_file(fpath)
            parts.append({
                "file": fname,
                "size_bytes": sz,
                "sha256": h,
                "n_tensors": len(buf),
            })
            total_tensors += len(buf)

        for k in keys:
            v = sd_to_save[k]
            nb = cls._estimate_nbytes(v)
            if need_shard and part_bytes + nb > shard_limit and part_buf:
                _flush(part_buf, part_idx)
                part_buf = {}
                part_bytes = 0
                part_idx += 1
            part_buf[k] = v
            part_bytes += nb

        if part_buf:
            _flush(part_buf, part_idx)

        total_size = sum(p["size_bytes"] for p in parts)
        return parts, total_tensors, total_size

    @classmethod
    def _load_and_merge_shards(cls,
                               directory: str,
                               shards: List[Dict[str, Any]]) -> Dict[str, Any]:
        """从多片 safetensors/pt 合并加载回完整 state_dict"""
        import os

        merged: Dict[str, Any] = {}
        use_safetensors = shards[0]["file"].endswith(".safetensors")
        if use_safetensors:
            from safetensors.torch import load_file

        for sh in shards:
            fpath = os.path.join(directory, sh["file"])
            if use_safetensors:
                sd = load_file(fpath)
            else:
                import torch
                sd = torch.load(fpath, map_location="cpu")
            for k, v in sd.items():
                if k in merged:
                    logger.warning("分片参数重复: %s, 后者覆盖前者", k)
                merged[k] = v
        return merged

    @classmethod
    def _agg_sha256(cls, shards: List[Dict[str, Any]]) -> str:
        """聚合多分片 hash → 作为该世代的整体 sha256 参与 chain_hash 链

        算法: sha256( sha256(part0.sha256|part1.sha256|...) )
        这样篡改任何单分片 → agg_sha 变化 → chain_hash 链断裂
        """
        import hashlib
        ordered = sorted(shards, key=lambda x: x["file"])
        joined = "|".join(s["sha256"] for s in ordered)
        mid = hashlib.sha256(joined.encode("utf-8")).hexdigest()
        return hashlib.sha256(mid.encode("utf-8")).hexdigest()

    @staticmethod
    def structural_fingerprint(weights: Dict[str, Any]) -> str:
        """[P912] 结构指纹（世代真增量第四查）：SHA256(sorted "key:shape" 串)。

        P883 三查（分片哈希异于上代 / trainable_component_count>0 / mtime 不冻结）
        无法区分两种"真增量"：①同结构纯权重微调；②SIOF grow 后的结构重排（key 集合/
        形状变化）。本第四查对每代 state_dict 的 key 集合 + 各 key 形状做轻量指纹：
          - 两代指纹相同 = 同结构纯权重增量（delta 语义正常）；
          - 两代指纹不同 = 结构发生 grow/shrink（P912 §2.2 delta 拼回需按 key 对齐，
            新区 key 基座无对应→全量补齐，缩维老 key→丢弃）。
        只取 key 名 + shape，不取权重值（不读数据张量内容，避免内存/IO 压力）。
        """
        import hashlib
        parts = []
        for k in sorted(weights.keys()):
            v = weights[k]
            shape = tuple(v.shape) if hasattr(v, "shape") else ()
            parts.append(f"{k}:{list(shape)}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


    def save_to_disk(self, directory: str,
                       storage_mode: str = "delta",
                       sparsity_threshold: float = 0.0,
                       delta_dtype: str = "float32") -> int:
        """将所有世代权重持久化到磁盘（防篡改 + 增量差异 + 自动分片）

        [P2-fix 2026-07-30] 安全加固: 每代权重记录 SHA256 + 文件大小 +
        精确 UTC 时间戳, manifest 采用 hash 链签名防止篡改/注入。
        [P3-fix 2026-07-30] 增量差异存储: 支持 delta 模式, 每代只保存
        与前一代的差异, 解决版本膨胀问题。
        [P4-fix 2026-07-30] 自动空间分片: 单代 > 500MB 时自动切多片
        safetensors, 每片独立 hash, 聚合 hash 参与 chain_hash 链 →
        篡改任何单分片都会被 chain_hash 拦截, 同时保留每片可独立校验。

        三维存储正交分解:
          时间维(世代):   gen1(完整基线) + gen2+(delta差异)
          空间维(分片):   单代 >500MB → 按参数字典序切 ≤500MB 片
          运行维(叠加):   加载时 基线+delta 重建 → blend 加权融合 → 整体态

        Args:
            directory: 目标目录路径
            storage_mode: "full"=每代保存完整权重; "delta"=gen1完整,
                          gen2+只保存 delta = gen_i - gen_{i-1}
            sparsity_threshold: delta 模式下, 只保存 |delta| > threshold
                                的参数(0=不稀疏, 全部保存)
            delta_dtype: delta 张量数据类型, "float32" 或 "float16"
                         float16 可进一步节省 50% 存储

        Returns:
            成功保存的世代数
        """
        import os
        import json
        import secrets

        os.makedirs(directory, exist_ok=True)

        chain_seed = secrets.token_hex(32)
        prev_chain = chain_seed

        manifest = {
            "version": "2.2",
            "storage_mode": storage_mode,
            "sparsity_threshold": sparsity_threshold,
            "delta_dtype": delta_dtype,
            "shard_mb": self.SHARD_MB,
            "blend_method": self._blend_method,
            "alpha_decay": self._alpha_decay,
            "max_generations": self._max_generations,
            "created_at": self._utc_timestamp(),
            "chain_seed": chain_seed,
            "generations": [],
        }

        saved_count = 0
        prev_weights = None  # 用于计算 delta
        total_delta_mb = 0.0
        total_full_mb = 0.0

        for gen_idx, gen in enumerate(self._generations):
            is_baseline = (gen_idx == 0) or (storage_mode == "full")
            prefix = (f"gen_{gen.generation:04d}"
                      if is_baseline
                      else f"gen_{gen.generation:04d}.delta")

            try:
                import torch

                # ── 准备要保存的数据 ──
                if is_baseline:
                    # 基线: 保存完整权重
                    sd_to_save = {}
                    for k, v in gen.weights.items():
                        if hasattr(v, 'detach'):
                            sd_to_save[k] = v.detach().cpu().clone()
                        elif hasattr(v, 'cpu'):
                            sd_to_save[k] = v.cpu()
                        else:
                            import numpy as np
                            if isinstance(v, np.ndarray):
                                sd_to_save[k] = torch.from_numpy(v)
                            else:
                                continue
                else:
                    # delta 模式: 计算 gen_i - gen_{i-1}
                    delta_dict = {}
                    n_skipped = 0
                    n_total = 0
                    for k, v in gen.weights.items():
                        n_total += 1
                        prev_v = prev_weights.get(k) if prev_weights else None
                        if prev_v is None:
                            # 新参数(之前没有), 保存完整值
                            if hasattr(v, 'detach'):
                                delta_dict[k] = v.detach().cpu().clone()
                            elif hasattr(v, 'cpu'):
                                delta_dict[k] = v.cpu()
                            continue

                        # 计算 delta
                        if hasattr(v, 'detach'):
                            curr = v.detach().cpu()
                        elif hasattr(v, 'cpu'):
                            curr = v.cpu()
                        else:
                            continue

                        if hasattr(prev_v, 'detach'):
                            prev = prev_v.detach().cpu()
                        elif hasattr(prev_v, 'cpu'):
                            prev = prev_v.cpu()
                        else:
                            delta_dict[k] = curr.clone()
                            continue

                        d = curr - prev

                        # 稀疏: 只保存变化超过阈值的参数
                        if sparsity_threshold > 0:
                            max_delta = d.abs().max().item()
                            if max_delta <= sparsity_threshold:
                                n_skipped += 1
                                continue  # 跳过未变化的参数

                        # dtype 转换
                        if delta_dtype == "float16":
                            d = d.to(torch.float16)

                        delta_dict[k] = d

                    sd_to_save = delta_dict
                    if sparsity_threshold > 0:
                        logger.debug("gen%d delta稀疏: %d/%d 参数跳过(变化<=%g)",
                                     gen.generation, n_skipped, n_total,
                                     sparsity_threshold)

                # ── [P4-fix] 自动分片保存 (单代>500MB自动切多片) ──
                try:
                    from safetensors.torch import save_file  # noqa: F401
                    use_sf = True
                except ImportError:
                    use_sf = False

                shards, n_tensors, total_size = self._shard_and_save(
                    sd_to_save, directory, prefix, use_safetensors=use_sf
                )

                # ── 安全元数据 ──
                # 分片聚合 hash: 任何单分片变化 → agg_sha 变化 → chain 断裂
                agg_sha = self._agg_sha256(shards)
                saved_at = self._utc_timestamp()

                # chain_hash = SHA256(prev_chain + agg_sha)
                import hashlib
                chain_hash = hashlib.sha256(
                    (prev_chain + agg_sha).encode("utf-8")
                ).hexdigest()
                prev_chain = chain_hash

                first_file = shards[0]["file"]
                # [P912] 结构指纹第四查：对整代完整权重(gen.weights)取 key+shape 指纹，
                # 与 delta 内容无关（delta 模式 sd_to_save 只是增量，指纹必须在全量上算）。
                struct_fp = self.structural_fingerprint(gen.weights)
                manifest["generations"].append({
                    "generation": gen.generation,
                    "phase": gen.phase,
                    "loss": gen.loss,
                    "alpha": gen.alpha,
                    "timestamp": gen.timestamp,
                    "file": first_file,           # 兼容旧逻辑: 指向首片
                    "is_baseline": is_baseline,
                    "sha256": agg_sha,            # 聚合 hash, 参与 chain
                    "size_bytes": total_size,     # 世代总大小
                    "n_tensors": n_tensors,       # 世代总 tensor 数
                    "structural_fingerprint": struct_fp,  # [P912] key+shape 结构指纹
                    "saved_at": saved_at,
                    "chain_hash": chain_hash,
                    "shards": shards,             # [P4-fix] 每片明细
                    "metadata": gen.metadata,
                })
                saved_count += 1

                # 统计存储大小
                mb = total_size / (1024 * 1024)
                if is_baseline:
                    total_full_mb += mb
                else:
                    total_delta_mb += mb

                # 更新 prev_weights 用于下一个 delta
                prev_weights = gen.weights

            except Exception as e:
                logger.warning("保存世代 g%d 失败: %s", gen.generation, e)

        # manifest_hash
        import hashlib
        manifest["manifest_hash"] = hashlib.sha256(
            (chain_seed + prev_chain).encode("utf-8")
        ).hexdigest()

        manifest_path = os.path.join(directory, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        # [P75] 孤儿文件清理：本目录中未被本次 manifest 引用的 gen_* 权重文件
        # 移入 _orphan/<时间戳>/（不删除，保留审计）。根因修复：save_to_disk
        # 覆盖重写 manifest，但从不清理旧文件 → 跨进程写入累积孤儿 → 下次
        # load_from_disk(strict_verify=True) 校验3 安全拦截（B1 复发根因）。
        # L8：清理异常仅 warning，不中断 save 主流程。
        try:
            _manifest_files: set = set()
            for _g in manifest["generations"]:
                for _s in (_g.get("shards") or [{"file": _g.get("file", "")}]):
                    if _s.get("file"):
                        _manifest_files.add(_s["file"])
                if _g.get("file"):
                    _manifest_files.add(_g["file"])
            _dir_files = set(os.listdir(directory))
            _orphan_files = [
                f for f in _dir_files
                if (f.startswith("gen_") and
                    (".safetensors" in f or ".pt" in f or ".nshard" in f)) and
                    f not in _manifest_files
            ]
            if _orphan_files:
                from datetime import datetime
                _orphan_dir = os.path.join(
                    directory, "_orphan", datetime.now().strftime("%Y%m%d_%H%M%S"))
                os.makedirs(_orphan_dir, exist_ok=True)
                for f in _orphan_files:
                    os.replace(os.path.join(directory, f),
                               os.path.join(_orphan_dir, f))
                logger.warning(
                    "CognitiveWeightStack 孤儿文件已隔离: %d 个 → %s（P75 防 B1 复发）",
                    len(_orphan_files), _orphan_dir)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("CognitiveWeightStack 孤儿清理跳过: %s", e)

        if storage_mode == "delta" and saved_count > 1:
            ratio = total_delta_mb / max(total_full_mb, 1e-9)
            logger.info(
                "CognitiveWeightStack 持久化(delta): %d/%d 世代 → %s | "
                "基线=%.2fMB delta总和=%.2fMB 压缩比=%.2fx",
                saved_count, len(self._generations), directory,
                total_full_mb, total_delta_mb, ratio)
        else:
            logger.info("CognitiveWeightStack 持久化(full): %d/%d 世代 → %s",
                         saved_count, len(self._generations), directory)
        return saved_count

    @classmethod
    def _load_generation_files(cls,
                               directory: str,
                               gen_info: Dict[str, Any],
                               storage_mode: str,
                               accumulated_weights: Optional[Dict[str, Any]],
                               strict_verify: bool) -> Tuple[
                                   Optional[Dict[str, Any]],
                                   Optional[Dict[str, Any]],
                                   bool]:
        """单代加载：分片校验 + 合并 + delta 重建（时空分片共享，2026-08-21）

        从 load_from_disk 逐代循环体抽取，供批量加载（load_from_disk）与
        真流式加载（stream_push_from_disk）共用——"不重造"。

        Returns:
            (weights, new_accumulated, aborted)
            weights: 已完成 delta 重建的完整权重（None=该代跳过）
            new_accumulated: delta 模式累积基线（每次更新为重建后权重）
            aborted: True=安全拦截（调用方应停止后续）
        """
        import os
        import torch

        is_baseline = gen_info.get("is_baseline", True)
        shards = gen_info.get("shards")
        gen_generation = gen_info.get("generation", -1)

        # 兼容旧 manifest (无 shards 字段, 单文件)
        if not shards:
            single_file = gen_info.get("file", "")
            if not single_file:
                logger.warning("g%d 既无 shards 也无 file 字段, 跳过",
                               gen_generation)
                return None, accumulated_weights, False
            shards = [{
                "file": single_file,
                "size_bytes": gen_info.get("size_bytes", 0),
                "sha256": gen_info.get("sha256", ""),
                "n_tensors": gen_info.get("n_tensors", 0),
            }]

        # 分片级: 存在性 + 大小 + SHA256 + tensor 数校验
        for sh in shards:
            fpath = os.path.join(directory, sh["file"])
            if not os.path.exists(fpath):
                logger.error("[安全拦截] g%d 缺少分片文件: %s",
                             gen_generation, sh["file"])
                return None, accumulated_weights, True

            exp_size = sh.get("size_bytes", 0)
            act_size = os.path.getsize(fpath)
            if exp_size and act_size != exp_size:
                msg = (f"g%d 分片 {sh['file']} 大小不匹配 "
                       f"(exp={exp_size}, act={act_size}) → 疑似追加")
                if strict_verify:
                    logger.error("[安全拦截] %s", msg)
                    return None, accumulated_weights, True
                logger.warning("[安全警告] %s", msg)

            exp_sha = sh.get("sha256", "")
            if exp_sha:
                act_sha = cls._sha256_file(fpath)
                if act_sha != exp_sha:
                    msg = (f"g%d 分片 {sh['file']} SHA256 不一致 "
                           f"(exp={exp_sha[:12]}..., act={act_sha[:12]}...) "
                           f"→ 分片内容被篡改/替换")
                    if strict_verify:
                        logger.error("[安全拦截] %s", msg)
                        return None, accumulated_weights, True
                    logger.warning("[安全警告] %s", msg)

        # 世代级聚合 hash 二次校验 (与 chain_hash 对应)
        expected_agg = gen_info.get("sha256", "")
        if expected_agg and len(shards) > 1:
            actual_agg = cls._agg_sha256(shards)
            if actual_agg != expected_agg:
                msg = (f"g%d 分片聚合 hash 与 manifest.agg_sha 不一致 "
                       f"→ 分片集合被增删/替换")
                if strict_verify:
                    logger.error("[安全拦截] %s", msg)
                    return None, accumulated_weights, True
                logger.warning("[安全警告] %s", msg)

        # 世代级: 大小总和 + tensor 总数
        total_exp_size = gen_info.get("size_bytes", 0)
        total_act_size = sum(
            os.path.getsize(os.path.join(directory, s["file"]))
            for s in shards
        )
        if total_exp_size and total_act_size != total_exp_size:
            msg = (f"g%d 世代总大小不匹配 (exp={total_exp_size}, "
                   f"act={total_act_size})")
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return None, accumulated_weights, True
            logger.warning("[安全警告] %s", msg)

        # 校验6: 时间戳合理性
        saved_at = gen_info.get("saved_at", "")
        if saved_at:
            try:
                from datetime import datetime, timezone
                saved_dt = datetime.strptime(
                    saved_at, "%Y-%m-%dT%H:%M:%S.%fZ"
                ).replace(tzinfo=timezone.utc)
                if saved_dt > datetime.now(timezone.utc):
                    msg = (f"时间戳异常! g{gen_generation} "
                           f"saved_at={saved_at} 在未来 → 疑似伪造")
                    if strict_verify:
                        logger.error("[安全拦截] %s", msg)
                        return None, accumulated_weights, True
                    logger.warning("[安全警告] %s", msg)
            except ValueError:
                logger.warning("时间戳格式异常: %s", saved_at)

        # 合并分片加载权重
        weights = cls._load_and_merge_shards(directory, shards)

        # 校验7: tensor 数量 (世代级总数)
        expected_n = gen_info.get("n_tensors", 0)
        actual_n = len(weights)
        if expected_n and actual_n != expected_n:
            msg = (f"tensor 数量不匹配! g{gen_generation} "
                   f"(expected={expected_n}, actual={actual_n})")
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return None, accumulated_weights, True
            logger.warning("[安全警告] %s", msg)

        # delta 重建
        if storage_mode == "delta" and not is_baseline:
            if accumulated_weights is None:
                logger.error("delta 文件在基线之前出现: g%d", gen_generation)
                return None, accumulated_weights, True

            reconstructed = {}
            for k, v in accumulated_weights.items():
                if k in weights:
                    delta_v = weights[k]
                    if delta_v.dtype == torch.float16:
                        delta_v = delta_v.float()
                    reconstructed[k] = v + delta_v
                else:
                    # delta 中未包含此参数(稀疏模式下未变化)
                    reconstructed[k] = v.clone()
            for k, v in weights.items():
                if k not in reconstructed:
                    reconstructed[k] = v.clone()

            weights = reconstructed

        return weights, weights, False

    @classmethod
    def load_from_disk(cls, directory: str,
                       strict_verify: bool = True) -> "CognitiveWeightStack":
        """从磁盘加载所有世代权重（完整性校验 + delta重建 + 分片合并）

        [P2-fix 2026-07-30] 安全加固: 加载时逐代校验 SHA256 + 文件大小 +
        chain_hash 链 + manifest_hash + 未知文件检测, 防止权重注入攻击。
        [P3-fix 2026-07-30] 增量差异重建: delta 模式下自动从基线 + delta
        逐层叠加重建完整权重。
        [P4-fix 2026-07-30] 分片合并加载: 当世代 >500MB 被切为多片时,
        自动合并分片, 并逐片校验 sha256/size/n_tensors, 未知分片拦截。

        Args:
            directory: 世代权重目录
            strict_verify: True=校验失败拒绝加载; False=仅警告

        Returns:
            重建的 CognitiveWeightStack 实例
        """
        import os
        import json
        import hashlib
        from datetime import datetime, timezone

        manifest_path = os.path.join(directory, "manifest.json")
        if not os.path.exists(manifest_path):
            logger.warning("manifest.json 不存在: %s", directory)
            return cls(max_generations=5)

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        chain_seed = manifest.get("chain_seed", "")
        gens_info = manifest.get("generations", [])
        storage_mode = manifest.get("storage_mode", "full")
        _ = manifest.get("sparsity_threshold", 0.0)

        # ── 校验1: manifest_hash 防篡改 ──
        expected_manifest_hash = manifest.get("manifest_hash", "")
        if gens_info:
            last_chain = gens_info[-1].get("chain_hash", "")
        else:
            last_chain = chain_seed
        actual_manifest_hash = hashlib.sha256(
            (chain_seed + last_chain).encode("utf-8")
        ).hexdigest()

        if expected_manifest_hash and expected_manifest_hash != actual_manifest_hash:
            msg = (f"manifest_hash 校验失败! manifest 已被篡改 "
                   f"(expected={expected_manifest_hash[:16]}..., "
                   f"actual={actual_manifest_hash[:16]}...)")
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return cls(max_generations=manifest.get("max_generations", 5))
            else:
                logger.warning("[安全警告] %s", msg)

        # ── 校验2: chain_hash 链完整性 (使用每代聚合 sha256) ──
        prev_chain = chain_seed
        verified_gens = []
        for i, gen_info in enumerate(gens_info):
            file_hash = gen_info.get("sha256", "")  # 多分片时是 agg_sha
            expected_chain = gen_info.get("chain_hash", "")
            actual_chain = hashlib.sha256(
                (prev_chain + file_hash).encode("utf-8")
            ).hexdigest()

            if expected_chain and actual_chain != expected_chain:
                msg = (f"chain_hash 链断裂! 世代 g{gen_info.get('generation')} "
                       f"可能被篡改或替换")
                if strict_verify:
                    logger.error("[安全拦截] %s", msg)
                    return cls(max_generations=manifest.get("max_generations", 5))
                else:
                    logger.warning("[安全警告] %s", msg)
                    break
            prev_chain = expected_chain
            verified_gens.append(gen_info)

        # ── 校验3: 未知文件检测 (含分片文件) ──
        manifest_files: set = set()
        for g in gens_info:
            shards = g.get("shards") or [{"file": g.get("file", "")}]
            for s in shards:
                if s.get("file"):
                    manifest_files.add(s["file"])
        # 兼容旧版: 如果 manifest 中没登记 shards 但登记了 file, 也加入
        for g in gens_info:
            f = g.get("file", "")
            if f:
                manifest_files.add(f)

        dir_files = set(os.listdir(directory)) if os.path.isdir(directory) else set()
        unknown_weight_files = [
            f for f in dir_files
            if (f.startswith("gen_") and
                (".safetensors" in f or ".pt" in f or ".nshard" in f)) and
                f not in manifest_files
        ]
        if unknown_weight_files:
            msg = (f"检测到未在 manifest 中登记的权重分片(疑似注入攻击): "
                   f"{unknown_weight_files}")
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return cls(max_generations=manifest.get("max_generations", 5))
            else:
                logger.warning("[安全警告] %s", msg)

        # ── 逐代加载 + 校验 + 分片合并 + delta重建 ──
        stack = cls(
            max_generations=manifest.get("max_generations", 5),
            blend_method=manifest.get("blend_method", "weighted_sum"),
            alpha_decay=manifest.get("alpha_decay", 0.8),
        )

        now_utc = datetime.now(timezone.utc)
        security_aborted = False
        accumulated_weights = None  # delta 模式下的累加基线

        for gen_info in verified_gens:
            # [时空分片 2026-08-21] 逐代处理复用共享 helper（与 stream_push_from_disk 同源）
            weights, accumulated_weights, aborted = cls._load_generation_files(
                directory, gen_info, storage_mode, accumulated_weights,
                strict_verify)
            if aborted:
                security_aborted = True
                break
            if weights is None:
                continue

            stack.push(
                weights=weights,
                phase=gen_info.get("phase", "unknown"),
                loss=gen_info.get("loss", 0.0),
                alpha=gen_info.get("alpha", 1.0),
                metadata=gen_info.get("metadata", {}),
            )

        if security_aborted and strict_verify:
            logger.error("[安全拦截] 检测到篡改, 拒绝加载整个世代堆栈 (0世代恢复)")
            return cls(max_generations=manifest.get("max_generations", 5))

        logger.info("CognitiveWeightStack 从磁盘恢复(已校验,%s): %d 世代 ← %s",
                     storage_mode, stack.size, directory)
        return stack

    @classmethod
    def stream_push_from_disk(cls,
                              directory: str,
                              strict_verify: bool = True,
                              compute_gradient: bool = True):
        """真流式 push（时空分片 Phase 1，2026-08-21）

        从磁盘逐代加载 → 增量 blend 累加 → 用后即弃：
          冷启动内存峰值 O(2·模型大小 + 1·累加器)（非 O(N·模型大小)），
          与世代数 N 无关。复用 _load_generation_files（与 load_from_disk 同源校验/重建）。

        Args:
            directory: 世代权重目录（save_to_disk 产物）
            strict_verify: True=校验失败拒绝；False=仅警告
            compute_gradient: True=保留相邻两代计算认知梯度（∇C=gen_n−gen_{n-1}）

        Yields:
            (gen_generation, {"blend": 当前blend, "gradient": {..}|None,
                              "count": 已累加代数, "total_alpha": 总权重和})
        """
        import os
        import json
        import hashlib

        manifest_path = os.path.join(directory, "manifest.json")
        if not os.path.exists(manifest_path):
            logger.warning("manifest.json 不存在: %s", directory)
            return

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        chain_seed = manifest.get("chain_seed", "")
        gens_info = manifest.get("generations", [])
        storage_mode = manifest.get("storage_mode", "full")

        # ── manifest_hash 防篡改 ──
        expected_manifest_hash = manifest.get("manifest_hash", "")
        last_chain = gens_info[-1].get("chain_hash", "") if gens_info else chain_seed
        actual_manifest_hash = hashlib.sha256(
            (chain_seed + last_chain).encode("utf-8")).hexdigest()
        if expected_manifest_hash and expected_manifest_hash != actual_manifest_hash:
            msg = "manifest_hash 校验失败! manifest 已被篡改"
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return
            logger.warning("[安全警告] %s", msg)

        # ── chain_hash 链完整性 ──
        prev_chain = chain_seed
        verified_gens = []
        for gi in gens_info:
            file_hash = gi.get("sha256", "")
            expected_chain = gi.get("chain_hash", "")
            actual_chain = hashlib.sha256(
                (prev_chain + file_hash).encode("utf-8")).hexdigest()
            if expected_chain and actual_chain != expected_chain:
                msg = f"chain_hash 链断裂! 世代 g{gi.get('generation')} 可能被篡改"
                if strict_verify:
                    logger.error("[安全拦截] %s", msg)
                    return
                logger.warning("[安全警告] %s", msg)
                break
            prev_chain = expected_chain
            verified_gens.append(gi)

        # ── 未知文件检测 ──
        manifest_files: set = set()
        for g in gens_info:
            for s in (g.get("shards") or [{"file": g.get("file", "")}]):
                if s.get("file"):
                    manifest_files.add(s["file"])
            if g.get("file"):
                manifest_files.add(g["file"])
        dir_files = set(os.listdir(directory)) if os.path.isdir(directory) else set()
        unknown = [
            f for f in dir_files
            if f.startswith("gen_") and
            (".safetensors" in f or ".pt" in f or ".nshard" in f) and
            f not in manifest_files
        ]
        if unknown:
            msg = f"未在 manifest 中登记的权重分片(疑似注入): {unknown}"
            if strict_verify:
                logger.error("[安全拦截] %s", msg)
                return
            logger.warning("[安全警告] %s", msg)

        # ── 真流式：逐代加载 → 增量累加 → 用后即弃 ──
        accumulator = IncrementalBlendAccumulator()
        accumulated_weights = None  # delta 重建基线（helper 内维护）
        prev_weights = None         # 梯度计算：保留前一代
        prev_grad = None            # 跨代方向余弦：保留前一梯度 ∇C_{gen_n-1}
        for gi in verified_gens:
            weights, accumulated_weights, aborted = cls._load_generation_files(
                directory, gi, storage_mode, accumulated_weights, strict_verify)
            if aborted:
                if strict_verify:
                    logger.error("[安全拦截] 流式加载中止（检测到篡改）")
                break
            if weights is None:
                continue

            alpha = float(gi.get("alpha", 1.0) or 1.0)
            accumulator.add(weights, alpha)

            grad = None
            if compute_gradient and prev_weights is not None:
                grad = {}
                for k, v in weights.items():
                    if k in prev_weights:
                        try:
                            grad[k] = (v.detach().float()
                                       - prev_weights[k].detach().float())
                        except Exception as e:
                            logger.warning("stream_push_from_disk 操作失败: %s", e)

            direction_cosine = None
            direction_state = "insufficient_gradients"
            if grad is not None and prev_grad is not None:
                direction_cosine = gradient_cosine(grad, prev_grad)
                direction_state = classify_direction_cosine(direction_cosine)
                if direction_state == "oscillation_regression":
                    logger.warning(
                        "认知坍塌预警（流式, 振荡回归）: 方向余弦=%.3f, 世代=%s",
                        direction_cosine, gi.get("generation", -1))
                else:
                    logger.info(
                        "认知方向健康（流式）: 方向余弦=%.3f, 状态=%s, 世代=%s",
                        direction_cosine, direction_state, gi.get("generation", -1))

            prev_weights = weights  # 覆盖旧代（旧代自然释放）
            prev_grad = grad        # 保留当前梯度供下次跨代方向余弦

            yield gi.get("generation", -1), {
                "blend": accumulator.blend(),
                "gradient": grad,
                "direction_cosine": direction_cosine,
                "direction_state": direction_state,
                "count": accumulator.count,
                "total_alpha": accumulator.total_alpha,
            }
