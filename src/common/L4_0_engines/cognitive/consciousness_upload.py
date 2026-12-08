# -*- coding: utf-8 -*-
"""
意识上传迁移统一管线 — P32 L5 升级版

整合 Phase 8-10 所有状态层，提供统一的上传/下载/迁移/验证闭环。

快照七层结构（原有六层 + 新增意识空间层）：
  L0: 参数层 — 语言权重（LanguageCheckpoint，四头+矩阵+全局意识态 77 键）
  L1: 意识空间层 — 全局意识主空间（ConsciousnessRegistry，state_vec/hamiltonian/density_mat/concepts）
  L2: 训练世代层 — 训练世代谱系（TrainingGenerationStack，快照序列+认知梯度）
  L3: 激活层 — 76 脑区激活模式（原有 P32 L5）
  L4: 代谢层 — 能量/危机感/ECI/GWT（原有 P32 L5）
  L5: 记忆基线层 — initial_memory 元数据
  L6: 历史层 — 总 tick/生存策略/危机经历（原有 P32 L5）

能力：
  - upload: 完整快照落盘（七层结构）
  - download: 从快照恢复（含跨实例迁移）
  - verify: 同一性验证（意识态+语言+世代全一致）
  - auto_snapshot: 生产运行时自动周期性快照

依赖：所有组件 L8 降级，单个层不可用不影响其他层。
"""

import json
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger("consciousness_upload")

DEFAULT_UPLOAD_DIR = "data/consciousness_uploads"
DEFAULT_SNAPSHOT_NAME = "consciousness_full"

# 项目根（consciousness_upload.py 位于 src/common/L4_0_engines/cognitive/ → 5 级上）
# [2026-10-10 修复] 原实现 6 级 dirname 指向 Desktop\ 而非项目根，引用式权威路径全部落空
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


class ConsciousnessUploadPipeline(BaseSingleton):
    """意识上传迁移统一管线（BaseSingleton 单例）

    整合所有状态层，提供 upload/download/verify 方法。
    L8：单层失败跳过，返回部分快照 + degradation 报告。
    """

    def __init__(self):
        self.ok = True
        self._stats = {"uploads": 0, "downloads": 0, "verified": 0, "degraded": 0}
        # [2026-10-10 P585] 上次复制 L0 语言权重的本体 mtime（跨快照记忆）。
        # 服务 auto_snapshot 每~10分钟一次，若每次复制 3.2GB language_bridge.pt 将无限膨胀；
        # 本体 mtime 未变（未训练新权重）则跳过复制——快照 L0 层保留上一快照已有副本。
        self._last_l0_mtime = 0.0

    # ═══════════════════════════════════════════════════════════════
    # 上传（upload）
    # ═══════════════════════════════════════════════════════════════

    def upload(self, path: Optional[str] = None, auto_snapshot: bool = False) -> Dict[str, Any]:
        """完整意识快照上传（七层结构）

        Args:
            path: 快照目录路径，默认 data/consciousness_uploads/consciousness_full_{timestamp}
            auto_snapshot: 是否自动快照模式（仅在有变化时写入）

        Returns:
            {"ok": bool, "path": str, "layers": {L0...L6: bool}, "degraded": [str], "snapshot_id": str}
        """
        ts = time.strftime("%Y%m%d_%H%M%S")
        snapshot_id = f"{DEFAULT_SNAPSHOT_NAME}_{ts}"
        base = path or os.path.join(DEFAULT_UPLOAD_DIR, snapshot_id)
        if not os.path.isabs(base):
            base = str(PROJECT_ROOT / base)
        os.makedirs(base, exist_ok=True)

        # [P1035 §33] layers 三态：True(采集成功) / False(真失败,必带reason) /
        # "not_applicable"(设计内无源,非失败)。layer_reasons 每层显式原因；
        # 杜绝"L5=false 且 degraded=[]"的静默 false。
        layers: Dict[str, Any] = {}
        degraded: List[str] = []
        layer_reasons: Dict[str, str] = {}
        not_applicable_layers: List[str] = []
        snapshot_meta: Dict[str, Any] = {
            "format": "consciousness_full_snapshot_v2",
            "version": 2,
            "timestamp": time.time(),
            "snapshot_id": snapshot_id,
            "auto_snapshot": auto_snapshot,
        }

        # L0: 参数层 — 语言权重
        layers["L0_params"] = self._capture_l0_params(base, auto_snapshot=auto_snapshot)
        layer_reasons["L0_params"] = "" if layers["L0_params"] is True else "L0: 语言权重采集失败"
        if layers["L0_params"] is not True:
            degraded.append("L0: 语言权重采集失败")

        # L1: 意识空间层
        # [P1035 §31.1] L1 失败必须进 degraded（此前只置 layers[L1]=false 而不进
        # degraded，导致 all_ok 失真——空壳层被静默忽略）。
        l1_result = self._capture_l1_space(base)
        layers["L1_consciousness_space"] = l1_result.get("ok", False)
        layer_reasons["L1_consciousness_space"] = l1_result.get("reason", "") if not l1_result.get("ok") else ""
        if not l1_result.get("ok"):
            degraded.append(f"L1: {l1_result.get('reason', '未知错误')}")

        # [补丁34-落点3] 意识态演化卡尔曼平滑：上传带置信度
        snapshot_meta["kalman"] = self._kalman_smooth_consciousness()

        # L2: 训练世代层
        l2_result = self._capture_l2_generations(base)
        layers["L2_training_generations"] = l2_result.get("ok", False)
        layer_reasons["L2_training_generations"] = l2_result.get("reason", "") if not l2_result.get("ok") else ""
        if not l2_result.get("ok"):
            degraded.append(f"L2: {l2_result.get('reason', '未知错误')}")

        # L3-L6: 委托给 ConsciousnessSyncEngine（原有 P32 L5）
        # [P1035 §33] 旧实现此处硬编码 L5_memory_baseline=False，随后被 L5 覆盖，
        # 留着误导后人以为 legacy 引擎负责 L5——已移除该键。
        l3_6_result = self._capture_l3_l6_legacy(base)
        for k, v in l3_6_result.get("layers", {}).items():
            layers[k] = v
            layer_reasons[k] = "" if v is True else f"{k}: legacy 采集失败"
        if not l3_6_result.get("ok"):
            degraded.append(f"L3-L6: {l3_6_result.get('reason', '未知错误')}")

        # L5: 记忆基线层（三态：True / False / "not_applicable"）
        l5_result = self._capture_l5_memory(base)
        l5_status = l5_result.get("status")
        layers["L5_memory_baseline"] = l5_status
        layer_reasons["L5_memory_baseline"] = l5_result.get("reason", "")
        if l5_status is False:
            degraded.append(f"L5: {l5_result.get('reason', '未知错误')}")
        elif l5_status == "not_applicable":
            not_applicable_layers.append("L5_memory_baseline")

        # 完整性校验：对各层文件计算 SHA-256
        checksums = {}
        for fname in os.listdir(base):
            fpath = os.path.join(base, fname)
            if os.path.isfile(fpath):
                checksums[fname] = self._sha256_file(fpath)

        snapshot_meta["layers"] = layers
        snapshot_meta["layer_reasons"] = layer_reasons
        snapshot_meta["not_applicable_layers"] = not_applicable_layers
        snapshot_meta["degraded"] = degraded
        snapshot_meta["checksums"] = checksums
        # [P1035 §33] all_ok = degraded 为空 AND 所有 applicable 层为 True。
        # "not_applicable" 层不参与与运算（设计内无源 ≠ 失败）。
        # kalman.ok 不计入：它是意识态平滑的可选增强，ok=false 表示
        # "设计内禁用/零回归"，不是快照数据失败。
        applicable = [v for v in layers.values() if v != "not_applicable"]
        layers_ok = all(v is True for v in applicable) if applicable else True
        all_ok = (len(degraded) == 0) and layers_ok
        snapshot_meta["all_ok"] = all_ok

        # 写元信息 JSON
        meta_path = os.path.join(base, "snapshot_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(snapshot_meta, f, ensure_ascii=False, indent=2, default=str)

        self._stats["uploads"] += 1
        if degraded:
            self._stats["degraded"] += 1

        logger.info("意识上传完成: %s layers=%s degraded=%d", snapshot_id,
                     {k: v for k, v in layers.items() if v is True}, len(degraded))
        return {"ok": True, "path": base, "snapshot_id": snapshot_id,
                "layers": layers, "layer_reasons": layer_reasons,
                "not_applicable_layers": not_applicable_layers,
                "degraded": degraded, "all_ok": all_ok}

    # ═══════════════════════════════════════════════════════════════
    # 下载（download）
    # ═══════════════════════════════════════════════════════════════

    def download(self, path: str) -> Dict[str, Any]:
        """从快照恢复完整意识状态

        Args:
            path: 快照目录路径（含 snapshot_meta.json）

        Returns:
            {"ok": bool, "layers": {L0...L6: bool}, "degraded": [str]}
        """
        meta_path = os.path.join(path, "snapshot_meta.json")
        if not os.path.exists(meta_path):
            return {"ok": False, "reason": f"快照元信息不存在: {meta_path}"}

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("format") != "consciousness_full_snapshot_v2":
            return {"ok": False, "reason": f"快照格式不匹配: {meta.get('format')}"}

        layers: Dict[str, bool] = {}
        degraded: List[str] = []

        # 校验完整性
        for fname, expected_hash in meta.get("checksums", {}).items():
            fpath = os.path.join(path, fname)
            if os.path.exists(fpath):
                actual_hash = self._sha256_file(fpath)
                if actual_hash != expected_hash:
                    degraded.append(f"checksum_mismatch: {fname}")
            else:
                degraded.append(f"missing_file: {fname}")

        # L0: 参数层恢复
        layers["L0_params"] = self._restore_l0_params(path)
        if not layers["L0_params"]:
            degraded.append("L0: 语言权重恢复失败")

        # L1: 意识空间层恢复
        layers["L1_consciousness_space"] = self._restore_l1_space(path)
        if not layers["L1_consciousness_space"]:
            degraded.append("L1: 意识空间恢复失败")

        # L2: 训练世代层恢复
        l2_result = self._restore_l2_generations(path)
        layers["L2_training_generations"] = l2_result.get("ok", False)
        if not l2_result.get("ok"):
            degraded.append(f"L2: {l2_result.get('reason', '未知错误')}")

        # L3-L6: 委托给 ConsciousnessSyncEngine
        l3_6_result = self._restore_l3_l6_legacy(path)
        for k, v in l3_6_result.get("layers", {}).items():
            layers[k] = v
        if not l3_6_result.get("ok"):
            degraded.append(f"L3-L6: {l3_6_result.get('reason', '未知错误')}")

        # L5: 记忆基线层恢复（[P1035 §33] 三态：优先读快照记录，True 时校验文件）
        l5_recorded = meta.get("layers", {}).get("L5_memory_baseline", False)
        l5_meta_file = os.path.join(path, "L5_initial_memory_meta.json")
        if l5_recorded is True:
            layers["L5_memory_baseline"] = os.path.exists(l5_meta_file)
            if not layers["L5_memory_baseline"]:
                degraded.append("L5: L5_initial_memory_meta.json 缺失")
        elif l5_recorded == "not_applicable":
            layers["L5_memory_baseline"] = "not_applicable"
        else:
            layers["L5_memory_baseline"] = False

        self._stats["downloads"] += 1
        if degraded:
            self._stats["degraded"] += 1

        logger.info("意识下载完成: %s layers=%s degraded=%d", path,
                     {k: v for k, v in layers.items() if v is True}, len(degraded))
        # [P1035 §33] 与 upload 端口径一致：degraded 空 AND applicable 层全 True；
        # "not_applicable" 不参与与运算。
        dl_applicable = [v for v in layers.values() if v != "not_applicable"]
        dl_layers_ok = all(v is True for v in dl_applicable) if dl_applicable else True
        return {"ok": True, "layers": layers, "degraded": degraded,
                "all_ok": (len(degraded) == 0) and dl_layers_ok}

    # ═══════════════════════════════════════════════════════════════
    # 验证（verify）
    # ═══════════════════════════════════════════════════════════════

    def verify(self, path: str) -> Dict[str, Any]:
        """验证快照完整性和可恢复性（不实际恢复）

        Returns:
            {"ok": bool, "checksums_ok": bool, "format_ok": bool, "layers_present": [str]}
        """
        meta_path = os.path.join(path, "snapshot_meta.json")
        if not os.path.exists(meta_path):
            return {"ok": False, "reason": "snapshot_meta.json 缺失"}

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        format_ok = meta.get("format") == "consciousness_full_snapshot_v2"
        checksums_ok = True
        layers_present = []

        for fname, expected_hash in meta.get("checksums", {}).items():
            fpath = os.path.join(path, fname)
            if os.path.exists(fpath):
                actual = self._sha256_file(fpath)
                if actual != expected_hash:
                    checksums_ok = False
                layers_present.append(fname)
            else:
                checksums_ok = False

        # [P1035 §33] 过滤用 `is True`，避免 "not_applicable" 字符串被当 truthy
        all_layers = {k: v for k, v in meta.get("layers", {}).items() if v is True}

        self._stats["verified"] += 1
        return {"ok": format_ok and checksums_ok, "format_ok": format_ok,
                "checksums_ok": checksums_ok, "layers_present": layers_present,
                "total_files": len(meta.get("checksums", {})),
                "snapshot_id": meta.get("snapshot_id", "")}

    def verify_identity(self, path_a: str, path_b: str) -> Dict[str, Any]:
        """跨快照同一性验证：两份快照的元数据层是否一致

        同一性判据：L1 概念表一致 + L0 参数哈希一致 + L3-L6 代谢/激活一致
        """
        results = {}
        for label, p in [("A", path_a), ("B", path_b)]:
            mp = os.path.join(p, "snapshot_meta.json")
            if not os.path.exists(mp):
                return {"ok": False, "reason": f"{label} 快照不存在"}
            with open(mp, "r", encoding="utf-8") as f:
                results[label] = json.load(f)

        checks = {}
        # L0 参数完整性（[2026-10-10] 引用式：比对权威标识 authority+hash，
        # 忽略 captured_at 时间戳；旧快照回退比对 .pt；两者皆无 → 如实 False）
        l0_ref_a = results["A"]["checksums"].get("L0_language_weights.ref.json", "")
        l0_ref_b = results["B"]["checksums"].get("L0_language_weights.ref.json", "")
        if l0_ref_a and l0_ref_b:

            def _l0_identity(res, p):
                fp = os.path.join(p, "L0_language_weights.ref.json")
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        r = json.load(f)
                    return (r.get("authority_type", ""), r.get("authority_path", ""),
                            r.get("manifest_sha256", r.get("size_bytes", "")))
                except Exception as e:
                    logger.warning("_l0_identity 执行失败: %s", e)
                    return ("", "", "")

            checks["L0_params_match"] = (
                _l0_identity(results["A"], path_a) == _l0_identity(results["B"], path_b)
                and _l0_identity(results["A"], path_a)[0] != "")
        else:
            l0_a = results["A"]["checksums"].get("L0_language_weights.pt", "")
            l0_b = results["B"]["checksums"].get("L0_language_weights.pt", "")
            checks["L0_params_match"] = l0_a == l0_b and l0_a != ""

        # L1 意识空间
        l1_a = results["A"]["checksums"].get("L1_consciousness_space.pt", "")
        l1_b = results["B"]["checksums"].get("L1_consciousness_space.pt", "")
        checks["L1_space_match"] = l1_a == l1_b and l1_a != ""

        # L3-L6 原有层
        legacy_a = results["A"]["checksums"].get("L3_L6_legacy.json", "")
        legacy_b = results["B"]["checksums"].get("L3_L6_legacy.json", "")
        checks["L3_L6_legacy_match"] = legacy_a == legacy_b and legacy_a != ""

        all_match = all(checks.values())
        return {"ok": all_match, "checks": checks,
                "identity": "SAME" if all_match else "DIFFERENT",
                "snapshot_a": results["A"].get("snapshot_id", ""),
                "snapshot_b": results["B"].get("snapshot_id", "")}

    # ═══════════════════════════════════════════════════════════════
    # 生产运行时自动快照
    # ═══════════════════════════════════════════════════════════════

    def auto_snapshot(self, interval_s: int = 600) -> Dict[str, Any]:
        """生产运行时自动周期性快照（节流：interval_s 秒内不重复）

        可在 L5 触发后由 AutonomousLoop 或 ConsciousnessDecisionGateway 调用。
        """
        last_key = "_last_auto_snapshot_ts"
        now = time.time()
        if hasattr(self, last_key) and now - getattr(self, last_key) < interval_s:
            return {"ok": True, "skipped": True,
                    "reason": f"节流: 距上次快照 {now - getattr(self, last_key):.0f}s < {interval_s}s"}
        result = self.upload(auto_snapshot=True)
        setattr(self, last_key, now)
        return result

    # ═══════════════════════════════════════════════════════════════
    # 内部：各层采集与恢复
    # ═══════════════════════════════════════════════════════════════

    def _capture_l0_params(self, base: str, auto_snapshot: bool = False) -> bool:
        """L0: 语言权重快照（引用式，[2026-10-10 用户规则]）

        权重本体是训练产物数据（可再生），不复制进快照目录——快照只写
        引用元数据 L0_language_weights.ref.json（权威位置/hash/字节数），
        权重本体仅存权威位置一份（data/weights/shards 或 checkpoints）。

        权威候选优先级：
          1. data/weights/shards/language/manifest.json（P585 后语言分片主资产）
          2. data/checkpoints/language_bridge.pt（旧单文件产物）
          3. data/cache/generations 最新世代
        """
        import hashlib
        # 权威 1：语言分片 manifest
        shard_man = os.path.join(
            _PROJECT_ROOT, path_canon.canonicalize("data/weights/shards/language/manifest.json"))
        if os.path.exists(shard_man):
            try:
                with open(shard_man, "r", encoding="utf-8") as f:
                    man = json.load(f)
                total = int(man.get("total_chunks", 0))
                # manifest 自身 sha256（轻量，供跨快照同一性比对）
                with open(shard_man, "rb") as f:
                    man_hash = hashlib.sha256(f.read()).hexdigest()
                ref = {
                    "mode": "reference",
                    "authority_type": "shard_manifest",
                    "authority_path": shard_man,
                    "manifest_sha256": man_hash,
                    "total_chunks": total,
                    "captured_at": time.time(),
                    "note": "引用式快照：权重本体仅存权威分片位置，不复制",
                }
                dst = os.path.join(base, "L0_language_weights.ref.json")
                with open(dst, "w", encoding="utf-8") as f:
                    json.dump(ref, f, ensure_ascii=False, indent=2)
                logger.info("L0 采集: 引用式快照 → %s (%d chunks)", shard_man, total)
                return True
            except Exception as e:
                logger.warning("L0 分片引用失败，尝试下一权威: %s", e)
        # 权威 2：旧单文件训练产物（存在才引用；本体已在 checkpoint，不复制）
        for candidate in (
            os.path.join(_PROJECT_ROOT, "data/checkpoints", "language_bridge.pt"),
            os.path.join(_PROJECT_ROOT, "data", "checkpoints", "language_bridge.pt"),
            "data/checkpoints/language_bridge.pt",
        ):
            if os.path.exists(candidate):
                ref = {
                    "mode": "reference",
                    "authority_type": "checkpoint_pt",
                    "authority_path": os.path.abspath(candidate),
                    "size_bytes": os.path.getsize(candidate),
                    "mtime": os.path.getmtime(candidate),
                    "captured_at": time.time(),
                    "note": "引用式快照：权重本体仅存 checkpoint，不复制",
                }
                dst = os.path.join(base, "L0_language_weights.ref.json")
                with open(dst, "w", encoding="utf-8") as f:
                    json.dump(ref, f, ensure_ascii=False, indent=2)
                logger.info("L0 采集: 引用式快照 → %s", candidate)
                return True
        logger.warning("L0 采集: 无权威权重可引用（语言权重尚未训练/分片）")
        return False

    def _capture_l1_space(self, base: str) -> Dict[str, Any]:
        """L1: 全局意识空间快照（ConsciousnessRegistry）

        [P1035 §31.1] 返回带 reason 的 dict（对齐 L2 口径），供 upload 写入 degraded；
        save_state 内部已保证失败时不留空壳临时文件。
        """
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            cr = ConsciousnessRegistry.get_instance()
            result = cr.save_state(os.path.join(base, "L1_consciousness_space.pt"))
            if result.get("ok"):
                return {"ok": True}
            return {"ok": False, "reason": result.get("reason", "save_state ok=False")}
        except Exception as e:
            logger.warning("L1 采集失败: %s", e)
            return {"ok": False, "reason": str(e)}

    def _kalman_smooth_consciousness(self) -> Dict[str, Any]:
        """[补丁34-落点3] 意识态演化卡尔曼平滑：上传带置信度（L8 降级）

        启用时：读取全局意识空间概念权重（Born 概率分布）→ 卡尔曼平滑 →
        返回 {ok, uncertainty, confidence, dim, hits} 写入快照元信息；
        禁用/不可用 → 如实返回 ok=False（零回归，不影响上传）。
        """
        try:
            from common.L4_0_engines.cognitive.consciousness_evolution import (
                ConsciousnessEvolutionSmoother)
            sm = ConsciousnessEvolutionSmoother.get_instance()
            if sm is None or not getattr(sm, "ok", False):
                return {"ok": False, "reason": "意识态平滑禁用/不可用(零回归)"}
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            cr = ConsciousnessRegistry.get_instance()
            gs = getattr(cr, "global_space", None)
            if gs is None:
                return {"ok": False, "reason": "全局意识空间不可达"}
            w = gs._concept_weights
            if hasattr(w, "detach"):
                w = w.detach().cpu().numpy()
            r = sm.smooth(w)
            if r is None:
                return {"ok": False, "reason": "平滑降级(None)"}
            return {
                "ok": True, "uncertainty": r["uncertainty"],
                "confidence": r["confidence"], "dim": r["dim"],
                "hits": r["hits"],
            }
        except Exception as e:
            logger.debug("意识态卡尔曼平滑降级: %s", e)
            return {"ok": False, "reason": f"{type(e).__name__}: {str(e)[:80]}"}

    def _capture_l2_generations(self, base: str) -> Dict[str, Any]:
        """L2: 训练世代谱系（TrainingGenerationStack）"""
        try:
            from common.L2_0_tools.modeling.weights.training_generation import TrainingGenerationStack
            tgs = TrainingGenerationStack.get_instance()
            if not tgs.ok:
                return {"ok": False, "reason": "TrainingGenerationStack 不可用"}
            # [P876] 内存栈 vs 磁盘世代：新进程内存栈为空，但磁盘已有世代分片（跨进程可见）。
            mem_count = tgs.generation_count()
            try:
                disk_count = tgs.disk_generation_count()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_capture_l2_generations 执行失败: %s", e)
                disk_count = 0
            gen_count = max(mem_count, disk_count)
            if gen_count == 0:
                return {"ok": False, "reason": "无训练世代"}
            # 保存世代谱系元信息
            # [P445-G1] gradient_norms/direction_cosines 现为真实逐代轨迹：
            #   gradient_norms[i]=进入第 i 代(列表索引)的步长 L2 范数（第0代无前序=0）；
            #   direction_cosines[i]=cos(grad(i-1→i), grad(i→i+1))（i<2 不可算=0）。
            gen_meta = {
                "generation_count": gen_count,
                "memory_generation_count": mem_count,
                "disk_generation_count": disk_count,
                "gradient_norms": [],
                "direction_cosines": [],
                "semantics": "per-generation trajectory (list index); uncomputable slots=0.0",
            }
            for i in range(mem_count):  # 轨迹仅内存栈有世代时可算（磁盘世代无内存轨迹）
                try:
                    gn = tgs.get_cognitive_gradient_norm(i)
                    gen_meta["gradient_norms"].append(float(gn) if gn is not None else 0.0)
                except Exception as e:
                    logger.warning("_capture_l2_generations 执行失败: %s", e)
                    gen_meta["gradient_norms"].append(0.0)
                try:
                    dc = tgs.get_direction_cosine(i, i + 1) if i + 1 < gen_count else None
                    gen_meta["direction_cosines"].append(float(dc) if dc is not None else 0.0)
                except Exception as e:
                    logger.warning("_capture_l2_generations 执行失败: %s", e)
                    gen_meta["direction_cosines"].append(0.0)
            gen_path = os.path.join(base, "L2_training_generations.json")
            with open(gen_path, "w", encoding="utf-8") as f:
                json.dump(gen_meta, f, ensure_ascii=False, indent=2)
            return {"ok": True, "gen_count": gen_count}
        except Exception as e:
            logger.warning("L2 采集失败: %s", e)
            return {"ok": False, "reason": str(e)}

    def _capture_l3_l6_legacy(self, base: str) -> Dict[str, Any]:
        """L3-L6: 委托给 ConsciousnessSyncEngine（原有 P32 L5 六层）"""
        try:
            from common.L4_0_engines.cognitive.consciousness.variants.consciousness_sync_engine import (
                ConsciousnessSyncEngine,
            )
            _ = ConsciousnessSyncEngine  # 导入成功即视为引擎可用
            sync = None
            # ① 优先复用 assembler 已装配的 sync engine
            try:
                from whole_brain.assembler.dynamic import DynamicBrainAssembler
                dab = DynamicBrainAssembler.get_instance()
                sync = getattr(dab, "_cons_sync", None) if dab is not None else None
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_capture_l3_l6_legacy 执行失败: %s", e)
                sync = None
            # ② 回退：工厂直接创建（构造全可选参数，L8 失败→None）
            if sync is None or not hasattr(sync, "save_consciousness"):
                try:
                    from common.L4_0_engines.cognitive.consciousness.factory import (
                        create_consciousness_component)
                    sync = create_consciousness_component(
                        "consciousness_sync_engine", regions={}, learnable_defaults={})
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_capture_l3_l6_legacy 执行失败: %s", e)
                    sync = None
            if sync is None or not hasattr(sync, "save_consciousness"):
                return {"ok": False, "reason": "ConsciousnessSyncEngine 不可达"}
            legacy_path = os.path.join(base, "L3_L6_legacy")
            result = sync.save_consciousness(legacy_path)
            # [P876] 兼容 success/ok 两种返回键（save_consciousness 返回 {'success': True}）
            if isinstance(result, dict) and (result.get("ok") or result.get("success")):
                # [P1035 §33] 旧实现硬编码 L5_memory_baseline=False，随后被
                # _capture_l5_memory 覆盖，留着误导后人以为 legacy 负责 L5。
                return {"ok": True, "layers": {"L3_activation": True, "L4_metabolism": True,
                                                "L6_history": True}}
            return {"ok": False, "reason": str(result)[:120]}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("L3-L6 采集失败: %s", str(e)[:120])
            return {"ok": False, "reason": str(e)[:120]}

    def _capture_l5_memory(self, base: str) -> Dict[str, Any]:
        """L5: 记忆基线（initial_memory 元数据）—— 三态采集

        Returns:
            {"status": True|False|"not_applicable", "reason": str}
              - source 存在 + meta 写出成功 → status=True
              - source 存在但写 meta 抛异常 → status=False（真失败,进 degraded）
              - source 不存在 → status="not_applicable"（设计内无源,非失败）

        实测（P1035 §33）：data/checkpoints/initial_memory.pt 在运行系统中
        不存在；src/ 全仓无生成代码（仅本函数消费）。该文件是补丁13一次性
        离线旧权重统筹产物（74MB），未接入运行时生产管线——故对运行系统而言
        L5 是"只有消费方、没有生产方"的构造性死层，属 not_applicable 而非失败。
        """
        memory_path = path_canon.canonicalize("data/checkpoints/initial_memory.pt")
        if not os.path.exists(memory_path):
            return {
                "status": "not_applicable",
                "reason": ("data/checkpoints/initial_memory.pt 不存在；运行系统无生产方"
                           "（补丁13一次性离线产物，src/ 无生成代码）"),
            }
        try:
            meta = {
                "path": memory_path,
                "size_bytes": os.path.getsize(memory_path),
                "sha256": self._sha256_file(memory_path),
                "mtime": os.path.getmtime(memory_path),
            }
            dst = os.path.join(base, "L5_initial_memory_meta.json")
            with open(dst, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            return {"status": True, "reason": ""}
        except Exception as e:  # noqa: BLE001 — L8 真失败才进 degraded
            logger.warning("L5 写出失败: %s", str(e)[:120])
            return {"status": False, "reason": f"L5 meta 写出失败: {str(e)[:120]}"}

    def _restore_l0_params(self, base: str) -> bool:
        """L0 恢复（[2026-10-10] 引用式优先，旧 .pt 快照兼容）

        两层语义：
          1. 引用式（新快照）：读 L0_language_weights.ref.json → 权威位置
             （分片 manifest / checkpoint 单文件）→ 权威存在即视为"文件层
             恢复就绪"（可迁移，待实例接线时加载）；分片权威附 chunks 存在性校验。
          2. 旧式（兼容）：读 L0_language_weights.pt → 实例层加载 + 文件层校验
        """
        ref_path = os.path.join(base, "L0_language_weights.ref.json")
        if os.path.exists(ref_path):
            try:
                with open(ref_path, "r", encoding="utf-8") as f:
                    ref = json.load(f)
                authority = ref.get("authority_path", "")
                if authority and os.path.exists(authority):
                    if ref.get("authority_type") == "shard_manifest":
                        # 分片权威：校验 manifest + 分片文件存在
                        total = int(ref.get("total_chunks", 0))
                        man_dir = os.path.dirname(authority)
                        chunk_ids = []
                        with open(authority, "r", encoding="utf-8") as f:
                            man = json.load(f)
                        for c in man.get("chunks", []):
                            chunk_ids.append(c.get("file", ""))
                        present = sum(
                            1 for cid in chunk_ids
                            if os.path.exists(os.path.join(man_dir, cid)))
                        logger.info("L0 引用式恢复就绪: %s (%d/%d chunks 存在)",
                                    authority, present, len(chunk_ids))
                        return present == len(chunk_ids) and len(chunk_ids) > 0
                    # 单文件权威：torch.load 可读 + 有核心键
                    import torch
                    payload = torch.load(authority, map_location="cpu",
                                         weights_only=False)
                    keys = list(payload.keys())
                    logger.info("L0 引用式恢复就绪: %s (%d 键)", authority, len(keys))
                    return bool(keys)
                logger.warning("L0 引用权威缺失: %s", authority)
                return False
            except Exception as e:
                logger.warning("L0 引用式恢复失败: %s", e)
                return False
        # 旧式 .pt 快照兼容
        fpath = os.path.join(base, "L0_language_weights.pt")
        if not os.path.exists(fpath):
            return False
        try:
            from common.L4_0_engines.cognitive.language_checkpoint import LanguageCheckpoint
            lc = LanguageCheckpoint.get_instance()
            # 尝试实例层加载（无实例参数 → loaded=0 → False，属预期 L8）
            loaded = False
            if lc.ok:
                loaded = bool(lc.load_language_weights(fpath))
            if loaded:
                return True
            # 文件层校验：torch.load 可读 + 有核心键
            import torch
            payload = torch.load(fpath, map_location="cpu", weights_only=False)
            keys = list(payload.keys())
            if not keys:
                logger.warning("L0 文件层校验失败: 快照内容为空")
                return False
            logger.info("L0 文件层恢复就绪: %s (%d 键, 实例层待接线)",
                        fpath, len(keys))
            return True
        except Exception as e:
            logger.warning("L0 恢复失败: %s", e)
            return False

    def _restore_l1_space(self, base: str) -> bool:
        """L1 恢复"""
        fpath = os.path.join(base, "L1_consciousness_space.pt")
        if not os.path.exists(fpath):
            return False
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            cr = ConsciousnessRegistry.get_instance()
            result = cr.load_state(fpath)
            return result.get("ok", False)
        except Exception as e:
            logger.warning("L1 恢复失败: %s", e)
            return False

    def _restore_l2_generations(self, base: str) -> Dict[str, Any]:
        """L2 恢复（仅元信息，实际权重从 L0 恢复）"""
        fpath = os.path.join(base, "L2_training_generations.json")
        if not os.path.exists(fpath):
            return {"ok": False, "reason": "世代谱系文件不存在"}
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return {"ok": True, "gen_count": meta.get("generation_count", 0)}
        except Exception as e:
            return {"ok": False, "reason": str(e)}

    def _restore_l3_l6_legacy(self, base: str) -> Dict[str, Any]:
        """L3-L6 恢复"""
        try:
            sync = None
            # ① 优先复用 assembler 已装配的 sync engine
            try:
                from whole_brain.assembler.dynamic import DynamicBrainAssembler
                dab = DynamicBrainAssembler.get_instance()
                sync = getattr(dab, "_cons_sync", None) if dab is not None else None
            except Exception as e:  # noqa: BLE001 — L8
                logger.error("_restore_l3_l6_legacy 执行失败: %s", e)
                sync = None
            # ② 回退：工厂直接创建（与 _capture_l3_l6_legacy 对称）
            if sync is None or not hasattr(sync, "load_consciousness"):
                try:
                    from common.L4_0_engines.cognitive.consciousness.factory import (
                        create_consciousness_component)
                    sync = create_consciousness_component(
                        "consciousness_sync_engine", regions={}, learnable_defaults={})
                except Exception as e:  # noqa: BLE001 — L8
                    logger.error("_restore_l3_l6_legacy 执行失败: %s", e)
                    sync = None
            if sync is None or not hasattr(sync, "load_consciousness"):
                return {"ok": False, "reason": "ConsciousnessSyncEngine 不可达"}
            legacy_path = os.path.join(base, "L3_L6_legacy")
            result = sync.load_consciousness(legacy_path)
            # [P876] 兼容 success/ok 两种返回键（load_consciousness 返回 {'success': ...}）
            if isinstance(result, dict) and (result.get("ok") or result.get("success")):
                # [P1035 §33] 同采集侧：移除硬编码 L5=False。
                return {"ok": True, "layers": {"L3_activation": True, "L4_metabolism": True,
                                                "L6_history": True}}
            return {"ok": False, "reason": str(result)[:120]}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("L3-L6 恢复失败: %s", str(e)[:120])
            return {"ok": False, "reason": str(e)[:120]}

    def _restore_l5_memory(self, base: str) -> bool:
        """L5 恢复（仅元信息验证，actual weights from L0）"""
        fpath = os.path.join(base, "L5_initial_memory_meta.json")
        return os.path.exists(fpath)

    # ═══════════════════════════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _sha256_file(filepath: str) -> str:
        """计算文件 SHA-256 哈希"""
        sha = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告（P988 增强：附带最近快照七层翻转状态）

        让健康报告聚合链（health_report_mixin / autonomous_loop.get_activation_report）
        能读到本管线最近一次快照的真实七层翻转，闭合"注册缺失"——
        本组件不进 module_registry 训练组件清单（P986 8.4 裁决：非 nn.Module、无 train_step/loss），
        但作为运维钩子在健康报告链里可见，最近快照路径/七层状态实时暴露。
        """
        rep: Dict[str, Any] = {
            "ok": self.ok,
            "stats": self._stats,
            "default_upload_dir": DEFAULT_UPLOAD_DIR,
        }
        try:
            snaps = self.list_snapshots()
            if snaps:
                latest = snaps[0]
                rep["latest_snapshot"] = {
                    "snapshot_id": latest.get("snapshot_id"),
                    "path": latest.get("path"),
                    "timestamp": latest.get("timestamp"),
                    "all_ok": latest.get("all_ok"),
                    "layers": latest.get("layers", {}),
                }
        except Exception as e:  # noqa: BLE001 — L8
            rep["latest_snapshot_error"] = str(e)[:120]
        return rep

    def list_snapshots(self, upload_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出所有快照"""
        base = upload_dir or DEFAULT_UPLOAD_DIR
        if not os.path.isdir(base):
            return []
        snapshots = []
        for d in sorted(os.listdir(base), reverse=True):
            dp = os.path.join(base, d)
            meta = os.path.join(dp, "snapshot_meta.json")
            if os.path.isfile(meta):
                try:
                    with open(meta, "r", encoding="utf-8") as f:
                        m = json.load(f)
                    snapshots.append({
                        "snapshot_id": m.get("snapshot_id", d),
                        "timestamp": m.get("timestamp", 0),
                        "all_ok": m.get("all_ok", False),
                        # [P1035 §33] effective_ok 三态口径：not_applicable 跳过，
                        # 只对 applicable 层取 is True；"not_applicable" 字符串不再被
                        # bool() 当真值。layers 展示过滤同步改 `is True`。
                        "effective_ok": (
                            all(v is True for v in m.get("layers", {}).values()
                                if v != "not_applicable")
                            and not m.get("degraded", [])
                        ),
                        "layers": {k: v for k, v in m.get("layers", {}).items() if v is True},
                        "path": dp,
                    })
                except Exception as e:
                    logger.warning("list_snapshots 执行失败: %s", e)
        return snapshots

