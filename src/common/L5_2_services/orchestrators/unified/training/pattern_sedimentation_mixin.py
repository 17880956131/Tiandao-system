# -*- coding: utf-8 -*-
"""PatternSedimentationMixin — 规律涌现→入库 生产采集点 + 状态机生产驱动 + 记忆持久层（P992）

创建背景：
    P991 交付了 configs/model/pattern_sedimentation.yaml（9 字段 schema + 三查判据
    reproduction_count_min=3 / stable_window_min=3 / anti_fake_required=true + 4 态状态机
    candidate→three_check_passed→queued_for_stamp→stamped），但当时 _meta.status=registered
    生产零启用、仅有 tmp 隔离探针。本 Mixin 把 P991 机制推进到活性链第⑦层「生产有效」：
    在真实训练推理循环的汇聚点（UnifiedTrainingOrchestrator.train_step 尾）采集窗口统计，
    按 schema 生成规律候选、按 yaml 判据驱动状态机迁移、写入 sqlite 记忆持久层。

挂点与汇聚语义（P992）：
    - 挂点：UnifiedTrainingOrchestrator.train_step 尾（return result 前），每步真实训练、
      已有 P866-P4 内存门；UTS 自主循环（system.py unified_train_step）最终也落此 train_step，
      故一处挂点覆盖两条训练路径。
    - 窗口：每 window_steps 个真实（非跳过）训练步聚合一次；缓冲只存标量（float），
      不持有张量（规则W 内存红线：buffer 长度 ≤ window_steps，无大对象）。

禁假红线（规则X v3.7 数据真实性 + v3.8 活性链「活着≠有效」）：
    - 候选 content_hash 只从窗口真实统计量派生「语义骨架」（去时间戳/去原始数值抖动）；
    - source 必须填真实来源指针（orchestrator + 步号区间），否则 anti_fake_marker=False；
    - 窗口数据源不可用/真实步数不足 → 如实写 window_log「无候选」并留痕，
      禁止 randn/缓存回放/合成数据冒充涌现。

状态机诚实边界（P992）：
    - 生产侧只驱动 candidate→three_check_passed→queued_for_stamp；
    - queued→stamped 由蒸馏链（并行子任务 P392/P518/P911 路径）完成后调用
      mark_stamped() 显式登记；本线不自动假盖章，queued 候选 distill_note 标注
      registered_pending_distill_path（诚实）。

合规边界（P145/P168/P363）：
    - 不建独立模块/训练器/验证脚本；本 Mixin 为类扩展，主类多继承挂接；
    - 配置全部走 config_router load_yaml_config('pattern_sedimentation')，不硬编码；
    - 持久层为 Mixin 内部轻量 sqlite 类（复用 GraphStorage 同模式：WAL+RLock+项目根解析），
      不新建独立存储模块文件。

P993 蒸馏执行链最小接入（queued_for_stamp → stamped 的 loss 对齐侧）：
    - _compute_pattern_distill_loss：从 patterns.db 中 queued_for_stamp 候选取锚，
      锚向量 = 语义骨架 SHA256 → 确定性归一化向量（推断实现，诚实标注；真实规律行为
      模式向量留后续）；目标表示取 outputs[unified_latent] 或 outputs[standard_hidden_states]，
      键存在且维度匹配才对齐，否则降级零 loss；
    - 辅助 loss = MSE(目标表示, 锚.mean.detach()) × w_anchor，累进进训练总 loss（P392 ×0.1 模式）；
      锚必 detach（P0-2：loss 有 grad_fn，锚不反传）；
    - 生产当前 0 候选 → 无锚 → 蒸馏 loss 恒 0、零开销降级（就绪但无锚为预期状态）。

作者：天道系统专项子代理 | 生成日期：2026-11-03（P992 接线 / P993 蒸馏接入同日）
      模型版本不可见（规则U，禁止编造模型名）
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

_log = logging.getLogger("unified_orch.pattern_sedimentation")

# 项目根：本文件位于 src/common/L5_2_services/orchestrators/unified/training/
# parents[0..5]=training/unified/orchestrators/L5_2_services/common/src → parents[6]=仓库根
_PROJECT_ROOT = Path(__file__).resolve().parents[6]

_CST = timezone(timedelta(hours=8))  # ISO8601 本地时间戳（与 P991 示例 +08:00 对齐）


def _now_iso() -> str:
    return datetime.now(_CST).isoformat(timespec="seconds")


class _PatternSqliteStore:
    """轻量 sqlite 记忆持久层（复用 GraphStorage 同模式：WAL + RLock + 相对路径解析到项目根）。

    表 patterns：9 字段 schema + 状态机字段 + check_records(JSON) + 审计辅助列。
    表 window_log：逐窗口留痕（含「无候选」窗口），供审计回溯（规则X 留痕精神）。
    """

    def __init__(self, db_path: str):
        def _resolve(p: str) -> str:
            return str(p) if os.path.isabs(p) else str(_PROJECT_ROOT / p)

        self._db_path = _resolve(db_path)
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS patterns (
                    pattern_id TEXT PRIMARY KEY,
                    content_hash TEXT UNIQUE NOT NULL,
                    content_skeleton TEXT DEFAULT '',
                    source TEXT DEFAULT '',
                    first_seen_time TEXT DEFAULT '',
                    reproduction_count INTEGER DEFAULT 0,
                    window_span INTEGER DEFAULT 0,
                    anti_fake_marker INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'candidate',
                    check_records TEXT DEFAULT '[]',
                    last_seen_window TEXT DEFAULT '',
                    distill_note TEXT DEFAULT '',
                    updated_at REAL DEFAULT 0
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS window_log (
                    window_id TEXT PRIMARY KEY,
                    check_time TEXT DEFAULT '',
                    n_real INTEGER DEFAULT 0,
                    stats_json TEXT DEFAULT '{}',
                    candidates_detected TEXT DEFAULT '[]',
                    outcome TEXT DEFAULT ''
                )
            """)
            self._conn.commit()

    def get_by_hash(self, content_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM patterns WHERE content_hash=?", (content_hash,))
            row = cur.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cur.description]
        rec = dict(zip(cols, row))
        try:
            rec["check_records"] = json.loads(rec.get("check_records") or "[]")
        except json.JSONDecodeError:
            rec["check_records"] = []
        return rec

    def upsert_candidate(self, rec: Dict[str, Any]) -> None:
        """按 content_hash upsert；reproduction_count/window_span 由调用方算好传入。"""
        with self._lock:
            self._conn.execute("""
                INSERT INTO patterns
                    (pattern_id, content_hash, content_skeleton, source, first_seen_time,
                     reproduction_count, window_span, anti_fake_marker, status,
                     check_records, last_seen_window, distill_note, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(content_hash) DO UPDATE SET
                    reproduction_count=excluded.reproduction_count,
                    window_span=excluded.window_span,
                    status=excluded.status,
                    check_records=excluded.check_records,
                    last_seen_window=excluded.last_seen_window,
                    distill_note=excluded.distill_note,
                    source=excluded.source,
                    updated_at=excluded.updated_at
            """, (
                rec["pattern_id"], rec["content_hash"], rec.get("content_skeleton", ""),
                rec["source"], rec["first_seen_time"], int(rec["reproduction_count"]),
                int(rec["window_span"]), 1 if rec["anti_fake_marker"] else 0,
                rec["status"], json.dumps(rec["check_records"], ensure_ascii=False),
                rec["last_seen_window"], rec.get("distill_note", ""), time.time(),
            ))
            self._conn.commit()

    def write_window_log(self, window_id: str, n_real: int, stats: Dict[str, Any],
                         candidates: List[str], outcome: str) -> None:
        with self._lock:
            self._conn.execute("""
                INSERT OR REPLACE INTO window_log
                    (window_id, check_time, n_real, stats_json, candidates_detected, outcome)
                VALUES (?,?,?,?,?,?)
            """, (
                window_id, _now_iso(), int(n_real),
                json.dumps(stats, ensure_ascii=False),
                json.dumps(candidates, ensure_ascii=False), outcome,
            ))
            self._conn.commit()

    def list_queued_skeletons(self) -> List[str]:
        """P993：取所有 queued_for_stamp 候选的语义骨架（蒸馏锚来源）。"""
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT content_skeleton FROM patterns WHERE status='queued_for_stamp'")
                return [r[0] for r in cur.fetchall() if r[0]]
        except Exception:  # noqa: BLE001
            return []


class PatternSedimentationMixin:
    """规律沉淀生产采集 Mixin：窗口聚合真实运行统计 → 候选 → 状态机 → sqlite 持久层。"""

    # ── 装配入口（由 UnifiedTrainingOrchestrator.__init__ 调用）──
    def _init_pattern_sedimentation(self, _cfg: Any) -> None:
        """加载 pattern_sedimentation.yaml production 段；禁用/加载失败则安全关闭（零回归）。"""
        self._ps_enabled = False
        self._ps_store = None
        self._ps_window: List[Dict[str, float]] = []
        self._ps_cfg: Dict[str, Any] = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            full = load_yaml_config("pattern_sedimentation", required=False) or {}
            prod = (full.get("production") or {})
            self._ps_cfg = prod
            self._criteria = full.get("sedimentation_criteria") or {}
            if not bool(prod.get("enabled", False)):
                _log.info("[P992] pattern_sedimentation.production.enabled=false，采集关闭")
                return
            self._ps_enabled = True
            self._ps_window_steps = int(prod.get("window_steps", 20))
            self._ps_min_real = int(prod.get("min_real_steps", 10))
            det = prod.get("detection") or {}
            self._ps_plateau_cv = float(det.get("plateau_cv_threshold", 0.05))
            self._ps_coh_band = float(det.get("coherence_band_width", 0.10))
            db_path = (prod.get("storage") or {}).get("db_path",
                                                      "data/patterns/patterns.db")
            self._ps_store = _PatternSqliteStore(db_path)
            # [P993] 蒸馏执行链配置（无锚时零开销降级）
            distill = prod.get("distill") or {}
            self._ps_distill_enabled = bool(distill.get("enabled", False))
            self._ps_anchor_dim = int(distill.get("anchor_dim", 128))
            self._ps_w_anchor = float(distill.get("w_anchor", 0.1))
            self._ps_anchor_ttl = int(distill.get("anchor_cache_ttl_steps", 50))
            self._ps_target_keys = list(distill.get(
                "target_keys", ["unified_latent", "standard_hidden_states"]))
            self._ps_anchor_cache: Optional[List[Any]] = None
            self._ps_anchor_cache_step = -10 ** 9
            _log.info("[P992] 规律沉淀采集启用: window_steps=%d db=%s",
                      self._ps_window_steps, db_path)
            _log.info("[P993] 蒸馏辅助 loss: enabled=%s anchor_dim=%d w=%.3f",
                      self._ps_distill_enabled, self._ps_anchor_dim, self._ps_w_anchor)
        except Exception as e:  # noqa: BLE001 — 自护：配置异常绝不影响训练主流程
            self._ps_enabled = False
            _log.warning("[P992] 初始化失败，采集关闭: %s", e)

    # ── 每步采集（train_step 尾调用）──
    def _pattern_sedimentation_on_step(self, result: Dict[str, Any],
                                       coherence: float, entropy: float,
                                       purity: float) -> None:
        """缓冲真实训练步标量；攒满一个窗口即触发窗口核验。全自护不抛。"""
        if not self._ps_enabled or self._ps_store is None:
            return
        try:
            self._ps_window.append({
                "step": float(result.get("step", 0)),
                "total_loss": float(result.get("total_loss", 0.0) or 0.0),
                "lm_loss": float(result.get("lm_loss", 0.0) or 0.0),
                "coherence": float(coherence),
                "entropy": float(entropy),
                "purity": float(purity),
            })
            if len(self._ps_window) >= self._ps_window_steps:
                self._run_pattern_window()
        except Exception as e:  # noqa: BLE001
            _log.debug("[P992] 步采集异常: %s", e)

    # ── 窗口核验 + 候选派生 + 状态机驱动 ──
    def _run_pattern_window(self) -> None:
        buf = self._ps_window
        self._ps_window = []  # 立即重置，防止异常路径堆积（规则W）
        n = len(buf)
        start_step = int(buf[0]["step"]) if buf else 0
        end_step = int(buf[-1]["step"]) if buf else 0
        window_id = f"win[{start_step},{end_step}]"

        losses = [b["total_loss"] for b in buf]
        cohs = [b["coherence"] for b in buf]
        stats = {
            "n": n,
            "loss_mean": round(sum(losses) / n, 6) if n else 0.0,
            "coh_mean": round(sum(cohs) / n, 6) if n else 0.0,
        }
        # 真实步数不足 → 诚实留痕「无候选」，不合成（规则X）
        if n < self._ps_min_real:
            self._ps_store.write_window_log(
                window_id, n, stats, [], "no_real_data_enough")
            return

        mean = stats["loss_mean"]
        var = sum((x - mean) ** 2 for x in losses) / n
        std = var ** 0.5
        cv = (std / abs(mean)) if mean not in (0.0, 0) else float("inf")
        coh_span = (max(cohs) - min(cohs)) if cohs else 0.0
        stats.update({"loss_std": round(std, 6), "loss_cv": round(cv, 6),
                      "coh_span": round(coh_span, 6)})

        # 从真实统计量派生语义骨架（不写原始数值进 hash，只写判定规则骨架）
        skeletons: List[str] = []
        if cv < self._ps_plateau_cv and mean > 0:
            skeletons.append(f"total_loss|plateau|cv<{self._ps_plateau_cv}")
        if coh_span < self._ps_coh_band:
            skeletons.append(f"coherence|band|span<{self._ps_coh_band}")

        if not skeletons:
            self._ps_store.write_window_log(
                window_id, n, stats, [], "no_candidate_detected")
            return

        source = (f"orch=UnifiedTrainingOrchestrator/"
                  f"step[{start_step},{end_step}]/{window_id}")
        detected_ids: List[str] = []
        for skel in skeletons:
            chash = hashlib.sha256(skel.encode("utf-8")).hexdigest()  # hex64（schema）
            pattern_id = "mem_rule/" + skel.split("|")[0] + "_" + skel.split("|")[1]
            self._upsert_and_drive(chash, pattern_id, skel, source, window_id,
                                   detected_ids)
        self._ps_store.write_window_log(
            window_id, n, stats, detected_ids, "candidates_upserted")

    def _upsert_and_drive(self, chash: str, pattern_id: str, skeleton: str,
                          source: str, window_id: str,
                          detected_ids: List[str]) -> None:
        """按 content_hash 累计复现/连续窗口，按 yaml 三查判据驱动状态机迁移。"""
        criteria = self._criteria or {}
        repro_min = int(criteria.get("reproduction_count_min", 3))
        stable_min = int(criteria.get("stable_window_min", 3))
        antifake_req = bool(criteria.get("anti_fake_required", True))

        existing = self._ps_store.get_by_hash(chash)
        now = _now_iso()
        if existing is None:
            rec = {
                "pattern_id": pattern_id, "content_hash": chash,
                "content_skeleton": skeleton, "source": source,
                "first_seen_time": now, "reproduction_count": 1,
                "window_span": 1, "anti_fake_marker": True,
                "status": "candidate", "check_records": [],
                "last_seen_window": window_id, "distill_note": "",
            }
        else:
            # 连续窗口判定：上一窗口必须紧接当前窗口（步区间首尾相接）才续 streak
            prev_win = existing.get("last_seen_window", "")
            try:
                prev_end = int(prev_win.split(",")[-1].rstrip("]")) if prev_win else -1
                cur_start = int(window_id.split(",")[0].lstrip("win["))
                streak = (existing.get("window_span", 0) + 1) if cur_start == prev_end + 1 else 1
            except Exception:  # noqa: BLE001
                streak = 1
            rec = {
                "pattern_id": existing["pattern_id"], "content_hash": chash,
                "content_skeleton": existing.get("content_skeleton", skeleton),
                "source": source,
                "first_seen_time": existing.get("first_seen_time", now),
                "reproduction_count": existing.get("reproduction_count", 0) + 1,
                "window_span": streak,
                "anti_fake_marker": True,
                "status": existing.get("status", "candidate"),
                "check_records": existing.get("check_records", []),
                "last_seen_window": window_id,
                "distill_note": existing.get("distill_note", ""),
            }

        # ── 三查留痕（本窗口核验一条记录）──
        passed = (rec["reproduction_count"] >= repro_min
                  and rec["window_span"] >= stable_min
                  and (rec["anti_fake_marker"] or not antifake_req))
        if rec["status"] == "candidate":
            if passed:
                rec["status"] = "three_check_passed"
                rec["check_records"].append({
                    "window_id": window_id, "check_time": now, "result": "pass",
                    "note": f"三查全过 repro={rec['reproduction_count']}/>={repro_min} "
                            f"span={rec['window_span']}/>={stable_min} antifake=true",
                })
                # 入固化队列（登记语义；真正蒸馏由并行子任务，诚实标注 pending）
                rec["status"] = "queued_for_stamp"
                rec["distill_note"] = "registered_pending_distill_path"
                rec["check_records"].append({
                    "window_id": window_id, "check_time": now, "result": "pass",
                    "note": "入固化队列；蒸馏链路径待并行子任务完成，本线不自动 stamped",
                })
            else:
                rec["check_records"].append({
                    "window_id": window_id, "check_time": now, "result": "fail",
                    "note": f"候审累计 repro={rec['reproduction_count']}/{repro_min} "
                            f"span={rec['window_span']}/{stable_min}",
                })
        self._ps_store.upsert_candidate(rec)
        detected_ids.append(rec["pattern_id"])

    # ── 蒸馏链完成后的显式盖章入口（本线不自动调用；防假盖章）──
    def mark_stamped(self, pattern_id_or_hash: str, note: str = "") -> bool:
        """queued_for_stamp → stamped 的唯一合法入口：蒸馏链（P392/P518/P911）完成后调用。

        禁止从 candidate/three_check_passed 直接 stamped（schema forbidden）；
        未走三查入队者一律拒绝。
        """
        if not self._ps_enabled or self._ps_store is None:
            return False
        try:
            conn = self._ps_store._conn  # noqa: SLF001 — 内部存储类，同 Mixin 内可信
            cur = conn.execute(
                "SELECT * FROM patterns WHERE pattern_id=? OR content_hash=?",
                (pattern_id_or_hash, pattern_id_or_hash))
            row = cur.fetchone()
            if row is None:
                return False
            cols = [d[0] for d in cur.description]
            rec = dict(zip(cols, row))
            if rec.get("status") != "queued_for_stamp":
                _log.warning("[P992] 拒绝盖章: %s 状态=%s（须 queued_for_stamp）",
                             pattern_id_or_hash, rec.get("status"))
                return False
            rec["status"] = "stamped"
            rec["distill_note"] = note or "registered_stamped"
            rec["check_records"] = json.loads(rec.get("check_records") or "[]")
            rec["check_records"].append({
                "window_id": "distill", "check_time": _now_iso(), "result": "pass",
                "note": f"蒸馏固化完成，登记 stamped: {note or '完成'}",
            })
            self._ps_store.upsert_candidate(rec)
            return True
        except Exception as e:  # noqa: BLE001
            _log.warning("[P992] mark_stamped 异常: %s", e)
            return False

    # ── P993 蒸馏执行链：锚提取 + MSE 辅助 loss（无锚/无目标键/禁用 → None 零开销降级）──
    def _derive_anchor_vector(self, skeleton: str) -> Any:
        """语义骨架 → 确定性归一化向量（推断实现，诚实标注：非真实行为模式向量）。

        SHA256 32 字节循环铺满 anchor_dim，再 L2 归一化；同一骨架恒得同一向量。
        """
        import torch
        digest = hashlib.sha256(skeleton.encode("utf-8")).digest()  # 32 bytes
        n = int(self._ps_anchor_dim)
        raw = (digest * ((n // len(digest)) + 1))[:n]
        vec = torch.tensor([(b - 128) / 128.0 for b in raw],
                           dtype=torch.float32)
        return vec / (vec.norm() + 1e-8)

    def _get_anchors_cached(self) -> List[Any]:
        """从 patterns.db 取 queued_for_stamp 锚，带 TTL 缓存（避免每步查库，规则W）。"""
        step = int(getattr(self, "_step", 0))
        if (self._ps_anchor_cache is not None
                and (step - self._ps_anchor_cache_step) < self._ps_anchor_ttl):
            return self._ps_anchor_cache
        skeletons = self._ps_store.list_queued_skeletons() if self._ps_store else []
        self._ps_anchor_cache = [self._derive_anchor_vector(s) for s in skeletons]
        self._ps_anchor_cache_step = step
        return self._ps_anchor_cache

    def _compute_pattern_distill_loss(self, outputs: Dict[str, Any]) -> Optional[Any]:
        """P993：MSE(目标表示, 锚.detach()) × w_anchor；无锚/无目标键/维度不符 → None。

        锚必 detach（P0-2：返回 loss 须带 grad_fn，锚不反传）。
        """
        if not self._ps_enabled or not getattr(self, "_ps_distill_enabled", False):
            return None
        if self._ps_store is None:
            return None
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            return None
        # 目标表示：按配置键顺序取第一个存在的张量
        target = None
        for key in self._ps_target_keys:
            cand = outputs.get(key)
            if torch.is_tensor(cand):
                target = cand
                break
        if target is None:
            return None  # 无目标表示键（当前生产 unified_forward 不产出）→ 降级
        anchors = self._get_anchors_cached()
        if not anchors:
            return None  # 无 queued 锚（生产当前 0 候选）→ 零开销降级
        # 目标表示对齐：3D→均值到 [D]，2D→batch 均值到 [D]
        t = target
        if t.dim() == 3:
            t = t.mean(dim=(0, 1))
        elif t.dim() == 2:
            t = t.mean(dim=0)
        elif t.dim() != 1:
            return None
        if t.shape[0] != int(self._ps_anchor_dim):
            return None  # 维度不符 → 降级（真实目标表示向量待后续对齐）
        anchor_mean = torch.stack(anchors, dim=0).mean(dim=0).detach()  # 锚 detach
        return F.mse_loss(t, anchor_mean) * float(self._ps_w_anchor)
