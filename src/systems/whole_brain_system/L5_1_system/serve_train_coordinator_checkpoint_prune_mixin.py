# -*- coding: utf-8 -*-
"""ServeTrainCoordinator checkpoint 保留上限 Mixin — [P888] 硬盘事故防复发

背景（诚实归因，P888 事故记录）：`data/weights/orchestrator/` 堆积 52 个
`step_*.pt` checkpoint（每个 4.1–12.4GB，合计 ~248GB），C 盘仅剩 4.6GB。
根因：`_maybe_save_checkpoint` 每 _ckpt_interval（20）步落盘一次全量权重，
**无任何历史 checkpoint 清理策略**——step_20 一路攒到 step_1740 全部常驻磁盘。

本 Mixin 在落盘成功后执行保留上限清理（配置驱动，禁硬编码）：

  - 保留最新 `max_checkpoints_to_keep` 个（缺省 3，断点续训/恢复点需要）
  - 保留 weight_registry 引用的 step_N.pt（世代索引依赖，如 generation 6 →
    `weights\orchestrator\step_580.pt`，删了世代索引指向悬空文件）
  - 其余历史 checkpoint 删除（可重建，非正式世代产物；正式世代在
    `data/weights/generations/orchestrator_unified/gen_{N}_full/`，本线不碰）

[P1038-§50] 世代磁盘回收补全：模块级 `_prune_disk_generations_impl` + 类内薄
委托 `_prune_disk_generations`，补齐 P908 两条调用路径此前因符号缺失被
宽 try/except 吞掉的 ImportError/AttributeError。保守缺省 **dry-run**：只识别
并产出可回收清单，不物理删除；受 registry 登记集、最近保留集、里程碑保护集
约束；规则 X 三查作为非空世代可删闸门。空目录壳与遗留 `.tmp` 的物理清理同样
受开关约束。

L8：清理失败仅 warning，不阻断训练 tick；删除用单文件 os.remove，
不 glob 通配删除，避免误伤。
"""

import hashlib
import json
import logging
import os
import re
import time

logger = logging.getLogger("ServeTrainCoordinator")

# 世代目录命名：gen_{N}_full（与 WeightRegistry.resolve_generation_dir 同形）
_GEN_DIR_RE = re.compile(r"^gen_(\d+)_full$")


def _disk_prune_config() -> dict:
    """读取磁盘世代回收配置（training_generation.disk_prune 段，配置路由）。

    缺省全部保守：physical_delete=False（dry-run，仅出清单）；非空世代默认
    也不物理删除（allow_nonempty_delete=False）；空目录壳清理开关独立。
    配置读取失败时回退安全缺省，不抛异常。
    """
    cfg = {
        "physical_delete": False,
        "cleanup_empty_shells": True,
        "allow_nonempty_delete": False,
        "stale_tmp_max_age_sec": 86400,
        "write_report": False,
    }
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _g = load_yaml_config("training_generation", required=False) or {}
        _tg = _g.get("training_generation", {}) or {}
        _dp = _tg.get("disk_prune", {}) or {}
        cfg["physical_delete"] = bool(_dp.get("physical_delete", False))
        cfg["cleanup_empty_shells"] = bool(_dp.get("cleanup_empty_shells", True))
        cfg["allow_nonempty_delete"] = bool(_dp.get("allow_nonempty_delete", False))
        cfg["stale_tmp_max_age_sec"] = int(
            _dp.get("stale_tmp_max_age_sec", 86400))
        cfg["write_report"] = bool(_dp.get("write_report", False))
    except Exception as e:  # noqa: BLE001 — 配置不可用时回退安全缺省
        logger.warning("P1038-§50: disk_prune 配置读取失败，回退 dry-run 缺省: %s", e)
    return cfg


def _gen_dir_key(name: str):
    """世代目录名 → (generation 序号, 名称)；非世代目录返回 None。"""
    m = _GEN_DIR_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), name


def _dir_inventory(path: str):
    """递归统计目录内文件清单与字节数（只读，不加载张量）。"""
    files = []
    total = 0
    try:
        for root, _dirs, names in os.walk(path):
            for n in names:
                fp = os.path.join(root, n)
                try:
                    total += os.path.getsize(fp)
                    files.append(os.path.relpath(fp, path))
                except OSError:
                    continue
    except OSError as e:
        logger.debug("_dir_inventory 操作失败: %s", e)
    return files, total


def _protected_registered_dirs(model_key: str) -> set:
    """registry 登记世代对应的目录名保护集（规则 X：登记世代不可删）。"""
    protected = set()
    if not model_key:
        return protected
    try:
        from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        reg = WeightRegistry()
        if not getattr(reg, "_loaded", False):
            reg.load()
        for gen in reg.list_generations(model_key) or []:
            _f = str(gen.get("file", "") or "")
            if _f:
                protected.add(_f.replace("\\", "/").split("/", 1)[0])
    except Exception as e:  # noqa: BLE001 — registry 不可用时保护集为空需显式告警
        logger.warning("P1038-§50: registry 保护集读取失败（本轮按空集处理，请人工复核）: %s", e)
    return protected


def _atomic_write_json(path: str, data: dict) -> None:
    """原子写 JSON：先写同目录 `.tmp.<pid>` → fsync → os.replace 落定。

    写坏不留最终目录壳/半截文件；与直接 open(..., "w") 路径区分，供世代
    清单/报告类小文件复用。权重大分片不在本函数范围。
    """
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError as e:
            logger.debug("_atomic_write_json 操作失败: %s", e)
    os.replace(tmp_path, path)


def _prune_disk_generations_impl(generations_root: str, keep: int, *,
                                 model_key: str = None) -> dict:
    """磁盘世代回收（模块级，供协调器侧与引擎训练侧两条路径同构调用）。

    Args:
        generations_root: 某 model_key 的世代根目录（.../generations/<model_key>）。
        keep: 最近保留世代数（复用 training_generation.max_generations）。
        model_key: 模型键名；缺省由根目录 basename 推导。

    Returns:
        回收报告 dict（scanned/protected/empty_shells/reclaimable/deleted/
        stale_tmp 等）。dry-run 下 deleted_* 恒为空。

    保护与闸门（规则 X）：
      - registry 登记世代 → 保护，不删；
      - 最近 keep 个世代（按序号/mtime 排序）→ 保留集，不删；
      - 空目录壳（0 文件）→ 仅在 cleanup_empty_shells 且 physical_delete 时清理；
      - 非空世代 → 可回收候选；物理删除还需 allow_nonempty_delete 显式开启，
        且 manifest 存在、不在保护集；默认不删，只出清单；
      - 遗留 `.tmp` 按年龄阈值识别，物理清理受 physical_delete 约束。
    """
    import shutil as _shutil
    from common.L5_0_core.path_canon import path_canon

    cfg = _disk_prune_config()
    dry_run = not cfg["physical_delete"]
    keep = max(1, int(keep or 1))

    root = path_canon.canonicalize(generations_root or "")
    if not root or not os.path.isdir(root):
        return {"root": root, "dry_run": dry_run, "scanned": [], "deleted_dirs": [],
                "reclaimable": [], "empty_shells": [], "stale_tmp": []}

    if not model_key:
        model_key = os.path.basename(os.path.normpath(root))

    protected_registered = _protected_registered_dirs(model_key)

    # ── 枚举世代目录，解析序号 + mtime 供排序 ──
    entries = []
    try:
        names = os.listdir(root)
    except OSError as e:
        logger.warning("P1038-§50: 世代根目录扫描失败 %s: %s", root, e)
        return {"root": root, "dry_run": dry_run, "scanned": [], "deleted_dirs": [],
                "reclaimable": [], "empty_shells": [], "stale_tmp": []}

    for name in names:
        full = os.path.join(root, name)
        if not os.path.isdir(full):
            continue
        key = _gen_dir_key(name)
        if key is None:
            continue
        gen_num, _ = key
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            mtime = 0.0
        entries.append({"name": name, "path": full, "gen": gen_num, "mtime": mtime})

    # 最近 keep 个保留集：序号优先，并列退化为 mtime 较新
    entries_sorted = sorted(entries, key=lambda e: (e["gen"], e["mtime"]))
    retained = {e["name"] for e in entries_sorted[-keep:]}

    report = {
        "root": root,
        "model_key": model_key,
        "dry_run": dry_run,
        "keep": keep,
        "scanned": [e["name"] for e in entries],
        "protected_registered": sorted(protected_registered),
        "protected_retained": sorted(retained),
        "empty_shells": [],
        "reclaimable": [],
        "deleted_dirs": [],
        "stale_tmp": [],
        "deleted_tmp": [],
        "notes": [],
    }

    now = time.time()
    for e in entries:
        name, path = e["name"], e["path"]
        files, size_bytes = _dir_inventory(path)
        manifest = None
        manifest_path = os.path.join(path, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f) or {}
            except Exception:  # noqa: BLE001 — manifest 损坏按缺失处理
                manifest = None

        item = {
            "name": name,
            "path": path,
            "files": len(files),
            "size_mb": round(size_bytes / 1024 / 1024, 3),
            "manifest_present": manifest is not None,
            "trainable_component_count": (manifest or {}).get("trainable_component_count"),
            "loss": (manifest or {}).get("loss"),
        }

        if name in protected_registered:
            report.setdefault("protected_registered_detail", []).append(item)
            continue

        # 空目录壳先于保留集判定：中断提交残留的空壳不应被"最近保留"保护；
        # 仅登记世代（registry 索引指向）的空壳仍留在保护集内。
        if len(files) == 0:
            report["empty_shells"].append(item)
            if (not dry_run) and cfg["cleanup_empty_shells"]:
                try:
                    _shutil.rmtree(path)
                    report["deleted_dirs"].append(name)
                    logger.info("P1038-§50: 空目录壳已清理: %s", name)
                except OSError as ex:
                    report["notes"].append(f"shell_delete_failed:{name}:{ex}")
            continue

        if name in retained:
            report["protected_retained_detail"] = report.get("protected_retained_detail", [])
            report["protected_retained_detail"].append(item)
            continue

        # 非空世代：可回收候选。规则 X 闸门记录；物理删除默认关闭。
        gates = {
            "not_registered": name not in protected_registered,
            "not_retained": name not in retained,
            "manifest_present": manifest is not None,
            "trainable_gt0": bool(
                manifest and (manifest.get("trainable_component_count") or 0) > 0),
        }
        item["gates"] = gates
        report["reclaimable"].append(item)

        can_delete = (
            (not dry_run)
            and cfg["allow_nonempty_delete"]
            and gates["not_registered"]
            and gates["not_retained"]
            and gates["manifest_present"]
        )
        if can_delete:
            try:
                _shutil.rmtree(path)
                report["deleted_dirs"].append(name)
                logger.info("P1038-§50: 可回收世代已物理删除: %s", name)
            except OSError as ex:
                report["notes"].append(f"gen_delete_failed:{name}:{ex}")
        else:
            reason = []
            if dry_run:
                reason.append("dry-run")
            if not cfg["allow_nonempty_delete"]:
                reason.append("allow_nonempty_delete=false")
            if not gates["manifest_present"]:
                reason.append("manifest_missing")
            report["notes"].append(f"kept:{name}({','.join(reason)})")

    # ── 遗留 .tmp 扫描（启动中断残留）：按年龄阈值识别 ──
    stale_age = cfg["stale_tmp_max_age_sec"]
    for root_dir, _dirs, names in os.walk(root):
        for n in names:
            if not (n.endswith(".tmp") or ".tmp." in n):
                continue
            fp = os.path.join(root_dir, n)
            try:
                age = now - os.path.getmtime(fp)
            except OSError:
                continue
            tmp_item = {"file": os.path.relpath(fp, root), "age_sec": round(age, 1)}
            if age >= stale_age:
                report["stale_tmp"].append(tmp_item)
                if not dry_run:
                    try:
                        os.remove(fp)
                        report["deleted_tmp"].append(tmp_item["file"])
                    except OSError as ex:
                        report["notes"].append(f"tmp_delete_failed:{n}:{ex}")

    if cfg["write_report"]:
        try:
            _atomic_write_json(os.path.join(root, ".prune_report.json"), report)
        except OSError as e:
            report["notes"].append(f"report_write_failed:{e}")

    logger.info(
        "P1038-§50: 磁盘世代回收扫描完成 dry_run=%s 扫描=%d 保护(登记)=%d "
        "保护(保留)=%d 空壳=%d 可回收=%d 已删目录=%d 遗留tmp=%d",
        dry_run, len(entries), len(protected_registered & {e["name"] for e in entries}),
        len(retained & {e["name"] for e in entries}), len(report["empty_shells"]),
        len(report["reclaimable"]), len(report["deleted_dirs"]), len(report["stale_tmp"]))
    return report


class ServeTrainCoordinatorCheckpointPruneMixin:
    """编排器 step_N.pt checkpoint 保留上限清理 Mixin。仅新增方法，不重写主类。"""

    def _prune_old_checkpoints(self, ckpt_dir: str, keep: int) -> int:
        """清理历史 checkpoint，保留最新 keep 个 + registry 引用文件。

        [P888] 配置来源：training_generation.max_checkpoints_to_keep（缺省 3）；
        调用侧已读配置传入 keep，本方法只执行，不再读配置（职责单一）。

        Args:
            ckpt_dir: 编排器 checkpoint 目录（data/weights/orchestrator/）
            keep: 保留的最新 checkpoint 数（≥1）

        Returns:
            实际删除的文件数
        """
        try:
            import shutil as _shutil
            # ── registry 引用保护集：世代索引依赖的 step_N.pt 不可删 ──
            protected = set()
            try:
                from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
                reg = WeightRegistry()
                # 公开 API 幂等加载：未加载时 _config 为空 → 保护集空 → 有误删
                # registry 引用文件风险（如 generation 6 → step_580.pt），必须显式 load。
                reg.load()
                for gen in reg.list_generations("orchestrator_unified") or []:
                    _f = str(gen.get("file", "") or "")
                    _base = os.path.basename(_f.replace("\\", "/"))
                    if _base.startswith("step_") and _base.endswith(".pt"):
                        protected.add(_base)
            except Exception as e:  # noqa: BLE001 — registry 不可用时跳过保护（L8）
                logger.warning("P888: registry 引用读取失败，跳过保护集: %s", e)

            # ── [P906] 双形态同池列出：step_N.pt 单文件 + step_N/ 分片目录，
            # 按 step 号升序。元素 = (step, kind, name)，kind: "file"/"dir"。──
            candidates = []
            try:
                for name in os.listdir(ckpt_dir):
                    if not name.startswith("step_"):
                        continue
                    _full = os.path.join(ckpt_dir, name)
                    if name.endswith(".pt"):
                        try:
                            candidates.append((int(name[5:-3]), "file", name))
                        except ValueError:
                            continue  # 非 step_N.pt 命名，跳过
                    elif os.path.isdir(_full):
                        try:
                            candidates.append((int(name[5:]), "dir", name))
                        except ValueError:
                            continue  # 非 step_N/ 命名，跳过
            except OSError as e:
                logger.warning("P888: checkpoint 目录扫描失败: %s", e)
                return 0

            candidates.sort(key=lambda x: x[0])
            keep = max(1, int(keep))
            # 保留区 = 最新 keep 个（按序号取尾部）；同号文件/目录同属保留集
            keep_set = {name for _, _, name in candidates[-keep:]}
            removed = 0
            for _sn, kind, name in candidates:
                if name in keep_set or name in protected:
                    continue
                _path = os.path.join(ckpt_dir, name)
                try:
                    if kind == "dir":
                        _shutil.rmtree(_path)  # P906：分片检查点目录整体删除
                    else:
                        os.remove(_path)
                    removed += 1
                    logger.info("P888: 历史 checkpoint 清理（保留上限=%d）: %s%s",
                                keep, name, "/" if kind == "dir" else "")
                except OSError as e:
                    # 文件被占用（如杀软句柄）跳过，不重试不阻断
                    logger.warning("P888: checkpoint 删除失败（跳过）: %s: %s", name, e)
            if removed:
                logger.info("P888: checkpoint 清理完成，删除 %d 个，保留 %d 个",
                            removed, len(candidates) - removed)
            return removed
        except Exception as e:  # noqa: BLE001 — L8：清理异常不阻断训练
            logger.warning("P888: checkpoint 清理异常: %s", e)
            return 0

    def _prune_disk_generations(self, generations_root: str, keep: int) -> dict:
        """薄委托：模块级 ``_prune_disk_generations_impl``（P908 / P1038-§50）。

        协调器侧 ``self._prune_disk_generations`` 与引擎侧模块级 import 同构；
        本方法不主动抛断训练步，异常降级为空报告，由调用方 L8 兜底。
        """
        try:
            return _prune_disk_generations_impl(generations_root, keep)
        except Exception as e:  # noqa: BLE001 — L8：回收异常不阻断训练
            logger.warning("P1038-§50: 磁盘世代回收委托异常（不阻断训练）: %s", e)
            return {}
