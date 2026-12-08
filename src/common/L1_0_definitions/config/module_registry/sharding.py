"""module_registry 切片读写工具（Phase 10-补丁17）

统一封装模块注册表的"目录切片加载 / 按切片写回"：

- 加载：优先递归加载 configs/module_registry/[0-9]*.yaml（排除 _index.yaml）；
        目录缺失或为空时回退归档单文件快照 configs/_archive/20260804_module_registry.yaml（L8 降级，不崩溃）。
- 写回：按 python_path 前 3 段（normalize_key）定位切片文件，追加到最后一页，
        满页（PAGE_SIZE=100，≈1000 行，CONFIG.md 规则）自动新建分页。
- 切片键规则与 scripts/shard_module_registry.py 保持同源（见该脚本头部注释）。

被依赖方：integrator.py（启动加载 / _append_to_registry / backfill / rebuild）、
integrator_scan.py（auto_sync_registry）、CI 脚本（check_module_paths 等）。
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[5]
CONFIGS = PROJECT_ROOT / "configs"
# 用智能配置路由找 module_registry/ 目录
try:
    from common.L3_0_base.config.config_router import get_config_path
    _index_path = get_config_path("module_registry", required=False)
    if _index_path:
        # 取 _index.yaml 的目录，就是 module_registry/ 目录
        REGISTRY_DIR = Path(_index_path).parent
    else:
        REGISTRY_DIR = CONFIGS / "model" / "module_registry"
except Exception:
    REGISTRY_DIR = CONFIGS / "model" / "module_registry"
# L8 回退锚点：切片目录缺失时回退的旧单文件快照（2026-08-04 切片后归档）
LEGACY_FILE = CONFIGS / "_archive" / "20260804_module_registry.yaml"
INDEX_FILE = REGISTRY_DIR / "_index.yaml"
PAGE_SIZE = 100  # 每片最大模块数（≈1000 行，CONFIG.md 每文件 ≤1000 行）


# ── 切片键规则（与 scripts/shard_module_registry.py 同源） ──────────────
def normalize_key(python_path: str) -> str:
    """归一化切片键：python_path 前 3 段；不足 3 段取全；wiring.concept.* 归并。"""
    seg = (python_path or "").split(".")
    if seg[:2] == ["wiring", "concept"]:
        return "wiring.concept"
    if len(seg) >= 3:
        return ".".join(seg[:3])
    if python_path:
        return python_path
    return "misc"


def shard_key_for(module: Dict) -> str:
    return normalize_key(module.get("python_path", "") or "")


def safe_name(key: str) -> str:
    return key.replace(".", "_").replace("/", "_") or "misc"


# ── 基础 IO ─────────────────────────────────────────────────────────────
def _safe_load(path: Path) -> Dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as e:  # noqa: BLE001
        logger.warning("yaml 加载失败 %s: %s", path.name, e)
        return {}
    return data if isinstance(data, dict) else {}


def _write_yaml(path: Path, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False,
                  sort_keys=False, width=10000)


def write_shard(path: Path, data: Dict) -> None:
    """写回单个切片文件（供 backfill / rebuild 等批量更新使用）。"""
    _write_yaml(path, data)


# ── 真源校验：自动写回水印 / 手工改动检测（P 项③根治） ──────────────────────
# 背景：历史上手工改过的分片会被重扫回填整体覆盖（yaml.dump 重写全文件）。
# 方案：自动写回时在 _meta.auto_gen_watermark 记录本次 modules 内容哈希；
#       回填/覆盖前用该水印判断分片是否被人工改过——无水印（历史/人工分片）
#       或哈希不一致 → 视为手工真源，调用方应跳过整体覆盖并告警。
WATERMARK_KEY = "auto_gen_watermark"


def _modules_hash(data: Dict) -> str:
    """对分片 modules 列表计算稳定哈希（与字段顺序无关）。"""
    mods = data.get("modules", []) or []
    blob = json.dumps(mods, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def stamp_auto_watermark(data: Dict) -> Dict:
    """自动写回前打水印：记录本次写盘时 modules 内容的哈希。返回 data。"""
    meta = data.setdefault("_meta", {})
    meta[WATERMARK_KEY] = _modules_hash(data)
    return data


def is_shard_hand_edited(data: Dict) -> bool:
    """
    判断分片在自动生成后是否被手工改过（调用方据此决定是否整体覆盖）。

    返回 True（受保护，不要整体覆盖）：
      - 无自动水印：历史/人工维护分片（无法证明是自动产物，默认保护）；
      - 有水印但当前 modules 哈希与水印不一致：自动生成后被人工改过。
    返回 False（自动维护分片，可安全回填/追加）：
      - 有水印且哈希一致。
    """
    meta = data.get("_meta") or {}
    stamped = meta.get(WATERMARK_KEY)
    if not stamped:
        return True
    return _modules_hash(data) != stamped


def protect_if_hand_edited(name: str, before_data: Dict, updated: int) -> bool:
    """回填前真源校验：分片被手工改过则告警并返回 True（调用方应跳过整体写盘）。"""
    if is_shard_hand_edited(before_data):
        logger.warning(
            f"分片 {name} 检测到手工改动，跳过回填以保护人工真源（{updated} 项未回填）"
        )
        return True
    return False


# ── 加载 ─────────────────────────────────────────────────────────────────
def _glob_shards() -> List[Path]:
    """递归收集切片文件（数字前缀，排除 _index.yaml 等 _ 前缀）。"""
    if not REGISTRY_DIR.is_dir():
        return []
    return sorted(REGISTRY_DIR.rglob("[0-9]*.yaml"))


def load_registry_modules() -> List[Dict]:
    """目录优先加载全部模块；目录缺失/空 → 单文件回退（L8 降级）。"""
    files = _glob_shards()
    if not files:
        if LEGACY_FILE.exists():
            logger.warning("module_registry 切片目录缺失，回退单文件 %s", LEGACY_FILE.name)
            return _safe_load(LEGACY_FILE).get("modules", []) or []
        logger.warning("module_registry 切片目录与单文件均不存在")
        return []
    modules: List[Dict] = []
    for f in files:
        modules.extend(_safe_load(f).get("modules", []) or [])
    logger.info("module_registry 目录加载 %d 片 / %d 模块", len(files), len(modules))
    return modules


def iter_shards() -> Iterator[Tuple[Path, Dict]]:
    """遍历切片（供 backfill / rebuild 使用）。"""
    for f in _glob_shards():
        yield f, _safe_load(f)


# ── 写回（按切片追加） ──────────────────────────────────────────────────
def _find_shard_files(key: str) -> List[Path]:
    prefix = safe_name(key)
    matched = []
    for f in _glob_shards():
        name = f.name
        if name.endswith(prefix + ".yaml"):
            matched.append(f)
        elif f"{prefix}_p" in name:
            matched.append(f)
    return sorted(matched, key=lambda p: _page_no(p))


def _page_no(path: Path) -> int:
    """从文件名提取页号：xxx_p3.yaml → 3；无 _p → 1。"""
    name = path.stem
    if "_p" in name:
        try:
            return int(name.rsplit("_p", 1)[1])
        except ValueError:
            return 1
    return 1


def _next_seq() -> int:
    nums = []
    for f in _glob_shards():
        try:
            nums.append(int(f.name.split("_", 1)[0]))
        except ValueError:
            continue
    return (max(nums) + 1) if nums else 1


def _append_to_key(key: str, entries: List[Dict]) -> int:
    l0 = key.split(".")[0] or "misc"
    sub_dir = REGISTRY_DIR / l0
    sub_dir.mkdir(parents=True, exist_ok=True)
    pages = _find_shard_files(key)
    if pages:
        last = pages[-1]
        data = _safe_load(last)
        mods = data.get("modules", []) or []
        if len(mods) + len(entries) <= PAGE_SIZE:
            mods.extend(entries)
            data["modules"] = mods
            data["_meta"] = data.get("_meta") or {}
            data["_meta"]["total"] = len(mods)
            stamp_auto_watermark(data)  # ③ 自动追加后打水印
            _write_yaml(last, data)
            logger.info("追加 %d 个模块到切片 %s", len(entries), last.name)
            return len(entries)
    # 满页或首次 → 新建分页文件
    page = max([_page_no(p) for p in pages] or [0]) + 1
    fname = f"{_next_seq():03d}_{safe_name(key)}_p{page}.yaml"
    path = sub_dir / fname
    data = {
        "_meta": {
            "shard": f"{fname.split('_', 1)[0]}_p{page}",
            "key": key,
            "page": page,
            "total": len(entries),
            "source": "module_registry 增量写回（sharding.append_modules）",
        },
        "modules": entries,
    }
    stamp_auto_watermark(data)  # ③ 新建自动分片打水印
    _write_yaml(path, data)
    logger.info("新建切片 %s（%d 模块）", path.name, len(entries))
    return len(entries)


def append_modules(entries: List[Dict]) -> int:
    """按切片键追加新模块，更新 _index.total。返回新增数。"""
    if not entries:
        return 0
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    by_key: Dict[str, List[Dict]] = {}
    for e in entries:
        by_key.setdefault(shard_key_for(e), []).append(e)
    added = 0
    for key, ents in by_key.items():
        added += _append_to_key(key, ents)
    _update_index()
    return added


def _update_index() -> None:
    """重写 _index.yaml（total / shards / shard_map）。"""
    files = _glob_shards()
    total = 0
    shard_map: Dict[str, str] = {}
    for f in files:
        data = _safe_load(f)
        meta = data.get("_meta") or {}
        key = meta.get("key", "")
        page = meta.get("page")
        n = len(data.get("modules", []) or [])
        total += n
        rel = f.relative_to(REGISTRY_DIR).as_posix()
        if key:
            shard_map[key if not page else f"{key}#{page}"] = rel
    old = _safe_load(INDEX_FILE)
    old_meta = old.get("_meta") or {}
    index = {
        "_meta": {
            "version": old_meta.get("version", "2.1"),
            "description": "module_registry 切片索引：递归 glob [0-9]*.yaml 合并加载；本文件 _ 前缀不被加载",
            "total": total,
            "shards": len(files),
            "groups": len(set(m.split("#")[0] for m in shard_map)),
            "auto_synced_at": old_meta.get("auto_synced_at"),
            "backfilled_at": old_meta.get("backfilled_at"),
            # 运行时依赖的 _meta 字段（切片后由 _index 承载）
            "arch_id_mapping": old_meta.get("arch_id_mapping", {}),
            "p0e_fixed_at": old_meta.get("p0e_fixed_at"),
            "p0e_fix_count": old_meta.get("p0e_fix_count"),
            "p0e_deprecated_count": old_meta.get("p0e_deprecated_count"),
        },
        "shard_map": {k: v for k, v in sorted(shard_map.items())},
    }
    _write_yaml(INDEX_FILE, index)
    logger.info("module_registry _index 更新: %d 模块 / %d 片", total, len(files))


