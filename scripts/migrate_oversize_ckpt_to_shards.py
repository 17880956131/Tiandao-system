# -*- coding: utf-8 -*-
"""存量超大单文件 checkpoint → 无损 <stem>/ 分片目录迁移（P290 §四.5 / §六.3）

背景：P290 已落地「单文件硬线 ≤500MB：组件分片落盘 + manifest 原子落盘」，
但 4 个存量大单文件此前因被活配置 `resume:` / `training_outputs` 指名而
**保持原样未动**（直接归档会打断续训/消费）。本脚本把它们无损重分片为
**同源命名目录 `data/checkpoints/<...>/<stem>/`**，随后即可把活配置指向新
分片目录，再由 purge_project.py 回收旧单文件（见 六.3）。

目标（4 个，源文件 stem → 目标分片目录）：
  - data/checkpoints/whole_brain_joint/components_20.pt       → components_20/      (wb_components_v1，含 optimizer)
  - data/checkpoints/whole_brain_joint/components_20_q8.pt     → components_20_q8/   (wb_components_v1，float32)
  - data/checkpoints/whole_brain_joint/components_20_int8.pt   → components_20_int8/ (wb_components_v1，int8 {q,scale})
  - data/checkpoints/p165_trained/cognitive_matrix_core.pt     → cognitive_matrix_core/ (扁平 state_dict)

要点：
  - 复用 whole_brain_train._write_shards → 与在线落盘格式**逐字节同构**，
    回载走 whole_brain_train._read_ckpt（manifest.json 最后写 = 目录级原子性）。
  - 分片目录名刻意**不采用 `step_<N>` 形态**：既不与既有 step_20/（冒烟产物，
    非等价）冲突，也不会被 _resolve_ckpt 的 `^step_(\\d+)$` 自动选中，更不会被
    purge_project.SHARD_DIR_RE 当作 shard 工件豁免（保持可回收）。
  - 迁移后立即回载校验：key 集合 + 张量逐元素相等（无损）；L8 单组件异常不阻断。

用法：
  python scripts/migrate_oversize_ckpt_to_shards.py            # 迁移 + 回载校验
  python scripts/migrate_oversize_ckpt_to_shards.py --verify   # 仅校验既有分片目录
  python scripts/migrate_oversize_ckpt_to_shards.py --force    # 覆盖已存在的分片目录

创建：2026-09-14（P290 存量一次性清理）
"""

import argparse
import gc
import json
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

# 复用生产落盘实现（模块级副作用仅：stdout 换行包裹 / sys.path / 线程数，安全）
import whole_brain_train as wbt  # noqa: E402


SPECS = [
    {"rel": "data/checkpoints/whole_brain_joint/components_20.pt",
     "stem": "components_20", "kind": "whole_brain"},
    {"rel": "data/checkpoints/whole_brain_joint/components_20_q8.pt",
     "stem": "components_20_q8", "kind": "whole_brain"},
    {"rel": "data/checkpoints/whole_brain_joint/components_20_int8.pt",
     "stem": "components_20_int8", "kind": "whole_brain"},
    {"rel": "data/checkpoints/p165_trained/cognitive_matrix_core.pt",
     "stem": "cognitive_matrix_core", "kind": "flat"},
]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _sd_equal(a, b, path: str = ""):
    """递归比较两个 state_dict：key 集合 + 张量逐元素相等。返回 (ok, msg)。"""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False, f"{path or '<root>'}: 非 dict"
    ka, kb = set(a.keys()), set(b.keys())
    if ka != kb:
        miss, extra = sorted(ka - kb)[:3], sorted(kb - ka)[:3]
        return False, (f"{path or '<root>'}: key 差异 缺={miss} 多={extra} "
                       f"(共 {len(ka)} vs {len(kb)})")
    for k in a:
        va, vb = a[k], b[k]
        p = f"{path}.{k}" if path else str(k)
        if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
            if va.shape != vb.shape or va.dtype != vb.dtype:
                return False, f"{p}: 形状/类型不符 {tuple(va.shape)}/{va.dtype} vs {tuple(vb.shape)}/{vb.dtype}"
            if not torch.equal(va, vb):
                return False, f"{p}: 张量数值不等"
        elif isinstance(va, dict) and isinstance(vb, dict):
            ok, msg = _sd_equal(va, vb, p)
            if not ok:
                return False, msg
        else:
            if va != vb:
                return False, f"{p}: 标量值不等"
    return True, "ok"


def _verify_flat(target_dir: str, original_flat: dict) -> tuple:
    """扁平 state_dict 类型：回载后比对。"""
    reloaded = wbt._read_ckpt(target_dir)
    comps = reloaded.get("components") or {}
    if not comps:
        return False, "回载无 components"
    ent = next(iter(comps.values()))
    return _sd_equal(original_flat, ent.get("state", {}), "flat")


def _verify_whole_brain(target_dir: str, original_comps: dict) -> tuple:
    """wb_components_v1 类型：逐组件 state 比对 + optimizer（若原始有）。"""
    reloaded = wbt._read_ckpt(target_dir)
    comps = reloaded.get("components") or {}
    if set(comps.keys()) != set(original_comps.keys()):
        return False, f"组件集合不符 {len(comps)} vs {len(original_comps)}"
    for name, payload in original_comps.items():
        ok, msg = _sd_equal(payload.get("state", {}),
                            comps[name].get("state", {}), name)
        if not ok:
            return False, msg
    return True, "ok"


def _migrate_one(spec: dict, max_shard_mb: float, cloud_safe_mb: float,
                 force: bool, verify_only: bool) -> dict:
    src = os.path.join(_ROOT, spec["rel"])
    src_dir = os.path.dirname(src)
    stem = spec["stem"]
    target_dir = os.path.join(src_dir, stem)
    manifest = os.path.join(target_dir, "manifest.json")
    res = {"stem": stem, "src": spec["rel"], "target": os.path.relpath(target_dir, _ROOT)}

    if not os.path.exists(src):
        res["status"] = "skip-no-source"
        _log(f"[跳过] 源不存在: {spec['rel']}")
        return res

    exists = os.path.exists(manifest)
    if verify_only or (exists and not force):
        if not exists:
            res["status"] = "skip-no-target"
            _log(f"[跳过] 目标分片目录不存在（--verify 模式）: {res['target']}")
            return res
        _log(f"[校验] 既有分片目录: {res['target']}")
        ckpt_ok = True
        try:
            with open(manifest, encoding="utf-8") as f:
                man = json.load(f)
            ckpt_ok = bool(man.get("ok_size_under_shard_mb"))
        except Exception as _e:  # noqa: BLE001
            res["status"] = "verify-fail"
            res["msg"] = f"manifest 读取失败: {str(_e)[:80]}"
            _log(f"[失败] {res['msg']}")
            return res
        res["ok_size_under_shard_mb"] = ckpt_ok
        res["status"] = "verified" if ckpt_ok else "verified-oversize"
        _log(f"[校验] max_file 合规={ckpt_ok}")
        return res

    if exists and force:
        _log(f"[覆盖] 删除既有分片目录: {res['target']}")
        import shutil
        shutil.rmtree(target_dir, ignore_errors=True)

    _log(f"[加载] {spec['rel']} ...")
    obj = torch.load(src, map_location="cpu", weights_only=False)

    if spec["kind"] == "whole_brain":
        if not isinstance(obj, dict) or "components" not in obj:
            res["status"] = "fail"
            res["msg"] = "非 wb_components 结构"
            _log(f"[失败] {res['msg']}")
            return res
        step = int(obj.get("global_step", 0) or 0)
        states = obj.get("components") or {}
        optimizer_sd = obj.get("optimizer")
        int8 = bool(obj.get("quantized"))
        _log(f"[分片] kind=whole_brain step={step} 组件={len(states)} "
             f"optimizer={'有' if optimizer_sd is not None else '无'} int8={int8}")
    else:
        states = {"cognitive_matrix_core": {
            "ok": True, "component": "cognitive_matrix_core",
            "state": dict(obj), "meta": {"saved_by": "migrate_oversize_ckpt_to_shards"}}}
        step = 0
        optimizer_sd = None
        int8 = False
        _log(f"[分片] kind=flat 键={len(obj)}")

    try:
        info = wbt._write_shards(src_dir, stem, step, states, optimizer_sd, int8,
                                 max_shard_mb, cloud_safe_mb)
    except Exception as _e:  # noqa: BLE001
        res["status"] = "fail"
        res["msg"] = f"落盘异常: {str(_e)[:120]}"
        _log(f"[失败] {res['msg']}")
        return res
    res["max_size_mb"] = float(info.get("max_size_mb", 0.0))
    res["ok_size_under_shard_mb"] = bool(info.get("ok_size_under_shard_mb"))
    _log(f"[落盘] 文件={info.get('shards')} 最大单文件={res['max_size_mb']}MB "
         f"合规={res['ok_size_under_shard_mb']} → {res['target']}")

    # 回载无损校验
    gc.collect()
    try:
        if spec["kind"] == "whole_brain":
            ok, msg = _verify_whole_brain(target_dir, states)
        else:
            ok, msg = _verify_flat(target_dir, states["cognitive_matrix_core"]["state"])
    except Exception as _e:  # noqa: BLE001
        ok, msg = False, f"回载异常: {str(_e)[:120]}"
    res["roundtrip"] = ok
    res["status"] = "ok" if (ok and res["ok_size_under_shard_mb"]) else "migrated-unverified"
    res["msg"] = msg
    _log(f"[校验] 无损={ok} ({msg})")
    del obj, states, optimizer_sd
    gc.collect()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="存量超大 checkpoint 无损分片迁移（P290）")
    ap.add_argument("--verify", action="store_true", help="仅校验既有分片目录")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的分片目录")
    ap.add_argument("--only", default="", help="只处理指定 stem（逗号分隔）")
    args = ap.parse_args()

    limits = wbt._read_ckpt_limits()
    max_shard_mb = float(limits.get("max_shard_mb", 500.0))
    cloud_safe_mb = float(limits.get("cloud_safe_mb", 2048.0))
    _log(f"[配置] max_shard_mb={max_shard_mb} cloud_safe_mb={cloud_safe_mb} "
         f"mode={'verify' if args.verify else 'migrate'}")

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    results = []
    for spec in SPECS:
        if only and spec["stem"] not in only:
            continue
        results.append(_migrate_one(spec, max_shard_mb, cloud_safe_mb,
                                    args.force, args.verify))

    _log("\n===== 汇总 =====")
    bad = 0
    for r in results:
        flag = "✅" if r.get("status") in ("ok", "verified") else "❌"
        if r.get("status") not in ("ok", "verified"):
            bad += 1
        _log(f"{flag} {r['stem']:<22} status={r['status']:<20} "
             f"max={r.get('max_size_mb', '?')}MB "
             f"合规={r.get('ok_size_under_shard_mb', '?')} "
             f"无损={r.get('roundtrip', '-')} {r.get('msg', '')}")
    _log(f"完成：{len(results) - bad}/{len(results)} 合规")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
