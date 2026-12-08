# -*- coding: utf-8 -*-
# ⚠️ [P360] DEPRECATED — 训练孤岛，已废弃
# 请使用统一入口: main.py --train-steps 60
# 本脚本仅保留用于历史参考，将在后续版本删除
"""
全脑联合训练入口（P257，第1项：全脑联合训练正式启动）

装配 25 个可训练组件（17 基线 + P254 五脑区 + P255 三脑区）到统一训练图，
经 WholeBrainTrainingEngine.train_joint_step 联合训练（统一损失、一次 backward、
权重分离/量化压缩/训练推理闭环不丢）。

用法：
  python scripts/whole_brain_train.py [--steps 60] [--real-sensors] [--save]

- --steps N        训练步数（默认 60，约 2s/步 CPU）
- --real-sensors   启用真实摄像头/麦克风数据（默认关闭，训练确定性）
- --save           每 20 步 checkpoint 落盘 data/checkpoints/whole_brain_joint/
- --seed N         随机种子（默认 42）

创建：2026-09-12（P257）
"""

import argparse
import io
import json
import os
import re
import sys
import time

import torch
from typing import Any, Optional

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
torch.set_num_threads(12)


import logging
_logger = logging.getLogger(__name__)
def _load_task(task_path: str) -> dict:
    """读取训练任务配置文件（configs/train_tasks/*.yaml）"""
    import yaml
    with open(task_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr = cfg.get("train", {})
    if cfg.get("status") == "completed":
        print(f"[P258] 任务已 completed，跳过（如需重跑请改 status=pending）")
        sys.exit(0)
    cfg["status"] = "running"
    with open(task_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return cfg, tr


def _write_task_result(task_path: str, cfg: dict, result: dict) -> None:
    """训练完成后回填结果到任务配置文件（status/result）"""
    import yaml
    cfg["status"] = "completed"
    cfg["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cfg["result"] = result
    with open(task_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


# [P290] 单文件硬线：checkpoint 分片落盘（组件各成一片 + manifest 最后写）
_TSHARD = None


def _tshard():
    """延迟导入 tensor_shard（避免脚本导入期副作用/重复 import）。"""
    global _TSHARD
    if _TSHARD is None:
        from common.L2_0_tools.modeling.checkpoint import tensor_shard as _m
        _TSHARD = _m
    return _TSHARD


def _read_ckpt_limits() -> dict:
    """[P290] 读 unified_training.yaml checkpoint_governance 段分片阈值。

    config 驱动：max_shard_mb（单文件硬线，默认 500MB）、cloud_safe_mb
    （云同步安全线，默认 2048MB）。缺失/异常 → L8 降级默认值。
    """
    limits = {"max_shard_mb": 500.0, "cloud_safe_mb": 2048.0}
    try:
        import yaml
        p = os.path.join(_ROOT, "configs", "unified_training.yaml")
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        g = cfg.get("checkpoint_governance") or {}
        if g.get("max_shard_mb") is not None:
            limits["max_shard_mb"] = float(g["max_shard_mb"])
        if g.get("cloud_safe_mb") is not None:
            limits["cloud_safe_mb"] = float(g["cloud_safe_mb"])
    except Exception as e:
        _logger.debug("_read_ckpt_limits 操作失败: %s", e)
    return limits


def _write_shards(root_dir: str, subdir: str, step: int, states: dict,
                  optimizer_sd: Optional[Any], int8: bool,
                  max_shard_mb: float, cloud_safe_mb: float) -> dict:
    """[P290] 分片落盘：step_<N>/ 每组件一片 + optimizer 单独一片 + manifest。

    单文件超 max_shard_mb 时由 tensor_shard 二级切分（张量按 dim0，
    嵌套 optimizer 按字节）。manifest.json 最后写 → 目录级原子性
    （参考 ModelingCheckpointMgr.save）。返回落盘信息（含 L2 闸门结论）。
    """
    ts = _tshard()
    step_dir = os.path.join(root_dir, subdir)
    os.makedirs(step_dir, exist_ok=True)
    comp_entries = {}
    files = []
    for i, (name, payload) in enumerate(states.items()):
        state = payload.get("state", payload)
        if not isinstance(state, dict):
            state = {}
        prefix = f"component_{i:02d}_{ts.safe_name(name)}"
        info = ts.save_tensor_dict(state, step_dir, prefix, max_shard_mb)
        comp_entries[name] = {"ok": bool(payload.get("ok", True)),
                              "component": name,
                              "meta": payload.get("meta", {}),
                              "shards": info}
        files += list(info.get("files", []))
    opt_entry = None
    if optimizer_sd is not None:
        info = ts.save_object(optimizer_sd, step_dir, "optimizer", max_shard_mb)
        opt_entry = {"shards": info}
        files += list(info.get("files", []))
    max_mb = ts.dir_max_file_mb(step_dir)
    n_ok = sum(1 for e in comp_entries.values() if e["ok"])
    manifest = {
        "version": "wb_components_v2_sharded",
        "format": "shard_dir",
        "global_step": step,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_components": n_ok,
        "max_shard_mb": float(max_shard_mb),
        "cloud_safe_mb": float(cloud_safe_mb),
        "max_file_mb": max_mb,
        "ok_size_under_shard_mb": bool(max_mb <= float(max_shard_mb)),
        "ok_size_under_cloud_mb": bool(max_mb <= float(cloud_safe_mb)),
        "n_files": len(files),
        "files": files,
        "components": comp_entries,
        "optimizer": opt_entry,
    }
    if int8:
        manifest["quantized"] = True
        manifest["bits"] = 8
        manifest["storage"] = "int8"
    mpath = os.path.join(step_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:  # 最后写 → 原子性
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    if max_mb > float(max_shard_mb):
        print(f"[P290] ⚠️ 单文件 {max_mb:.1f}MB 超硬线 {max_shard_mb}MB"
              f"（存在不可切分对象，见 manifest）", flush=True)
    return {"dir": step_dir, "manifest": mpath, "shards": len(files),
            "components": n_ok, "max_size_mb": max_mb,
            "ok_size_under_shard_mb": manifest["ok_size_under_shard_mb"],
            "ok_size_under_cloud_mb": manifest["ok_size_under_cloud_mb"]}


def _read_ckpt(path: str) -> dict:
    """[P290] 读 checkpoint：分片目录（manifest.json）或旧单文件，统一成
    {global_step, components:{name:{ok,component,state,meta}}, optimizer, ...}。
    """
    if os.path.isdir(path):
        mpath = os.path.join(path, "manifest.json")
        if not os.path.exists(mpath):
            raise FileNotFoundError(f"分片目录缺 manifest.json: {path}")
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
        ts = _tshard()
        comps = {}
        for name, entry in (man.get("components") or {}).items():
            try:
                sd = ts.load_tensor_dict(path, entry.get("shards") or {})
            except Exception as _e:  # noqa: BLE001 — L8 单组件回载失败不阻塞
                print(f"[P290] 分片回载 {name} 失败: {str(_e)[:80]}", flush=True)
                sd = {}
            comps[name] = {"ok": entry.get("ok", True), "component": name,
                           "state": sd, "meta": entry.get("meta", {})}
        ckpt = {"version": man.get("version"),
                "global_step": man.get("global_step", 0),
                "timestamp": man.get("timestamp"),
                "n_components": man.get("n_components"),
                "components": comps}
        for k in ("quantized", "bits", "storage"):
            if man.get(k) is not None:
                ckpt[k] = man[k]
        opt = man.get("optimizer")
        if opt and opt.get("shards"):
            try:
                ckpt["optimizer"] = ts.load_object(path, opt["shards"])
            except Exception as _e:  # noqa: BLE001 — L8 optimizer 缺失不阻塞
                print(f"[P290] optimizer 分片回载失败: {str(_e)[:80]}", flush=True)
        return ckpt
    return torch.load(path, map_location="cpu", weights_only=False)


def _resolve_ckpt(path: str) -> str:
    """[P290] 解析续训目标：三形态兼容，返回可直接 _read_ckpt 的路径。

    ① 单文件（旧 components_<step>.pt）→ 原样；
    ② 分片目录（含 manifest.json）→ 原样；
    ③ checkpoint 根目录（含 step_<N>/ 子目录）→ 取步数最大的一档。
    目录无 manifest 且无 step_* 子目录 → 原样返回（交由 _read_ckpt 报错）。
    """
    if not os.path.isdir(path):
        return path
    if os.path.exists(os.path.join(path, "manifest.json")):
        return path
    best, best_step = None, -1
    for n in os.listdir(path):
        m = re.match(r"^step_(\d+)$", n)
        if m and os.path.isdir(os.path.join(path, n)):
            s = int(m.group(1))
            if s > best_step:
                best, best_step = os.path.join(path, n), s
    return best or path


def _save_components_ckpt(reg, step: int, ckpt_dir: str,
                          optimizer: Optional[Any] = None,
                          int8: bool = False,
                          max_shard_mb: float = 500.0,
                          cloud_safe_mb: float = 2048.0) -> dict:
    """[P264/P265/P290] 组件 checkpoint 分片落盘：25 组件各成一片 + manifest。

    权重分离加载：模型源代码（组件构建）与权重数据（checkpoint）分离，
    运行时合并。状态打包优先用组件 save_state 协议（若已混入），否则
    回退 nn.Module 原生 state_dict（与协议同构：state + meta），
    禁重复实现——二者都只是 state_dict(cpu) 的标准导出。
    [P265] 增存 optimizer 状态（Adam 二阶矩），消除续训前 1-2 步波动。
    [P267] int8=True 时真量化落盘：浮点张量 per-tensor 对称量化存
    {q:int8, scale, dtype, shape}，体积约 1/4；加载自动反量化。
    量化条目带 "q"/"scale" 键标记，与旧 float32 checkpoint 兼容。
    [P290] 落盘布局 data/checkpoints/whole_brain_joint/step_<N>/：
    component_<idx>_<name>.pt（每组件一片，>max_shard_mb 自动二级切分）
    + optimizer.pt（独立成片）+ manifest.json（最后写）。所有落盘文件
    实测 ≤ max_shard_mb（单文件硬线），并记录 cloud_safe_mb 云同步结论。
    返回落盘信息 dict（dir/manifest/shards/components/max_size_mb/ok_*）。
    """
    import torch
    states = {}
    for name, comp in reg.get_trainable().items():
        try:
            # [P267] int8 模式统一走 state_dict 回退路径（跳过 save_state 协议），
            #   保证所有可量化张量统一 int8 存储、加载时统一反量化。
            if int8 or not (hasattr(comp, "save_state") and callable(comp.save_state)):
                if hasattr(comp, "state_dict") and callable(comp.state_dict):
                    sd = {k: v.detach().cpu() for k, v in comp.state_dict().items()}
                else:
                    sd = {f"param_{i}": p.detach().cpu()
                          for i, p in enumerate(comp.get_trainable_params())}
                states[name] = {
                    "ok": True,
                    "component": name,
                    "state": sd,
                    "meta": {
                        "component": name,
                        "param_count": int(sum(p.numel() for p in comp.get_trainable_params())),
                        "saved_by": "whole_brain_train._save_components_ckpt",
                    },
                }
                continue
            if hasattr(comp, "save_state") and callable(comp.save_state):
                payload = comp.save_state()
                if payload.get("ok"):
                    states[name] = payload
                    continue
            if hasattr(comp, "state_dict") and callable(comp.state_dict):
                sd = {k: v.detach().cpu() for k, v in comp.state_dict().items()}
            else:
                sd = {f"param_{i}": p.detach().cpu()
                      for i, p in enumerate(comp.get_trainable_params())}
            states[name] = {
                "ok": True,
                "component": name,
                "state": sd,
                "meta": {
                    "component": name,
                    "param_count": int(sum(p.numel() for p in comp.get_trainable_params())),
                    "saved_by": "whole_brain_train._save_components_ckpt",
                },
            }
        except Exception as _e:  # noqa: BLE001 — L8 单组件失败不阻塞落盘
            print(f"[P264] 组件 {name} 落盘失败（跳过）: {str(_e)[:100]}", flush=True)
    # [P267] 真 int8 量化：对每个组件 state 里的浮点张量做 per-tensor 对称量化
    if int8:
        qmax = float(2 ** (8 - 1) - 1)
        for _name, payload in states.items():
            sd = payload.get("state", payload)
            if not isinstance(sd, dict):
                continue
            for k, v in list(sd.items()):
                if not isinstance(v, torch.Tensor) or v.dtype not in (
                        torch.float32, torch.float16):
                    continue
                scale = float(v.abs().max()) / qmax if float(v.abs().max()) > 0 else 1.0
                q = torch.clamp(torch.round(v / scale), -qmax, qmax).to(torch.int8)
                sd[k] = {"q": q, "scale": scale,
                         "dtype": str(v.dtype).replace("torch.", ""),
                         "shape": tuple(v.shape)}
    # [P265] 优化器状态续传：Adam 二阶矩跨会话恢复（参数索引与组件构建顺序一致）
    #   [P267] int8 存档语义不含 optimizer（optimizer 为训练态 float32，约占文件
    #   2/3 体积；int8 存档 = 权重分离加载的存档/迁移产物，续训优化器走 float32 路径）
    optimizer_sd = None
    if optimizer is not None and not int8:
        try:
            optimizer_sd = optimizer.state_dict()
        except Exception as _e:  # noqa: BLE001 — L8 降级不阻塞落盘
            print(f"[P265] optimizer 落盘失败（跳过）: {str(_e)[:80]}", flush=True)
    # [P290] 单文件硬线（≤max_shard_mb）：不再打包成 GB 级单文件，
    #   改为 step_<N>/ 目录下每组件一片 + manifest.json（最后写，目录级原子性）。
    info = _write_shards(ckpt_dir, f"step_{step}", step, states, optimizer_sd,
                         int8, max_shard_mb, cloud_safe_mb)
    print(f"[P290] 组件 checkpoint 分片落盘: {info['dir']}"
          f"（{info['components']}/{len(reg.get_trainable())} 组件, "
          f"{info['shards']} 片, 最大 {info['max_size_mb']}MB）", flush=True)
    return info


def _load_components_ckpt(path: str, reg, base_step: int = 0,
                          optimizer: Optional[Any] = None) -> dict:
    """[P264/P265] 组件 checkpoint 续训加载：组件名/键/形状校验后加载。

    优先组件 load_state 协议（若已混入），否则 nn.Module 原生
    load_state_dict(strict=False)（键交集，缺省键由当前初始化补齐）。
    返回 {ok, loaded, failed, missing, base_step}——加载后 loss 与
    中断时同量级即证明权重分离加载真正工作。
    [P265] optimizer 状态随 checkpoint 恢复（若无或不匹配则跳过，L8 降级）。
    [P290] 兼容三种续训目标：旧单文件 components_<step>.pt / 新分片目录
    step_<N>/（含 manifest.json）/ checkpoint 根目录（自动取最新 step）。
    """
    import torch
    if not os.path.exists(path):
        return {"ok": False, "error": f"checkpoint 不存在: {path}", "base_step": 0}
    # [P290] 兼容三形态：旧单文件 / step_<N> 分片目录 / checkpoint 根目录
    try:
        resolved = _resolve_ckpt(path)
        ckpt = _read_ckpt(resolved)
    except Exception as _e:  # noqa: BLE001 — L8 读取失败降级返回
        return {"ok": False, "error": f"checkpoint 读取失败: {str(_e)[:120]}",
                "base_step": 0}
    path = resolved
    loaded, failed = 0, 0
    missing_total = []
    comps = reg.get_trainable()
    for name, comp in comps.items():
        payload = ckpt.get("components", {}).get(name)
        if payload is None:
            failed += 1
            continue
        try:
            if hasattr(comp, "load_state") and callable(comp.load_state):
                r = comp.load_state(payload, strict=False)
                if r.get("ok"):
                    loaded += 1
                    missing_total += r.get("missing", [])[:5]
                else:
                    failed += 1
                continue
            sd = payload.get("state", payload)
            if not isinstance(sd, dict):
                failed += 1
                continue
            # [P267] 真 int8 存储反量化：{"q","scale","dtype","shape"} → float 张量
            #   （与旧 float32 checkpoint 兼容：普通张量原样通过）
            for _k, _v in list(sd.items()):
                if isinstance(_v, dict) and "q" in _v and "scale" in _v:
                    _q = _v["q"]
                    _t = _q.float() * _v["scale"]
                    if _v.get("dtype") == "float16":
                        _t = _t.half()
                    sd[_k] = _t
            if hasattr(comp, "state_dict") and callable(comp.state_dict):
                own = comp.state_dict()
            else:
                # 纯 Mixin 组合回退：按 get_trainable_params 索引匹配
                own = {f"param_{i}": p for i, p in enumerate(comp.get_trainable_params())}
            matched = {k: v for k, v in sd.items() if k in own}
            if not matched:
                failed += 1
                continue
            bad = [k for k, v in matched.items() if tuple(v.shape) != tuple(own[k].shape)]
            if bad:
                print(f"[P264] 续训加载 {name}: 形状不匹配 {bad[:5]}（跳过该组件）",
                      flush=True)
                failed += 1
                continue
            if hasattr(comp, "load_state_dict") and callable(comp.load_state_dict):
                comp.load_state_dict(matched, strict=False)
            else:
                with torch.no_grad():
                    for k, v in matched.items():
                        own[k].copy_(v)
            missing_total += [k for k in own if k not in sd][:5]
            loaded += 1
        except Exception:  # noqa: BLE001 — L8
            failed += 1
    bs = int(ckpt.get("global_step", 0) or 0) + base_step
    # [P265] optimizer 状态恢复（参数索引与构建顺序一致）
    opt_ok = None
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            opt_ok = True
        except Exception as _e:  # noqa: BLE001 — L8
            opt_ok = False
            print(f"[P265] optimizer 恢复失败（跳过，续训将重新积累）: {str(_e)[:80]}",
                  flush=True)
    print(f"[P264] 续训加载: {path} → {loaded}/{len(comps)} 组件 OK, "
          f"{failed} 失败, base_step={bs} optimizer={opt_ok}", flush=True)
    return {"ok": loaded > 0, "loaded": loaded, "failed": failed,
            "base_step": bs, "missing_sample": missing_total[:8],
            "optimizer_restored": opt_ok}


def _compress_components_inplace(reg, bits: int = 8) -> dict:
    """[P266] 组件在线压缩闭环：对注册表 25 组件可训练参数做对称 min-max
    int8 量化→反量化并写回（no_grad）。

    与 P263 统一间隔表 intervals.compression 对齐（同周期触发），
    与 e2e 压缩钩子（WholeBrainCompressionHook）同周期语义——
    联合训练路径的"训练→压缩→再训练"循环。量化噪声 ~1/2^bits，
    不破坏训练（P264 C 阶段已离线验证压缩态可续训）。
    """
    import torch
    comps = reg.get_trainable()
    qmax = float(2 ** (bits - 1) - 1)
    n_tensors = 0
    rel_err = 0.0
    with torch.no_grad():
        for name, comp in comps.items():
            params = comp.get_trainable_params()
            for p in params:
                if p is None or p.numel() == 0 or p.dtype not in (torch.float32, torch.float16):
                    continue
                scale = float(p.abs().max()) / qmax if float(p.abs().max()) > 0 else 1.0
                pq = torch.clamp(torch.round(p / scale), -qmax, qmax) * scale
                err = float((p - pq).float().abs().mean())
                mag = float(p.float().abs().mean())
                rel_err += err / mag if mag > 1e-9 else 0.0
                p.copy_(pq)
                n_tensors += 1
    avg_rel = rel_err / max(1, n_tensors)
    print(f"[P266] 组件在线压缩: {n_tensors} 参数张量 int{bits} 量化→反量化回注, "
          f"平均相对误差 {avg_rel:.4f}（{len(comps)} 组件）", flush=True)
    return {"n_tensors": n_tensors, "avg_rel_err": round(avg_rel, 4),
            "bits": bits, "components": len(comps)}


def _quantize_ckpt(path: str, bits: int = 8, out_dir: Optional[str] = None,
                   max_shard_mb: float = 500.0,
                   cloud_safe_mb: float = 2048.0) -> str:
    """[P264/P290] 量化压缩闭环验证：读组件 checkpoint（单文件/分片目录），
    对权重做对称 min-max 量化→反量化（per-tensor int8 噪声注入），
    产出压缩态 checkpoint——供"压缩后权重 → 续训不爆"验证。

    形状/键不变，可直接 load_state 续训（量化噪声 ~1/2^bits）。
    [P290] 落盘改走分片（每组件一片 ≤max_shard_mb），不再产出
    GB 级 _q8.pt 单文件（历史 components_20_q8.pt 2682MB 已禁）。返回落盘目录。
    """
    import torch
    src = _resolve_ckpt(path)
    ckpt = _read_ckpt(src)
    quantized = 0
    states = {}
    for name, payload in ckpt.get("components", {}).items():
        st = payload.get("state")
        if not isinstance(st, dict):
            continue
        st = dict(st)
        for k, v in list(st.items()):
            if not torch.is_tensor(v) or v.dtype not in (torch.float32, torch.float16):
                continue
            if v.numel() == 0:
                continue
            qmax = float(2 ** (bits - 1) - 1)
            scale = float(v.abs().max()) / qmax if float(v.abs().max()) > 0 else 1.0
            vq = torch.clamp(torch.round(v / scale), -qmax, qmax) * scale
            st[k] = vq.to(v.dtype)
            quantized += 1
        states[name] = {"ok": payload.get("ok", True), "component": name,
                        "state": st, "meta": payload.get("meta", {})}
    step = int(ckpt.get("global_step", 0) or 0)
    base = out_dir or (src if os.path.isdir(src) else os.path.dirname(src))
    info = _write_shards(base, f"step_{step}_q{bits}", step, states, None, True,
                         max_shard_mb, cloud_safe_mb)
    print(f"[P290] 量化压缩: {path} → {info['dir']}"
          f"（{quantized} 张量 int{bits} 量化→反量化, 最大 {info['max_size_mb']}MB）",
          flush=True)
    return info["dir"]


def _build_model_spec(config: dict, vocab_size: int, extra: dict) -> dict:
    d_model = config["qwen2.embedding_length"]
    n_heads = config["qwen2.attention.head_count"]
    head_dim = d_model // n_heads
    spec = {
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": config["qwen2.block_count"],
        "vocab_size": vocab_size,
        "num_kv_heads": config["qwen2.attention.head_count_kv"],
        "rope_freq_base": float(config["qwen2.rope.freq_base"]),
        "feed_forward_length": config["qwen2.feed_forward_length"],
        "attention_bias": True,
        "tie_embeddings": True,
        "has_qk_norm": False,
        "q_dim": head_dim * n_heads,
        "num_cycles": 1,
        "arch_family": "qwen",
        "attention_type": "standard",
        "source": "qwen2.5",
    }
    spec.update(extra or {})
    return spec


def _build_components():
    """装配 25 个可训练组件（项目 25 键全清单，注册并返回列表）"""
    from common.L2_0_tools.seeds.pretrained_inject import (  # noqa: E402
        adapt_state_dict_to_model,
        gguf_to_state_dict,
    )
    from common.L3_0_base.base.trainer.trainable_component import (  # noqa: E402
        ComponentRegistry,
    )
    from common.L4_0_engines.modeling.self.assembling.model import (  # noqa: E402
        SelfAssemblingModel,
    )
    from common.L4_1_models.audio.auditory_encoder import AuditoryEncoder  # noqa: E402
    from common.L4_1_models.cerebellum.cmac import CerebellumCMACController  # noqa: E402
    from common.L4_1_models.cognitive.cognition import (  # noqa: E402
        RecursiveConsciousnessCore,
    )
    from common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.model import (  # noqa: E402
        HierarchicalJEPAWorldModel,
    )
    from common.L4_1_models.cognitive.jepa.world_model.jepa_encoder import (  # noqa: E402
        JEPAEncoder,
    )
    from common.L4_1_models.emotion.amygdala import AmygdalaEmotionModule  # noqa: E402
    from common.L4_1_models.matrix.variants.multimodal import (  # noqa: E402
        MultimodalCognitiveMatrix,
        MultimodalFusionMultimodal,
    )
    from common.L4_1_models.memory.hippocampus_module import (  # noqa: E402
        HippocampusModule,
    )
    from common.L4_1_models.neural.brain_core import (  # noqa: E402
        BasalGanglia,
        Cerebellum,
        DopamineRewardSystem,
        HippocampusConsolidator,
        Thalamus,
    )
    from common.L4_1_models.neural.special.motor_cortex import (  # noqa: E402
        MotorCortex,
    )
    from common.L4_1_models.sensory.encoder_alignment import (  # noqa: E402
        EncoderAlignmentLayer,
    )
    from common.L4_1_models.sensory.spike_encoding import (  # noqa: E402
        AuditorySpikeTrain,
        TouchSpikeTrain,
        VisualSpikeTrain,
    )
    from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425  # noqa: E402
    from common.L4_1_models.snn.architectures.spiking_cnn import SpikingCNN  # noqa: E402
    from common.L4_1_models.transformer.ttt.visual.encoder_torch import (  # noqa: E402
        TTTVisualPerceptionEncoderTorch,
    )
    from common.L4_1_models.vision.generative.vision_generative_model import (  # noqa: E402
        VisionGenerativeModel,
    )
    from common.L4_1_models.vision.video_encoder import CVideoEncoder  # noqa: E402

    gguf_path = os.path.join(_ROOT, "data", "seeds",
                             "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    sd, config, vocab, _, _ = gguf_to_state_dict(gguf_path)
    spec = _build_model_spec(config, len(vocab),
                             {"intent_injection": True,
                              "intent_injection_alpha": 0.3})

    comps = []

    def mk(mod):
        if hasattr(mod, "train"):
            mod.train()
        mod.register_as_trainable_component()
        comps.append(mod)

    m = SelfAssemblingModel(hardware=None, task="language", seed=42,
                            model_spec=spec)
    m.load_state_dict(adapt_state_dict_to_model(sd, m), strict=False)
    mk(m)
    mk(VisionEncoderL425(enable_decoder=True, image_size=64))
    mk(AuditoryEncoder())
    mk(RecursiveConsciousnessCore())
    mk(CerebellumCMACController())
    mk(JEPAEncoder(visual_dim=512, embedding_dim=256))
    mk(HierarchicalJEPAWorldModel())
    mk(EncoderAlignmentLayer(spike_dim=64, cnn_dim=256, align_dim=128,
                             spike_steps=32))
    mk(VisualSpikeTrain(dim=128, steps=16))
    mk(AuditorySpikeTrain(dim=64, steps=32))
    mk(TouchSpikeTrain(dim=32, steps=8))
    mk(MultimodalCognitiveMatrix(time_steps=4, entity_dim=32, relation_dim=16,
                                 state_dim=64))
    mk(MultimodalFusionMultimodal(strategy="attention", hidden_dim=128,
                                  output_dim=128))
    mk(SpikingCNN(num_classes=10, adaptive=False))
    mk(TTTVisualPerceptionEncoderTorch(img_size=64, patch_size=16, dim=128,
                                       depth=2, num_heads=4))
    mk(VisionGenerativeModel(image_size=64, latent_spatial_size=8,
                             flow_steps=4))
    mk(CVideoEncoder(image_size=64, patch_size=16, embed_dim=128,
                     num_heads=4, num_layers=2, temporal_compression=4))
    mk(AmygdalaEmotionModule(emotion_dim=64))
    mk(HippocampusModule(input_dim=64))
    mk(MotorCortex(state_dim=64, output_dim=64))
    mk(Thalamus(input_dim=64, num_modalities=3))
    mk(BasalGanglia(state_dim=64, num_actions=8))
    mk(HippocampusConsolidator(episodic_buffer_size=20, consolidate_every=5))
    mk(DopamineRewardSystem(gamma=0.9, alpha=0.1))
    mk(Cerebellum(state_dim=64, memory_depth=4))
    return comps, spec


def main():
    ap = argparse.ArgumentParser(
        description="全脑联合训练入口（P257/P258，配置文件驱动）")
    ap.add_argument("--task", type=str, default=None,
                    help="训练任务配置文件 configs/train_tasks/*.yaml（配置驱动）")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--real-sensors", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--profile-loss", action="store_true",
                    help="训练 3 步并打印各脑区损失分布（断点检查）")
    ap.add_argument("--resume", type=str, default=None,
                    help="续训目标（[P290] 三形态兼容）：分片目录 "
                         "data/checkpoints/whole_brain_joint/step_<N>/、"
                         "checkpoint 根目录（自动取最新 step）、或旧单文件 "
                         "components_<step>.pt；续训加载 25 组件权重")
    args = ap.parse_args()

    # ── 配置文件驱动：--task 加载任务参数，CLI 显式参数覆盖 ──
    task_cfg = None
    task_path = None
    if args.task:
        task_path = os.path.join(_ROOT, args.task)
        task_cfg, tr = _load_task(task_path)
        steps = args.steps if args.steps is not None else tr.get("steps", 60)
        real = args.real_sensors or bool(tr.get("real_sensors", False))
        save = args.save or bool(tr.get("save", False))
        seed = args.seed if args.seed is not None else tr.get("seed", 42)
        resume = args.resume or tr.get("resume") or None
        ckpt_interval = int(tr.get("ckpt_interval", 20) or 20)
        compression_bits = int(tr.get("compression_bits", 8) or 8)
        compression_enabled = bool(tr.get("compression_enabled", True))
        ckpt_int8 = bool(tr.get("ckpt_int8", False))
        ckpt_max_shard_mb = tr.get("ckpt_max_shard_mb")
        ckpt_cloud_safe_mb = tr.get("ckpt_cloud_safe_mb")
    else:
        steps = args.steps or 60
        real = args.real_sensors
        save = args.save
        seed = args.seed or 42
        resume = args.resume or None
        ckpt_interval = 20
        compression_bits = 8
        compression_enabled = True
        ckpt_int8 = False
        ckpt_max_shard_mb = None
        ckpt_cloud_safe_mb = None
    # [P290] 单文件硬线阈值：config 驱动（unified_training.yaml
    #   checkpoint_governance.max_shard_mb / cloud_safe_mb），任务 YAML 可覆盖
    _limits = _read_ckpt_limits()
    if ckpt_max_shard_mb is None:
        ckpt_max_shard_mb = _limits["max_shard_mb"]
    if ckpt_cloud_safe_mb is None:
        ckpt_cloud_safe_mb = _limits["cloud_safe_mb"]
    ckpt_max_shard_mb = float(ckpt_max_shard_mb)
    ckpt_cloud_safe_mb = float(ckpt_cloud_safe_mb)
    if args.profile_loss:
        steps = 3
        save = False

    torch.manual_seed(seed)
    from common.L3_0_base.base.trainer.trainable_component import (  # noqa: E402
        ComponentRegistry,
    )
    from common.L4_0_engines.training.whole_brain.training_engine import (  # noqa: E402
        WholeBrainTrainingEngine,
    )

    print(f"[P257] 全脑联合训练启动 steps={steps} "
          f"real_sensors={real} save={save} "
          f"seed={seed} task={args.task or 'CLI'}", flush=True)

    comps, spec = _build_components()
    reg = ComponentRegistry.get_instance()
    n_keys = len(reg.get_trainable())
    print(f"[P257] 注册表 {n_keys} 键（25=17基线+5脑区(P254)+3脑区(P255)）",
          flush=True)

    engine = WholeBrainTrainingEngine(orchestrator=None, device="cpu")
    # [P269] 加载 unified_training.yaml：unified_engine.intervals/compression_bits
    #   等配置驱动生效（此前未调用导致 interval_due 依赖默认表）。
    engine.load_config()
    if real:
        engine.asm_use_real_sensors = True
    params = []
    for c in comps:
        params += c.get_trainable_params()
    engine.optimizer = torch.optim.AdamW(params, lr=1e-4)
    engine.assemble_joint_batch()

    ckpt_dir = os.path.join(_ROOT, "data", "checkpoints",
                            "whole_brain_joint")
    os.makedirs(ckpt_dir, exist_ok=True)

    hist = []
    t0 = time.time()
    agg = {}
    # [P264] 续训：加载组件 checkpoint（权重分离加载），base_step 对齐
    #   使间隔调度（writeback/consolidate 等基于 global_step）跨续训连续
    base_step = 0
    if resume:
        _r = _load_components_ckpt(os.path.join(_ROOT, resume) if not os.path.isabs(resume)
                                   else resume, reg, optimizer=engine.optimizer)
        base_step = int(_r.get("base_step", 0) or 0)
        if not _r.get("ok"):
            print(f"[P264] 续训加载失败（{_r.get('error', '')}），继续全新训练", flush=True)
    print(f"[P264] 续训模式: resume={resume or '无'} base_step={base_step} "
          f"ckpt_interval={ckpt_interval}", flush=True)
    # [P266] 压缩闭环全量对齐：与 P263 intervals.compression 同周期触发，
    #   组件在线压缩 + e2e 钩子同周期（joint 路径此前无任何压缩触发）
    _e2e_hook = None
    try:
        from common.L4_0_engines.training.whole_brain.compression_hook import (
            WholeBrainCompressionHook,
        )
        if WholeBrainCompressionHook.get_instance().enabled:
            _e2e_hook = WholeBrainCompressionHook.get_instance()
    except Exception:  # noqa: BLE001 — L8
        _e2e_hook = None
    for step in range(steps):
        gs = base_step + step
        b = engine.assemble_joint_batch()
        r = engine.train_joint_step(b, gs)
        hist.append(float(r["loss"]))
        if args.profile_loss:
            for k, v in r["metrics"].items():
                if isinstance(v, (int, float)):
                    agg.setdefault(k, []).append(float(v))
        if step % 10 == 0 or step == steps - 1:
            el = time.time() - t0
            print(f"[P257] step {gs}/{base_step + steps} joint={r['loss']:.3f} "
                  f"comps={len(r['components'])} elapsed={el:.0f}s "
                  f"src={b.get('_source')}", flush=True)
        if save and (gs + 1) % ckpt_interval == 0:
            _save_components_ckpt(reg, gs + 1, ckpt_dir,
                                  optimizer=engine.optimizer, int8=ckpt_int8,
                                  max_shard_mb=ckpt_max_shard_mb,
                                  cloud_safe_mb=ckpt_cloud_safe_mb)
        # [P266] 压缩闭环：intervals.compression 触发组件在线压缩 + e2e 钩子
        #   （gs>0 防护：起点步不压缩；compression_enabled 配置驱动开关）
        if compression_enabled and gs > 0 and engine.interval_due("compression", gs):
            _compress_components_inplace(reg, bits=compression_bits)
            if _e2e_hook is not None:
                try:
                    _e2e_hook.maybe_compress(gs)
                except Exception as e:
                    _logger.debug("main 操作失败: %s", e)
            # 训练进度摘要 JSON（权重落盘由引擎 train_joint_step 既有
            # checkpoint 机制负责，此处不重复落盘权重，避免 GB 级重复文件）
            summary = os.path.join(ckpt_dir, f"run_{step + 1}.json")
            with open(summary, "w", encoding="utf-8") as f:
                _ihist = []
                try:
                    _ihist = getattr(engine, "_interval_history", None) or []
                except Exception:  # noqa: BLE001 — L8
                    _ihist = []
                _siof_stats = {}
                try:
                    from common.L4_0_engines.evolution.growth_runtime import (
                        SelfIncrementalRuntime,
                    )
                    _rt = SelfIncrementalRuntime.get_instance()
                    _siof_stats = dict(_rt.stats or {})
                    _siof_stats["growth_apply"] = dict(_rt.growth_apply_stats or {})
                    _ls = _siof_stats.get("last_summary")
                    if isinstance(_ls, dict):
                        _siof_stats["last_summary"] = {
                            k: _ls.get(k) for k in
                            ("step", "regions", "accepted", "accepted_count",
                             "saturated_count", "accepted_details")
                        }
                except Exception:  # noqa: BLE001 — L8
                    _siof_stats = {}
                json.dump({
                    "step": step + 1,
                    "loss": r["loss"],
                    "history": [round(x, 3) for x in hist],
                    "source": b.get("_source"),
                    "components": sorted(reg.get_trainable().keys()),
                    "interval_history": _ihist,
                    "siof_stats": _siof_stats,
                    "weight_ckpt": "engine 50步机制落盘 data/checkpoints",
                }, f, ensure_ascii=False, indent=1)
            print(f"[P257] 进度摘要: {summary}", flush=True)

    head = sum(hist[:max(2, steps // 20)]) / max(2, steps // 20)
    tail = sum(hist[-max(2, steps // 20):]) / max(2, steps // 20)
    converged = head > tail
    print(f"[P257] 完成：{steps} 步 {time.time() - t0:.0f}s "
          f"损失 {hist[0]:.3f}→{hist[-1]:.3f} 前段均值 {head:.3f} "
          f"后段均值 {tail:.3f} 收敛={converged} "
          f"25键全参与={n_keys == 25}", flush=True)
    if args.profile_loss and agg:
        print("--- 各脑区损失指标（3步均值，降序） ---", flush=True)
        rows = sorted(((k, sum(v) / len(v)) for k, v in agg.items()),
                      key=lambda x: -x[1])
        zero = []
        for k, v in rows:
            if v == 0:
                zero.append(k)
            flag = " 零" if v == 0 else (" 异常" if v > 50 else "")
            print(f"  {k}: {v:.4f}{flag}", flush=True)
        print(f"零损失指标({len(zero)}): {zero if zero else '无'}", flush=True)
    if task_path:
        _write_task_result(task_path, task_cfg, {
            "steps": steps,
            "loss_start": round(hist[0], 3),
            "loss_end": round(hist[-1], 3),
            "loss_head": round(head, 3),
            "loss_tail": round(tail, 3),
            "converged": bool(converged),
            "components": n_keys,
            "elapsed_s": int(time.time() - t0),
            "source": b.get("_source"),
            "resume": resume or None,
            "resume_base_step": base_step,
        })
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
