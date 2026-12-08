# -*- coding: utf-8 -*-
"""表示几何诊断 runner（P665 正式化，scripts/ 资产；前身为 tmp/representation_geometry_diag.py）。

对 activity_layers.yaml 三层名单（alive/consumed/assembled）逐组件做：
  1. 从 module_registry 解析 id → (dotted_module, class)；
     兼容双 schema：旧 components: 段（auto_generated）+ 新 modules: 段（P596 真源分片，
     含 python_path/class_name/aliases）；新段优先，旧段兜底；P663 修复 schema 盲区。
  2. 无参实例化预检（P600 陷阱：抽象基类/缺参组件跳过并如实记录原因）；
  3. no_grad 直接 forward 抓内部表示张量（2D [B,d] 或 3D [B,T,d]）；
  4. 按形状分派严格/适配口径，算谱熵 + 平均转向角（scripts/representation_geometry 纯函数）；
  5. 输出 CSV（tmp/geometry_report.csv）+ 终端摘要表。

硬约束：
  - 全程 CPU/XPU，CUDA_VISIBLE_DEVICES=''；torch.manual_seed 固定 20261012（幂等）。
  - 不启动训练、不建优化器、不 backward（P145）。
  - 预检失败的组件不硬跑，列"不可诊断"清单及原因（规则 Q 诚实）。
  - "平滑即类脑"为假说应用非证明，判读仅"模型内部表示质量"。
  - P600 口径：真 forward 出有限非 NaN 张量才记 ok；空输出/NaN 不计解锁。

复现命令：
  $env:CUDA_VISIBLE_DEVICES=''; .\\.venv\\Scripts\\python.exe scripts\\geometry_diagnose.py
"""
from __future__ import annotations

import csv
import inspect
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

# 禁用 CUDA（本机 xpu=Intel Arc，诊断全程 CPU 即可；照设无副作用）
import os  # noqa: E402
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import yaml  # noqa: E402

from representation_geometry import dispatch_metrics, sequence_metrics, batch_adaptive_metrics  # noqa: E402

# 固定种子 → 幂等（同输入同输出）
torch.manual_seed(20261012)

ACTIVITY_YAML = ROOT / "configs" / "model" / "activity_layers.yaml"
UNIFIED_YAML = ROOT / "configs" / "services" / "training" / "unified" / "unified_training.yaml"
REPORT_CSV = ROOT / "tmp" / "geometry_report.csv"


def load_registry_index() -> dict:
    """扫描 module_registry 全部分片，构建 id → (dotted_module, class_name) 索引。

    兼容两种 schema（P663 治理：诊断脚本原只读 components: 旧段，忽略 modules: 新分片）：
      - 旧 components: 段（auto_generated_components.yaml）：id/file/class
          file 形如 src/common/L4_1_models/.../xxx.py → dotted common.L4_1_models....xxx
      - 新 modules: 段（250 个 P596 真源分片）：module_id/python_path/class_name/aliases
          python_path 已是 dotted（common.L4_1_models....xxx），直接用；
          同时把 module_id 与每个 alias 都登记为短 id。

    冲突规则（同 id 双登记）：
      1. modules: 新分片优先（P596 真源裁决）；旧 components: 段仅在新段未覆盖时兜底。
      2. 同 schema 内 first-wins（分片按 glob 字典序，行为可复现）。
      3. 缺 python_path/file 或 class_name/class 的条目跳过（无法导入，不污染索引）。
      4. 不按 status 过滤（pending_owner/superseded 等仍登记，交由后续实例化/forward 阶段
         如实失败——规则 Q 诚实，不预判组件死活）。
    """
    import glob

    def _file_to_dotted(file_rel: str) -> str:
        """src/common/.../xxx.py → common.xxx.xxx（去掉 src. 前缀与 .py 后缀）。"""
        if not file_rel:
            return ""
        p = file_rel.replace("\\", "/")
        if p.endswith(".py"):
            p = p[:-3]
        parts = p.split("/")
        # 去掉开头的 src
        if parts and parts[0] == "src":
            parts = parts[1:]
        return ".".join(parts)

    index: dict = {}          # id -> (dotted, class)
    # [P663] 两段式解析：先全局收集 modules: 真源（P596），再用 components: 旧段兜底。
    # 旧实现逐文件 first-wins，导致按字典序靠前的 auto_generated components: 旧条目
    # 抢先占坑，把后续分片 modules: 真源（如 real_time_vision_encoder→multimodal_components）
    # 阴影成旧错误路径（multimodal）。两段式保证 modules: 真源全局优先。
    files = sorted(glob.glob(str(ROOT / "configs" / "model" / "module_registry" / "**" / "*.yaml"),
                             recursive=True))
    loaded: list = []
    for f in files:
        # quick_reference.yaml 不是分片真源，跳过（避免误读结构）
        if f.endswith("quick_reference.yaml"):
            continue
        try:
            with open(f, "r", encoding="utf-8") as fh:
                d = yaml.safe_load(fh)
        except Exception:
            continue
        if isinstance(d, dict):
            loaded.append((f, d))

    # ---- Pass 1：新 modules: 段（P596 真源，全局优先）----
    modules_hits: set = set()  # 所有被 modules: 真源覆盖的 id
    for _f, d in loaded:
        for m in d.get("modules", []) or []:
            if not isinstance(m, dict):
                continue
            py = (m.get("python_path") or "").strip()
            cls = (m.get("class_name") or "").strip()
            if not py or not cls:
                continue
            keys = [m.get("module_id")]
            keys.extend(m.get("aliases") or [])
            for key in keys:
                if not key:
                    continue
                modules_hits.add(key)
                if key not in index:  # 同 schema 内 first-wins
                    index[key] = (py, cls)

    # ---- Pass 2：旧 components: 段（仅当新段未覆盖该 id 时兜底）----
    for _f, d in loaded:
        for c in d.get("components", []) or []:
            if not isinstance(c, dict):
                continue
            cid = c.get("id") or c.get("module_id")
            file_rel = c.get("file")
            cls = c.get("class")
            if not cid or not file_rel or not cls:
                continue
            if cid in modules_hits:
                continue  # 新段已覆盖，旧段让位
            dotted = _file_to_dotted(file_rel)
            if not dotted:
                continue
            if cid not in index:
                index[cid] = (dotted, cls)
    return index


def load_brain_region_params_map() -> dict:
    """扫描 brain_regions/*.yaml，构建 component.module_id -> params 字典（真源①）。

    与引擎 brain_region_loader._instantiate_one 对齐：
      params = dict(config.get("params", {})); instance = cls(**params)
    命中即引擎真实实例化参数（最优先）。跳过 _index.yaml；first-wins 可复现。
    """
    import glob
    m: dict = {}
    for f in sorted(glob.glob(str(ROOT / "configs" / "model" / "brain_regions" / "*.yaml"))):
        if f.endswith("_index.yaml"):
            continue
        try:
            with open(f, "r", encoding="utf-8") as fh:
                d = yaml.safe_load(fh)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        mid = (d.get("component", {}) or {}).get("module_id")
        params = d.get("params", {}) or {}
        if mid and isinstance(params, dict) and params and mid not in m:
            m[mid] = dict(params)
    return m


def load_registry_default_params_map() -> dict:
    """扫描 module_registry 分片，构建 id(含 aliases) -> default_params/params 字典（真源②）。

    仅用于无 brain_regions yaml 的组件。无 default_params 的组件走 ③ __init__ 默认
    （P693 实证真源）。key 同时登记 module_id 与每个 alias（与 load_registry_index 短名对齐）。
    """
    import glob
    m: dict = {}
    for f in sorted(glob.glob(str(ROOT / "configs" / "model" / "module_registry" / "**" / "*.yaml"), recursive=True)):
        if f.endswith("quick_reference.yaml"):
            continue
        try:
            with open(f, "r", encoding="utf-8") as fh:
                d = yaml.safe_load(fh)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        for sec in ("modules", "components"):
            for e in d.get(sec, []) or []:
                if not isinstance(e, dict):
                    continue
                dp = e.get("default_params") or e.get("params")
                if not (isinstance(dp, dict) and dp):
                    continue
                keys = [e.get("module_id") or e.get("id")]
                keys.extend(e.get("aliases") or [])
                for key in keys:
                    if key and key not in m:
                        m[key] = dict(dp)
    return m


def _filter_to_init_params(cls, params: dict) -> dict:
    """按 cls.__init__ 签名过滤 params，只保留构造器真正接受的键。

    含 **kwargs 则全透传；签名不可内省（C 扩展等）时返回空（交由调用方回退）。
    """
    try:
        sig = inspect.signature(cls.__init__)
    except (ValueError, TypeError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(params)
    accepted = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in params.items() if k in accepted}


def resolve_param_source(cid: str, br_params: dict, reg_def_params: dict) -> tuple:
    """返回 (source_tag, params)。优先级：① brain_regions yaml ② registry default_params ③ init_default。"""
    if cid in br_params:
        return "brain_regions_yaml", br_params[cid]
    if cid in reg_def_params:
        return "registry_default_params", reg_def_params[cid]
    return "init_default", {}


def instantiate_with_params(cls, cid: str, br_params: dict, reg_def_params: dict):
    """按引擎对齐的参数源优先级实例化，返回 (comp, param_source_tag)。

    优先级（与 brain_region_loader cls(**params) 逻辑对齐）：
      ① 组件 id 命中 brain_regions/*.yaml params 段 → cls(**params)（=引擎路径）；
      ② 无 yaml → module_registry 分片 default_params/params → cls(**params)；
      ③ 两者皆无 → 无参 cls()（__init__ 默认，=P693 实证真源）。
    安全（规则 Q 诚实 + 基线不退化）：
      - 用 __init__ 签名过滤，剔除嵌套 dict/未知 kwarg（如 four_head vocab_compact）；
      - 过滤后为空或构造器 TypeError → 如实回退无参 cls()，source 标注 fallback，不硬凑不伪造。
    """
    source, params = resolve_param_source(cid, br_params, reg_def_params)
    if not params:
        # ③ 无参：cls() 自身失败（构造器强制缺参且无参数源可供给）时，异常上抛由调用方记录，
        # 但 source 已在调用方前置写入 param_source（审计留痕，规则 Q）。
        return cls(), source
    filtered = _filter_to_init_params(cls, params)
    if not filtered:
        return cls(), source + "->no_matching_kwargs(init_default)"
    try:
        comp = cls(**filtered)
    except TypeError:
        return cls(), source + "->typeerror_fallback(init_default)"
    tag = source if len(filtered) == len(params) else f"{source}(filtered {len(filtered)}/{len(params)})"
    return comp, tag


def resolve_class(dotted: str, cls_name: str):
    """按 dotted 模块路径导入并取类（sys.path 已含 src/）。"""
    if not dotted or not cls_name:
        raise ValueError("registry 缺 python_path/file 或 class")
    mod = __import__(dotted, fromlist=[cls_name])
    return getattr(mod, cls_name)


def collect_candidates(cfg: dict) -> list:
    """从 activity_layers.yaml 收集指定层的组件名单 + region。"""
    layers_cfg = cfg.get("component_layers", ["alive", "consumed", "assembled"])
    act = yaml.safe_load(open(ACTIVITY_YAML, "r", encoding="utf-8"))
    layers = act.get("layers", {})
    rows = []
    for layer_name in layers_cfg:
        lsec = layers.get(layer_name, {})
        detail = {d.get("id"): d for d in lsec.get("detail", [])}
        for cid in lsec.get("items", []):
            d = detail.get(cid, {})
            region = d.get("region", "unknown")
            rows.append({"id": cid, "layer": layer_name, "region": region})
    return rows


def build_forward_battery(batch_size: int) -> list:
    """构造 (method_name, input_tensor) 候选电池；按序试，首个成功返回张量者胜。"""
    B = batch_size
    return [
        ("encode_flat", torch.randn(B, 3 * 64 * 64)),       # 视觉 [B,12288]
        ("encode_flat", torch.randn(B, 80, 100)),            # 听觉 mel [B,80,100]
        ("encode", torch.randn(B, 64)),                      # 触觉/通用 [B,64]
        ("encode", torch.randn(B, 128)),                     # 通用 [B,128]
        ("forward", torch.randint(0, 1000, (B, 64))),        # 语言 input_ids [B,64]
        ("forward", torch.randn(B, 128)),                    # 通用 [B,128]
        ("forward", torch.randn(B, 64)),                     # 通用 [B,64]
    ]


def try_capture(comp, batch_size: int) -> tuple:
    """对组件跑 forward 电池，返回 (output_tensor, method_used) 或抛异常。"""
    battery = build_forward_battery(batch_size)
    last_err = None
    saw_empty = False  # 见到 2D/3D 张量但 batch 维为 0
    for method_name, inp in battery:
        fn = getattr(comp, method_name, None)
        if fn is None:
            continue
        try:
            with torch.no_grad():
                out = fn(inp)
            if isinstance(out, torch.Tensor) and out.dim() in (2, 3):
                if out.shape[0] > 0:
                    return out.detach().float(), method_name
                saw_empty = True
                continue
            # 有时返回 tuple/dict，取首个张量
            if isinstance(out, (tuple, list)):
                for o in out:
                    if isinstance(o, torch.Tensor) and o.dim() in (2, 3):
                        if o.shape[0] > 0:
                            return o.detach().float(), method_name
                        saw_empty = True
            if isinstance(out, dict):
                for o in out.values():
                    if isinstance(o, torch.Tensor) and o.dim() in (2, 3):
                        if o.shape[0] > 0:
                            return o.detach().float(), method_name
                        saw_empty = True
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    if saw_empty:
        raise RuntimeError("空输出(shape[0]==0)，无有效表示可诊断")
    if last_err is not None:
        raise last_err
    raise RuntimeError("无可用 forward 方法/输出非张量")


def diagnose_one(row: dict, registry: dict, cfg: dict,
                 br_params: dict | None = None, reg_def_params: dict | None = None) -> dict:
    """单组件诊断：解析→实例化→forward→算指标。"""
    br_params = br_params or {}
    reg_def_params = reg_def_params or {}
    cid = row["id"]
    rec = {
        "component": cid,
        "region": row["region"],
        "layer": row["layer"],
        "mode": "",
        "entropy": "",
        "entropy_std": "",
        "curvature": "",
        "curvature_std": "",
        "shape": "",
        "method": "",
        "status": "undiagnosable",
        "reason": "",
        "param_source": "",
    }
    # 1) registry 解析
    reg = registry.get(cid)
    if not reg:
        rec["reason"] = "registry 未注册"
        return rec
    file_rel, cls_name = reg
    # 2) 导入类
    try:
        cls = resolve_class(file_rel, cls_name)
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"导入失败: {str(e)[:80]}"
        return rec
    # 3) 实例化（P695：参数源与引擎 brain_region_loader cls(**params) 对齐）
    # 先解析并写入 param_source（即便随后 cls() 失败，审计列也如实留痕=已尝试的源）
    _src, _ = resolve_param_source(cid, br_params, reg_def_params)
    rec["param_source"] = _src
    try:
        comp, ptag = instantiate_with_params(cls, cid, br_params, reg_def_params)
        rec["param_source"] = ptag
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"实例化失败: {str(e)[:80]}"
        return rec
    if not isinstance(comp, torch.nn.Module):
        rec["reason"] = "非 nn.Module"
        return rec
    comp.eval()
    # 4) forward 抓表示
    try:
        B = int(cfg.get("batch_size", 8))
        out, method = try_capture(comp, B)
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"forward 失败: {str(e)[:80]}"
        return rec
    # 5) 形状校验 + 指标
    try:
        strict = bool(cfg.get("strict_3d", True))
        m = dispatch_metrics(out, strict_3d=strict)
        rec["mode"] = m["mode"]
        rec["entropy"] = f"{m['entropy_mean']:.4f}"
        rec["entropy_std"] = f"{m['entropy_std']:.4f}"
        rec["curvature"] = f"{m['curvature_mean']:.4f}" if not math.isnan(m["curvature_mean"]) else "nan"
        rec["curvature_std"] = f"{m['curvature_std']:.4f}"
        rec["shape"] = "x".join(str(s) for s in out.shape)
        rec["method"] = method
        rec["status"] = "ok"
        rec["reason"] = ""
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"指标计算失败: {str(e)[:80]}"
    return rec


def _empty_rec(cid: str, region: str, layer: str) -> dict:
    return {
        "component": cid, "region": region, "layer": layer, "mode": "",
        "entropy": "", "entropy_std": "", "curvature": "", "curvature_std": "",
        "shape": "", "method": "", "status": "undiagnosable", "reason": "",
        "param_source": "",
    }


def capture_four_head_strict(cfg: dict) -> dict:
    """语言链严格口径：直接实例化 FourHeadLanguageModel（注册默认参数），
    torch register_forward_hook 挂 output_norm（lm_head 之前），
    合成 input_ids[B,seq_len] forward 一次抓 [B,T,896]，走严格口径。
    脑区 wernicke_area。运行时 hook，不改源码。"""
    rec = _empty_rec("four_head_language_model", "wernicke_area", "assembled")
    try:
        from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel
        B = int(cfg.get("batch_size", 8))
        T = int(cfg.get("sequence_length", 32))
        model = FourHeadLanguageModel(
            vocab_size=151936, d_model=896, n_layers=24, n_heads=14,
            num_kv_heads=2, d_ff=4864, max_seq_len=32768, cognitive_dim=128,
            d_intent=256, workspace_dim=256, num_loops=4,
            adaptive_loops=True, max_loops=8,
        )
        model.eval()
        cap = {}
        h = model.output_norm.register_forward_hook(
            lambda mod, inp, out: cap.update(out=out.detach()))
        with torch.no_grad():
            ids = torch.randint(0, 151936, (B, T))
            model(ids)
        h.remove()
        Z = cap["out"].float()
        m = sequence_metrics(Z)
        rec.update(mode="strict_3d",
                   entropy=f"{m['entropy_mean']:.4f}",
                   entropy_std=f"{m['entropy_std']:.4f}",
                   curvature=f"{m['curvature_mean']:.4f}" if not math.isnan(m["curvature_mean"]) else "nan",
                   curvature_std=f"{m['curvature_std']:.4f}",
                   shape="x".join(str(s) for s in Z.shape),
                   method="hook:output_norm", status="ok", reason="")
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"four_head 直接实例化/hook 失败: {str(e)[:90]}"
    return rec


def capture_vision_adaptive(cfg: dict) -> dict:
    """视觉适配口径：直接实例化 VisionEncoderL425，image_flat[B,12288]
    → encode_flat → [B,128]，适配口径。脑区 retina_v1。"""
    rec = _empty_rec("vision_encoder_l425", "retina_v1", "consumed")
    try:
        from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
        B = int(cfg.get("batch_size", 8))
        v = VisionEncoderL425()
        v.eval()
        with torch.no_grad():
            out = v.encode_flat(torch.randn(B, 3 * 64 * 64))
        Z = out.float()
        m = batch_adaptive_metrics(Z)
        rec.update(mode="adaptive_2d",
                   entropy=f"{m['entropy_mean']:.4f}",
                   entropy_std=f"{m['entropy_std']:.4f}",
                   curvature=f"{m['curvature_mean']:.4f}" if not math.isnan(m["curvature_mean"]) else "nan",
                   curvature_std=f"{m['curvature_std']:.4f}",
                   shape="x".join(str(s) for s in Z.shape),
                   method="encode_flat", status="ok", reason="")
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"vision_encoder 直接实例化失败: {str(e)[:90]}"
    return rec


def main() -> None:
    # 读配置
    uni = yaml.safe_load(open(UNIFIED_YAML, "r", encoding="utf-8"))
    cfg = uni.get("representation_geometry_diagnosis", {})
    if not cfg.get("enabled", False):
        print("[skip] representation_geometry_diagnosis.enabled=false")
        return
    print(f"[cfg] layers={cfg.get('component_layers')} batch_size={cfg.get('batch_size')} strict_3d={cfg.get('strict_3d')}")

    registry = load_registry_index()
    print(f"[registry] 索引 {len(registry)} 个组件")

    # [P6xx] 实例化参数源（与引擎 brain_region_loader cls(**params) 对齐）
    br_params = load_brain_region_params_map()
    reg_def_params = load_registry_default_params_map()
    print(f"[param-src] brain_regions yaml params {len(br_params)} 条; registry default_params {len(reg_def_params)} 条")

    rows = collect_candidates(cfg)
    print(f"[candidates] {len(rows)} 个组件待诊断")

    results = []
    for row in rows:
        r = diagnose_one(row, registry, cfg, br_params, reg_def_params)
        results.append(r)
        tag = "OK " if r["status"] == "ok" else "SKIP"
        print(f"  [{tag}] {r['component']:<40} {r['mode']:<12} ent={r['entropy']:<8} curv={r['curvature']:<8} [{r['param_source']:<28}] {r['reason'][:40]}")

    # 专用捕获路径：语言链严格口径 + 视觉适配口径（直接实例化，不经整引擎装配）
    # 说明：整引擎 CPU 装配为分钟级且 58 组件易超时；此处直接实例化目标类（与 engine 装配同源），
    #       output_norm 用运行时 hook（不改源码），拿到论文口径的 [B,T,896] / [B,128]。
    print("\n[专用路径] 语言链 four_head 严格口径 + 视觉 vision_encoder 适配口径 ...")
    dedicated = [capture_four_head_strict(cfg), capture_vision_adaptive(cfg)]
    # 去重：若通用路径已诊断过同名组件，专用路径覆盖之（取更准的口径）
    seen = {r["component"] for r in results if r["status"] == "ok"}
    for d in dedicated:
        if d["component"] in seen:
            results = [r for r in results if r["component"] != d["component"]]
        results.append(d)
        tag = "OK " if d["status"] == "ok" else "SKIP"
        print(f"  [{tag}] {d['component']:<40} {d['mode']:<12} ent={d['entropy']:<8} curv={d['curvature']:<8} {d['reason'][:50]}")

    # 写 CSV（param_source 追加为最末列，前 12 列位置与含义不变，兼容既有 tmp/geometry_report.csv 消费方）
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ["component", "region", "layer", "mode", "entropy", "entropy_std",
              "curvature", "curvature_std", "shape", "method", "status", "reason",
              "param_source"]
    with open(REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(r)

    # 终端摘要
    ok = [r for r in results if r["status"] == "ok"]
    skip = [r for r in results if r["status"] != "ok"]
    print("\n" + "=" * 70)
    print(f"诊断完成：可诊断 {len(ok)} / 不可诊断 {len(skip)} / 总计 {len(results)}")
    print(f"CSV 报告：{REPORT_CSV}")
    if ok:
        print("\n--- 可诊断组件指标 ---")
        print(f"{'component':<32} {'region':<22} {'mode':<12} {'ent':<8} {'curv':<8} {'shape'}")
        for r in ok:
            print(f"{r['component']:<32} {r['region']:<22} {r['mode']:<12} {r['entropy']:<8} {r['curvature']:<8} {r['shape']}")
    if skip:
        print("\n--- 不可诊断组件（如实标注原因）---")
        for r in skip:
            print(f"  {r['component']:<32} [{r['layer']}] {r['reason']}")

    # ---- 判读要点 ----
    print("\n" + "=" * 70)
    print("判读要点")
    print("=" * 70)
    ok_rows = [r for r in results if r["status"] == "ok" and r["entropy"] != ""]
    # 曲率分位
    curvs = [float(r["curvature"]) for r in ok_rows if r["curvature"] not in ("", "nan")]
    ents = [float(r["entropy"]) for r in ok_rows if r["entropy"] != ""]
    if curvs:
        curvs_sorted = sorted(curvs)
        n = len(curvs_sorted)
        lo = curvs_sorted[max(0, n // 4)]
        hi = curvs_sorted[min(n - 1, 3 * n // 4)]
        med = curvs_sorted[n // 2]
        print(f"曲率分布（弧度，0=直线/π=折返）: 下四分位={lo:.3f} 中位={med:.3f} 上四分位={hi:.3f}")
        print("  · 低曲率（<1.0）: 路径平滑，假说上接近类脑表示（注意：也可能是秩退化/塌缩）")
        print("  · 高曲率（>2.5）: 振荡/噪声路径，表示在样本间剧烈跳变")
    if ents:
        ent_max = max(ents)
        print(f"熵分布（nats，0=秩退化，上限≈log N）: 范围=[{min(ents):.3f}, {ent_max:.3f}]")
        low_ent = [r["component"] for r in ok_rows if float(r["entropy"]) < 0.05]
        print(f"  · 熵≈0（<0.05，秩退化/塌缩）: {low_ent if low_ent else '无'}")
        print("  · 熵高=分布均匀（信息承载广），但双刃剑：过高也可能是未学到结构的随机噪声")
    # "活着但表示质量差"交叉：alive 层里高曲率或低熵的点名
    alive_ok = [r for r in ok_rows if r["layer"] == "alive"]
    bad_alive = [r for r in alive_ok
                 if (r["curvature"] not in ("", "nan") and float(r["curvature"]) > 2.5)
                 or (r["entropy"] != "" and float(r["entropy"]) < 0.05)]
    if bad_alive:
        print("\n  [活着但表示质量差] alive 名单中高曲率/秩退化点名:")
        for r in bad_alive:
            print(f"    - {r['component']:<30} ent={r['entropy']:<8} curv={r['curvature']:<8} {r['mode']}")
    print("\n说明：'平滑即类脑'为假说应用，非 fMRI 实证；本报告仅刻画模型内部表示几何。")
    print("      随机初始化权重下低熵属正常（未训练塌缩）；训练后重测才能看出表示演化。")


if __name__ == "__main__":
    main()
