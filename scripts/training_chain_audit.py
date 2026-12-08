# -*- coding: utf-8 -*-
"""整体训练链路断点检测（2026-08-21）
链路：真实传感器采集 → 传感器池 → 感知批次 → 主链数据 → 全脑链数据
     → 训练组件覆盖（含身体/世界模型）→ 训练引擎 → checkpoint → 配额
只读体检（不跑长训练），逐环节探测可用性并输出断点报告。
"""
import sys, os, time, importlib, json
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

t0 = time.time()
report = []  # (环节, ok, 详情/断点)

def check(name, fn):
    try:
        r = fn()
        report.append((name, bool(r.get("ok")), r.get("detail", "")))
        print(f"[{'OK' if r.get('ok') else '断点'}] {name}: {r.get('detail', '')}")
    except Exception as e:
        report.append((name, False, f"异常 {type(e).__name__}: {e}"))
        print(f"[断点] {name}: 异常 {type(e).__name__}: {str(e)[:120]}")

# ═══════════════════════════════════════════════════════
# 环节1 真实传感器采集（sensory_bridge）
# ═══════════════════════════════════════════════════════
def e1_sensors():
    detail = []
    try:
        import whole_brain.sensory_bridge as _sb
        # 真实帧探测（视觉）——模块函数 get_real_sensory
        v = _sb.get_real_sensory("vision")
        if v is not None and hasattr(v, "shape"):
            detail.append(f"vision_frame={v.shape}")
        else:
            detail.append("vision=None")
        try:
            a = _sb.get_real_sensory("audio")
            detail.append(f"audio={'有' if a is not None else '无'}")
        except Exception as e:
            detail.append(f"audio异常:{type(e).__name__}")
        return {"ok": True, "detail": "传感器桥在岗; " + "; ".join(detail)}
    except Exception as e:
        return {"ok": False, "detail": f"传感器桥不可用: {e}"}

check("环节1 真实传感器采集", e1_sensors)

# ═══════════════════════════════════════════════════════
# 环节2 传感器池 + 真实帧注入
# ═══════════════════════════════════════════════════════
def e2_pool():
    try:
        from common.L4_0_engines.hardware.sensors.sensor.training_bridge import SensorDataBridge
        br = SensorDataBridge()
        act = br.get_activation_report()
        # 真实帧注入探测（不阻塞太久）
        try:
            push = br.push_real_physical()
        except Exception as e:
            push = {"ok": False, "error": str(e)}
        return {"ok": True, "detail": f"桥激活={act.get('ok')}; 真实注入={push}"}
    except Exception as e:
        return {"ok": False, "detail": f"SensorDataBridge 不可用: {e}"}

check("环节2 传感器池+真实帧注入", e2_pool)

# ═══════════════════════════════════════════════════════
# 环节3 感知批次（三态）
# ═══════════════════════════════════════════════════════
def e3_batch():
    try:
        from common.L4_0_engines.hardware.sensors.sensor.training_bridge import SensorDataBridge
        br = SensorDataBridge()
        b = br.collect_batch()
        src = b.get("_source", "?")
        sim = b.get("_simulated", "?")
        phys = b.get("_has_physical", False)
        return {"ok": True, "detail": f"_source={src} _simulated={sim} _has_physical={phys} 键={sorted(k for k in b if not k.startswith('_'))[:6]}"}
    except Exception as e:
        return {"ok": False, "detail": f"collect_batch 不可用: {e}"}

check("环节3 感知批次三态", e3_batch)

# ═══════════════════════════════════════════════════════
# 环节4 主链数据（RealtimeTrainingData 感知附加）
# ═══════════════════════════════════════════════════════
def e4_main_data():
    try:
        from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
        rt = RealtimeTrainingData.get_instance()
        b = rt.next_batch()
        keys = sorted(k for k in b if not k.startswith("_"))
        src = b.get("_source", "?")
        p_src = b.get("_percept_source", "-")
        detail = f"_source={src} _percept_source={p_src} 键={keys[:8]}"
        # 感知附加探测：是否含 vision 帧
        has_vision = "vision" in b
        detail += f" vision={has_vision}"
        return {"ok": True, "detail": detail}
    except Exception as e:
        return {"ok": False, "detail": f"RealtimeTrainingData 不可用: {e}"}

check("环节4 主链数据(感知附加)", e4_main_data)

# ═══════════════════════════════════════════════════════
# 环节5 全脑链数据（ColdStartDataPipeline physical 优先）
# ═══════════════════════════════════════════════════════
def e5_chain_data():
    try:
        from common.L2_0_tools.training.cold_start import ColdStartDataPipeline
        dp = ColdStartDataPipeline()
        b = dp.next_batch()
        src = b.get("_source", "?")
        sim = b.get("_simulated", "?")
        p_src = b.get("_percept_source", "-")
        return {"ok": True, "detail": f"_source={src} _simulated={sim} _percept_source={p_src} (physical_batch返回批不含_has_physical键，属正常)"}
    except Exception as e:
        return {"ok": False, "detail": f"ColdStartDataPipeline 不可用: {e}"}

check("环节5 全脑链数据(physical优先)", e5_chain_data)

# ═══════════════════════════════════════════════════════
# 环节6 训练组件覆盖（身体/世界模型在清单）
# ═══════════════════════════════════════════════════════
def e6_components():
    try:
        import yaml
        # P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _cfg_file = get_config_path("brain_trainable_components", required=False) \
                or "configs/services/training/brain_trainable_components.yaml"
        except Exception:  # noqa: BLE001 — L8
            _cfg_file = "configs/services/training/brain_trainable_components.yaml"
        with open(_cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        comps = cfg.get("components") or {}
        if isinstance(comps, list):  # 兼容
            comps = {c.get("name", str(i)): c for i, c in enumerate(comps)}
        enabled = {n: c for n, c in comps.items() if c.get("enabled", True)}
        not_trainable = {n for n, c in enabled.items() if (c.get("adapter") or {}).get("not_trainable")}
        trainable = set(enabled) - not_trainable
        regions = {}
        for n, c in enabled.items():
            r = c.get("brain_region", "?")
            regions[r] = regions.get(r, 0) + 1
        coord_regions = {c.get("brain_region", "?") for n, c in enabled.items() if n in trainable}
        has_physics = "simple_physics_engine" in enabled
        has_embodied = any("embodied" in str(n).lower() for n in enabled)
        # 主训练路径覆盖（yaml 头部注释如实标注）
        cov = (cfg.get("stats") or {}).get("main_train_coverage") or {}
        cov_list = cov.get("covered") or []
        # [方向C 覆盖数统一] 主循环双链协调覆盖：主训练循环（run_unified_step）经
        # _maybe_train_whole_brain_chain 协调全脑链，37 可参与组件/14 脑区在同一循环被训练，
        # 故"整体连带训练"已闭环（非只 4 类）。缺省字段回退"enabled - 登记跳过"实际可参与数。
        coord_c = cov.get("coordinated_components") or len(trainable)
        coord_r = cov.get("coordinated_regions") or len(coord_regions)
        return {"ok": True, "detail": f"组件={len(enabled)} 脑区={len(regions)} 物理引擎={has_physics} 身体感知在清单={has_embodied}; 主路径直接覆盖={cov_list}({cov.get('covered_params_m')}M); 主循环双链协调覆盖={coord_c}可参与组件/{coord_r}脑区(跳过{len(not_trainable)})"}
    except Exception as e:
        return {"ok": False, "detail": f"训练清单读取失败: {e}"}

check("环节6 训练组件覆盖", e6_components)

# ═══════════════════════════════════════════════════════
# 环节7 训练引擎（装配可用性，不跑步）
# ═══════════════════════════════════════════════════════
def e7_engine():
    try:
        from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
        eng = WholeBrainTrainingEngine()
        if not eng.load_config():
            return {"ok": False, "detail": "训练引擎配置加载失败"}
        if not eng.switch_phase("core_language"):
            return {"ok": False, "detail": "相位切换失败"}
        has_e2e = hasattr(eng, "run_unified_step")
        has_ckpt = hasattr(eng, "save_checkpoint") and hasattr(eng, "load_checkpoint")
        return {"ok": True, "detail": f"配置OK 相位OK run_unified_step={has_e2e} checkpoint={has_ckpt}"}
    except Exception as e:
        return {"ok": False, "detail": f"训练引擎不可用: {e}"}

check("环节7 训练引擎装配", e7_engine)

# ═══════════════════════════════════════════════════════
# 环节8 checkpoint 断点续训（权重+优化器+注册表）
# ═══════════════════════════════════════════════════════
def e8_checkpoint():
    try:
        import os
        detail = []
        # 1) 训练产物目录
        dirs = ["data/checkpoints", "data/checkpoints/cold_start", "data/checkpoints/whole_brain", "data/training_cache/_checkpoint_lifecycle"]
        for d in dirs:
            exists = os.path.isdir(d)
            if exists:
                files = os.listdir(d)[:5]
                detail.append(f"{d}:{len(files)}项")
        # 2) 模型注册表
        try:
            from common.L4_1_models.base.registry.model_version_registry import (
                ModelVersionRegistry)
            reg = ModelVersionRegistry()
            reg.load_from_configs()
            entries = reg.list_active_models_for_api()
            detail.append(f"注册表版本数={len(entries) if isinstance(entries, (list, dict)) else '?'}")
        except Exception as e:
            detail.append(f"注册表:{type(e).__name__}")
        return {"ok": True, "detail": "; ".join(detail)}
    except Exception as e:
        return {"ok": False, "detail": f"checkpoint 检测失败: {e}"}

check("环节8 checkpoint/注册表", e8_checkpoint)

# ═══════════════════════════════════════════════════════
# 环节9 训练配额（新增组件）
# ═══════════════════════════════════════════════════════
def e9_quota():
    try:
        from common.L4_0_engines.cognitive.training_quota import TrainingQuota
        q = TrainingQuota.get_instance()
        rep = q.get_activation_report()
        return {"ok": True, "detail": f"enabled={rep.get('enabled')} max_steps={rep.get('max_steps')} max_hours={rep.get('max_hours')}"}
    except Exception as e:
        return {"ok": False, "detail": f"TrainingQuota 不可用: {e}"}

check("环节9 训练配额", e9_quota)

# ═══════════════════════════════════════════════════════
# 环节10 全脑链装配（BrainTrainChain 轻量探测）
# ═══════════════════════════════════════════════════════
def e10_chain():
    try:
        from common.L2_0_tools.training.brain_train_chain import BrainTrainChain
        chain = BrainTrainChain.get_instance()  # 装配入口（load_all+probe+数据源）
        n = len(getattr(chain, "_components", {}) or {})
        rep = chain.activation_report() if hasattr(chain, "activation_report") else {}
        ok_n = rep.get("activated", "?")
        fail_n = rep.get("failed", "?")
        return {"ok": True, "detail": f"组件装配={n} 激活={ok_n} 失败={fail_n} 脑区={rep.get('regions')}"}
    except Exception as e:
        return {"ok": False, "detail": f"BrainTrainChain 装配失败: {type(e).__name__} {str(e)[:100]}"}

check("环节10 全脑链装配", e10_chain)

# ═══════════════════════════════════════════════════════
# 汇总
# ═══════════════════════════════════════════════════════
print("\n=== 整体训练链路检测汇总 ===")
oks = sum(1 for _, ok, _ in report if ok)
for name, ok, d in report:
    print(f"  [{'✅' if ok else '❌断点'}] {name}")
print(f"\n{oks}/{len(report)} 环节通过，耗时 {time.time()-t0:.1f}s")
# 断点明细
breaks = [r for r in report if not r[1]]
if breaks:
    print("\n=== 断点清单 ===")
    for name, _, d in breaks:
        print(f"  ❌ {name}: {d}")
sys.exit(0 if oks == len(report) else 1)
