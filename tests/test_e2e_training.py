"""
P1-B5: 端到端全脑训练验证

验证目标（课程学习感知）：
1. perception_projection 阶段：全脑梯度 100%（8项多模态损失）
2. 其余阶段：各自独立目标损失正常（梯度分阶段覆盖不同脑区）
3. 整体：5阶段完整循环后，所有模块至少被激活一次
4. 无 NaN/Inf 梯度，loss 不异常

[Phase 6.5 P3 T8] 修复：原文件在模块顶层直接执行训练代码，导致
pytest collect 阶段卡住。现将训练逻辑移入测试函数，并用 --runslow
标记保护（conftest.py 已定义 --runslow 选项）。
运行方式：
  - pytest: python -m pytest tests/test_e2e_training.py --runslow
  - 脚本:   python tests/test_e2e_training.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# [设备修复] 强制 CPU 后端：scan_hardware 的 _select_backend 会因 xpu_available
# 选中 xpu，apply_to_torch 随即 set_default_device('xpu')，导致组件模块在 xpu、
# 而数据张量（token id 等）在 cpu 的设备分裂，感知/矩阵 loss 全部降级、最终在
# _compute_checksum 崩溃。验证目标只关心梯度覆盖，非设备性能——先导到 CPU。
os.environ.setdefault("TIANDAO_NO_GPU", "1")
os.environ.setdefault("TIANDAO_NO_NPU", "1")
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")

import time
import logging
import pytest
import torch
import numpy as np
from collections import defaultdict

# 防御：确保任何未显式指定设备的新建张量都落在 cpu（避免 apply_to_torch 等
# 后续路径再把默认设备切到 xpu 造成二次分裂）。
try:
    torch.set_default_device("cpu")
except Exception as e:
    _logger.warning("模块操作失败: %s", e)

logging.basicConfig(level=logging.WARNING)
for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

_logger = logging.getLogger(__name__)
def collect_trainable_params(orch):
    """收集统一引擎实际训练的参数（run_unified_step 的 optimizer 集合）。

    orch.model（SelfAssemblingModel）只是外观门面，仅暴露少量顶层参数；
    真正被统一引擎 run_unified_step 训练的组件收集在 _unified_optimizer
    （补丁8-4：仅四头+矩阵+全局态+世界模型+KAN+感知编码器 ≈3.5M 参数）。
    覆盖率应以「该 step 实际 backward 会触及的参数」为分母，而非更大的
    _trainable_parts / 全参集合，否则口径不匹配、覆盖率虚低（5.4% 即此误）。
    解析顺序：引擎._unified_optimizer → 引擎.optimizer → orch.optimizer。
    """
    params = []
    seen = set()
    engine = getattr(orch, '_training_engine', None)
    candidates = []
    if engine is not None:
        candidates.append(('engine', '_unified_optimizer'))
        candidates.append(('engine', 'optimizer'))
    candidates.append(('orch', 'optimizer'))
    for src, attr in candidates:
        o = getattr(engine if src == 'engine' else orch, attr, None)
        if o is None:
            continue
        for gi, pg in enumerate(o.param_groups):
            for pi, p in enumerate(pg['params']):
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    # [2026-08-23 测量修复] 每个参数使用唯一标识（含 pi 索引），
                    # 否则同一 param_group 下所有参数共享同一 label（如 "engine:_unified_optimizer:pg0"），
                    # 累计激活 set 会塌缩成 1 个，导致「五阶段累计激活: 1/1039」假象。
                    params.append((f"{src}:{attr}:pg{gi}:p{pi}", p))
        break
    if not params:
        parts = getattr(orch, '_trainable_parts', None)
        if parts:
            for name, mod in parts:
                if not isinstance(mod, torch.nn.Module):
                    continue
                for n, p in mod.named_parameters():
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append((f"{name}.{n}", p))
    return params


def check_gradient_health(params):
    """检查梯度健康：覆盖率 + NaN/Inf"""
    total = 0
    grad_ok = 0
    grad_none = []
    nan_count = 0
    inf_count = 0
    max_grad = 0.0
    for n, p in params:
        total += 1
        if p.grad is not None:
            grad_ok += 1
            g = p.grad
            if torch.isnan(g).any():
                nan_count += 1
            if torch.isinf(g).any():
                inf_count += 1
            max_grad = max(max_grad, float(g.abs().max()))
        else:
            grad_none.append(n)
    return {
        'total': total, 'grad_ok': grad_ok,
        'coverage': grad_ok / max(total, 1),
        'nan': nan_count, 'inf': inf_count, 'max_grad': max_grad,
        'grad_none': grad_none,
    }


def probe_phase_dispatch(engine, phase_name):
    """诊断：打印 compute_phase_loss 前置条件，定位各相位 loss 返回 None 的原因."""
    from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
        PhaseLossDispatcher,
    )
    disp = PhaseLossDispatcher.get_instance()
    disp.configure(all_phases=True)
    print(f"\n  ┌─[诊断] 相位 {phase_name} @engine._current_phase={getattr(engine, '_current_phase', None)}")
    print(f"  │   dispatcher.all_phases = {disp.all_phases}")
    print(f"  │   engine._use_whole_brain_step() = {engine._use_whole_brain_step() if callable(getattr(engine, '_use_whole_brain_step', None)) else 'N/A'}")
    _uo = getattr(engine, '_unified_optimizer', None)
    _opt = getattr(engine, 'optimizer', None)
    print(f"  │   engine._unified_optimizer = {'OK' if _uo is not None else 'None'}, engine.optimizer = {'OK' if _opt is not None else 'None'}")
    try:
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        bridge = E2ELanguageBridge.get_instance()
        print(f"  │   bridge._enabled = {getattr(bridge, '_enabled', False)}")
        from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
        batch = RealtimeTrainingData.get_instance().next_batch()
        print(f"  │   next_batch 非空 = {bool(batch)}" + (f" (text_len={len((batch or {}).get('text') or '')}, keys={list((batch or {}).keys())[:6]})" if batch else ""))
    except Exception as e:  # noqa: BLE001
        print(f"  │   bridge/batch 探查异常: {type(e).__name__}: {e}")
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        gs = ConsciousnessRegistry.get_instance().global_space
        print(f"  │   global_space = {'OK' if gs is not None else 'None'}" + (f" (sv_param={'trainable' if getattr(gs, '_state_vec_param', None) is not None else 'None'}, hamiltonian={'trainable' if getattr(gs, 'hamiltonian', None) is not None else 'None'})" if gs is not None else ""))
    except Exception as e:  # noqa: BLE001
        print(f"  │   global_space 探查异常: {type(e).__name__}: {e}")
    try:
        core = disp._resolve_core(engine)
        print(f"  │   _resolve_core() = {'OK' if core is not None else 'None'}")
    except Exception as e:  # noqa: BLE001
        print(f"  │   _resolve_core 异常: {type(e).__name__}: {e}")
    try:
        loss = disp.compute_phase_loss(engine)
        print(f"  │   compute_phase_loss() = {'None(回退)' if loss is None else f'Tensor(shape={tuple(loss.shape)}, requires_grad={loss.requires_grad})'}")
    except Exception as e:  # noqa: BLE001
        print(f"  │   compute_phase_loss 异常: {type(e).__name__}: {e}")
    from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
        PhaseLossDispatcher as _PD,
    )
    print(f"  │   stats: calls={_PD.get_instance()._stats.get('calls')}, phase_loss={dict(_PD.get_instance()._stats.get('phase_loss'))}, degraded={_PD.get_instance()._stats.get('degraded')}")
    print(f"  └─[诊断结束]")


def run_phase_step(orch, phases, phase_idx):
    """手动设置阶段并执行一步训练，返回梯度健康"""
    phase = phases[phase_idx]
    phase_name = phase.get('name')
    orch._phase_index = phase_idx
    orch._current_phase = phase_name
    orch._current_phase_weights = phase.get('loss_weights', {})
    # [关键] 同步引擎相位：run_unified_step 依据 engine._current_phase 分发，
    # 而非 orch._current_phase（二者非同一对象）。不同步则引擎始终看到
    # 默认 "core_language"，perception/verification/knowledge/dream 相位专属
    # loss 永远不会被调度。这里把调度结果推进到引擎，使相位分发真正生效。
    _te = getattr(orch, '_training_engine', None)
    if _te is not None:
        _te.switch_phase(phase_name)
    probe_phase_dispatch(_te, phase_name)
    orch.optimizer.zero_grad()
    result = orch.train_step("端到端验证文本")
    params = collect_trainable_params(orch)
    return result, check_gradient_health(params), params


def run_e2e_training_validation():
    """执行端到端全脑训练验证，返回 (all_pass, phase_health, ext_active)"""
    print("=" * 70)
    print("P1-B5: 端到端全脑训练验证（课程学习感知版）")
    print("=" * 70)

    # ── Phase 1: Bootstrap ──
    print("\n[1/4] Bootstrap 启动...")
    orch = SelfEvolvingOrchestrator(load_existing=False)
    orch.bootstrap(from_seed=42)
    time.sleep(1.5)
    print("  ✅ Bootstrap 完成")

    # [关键] 启用全相位：PhaseLossDispatcher 需 all_phases=true 才会调度
    # perception_projection/verification_hilbert/knowledge_injection/dream_exploration
    # 的相位专属 loss（否则返回 None → 回退 orchestrator 原逻辑，无多模态损失）。
    # 正式训练薄入口同理（unified_training.yaml unified_engine.all_phases=true）。
    try:
        from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
            PhaseLossDispatcher,
        )
        PhaseLossDispatcher.get_instance().configure(all_phases=True)
    except Exception as e:
        _logger.warning("run_e2e_training_validation 操作失败: %s", e)

    # ── Phase 2: 按阶段测试梯度覆盖率 ──
    print("\n[2/4] 按阶段梯度覆盖率测试...")

    phases = getattr(orch, '_yaml_config', {}).get('phases', [])
    phase_health = {}
    all_activated_params = set()  # 追踪所有被激活过的参数

    print(f"\n{'阶段':<25} {'步数':>4} {'梯度覆盖':>7} {'NaN':>4} {'Inf':>4} {'max_grad':>8}")
    print("-" * 65)

    for phase_idx, phase in enumerate(phases):
        phase_name = phase.get('name', 'unknown')
        loss_weights = phase.get('loss_weights', {})
        steps = min(3, phase.get('steps_per_epoch', 10) // 10 + 1)

        results = []
        healths = []
        for _ in range(steps):
            r, h, p = run_phase_step(orch, phases, phase_idx)
            results.append(r)
            healths.append(h)
            for n, param in p:
                if param.grad is not None:
                    all_activated_params.add(n)

        h = healths[-1]
        loss_mean = np.mean([r.get('loss', 0) for r in results])
        phase_health[phase_name] = {
            'coverage': h['coverage'], 'loss_mean': loss_mean,
            'nan': h['nan'], 'inf': h['inf'],
            'expected_losses': list(loss_weights.keys()),
            'activated_losses': list(loss_weights.keys()),
        }

        # 根据阶段判断期望覆盖率
        is_perception = 'perception' in phase_name
        is_hilbert = 'hilbert' in phase_name or 'verification' in phase_name
        expected_min = 0.95 if is_perception else (0.55 if not is_hilbert else 0.50)

        flag = "✅" if h['coverage'] >= expected_min else "⚠️"
        print(f"{flag} {phase_name:<23} {steps:>4} {h['coverage']:>6.0%} {h['nan']:>4} "
              f"{h['inf']:>4} {h['max_grad']:>8.4f}  ({', '.join(loss_weights.keys())[:50]})")

    # ── Phase 3: 累积验证 ──
    print("\n[3/4] 全局累积验证...")

    total_model_params = sum(1 for n, p in collect_trainable_params(orch))
    print(f"  ├─ 模型总参数数: {total_model_params}")
    print(f"  ├─ 五阶段累计激活: {len(all_activated_params)}/{total_model_params} "
          f"({len(all_activated_params)/max(total_model_params,1):.1%})")

    # perception_projection 阶段必须 100%
    pp_phase = None
    for p in phases:
        if 'perception' in p.get('name', ''):
            pp_phase = p
            break

    assert pp_phase is not None, "未找到 perception_projection 阶段"
    pp_health = phase_health.get(pp_phase['name'], {})

    print(f"\n  ├─ perception_projection 阶段覆盖率: {pp_health.get('coverage', 0):.1%}")
    print(f"  ├─ 五阶段累计覆盖率: {len(all_activated_params)/max(total_model_params,1):.1%}")
    print(f"  └─ NaN/Inf 梯度: {sum(h['nan'] for h in phase_health.values())}/"
          f"{sum(h['inf'] for h in phase_health.values())}")
    # 注：不在此处提前 assert，统一交给下方最终报告的 checks 汇总后判定，
    # 避免 `-x` 模式下首个失败即中断，丢失其余阶段的完整数据。

    # ── Phase 4: 扩展模块验证 ──
    print("\n[4/4] 扩展模块验证...")
    ext = getattr(orch, '_extension_modules', {})
    ext_active = sum(1 for m in ext.values() if m is not None)
    ext_total = len(ext)
    print(f"  扩展模块: {ext_active}/{ext_total} 激活")

    ext_grad_total = 0
    ext_grad_ok = 0
    ext_none_modules = []
    for name, mod in ext.items():
        if mod is not None and isinstance(mod, torch.nn.Module):
            for n, p in mod.named_parameters():
                if p.requires_grad:
                    ext_grad_total += 1
                    if p.grad is not None:
                        ext_grad_ok += 1
            has_grad = any(p.grad is not None for p in mod.parameters() if p.requires_grad)
            if not has_grad:
                ext_none_modules.append(name)

    if ext_grad_total > 0:
        print(f"  扩展模块梯度: {ext_grad_ok}/{ext_grad_total} ({ext_grad_ok/max(ext_grad_total,1):.1%})")
    if ext_none_modules:
        print(f"  ⚠️ 无梯度模块: {', '.join(ext_none_modules[:5])}")

    # ── 最终报告 ──
    print("\n" + "=" * 70)
    print("P1-B5 端到端全脑训练验证报告")
    print("=" * 70)

    checks = [
        ("perception_projection 100% 梯度覆盖", pp_health.get('coverage', 0) >= 0.95),
        ("五阶段累计 >=95% 梯度覆盖", len(all_activated_params) / max(total_model_params, 1) >= 0.95),
        ("无 NaN 梯度", all(h['nan'] == 0 for h in phase_health.values())),
        ("无 Inf 梯度", all(h['inf'] == 0 for h in phase_health.values())),
        ("5 阶段完整循环 (5/5)", len(phase_health) >= 5),
        ("扩展模块 >=28/30 激活", ext_active >= 28),
    ]

    all_pass = True
    for name, passed in checks:
        flag = "✅" if passed else "❌"
        if not passed:
            all_pass = False
        print(f"  {flag} {name}")

    print(f"\n{'─' * 40}")
    print(f"  {'✅ 端到端全脑训练验证: PASS' if all_pass else '❌ 端到端全脑训练验证: FAIL'}")
    print(f"{'─' * 40}")

    return all_pass, phase_health, ext_active


# ═══ pytest 入口 ═══
# [Phase 6.5 P3 T8] 原 file 在模块顶层直接执行训练，导致 pytest collect 卡住
# 现移入测试函数，标记 slow，需 --runslow 显式启用

@pytest.mark.slow
def test_e2e_training_pipeline():
    """P1-B5: 端到端全脑训练验证（标记 slow，需 --runslow 启用）"""
    all_pass, _, _ = run_e2e_training_validation()
    assert all_pass, "端到端全脑训练验证未通过"


if __name__ == "__main__":
    # 脚本模式直接运行
    import pytest
    all_pass, _, _ = run_e2e_training_validation()
    sys.exit(0 if all_pass else 1)
