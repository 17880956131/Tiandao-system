# -*- coding: utf-8 -*-
"""[checkpoint 权重持久化专项] 落盘 → 加载 → 消费 往返验证。

覆盖 P227 §六 item 1 门控：scripts/start.py::_CKPT_INCLUDE_SUBSTRINGS 白名单
补 motor/vocal 前缀后，v3 检查点（format_version>=3，权重存于 ckpt["modules"]）
的 motor_system 组件权重可被 CheckpointLoadingMixin 消费。

历史缺口：加载侧只做扁平 key+shape 匹配，对 v3 的 {模块路径: state_dict}
结构恒返回 0（"存了但用不上"）→ 本文件锁定修复后的行为，防回归。

L8：全部为纯 CPU 单测，不依赖硬件 / 注册表 / 真实 251MB 检查点。
"""
from __future__ import annotations

import ast
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from whole_brain.assembler.checkpoint_loading_mixin import (  # noqa: E402
    CheckpointLoadingMixin,
)
from whole_brain.assembler._data_models import RegionActivation  # noqa: E402
from common.L4_1_models.neural.special.motor_cortex import (  # noqa: E402
    MotorCortex,
)

# 运行时模块路径模板（evidence: dynamic.py:512-521 以 brain_region 作 region 键）
_MOTOR_PATH = (
    "system.self_evol_orch._brain_soul._assembler"
    "._regions.motor_system.components.motor_cortex"
)
_VOCAL_PREFIX = "vocal_planner."


def _read_start_const(name: str):
    """从 scripts/start.py 源码提取函数内局部常量（如白/黑名单元组）。

    这些常量定义在 cmd_train 内部，非模块级 → 无法 import，只能 AST 解析。
    """
    src_path = os.path.join(ROOT, "scripts", "start.py")
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return tuple(ast.literal_eval(node.value))
    raise AssertionError(f"未找到常量 {name}（scripts/start.py）")


class _Loader(CheckpointLoadingMixin):
    """最小加载侧替身：只提供 mixin 消费 v3 所需的 _regions / _config。"""

    def __init__(self, regions):
        self._regions = regions
        self._config = {}
        # 强制 weight-pipeline 关闭（默认关、零回归），避免读真实 YAML
        self._CheckpointLoadingMixin__pipeline_cfg = {
            "enabled": False, "enforce": False, "brain_regions": {},
        }


def _make_loader(component, comp_name="motor_cortex", region="motor_system"):
    ra = RegionActivation(region=region, level="dormant", intensity=0.0)
    ra.components[comp_name] = component
    return _Loader({region: ra})


def _trained_sd(module, offset: float = 0.05) -> dict:
    """构造"已训练"state_dict：原权重 + offset，并转 fp16（同落盘压缩）。"""
    out = {}
    for k, v in module.state_dict().items():
        if not torch.is_floating_point(v):
            continue
        out[k] = (v.detach().clone() + offset).half()
    return out


def _make_v3_ckpt(sd: dict, path: str = _MOTOR_PATH) -> dict:
    return {
        "step": 1,
        "total_steps": 1,
        "timestamp": "2026-09-11 00:00:00",
        "format_version": 3,
        "modules": {path: sd},
        "excluded": [],
        "included": ["motor_system"],
        "optimizer_state": None,
        "scheduler_state": None,
    }


# ────────────────────────── 白名单门控（结构性回归） ──────────────────────────

def test_whitelist_admits_motor_module_path():
    """白名单子串命中 → start.py:1333 的 `if not any(...)` 不会跳过 motor 路径。"""
    incl = _read_start_const("_CKPT_INCLUDE_SUBSTRINGS")
    assert any(t in _MOTOR_PATH.lower() for t in incl), \
        "motor_system 模块路径未被白名单覆盖，vocal/motor 权重无法落盘"


def test_blacklist_does_not_drop_motor_module_path():
    """黑名单为大小写敏感全路径判断（start.py:1330），motor 路径不应被排除。"""
    excl = _read_start_const("_CKPT_EXCLUDE_SUBSTRINGS")
    assert not any(t in _MOTOR_PATH for t in excl)


# ────────────────────────── 路径解析 ──────────────────────────

def test_parse_region_comp_from_path_ok():
    region, comp = CheckpointLoadingMixin._parse_region_comp_from_path(
        _MOTOR_PATH)
    assert region == "motor_system"
    assert comp == "motor_cortex"


def test_parse_region_comp_from_path_failure():
    assert CheckpointLoadingMixin._parse_region_comp_from_path(
        "system.orch.some.jepa_encoder") == (None, None)
    assert CheckpointLoadingMixin._parse_region_comp_from_path(
        "") == (None, None)


# ────────────────────────── 核心往返：落盘 → 加载 → 消费 ──────────────────────────

def test_v3_roundtrip_loads_motor_cortex_and_vocal_planner():
    motor = MotorCortex()  # state_dim=64, output_dim=64, vocal_param_dim=16
    loader = _make_loader(motor)

    before = {k: v.detach().clone() for k, v in motor.state_dict().items()}
    trained = _trained_sd(motor)
    ckpt = _make_v3_ckpt(trained)

    loaded = loader._apply_v3_modules_to_regions(ckpt, "roundtrip")

    assert loaded == len(trained), "v3 路径解析后应有全部参数命中"
    after = motor.state_dict()
    for k, exp_fp16 in trained.items():
        assert torch.allclose(after[k].float(), exp_fp16.float(), atol=1e-3), k

    # vocal_planner（本项目核心目标）确实被真实注入
    vp_keys = [k for k in trained if k.startswith(_VOCAL_PREFIX)]
    assert vp_keys, "MotorCortex 应含 vocal_planner 子模块"
    for k in vp_keys:
        assert not torch.allclose(before[k], after[k]), f"{k} 未被注入"


def test_apply_ckpt_sd_to_regions_dispatches_v3():
    """第二消费端 _load_training_checkpoints → _apply_ckpt_sd_to_regions。"""
    motor = MotorCortex()
    loader = _make_loader(motor)
    trained = _trained_sd(motor)
    ckpt = _make_v3_ckpt(trained)  # 含 step/timestamp 等 meta 键

    loaded = loader._apply_ckpt_sd_to_regions(ckpt, "step_00000001.pt")

    assert loaded == len(trained), \
        "meta 键使 nested 判定为 False 的 v3 误走扁平匹配 → 恒 0（已修复）"
    after = motor.state_dict()
    for k, exp_fp16 in trained.items():
        assert torch.allclose(after[k].float(), exp_fp16.float(), atol=1e-3), k


def test_non_region_path_matches_by_leaf_name():
    """非脑区路径（如 ...jepa_encoder）按路径末段名匹配同名组件。"""
    comp = torch.nn.Linear(4, 3)
    ra = RegionActivation(region="lang", level="dormant", intensity=0.0)
    ra.components["jepa_encoder"] = comp
    loader = _Loader({"lang": ra})

    trained = {(k): (v.detach() + 0.1).half()
               for k, v in comp.state_dict().items()}
    ckpt = _make_v3_ckpt(trained, path="system.orch.some.jepa_encoder")

    loaded = loader._apply_v3_modules_to_regions(ckpt)

    assert loaded == len(trained)
    for k, exp_fp16 in trained.items():
        assert torch.allclose(comp.state_dict()[k].float(), exp_fp16.float(),
                              atol=1e-3), k


# ────────────────────────── L8 / 零回归 ──────────────────────────

def test_v3_without_modules_returns_zero():
    motor = MotorCortex()
    loader = _make_loader(motor)
    ckpt = {"format_version": 3, "step": 1}  # 无 modules
    assert loader._apply_v3_modules_to_regions(ckpt) == 0
    assert loader._apply_ckpt_sd_to_regions(ckpt, "x.pt") == 0


def test_v3_empty_or_missing_region_returns_zero():
    motor = MotorCortex()
    loader = _make_loader(motor)
    # 空 modules
    assert loader._apply_v3_modules_to_regions(
        {"format_version": 3, "modules": {}}) == 0
    # 指向不存在的脑区
    sd = _trained_sd(motor)
    ckpt = _make_v3_ckpt(
        sd,
        path="sys._regions.unknown_region.components.motor_cortex")
    assert loader._apply_v3_modules_to_regions(ckpt) == 0


def test_legacy_flat_and_nested_still_load():
    """v1/v2 旧格式（无 format_version）行为不变，保证零回归。"""
    motor = MotorCortex()
    loader = _make_loader(motor)
    trained = _trained_sd(motor)

    # 扁平单组件
    assert loader._apply_ckpt_sd_to_regions(dict(trained), "flat.pt") == \
        len(trained)

    # cold_start 嵌套整包（顶层 key = 组件名）
    motor2 = MotorCortex()
    loader2 = _make_loader(motor2)
    assert loader2._apply_ckpt_sd_to_regions(
        {"motor_cortex": dict(trained)}, "cold.pt") == len(trained)


def test_v3_bad_payload_does_not_crash():
    """L8：modules/state_dict 类型异常均返回 0，不抛异常。"""
    motor = MotorCortex()
    loader = _make_loader(motor)
    assert loader._apply_v3_modules_to_regions(
        {"format_version": 3, "modules": "not-a-dict"}) == 0
    assert loader._apply_v3_modules_to_regions(
        {"format_version": 3,
         "modules": {_MOTOR_PATH: "not-a-dict"}}) == 0
    assert loader._apply_v3_modules_to_regions({"format_version": 3}) == 0


# ────────────────────────── 真实产线产物一致性（slow） ──────────────────────────

@pytest.mark.slow
def test_real_v3_checkpoint_paths_parse():
    """对真实 data/self_evolving/tiandao_main.pt 做路径解析一致性校验。

    确认 v3 分支的路径解析契约与真实落盘产物匹配（存在则校验，缺失则跳过）。
    """
    ckpt_path = os.path.join(ROOT, "data", "self_evolving", "tiandao_main.pt")
    if not os.path.exists(ckpt_path):
        pytest.skip("真实检查点不存在")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert int(ckpt.get("format_version", 0) or 0) >= 3
    modules = ckpt.get("modules")
    assert isinstance(modules, dict) and modules, "v3 检查点应含 modules 段"

    parsed = [CheckpointLoadingMixin._parse_region_comp_from_path(mk)
              for mk in modules]
    # 至少存在一条标准 ._regions.<r>.components.<c> 路径
    assert any(r is not None for r, _ in parsed), \
        "真实 v3 检查点未出现可解析的脑区路径"
    # 无匹配脑区时（当前尚未含 motor_system）应返回 0 而非崩溃
    loader = _Loader({})
    assert loader._apply_v3_modules_to_regions(ckpt, "real") == 0
