# -*- coding: utf-8 -*-
"""P290 单文件硬线专项 — checkpoint 分片落盘 / 回载验证测试。

覆盖三层：
  L1 生产侧：tensor_shard 引擎（单文件/张量二级切分/int8 条目/字节分片）
              + whole_brain_train._write_shards / _read_ckpt / _resolve_ckpt
  L2 闸门：  落盘文件实测尺寸 ≤ max_shard_mb（ok 标志 + dir_max_file_mb 复核）
  L3 治理：  config 驱动阈值（unified_training.yaml checkpoint_governance）
"""
import importlib.util
import json
import os
import sys

import pytest
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

from common.L2_0_tools.modeling.checkpoint import tensor_shard as ts  # noqa: E402


# ───────────────────────── L1: tensor_shard 引擎 ─────────────────────────

def test_ts_single_file_under_budget(tmp_path):
    """总量 ≤ 阈值 → 单文件紧凑落盘（兼容旧格式），实测 ≤ 阈值。"""
    td = {"a": torch.randn(64), "b": torch.randn(32)}
    info = ts.save_tensor_dict(td, str(tmp_path), "component_00_a", 500.0)
    assert info["single"] == "component_00_a.pt"
    assert info["parts"] is None
    assert info["ok"] is True
    assert info["max_size_mb"] <= 500.0
    back = ts.load_tensor_dict(str(tmp_path), info)
    assert torch.allclose(back["a"], td["a"])
    assert torch.allclose(back["b"], td["b"])


def test_ts_forced_tensor_split_roundtrip(tmp_path):
    """单张量 > 阈值 → 沿 dim0 二级切分，每片 ≤ 阈值且拼接无损。"""
    big = torch.randn(200000)
    info = ts.save_tensor_dict({"w": big}, str(tmp_path), "component_01_w", 0.5)
    assert info["single"] is None
    assert info["n_parts"] >= 2
    assert len(info["parts"]) == info["n_parts"]
    assert info["ok"] is True
    assert info["max_size_mb"] <= 0.5
    assert ts.dir_max_file_mb(str(tmp_path)) <= 0.5
    back = ts.load_tensor_dict(str(tmp_path), info)
    assert back["w"].shape == big.shape
    assert torch.allclose(back["w"], big)


def test_ts_int8_entry_split_roundtrip(tmp_path):
    """int8 量化条目 {q,scale,dtype,shape} 切分后拼 q、scale 取首片。"""
    q = torch.randint(-127, 127, (200000,), dtype=torch.int8)
    entry = {"q": q, "scale": 0.00390625, "dtype": "float32", "shape": (200000,)}
    info = ts.save_tensor_dict({"qk": entry}, str(tmp_path), "component_02_q", 0.05)
    assert info["single"] is None
    assert info["n_parts"] >= 2
    assert info["max_size_mb"] <= 0.05
    back = ts.load_tensor_dict(str(tmp_path), info)
    assert back["qk"]["q"].dtype == torch.int8
    assert back["qk"]["scale"] == 0.00390625
    assert tuple(back["qk"]["shape"]) == (200000,)
    assert torch.equal(back["qk"]["q"], q)


def test_ts_save_object_byte_split_roundtrip(tmp_path):
    """嵌套 optimizer 态无法按张量切分 → 字节级分片，可无损回载。"""
    obj = {"state": {0: {"exp_avg": torch.randn(30000),
                         "exp_avg_sq": torch.randn(30000)}}}
    info = ts.save_object(obj, str(tmp_path), "optimizer", 0.05)
    assert info["byte_split"] is True
    assert info["single"] is None
    assert info["max_size_mb"] <= 0.05
    assert all(n.endswith(".bin") for n in info["parts"])
    back = ts.load_object(str(tmp_path), info)
    assert torch.allclose(back["state"][0]["exp_avg"], obj["state"][0]["exp_avg"])


def test_ts_dir_max_file_mb_scans_all_files(tmp_path):
    """L2 复核：目录最大尺寸统计覆盖所有文件（非仅 *.pt）。"""
    (tmp_path / "a.pt").write_bytes(b"0" * 1024)
    (tmp_path / "b.bin").write_bytes(b"0" * (1024 * 1024))
    assert ts.dir_max_file_mb(str(tmp_path)) >= 1.0


# ─────────────────── L1/L2: whole_brain_train 集成 ───────────────────

@pytest.fixture(scope="module")
def wbt():
    """加载脚本模块；脚本导入期会替换 sys.stdout（见脚本第 31 行），
    此处先用一次性内存流顶替，避免其 TextIOWrapper 析构时关闭 pytest 捕获流。"""
    import io as _io
    path = os.path.join(_ROOT, "scripts", "whole_brain_train.py")
    so, se = sys.stdout, sys.stderr
    shield = _io.TextIOWrapper(_io.BytesIO(), encoding="utf-8")
    sys.stdout = shield
    try:
        spec = importlib.util.spec_from_file_location("wbt_p290", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.stdout, sys.stderr = so, se
    return mod


class _Comp:
    """最小含参组件（无 save_state → 走 state_dict 回退路径）。"""

    def __init__(self, vals):
        self.p = torch.nn.Parameter(vals)

    def get_trainable_params(self):
        return [self.p]

    def state_dict(self):
        return {"p": self.p.detach().cpu()}

    def load_state_dict(self, sd, strict=False):
        self.p.data.copy_(sd["p"])


class _Reg:
    def __init__(self, comps):
        self._c = comps

    def get_trainable(self):
        return self._c


def test_save_load_roundtrip_shard_dir(tmp_path, wbt):
    """_save_components_ckpt 落分片目录 + manifest，_load_components_ckpt 可续训。"""
    c0, c1 = torch.randn(50), torch.randn(30)
    reg = _Reg({"alpha": _Comp(c0), "beta": _Comp(c1)})
    info = wbt._save_components_ckpt(reg, 20, str(tmp_path), int8=False,
                                     max_shard_mb=500.0, cloud_safe_mb=2048.0)
    assert info["ok_size_under_shard_mb"] is True
    assert info["ok_size_under_cloud_mb"] is True
    assert info["max_size_mb"] <= 500.0
    assert os.path.exists(info["manifest"])
    man = json.load(open(info["manifest"], encoding="utf-8"))
    assert man["format"] == "shard_dir"
    assert man["global_step"] == 20
    assert set(man["components"]) == {"alpha", "beta"}
    assert man["n_files"] == len(man["files"])
    ck = wbt._read_ckpt(info["dir"])
    assert torch.allclose(ck["components"]["alpha"]["state"]["p"], c0)
    reg2 = _Reg({"alpha": _Comp(torch.zeros(50)), "beta": _Comp(torch.zeros(30))})
    r = wbt._load_components_ckpt(info["dir"], reg2)
    assert r["ok"] is True and r["loaded"] == 2
    assert torch.allclose(reg2.get_trainable()["alpha"].p.detach(), c0)
    assert torch.allclose(reg2.get_trainable()["beta"].p.detach(), c1)


def test_write_shards_size_gate(tmp_path, wbt):
    """L2 闸门：单组件超阈 → 二级切分，落盘文件全部 ≤ max_shard_mb。"""
    states = {"big": {"ok": True, "component": "big",
                      "state": {"p": torch.randn(200000)}, "meta": {}}}
    info = wbt._write_shards(str(tmp_path), "step_1", 1, states, None, False,
                             0.5, 2048.0)
    assert info["ok_size_under_shard_mb"] is True
    assert info["shards"] >= 2
    assert info["max_size_mb"] <= 0.5
    assert ts.dir_max_file_mb(info["dir"]) <= 0.5
    back = wbt._read_ckpt(info["dir"])
    assert torch.allclose(back["components"]["big"]["state"]["p"],
                          states["big"]["state"]["p"])


def test_resolve_ckpt_latest_step(tmp_path, wbt):
    """续训目标解析：目录根自动取步数最大的 step_<N>。"""
    reg = _Reg({"alpha": _Comp(torch.randn(8))})
    wbt._save_components_ckpt(reg, 5, str(tmp_path), max_shard_mb=500.0)
    wbt._save_components_ckpt(reg, 30, str(tmp_path), max_shard_mb=500.0)
    resolved = wbt._resolve_ckpt(str(tmp_path))
    assert os.path.basename(resolved) == "step_30"
    # 单文件/分片目录原样返回
    assert wbt._resolve_ckpt(resolved) == resolved


# ─────────────────────── L3: config 驱动阈值 ───────────────────────

def test_ckpt_limits_config_driven(wbt):
    """阈值来自 unified_training.yaml checkpoint_governance（非硬编码）。"""
    lim = wbt._read_ckpt_limits()
    assert lim["max_shard_mb"] == 500.0
    assert lim["cloud_safe_mb"] == 2048.0
    import yaml
    # P327: 优先走配置路由，不再硬编码 configs/ 路径
    try:
        from common.L3_0_base.config.config_router import get_config_path
        p = get_config_path("unified_training")
    except Exception:
        p = os.path.join(_ROOT, "configs", "training", "unified_training.yaml")
    g = (yaml.safe_load(open(p, encoding="utf-8")) or {}).get(
        "checkpoint_governance") or {}
    assert g.get("max_shard_mb") == 500
    assert g.get("cloud_safe_mb") == 2048


def test_no_giant_single_file_write_path():
    """回归防线：GB 级单文件写法（components_<step>.pt / _q8.pt）已彻底移除。"""
    src = open(os.path.join(_ROOT, "scripts", "whole_brain_train.py"),
               encoding="utf-8").read()
    assert "components_{step}" not in src
    assert "step_{step}" in src
    assert 'manifest.json' in src
    assert '.replace(".pt", f"_q{bits}.pt")' not in src
