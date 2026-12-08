# -*- coding: utf-8 -*-
"""[P439 O6 路径2] 权重运行时动态探针 测试

覆盖 verify_weight_probe 四场景：
- ok：白名单真实文件（Qwen GGUF）探针全段指纹匹配
- rejected：探针条目命中但内容被篡改 → 拒绝加载（钩子返回 False）
- unknown：未登记探针的文件 → 放行（零回归）
- 钩子 _verify_or_skip：真实文件 True / 篡改文件 False

rejected 场景采用"项目内临时小文件 + 临时探针条目"注入（避免复制 397MB 真实模型），
测试结束恢复配置原样。运行：pytest tests/common/test_weight_probe.py -v
"""
import hashlib
import os

import pytest
import yaml

from common.L2_0_tools.modeling.weights.unified_weight_loader import (
    UnifiedWeightLoader)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL_GGUF = os.path.join(
    ROOT, "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
CFG_PATH = os.path.join(ROOT, "configs/model/weight_integrity.yaml")


def _sha256_chunk(path, offset, length):
    with open(path, "rb") as f:
        f.seek(offset)
        return hashlib.sha256(f.read(length)).hexdigest()


@pytest.fixture()
def loader():
    return UnifiedWeightLoader()


def test_ok_real_qwen_gguf(loader):
    """真实登记文件：三段探针指纹全匹配 → ok"""
    if not os.path.exists(REAL_GGUF):
        pytest.skip("真实 Qwen GGUF 不存在")
    result = loader.verify_weight_probe(REAL_GGUF)
    assert result["status"] == "ok", result


def test_hook_accepts_real_file(loader):
    """加载钩子：真实文件放行"""
    if not os.path.exists(REAL_GGUF):
        pytest.skip("真实 Qwen GGUF 不存在")
    assert loader._verify_or_skip(REAL_GGUF) is True


def test_unknown_for_unregistered(tmp_path, loader):
    """未登记探针文件：unknown 放行（零回归）"""
    f = tmp_path / "unregistered.gguf"
    f.write_bytes(os.urandom(4096))
    result = loader.verify_weight_probe(str(f))
    assert result["status"] == "unknown", result


def test_rejected_when_tampered(loader, tmp_path):
    """探针条目命中但内容被篡改 → rejected 且钩子拒绝加载"""
    if not os.path.exists(REAL_GGUF):
        pytest.skip("真实 Qwen GGUF 不存在")
    # 1. 项目内临时文件（保证相对路径匹配探针条目）；指纹=篡改前内容
    tmp_f = os.path.join(ROOT, "data/training_cache/_probe_test.gguf")
    data = bytearray(os.urandom(4096))
    head_hash = hashlib.sha256(bytes(data[:2048])).hexdigest()
    mid_hash = hashlib.sha256(bytes(data[2048:4096])).hexdigest()
    with open(tmp_f, "wb") as f:
        f.write(bytes(data))
    with open(tmp_f, "r+b") as f:
        f.seek(2048)
        b = f.read(1)
        f.seek(2048)
        f.write(bytes([b[0] ^ 0xFF]))   # 篡改 mid 段（指纹仍用篡改前）

    rel = os.path.relpath(tmp_f, ROOT).replace("\\", "/")
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        orig_text = f.read()
    try:
        cfg = yaml.safe_load(orig_text)
        probes = cfg["weight_integrity"].setdefault("probes", [])
        probes.append({
            "path": rel,
            "segments": [
                {"name": "head", "offset": 0, "length": 2048,
                 "sha256": head_hash},
                {"name": "mid", "offset": 2048, "length": 2048,
                 "sha256": mid_hash},
            ],
        })
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        result = loader.verify_weight_probe(tmp_f)
        assert result["status"] == "rejected", result
        assert result["reason"] == "probe_mismatch"
        assert loader._verify_or_skip(tmp_f) is False
    finally:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            f.write(orig_text)
        if os.path.exists(tmp_f):
            os.remove(tmp_f)


def test_no_probe_table_skipped(loader):
    """探针表无条目：skipped（配置层零回归）"""
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        orig_text = f.read()
    try:
        cfg = yaml.safe_load(orig_text)
        probes = (cfg.get("weight_integrity") or {}).get("probes") or []
        if not probes:
            pytest.skip("配置本来无探针表")
        cfg["weight_integrity"]["probes"] = []
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        result = loader.verify_weight_probe(REAL_GGUF)
        assert result["status"] == "skipped", result
    finally:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            f.write(orig_text)
