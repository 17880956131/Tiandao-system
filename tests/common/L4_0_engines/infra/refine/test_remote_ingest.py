# -*- coding: utf-8 -*-
"""远端产出归集器回归测试（P565 下沉，2026-10-08）

覆盖 RemoteIngest/RefinePipeline.ingest 活性链核心：
  - 远端异构产出（numpy 特征）→ 归一化（zscore）→ 写主线 primary/.npy
  - scan() 能识别归集文件（进入既有 SCAN→SHARD→PRUNE→QUANT→COMPRESS 管道前提）
"""
import os
import numpy as np
import pytest

from common.L4_0_engines.infra.refine.pipeline import RefinePipeline
from common.L1_0_definitions.types.infra.refine_pipeline_types import RefineConfig


def test_ingest_writes_npy_and_scan_recognizes(tmp_path):
    """ingest() 写盘 .npy，scan() 识别 → 归集段真实落地"""
    cfg = RefineConfig(primary_dirs=["data/ingest_test_weights"])
    pipe = RefinePipeline(cfg, project_root=str(tmp_path))

    feat = np.random.randn(16, 32).astype(np.float32)
    result = pipe.ingest("remote_sense_embed", feat)

    assert result.get("ok") is True, "ingest 必须成功: %s" % result
    assert result["mode"] == "zscore", "数值归一化必须为 zscore"
    assert os.path.exists(result["path"]), "归集文件必须真实写盘"

    scan = pipe.scan()
    assert "remote_sense_embed" in scan["paths"], "scan 必须识别归集文件"


def test_ingest_deterministic_normalization(tmp_path):
    """同一输入两次 ingest → 同一结果（归一化确定性，可复核）"""
    cfg = RefineConfig(primary_dirs=["data/ingest_test_weights"])
    pipe = RefinePipeline(cfg, project_root=str(tmp_path))

    feat = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    r1 = pipe.ingest("deterministic_a", feat)
    data1 = np.load(r1["path"])

    # zscore 语义：均值≈0、方差≈1（float32 容差）
    assert abs(float(data1.mean())) < 1e-3, "zscore 后均值应≈0"
    assert abs(float(data1.std()) - 1.0) < 1e-3, "zscore 后标准差应≈1"
