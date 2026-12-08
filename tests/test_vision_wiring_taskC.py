# -*- coding: utf-8 -*-
"""taskC 视觉/多模态接线目标测试。

覆盖活性链上本次打通的三点（小规模 CPU 推理，不触发完整训练）：
  1. 管道引擎经 `_includes` 聚合装配，serial_stages 真实非空（默认装配 + information_flow 两路对账）。
  2. 数据集批次把 data/datasets/apple/raw/images 真实像素帧装入 batch["images"]（非零、非占位）。
  3. 真实帧 → visual_features(128) → vision_z(64) → WholeBrainAE.forward 真实命中 vision 分支。

路径全部由 Path(__file__).resolve().parents[N] 相对项目根推导；不硬编码绝对路径。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TEMP", str(ROOT / "tmp" / "pytmp"))
os.environ.setdefault("TMP", str(ROOT / "tmp" / "pytmp"))


def _dataset_shim():
    """构造仅含数据集 Mixin 依赖的轻量对象（不装配全脑）。"""
    from systems.whole_brain_system.L5_1_system.serve_train_coordinator_dataset_mixin import (
        ServeTrainCoordinatorDatasetMixin,
    )

    class _Shim(ServeTrainCoordinatorDatasetMixin):
        def __init__(self) -> None:
            self._call_stats: Dict[str, int] = {}
            self._total_trained_steps = 0

        def _encode_text_ids(self, text: str, seq_len: int) -> List[int]:
            ids = [ord(c) % 2048 for c in (text or "")[:seq_len]]
            ids += [0] * (seq_len - len(ids))
            return ids

    return _Shim()


def test_pipeline_serial_stages_assembled() -> None:
    """默认装配与 information_flow 两路都应聚合出非空 serial_stages。"""
    from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

    default_engine = UnifiedPipelineEngine()
    flow_engine = UnifiedPipelineEngine("configs/model/cognitive/assembly/information_flow.yaml")

    default_stages = default_engine._flow_config.get("serial_stages", [])
    flow_stages = flow_engine._flow_config.get("serial_stages", [])

    assert len(default_stages) > 0, "默认装配 serial_stages 为空（`_includes` 未聚合）"
    assert len(flow_stages) > 0, "information_flow serial_stages 为空"
    default_names = [s.get("stage") for s in default_stages]
    flow_names = [s.get("stage") for s in flow_stages]
    assert default_names == flow_names


def test_dataset_batch_real_images() -> None:
    """数据集批次必须带真实像素帧，且像素非全零（排除零向量/占位）。"""
    shim = _dataset_shim()
    batch = shim._build_dataset_batch()
    assert batch is not None, "数据集批次为 None"

    images = batch.get("images")
    assert images is not None, "数据集批次 images 为 None（真实像素帧未接入）"
    assert batch.get("_source") == "dataset_real"
    assert batch.get("images_source") == "dataset_real"

    import numpy as np

    arr = np.asarray(images)
    assert arr.ndim == 4 and arr.shape[1] == 3, f"images 形状非法: {arr.shape}"
    assert arr.std() > 1e-6, "像素 std≈0，疑似零向量/占位帧"


def test_vision_z_consumed_by_whole_brain_ae() -> None:
    """真实帧编码出 vision_z 后，WholeBrainAE vision 分支被真实命中。"""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")

    import numpy as np
    import torch

    shim = _dataset_shim()
    batch = shim._build_dataset_batch()
    assert batch is not None and batch.get("images") is not None

    from common.L4_1_models.integrations.unified_multimodal_encoder import (
        get_unified_encoder,
    )
    from common.L4_1_models.integrations.whole_brain_ae import WholeBrainAE

    images = np.asarray(batch["images"])
    encoder = get_unified_encoder(latent_dim=128)
    img0 = images[0]
    img_hw = np.transpose(img0, (1, 2, 0))
    img_u8 = np.clip(img_hw * 255.0, 0, 255).astype(np.uint8)
    feat = encoder.encode_vision(img_u8)
    visual_features = torch.from_numpy(feat).float().unsqueeze(0)
    vision_z = visual_features[:, :64].detach().clone()

    assert torch.isfinite(vision_z).all(), "vision_z 含 nan/inf"

    ae = WholeBrainAE(vision_dim=64, system_enabled=False)
    ae.eval()
    device = next(ae.parameters()).device
    vision_z = vision_z.to(device)

    _, zs_empty, _ = ae.forward({})
    assert "vision" not in zs_empty, "无 vision_z 时不应命中 vision 分支"

    _, zs_real, mse_real = ae.forward({"vision_z": vision_z})
    assert "vision" in zs_real, "真实 vision_z 未命中 WholeBrainAE vision 分支"
    assert "vision" in mse_real
