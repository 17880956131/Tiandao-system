# -*- coding: utf-8 -*-
"""P1057-A1 UnifiedMultimodalEncoder 模态类型标记（modal-type embedding）目标测试。

覆盖（小规模 CPU/后端默认设备核验，不触发重型训练）：
  1. 开关关闭：不创建标记参数，标记叠加为恒等映射，前向基线路径可用。
  2. 开关开启：标记参数挂入本 nn.Module 参数树，requires_grad，可被反传更新。
  3. 不同模态标记向量可区分；同一 latent 叠加不同模态标记后结果不同；未登记模态不注入。
  4. 开启态输出形状正确、finite；视觉分支走 data/datasets/apple/raw/images 真实像素帧。
  5. 顺带核验 P1057 清单 A3：懒加载视觉骨干参数是否挂入宿主参数树（如实探测，不预设结论）。

路径全部由 Path(__file__).resolve().parents[N] 相对项目根推导；禁止硬编码绝对路径。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TEMP", str(ROOT / "tmp" / "pytmp"))
os.environ.setdefault("TMP", str(ROOT / "tmp" / "pytmp"))
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")

pytest.importorskip("torch")

import torch  # noqa: E402

LATENT_DIM = 128
_MODALITIES = ["vision", "audio", "touch", "text"]


def _patch_modal_config(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """把 config_router 的配置读取替换为内存内开关配置（不改仓库 yaml）。"""
    from common.L3_0_base.config import config_router as cr

    payload: Dict[str, Any] = {
        "unified_multimodal_encoder": {
            "modal_type_embedding": {
                "enabled": enabled,
                "modalities": list(_MODALITIES),
                "embed_dim": None,
                "scale": 1.0,
            }
        }
    }
    monkeypatch.setattr(cr, "load_yaml_config", lambda name, required=False: payload)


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
            return ids + [0] * (seq_len - len(ids))

    return _Shim()


def _make_encoder(monkeypatch: pytest.MonkeyPatch, enabled: bool):
    from common.L4_1_models.integrations.unified_multimodal_encoder import (
        UnifiedMultimodalEncoder,
    )

    _patch_modal_config(monkeypatch, enabled)
    return UnifiedMultimodalEncoder(latent_dim=LATENT_DIM)


def _device(enc) -> torch.device:
    return next(enc.parameters()).device


def test_off_no_modal_params_and_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """关闭态：无标记参数；叠加助手为恒等映射；基线前向形状/finite 正常。"""
    enc = _make_encoder(monkeypatch, enabled=False)

    assert enc._modal_emb_enabled is False
    assert enc.modal_embedding is None
    modal_names = [n for n, _ in enc.named_parameters() if "modal_embedding" in n]
    assert modal_names == [], f"关闭态不应出现标记参数: {modal_names}"

    x = torch.randn(2, LATENT_DIM, device=_device(enc))
    y = enc._apply_modal_embedding("vision", x)
    assert y is x, "关闭态叠加助手应原样返回 latent（恒等）"
    assert torch.equal(x, y)

    enc.eval()
    t = torch.randn(2, 3, 32, 32, device=_device(enc))
    out = enc.forward(t)
    assert out.shape == (2, LATENT_DIM)
    assert torch.isfinite(out).all()


def test_on_parameters_registered_and_trainable(monkeypatch: pytest.MonkeyPatch) -> None:
    """开启态：标记 Embedding 挂入参数树、requires_grad，反传后梯度非空且 finite。"""
    enc = _make_encoder(monkeypatch, enabled=True)

    assert enc._modal_emb_enabled is True
    assert isinstance(enc.modal_embedding, torch.nn.Embedding)
    assert enc.modal_embedding.weight.shape == (len(_MODALITIES), LATENT_DIM)

    named = dict(enc.named_parameters())
    assert "modal_embedding.weight" in named, "标记参数未挂入 nn.Module 参数树"
    assert named["modal_embedding.weight"].requires_grad is True

    device = _device(enc)
    vision_batch = torch.randn(2, 3, 32, 32, device=device)
    loss, _ = enc._train_step_internal(vision_batch=vision_batch, text_batch=["apple", "tree"])
    assert torch.isfinite(loss).all(), "训练 loss 含 nan/inf"
    loss.backward()

    grad = enc.modal_embedding.weight.grad
    assert grad is not None, "标记参数未收到梯度（无法被优化器训练）"
    assert torch.isfinite(grad).all(), "标记参数梯度含 nan/inf"


def test_markers_distinguishable(monkeypatch: pytest.MonkeyPatch) -> None:
    """各模态标记向量互不相同；零 latent 叠加后按模态可区分；未登记模态不注入。"""
    enc = _make_encoder(monkeypatch, enabled=True)
    emb = enc.modal_embedding.weight

    rows = {m: emb[i] for i, m in enumerate(_MODALITIES)}
    for i, mi in enumerate(_MODALITIES):
        for mj in _MODALITIES[i + 1 :]:
            assert not torch.allclose(rows[mi], rows[mj]), f"{mi}/{mj} 标记向量相同"

    zero = torch.zeros(1, LATENT_DIM, device=_device(enc))
    marked = {m: enc._apply_modal_embedding(m, zero.clone()) for m in _MODALITIES}
    for i, mi in enumerate(_MODALITIES):
        for mj in _MODALITIES[i + 1 :]:
            assert not torch.allclose(marked[mi], marked[mj]), f"{mi}/{mj} 叠加后 latent 相同"

    unknown = enc._apply_modal_embedding("unknown_modality", zero.clone())
    assert torch.equal(unknown, zero), "未登记模态应保持基线（不注入标记）"


def test_on_output_shape_finite_real_images(monkeypatch: pytest.MonkeyPatch) -> None:
    """开启态：真实苹果像素帧经视觉分支 + 标记叠加，输出形状正确且 finite。"""
    import numpy as np

    shim = _dataset_shim()
    batch = shim._build_dataset_batch()
    assert batch is not None and batch.get("images") is not None, "未取到真实像素帧"
    assert batch.get("_source") == "dataset_real"

    images = np.asarray(batch["images"])
    assert images.ndim == 4 and images.shape[1] == 3, f"真实帧形状非法: {images.shape}"
    assert images.std() > 1e-6, "像素 std≈0，疑似零向量/占位帧"

    enc = _make_encoder(monkeypatch, enabled=True)
    enc.eval()
    vision_batch = torch.from_numpy(images).float().to(_device(enc))
    feat = enc.encode_vision_trainable(vision_batch)
    marked = enc._apply_modal_embedding("vision", feat)

    assert marked.shape == (images.shape[0], LATENT_DIM), f"输出形状非法: {marked.shape}"
    assert torch.isfinite(marked).all(), "开启态视觉 latent 含 nan/inf"


def test_a3_vision_backbone_param_tree_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """A3 探测：懒加载视觉骨干参数是否进入宿主 encoder.parameters()。

    结论如实记录到 P1057 文档；本测试只保证探测可运行，不预设挂载成立与否。
    骨干加载失败（环境缺依赖）时 skip，不冒充通过。
    """
    enc = _make_encoder(monkeypatch, enabled=False)
    enc._ensure_vision_backbone()
    backbone = enc._vision_backbone
    if backbone is None:
        pytest.skip("视觉骨干未加载（环境缺依赖），A3 参数树探测跳过")

    # 宿主 encoder 本身是 nn.Module；视觉骨干宿主类型需单独判定。
    host_is_nn_module = isinstance(enc, torch.nn.Module)
    backbone_is_nn_module = isinstance(backbone, torch.nn.Module)

    inner_model = getattr(backbone, "model", None)
    inner_params: List[Any] = list(inner_model.parameters()) if isinstance(inner_model, torch.nn.Module) else []
    host_param_ids = {id(p) for p in enc.parameters()}
    mounted = [p for p in inner_params if id(p) in host_param_ids]

    enc._a3_host_is_nn_module = host_is_nn_module
    enc._a3_backbone_is_nn_module = backbone_is_nn_module
    enc._a3_inner_total = len(inner_params)
    enc._a3_inner_mounted = len(mounted)

    # 源码事实：VisionEncoderVisual 继承 BaseModule→ToolBase（纯 Python 基类，非 nn.Module），
    # 不提供 parameters() 接口；本断言锁定这一已核实事实，避免后续误判为已挂载。
    assert not backbone_is_nn_module, "视觉骨干宿主应为非 nn.Module（与 P1055 缺陷一致）"
