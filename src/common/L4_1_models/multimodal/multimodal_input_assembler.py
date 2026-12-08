# -*- coding: utf-8 -*-
"""多源输入组装器（[P427] 脑区 → 认知意识矩阵的配置驱动接线层）

解决：P177 认知意识矩阵 9 源门控空转（全 src 无 multi_source_inputs 生产端）。
机制：
  1. 扫描 configs/model/brain_regions/*.yaml 中 language_branch.enabled=true 的脑区
  2. 从 SharedLatentSpace（P204 脑区数据总线）按 latent_key 读取各脑区 latent
  3. 维度校验：latent 维度 != 门控声明维度（_source_dims）时跳过并记录
     （投影适配属于对齐训练阶段，接口阶段不硬投影）
  4. 组装 multi_source_inputs 字典返回，供语言区 forward/generate 注入

约束（P363/P145）：
  - 纯配置驱动，无硬编码源表
  - 所有失败静默降级返回 None，不影响主链路
"""
import glob
import logging
import os

import torch

logger = logging.getLogger(__name__)

# 门控声明维度：认知意识矩阵 _source_dims（four_head_model.py CognitiveAwarenessMatrix）
# [P427] 已配置化：优先读 configs/model/multimodal_input.yaml（config_router），
# 注册表缺失时回退内置表（兼容旧调用方；测试可注入 source_dims 覆盖）
_SOURCE_DIMS = {
    "uls": 256, "world_model": 8, "vision": 256, "auditory": 256,
    "memory": 256, "emotion": 256, "decision": 256, "reasoning": 256,
    "attention": 256,
}

_DEFAULT_ADAPTER_MODE = "skip"  # [P427] 默认跳过=零回归；pad_truncate 可配置开启


def _load_source_dims_config():
    """[P427] 从配置路由读 source_dims + 适配模式（P363，回退内置表）"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _cfg = load_yaml_config("multimodal_input")
        _dims = dict(_SOURCE_DIMS)
        _dims.update((_cfg.get("source_dims") or {}))
        _mode = (_cfg.get("adapter") or {}).get("mode", _DEFAULT_ADAPTER_MODE)
        return _dims, _mode
    except Exception as e:
        logger.warning("_load_source_dims_config 执行失败: %s", e)
        return dict(_SOURCE_DIMS), _DEFAULT_ADAPTER_MODE


def _adapt_dimension(latent: torch.Tensor, target_dim: int, mode: str) -> torch.Tensor:
    """[P427] 维度适配层：latent 尾维 → 门控声明维度

    - skip: 不匹配返回 None（调用方跳过）
    - pad_truncate: 尾维中心截断 / 右补零到 target_dim（P406 同款形状对齐，
      信息稀疏但可接；保留原 dtype 不变）
    - project: 线性投影需可训练参数（对齐训练阶段），v1 不实现返回 None
    """
    cur_dim = latent.shape[-1]
    if cur_dim == target_dim:
        return latent
    if mode == "pad_truncate":
        out = latent
        if cur_dim > target_dim:
            start = (cur_dim - target_dim) // 2
            out = out[..., start:start + target_dim]
        elif cur_dim < target_dim:
            pad = [0, target_dim - cur_dim]
            out = torch.nn.functional.pad(out, pad)
        return out
    return None  # skip / project(v1 未实现) → 调用方跳过

_DEFAULT_REGIONS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..",
    "configs", "model", "brain_regions")


def _load_language_branches(regions_dir: str = None) -> list:
    """扫描脑区 yaml，返回所有 language_branch.enabled=true 的配置项

    Returns:
        [{"region": str, "target_source": str, "latent_key": str, "latent_dim": int}, ...]
    """
    regions_dir = regions_dir or _DEFAULT_REGIONS_DIR
    branches = []
    for path in sorted(glob.glob(os.path.join(regions_dir, "*.yaml"))):
        try:
            import yaml
            cfg = yaml.safe_load(open(path, encoding="utf-8"))
        except Exception as e:
            logger.debug("读取脑区配置失败 %s: %s", path, e)
            continue
        lb = (cfg or {}).get("language_branch") or {}
        if not lb.get("enabled"):
            continue
        region = (cfg.get("component") or {}).get("brain_region") or os.path.splitext(os.path.basename(path))[0]
        branches.append({
            "region": region,
            "target_source": lb.get("target_source", region),
            "latent_key": lb.get("latent_key", region),
            "latent_dim": int(lb.get("latent_dim", 0) or 0),
        })
    return branches


def assemble_multimodal_inputs(
    regions_dir: str = None,
    source_dims: dict = None,
    device: str = "cpu",
) -> dict:
    """从共享潜空间组装 multi_source_inputs（脑区 → 认知意识矩阵）

    Args:
        regions_dir: brain_regions 目录（默认自动定位）
        source_dims: 门控声明维度表（默认 _SOURCE_DIMS；测试可注入）
        device: latent 放置设备

    Returns:
        {"vision": Tensor(batch, dim), ...} 仅含 enabled + 维度匹配的源；
        无可用源返回 {}（不是 None，便于调用方区分"未启用"与"组装失败"）
    """
    source_dims = source_dims or _load_source_dims_config()[0]
    adapter_mode = _load_source_dims_config()[1]
    branches = _load_language_branches(regions_dir)
    if not branches:
        return {}

    from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace

    result = {}
    skipped = []
    for b in branches:
        key = b["latent_key"]
        latent = None
        try:
            latent = SharedLatentSpace.get_latent(key)
        except Exception as e:
            logger.debug("读取共享潜空间 %s 失败: %s", key, e)
        if latent is None:
            # 备用：直接用 region 名（P204 写入 key = region_name + output_targets）
            try:
                latent = SharedLatentSpace.get_latent(b["region"])
            except Exception as e:
                logger.warning("assemble_multimodal_inputs 执行失败: %s", e)
                latent = None
        if latent is None:
            skipped.append(f"{b['region']}(总线无 {key})")
            continue
        if not isinstance(latent, torch.Tensor):
            latent = torch.as_tensor(latent)
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)
        # 维度校验/适配：[P427] 不匹配时按配置模式适配
        #   skip（默认）→ 跳过记录（对齐训练前零回归）
        #   pad_truncate → 尾维中心截断/右补零到门控维度（P406 同款形状对齐）
        declared = source_dims.get(b["target_source"])
        if declared is not None and latent.shape[-1] != declared:
            adapted = _adapt_dimension(latent, declared, adapter_mode)
            if adapted is None:
                skipped.append(f"{b['region']}(dim {latent.shape[-1]} != 门控 {declared}, 模式={adapter_mode})")
                continue
            latent = adapted
            logger.debug("[P427] 维度适配 %s: → %d (模式=%s)",
                         b["region"], latent.shape[-1], adapter_mode)
        result[b["target_source"]] = latent.to(device)

    if skipped:
        logger.info("[P427] 组装器跳过 %d 个源: %s", len(skipped), "; ".join(skipped))
    return result


def inject_language_branch_from_bus(model, regions_dir: str = None, device: str = "cpu") -> dict:
    """便捷入口：读总线 → 组装 multi_source_inputs（供训练/推理注入语言区）

    若模型已持有多源输入（显式传入），不应调用本函数。
    """
    return assemble_multimodal_inputs(regions_dir=regions_dir, device=device)
