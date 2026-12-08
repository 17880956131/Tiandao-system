# -*- coding: utf-8 -*-
"""[P118] 启动时配置一致性校验 — 避免维度漂移/路径缺失/设备不一致等问题复发

检查项：
1. 维度一致性：所有配置文件中的 time_steps/entity_dim/relation_dim/state_dim
2. 预训练权重：候选路径是否存在
3. 语料文件：配置中的语料路径是否存在
4. 设备配置：XPU/GPU/NPU 可用性与配置一致性

用法：
    from common.L4_1_models.matrix.config_consistency import check_config_consistency
    report = check_config_consistency()
    if report.has_errors:
        logger.warning("配置一致性校验失败: %s", report.summary())
"""
from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("config_consistency")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))


@dataclass
class ConsistencyReport:
    """配置一致性校验报告"""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    infos: List[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    def summary(self) -> str:
        parts = []
        if self.errors:
            parts.append(f"错误({len(self.errors)})")
        if self.warnings:
            parts.append(f"警告({len(self.warnings)})")
        if self.infos:
            parts.append(f"信息({len(self.infos)})")
        return ", ".join(parts) if parts else "全部通过"

    def log_all(self) -> None:
        for e in self.errors:
            logger.error("[配置校验] %s", e)
        for w in self.warnings:
            logger.warning("[配置校验] %s", w)
        for i in self.infos:
            logger.info("[配置校验] %s", i)


def _load_yaml(path: str) -> Optional[Dict[str, Any]]:
    """安全加载 YAML，失败返回 None"""
    try:
        import yaml
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001
        logger.debug("YAML加载失败 %s: %s", path, e)
    return None


def check_dim_consistency(report: ConsistencyReport) -> None:
    """检查维度一致性：所有配置文件中的 arch_dims.core"""
    # 权威来源：unified_training.yaml（走 config_router，不硬编码路径）
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        auth_cfg = load_yaml_config(
            "services_training_unified_unified_training", required=False) or {}
    except Exception as e:  # noqa: BLE001
        logger.warning("check_dim_consistency 执行失败: %s", e)
        auth_cfg = {}
    if not auth_cfg or "arch_dims" not in auth_cfg:
        report.warnings.append("unified_training.yaml 缺少 arch_dims 段，无法校验维度一致性")
        return

    auth_core = (auth_cfg.get("arch_dims") or {}).get("core") or {}
    auth_dims = {
        "time_steps": auth_core.get("time_steps"),
        "entity_dim": auth_core.get("entity_dim"),
        "relation_dim": auth_core.get("relation_dim"),
        "state_dim": auth_core.get("state_dim"),
    }
    report.infos.append(f"权威维度(arch_dims.core): {auth_dims}")

    # 检查其他配置文件
    other_configs = [
        ("cognitive_matrix_assembly.yaml", ["matrix_core", "default_config"]),
        ("brain_trainable_components.yaml", ["CognitiveMatrixCore", "kwargs"]),
    ]

    for cfg_name, keys in other_configs:
        cfg_path = os.path.join(_PROJECT_ROOT, "configs", cfg_name)
        # P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径
        if cfg_name == "cognitive_matrix_assembly.yaml":
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("cognitive_matrix_assembly", required=False)
                if routed:
                    cfg_path = routed
            except Exception as e:
                logger.warning("check_dim_consistency 执行失败: %s", e)
        cfg = _load_yaml(cfg_path)
        if not cfg:
            continue
        # 递归查找维度键
        dims_found = {}
        for key in ["time_steps", "entity_dim", "relation_dim", "state_dim"]:
            val = _find_key(cfg, key)
            if val is not None:
                dims_found[key] = val

        if dims_found:
            for k, v in dims_found.items():
                if auth_dims.get(k) is not None and v != auth_dims[k]:
                    report.errors.append(
                        f"维度不一致: {cfg_name}.{k}={v} != "
                        f"unified_training.yaml arch_dims.core.{k}={auth_dims[k]}"
                    )
            if not any(dims_found.get(k) != auth_dims.get(k)
                       for k in dims_found if auth_dims.get(k) is not None):
                report.infos.append(f"{cfg_name} 维度一致: {dims_found}")


def _find_key(obj: Any, key: str, depth: int = 0) -> Any:
    """递归查找字典中的键值（限制深度避免无限递归）"""
    if depth > 5:
        return None
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            result = _find_key(v, key, depth + 1)
            if result is not None:
                return result
    return None


def check_pretrained_weights(report: ConsistencyReport) -> None:
    """检查预训练权重候选路径"""
    candidates = [
        os.path.join(_PROJECT_ROOT, "data", "weights", "migrated", "unified_model.safetensors"),
        os.path.join(_PROJECT_ROOT, "data", "checkpoints", "concept_decoder_e2e_trained.pt"),
    ]
    # 频率概率解码器
    freq_glob = os.path.join(_PROJECT_ROOT, "data", "checkpoints", "freq_prob_decoder_*.pt")
    freq_files = glob.glob(freq_glob)
    if freq_files:
        candidates.append(sorted(freq_files, key=os.path.getmtime, reverse=True)[0])
    # 全模型checkpoint
    tiandao_glob = os.path.join(_PROJECT_ROOT, "data", "checkpoints", "tiandao_step*.pt")
    tiandao_files = glob.glob(tiandao_glob)
    if tiandao_files:
        candidates.append(sorted(tiandao_files, key=os.path.getmtime, reverse=True)[0])

    found = [p for p in candidates if os.path.exists(p)]
    if found:
        report.infos.append(f"预训练权重: 找到 {len(found)}/{len(candidates)} 个候选")
        for p in found:
            size_mb = os.path.getsize(p) / (1024 * 1024)
            report.infos.append(f"  - {os.path.relpath(p, _PROJECT_ROOT)} ({size_mb:.1f}MB)")
    else:
        report.warnings.append("预训练权重: 所有候选路径均缺失，模型将随机初始化")


def check_corpus_files(report: ConsistencyReport) -> None:
    """检查语料文件路径"""
    cfg_path = os.path.join(_PROJECT_ROOT, "configs", "realtime_training_data.yaml")
    cfg = _load_yaml(cfg_path)
    if not cfg:
        return

    rtd = cfg.get("realtime_training_data") or {}
    corpus_path_str = rtd.get("corpus_path", "")
    if not corpus_path_str:
        return

    paths = [p.strip() for p in corpus_path_str.split(",") if p.strip()]
    found = 0
    missing = []
    for rel_path in paths:
        abs_path = rel_path if os.path.isabs(rel_path) else os.path.join(_PROJECT_ROOT, rel_path)
        if os.path.exists(abs_path):
            found += 1
        else:
            missing.append(rel_path)

    if missing:
        report.warnings.append(f"语料文件: {len(missing)}/{len(paths)} 个缺失: {missing}")
    if found:
        report.infos.append(f"语料文件: {found}/{len(paths)} 个存在")


def check_device_config(report: ConsistencyReport) -> None:
    """检查设备配置一致性"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
        report.infos.append(f"设备: CUDA={cuda_available}, XPU={xpu_available}")

        if not cuda_available and not xpu_available:
            report.warnings.append("无可用GPU/XPU，将使用CPU（训练会很慢）")
    except Exception as e:  # noqa: BLE001
        report.warnings.append(f"设备检查失败: {e}")


def check_config_consistency() -> ConsistencyReport:
    """执行所有配置一致性校验"""
    report = ConsistencyReport()

    check_dim_consistency(report)
    check_pretrained_weights(report)
    check_corpus_files(report)
    check_device_config(report)

    return report


# 便捷函数：启动时调用
def startup_check() -> ConsistencyReport:
    """启动时配置校验，返回报告并记录日志"""
    report = check_config_consistency()
    report.log_all()
    if report.has_errors:
        logger.warning("=" * 60)
        logger.warning("配置一致性校验发现错误，建议修复后再启动训练")
        logger.warning("=" * 60)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    r = startup_check()
    print(f"\n校验结果: {r.summary()}")
    if r.errors:
        print("\n错误:")
        for e in r.errors:
            print(f"  ❌ {e}")
    if r.warnings:
        print("\n警告:")
        for w in r.warnings:
            print(f"  ⚠️  {w}")
    if r.infos:
        print("\n信息:")
        for i in r.infos:
            print(f"  ℹ️  {i}")
