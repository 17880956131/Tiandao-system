# -*- coding: utf-8 -*-
"""
WholeBrainDataBuffer — 全脑数据缓冲区

[P362] 全脑数据管线专项

设计理念：
- 推理时写入，训练时读取
- 环形缓冲区，满了覆盖最旧的
- 多模态数据支持
- 缓冲区不够时回退到合成数据（保证系统能启动）

创建时间：2026-09-21
"""
from __future__ import annotations

import logging
import os as _os
import random
import sys as _sys
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

import torch

logger = logging.getLogger(__name__)

# ── 来源可信度标签（provenance，§48 可信/不可信隔离）──────────────────────────
# real_external：外部真实采集（摄像头/RTSP/本地真实语料/外部音频转写等），可信。
# self_generated：模型自身产出/回放/自蒸馏/自生成语料，带幻觉放大风险，不可信。
# untrusted：缺标签/来源不明，按不可信处理；禁止静默归为 real。
PROV_REAL = "real_external"
PROV_SELF = "self_generated"
PROV_UNTRUSTED = "untrusted"
_PROV_VALID = (PROV_REAL, PROV_SELF, PROV_UNTRUSTED)


# ============================================================================
# [P1012-PROBE] 临时性 images 形状探针（环境变量门控，默认关闭）
# 目的：抓"谁把非 4-D 张量塞进了 images 键"。关闭时零开销（早返回）。
# 撤除：把本块 + 三处 _probe_images(...) 调用点删掉即可；不设环境变量则静默。
# ============================================================================
_PROBE_IMAGES_ENABLED = _os.environ.get("TIANDAO_PROBE_IMAGES", "0") == "1"
_PROBE_IMAGES_COUNTS: Dict[str, int] = {}
_PROBE_IMAGES_LOG_EVERY = 50
_PROBE_IMAGES_PREFIX = "[P1012-PROBE]"


def _probe_images(tag: str, images: Any, batch_keys: Any) -> None:
    """记录 images 的 shape/dtype/device + 外部调用方文件:行号 + batch 键集。

    - 门控：TIANDAO_PROBE_IMAGES=1 才激活；否则第一行早返回，零开销。
    - 限流：同一 (tag, caller) 组合首次出现 + 每 50 次打一条。
    - 只取 shape/dtype/device/类型，绝不读数值、不 .cpu()、不 .numpy()。
    - 探针内部异常就地吞掉，绝不影响 buffer 主逻辑。
    """
    if not _PROBE_IMAGES_ENABLED:
        return
    try:
        # 向上爬栈直到离开本文件，拿到真正的外部生产者 file:line（通常 2-3 层）
        this_file = __file__
        f = _sys._getframe(1)
        caller = "unknown:0"
        while f is not None and f.f_code.co_filename == this_file:
            f = f.f_back
        if f is not None:
            caller = "%s:%d" % (f.f_code.co_filename.replace("\\", "/"), f.f_lineno)

        src_key = "%s|%s" % (tag, caller)
        c = _PROBE_IMAGES_COUNTS.get(src_key, 0)
        _PROBE_IMAGES_COUNTS[src_key] = c + 1
        if c != 0 and (c % _PROBE_IMAGES_LOG_EVERY) != 0:
            return

        if isinstance(images, torch.Tensor):
            sd = "shape=%s dtype=%s device=%s" % (
                tuple(images.shape), images.dtype, images.device
            )
        elif images is None:
            sd = "shape=<MISSING>"
        else:
            sd = "type=%s" % type(images).__name__

        keys_s = ",".join(sorted(batch_keys)) if batch_keys else "-"
        logger.info(
            "%s [%s] caller=%s n=%d %s batch_keys={%s}",
            _PROBE_IMAGES_PREFIX, tag, caller, c, sd, keys_s,
        )
    except Exception as e:
        # 探针自己的异常，静默吞掉，绝不冒泡到 buffer
        logger.debug("_probe_images 执行失败: %s", e)


class WholeBrainDataBuffer:
    """全脑数据缓冲区

    推理时写入数据，训练时采样 batch。
    环形缓冲区，容量满了自动覆盖最旧的数据。
    """

    def __init__(self, max_size: int = 1000, min_sample_size: int = 32, config: Optional[Dict[str, Any]] = None):
        """
        Args:
            max_size: 缓冲区最大容量
            min_sample_size: 最少攒够多少条才开始采样
            config: 配置字典（从 unified_training.yaml 的 data_buffer 段读取）
        """
        # [P363] 从配置加载参数
        if config is not None:
            max_size = config.get("max_size", max_size)
            min_sample_size = config.get("min_sample_size", min_sample_size)
            self.modalities = config.get("modalities", {})
            self.sampling_config = config.get("sampling", {})
            self.persistence_config = config.get("persistence", {})
            self.enabled = config.get("enabled", True)
        else:
            self.modalities = {}
            self.sampling_config = {}
            self.persistence_config = {}
            self.enabled = True

        self.max_size = max_size
        self.min_sample_size = min_sample_size
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_size)
        self._write_count = 0
        self._sample_count = 0

        # [§48] 来源可信度隔离配置（data_buffer.provenance 段，配置驱动）
        _prov_cfg = (config or {}).get("provenance", {}) or {}
        self.prov_enabled = bool(_prov_cfg.get("enabled", True))
        _unlabeled = _prov_cfg.get("unlabeled_default", PROV_SELF)
        self.prov_unlabeled_default = _unlabeled if _unlabeled in _PROV_VALID else PROV_SELF
        _default_sample = _prov_cfg.get("default_sample_provenance", [PROV_REAL])
        if not isinstance(_default_sample, (list, tuple)):
            _default_sample = [_default_sample]
        self.prov_default_sample = [p for p in _default_sample if p in _PROV_VALID] or [PROV_REAL]
        self.prov_isolate = bool(_prov_cfg.get("isolate", True))
        self.prov_strict_self = bool(_prov_cfg.get("strict_self_gate", True))
        self._prov_counts: Dict[str, int] = {PROV_REAL: 0, PROV_SELF: 0, PROV_UNTRUSTED: 0}

        logger.info(
            "[DataBuffer] 初始化完成: max_size=%d, min_sample_size=%d, modalities=%s",
            max_size, min_sample_size, list(self.modalities.keys())
        )

    def _normalize_provenance(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """归一来源可信度标签。缺标签/非法标签 → 不可信默认值，绝不静默归为 real。

        兼容旧字段 `source_type`；规范字段统一写回 `provenance`。
        """
        data = dict(data)
        if not self.prov_enabled:
            return data
        tag = data.get("provenance") or data.get("source_type")
        if tag not in _PROV_VALID:
            tag = self.prov_unlabeled_default
        data["provenance"] = tag
        self._prov_counts[tag] = self._prov_counts.get(tag, 0) + 1
        return data

    def add(self, data: Dict[str, Any]) -> bool:
        """写入一条数据

        Args:
            data: 数据字典，包含各种模态的张量

        Returns:
            是否写入成功
        """
        try:
            # 添加时间戳
            data = dict(data)  # 浅拷贝
            data['timestamp'] = time.time()

            # [P1012-PROBE] 写入入口探针（激活时）
            _probe_images("add.in", data.get('images'), list(data.keys()))

            # [P437B-优化点6] 质量门禁：置信度+异常+缺失三位一体（公共环节）
            # 配置驱动（data_quality.yaml），L8 降级：检测失败不阻断写入
            try:
                from common.L4_0_engines.training.whole_brain.quality_gate import get_quality_gate
                qg = get_quality_gate()
                if qg._cfg.get("enabled", True):
                    data = qg.check(data)
            except Exception as e:
                logger.warning("add 执行失败: %s", e)

            # [§48] 来源可信度归一（缺标签→不可信，不冒充真实）；自生成走更严格通道
            data = self._normalize_provenance(data)
            if self.prov_strict_self and data.get("provenance") == PROV_SELF:
                q = data.get("_quality")
                if isinstance(q, dict):
                    q["provenance_channel"] = "self_generated"
                    q["self_generated"] = True
                    # 自生成样本置信度上限打折：存在幻觉放大风险，不与真实样本同权
                    try:
                        q["confidence"] = min(float(q.get("confidence", 100.0)), 60.0)
                    except Exception as e:
                        logger.warning("add 执行失败: %s", e)

            # 把张量移到 CPU 并 detach（避免计算图累积）
            processed = {}
            for k, v in data.items():
                if isinstance(v, torch.Tensor):
                    processed[k] = v.detach().cpu()
                else:
                    processed[k] = v

            self._buffer.append(processed)
            self._write_count += 1

            if self._write_count % 100 == 0:
                logger.debug(
                    "[DataBuffer] 写入 %d 条，当前大小 %d",
                    self._write_count, len(self._buffer)
                )
            return True
        except Exception as e:
            logger.warning("[DataBuffer] 写入失败: %s", str(e)[:100])
            return False

    def sample(self, batch_size: int = 4,
               provenance: Optional[Any] = None) -> Optional[Dict[str, torch.Tensor]]:
        """采样一个 batch

        [P641] 模态分组采样：按 vision/language/硬件 分组，每组独立选择+形状收敛后合并。
        [§48] 来源过滤：`provenance` 为允许标签列表；缺省取配置 `default_sample_provenance`
        （默认仅 real_external）。self_generated/untrusted 默认不进入真实训练批；
        调用方显式传标签才可消费自生成回放（后者不构成真实有效性证据）。
        """
        if len(self._buffer) < self.min_sample_size:
            return None

        # [§48] 按来源分区过滤（同一环形池内命名空间隔离，不另建第二池）
        if provenance is None:
            allowed = list(self.prov_default_sample)
        elif isinstance(provenance, str):
            allowed = [provenance]
        else:
            allowed = list(provenance or [])
        allowed_set = {p for p in allowed if p in _PROV_VALID}
        if self.prov_isolate and allowed_set:
            pool = [s for s in self._buffer
                    if s.get("provenance", self.prov_unlabeled_default) in allowed_set]
        else:
            pool = list(self._buffer)
        if not pool:
            return None

        # [P641] 按模态分组
        _vision_keys = {"image_flat", "vision_det_vec", "images"}
        _language_keys = {"input_ids", "labels", "lang_text_len"}
        _hw_keys = {"wifi_csi", "touch_flat", "audio", "tactile"}
        _group_samples = {"vision": [], "language": [], "hw": []}
        for s in pool:
            s_keys = set(s.keys())
            if s_keys & _vision_keys:
                _group_samples["vision"].append(s)
            elif s_keys & _language_keys:
                _group_samples["language"].append(s)
            else:
                _group_samples["hw"].append(s)

        # [P641] 按组保证抽取：每组独立抽 min(batch_size, len(group)) 条
        _picked = []
        for _gname, _g in _group_samples.items():
            if _g:
                _take = min(batch_size, len(_g))
                _picked.extend(random.sample(_g, _take))
                import logging as _log_p641
                _log_p641.getLogger("tiandao").warning(
                    "[P641] 组=%s 命中=%d 贡献=%d" % (_gname, len(_g), _take))

        if not _picked:
            return None

        # [P641] 全样本键并集 + flatten 规范化
        keys = set().union(*[set(s.keys()) for s in _picked])
        batch = {}
        for key in keys:
            values = [s[key] for s in _picked if key in s]
            if not values:
                continue
            if all(isinstance(v, torch.Tensor) for v in values):
                # [N1] 图像键保形：images 键下所有样本同 shape 时直接 stack，
                # 保留样本自身维度（(3,64,64) × B → (B,3,64,64)）。
                # 形状不一致时回退旧 flatten+pad+stack 行为并 warning，不静默改变。
                if key == "images":
                    shapes = {tuple(v.shape) for v in values}
                    if len(shapes) == 1:
                        try:
                            batch[key] = torch.stack(values, dim=0)
                            continue
                        except Exception as e:
                            logger.debug("sample 执行失败: %s", e)
                            logger.warning(
                                "[N1] images 键 stack 失败 shapes=%s，回退 flatten 路径",
                                sorted(shapes),
                            )
                    else:
                        logger.warning(
                            "[N1] images 键形状不一致 %s，回退 flatten+pad+stack",
                            sorted(shapes),
                        )
                # 非图像键 / image_flat / 回退路径：维持原 flatten+pad+stack 行为
                try:
                    flat_vals = [v.flatten() for v in values]
                    max_len = max(v.shape[0] for v in flat_vals)
                    padded = []
                    for v in flat_vals:
                        if v.shape[0] < max_len:
                            pad = torch.zeros(max_len - v.shape[0], dtype=v.dtype)
                            v = torch.cat([v, pad], dim=0)
                        padded.append(v)
                    batch[key] = torch.stack(padded, dim=0)
                except Exception as e:
                    logger.warning("sample 执行失败: %s", e)
            elif all(isinstance(v, str) for v in values):
                batch[key] = list(values)
            elif all(isinstance(v, dict) for v in values):
                batch[key] = list(values)

        self._sample_count += 1

        # [P1012-PROBE] 采样出口探针（激活时）：注意此处 images 已被 flatten+stack
        _probe_images("sample.out", batch.get('images'), list(batch.keys()))

        return batch if batch else None

    def is_ready(self, min_size: Optional[int] = None) -> bool:
        """是否够采样了"""
        threshold = min_size or self.min_sample_size
        return len(self._buffer) >= threshold

    def __len__(self) -> int:
        return len(self._buffer)

    def stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        # 池内当前各来源条数（实时）；_prov_counts 为写入累计（环形覆盖不回减）
        current: Dict[str, int] = {PROV_REAL: 0, PROV_SELF: 0, PROV_UNTRUSTED: 0}
        for s in self._buffer:
            tag = s.get("provenance", self.prov_unlabeled_default)
            current[tag] = current.get(tag, 0) + 1
        return {
            "size": len(self._buffer),
            "max_size": self.max_size,
            "write_count": self._write_count,
            "sample_count": self._sample_count,
            "ready": self.is_ready(),
            "by_provenance": current,
            "provenance_written": dict(self._prov_counts),
            "default_sample_provenance": list(self.prov_default_sample),
        }


    @classmethod
    def from_config(cls, config_name: str = "unified_training") -> "WholeBrainDataBuffer":
        """[P363] 从配置文件创建 DataBuffer

        Args:
            config_name: 配置名（通过 config_router 加载）

        Returns:
            WholeBrainDataBuffer 实例
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(config_name)
            if cfg is None:
                logger.warning("[DataBuffer] 配置加载失败，用默认值")
                return cls()
            buffer_cfg = cfg.get("data_buffer", {})
            return cls(config=buffer_cfg)
        except Exception as e:
            logger.warning("[DataBuffer] 从配置创建失败: %s，用默认值", str(e)[:100])
            return cls()


# [P561-兼容] 共享数据缓冲单例 getter：统一入口，供训练 tick / 各消费方
# 复用同一缓冲区（原调用点曾 import get_shared_data_buffer 但未实现 → cannot
# import 报错 → 训练 tick 异常；补上以兼容设计意图与既有调用）。
_shared_data_buffer: Optional["WholeBrainDataBuffer"] = None


def get_shared_data_buffer() -> "WholeBrainDataBuffer":
    """获取全局共享数据缓冲（单例，懒创建，配置化）。"""
    global _shared_data_buffer
    if _shared_data_buffer is None:
        try:
            _shared_data_buffer = WholeBrainDataBuffer.from_config("unified_training")
        except Exception as e:
            logger.warning("get_shared_data_buffer 执行失败: %s", e)
            _shared_data_buffer = WholeBrainDataBuffer()
    return _shared_data_buffer


def create_synthetic_batch(batch_size: int = 4, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """创建合成 batch（缓冲区不够时的回退方案）

    Args:
        batch_size: batch 大小
        device: 设备

    Returns:
        合成的 batch 字典
    """
    result: Dict[str, Any] = {
        'visual_features': torch.randn(batch_size, 128, device=device),  # [P363修正] 匹配真实视觉编码器
        'audio_features': torch.randn(batch_size, 128, device=device),
        'images': torch.randn(batch_size, 3, 64, 64, device=device),
        # [P366] 展平图像，供视觉编码器重建损失（encode_flat → decoder → MSE）
        'image_flat': torch.randn(batch_size, 3 * 64 * 64, device=device),
        # [P366] mel 频谱图，供听觉编码器训练（input_dim=80, time_steps=100）
        'audio': torch.randn(batch_size, 80, 100, device=device),
        # [P366] 语言模型输入（input_ids + labels，因果语言建模）
        'input_ids': torch.randint(0, 1000, (batch_size, 64), device=device),
        'labels': torch.randint(0, 1000, (batch_size, 64), device=device),
        # [P366] 触觉输入（压力/位置/手势向量）
        'tactile': torch.randn(batch_size, 64, device=device),
        # [P512] WiFi CSI 感知特征（波段；输入键契约 wifi_csi → WiFiCsiComponent）
        'wifi_csi': torch.randn(batch_size, 64, device=device),
        # [P512] 多假设世界模型 latent 契约（128 维；统一循环用 wifi_csi encode 填充，此为兜底）
        'wifi_csi_latent': torch.randn(batch_size, 128, device=device),
        # [P366] 世界模型状态输入
        'world_state': torch.randn(batch_size, 128, device=device),
        'waveform': torch.randn(batch_size, 16000, device=device),
        'brain_state': torch.randn(batch_size, 128, device=device),
        # [P373] 供 reward/hippocampus/cerebellum 等组件使用
        'state': torch.randn(batch_size, 128, device=device),
        'cognitive_input': torch.randn(batch_size, 128, device=device),
        # [P375] 供 jepa 等组件使用
        'visual_obs': torch.randn(batch_size, 128, device=device),  # [P376] JEPA要特征向量不是图像
        'action': torch.randn(batch_size, 8, device=device),
        # [P441] 四个补充组件的消费键（数据管线对接——合成回退路径）
        # timeline_mindmap：记忆时间导航
        'memory_embeddings': torch.randn(batch_size, 64, device=device),
        'memory_timestamps': torch.linspace(0.0, 100.0, batch_size, device=device),
        # visual_constraint_checker：视觉约束校验（concept_ids 带约束规则语义）
        'detected_features': torch.randn(batch_size, 64, device=device),
        'concept_ids': ['human_hand'] * batch_size,
        # concept_classification_tree：概念分类树（parent 指向下一个节点，产生层次对比）
        'concept_embeddings': torch.randn(batch_size, 128, device=device),
        'concept_parents': ((torch.arange(batch_size, device=device) + 1) % batch_size).long(),
        # self_demand_perception：自需求感知（3维主需求 data/resources/knowledge + 扩展）
        'task_features': torch.randn(batch_size, 128, device=device),
        'demand_labels': torch.rand(batch_size, 16, device=device),
    }

    # [P1012-PROBE] 合成回退路径探针（激活时）
    _probe_images("synthetic", result.get('images'), list(result.keys()))
    return result
