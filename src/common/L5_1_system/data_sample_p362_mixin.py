"""[P1038 阶段化重构 第二片] 数据缓冲区采样 + 合成回退 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P362 采样/回退子段（原 391-430）。
阶段化重构：共享状态显式传参/返回，按"行为等价"门禁。

方法契约：_p362_sample_or_synthetic(data_buffer, batch_size, engine) -> batch
- data_buffer 就绪且采样成功 → 返回多模态采样 batch；
- 否则用 create_synthetic_batch 合成回退；
- 末尾做 P705 键对齐。

创建时间：2026-11-19
依赖：whole_brain_data_buffer.create_synthetic_batch、whole_brain.state.BrainStateManager
"""


import logging
_logger = logging.getLogger(__name__)
class DataSampleP362Mixin:
    """P362 缓冲区采样与合成回退。"""

    def _p362_get_shared_data_buffer(self):
        """获取 P644 共享数据缓冲区单例并回写 self._data_buffer；失败返回 None。"""
        # 获取 DataBuffer（[P644] 统一强制 get_shared_data_buffer() 模块级单例，避免 P563 fresh B 分裂；回写对齐）
        try:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer)
            data_buffer = get_shared_data_buffer()
            self._data_buffer = data_buffer
        except Exception as e:
            self._logger.warning("[P362] DataBuffer 创建失败: %s", str(e)[:100])
            data_buffer = None
        return data_buffer

    def _p362_sample_or_synthetic(self, data_buffer, batch_size, engine):
        """从共享缓冲区采样，失败则合成回退，返回 batch dict。"""
        # 尝试从缓冲区采样
        batch = None
        _ready = data_buffer.is_ready() if data_buffer is not None else False
        _writes = data_buffer.stats().get("write_count", 0) if data_buffer is not None else 0
        _ncomp = len(getattr(engine, '_trainable_components', {}))
        self._logger.info("[P628] 采样前诊断: ready=%s writes=%d n_components=%d buffer_keys=%s"
                          % (_ready, _writes, _ncomp,
                             list(data_buffer.modalities.keys()) if data_buffer else "None"))
        if data_buffer is not None and _ready:
            batch = data_buffer.sample(batch_size)
            if batch is not None:
                _mods = [k for k in batch.keys() if not k.startswith("_") and k != "timestamp"]
                self._logger.info("[P627] 多模态批次采样: keys=%s writes=%d buf_id=%d run_id=%s src=%s"
                                  % (_mods, data_buffer.stats().get("write_count", 0),
                                     id(data_buffer), getattr(self, '_current_run_id', 'bootstrap'), getattr(self, '_current_source', 'bootstrap')))
                try:  # [P649] amygdala真实上游：喂系统真实意识状态向量(BrainStateManager单例)，非randn；[P652]2D[1,D]供bridge感知侧消费
                    import torch as _t649
                    from whole_brain.state import BrainStateManager as _BSM
                    _sp = _BSM.get_instance().snapshot()
                    batch["brain_state"] = _t649.tensor([[float(getattr(_sp, k, 0.0) or 0.0) for k in ("global_synchronization", "consciousness_level", "phi_mixture", "eci", "activation_ratio")]], dtype=_t649.float32)
                except Exception as e:
                    _logger.debug("_p362_sample_or_synthetic 操作失败: %s", e)

        # 缓冲区不够或采样失败，用合成数据回退
        if batch is None:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                create_synthetic_batch)
            batch = create_synthetic_batch(batch_size)
            self._logger.debug("[P362] 使用合成数据回退, 缓冲区大小=%s",
                               len(data_buffer) if data_buffer else "N/A")
        try:  # [P705] 键对齐（回退分支后，确保所有路径可达）
            # [P715] 修正：visual_features（编码特征 (B,128)）不再塞入 images——
            # 图像消费者（sensory backbone conv2d / shared_vision_backbone / vision /
            # diff_brush）期望 (B,3,H,W) 真图像，特征冒充图像致形状崩（二轮 boot 实证：
            # sensory [1,128] conv2d、vision float backward、brush/shared_vision 空间维不匹配）。
            # 特征只补 vision 键（特征消费者）；图像键缺时各组件自身零 loss 降级（P646 范式）。
            if batch.get("visual_features") is not None:
                batch.setdefault("vision", batch["visual_features"])
            if batch.get("brain_state") is not None:
                batch.setdefault("tgt", batch["brain_state"])
                # [P716] 修正：multi_source_inputs 契约是 dict {源名:(B,dim)}（four_head_forward_mixin
                # L319-320 以 .items() 消费）；此前注入 brain_state Tensor (1,5) 致 awareness_matrix
                # AttributeError → L321 degraded(aux_loss=常量0) → L323 意识反哺门控不执行 →
                # awareness_matrix/awareness_proj/awareness_gate/intent_head 通路整体失连
                # （P715 后 69 参数无梯度根因；探针实证 A:64 无梯度 vs B(None):39）。
                # 不再注入 Tensor；语言组件自走 [P427] 组装/降级，多源融合源未提供时投影矩阵设计内不训。
        except Exception as e:
            _logger.debug("_p362_sample_or_synthetic 操作失败: %s", e)
        return batch
