# -*- coding: utf-8 -*-
"""[P1038 阶段化重构 第八片] P363 训练后写回缓冲区 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P363 写回子段（原 L1976-1988）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p363_writeback_to_buffer(data_buffer, batch) -> None
- 守卫 data_buffer/batch 非 None；把 batch 按批维拆成单行，仅保留张量值写入缓冲；
- 空 batch/非张量缺 shape/行切片越界均由内层 L8 降级吞咽，不中断训练步；
- 不构造张量、不写持久 self 状态、无独立 optimizer/backward。

创建时间：2026-11-19
依赖：data_buffer.add 既有缓冲接口；torch（方法内局部导入）；不读配置。
"""


import logging
_logger = logging.getLogger(__name__)
class BufferWritebackP363Mixin:
    """P363 训练 batch 回写共享缓冲；纯数据通路（P145 合规）。"""

    def _p363_writeback_to_buffer(self, data_buffer, batch):
        """把训练 batch 拆行写回缓冲区；异常静默降级，不阻断训练。"""
        import torch

        if data_buffer is not None and batch is not None:
            # 把 batch 拆成单条写回去
            try:
                batch_size_actual = next(iter(batch.values())).shape[0]
                for i in range(batch_size_actual):
                    single = {
                        k: v[i] for k, v in batch.items()
                        if isinstance(v, torch.Tensor)
                    }
                    # [§48] 训练批回写 = 模型自身近期批次回放（自训练/自蒸馏通道），
                    # 标 self_generated；保留原始来源供溯源，不冒充真实采集。
                    single["provenance"] = "self_generated"
                    if isinstance(batch.get("provenance"), str):
                        single["replayed_from"] = batch["provenance"]
                    data_buffer.add(single)
            except Exception as e:
                _logger.debug("_p363_writeback_to_buffer 操作失败: %s", e)  # L8 降级，不影响训练
