"""[P1038 阶段化重构 第四片] P947 流式文本数据集写缓冲 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P947 文本流式写入子段（原 344-381）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p947_stream_text_to_buffer(data_buffer) -> None
- 流式读配置数据集（jsonl user+assistant 或纯文本按行），不载入全量（规则 W）；
- EOF 重开循环；不可读 → 不写（诚实断链）；
- 文件句柄/路径状态挂 self（_p947_fp/_p947_path）。

创建时间：2026-11-19
依赖：config_router.load_yaml_config、path_canon.path_canon
"""


import logging
_logger = logging.getLogger(__name__)
class TextStreamP947Mixin:
    """P947 流式文本数据集写入数据缓冲。"""

    def _p947_stream_text_to_buffer(self, data_buffer):
        """流式读取文本数据集并写入 data_buffer；任何异常静默降级（无 text 不激活 pinyin）。"""
        # [P947] buffer 链物理写入 text：流式读配置数据集（jsonl user+assistant
        #   或纯文本按行），不载入全量（wiki 683MB/178万行，规则 W）；
        #   EOF 重开循环；不可读 → 不写（诚实断链）。
        try:
            if data_buffer is not None:
                import json as _j947
                from common.L3_0_base.config.config_router import \
                    load_yaml_config as _l947
                _ds947 = (_l947("unified_training", required=False) or {})\
                    .get("pinyin_source", {}).get(
                        "text_dataset",
                        "data/datasets/chinese_daily/train.jsonl")
                if not hasattr(self, "_p947_fp"):
                    from common.L5_0_core.path_canon import path_canon
                    self._p947_path = path_canon.canonicalize(_ds947)
                    self._p947_fp = None
                if self._p947_fp is None:
                    self._p947_fp = open(self._p947_path, "r", encoding="utf-8")
                _line947 = self._p947_fp.readline()
                if not _line947:
                    self._p947_fp.close()
                    self._p947_fp = open(self._p947_path, "r", encoding="utf-8")
                    _line947 = self._p947_fp.readline()
                _line947 = _line947.strip()
                if _line947:
                    if _line947.startswith("{"):
                        try:
                            _o = _j947.loads(_line947)
                            _txt947 = "".join(
                                str(_o.get(k, "")) for k in ("user", "assistant"))
                        except Exception:
                            _txt947 = ""
                    else:
                        _txt947 = _line947
                    if _txt947.strip():
                        data_buffer.add({'text': _txt947, 'source': 'dataset',
                                         'provenance': 'real_external'})
        except Exception as e:
            _logger.debug("_p947_stream_text_to_buffer 操作失败: %s", e)  # 数据链降级：无 text 不激活 pinyin
