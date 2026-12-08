# -*- coding: utf-8 -*-
"""
[P573续 2026-10-13] RealtimeTrainingData 批量数据集导入扩展补丁
基类: RealtimeTrainingData（realtime_training_data.py，893 行超 500 上限，规则 G 补丁扩展）
扩展: import_files() — 磁盘批量数据集(jsonl/parquet/txt) → 纯文本行语料文件落盘
动机: corpus_path 只吃纯文本行文件；add_corpus_lines 为运行期内存通道（重启即失，
     max_corpus_lines=200000 FIFO 上限）。本补丁补齐"批量数据集→语料行文件"离线环节，
     产出文件加入 corpus_path 后重启稳定加载，与 firefly/alpaca 同机制入训。
L10: 产出文件名 corpus_zh_ext_<name>.txt 自带来源标注；清洗复用基类 _clean_text。
"""
import glob as _glob
import json as _json
import os
import logging
_logger = logging.getLogger(__name__)

# 命中即提取的文本字段白名单（防 id/日期/二进制噪声字段混入语料）
_TEXT_FIELDS = frozenset({
    "prompt", "answer", "question", "input", "title", "text",
    "response", "output", "instruction", "content", "ground_truth",
    "turns", "reply", "chosen",
})
# 明确跳过的噪声/二进制字段
_SKIP_FIELDS = frozenset({
    "img", "image", "id", "_id", "index", "models", "category",
    "task", "level", "length", "question_id", "release_date",
})


def _field_to_text(v):
    """字段值→文本：str 直取；list[str] 空格拼；其余丢弃"""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        parts = [x for x in v if isinstance(x, str)]
        return " ".join(parts) if parts else ""
    return ""


def _dict_to_line(obj):
    """dict 行→单条文本：白名单字段值拼接；无命中返回空（宁缺毋滥）"""
    if not isinstance(obj, dict):
        return _field_to_text(obj)
    vals = []
    for k, v in obj.items():
        if k in _SKIP_FIELDS:
            continue
        if k in _TEXT_FIELDS:
            t = _field_to_text(v)
            if t:
                vals.append(t)
    return " ".join(vals)


def _iter_jsonl_file(path, max_rows):
    """jsonl：逐行 dict → 白名单字段提取"""
    n = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if n >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = _json.loads(line)
            except Exception as e:
                _logger.warning("_iter_jsonl_file 执行失败: %s", e)
                continue
            n += 1
            yield _dict_to_line(obj)


def _iter_parquet_file(path, max_rows):
    """parquet：pandas 读，仅取白名单 object 列（跳过 image/binary）"""
    try:
        import pandas as pd
    except ImportError as e:
        _logger.debug("_iter_parquet_file 执行失败: %s", e)
        print("[import_files] pandas 不可用，跳过 %s" % path)
        return
    df = pd.read_parquet(path)
    cols = [c for c in df.columns
            if c in _TEXT_FIELDS and df[c].dtype == object]
    if not cols:
        return
    for _, row in df.head(max_rows).iterrows():
        vals = []
        for c in cols:
            t = _field_to_text(row[c])
            if t:
                vals.append(t)
        yield " ".join(vals)


def _iter_txt_file(path, max_rows):
    """txt：直接逐行"""
    n = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if n >= max_rows:
                break
            n += 1
            yield line


def _iter_file(path, max_rows):
    """按扩展名分发迭代器（其他扩展名跳过）"""
    lower = path.lower()
    if lower.endswith(".jsonl"):
        yield from _iter_jsonl_file(path, max_rows)
    elif lower.endswith(".parquet"):
        yield from _iter_parquet_file(path, max_rows)
    elif lower.endswith(".txt"):
        yield from _iter_txt_file(path, max_rows)


def _project_root():
    """从补丁文件位置上溯到项目根（src/common/L4_0_engines/cognitive → 根）"""
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


class RealtimeTrainingDataImportPatch:
    """批量导入扩展（挂到 RealtimeTrainingData.import_files）"""

    def import_files(self, patterns, name="ext", max_per_file=5000,
                     max_total=5000, out_dir=None, min_len=4):
        """批量导入磁盘数据集为语料行文件（离线一次性，落盘后由 corpus_path 加载）

        Args:
            patterns: glob 模式列表（支持 ** 递归）
            name: 产出文件名后缀（L10 来源标注：corpus_zh_ext_<name>.txt）
            max_per_file: 单源文件最多提取行数（防单文件淹没）
            max_total: 本次导入总行数上限（评测域语料温和混入，P48R3 域混杂教训）
            out_dir: 输出目录（默认 data/datasets/text，与 corpus_path 同域）
            min_len: 清洗后最短保留长度（字符）
        Returns:
            stats dict：files/rows_raw/rows_kept/output/per_file
        """
        root = _project_root()
        out_dir = out_dir or os.path.join(root, "data", "datasets", "text")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "corpus_zh_ext_%s.txt" % name)
        kept, raw, per_file = 0, 0, {}
        seen = set()
        with open(out_path, "w", encoding="utf-8") as out:
            for pat in patterns:
                for path in sorted(_glob.glob(pat, recursive=True)):
                    if kept >= max_total:
                        break
                    n0 = kept
                    for text in _iter_file(path, max_per_file):
                        if kept >= max_total:
                            break
                        raw += 1
                        t = self._clean_text(text)
                        if len(t) < min_len or t in seen:
                            continue
                        seen.add(t)
                        out.write(t + "\n")
                        kept += 1
                    per_file[path.replace(root, "")] = kept - n0
        stats = {"files": len(per_file), "rows_raw": raw, "rows_kept": kept,
                 "output": out_path, "per_file": per_file}
        print("[import_files] name=%s kept=%d/%d -> %s"
              % (name, kept, raw, out_path))
        return stats
