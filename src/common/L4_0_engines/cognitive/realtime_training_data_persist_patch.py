# -*- coding: utf-8 -*-
"""
[P573续 2026-10-13] RealtimeTrainingData 自产语料本能闭环扩展补丁
基类: RealtimeTrainingData（realtime_training_data.py，941 行超 500 上限，规则 G 补丁）
闭环: 模型推理/运行积攒数据 → add_corpus_lines 清洗入训 → _persist_corpus_line
     缓冲落盘（按日分卷 data/datasets/text/corpus_selfgen_<YYYYMMDD>.txt）
     → 重启后 corpus_globs 目录扫描自动重新加载 → 自动入训。落盘即入训，
     用户/模型零配置维护（本能=默认开启）。
L10: 产出文件名 corpus_selfgen_ 即来源标注；写入行不带 source（文件名承载）。
"""
import atexit
import fnmatch
import glob as _glob
import os
import threading
from datetime import datetime

_PERSIST_DIR = os.path.join("data", "datasets", "text")
_FLUSH_EVERY = 32          # 缓冲条数阈值（防高频 IO）
_PERSIST_LOCK = threading.Lock()   # 补丁级锁（独立于 _corpus_lock，无死锁）


def _selfgen_day_path():
    """按日分卷路径（相对项目根）"""
    return os.path.join(_PERSIST_DIR,
                        "corpus_selfgen_%s.txt" % datetime.now().strftime("%Y%m%d"))


def _ensure_persist_state(self):
    """惰性初始化持久化状态（不侵入基类 __init__）"""
    if getattr(self, "_persist_buffer", None) is None:
        self._persist_buffer = []
        self._persist_seen = set()      # 落盘层去重（与内存 FIFO 独立）
        self._persist_enabled = True    # 本能=默认开启（L8 异常时降级关闭）


def _persist_corpus_line(self, text: str, source: str = "selfgen") -> None:
    """清洗后文本入落盘缓冲（在 _corpus_lock 内被调用，只做内存操作）"""
    _ensure_persist_state(self)
    if not self._persist_enabled or text in self._persist_seen:
        return
    self._persist_seen.add(text)
    self._persist_buffer.append(text)
    # seen 防无限膨胀（仅用于落盘去重，超限清退最旧——FIFO 语义）
    if len(self._persist_seen) > 100000:
        for old in self._persist_buffer[:50000]:
            self._persist_seen.discard(old)


def _flush_persist_buffer(self, force: bool = False) -> int:
    """缓冲满（或 force）时按日分卷 append 落盘；返回本次落盘条数"""
    _ensure_persist_state(self)
    if not self._persist_enabled:
        return 0
    with _PERSIST_LOCK:
        if not self._persist_buffer:
            return 0
        if not force and len(self._persist_buffer) < _FLUSH_EVERY:
            return 0
        batch, self._persist_buffer = self._persist_buffer, []
    try:
        path = os.path.join(_project_root_rtd(), _selfgen_day_path())
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for t in batch:
                f.write(t + "\n")
        return len(batch)
    except Exception as e:  # noqa: BLE001 — L8 落盘失败降级（内存通道不受影响）
        print("[persist] 落盘失败（降级为仅内存）: %s" % e)
        self._persist_buffer = batch + self._persist_buffer  # 回滚待重试
        return 0


def _expand_corpus_globs(self, cfg: dict):
    """[P573续] corpus_globs 目录扫描 → 相对路径列表（corpus_path 替代形态）。
    落盘即入训：新语料文件放对目录自动生效，零配置维护。
    exclude 用 fnmatch（默认排除 wiki 文言语域，P48R3 决策延续）。"""
    pats = cfg.get("corpus_globs") or []
    if isinstance(pats, str):
        pats = [p.strip()] if p.strip() else []
    if not pats:
        return []
    excludes = cfg.get("corpus_exclude") or ["*_wiki*"]
    if isinstance(excludes, str):
        excludes = [excludes]
    found = []
    for pat in pats:
        for p in sorted(_glob.glob(os.path.join(_project_root_rtd(), pat))):
            rel = os.path.relpath(p, _project_root_rtd()).replace("\\", "/")
            if not os.path.isfile(p):
                continue
            if any(fnmatch.fnmatch(os.path.basename(p), ex) for ex in excludes):
                continue
            found.append(rel)
    return sorted(set(found))


def _project_root_rtd():
    """补丁文件位置上溯到项目根（src/common/L4_0_engines/cognitive → 根）"""
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


class RealtimeTrainingDataPersistPatch:
    """自产语料持久化扩展（挂载 3 方法到 RealtimeTrainingData）"""
    _persist_corpus_line = staticmethod(_persist_corpus_line)
    _flush_persist_buffer = staticmethod(_flush_persist_buffer)
    _expand_corpus_globs = staticmethod(_expand_corpus_globs)


def _atexit_flush():
    """进程退出兜底：冲刷未满缓冲（防正常退出丢数据）"""
    import gc
    for o in gc.get_objects():
        if type(o).__name__ == "RealtimeTrainingData" and \
                getattr(o, "_persist_buffer", None):
            _flush_persist_buffer(o, force=True)


_registered = False
if not _registered:
    atexit.register(_atexit_flush)
    _registered = True
