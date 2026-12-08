# -*- coding: utf-8 -*-
"""[P439] 输入法 → 全脑训练数据 回流管线

把输入法采集的真实输入流（UserLexicon：拼音串+选中词+场景+频率+时间戳）
持久化为训练样本 JSONL，并灌入全脑数据缓冲（WholeBrainDataBuffer），
供语言区训练消费 —— 输入法正式作为"全脑数据服务端"工作。

样本字段（对齐全脑训练 batch 的 str 键约定，[P441]）：
  query  用户输入的拼音/缩写串
  word   用户选中/学习的词
  pinyin 拼音标注（若有）
  scene  输入场景（chat/office/study）
  freq   出现频率（权重）
  reward 采纳奖励（学习即 1.0）
  source 数据来源标记 = p439_input_stream

运行：
  .\.venv\Scripts\python.exe scripts\export_input_stream.py          # 全量回流
  .\.venv\Scripts\python.exe scripts\export_input_stream.py --selftest
"""
import json
import os
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "common"))

LEX_PATH = os.path.join(ROOT, "data", "p439_user_lexicon.json")
OUT_DIR = os.path.join(ROOT, "data", "input_stream")
OUT_JSONL = os.path.join(OUT_DIR, "input_stream.jsonl")

# 来源：输入法学习层（Rime userdb 为 leveldb 二进制，另列里程碑）
SOURCE_TAG = "p439_input_stream"


def load_lexicon_words() -> dict:
    try:
        with open(LEX_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("words", {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def build_samples(words: dict) -> list:
    """词表 → 训练样本（每条=一次学习事件，freq 作为权重不重复拆条）"""
    samples = []
    for word, w in words.items():
        samples.append({
            "query": w.get("abbr") or "",
            "word": word,
            "pinyin": w.get("pinyin", ""),
            "scene": w.get("scene", "chat"),
            "freq": w.get("freq", 1),
            "last_used": w.get("last_used", 0),
            "reward": 1.0,
            "source": SOURCE_TAG,
        })
    samples.sort(key=lambda s: -(s.get("last_used") or 0))
    return samples


def persist(samples: list) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return OUT_JSONL


def feed_to_whole_brain(samples: list, min_sample_size: int = 8):
    """灌入全脑数据缓冲（推理→训练管线正式入口）"""
    from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
        WholeBrainDataBuffer,
    )
    buf = WholeBrainDataBuffer(max_size=4096, min_sample_size=min_sample_size)
    n = 0
    for s in samples:
        ok = buf.add(s)
        if ok:
            n += 1
    return buf, n


def selftest() -> list:
    out = []
    words = {"备份预算": {"pinyin": "bei fen yu suan", "abbr": "bhys",
                         "freq": 3, "last_used": 1790000000, "scene": "office"},
             "不好意思": {"pinyin": "bu hao yi si", "abbr": "bhys",
                         "freq": 2, "last_used": 1790000001, "scene": "chat"}}
    samples = build_samples(words)
    out.append(("build_samples", len(samples) == 2, "2 词 → 2 样本"))
    out.append(("sort", samples[0]["word"] == "不好意思",
                "按 last_used 降序"))
    out.append(("fields", set(samples[0]) >= {"query", "word", "scene", "freq",
                                              "reward", "source"},
                "字段齐全=%s" % sorted(samples[0])))
    # 持久化到临时目录并回读
    import tempfile
    tmpd = tempfile.mkdtemp()
    tmp_jsonl = os.path.join(tmpd, "in.jsonl")
    with open(tmp_jsonl, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(tmp_jsonl, "r", encoding="utf-8") as f:
        n_back = sum(1 for _ in f)
    out.append(("persist_roundtrip", n_back == 2, "JSONL 回读 %d 条" % n_back))
    # 灌入 buffer 并采样（未达 min_sample_size 应保护性返回 None）
    buf, n_fed = feed_to_whole_brain(samples, min_sample_size=8)
    batch = buf.sample(batch_size=2)
    out.append(("feed", n_fed == 2 and len(buf) == 2, "buffer 写入 %d" % n_fed))
    out.append(("sample_not_ready", batch is None,
                "2 条 < min_sample_size=8 → 保护性不采样（正确行为）"))
    # 就绪后采样
    buf2, n2 = feed_to_whole_brain(samples * 5, min_sample_size=8)
    b2 = buf2.sample(batch_size=2)
    out.append(("sample_ready", b2 is not None and "word" in b2 and len(b2["word"]) == 2,
                "就绪后采样 word=%s" % (b2.get("word") if b2 else None)))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        rows = selftest()
        ok = sum(1 for _, p, _ in rows if p)
        for name, passed, note in rows:
            print("[%s] %s | %s" % ("PASS" if passed else "FAIL", name, note))
        print("selfcheck %d/%d" % (ok, len(rows)))
        sys.exit(0 if ok == len(rows) else 1)
    # 正式回流
    words = load_lexicon_words()
    samples = build_samples(words)
    if not samples:
        print("词库为空：暂无采集数据（先使用输入法产生学习样本）")
        sys.exit(0)
    path = persist(samples)
    buf, n = feed_to_whole_brain(samples)
    print("输入流回流完成：")
    print("  词条数: %d" % len(words))
    print("  样本数: %d" % len(samples))
    print("  持久化: %s" % path)
    print("  buffer: size=%d write=%d ready=%s" % (
        len(buf), buf._write_count, buf.is_ready()))
    scenes = {}
    for s in samples:
        scenes[s["scene"]] = scenes.get(s["scene"], 0) + 1
    print("  场景分布: %s" % scenes)
