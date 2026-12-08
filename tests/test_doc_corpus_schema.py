#!/usr/bin/env python3
"""docs/*.md → 训练语料管线 schema 校验测试（P451）。

仿 tests/test_data_quality.py 范式（conftest 已插 src 并设 TIANDAO_SKIP_HW_DETECT）。
1. tmp_path 端到端：建 2-3 个小 md 样本，构造 cfg 副本跑 run(full=True)，
   断言 jsonl/txt/manifest 三产物符合 §4 schema。
2. 真实产物只读校验：data/datasets/document_corpus/document_corpus.jsonl
   存在则逐行校验，不存在则 skip。
"""
import json
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_JSONL = PROJECT_ROOT / "data" / "datasets" / "document_corpus" / "document_corpus.jsonl"

REQUIRED_FIELDS = ("text", "time", "source", "id", "context")
HEX12 = re.compile(r"^[0-9a-f]{12}$")


def _tmp_cfg(tmp_path: Path):
    """构造指向 tmp 的隔离配置副本（outputs/sources 落 tmp，关闭注册副作用）。"""
    docs = tmp_path / "docs"
    docs.mkdir()
    jdir = tmp_path / "out" / "document_corpus"
    tdir = tmp_path / "out" / "text"
    jdir.mkdir(parents=True)
    tdir.mkdir(parents=True)
    cfg = {
        "sources": {"root": str(docs), "include": ["**/*.md"],
                    "exclude": [], "follow_symlinks": False},
        "encoding": {"preferred": "utf-8", "fallback": "gb18030", "errors": "strict"},
        "clean": {"strip_frontmatter": True, "strip_markdown_syntax": True,
                  "keep_code_block": True, "link_to_text": True,
                  "image_to_alt": True, "table_row_to_space": True,
                  "strip_heading_marks": True, "strip_list_marks": True,
                  "normalize_whitespace": True},
        "chunk": {"min_chunk_len": 16, "max_chunk_len": 128, "overlap": 0,
                  "split_by": "paragraph_then_sentence",
                  "sentence_endings": "。！？!?；;…"},
        "filter": {"min_len": 16, "max_len": 128, "min_printable_ratio": 0.85,
                   "min_cjk_ratio": 0.30, "skip_pure_symbol": True,
                   "placeholder_patterns": ["lorem ipsum", "TODO|FIXME|XXX",
                                            "占位|待补充|待填写"]},
        "dedup": {"by": "content", "id_hash": "md5", "id_prefix": 12,
                  "source_file_hash": "sha256", "cross_run_in_memory": True},
        "outputs": {"jsonl": str(jdir / "document_corpus.jsonl"),
                    "manifest": str(jdir / "manifest.json"),
                    "txt": str(tdir / "corpus_docs.txt"),
                    "ensure_parent_dirs": True, "jsonl_ensure_ascii": False,
                    "jsonl_append": True, "txt_append": True},
        "training_docking": {"register_corpus_path": False,
            "corpus_path_target_file":
                "configs/services/training/unified/realtime_training_data.yaml",
            "corpus_filename": "data/datasets/text/corpus_docs.txt",
            "idempotent_check": True, "runtime_inject": False},
        "incremental": {"enabled": True, "atomic_per_file": True,
                        "manifest_atomic": True, "stale_rows_policy": "accept",
                        "full_wipes_outputs": True, "dry_run_scan_only": True},
    }
    return cfg, docs, jdir, tdir


DOC1 = """---
status: draft
---
# 系统配置规范

配置驱动是天道系统的第一纪律，禁止在代码里硬编码维度路径与超参数。所有路径必须经过规范化处理。

训练语料必须保持中文为主，每条语料长度控制在十六到一百二十八字符之间，便于模型直接消费。

- 第一条：组件注册必须配置化
- 第二条：超参数必须从配置文件读取

| 字段 | 含义 |
| --- | --- |
| 维度 | 隐藏层大小 |

```
这是一段写在 fenced code block 里的中文说明正文，用来验证代码块内容在清洗时不会被误删并能进入最终语料。
```
"""

DOC2 = """# 增量恢复协议

源文件身份由相对路径决定，语料行身份由内容哈希决定。写盘采用追加模式，崩溃重跑不丢不重。

去重集合来自既有输出，而非清单账本，因此即使账本损坏也不会重复写入同一文本行内容。
"""


class TestDocCorpusSchema:
    """tmp 端到端 schema 校验。"""

    def test_end_to_end_schema(self, tmp_path):
        from common.L2_0_tools.corpus.doc_to_jsonl_converter import DocToJsonlConverter

        cfg, docs, jdir, tdir = _tmp_cfg(tmp_path)
        (docs / "a.md").write_text(DOC1, encoding="utf-8")
        (docs / "sub" / "b.md").parent.mkdir(parents=True, exist_ok=True)
        (docs / "sub" / "b.md").write_text(DOC2, encoding="utf-8")

        conv = DocToJsonlConverter(cfg, PROJECT_ROOT)
        stats = conv.run(full=True)
        assert stats["scanned"] == 2
        assert stats["rows_new"] > 0, "端到端应至少产出一条语料"

        jsonl = jdir / "document_corpus.jsonl"
        txt = tdir / "corpus_docs.txt"
        manifest = jdir / "manifest.json"
        assert jsonl.exists() and txt.exists() and manifest.exists()

        records = [json.loads(ln) for ln in
                   jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        txt_lines = [ln for ln in
                     txt.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # txt 行数 == jsonl 行数，且 txt 行 == 对应 jsonl text
        assert len(txt_lines) == len(records)
        for rec, tline in zip(records, txt_lines):
            assert tline == rec["text"]

        for rec in records:
            for f in REQUIRED_FIELDS:
                assert f in rec, f"缺字段 {f}: {rec}"
            assert HEX12.match(rec["id"]), f"id 非12位hex: {rec['id']}"
            assert rec["source"] == "document"
            assert rec["context"] is None
            assert 16 <= len(rec["text"]) <= 128, \
                f"text 长度越界 {len(rec['text'])}: {rec['text']}"

        # frontmatter 已剥离：frontmatter 内容 status: draft 不得出现在任何 text
        assert all("status: draft" not in r["text"] for r in records)
        # 代码块正文被保留：那条长中文 code 行应出现在某条 text 中
        code_body = "代码块内容在清洗时不会被误删并能进入最终语料"
        assert any(code_body in r["text"] for r in records), "代码块正文未保留"

    def test_clean_markdown_unit(self, tmp_path):
        """frontmatter 剥离 + 代码块正文保留（单元级）。"""
        from common.L2_0_tools.corpus.doc_to_jsonl_converter import DocToJsonlConverter

        cfg, docs, _, _ = _tmp_cfg(tmp_path)
        conv = DocToJsonlConverter(cfg, PROJECT_ROOT)
        raw = "---\nkey: val\n---\n# 标题\n\n正文一段。\n\n```\n代码块正文保留行。\n```\n"
        cleaned = conv.clean_markdown(raw)
        assert "key: val" not in cleaned
        assert "代码块正文保留行" in cleaned
        assert not cleaned.lstrip().startswith("---")


class TestRealProductSchema:
    """真实产物只读校验：存在则校验，不存在则 skip。"""

    def test_real_jsonl_schema(self):
        if not REAL_JSONL.exists():
            pytest.skip("真实产物 document_corpus.jsonl 尚未生成")
        records = [json.loads(ln) for ln in
                   REAL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(records) > 0
        for rec in records:
            for f in REQUIRED_FIELDS:
                assert f in rec, f"真实产物缺字段 {f}"
            assert HEX12.match(rec["id"]), f"真实产物 id 非法: {rec['id']}"
            assert rec["source"] == "document"
            assert 16 <= len(rec["text"]) <= 128, \
                f"真实产物 text 越界 {len(rec['text'])}"
