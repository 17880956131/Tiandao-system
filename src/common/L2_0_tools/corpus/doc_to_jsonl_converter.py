# -*- coding: utf-8 -*-
"""doc_to_jsonl_converter.py — docs/*.md → 训练语料（jsonl + txt）离线转换器（P451）。

设计依据：docs/validation/P451_文档语料统一转换机制专项.md §六（签名级规格）。
本类是一次性/批量离线数据转换工具：无参数、无 loss、不进统一优化器，
不继承 BaseTrainableComponent、不注册 Service、不加 @component、不 import torch。

路径纪律（P363/P382）：所有输出/源路径经 path_canon.canonicalize(rel) 规范化，
再经 path_constants.resolve(rel) 落绝对 Path；配置只经 load_yaml_config 读取。
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import warnings
from datetime import datetime
from pathlib import Path


import logging
_logger = logging.getLogger(__name__)
class DocToJsonlConverter:
    """docs/*.md → jsonl + txt 离线转换器（P451）。"""

    # ── 构造 ─────────────────────────────────────────────────
    def __init__(self, cfg: dict, project_root: Path) -> None:
        from common.L5_0_core.path_canon import path_canon
        from common.L1_0_definitions.constants import path_constants

        self.cfg = cfg or {}
        self.project_root = Path(project_root)
        self._path_canon = path_canon
        self._pc = path_constants
        self._existing_ids: set = set()
        self._last_filtered = 0

    @classmethod
    def from_config(cls, config_name: str = "doc_corpus_pipeline") -> "DocToJsonlConverter":
        """load_yaml_config(config_name) + path_constants 定 project_root。"""
        from common.L3_0_base.config.config_router import load_yaml_config
        from common.L1_0_definitions.constants import path_constants

        cfg = load_yaml_config(config_name)
        return cls(cfg, path_constants.PROJECT_ROOT)

    # ── 路径解析（P382）──────────────────────────────────────
    def _resolve(self, rel: str) -> Path:
        norm = self._path_canon.canonicalize(rel)
        return self._pc.resolve(norm)

    def _jsonl_path(self) -> Path:
        return self._resolve(self.cfg["outputs"]["jsonl"])

    def _manifest_path(self) -> Path:
        return self._resolve(self.cfg["outputs"]["manifest"])

    def _txt_path(self) -> Path:
        return self._resolve(self.cfg["outputs"]["txt"])

    def _source_root(self) -> Path:
        return self._resolve(self.cfg["sources"]["root"])

    def _manifest_key(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    # ── 主入口 ──────────────────────────────────────────────
    def run(self, full: bool = False, dry_run: bool = False) -> dict:
        """返回统计 {scanned, converted_files, skipped_files, rows_new,
        rows_dup, rows_filtered, dry_run}。full=True 清空三产物全量重转；
        dry_run=True 只扫描统计不写盘。"""
        stats = {"scanned": 0, "converted_files": 0, "skipped_files": 0,
                 "rows_new": 0, "rows_dup": 0, "rows_filtered": 0, "dry_run": dry_run}
        files = self.scan_sources()
        stats["scanned"] = len(files)

        if full and not dry_run and self.cfg["incremental"].get("full_wipes_outputs", True):
            self._wipe_outputs()

        incr = self.cfg["incremental"].get("enabled", True)
        if dry_run:
            for path in files:
                records = self.convert_file(path)
                stats["rows_new"] += len(records)
                stats["rows_filtered"] += self._last_filtered
                stats["converted_files"] += 1
            return stats

        manifest = {"version": 1, "files": {}}
        if not full and incr:
            manifest = self.load_manifest()
        self._existing_ids = set() if full else self.load_existing_ids()

        for path in files:
            key = self._manifest_key(path)
            sha = self._sha256_file(path)
            prev = manifest.get("files", {}).get(key)
            if incr and prev and prev.get("sha256") == sha:
                stats["skipped_files"] += 1
                continue
            records = self.convert_file(path)
            written, dup = self.write_file_records(records)
            stats["rows_new"] += written
            stats["rows_dup"] += dup
            stats["rows_filtered"] += self._last_filtered
            stats["converted_files"] += 1
            manifest.setdefault("files", {})[key] = {
                "sha256": sha,
                "rows": written,
                "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        if self.cfg["incremental"].get("manifest_atomic", True):
            self.save_manifest_atomic(manifest)
        return stats

    def _wipe_outputs(self) -> None:
        for p in (self._jsonl_path(), self._manifest_path(), self._txt_path()):
            try:
                if p.exists():
                    p.unlink()
            except OSError as e:
                _logger.debug("_wipe_outputs 操作失败: %s", e)

    # ── 扫描 ────────────────────────────────────────────────
    def scan_sources(self) -> list:
        """按 sources.root/include/exclude 枚举源 md（排序稳定）。"""
        root = self._source_root()
        if not root.is_dir():
            return []
        include = self.cfg["sources"].get("include", ["**/*.md"])
        out, seen = [], set()
        for pat in include:
            for p in root.glob(pat):
                if not p.is_file():
                    continue
                rel = p.relative_to(root).as_posix()
                if rel in seen or not self._should_include(rel):
                    continue
                seen.add(rel)
                out.append(p)
        return sorted(out, key=lambda p: p.relative_to(root).as_posix())

    def _should_include(self, rel_posix: str) -> bool:
        """先命中 exclude 即拒；否则命中 include 才收。"""
        for pat in self.cfg["sources"].get("exclude", []):
            if self._glob_match(rel_posix, pat):
                return False
        for pat in self.cfg["sources"].get("include", []):
            if self._glob_match(rel_posix, pat):
                return True
        return False

    @staticmethod
    def _glob_match(rel: str, pattern: str) -> bool:
        """fnmatch 匹配；'**/' 前缀视为可选，使顶层文件也命中 '**/*.md'。"""
        if fnmatch.fnmatchcase(rel, pattern):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatchcase(rel, pattern[3:]):
            return True
        return False

    # ── 单文件纯转换（不碰盘）───────────────────────────────
    def read_text(self, path: Path) -> str:
        """utf-8 优先，失败回退 gb18030，两次失败跳过该文件并记日志。"""
        raw = path.read_bytes()
        enc = self.cfg.get("encoding", {})
        for codec in (enc.get("preferred", "utf-8"), enc.get("fallback", "gb18030")):
            try:
                return raw.decode(codec)
            except (UnicodeDecodeError, LookupError):
                continue
        warnings.warn(f"[doc_corpus] 跳过无法解码文件: {path}")
        return ""

    def strip_frontmatter(self, text: str) -> str:
        """剥离文件头 '---\\n...\\n---' 块。"""
        if not self.cfg["clean"].get("strip_frontmatter", True):
            return text
        m = re.match(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(\r?\n|$)", text, re.DOTALL)
        return text[m.end():] if m else text

    def strip_md_syntax(self, text: str) -> str:
        """去 # * ` >；[t](u)→t；![a](u)→a；|a|b|→'a b'；保留代码块正文与标题文字。"""
        if not self.cfg["clean"].get("strip_markdown_syntax", True):
            return text
        c = self.cfg["clean"]
        keep_code = c.get("keep_code_block", True)
        out, in_code = [], False
        for line in text.split("\n"):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue  # 丢弃围栏标记，保留正文
            if in_code and keep_code:
                out.append(line)
                continue
            out.append(self._strip_inline(line, c))
        return "\n".join(out)

    @staticmethod
    def _strip_inline(line: str, c: dict) -> str:
        if c.get("image_to_alt", True):
            line = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", line)
        if c.get("link_to_text", True):
            line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        if c.get("table_row_to_space", True) and line.strip().startswith("|"):
            cells = [x.strip() for x in line.strip().strip("|").split("|")]
            line = " ".join(x for x in cells if x)
        if c.get("strip_heading_marks", True):
            line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        if c.get("strip_list_marks", True):
            line = re.sub(r"^\s*[-*+]\s+", "", line)
            line = re.sub(r"^\s*\d+[.)]\s+", "", line)
        line = re.sub(r"^\s*>\s?", "", line)
        line = line.replace("`", "").replace("*", "")
        return line

    def clean_markdown(self, raw: str) -> str:
        """编排 strip_frontmatter + strip_md_syntax + 空白规范化。"""
        text = self.strip_frontmatter(raw)
        text = self.strip_md_syntax(text)
        if self.cfg["clean"].get("normalize_whitespace", True):
            norm = []
            for ln in text.split("\n"):
                ln = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", ln)
                ln = re.sub(r"[ \t]+", " ", ln).rstrip()
                norm.append(ln)
            text = "\n".join(norm)
        return text

    def chunk_text(self, text: str) -> list:
        """先段落再句子切；单块 >max 按字符硬切；丢弃 <min 碎块；overlap=0。"""
        ch = self.cfg["chunk"]
        mn, mx = int(ch.get("min_chunk_len", 16)), int(ch.get("max_chunk_len", 128))
        endings = ch.get("sentence_endings", "。！？!?；;…")
        esc = "".join(re.escape(x) for x in endings)
        chunks = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            parts = re.findall(r"[^" + esc + r"]*[" + esc + r"]|[^" + esc + r"]+$", para)
            for sent in parts:
                # 折叠 chunk 内部所有空白（含换行/制表符）为单空格，
                # 保证每条语料是单行字符串（txt 每行一条契约）。
                sent = re.sub(r"\s+", " ", sent).strip()
                if not sent:
                    continue
                if len(sent) > mx:
                    for i in range(0, len(sent), mx):
                        piece = re.sub(r"\s+", " ", sent[i:i + mx]).strip()
                        if len(piece) >= mn:
                            chunks.append(piece)
                elif len(sent) >= mn:
                    chunks.append(sent)
        return chunks

    def passes_filter(self, text: str) -> bool:
        """长度区间 + 可打印占比 + CJK 占比 + 纯符号/占位正则。全过才 True。"""
        f = self.cfg["filter"]
        if not (int(f.get("min_len", 16)) <= len(text) <= int(f.get("max_len", 128))):
            return False
        n = len(text)
        if n:
            printable = sum(1 for ch in text if ch.isprintable())
            if printable / n < float(f.get("min_printable_ratio", 0.85)):
                return False
            cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
            if cjk / n < float(f.get("min_cjk_ratio", 0.30)):
                return False
        if f.get("skip_pure_symbol", True) and re.match(r"^[\s\W_]+$", text):
            return False
        for pat in f.get("placeholder_patterns", []):
            if pat and re.search(pat, text, re.IGNORECASE):
                return False
        return True

    def build_record(self, text: str, meta: dict) -> dict:
        """组装 §4.1 行；id=md5(text)[:12]，time=now，source='document'。"""
        return {
            "text": text,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": "document",
            "id": hashlib.md5(text.encode("utf-8")).hexdigest()[:12],
            "context": None,
            "doc_path": meta.get("doc_path", ""),
            "doc_title": meta.get("doc_title", ""),
            "section": meta.get("section", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "sha256": meta.get("sha256", ""),
            "line_count": meta.get("line_count", 0),
        }

    def convert_file(self, path: Path) -> list:
        """read→clean→chunk→filter→build_record，返回该文件全部 record（不写盘）。"""
        raw = self.read_text(path)
        if not raw:
            self._last_filtered = 0
            return []
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        line_count = raw.count("\n") + (0 if raw.endswith("\n") else 1)
        title_m = re.search(r"^\s{0,3}#\s+(.+?)\s*$", raw, re.MULTILINE)
        doc_title = title_m.group(1).strip() if title_m else path.stem
        section = doc_title
        cleaned = self.clean_markdown(raw)
        chunks = self.chunk_text(cleaned)
        records = []
        idx = 0
        for ch_text in chunks:
            if not self.passes_filter(ch_text):
                continue
            meta = {"doc_path": self._manifest_key(path), "doc_title": doc_title,
                    "section": section, "chunk_index": idx, "sha256": sha,
                    "line_count": line_count}
            records.append(self.build_record(ch_text, meta))
            idx += 1
        self._last_filtered = max(len(chunks) - len(records), 0)
        return records

    # ── 持久化 / 增量状态 ──────────────────────────────────
    def load_manifest(self) -> dict:
        """读 manifest.json；不存在/损坏 → 空 dict + warning（可重建）。"""
        p = self._manifest_path()
        if not p.exists():
            return {"version": 1, "files": {}}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            warnings.warn(f"[doc_corpus] manifest 损坏，从 jsonl 重建: {exc}")
            return {"version": 1, "files": {}}

    def save_manifest_atomic(self, manifest: dict) -> None:
        """写 manifest.tmp → os.replace 原子替换 manifest.json。"""
        p = self._manifest_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def load_existing_ids(self) -> set:
        """读既有 jsonl 每行 obj['id'] 到内存 set。"""
        p = self._jsonl_path()
        ids = set()
        if not p.exists():
            return ids
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" in obj:
                    ids.add(obj["id"])
        return ids

    def write_file_records(self, records: list) -> tuple:
        """内存整批 → 一次 append jsonl + txt；按既有 id set 去重。
        返回 (rows_written, rows_skipped_dup)。"""
        jpath, tpath = self._jsonl_path(), self._txt_path()
        if self.cfg["outputs"].get("ensure_parent_dirs", True):
            jpath.parent.mkdir(parents=True, exist_ok=True)
            tpath.parent.mkdir(parents=True, exist_ok=True)
        jsonl_lines, txt_lines, written, dup = [], [], 0, 0
        for rec in records:
            rid = rec["id"]
            if rid in self._existing_ids:
                dup += 1
                continue
            self._existing_ids.add(rid)
            jsonl_lines.append(json.dumps(rec, ensure_ascii=False))
            txt_lines.append(rec["text"])
            written += 1
        if jsonl_lines:
            with open(jpath, "a", encoding="utf-8") as f:
                f.write("\n".join(jsonl_lines) + "\n")
        if txt_lines:
            with open(tpath, "a", encoding="utf-8") as f:
                f.write("\n".join(txt_lines) + "\n")
        return written, dup

    # ── 训练对接 ────────────────────────────────────────────
    def register_corpus_path(self) -> bool:
        """若 register_corpus_path=true：读 realtime_training_data.yaml 的
        corpus_path 行，未含 corpus_filename 则幂等追加。返回是否追加。"""
        td = self.cfg.get("training_docking", {})
        if not td.get("register_corpus_path", False):
            return False
        target = self._resolve(td["corpus_path_target_file"])
        corpus_filename = td["corpus_filename"]
        if not target.exists():
            warnings.warn(f"[doc_corpus] corpus_path 目标文件不存在: {target}")
            return False
        text = target.read_text(encoding="utf-8")
        m = re.search(r"(corpus_path:[ \t]*)([^\n]*)", text)
        if not m:
            return False
        if corpus_filename in m.group(2):
            return False  # 文本级幂等：已存在则不动
        added = "," + corpus_filename
        new_text = (text[:m.start()] + m.group(1) + m.group(2) + added
                    + text[m.end():])
        target.write_text(new_text, encoding="utf-8")
        return True

    # ── 工具 ────────────────────────────────────────────────
    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
