# -*- coding: utf-8 -*-
"""API Registry 解析器与校验器"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import re
from collections import defaultdict
from typing import Any, Dict, List

from ..types import APIEntry


# ═══════════════════════════════════════════════════════
# 1. Markdown 解析器 — README.md → APIEntry 列表
# ═══════════════════════════════════════════════════════
class APIMarkdownParser(BaseModule):
    """public-apis README.md 解析器 — Markdown表格→结构化数据

    格式:
      ### Category Name
      | API | Description | Auth | HTTPS | CORS |
      |---|---|---|---|---|
      | [Name](URL) | Desc | auth | Yes | No |
    """

    ANCHOR_RE = re.compile(r'^###\s+(.+)$')
    TABLE_ROW_RE = re.compile(r'^\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|$')
    LINK_RE = re.compile(r'\[(.+?)\]\((https?://[^\)]+)\)')
    HEADER_RE = re.compile(r'^\|[-|\s]+\|')

    def __init__(self):
        self._entries: Dict[str, List[APIEntry]] = defaultdict(list)
        self._parse_errors: List[str] = []
        self._stats = {"lines": 0, "categories": 0, "entries": 0, "errors": 0}

    def parse_file(self, filepath: str) -> Dict[str, List[APIEntry]]:
        """解析 README.md → {category: [APIEntry, ...]}"""
        self._entries.clear()
        self._parse_errors.clear()

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        self._stats["lines"] = len(lines)
        current_category = "Uncategorized"

        for line_num, line in enumerate(lines):
            line = line.rstrip('\n').rstrip('\r')

            # 检测分类标题
            anchor_match = self.ANCHOR_RE.match(line)
            if anchor_match:
                current_category = anchor_match.group(1).strip()
                if current_category.startswith('#'):
                    current_category = current_category.split('#')[0].strip()
                if current_category not in self._entries:
                    self._stats["categories"] += 1
                continue

            # 跳过分隔行和表头
            if self.HEADER_RE.match(line):
                continue
            if not line.startswith('|'):
                continue

            # 解析表格行: | name_col | desc | auth | https | cors |
            try:
                columns = [c.strip() for c in line.split('|')[1:-1]]
                if len(columns) < 5:
                    self._add_error(line_num, f"不足5列 (只有{len(columns)}列): {line[:60]}")
                    continue

                raw_name = columns[0]
                desc = columns[1].replace('`', '')
                auth = columns[2].replace('`', '')
                https = columns[3]
                cors = columns[4]

                # 提取 [Name](URL)
                link_match = self.LINK_RE.match(raw_name)
                if not link_match:
                    self._add_error(line_num, f"链接格式错误: {raw_name[:50]}")
                    continue

                name = link_match.group(1).strip()
                url = link_match.group(2).strip()

                entry = APIEntry(
                    name=name,
                    url=url,
                    description=desc,
                    auth=auth,
                    https=https,
                    cors=cors,
                    category=current_category,
                )
                self._entries[current_category].append(entry)
                self._stats["entries"] += 1

            except Exception as e:
                self._add_error(line_num, f"解析错误: {e}")

        self._stats["errors"] = len(self._parse_errors)
        return dict(self._entries)

    def _add_error(self, line_num: int, msg: str):
        err = f"(L{line_num + 1:04d}) {msg}"
        self._parse_errors.append(err)
        self._stats["errors"] += 1

    def get_all_entries(self) -> List[APIEntry]:
        """扁平化所有条目"""
        return [entry for cat in self._entries.values() for entry in cat]

    @property
    def errors(self) -> List[str]:
        return self._parse_errors[:20]

    @property
    def stats(self) -> Dict[str, Any]:
        return dict(self._stats)


# ═══════════════════════════════════════════════════════
# 2. 格式校验器 — 移植自 scripts/validate/format.py
# ═══════════════════════════════════════════════════════
class APIFormatValidator(BaseModule):
    """public-apis 格式校验器 — 5列完整性 + 合法值 + 字母序

    移植自 scripts/validate/format.py:
      - auth ∈ {apiKey, OAuth, X-Mashape-Key, User-Agent, No}
      - https ∈ {Yes, No}
      - cors ∈ {Yes, No, Unknown}
      - 每个分类 ≥ 3 条
      - 分类内按API名称字母序
    """

    AUTH_KEYS = {'apiKey', 'OAuth', 'X-Mashape-Key', 'User-Agent', 'No'}
    HTTPS_KEYS = {'Yes', 'No'}
    CORS_KEYS = {'Yes', 'No', 'Unknown'}
    MIN_PER_CATEGORY = 3
    MAX_DESC_LENGTH = 100

    def __init__(self):
        self._errors: List[str] = []

    def validate(self, entries: Dict[str, List[APIEntry]]) -> List[str]:
        self._errors.clear()

        for category, api_list in entries.items():
            # 字母序检查 (public-apis 规范)
            names = [e.name.upper() for e in api_list]
            if sorted(names) != names:
                self._errors.append(
                    f"[{category}] 未按字母序排列 (前5个: {names[:5]})"
                )

            # 数量检查
            if len(api_list) < self.MIN_PER_CATEGORY:
                self._errors.append(
                    f"[{category}] 不足{self.MIN_PER_CATEGORY}条 (只有{len(api_list)}条)"
                )

            for entry in api_list:
                # Auth 校验
                if entry.auth not in self.AUTH_KEYS:
                    self._errors.append(
                        f"[{entry.name}] 无效Auth: {entry.auth}"
                    )
                # HTTPS 校验
                if entry.https not in self.HTTPS_KEYS:
                    self._errors.append(
                        f"[{entry.name}] 无效HTTPS: {entry.https}"
                    )
                # CORS 校验
                if entry.cors not in self.CORS_KEYS:
                    self._errors.append(
                        f"[{entry.name}] 无效CORS: {entry.cors}"
                    )
                # 描述长度
                if len(entry.description) > self.MAX_DESC_LENGTH:
                    self._errors.append(
                        f"[{entry.name}] 描述过长 ({len(entry.description)} > {self.MAX_DESC_LENGTH})"
                    )

        return self._errors

    def get_valid_entries(self, entries: Dict[str, List[APIEntry]]) -> Dict[str, List[APIEntry]]:
        """过滤: 仅返回通过校验的条目"""
        all_errs = set()
        for err in self._errors:
            # 提取API名称
            match = re.search(r'\[(.+?)\]', err)
            if match:
                all_errs.add(match.group(1))

        result = {}
        for cat, api_list in entries.items():
            valid = [e for e in api_list if e.name not in all_errs]
            if valid:
                result[cat] = valid
        return result
