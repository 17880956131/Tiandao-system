# -*- coding: utf-8 -*-
"""run_doc_corpus.py — docs/*.md → 训练语料管线薄 runner（P451）。

一次性/批量离线作业入口（非独立训练器：无参数无 loss 无 backward）。
用法（项目根 .venv 运行）：
  python scripts/run_doc_corpus.py            # 增量：只转新增/变更文件
  python scripts/run_doc_corpus.py --full    # 清空三产物后全量重转
  python scripts/run_doc_corpus.py --dry-run  # 只扫描统计，不写盘

runner 默认不调用 add_corpus_lines（避免运行时副作用）；非 dry-run 成功完成后，
若配置 register_corpus_path=true 则幂等登记 txt 进 realtime_training_data.yaml。
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from common.L2_0_tools.corpus.doc_to_jsonl_converter import DocToJsonlConverter


def main() -> int:
    ap = argparse.ArgumentParser(description="docs/*.md → 训练语料管线（P451）")
    ap.add_argument("--full", action="store_true", help="清空三产物后全量重转")
    ap.add_argument("--dry-run", action="store_true", help="只扫描统计，不写盘")
    args = ap.parse_args()

    conv = DocToJsonlConverter.from_config("doc_corpus_pipeline")
    stats = conv.run(full=args.full, dry_run=args.dry_run)

    print("=== doc corpus conversion stats ===")
    for key in ("scanned", "converted_files", "skipped_files", "rows_new",
                "rows_dup", "rows_filtered", "dry_run"):
        print(f"  {key}: {stats.get(key)}")

    td = conv.cfg.get("training_docking", {})
    if not args.dry_run and td.get("register_corpus_path", False):
        added = conv.register_corpus_path()
        print(f"  register_corpus_path: {'appended' if added else 'already-present'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
