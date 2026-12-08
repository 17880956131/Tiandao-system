#!/usr/bin/env python3
"""文档路径与代码一致性校验脚本

提取所有文档中的文件路径引用（src/...、configs/...、scripts/...），
与文件系统交叉验证，输出不一致项。

用法:
    python scripts/check_doc_code_consistency.py
    python scripts/check_doc_code_consistency.py --fixable   # 仅显示可自动修复的
    python scripts/check_doc_code_consistency.py --json       # JSON格式输出
"""

import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 路径匹配模式 — 仅匹配明确的文件路径引用
PATH_PATTERNS = [
    re.compile(r"[`\"](src/[a-zA-Z0-9_/.]+\.(?:py|yaml|yml|json))[`\"]"),
    re.compile(r"[`\"](configs/[a-zA-Z0-9_/.]+\.(?:yaml|yml|json))[`\"]"),
    re.compile(r"[`\"](scripts/[a-zA-Z0-9_/.]+\.(?:py|sh))[`\"]"),
    re.compile(r"[`\"](tests/[a-zA-Z0-9_/.]+\.(?:py))[`\"]"),
    re.compile(r"[`\"](docs/[a-zA-Z0-9_/.]+\.(?:md))[`\"]"),
]

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".trae", "venv", "_purged", "_legacy", "third_party"}

# 仅扫描这些目录下的文档（排除已归档的）
SCAN_DIRS = ["docs/design", "docs/tasks", "src/whole_brain"]

# 排除这些文件名（历史记录，路径已过时是正常的）
EXCLUDE_FILES = {"CHANGELOG.md"}


def find_all_docs():
    """找出所有 Markdown 文档（仅扫描指定目录）"""
    docs = []
    for scan_dir in SCAN_DIRS:
        root_path = PROJECT_ROOT / scan_dir
        if not root_path.exists():
            continue
        for root, dirs, files in os.walk(root_path):
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]
            for f in files:
                if f.endswith(".md") or f.endswith(".rst"):
                    if f not in EXCLUDE_FILES:
                        docs.append(Path(root) / f)
    return docs


def extract_paths(content: str):
    """从文档内容中提取所有文件路径引用"""
    paths = set()
    for pattern in PATH_PATTERNS:
        for match in pattern.finditer(content):
            p = match.group(1)
            # 清理：去掉常见后缀引号
            p = p.rstrip('`"').strip()
            if p and not p.startswith("http") and not p.startswith("#"):
                paths.add(p)
    return paths


def normalize_path(p: str) -> str:
    """标准化路径用于比较"""
    return p.replace("\\", "/").rstrip("/")


# 治理清理的历史脚本豁免（2026-10-08 P561 代码活性治理）：
# P145/P297 规则禁止独立验证脚本/临时脚本，scripts/verified/、test_*/verify_*/_* 前缀
# 及下列一次性脚本均已按规则清理。历史专项文档对它们的引用是历史事实，不计入死链。
REMOVED_SCRIPT_PREFIXES = ("scripts/verified/",)
REMOVED_SCRIPT_PATTERNS = (
    re.compile(r"scripts/(test|verify)_[a-zA-Z0-9_/]+\.py$"),
    re.compile(r"scripts/_[a-zA-Z0-9_/]+\.py$"),
)
REMOVED_SCRIPTS = {
    "scripts/archive_data.py", "scripts/awakening.py",
    "scripts/backup_diagnostics.py", "scripts/classify_wiring_ab.py",
    "scripts/cleanup_data.py", "scripts/consciousness_space_inventory.py",
    "scripts/diagnose_three_layers.py", "scripts/dynamic_concept_hub.py",
    "scripts/export_optimization_log.py", "scripts/extract_l4_wiring.py",
    "scripts/fix_concept_decoder.py", "scripts/implement_experience_replay.py",
    "scripts/lint_configs.py", "scripts/migrate_weights.py",
    "scripts/perf_benchmark.py", "scripts/run_autonomous_learner.py",
    "scripts/scan_connections.py", "scripts/train_adaptive_config_ab.py",
    "scripts/train_language_real_corpus.py", "scripts/train_ser.py",
    "scripts/truthfulqa_benchmark.py", "scripts/validate_alg1_snn.py",
}


def is_removed_script(ref: str) -> bool:
    """历史治理清理脚本引用豁免判定"""
    if ref.startswith(REMOVED_SCRIPT_PREFIXES):
        return True
    if any(p.match(ref) for p in REMOVED_SCRIPT_PATTERNS):
        return True
    if ref in REMOVED_SCRIPTS:
        return True
    return False


def check():
    docs = find_all_docs()
    print(f"扫描 {len(docs)} 个文档...")

    issues = []
    checked_refs = 0
    dead_refs = 0

    for doc in docs:
        try:
            with open(doc, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception:
            continue

        refs = extract_paths(content)
        rel_doc = doc.relative_to(PROJECT_ROOT)

        for ref in refs:
            checked_refs += 1
            ref_norm = normalize_path(ref)

            # 跳过一些模式
            if any(ref_norm.startswith(x) for x in ["http", "#", "data/logs", "data/autonomous"]):
                continue

            # 尝试匹配为文件路径
            full_path = PROJECT_ROOT / ref_norm
            if not full_path.exists():
                # 历史治理清理脚本豁免（P145 规则清理的独立验证/临时脚本）
                if is_removed_script(ref_norm):
                    continue
                # 尝试去掉 file:/// 前缀
                if ref_norm.startswith("c:/"):
                    full_path = Path(ref_norm)
                    if not full_path.exists():
                        dead_refs += 1
                        issues.append({
                            "doc": str(rel_doc),
                            "ref": ref,
                            "status": "missing",
                        })
                else:
                    dead_refs += 1
                    issues.append({
                        "doc": str(rel_doc),
                        "ref": ref,
                        "status": "missing",
                    })

    # 输出结果
    if "--json" in sys.argv:
        print(json.dumps({"total_refs": checked_refs, "dead_refs": dead_refs, "issues": issues}, ensure_ascii=False, indent=2))
        return

    print(f"\n总引用数: {checked_refs}")
    print(f"死链接: {dead_refs}")
    print(f"健康率: {(1 - dead_refs / max(checked_refs, 1)) * 100:.1f}%")

    if issues:
        print(f"\n📋 不一致项 (前50条):")
        for i, issue in enumerate(issues[:50], 1):
            print(f"  {i}. [{issue['doc']}]")
            print(f"     → {issue['ref']}")

        if len(issues) > 50:
            print(f"  ... 还有 {len(issues) - 50} 条")

    print(f"\n{'通过' if dead_refs == 0 else '需修复'} — {dead_refs} 个死链接")
    return 0 if dead_refs == 0 else 1


if __name__ == "__main__":
    exit(check())
