"""重复概念归一化审计（P 系列架构治理）。

只读扫描 src 下所有 class，按功能概念聚类，依据命名规则判定角色
（base / wrapper / external_backend / test_stub / variant），并统计每个类
在 src/tests/configs 中的真实引用文件数，输出归一化台账 Markdown。

该脚本不修改任何业务代码，产出 docs/architecture/duplicate_concept_audit.md，
作为后续“同概念收敛继承树、配置化变体”的施工图。
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
SCAN_DIRS = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "configs")]
OUT = os.path.join(ROOT, "docs", "architecture", "duplicate_concept_audit.md")

# 概念关键词 -> 归类正则（类名包含即归入该概念）
CONCEPTS = [
    ("WorldModel", r"WorldModel"),
    ("Consciousness", r"Consciousness"),
    ("Encoder", r"Encoder"),
    ("Attention", r"Attention"),
    ("Memory", r"Memory"),
    ("Pipeline", r"Pipeline"),
    ("Orchestrator", r"Orchestrator"),
    ("Trainer", r"Trainer|TrainingEngine"),
    ("Emotion", r"Emotion"),
    ("Dream", r"Dream"),
    ("Decoder", r"Decoder"),
    ("Predictor", r"Predictor"),
]

CLASS_RE = re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)")


def classify(name: str) -> str:
    if re.search(r"Mock|Stub|Dummy|Fake", name):
        return "test_stub"
    if re.search(r"Bridge|Gateway|Builder|Factory|Integrator|Wrapper|Adapter", name):
        return "wrapper"
    if re.search(r"Nvidia|Kan|Sana|OSS|Backend|Plugin", name):
        return "external_backend"
    if re.search(r"Base|Abstract|^I[A-Z]|Core|Mixin", name):
        return "base"
    return "variant"


def collect_files(base_dirs):
    files = []
    for d in base_dirs:
        if not os.path.isdir(d):
            continue
        for dirpath, _dirs, names in os.walk(d):
            for n in names:
                if n.endswith((".py", ".yaml", ".yml")):
                    files.append(os.path.join(dirpath, n))
    return files


def main() -> None:
    # 1. 收集所有 class 及其文件
    cls_records = []  # (name, relpath)
    for dirpath, _dirs, names in os.walk(SRC):
        for n in names:
            if not n.endswith(".py"):
                continue
            p = os.path.join(dirpath, n)
            try:
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        m = CLASS_RE.match(line)
                        if m:
                            cls_records.append((m.group(1), os.path.relpath(p, ROOT)))
            except OSError:
                continue

    # 2. 读全部可引用文件内容，用于引用计数
    ref_files = collect_files(SCAN_DIRS)
    ref_texts = {}
    for p in ref_files:
        try:
            with open(p, encoding="utf-8", errors="ignore") as fh:
                ref_texts[os.path.relpath(p, ROOT)] = fh.read()
        except OSError:
            continue

    def ref_count(name: str, self_path: str) -> int:
        owners = set()
        for rel, text in ref_texts.items():
            if rel == self_path:
                # 定义文件内只算非定义行的引用
                if re.search(r"(?<!class\s)" + re.escape(name), text) and len(
                    re.findall(re.escape(name), text)
                ) > 1:
                    owners.add(rel)
                continue
            if name in text:
                owners.add(rel)
        return len(owners)

    # 3. 按概念聚类
    buckets = defaultdict(list)
    for name, rel in cls_records:
        for concept, pat in CONCEPTS:
            if re.search(pat, name):
                buckets[concept].append((name, rel, classify(name)))

    # 4. 输出台账
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    lines = [
        "# 重复概念归一化审计台账",
        "",
        "> 由 `scripts/duplicate_concept_audit.py` 只读扫描生成，请勿手改。",
        "> 角色：base=基础/抽象/混入；wrapper=桥接/工厂/网关；external_backend=外部后端；",
        "> test_stub=测试桩；variant=具体变体。引用数=该类在 src/tests/configs 中被引用的文件数。",
        "",
        "归一化原则：每个概念指定唯一权威 base（active），其余 base 标记 deprecated 并逐步并入；",
        "变体差异走配置（composed components），不再新建类；test_stub 迁入 tests；外部后端统一走适配接口。",
        "",
    ]
    total = 0
    for concept, _pat in CONCEPTS:
        rows = sorted(set(buckets.get(concept, [])), key=lambda r: (r[2], r[0]))
        if not rows:
            continue
        total += len(rows)
        lines.append(f"## {concept}（{len(rows)} 个类）")
        lines.append("")
        lines.append("| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |")
        lines.append("|---|---|---|---|---|")
        for name, rel, role in rows:
            rc = ref_count(name, rel)
            if role == "test_stub":
                action = "迁入 tests"
            elif role == "external_backend":
                action = "统一适配接口"
            elif role == "wrapper":
                action = "评估套娃、可配置化"
            elif role == "base":
                action = "候选权威/并入 deprecated"
            else:
                action = "变体配置化"
            lines.append(f"| {name} | {role} | {rc} | {rel} | {action} |")
        lines.append("")
    lines.insert(7, f"**纳入审计的类总数：{total}**")
    lines.insert(8, "")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"written: {OUT}")
    print(f"audited classes: {total}")


if __name__ == "__main__":
    main()
