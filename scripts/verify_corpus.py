"""验证 corpus_zh.txt 语料质量"""
import os
from collections import Counter
import re
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = str(_PROJECT_ROOT / "data" / "text" / "corpus_zh.txt")

def main():
    if not os.path.exists(CORPUS_PATH):
        print(f"[ERROR] 文件不存在: {CORPUS_PATH}")
        return

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    total_lines = len(lines)
    non_empty_lines = [l for l in lines if l.strip()]
    empty_lines = total_lines - len(non_empty_lines)

    # 字符统计
    total_chars = sum(len(l.rstrip("\n")) for l in lines)
    total_chinese_chars = sum(len(re.findall(r"[\u4e00-\u9fff]", l)) for l in lines)
    total_digits = sum(len(re.findall(r"\d", l)) for l in lines)
    total_english = sum(len(re.findall(r"[a-zA-Z]", l)) for l in lines)

    # 平均行长
    avg_len = total_chars / max(total_lines, 1)

    # 行长分布
    len_buckets = {"<10": 0, "10-30": 0, "30-60": 0, "60-100": 0, "100-200": 0, ">200": 0}
    for l in non_empty_lines:
        n = len(l.strip())
        if n < 10: len_buckets["<10"] += 1
        elif n < 30: len_buckets["10-30"] += 1
        elif n < 60: len_buckets["30-60"] += 1
        elif n < 100: len_buckets["60-100"] += 1
        elif n < 200: len_buckets["100-200"] += 1
        else: len_buckets[">200"] += 1

    # 字符级 n-gram 频次,粗略判断领域覆盖
    sample_text = "".join(non_empty_lines[:2000])
    char_counter = Counter(sample_text)
    top_chars = char_counter.most_common(20)

    # 关键词覆盖检查(粗略领域分布)
    keywords = {
        "AI/技术": ["模型", "学习", "神经", "算法", "数据", "训练", "智能", "计算", "网络", "深度"],
        "哲学": ["哲学", "思维", "意识", "存在", "认识", "真理", "价值", "意义", "思想", "理性"],
        "自然/科学": ["自然", "宇宙", "地球", "生命", "物理", "化学", "生物", "科学", "研究", "现象"],
        "社会/文化": ["社会", "文化", "历史", "中国", "世界", "国家", "人民", "民族", "传统", "发展"],
        "生活": ["生活", "时间", "工作", "学习", "家庭", "朋友", "健康", "快乐", "幸福", "爱"],
        "数学/代码": ["数", "函数", "变量", "代码", "程序", "排序", "矩阵", "向量", "梯度", "参数"],
    }
    keyword_hits = {}
    full_text = "".join(non_empty_lines)
    for category, words in keywords.items():
        hits = sum(full_text.count(w) for w in words)
        keyword_hits[category] = hits

    # 唯一行去重率
    unique_lines = len(set(l.strip() for l in non_empty_lines))
    duplicate_ratio = 1.0 - (unique_lines / max(len(non_empty_lines), 1))

    print("=" * 60)
    print("语料质量验证报告")
    print("=" * 60)
    print(f"文件路径: {CORPUS_PATH}")
    print(f"文件大小: {os.path.getsize(CORPUS_PATH)/1024:.1f} KB")
    print()
    print("[1] 行数统计")
    print(f"  总行数:       {total_lines}")
    print(f"  非空行:       {len(non_empty_lines)}")
    print(f"  空行:         {empty_lines}")
    print()
    print("[2] 字符统计")
    print(f"  总字符数:     {total_chars}")
    print(f"  中文字符:     {total_chinese_chars} ({100*total_chinese_chars/max(total_chars,1):.1f}%)")
    print(f"  英文字符:     {total_english} ({100*total_english/max(total_chars,1):.1f}%)")
    print(f"  数字字符:     {total_digits} ({100*total_digits/max(total_chars,1):.1f}%)")
    print(f"  平均行长:     {avg_len:.2f}")
    print()
    print("[3] 行长分布")
    for bucket, count in len_buckets.items():
        pct = 100 * count / max(total_lines, 1)
        bar = "█" * int(pct / 2)
        print(f"  {bucket:>8}: {count:5d} ({pct:5.1f}%) {bar}")
    print()
    print("[4] 领域关键词覆盖")
    for cat, hits in sorted(keyword_hits.items(), key=lambda x: -x[1]):
        print(f"  {cat:<12}: {hits:6d} 次命中")
    print()
    print("[5] 去重率")
    print(f"  唯一行数:     {unique_lines}")
    print(f"  重复率:       {duplicate_ratio*100:.2f}%")
    print()
    print("[6] Top 20 高频字符")
    print("  " + "  ".join(f"{c}({n})" for c, n in top_chars))
    print()
    print("[7] 前5行预览")
    for i, l in enumerate(non_empty_lines[:5]):
        print(f"  [{i+1}] {l.strip()[:80]}")
    print()
    print("[8] 后5行预览")
    for i, l in enumerate(non_empty_lines[-5:]):
        idx = len(non_empty_lines) - 5 + i + 1
        print(f"  [{idx}] {l.strip()[:80]}")
    print()
    print("=" * 60)
    # 质量评估
    issues = []
    if total_lines < 10000:
        issues.append(f"行数不足10000 ({total_lines})")
    if total_chinese_chars / max(total_chars, 1) < 0.5:
        issues.append(f"中文字符占比过低 ({100*total_chinese_chars/max(total_chars,1):.1f}%)")
    if duplicate_ratio > 0.3:
        issues.append(f"重复率过高 ({duplicate_ratio*100:.2f}%)")
    if avg_len < 10:
        issues.append(f"平均行长过短 ({avg_len:.2f})")
    if any(hits < 50 for hits in keyword_hits.values()):
        for cat, hits in keyword_hits.items():
            if hits < 50:
                issues.append(f"领域覆盖不足: {cat} 仅 {hits} 次命中")

    if issues:
        print("[质量问题]")
        for issue in issues:
            print(f"  ! {issue}")
    else:
        print("[质量评估] 全部通过 ✓")

if __name__ == "__main__":
    main()
