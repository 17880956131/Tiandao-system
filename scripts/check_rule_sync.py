# -*- coding: utf-8 -*-
r"""天道系统 · 规则分发一致性自检与同步（Rule Doc Sync，P432 v2：指针壳方案）

背景与 v2 修正：
    v1 采用「字节镜像」——真源改后需人工/脚本执行分发（--fix），但 AI 工具空间
    （.cursor/.workbuddy/.trae/.github）不会自动运行分发脚本，改根文件后只要没人
    执行 --fix，镜像就是旧内容（漂移 bug，P432 v2 记录）。

    v2 改为「指针壳」：各 AI 工具目录只放入口指针（指向根真源 PROJECT_RULES.md），
    内容不含规则正文。AI 会话启动时读壳 → 读根 = 永远最新，零漂移、零维护。
    日常改规则：只改根 PROJECT_RULES.md 即可，无需运行任何脚本。

2026-11-09 升级（body_compare）：
    AGENTS.md 此前归为 inject_section，脚本只校 RULE_INDEX 块头（指针行 + 版本串
    子串存在），对块内规则清单是否与真源一致、正文是否含新规则锚点，均不检查——
    导致规则 W/X/Y/Z 增补后 AGENTS.md 恒通过、漂移无人察觉。新增 kind=body_compare：
      (a) 动态解析真源 `### 规则X：标题` 标题集合（**不硬编码字母表**，规则集随真源
          自然生长；当前实测 13 条 G/M/O/Q/L/S/T/U/V/W/X/Y/Z），与 AGENTS.md RULE_INDEX
          块内 `- 规则X：` 清单做集合比对（缺/多都报）；
      (b) 真源版本前缀（`vX.Y | YYYY-MM-DD`）必须出现在块内；
      (c) 正文必须含本轮新规则稳定锚点（规则W/内存域、规则X/世代、规则Y/机械、
          规则Z/共识——选真源内稳定存在的概念词，不选易变措辞）。
    失败时打印具体文件/校验项/差异三元组，退出码非 0。

用法：
    python scripts/check_rule_sync.py            # 校验（壳漂移/缺失则 exit 1）
    python scripts/check_rule_sync.py --fix      # 重建/修复指针壳 + 重注入 body_compare 的 RULE_INDEX 块
    python scripts/check_rule_sync.py --json     # 追加输出/写入 JSON 报告
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "systems", "integration",
                           "rule_distribution.yaml")
REPORT_PATH = os.path.join(PROJECT_ROOT, "data", "states", "rule_sync.json")

VERSION_RE = re.compile(r"^>\s*版本[：:]\s*([^\r\n]+?)\s*$", re.M)
RULE_TITLE_RE = re.compile(r"^#{3,4}\s*规则([A-Z0-9.]+)[：:]\s*(.+?)\s*$", re.M)
# 从 RULE_INDEX 块内 `- 规则X：...` / `> - 规则X：...` 行抽取规则字母
# （只匹配列表项行，不匹配版本串散文里"新增规则W："这类叙述提及）
RULE_LINE_RE = re.compile(r"^\s*>?\s*-\s*规则([A-Z0-9.]+)[：:]", re.M)
# 从真源完整版本串抽前导版本前缀（vX.Y | YYYY-MM-DD），用于壳/块内是否同步的判据
VERSION_PREFIX_RE = re.compile(r"^(v[\d.]+(?:\.[\d.]+)?\s*\|\s*\d{4}-\d{2}-\d{2})")

SECTION_START = "<!-- RULE_INDEX:START -->"
SECTION_END = "<!-- RULE_INDEX:END -->"

# 指针壳的"真源版本"行标记（用于校验壳是否过期；AI 以读根文件为准，版本行仅提示）
SHELL_VER_MARK = "真源版本："

# body_compare 正文稳定锚点（规则字母 → [必须同时出现的稳定关键词]）。
# 选锚原则：真源内长期存在的概念词，不选易变的 P 编号/日期/措辞。
BODY_ANCHORS: dict[str, list[str]] = {
    "W": ["规则W", "内存域"],
    "X": ["规则X", "世代"],
    "Y": ["规则Y", "机械"],
    "Z": ["规则Z", "共识"],
}


def _abs(rel: str) -> str:
    return os.path.join(PROJECT_ROOT, rel.replace("/", os.sep))


def load_config() -> dict:
    try:
        import yaml
    except ImportError as e:
        print(f"[错误] 缺少 PyYAML 依赖: {e}")
        sys.exit(2)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except OSError as e:
        print(f"[错误] 分发拓扑配置缺失: {CONFIG_PATH} ({e})")
        sys.exit(2)
    if not isinstance(cfg, dict) or not cfg.get("source"):
        print(f"[错误] 配置结构无效: {CONFIG_PATH}（需 source/shells/detail_docs）")
        sys.exit(2)
    return cfg


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def version_of(text: str) -> str:
    m = VERSION_RE.search(text)
    return m.group(1) if m else ""


def version_prefix_of(ver_full: str) -> str:
    """从完整版本串抽前导版本前缀（vX.Y | YYYY-MM-DD）。"""
    m = VERSION_PREFIX_RE.search(ver_full.strip())
    return m.group(1) if m else ver_full


def rule_index_of(text: str) -> str:
    """从真源提取规则标题导航（`### 规则X：标题` → `- 规则X：标题`）。"""
    lines = [f"- 规则{m.group(1)}：{m.group(2)}" for m in RULE_TITLE_RE.finditer(text)]
    return "\n".join(lines) if lines else "- （真源中未发现 ### 规则标题）"


def rule_ids_of(text: str) -> set[str]:
    """动态解析真源中 `### 规则X：标题` 的规则字母集合（**不硬编码字母表**）。"""
    return {m.group(1) for m in RULE_TITLE_RE.finditer(text)}


def rule_ids_in_block(block: str) -> set[str]:
    """从 RULE_INDEX 块内抽取 `- 规则X：...` 行的规则字母集合。"""
    return {m.group(1) for m in RULE_LINE_RE.finditer(block)}


def _rel_to_source(target_path: str) -> str:
    """目标文件到真源（根 PROJECT_RULES.md）的相对路径，用于壳内指引。"""
    rel = os.path.relpath(_abs("PROJECT_RULES.md"), os.path.dirname(_abs(target_path)))
    return rel.replace(os.sep, "/")


def build_pointer_shell(src_text: str, src_ver: str, rel_source: str, note: str) -> str:
    """生成指针壳：头部说明 + 相对路径指向真源 + 规则索引导航（不含规则正文）。"""
    return (
        "# 天道系统规则入口（指针壳）\n"
        "\n"
        f"> **本文件是入口指针，不是规则副本（{note}）。**\n"
        f"> 规则唯一真源：项目根目录 [`PROJECT_RULES.md`]({rel_source})（{src_ver}，唯一手工维护点）。\n"
        f"> {SHELL_VER_MARK}{src_ver}\n"
        "> **进入项目后必须先读真源全文。** 真源变更无需同步本文件——本文件只指向真源，"
        "AI 读取本壳后应直接读取真源，保证永远拿到最新规则（P432 v2 指针壳方案，消除镜像漂移）。\n"
        "\n"
        "## 规则导航（自动生成，正文以真源为准）\n"
        "\n"
        f"{rule_index_of(src_text)}\n"
        "\n"
        "## 完整规则\n"
        "- 唯一权威：`PROJECT_RULES.md`（项目根目录，唯一手工维护点）\n"
        "- 详解文档：`.trae/rules/AGENT_RULES.md`（规则 A-Q 体系范本）\n"
        "- 旧详解正文已于 2026-11-09 归档：`tmp/注册规则_旧trae_project_rules_20261109.md`\n"
        "- 架构规则：`.trae/rules/architecture_rules.md`\n"
    )


def build_agent_section(src_text: str, src_ver: str) -> str:
    """生成 AGENTS.md 占位符区：规则索引导航 + 指向真源（不含规则正文）。"""
    return (
        SECTION_START + "\n"
        "> **规则导航（唯一真源：根目录 [`PROJECT_RULES.md`](./PROJECT_RULES.md)，"
        + src_ver
        + "，自动生成，禁止手改）**：\n"
        "> 正文以真源为准——进入项目后先读 `PROJECT_RULES.md` 全文；"
        "改规则只改该文件，AI 读真源即得最新，无需同步本区。\n"
        ">\n"
        + "\n".join(f"> {line}" for line in rule_index_of(src_text).splitlines())
        + "\n"
        + SECTION_END
    )


def inject_section(path: str, new_section: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            text = f.read()
    except OSError:
        return False
    if SECTION_START not in text or SECTION_END not in text:
        return False
    new_text = re.sub(
        re.escape(SECTION_START) + r".*?" + re.escape(SECTION_END),
        lambda m: new_section,
        text, count=1, flags=re.S)
    if new_text != text:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new_text)
        return True
    return False


def check_body_compare(path: str, src_text: str, src_ver: str) -> list[str]:
    """对 body_compare 类目标做正文比对，返回失败原因列表（空列表=通过）。

    比对项：
      1. RULE_INDEX 块存在；
      2. 块内规则字母集合 == 真源动态解析出的规则字母集合（不硬编码）；
      3. 真源版本前缀（vX.Y | YYYY-MM-DD）出现在块内；
      4. 正文含 BODY_ANCHORS 中每条规则的稳定锚点关键词。
    """
    fails: list[str] = []
    text = read_text(path)
    if SECTION_START not in text or SECTION_END not in text:
        fails.append(f"RULE_INDEX 块缺失（未找到 {SECTION_START} ... {SECTION_END}）")
        return fails

    block = text[text.index(SECTION_START):text.index(SECTION_END)]

    # (a) 规则集合比对——动态解析真源，不硬编码字母表
    src_ids = rule_ids_of(src_text)
    block_ids = rule_ids_in_block(block)
    missing = sorted(src_ids - block_ids)
    extra = sorted(block_ids - src_ids)
    if missing:
        fails.append(
            f"RULE_INDEX 块缺规则 {missing}（真源动态解析出 {len(src_ids)} 条：{sorted(src_ids)}；"
            f"块内仅 {len(block_ids)} 条：{sorted(block_ids)}）")
    if extra:
        fails.append(
            f"RULE_INDEX 块多出真源不存在的规则 {extra}（块内 {sorted(block_ids)} vs 真源 {sorted(src_ids)}）")

    # (b) 版本前缀比对
    ver_prefix = version_prefix_of(src_ver)
    if ver_prefix and ver_prefix not in block:
        fails.append(
            f"RULE_INDEX 块未含真源版本前缀 \"{ver_prefix}\"（真源版本串已更新，块内未同步）")

    # (c) 正文稳定锚点比对（在整份文件里查，不限于块内）
    for rid, kws in BODY_ANCHORS.items():
        absent = [kw for kw in kws if kw not in text]
        if absent:
            fails.append(
                f"正文缺规则{rid}稳定锚点关键词 {absent}（应同时出现 {kws}）")

    return fails


def collect(src_text: str, src_ver: str, cfg: dict) -> tuple[list[dict], list[dict]]:
    shells = []
    src_ids = sorted(rule_ids_of(src_text))
    for s in cfg.get("shells", []):
        path = _abs(s["path"])
        exists = os.path.exists(path)
        kind = s.get("kind", "pointer")

        if kind == "inject_section":
            # 旧 kind 兼容：行为同 body_compare 的块头检查（不做正文锚点）
            cur = read_text(path) if exists else ""
            if not exists or SECTION_START not in cur or SECTION_END not in cur:
                status = "MISSING" if not exists else "NOPLACEHOLDER"
                details = ["RULE_INDEX 块缺失" if exists else "文件缺失"]
            else:
                seg = cur[cur.index(SECTION_START):cur.index(SECTION_END)]
                expected_index = rule_index_of(src_text)
                has_header = ("规则导航" in seg and "正文以真源为准" in seg
                              and src_ver in seg)
                index_ok = all(line in seg for line in expected_index.splitlines())
                status = "OK" if (has_header and index_ok) else "DRIFT"
                details = []
                if not has_header:
                    details.append("指针头（规则导航/正文以真源为准/版本串）缺失或不匹配")
                if not index_ok:
                    details.append("RULE_INDEX 导航行与真源不一致")
        elif kind == "body_compare":
            cur = read_text(path) if exists else ""
            if not exists:
                status = "MISSING"
                details = ["文件缺失"]
            else:
                fails = check_body_compare(path, src_text, src_ver)
                status = "OK" if not fails else "DRIFT"
                details = fails
        else:
            # pointer 类：只校验"指针头"（## 规则导航 之前）——导航区过期不影响正确性
            # （AI 读真源全文），不参与 DRIFT 判定，避免加规则标题后误报"需修复"
            expected = build_pointer_shell(
                src_text, src_ver, _rel_to_source(s["path"]), s.get("note", ""))
            cur = read_text(path) if exists else ""
            if not exists:
                status = "MISSING"
                details = ["文件缺失"]
            else:
                head_cur = cur.split("## 规则导航")[0]
                head_exp = expected.split("## 规则导航")[0]
                status = "OK" if head_cur == head_exp else "DRIFT"
                details = []
                if status == "DRIFT":
                    details.append(
                        f"指针头与真源不一致（前 {len(head_exp)} 字符期望 ≠ 实际 {len(head_cur)} 字符）；"
                        f"运行 --fix 可重建")

        shells.append({
            "path": s["path"], "note": s.get("note", ""), "kind": kind,
            "exists": exists, "status": status, "details": details,
        })

    details = []
    for d in cfg.get("detail_docs", []):
        path = _abs(d["path"])
        exists = os.path.exists(path)
        details.append({
            "path": d["path"], "note": d.get("note", ""), "exists": exists,
            "src_version": src_ver, "status": "MISSING" if not exists else "INFO",
        })
    return shells, details


def do_sync(src_text: str, src_ver: str, shells: list[dict]) -> list[str]:
    fixed = []
    for s in shells:
        if s["status"] == "OK":
            continue
        if s["kind"] in ("inject_section", "body_compare"):
            # --fix 只重注入 RULE_INDEX 块，不改正文（正文由人维护）
            ok = inject_section(_abs(s["path"]), build_agent_section(src_text, src_ver))
            if ok:
                s["status"] = "OK"
                s["details"] = ["RULE_INDEX 块已重注入（正文锚点需人工确认）"]
                fixed.append(s["path"])
        else:
            content = build_pointer_shell(
                src_text, src_ver, _rel_to_source(s["path"]), s.get("note", ""))
            with open(_abs(s["path"]), "w", encoding="utf-8", newline="") as f:
                f.write(content)
            s["status"] = "OK"
            s["details"] = ["指针壳已重建"]
            fixed.append(s["path"])
    return fixed


def main() -> int:
    do_fix = "--fix" in sys.argv
    as_json = "--json" in sys.argv

    cfg = load_config()
    SOURCE = cfg["source"]
    src_abs = _abs(SOURCE)
    if not os.path.exists(src_abs):
        print(f"[错误] 真源不存在: {SOURCE}")
        return 2
    src_text = read_text(src_abs)
    src_ver = version_of(src_text)
    src_ids = sorted(rule_ids_of(src_text))

    shells, details = collect(src_text, src_ver, cfg)
    fixed = do_sync(src_text, src_ver, shells) if do_fix else []

    actionable = [s["path"] for s in shells if s["status"] != "OK"]

    print("=" * 72)
    print(f"规则分发一致性自检  |  真源 {SOURCE}（P432 v2 指针壳方案）")
    print(f"  真源版本 {src_ver[:120]}{'...' if len(src_ver) > 120 else ''}")
    print(f"  真源规则集（动态解析）：{len(src_ids)} 条 {src_ids}")
    print(f"  拓扑配置 {os.path.relpath(CONFIG_PATH, PROJECT_ROOT)}")
    print("  说明：分发点均为指针壳（不含规则正文），AI 读壳后直接读真源——真源变更零同步成本")
    print("=" * 72)
    print("\n【指针壳/注入区】")
    for s in shells:
        mark = {"OK": "OK ", "DRIFT": "!! ", "MISSING": "?? ", "NOPLACEHOLDER": "!! "}[s["status"]]
        print(f"  {mark} {s['status']:<12} {s['path']}  [{s['kind']}]  ({s['note']})")
        for d in s.get("details", []):
            print(f"        └─ {d}")
    print("\n【详解文档（版本提示）】")
    for d in details:
        mark = "OK " if d["status"] == "OK" else ".. "
        print(f"  {mark} {d['path']}  真源 {d['src_version'][:80]}{'...' if len(d['src_version']) > 80 else ''}")
    if any(d["exists"] for d in details):
        print("  注：详解文档保留手工详解正文，未自动覆盖；规则正文以真源为准。")

    if fixed:
        print("\n【已重建壳/重注入块】")
        for f in fixed:
            print(f"  + {f}")

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": os.path.relpath(CONFIG_PATH, PROJECT_ROOT),
        "source": {"path": SOURCE, "version": src_ver, "rule_ids": src_ids},
        "shells": shells, "detail_docs": details, "fixed": fixed,
        "actionable": actionable,
        "note": "v2 指针壳方案：分发点不含规则正文，只指向根真源；改规则无需运行分发脚本。"
                "body_compare 类动态比对真源规则集，不硬编码字母表。",
    }
    try:
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已写入: {os.path.relpath(REPORT_PATH, PROJECT_ROOT)}")
    except OSError as e:
        print(f"报告写入失败: {e}")

    if as_json:
        print("\n" + json.dumps(report, ensure_ascii=False, indent=2))

    print(f"\n{'通过' if not actionable else '需修复'} — "
          f"{len(actionable)} 个目标需处理")
    return 0 if not actionable else 1


if __name__ == "__main__":
    sys.exit(main())
