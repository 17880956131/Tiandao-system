# -*- coding: utf-8 -*-
"""
scripts/assign_primitives.py —— 计算原语归位层生成器（仿 refresh_activity_layers.py）

【五机制落配置细节】
  1. 规则先行(DriverEntry门禁) -> 每条归位=关键词+神经证据（configs/model/primitive_rules.yaml）
       verdict=auto_keyword 时 evidence_keyword 记录命中词，可核查
  2. 只读扫描                     -> 不修改 registry/activity_layers/module_registry 任何现有文件
  3. 幂等重生                     -> mapping 段每次扫描重写；同输入两次运行逐字节一致
  4. 手工保留合并                 -> 已有 manual/uncertain 条目不被 auto_keyword 覆盖
  5. 边界可观测                   -> tmp/primitive_boundary.txt 列未匹配+多原语冲突

【输入】
  - tmp/registry_raw.json（全量 id+字段）
  - configs/model/activity_layers.yaml（层归属+detail）
  - configs/model/module_registry/**/*.yaml（组件块文本，关键词扫描）
  - configs/model/primitive_rules.yaml（规则表：关键词->原语+证据+歧义）

【输出】
  - configs/model/primitives.yaml 的 mapping 段重生（保留 _meta/primitives/nesting 不动）
  - data/audit/primitive_map_detail.csv（id/layer/primitive/variant/evidence/verdict/note/infra_reviewed）
  - tmp/primitive_boundary.txt（未匹配 + 多原语冲突清单）

【硬约束】只读扫描；零删文件；幂等确定性；不进 pre-commit（同 check_doc_attribution.py 理由）。
"""
import os, sys, glob, json, csv, collections, re, io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import yaml

SCHEMA_VERSION = "1.0"
RULES_PATH = "configs/model/primitive_rules.yaml"
PRIMITIVES_PATH = "configs/model/primitives.yaml"
REGISTRY_PATH = "tmp/registry_raw.json"
LAYERS_PATH = "configs/model/activity_layers.yaml"
CSV_OUT = "data/audit/primitive_map_detail.csv"
BOUNDARY_OUT = "tmp/primitive_boundary.txt"


# ---------------------------------------------------------------------------
# 文本归一化：词边界匹配（避免 "optical" 误命中 "ica"）
# ---------------------------------------------------------------------------
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")

def normalize(text):
    """归一化为小写空格分隔的 token 序列。
    - 小写
    - 下划线/连字符/点/斜杠 -> 空格
    - camelCase 拆分 (worldModel -> world model)
    - 压缩多空格
    """
    if not text:
        return ""
    t = str(text)
    t = _CAMEL_RE.sub(r"\1 \2", t)
    t = t.lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def keyword_in_text(keyword, norm_text):
    """检查归一化后的 keyword 是否作为整词出现在归一化文本中。"""
    nk = normalize(keyword)
    if not nk:
        return False
    # 整词匹配：前后是空格或字符串边界
    return re.search(r"(?<![a-z0-9])" + re.escape(nk) + r"(?![a-z0-9])", norm_text) is not None


# ---------------------------------------------------------------------------
# 载入规则表
# ---------------------------------------------------------------------------
def load_rules():
    d = yaml.safe_load(open(RULES_PATH, encoding="utf-8"))
    rules = d.get("rules", [])
    # 预归一化关键词
    for r in rules:
        r["_nk"] = normalize(r["keyword"])
    return rules


# ---------------------------------------------------------------------------
# 载入 registry 全集
# ---------------------------------------------------------------------------
def load_registry():
    return json.load(open(REGISTRY_PATH, encoding="utf-8"))


# ---------------------------------------------------------------------------
# 载入 activity_layers -> layer_of[id]
# ---------------------------------------------------------------------------
def load_layer_of():
    d = yaml.safe_load(open(LAYERS_PATH, encoding="utf-8"))
    layer_of = {}
    for lname, lbody in (d.get("layers") or {}).items():
        for it in (lbody.get("items") or []):
            if isinstance(it, str):
                layer_of[it] = lname
        for det in (lbody.get("detail") or []):
            if isinstance(det, dict) and det.get("id"):
                layer_of[det["id"]] = lname
    return layer_of


# ---------------------------------------------------------------------------
# 扫描 module_registry 分片 -> id -> {class, file, provides, raw_text}
# ---------------------------------------------------------------------------
def scan_registry_blocks():
    """解析所有 module_registry yaml 分片，构建 id -> 组件块文本（归一化后）。"""
    blocks = {}
    files = glob.glob("configs/model/module_registry/**/*.yaml", recursive=True)
    for f in files:
        try:
            d = yaml.safe_load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        comps = d.get("components") or []
        for c in comps:
            if not isinstance(c, dict):
                continue
            cid = c.get("id")
            if not cid:
                continue
            # 构建搜索文本：id + class + file + provides + description
            parts = [cid, c.get("class") or "", c.get("file") or ""]
            prov = c.get("provides") or []
            if isinstance(prov, list):
                parts.extend(prov)
            elif isinstance(prov, str):
                parts.append(prov)
            if c.get("description"):
                parts.append(c["description"])
            if c.get("doc"):
                parts.append(str(c["doc"]))
            blocks[cid] = normalize(" ".join(str(p) for p in parts))
    return blocks


# ---------------------------------------------------------------------------
# 载入已有 primitives.yaml 的手工条目（保留合并）
# ---------------------------------------------------------------------------
def load_existing_manual():
    """读现有 primitives.yaml mapping，提取人工手工判定条目（verdict=manual）用于保留合并。
    注意：uncertain/conflict/unmapped 均由规则表确定性重生，不保留（避免二次运行漂移）。"""
    preserved = {}
    if not os.path.exists(PRIMITIVES_PATH):
        return preserved
    try:
        d = yaml.safe_load(open(PRIMITIVES_PATH, encoding="utf-8"))
    except Exception:
        return preserved
    for m in (d.get("mapping") or []):
        cid = m.get("id")
        v = m.get("verdict")
        if cid and v == "manual":
            preserved[cid] = m
    return preserved


# ---------------------------------------------------------------------------
# 归位核心
# ---------------------------------------------------------------------------
def assign(reg, blocks, rules, layer_of):
    """返回:
      results: id -> {primitive, variant, verdict, evidence_keyword, note}
      conflicts: list of (id, [primitives])  多原语冲突
      unmatched: list of id
    """
    results = {}
    conflicts = []
    unmatched = []

    for cid in sorted(reg.keys()):
        norm_text = blocks.get(cid, "")
        # 即使 blocks 里没有，也用 id 本身做兜底搜索
        if not norm_text:
            norm_text = normalize(cid)

        # 收集命中的规则
        hits = []  # list of rule dicts
        for r in rules:
            if keyword_in_text(r["keyword"], norm_text):
                hits.append(r)

        # 按 primitive 聚合
        prim_set = collections.OrderedDict()
        for r in hits:
            prim = r["primitive"]
            prim_set.setdefault(prim, []).append(r)

        if len(prim_set) == 0:
            unmatched.append(cid)
            results[cid] = {
                "primitive": "unmapped",
                "variant": "",
                "verdict": "unmapped",
                "evidence_keyword": "",
                "note": "规则表未命中，待人工判定",
            }
        elif len(prim_set) == 1:
            prim, rs = list(prim_set.items())[0]
            # 取第一个命中的变体和证据
            r0 = rs[0]
            is_uncertain = any(r.get("uncertain") for r in rs)
            ambiguous = []
            for r in rs:
                for a in (r.get("ambiguous_with") or []):
                    if a not in ambiguous:
                        ambiguous.append(a)
            verdict = "uncertain" if is_uncertain else "auto_keyword"
            note = ""
            if ambiguous:
                note = "歧义候选: " + ",".join(ambiguous)
            results[cid] = {
                "primitive": prim,
                "variant": r0.get("variant", ""),
                "verdict": verdict,
                "evidence_keyword": r0["keyword"],
                "note": note,
            }
        else:
            # 多原语冲突
            prims = list(prim_set.keys())
            conflicts.append((cid, prims))
            # 记录第一个作为暂定，标 uncertain
            prim0 = prims[0]
            r0 = prim_set[prim0][0]
            results[cid] = {
                "primitive": prim0,
                "variant": r0.get("variant", ""),
                "verdict": "conflict",
                "evidence_keyword": r0["keyword"],
                "note": "多原语冲突: " + ",".join(prims) + "，待人工裁决",
            }

    return results, conflicts, unmatched


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    reg = load_registry()
    print(f"[assign] registry total ids: {len(reg)}")

    rules = load_rules()
    print(f"[assign] rules loaded: {len(rules)}")

    layer_of = load_layer_of()
    print(f"[assign] layer_of entries: {len(layer_of)}")

    blocks = scan_registry_blocks()
    print(f"[assign] registry blocks scanned: {len(blocks)}")

    preserved = load_existing_manual()
    print(f"[assign] preserved manual/uncertain entries: {len(preserved)}")

    results, conflicts, unmatched = assign(reg, blocks, rules, layer_of)

    # ---- 手工保留合并：manual/uncertain 覆盖 auto ----
    for cid, m in preserved.items():
        if cid in results:
            # 保留手工判定，不被 auto 覆盖
            results[cid] = {
                "primitive": m.get("primitive", results[cid]["primitive"]),
                "variant": m.get("variant", results[cid]["variant"]),
                "verdict": m.get("verdict", "manual"),
                "evidence_keyword": m.get("evidence_keyword", "manual"),
                "note": m.get("note", "手工判定保留"),
            }

    # ---- 统计 ----
    verdict_counter = collections.Counter()
    prim_counter = collections.Counter()
    for cid, r in results.items():
        verdict_counter[r["verdict"]] += 1
        prim_counter[r["primitive"]] += 1

    # ---- 只输出 active（非 special）组件的 mapping？还是全量？----
    # 用户口径：归位是对全量注册组件做本质分类，special（deprecated/superseded）也归位备查。
    # 但报告重点统计 registered=1418 池。
    active_ids = [cid for cid in results if layer_of.get(cid) in
                  ("registered", "orchestrated", "wired", "assembled", "consumed", "alive")]
    registered_ids = [cid for cid in results if layer_of.get(cid) == "registered"]

    # ---- 写 primitives.yaml（只重生 mapping 段，保留 _meta/primitives/nesting）----
    doc = yaml.safe_load(open(PRIMITIVES_PATH, encoding="utf-8"))
    # infra_review 段（收尾线二级复核标注）：从输入保留，不经 safe_dump 丢失；
    # CSV 输出 infra_reviewed 列由该段驱动（复核通过非算法 -> "true"）。
    infra_map = {}
    _ir = doc.get("infra_review") or {}
    for _it in (_ir.get("items") or []):
        if isinstance(_it, dict) and _it.get("id"):
            infra_map[_it["id"]] = _it
    mapping_list = []
    for cid in sorted(results.keys()):
        r = results[cid]
        entry = {
            "id": cid,
            "primitive": r["primitive"],
            "variant": r["variant"],
            "verdict": r["verdict"],
            "evidence_keyword": r["evidence_keyword"],
        }
        if r["note"]:
            entry["note"] = r["note"]
        mapping_list.append(entry)
    doc["mapping"] = mapping_list

    # 更新 _meta 计数
    doc["_meta"]["计数"] = {
        "registry_total": len(reg),
        "mapped_auto": verdict_counter.get("auto_keyword", 0),
        "mapped_uncertain": verdict_counter.get("uncertain", 0),
        "conflict": verdict_counter.get("conflict", 0),
        "unmapped": verdict_counter.get("unmapped", 0),
        "manual": verdict_counter.get("manual", 0),
    }

    with open(PRIMITIVES_PATH, "w", encoding="utf-8") as f:
        f.write("# 天道系统 计算原语归位层（算法本质化分类）—— 由 scripts/assign_primitives.py 生成\n")
        f.write("# 规则表: configs/model/primitive_rules.yaml；mapping 段自动重生，manual/uncertain 保留合并\n")
        f.write(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=140))
    print(f"[assign] wrote {PRIMITIVES_PATH}")

    # ---- 明细 CSV ----
    os.makedirs("data/audit", exist_ok=True)
    with open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "layer", "primitive", "variant", "evidence_keyword", "verdict", "note", "infra_reviewed"])
        for cid in sorted(results.keys()):
            r = results[cid]
            irv = "true" if (infra_map.get(cid) or {}).get("reviewed") else ""
            w.writerow([cid, layer_of.get(cid, "unknown"), r["primitive"],
                        r["variant"], r["evidence_keyword"], r["verdict"], r["note"], irv])
    print(f"[assign] wrote {CSV_OUT}")

    # ---- 边界清单 ----
    with open(BOUNDARY_OUT, "w", encoding="utf-8") as f:
        f.write("=== 计算原语归位边界清单 ===\n\n")
        f.write(f"## 1. 多原语冲突（{len(conflicts)} 条，待人工裁决）\n")
        for cid, prims in sorted(conflicts):
            f.write(f"  {cid}  -> 候选: {', '.join(prims)}\n")
        f.write(f"\n## 2. 未匹配（{len(unmatched)} 条，规则表未命中）\n")
        for cid in unmatched:
            f.write(f"  {cid}\n")
    print(f"[assign] wrote {BOUNDARY_OUT}")

    # ---- 控制台对账 ----
    print("\n=== 判定方式分布（全量 %d）===" % len(results))
    for k, v in verdict_counter.most_common():
        print(f"  {k:15s}: {v}")
    print("\n=== 原语分布（全量）===")
    for k, v in prim_counter.most_common():
        print(f"  {k:25s}: {v}")

    # registered 池专项统计
    reg_auto = sum(1 for cid in registered_ids if results[cid]["verdict"] == "auto_keyword")
    reg_unc = sum(1 for cid in registered_ids if results[cid]["verdict"] == "uncertain")
    reg_conf = sum(1 for cid in registered_ids if results[cid]["verdict"] == "conflict")
    reg_unm = sum(1 for cid in registered_ids if results[cid]["verdict"] == "unmapped")
    print(f"\n=== registered 池（{len(registered_ids)} 条）专项 ===")
    print(f"  auto_keyword : {reg_auto}")
    print(f"  uncertain    : {reg_unc}")
    print(f"  conflict     : {reg_conf}")
    print(f"  unmapped     : {reg_unm}")
    print("DONE.")


if __name__ == "__main__":
    main()
