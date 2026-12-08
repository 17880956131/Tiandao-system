"""[P558] 消费接线断点扫描器（固化版）— 供主程序/系统/CLI 使用

用法：
  python scripts/consumer_wiring_scan.py          # CLI：扫描+输出报告
  from scripts.consumer_wiring_scan import scan_consumer_wiring  # 主程序调用

判定口径：
  - 排除 __init__.py（仅导出不算业务消费）
  - 排除 *audit* / *placeholder*（审计/占位引用不算业务消费）
输出：logs/output/wire_report.json（三类断点：待接/待删/声明失真）
"""
import pathlib
import re
import json
import datetime
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent

# 判定为非业务消费的路径特征
NON_CONSUMER_MARK = ("__init__.py", "audit", "placeholder")


import logging
_logger = logging.getLogger(__name__)
def _load_config():
    cfg_path = ROOT / "configs/common/registries/consumer_wiring.yaml"
    if not cfg_path.exists():
        return {"consumer_wiring": {"declarations": [], "consumers": [], "wire_points": []}}
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _load_registry_ids():
    """module_registry 全量 module_id 集合"""
    ids = set()
    for p in (ROOT / "configs/model/module_registry").rglob("*.yaml"):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
            ids.update(re.findall(r"module_id:\s*([\w:+\-\.]+)", t))
            ids.update(re.findall(r"(\w+\.\w+\.\w+)", t))
        except Exception as e:
            _logger.debug("_load_registry_ids 操作失败: %s", e)
    return ids


def _load_mount_text():
    txt = ""
    for p in (ROOT / "configs").rglob("*system_mount*.yaml"):
        try:
            txt += p.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            _logger.debug("_load_mount_text 操作失败: %s", e)
    return txt


def _locate_class_file(class_name, module_id=None):
    """定位组件定义文件：先按 module_id 文件名精确匹配，再按类名大小写不敏感搜索"""
    if module_id:
        for p in (ROOT / "src").rglob(f"*{module_id.split('.')[-1]}.py"):
            if p.is_file():
                return str(p.relative_to(ROOT))
    for p in (ROOT / "src").rglob("*.py"):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
            if re.search(rf"class\s+{re.escape(class_name)}\b", t, re.IGNORECASE):
                return str(p.relative_to(ROOT))
        except Exception as e:
            _logger.debug("_locate_class_file 操作失败: %s", e)
    return None


def _find_refs(name):
    refs = []
    src_root = ROOT / "src"
    for p in src_root.rglob("*.py"):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
            if name in t:
                refs.append(str(p.relative_to(src_root)).replace("\\", "/"))
        except Exception as e:
            _logger.debug("_find_refs 操作失败: %s", e)
    return refs


def scan_consumer_wiring(root: pathlib.Path | None = None) -> dict:
    """[P558] 断点扫描主函数：消费声明 vs 注册/挂载/消费引用 三方对账

    返回报告 dict：{generated, total_declared, items:[{module_id, verdict, ...}], breakdown}
    verdict: 待接 / 待删 / 声明失真 / 已消费
    """
    global ROOT
    if root is not None:
        ROOT = pathlib.Path(root)
    cfg = _load_config()
    decls = cfg["consumer_wiring"]["declarations"]
    reg_ids = _load_registry_ids()
    mount_text = _load_mount_text()

    report = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "P558 consumer_wiring_scan",
        "total_declared": len(decls),
        "breakdown": {"待接": [], "待删": [], "声明失真": [], "已消费": [], "已登记": []},
        "items": [],
    }

    for d in decls:
        mid = d["module_id"]
        class_name = mid.split(".")[-1].split(":")[0]
        variants = {mid, class_name, mid.split(":")[0]}
        variants = {v for v in variants if len(v) > 5}

        registered = any(any(v in r for v in variants) for r in reg_ids)
        mounted = any(v in mount_text for v in variants)
        refs = []
        for v in variants:
            refs.extend(_find_refs(v))
        refs = list(dict.fromkeys(refs))

        # 自身文件 + 非业务消费排除
        src_root = ROOT / "src"
        self_files = {str(p.relative_to(src_root)).replace("\\", "/")
                      for p in src_root.rglob("*.py") if class_name in p.name}
        consumers = [r for r in refs if r not in self_files
                     and not any(m in r for m in NON_CONSUMER_MARK)]

        status = d.get("status", "pending_verify")
        if status in ("documented", "deleted"):
            verdict = "已登记"
        elif status == "pending_delete" and len(consumers) == 0:
            verdict = "待删"
        elif len(consumers) == 0:
            verdict = "待接" if status == "pending_wire" else "声明失真"
        else:
            verdict = "已消费"

        item = {
            "module_id": mid,
            "class": class_name,
            "file": _locate_class_file(class_name, mid),
            "consumer": d.get("consumer"),
            "wire": d.get("wire"),
            "registered": registered,
            "mounted": mounted,
            "consumer_refs": len(consumers),
            "consumers": consumers[:4],
            "verdict": verdict,
            "note": d.get("note", ""),
        }
        report["items"].append(item)
        report["breakdown"][verdict].append(mid)

    return report


def main():
    report = scan_consumer_wiring()
    out = ROOT / "logs/output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "wire_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[P558] 断点扫描完成: 总数{report['total_declared']} "
          f"待接{len(report['breakdown']['待接'])} 待删{len(report['breakdown']['待删'])} "
          f"声明失真{len(report['breakdown']['声明失真'])} 已消费{len(report['breakdown']['已消费'])}")
    for it in report["items"]:
        print(f"  [{it['verdict']:4s}] {it['module_id']:42s} file={it['file']} refs={it['consumer_refs']}")
    print(f"报告: logs/output/wire_report.json")


if __name__ == "__main__":
    main()
