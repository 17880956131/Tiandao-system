"""[P558] 消费接线断点自动修复器 — 递归扫描修复

可自动修复：
  1. 待删（pending_delete + 0 消费方）→ git rm 删除文件（git 可恢复）
  2. 声明失真（0 业务消费方）→ 更新声明状态 documented（登记审计，不改历史专项文档）
不可自动（输出需人工项）：待接（消费逻辑需人工接线）

用法：
  python scripts/consumer_wiring_fix.py [--dry-run]

递归逻辑：扫描 → 修复可自动项 → 重扫 → 直到无自动可修项
输出：logs/output/wire_fix_report.json
"""
import pathlib
import json
import datetime
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from consumer_wiring_scan import scan_consumer_wiring, ROOT as SCAN_ROOT  # noqa: E402

CFG = ROOT / "configs/common/registries/consumer_wiring.yaml"


def _update_decl_status(module_id: str, new_status: str):
    """精确更新 consumer_wiring.yaml 中该声明的 status 行"""
    lines = CFG.read_text(encoding="utf-8").splitlines(keepends=True)
    in_decl = False
    for i, ln in enumerate(lines):
        if "module_id:" in ln and module_id in ln:
            in_decl = True
            continue
        if in_decl:
            if "status:" in ln:
                lines[i] = re_sub_status(ln, new_status)
                CFG.write_text("".join(lines), encoding="utf-8")
                return True
            if ln.strip().startswith("- module_id:"):
                break
    return False


def re_sub_status(line: str, new_status: str) -> str:
    import re
    return re.sub(r"status:\s*[\w]+", f"status: {new_status}", line)


def auto_fix(dry_run: bool = False, max_rounds: int = 3) -> dict:
    fixes = []
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        report = scan_consumer_wiring()
        round_fixes = []
        for item in report["items"]:
            mid = item["module_id"]
            if item["verdict"] == "待删" and item.get("file"):
                f = item["file"]
                if not dry_run:
                    subprocess.run(["git", "rm", "--quiet", f], cwd=str(ROOT), check=True)
                    _update_decl_status(mid, "deleted")
                round_fixes.append(f"待删→删除 {f}（git 可恢复）")
            elif item["verdict"] == "声明失真":
                if not dry_run:
                    _update_decl_status(mid, "documented")
                round_fixes.append(f"声明失真→登记 {mid}（documented，历史文档状态不动）")
        fixes.extend(round_fixes)
        if not round_fixes:
            break
    result = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": dry_run,
        "rounds": rounds,
        "fixes": fixes,
        "remaining_auto_fixable": [i for i in report["items"]
                                   if i["verdict"] in ("待删", "声明失真")] if report else [],
        "need_manual": [i for i in report["items"] if i["verdict"] == "待接"],
    }
    out = ROOT / "logs/output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "wire_fix_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    dry = "--dry-run" in sys.argv
    res = auto_fix(dry_run=dry)
    print(f"[P558] 自动修复{'（dry-run 预览）' if dry else ''} 完成: {len(res['fixes'])} 项")
    for f in res["fixes"]:
        print(f"  ✓ {f}")
    if res["need_manual"]:
        print("\n需人工接线（消费逻辑不可自动）:")
        for i in res["need_manual"]:
            print(f"  ✎ {i['module_id']} → wire={i['wire']} consumer={i['consumer']}")
    print(f"\n报告: logs/output/wire_fix_report.json")


if __name__ == "__main__":
    main()
