"""预存失败基线差分校验（配 configs/_generated/pytest_baseline.json）。

用途：跑一批 pytest，把结果与基线表比对，把"本来就挂"和"这次新挂"分开。
退出码：0=无新增（可能含未确认项但已单独列出）｜1=存在新增失败/新增收集错误｜2=无新增但有未确认项。

用法：
    python scripts/pytest_baseline_check.py
    python scripts/pytest_baseline_check.py tests/test_reasoner.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "_generated" / "pytest_baseline.json"

FAILED_RE = re.compile(r"^FAILED\s+(.+?)(?:\s+-\s+.*)?$")
ERROR_RE = re.compile(r"^ERROR\s+(.+?)(?:\s+-\s+.*)?$")


def load_baseline() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def baseline_targets(data: dict) -> list[str]:
    files: list[str] = []
    for item in data.get("known_failures", []):
        files.append(item["node_id"].split("::")[0])
    for item in data.get("known_collection_errors", []):
        files.append(item["file"])
    for item in data.get("pending_confirm", []):
        files.append((item.get("node_id") or item.get("file", "")).split("::")[0])
    return sorted({f for f in files if f})


def run_pytest(targets: list[str]) -> tuple[int, str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *targets,
        "-q",
        "--tb=no",
        "-rfE",
        "--continue-on-collection-errors",
        "-p",
        "no:cacheprovider",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def parse_rows(output: str) -> tuple[set[str], set[str]]:
    failed: set[str] = set()
    errored: set[str] = set()
    for line in output.splitlines():
        line = line.strip()
        m = FAILED_RE.match(line)
        if m:
            failed.add(m.group(1).strip())
            continue
        m = ERROR_RE.match(line)
        if m:
            errored.add(m.group(1).strip())
    return failed, errored


def main() -> int:
    data = load_baseline()
    known_fail = {i["node_id"] for i in data.get("known_failures", [])}
    known_err = {i["file"] for i in data.get("known_collection_errors", [])}
    pending = {(i.get("node_id") or i.get("file", "")) for i in data.get("pending_confirm", [])}

    targets = sys.argv[1:] or baseline_targets(data)
    if not targets:
        print("基线表为空且未传入目标，退出。")
        return 2

    print(f"基线文件：{BASELINE.relative_to(ROOT)}（{data.get('generated_at')}）")
    print(f"目标 {len(targets)} 个文件")
    code, output = run_pytest(targets)
    failed, errored = parse_rows(output)

    new_fail = sorted(f for f in failed if f not in known_fail and f not in pending)
    new_err = sorted(e for e in errored if e not in known_err and e not in pending)
    pending_hits = sorted((failed | errored) & pending)
    baseline_hits = sorted((failed | errored) & (known_fail | known_err))

    print("\n== 基线内（预期失败，不计回归） ==")
    for item in baseline_hits:
        print(f"  [base] {item}")
    if not baseline_hits:
        print("  （无）")

    print("\n== 未确认的预存失败（需人工判定） ==")
    for item in pending_hits:
        print(f"  [pend] {item}")
    if not pending_hits:
        print("  （无）")

    print("\n== 新增（疑似回归） ==")
    for item in new_fail + new_err:
        print(f"  [NEW ] {item}")
    if not new_fail and not new_err:
        print("  （无）")

    print("\n汇总：基线命中 %d | 未确认 %d | 新增 %d | pytest 退出码 %d"
          % (len(baseline_hits), len(pending_hits), len(new_fail) + len(new_err), code))

    if new_fail or new_err:
        return 1
    if pending_hits:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
