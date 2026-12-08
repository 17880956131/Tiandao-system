# -*- coding: utf-8 -*-
"""CI 健康率持续监控 — 每次提交前运行，低于基线直接失败

用法:
  python scripts/ci_health_check.py              # 检查三条件
  python scripts/ci_health_check.py --rebuild     # 重建基线（新基线提交时）
  python scripts/ci_health_check.py --baseline 3800  # 覆盖健康阈值

九合一检查:
  1. import 健康率 >= 基线（或指定阈值）
  2. 零 CRITICAL 反向依赖
  3. 集成验证 ALL CHECKS PASSED
  4. Phase 1 关键删除守护（防止代码再生复活）
  5. 下沉声明 done 状态目标文件存在性验证
  6. 提取模块冒烟（ABot-World 等第三方模块导入验证）
  7. 配置路由缺口（调用未命中 WARN）
  8. 配置登记一致性（P363 续，WARN）
  9. 规则R回退模拟扫描（WARN，防回潮）
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_FILE = ROOT / "configs" / "_generated" / "ci_baseline.json"
HEALTH_FILE = ROOT / "configs" / "_generated" / "import_health.json"

# Phase 1 关键删除：这些文件必须不存在（已修复的 CRITICAL 反向依赖）
PHASE1_GUARD_DELETED = [
    "src/common/L1_0_definitions/permissions/permission_validator.py",
    "src/common/L1_0_definitions/types/research/liquid/_bridge.py",
    "src/common/L1_0_definitions/types/research/shannon/agent_registry.py",
]

OK = "\033[92m"      # 绿色
FAIL = "\033[91m"    # 红色
WARN = "\033[93m"    # 黄色
BOLD = "\033[1m"
RESET = "\033[0m"


def run(cmd: list[str], capture: bool = True) -> tuple[int, str, str]:
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=capture, text=True, timeout=180)
    return r.returncode, r.stdout, r.stderr


def load_baseline() -> dict:
    if BASELINE_FILE.exists():
        return json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    # 默认基线
    return {"min_ok": 3800, "max_critical": 0}


def save_baseline() -> None:
    h = json.loads(HEALTH_FILE.read_text(encoding="utf-8"))
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "min_ok": h.get("ok", 0),
        "total": h.get("total", 0),
        "max_critical": 0,
    }
    BASELINE_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{OK}基线已保存: min_ok={data['min_ok']}/{data['total']}{RESET}")


def check_health(baseline: dict) -> bool:
    print(f"\n{BOLD}--- 1/5 导入健康率 ---{RESET}")
    rc, stdout, _ = run([sys.executable, str(ROOT / "scripts/check_import_health.py")])
    if not HEALTH_FILE.exists():
        print(f"{FAIL} 健康率输出文件缺失{RESET}")
        return False
    h = json.loads(HEALTH_FILE.read_text(encoding="utf-8"))
    ok = h.get("ok", 0)
    total = h.get("total", 0)
    min_ok = baseline.get("min_ok", 3800)
    pct = ok / total * 100 if total else 0
    status = f"{OK}PASS{RESET}" if ok >= min_ok else f"{FAIL}FAIL{RESET}"
    print(f"  OK/Total: {ok}/{total} ({pct:.1f}%), 阈值: {min_ok}  →  {status}")
    if ok < min_ok:
        print(f"  {FAIL}健康率低于基线 {min_ok}{RESET}")
        return False
    return True


def check_wiring(baseline: dict) -> bool:
    print(f"\n{BOLD}--- 2/5 纵向反向依赖 ---{RESET}")
    rc, stdout, stderr = run([
        sys.executable, str(ROOT / "scripts/detect_wiring_conflicts.py"),
        "--type", "pyramid", "--strict",
    ])
    output = stdout + stderr
    # 扫描 "CRITICAL" 关键词
    critical_count = output.count("CRITICAL")
    max_c = baseline.get("max_critical", 0)
    if critical_count > max_c:
        print(f"  {FAIL}发现 {critical_count} 处 CRITICAL 反向依赖（允许: {max_c}）{RESET}")
        # 打印关键行
        for line in output.splitlines():
            if "CRITICAL" in line or "🔴" in line:
                print(f"    {line.strip()}")
        return False
    print(f"  CRITICAL: {critical_count}/{max_c} → {OK}PASS{RESET}")
    return True


def check_integration() -> bool:
    """集成验证 — verify_integration.py 已于 2026-09-01 移除（git ea7f92f1），
    改用规则 §六 规定的核心架构审查（architecture_audit.py，ERROR=0 即通过）。"""
    print(f"\n{BOLD}--- 3/5 集成验证（架构审查） ---{RESET}")
    rc, stdout, stderr = run([
        sys.executable, str(ROOT / "scripts/architecture_audit.py"),
    ])
    output = stdout + stderr
    if rc == 0 and "ERROR:    0" in output:
        print(f"  {OK}PASS{RESET}")
        return True
    print(f"  {FAIL}集成验证未通过（架构审查 ERROR>0 或脚本失败 rc={rc}）{RESET}")
    return False


def check_phase1_guard() -> bool:
    print(f"\n{BOLD}--- 4/5 Phase 1 守护 ---{RESET}")
    all_ok = True
    for rel_path in PHASE1_GUARD_DELETED:
        fp = ROOT / rel_path
        if fp.exists():
            print(f"  {FAIL}复活: {rel_path}{RESET}")
            all_ok = False
        else:
            print(f"  {OK}✓{RESET} {rel_path}")
    if all_ok:
        print(f"  {OK}所有 Phase 1 关键删除守护通过{RESET}")
    return all_ok


def check_sinking_declarations() -> bool:
    """验证 sinking_declarations 中 done 状态的目标文件存在"""
    print(f"\n{BOLD}--- 5/5 下沉声明验证 ---{RESET}")
    import yaml
    cfg_path = ROOT / "configs" / "model" / "wiring" / "wiring_groups.yaml"
    if not cfg_path.exists():
        print(f"  {FAIL}wiring_groups.yaml 不存在{RESET}")
        return False
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    decls = cfg.get("sinking_declarations", [])
    if not decls:
        print(f"  {WARN}无下沉声明{RESET}")
        return True

    all_ok = True
    checked = 0
    for decl in decls:
        for cand in decl.get("candidates", []):
            if cand.get("status") != "done":
                continue
            checked += 1
            target_path = cand.get("target_path", "")
            # target_path 是模块路径，转文件路径
            rel = target_path.replace(".", "/") + ".py"
            fp = ROOT / "src" / rel
            if not fp.exists():
                # 尝试 __init__.py
                fp = ROOT / "src" / rel.replace(".py", "/__init__.py")
            if fp.exists():
                print(f"  {OK}✓{RESET} {target_path}")
            else:
                print(f"  {FAIL}✗{RESET} {target_path} (目标文件不存在)")
                all_ok = False

    if checked == 0:
        print(f"  {WARN}无 done 状态条目{RESET}")
    elif all_ok:
        print(f"  {OK}{checked} 个 done 条目目标文件全部存在{RESET}")
    return all_ok


# 提取模块冒烟列表（从 ABot-World / ai-berkshire 提取的模块）
EXTRACTED_MODULES = [
    "common.L2_0_tools.logging.unified_logger",
    "common.L2_0_tools.training.scheduler",
    "common.L2_0_tools.training.causal_rope",
    "common.L2_0_tools.training.seed",
    "common.L2_0_tools.quantization.fp8_quantizer",
    "common.L2_0_tools.memory.gpu_memory",
    "common.L2_0_tools.profiling.cuda_kernel_buckets",
    "common.L2_0_tools.numerics.exact_math",
    "whole_brain.norm.variants.fp32_rmsnorm",
    "whole_brain.norm.variants.flash_norm",
    "whole_brain.ffn.variants.tiled_linear",
    "whole_brain.rope.variants.flash_rope",
    "whole_brain.attention.variants.multi_backend",
    "whole_brain.scheduler.variants.flow_match",
    "whole_brain.inference.variants.pyramid_inference",
]


def check_extracted_modules() -> bool:
    """验证 ABot-World 提取模块可正常导入"""
    print(f"\n{BOLD}--- 6/6 提取模块冒烟 ---{RESET}")
    import importlib
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)  # common/whole_brain 在 src/ 下，直接导入会 No module named
    all_ok = True
    for mod_path in EXTRACTED_MODULES:
        try:
            importlib.import_module(mod_path)
            print(f"  {OK}✓{RESET} {mod_path}")
        except Exception as e:
            print(f"  {FAIL}✗{RESET} {mod_path} → {e}")
            all_ok = False
    if all_ok:
        print(f"  {OK}{len(EXTRACTED_MODULES)}/{len(EXTRACTED_MODULES)} 提取模块全部可导入{RESET}")
    return all_ok


def check_config_routes() -> bool:
    """[P363 根治 2026-10-07] 配置路由缺口闸门

    防复发三查：
      1. 僵尸路由 — routes.yaml 显式注册指向的文件必须存在（FAIL 若缺失）
      2. 覆盖缺口 — configs 每个有效 yaml 必须有短名/长名路由（FAIL 若缺口）
      3. 调用未命中 — 代码 load_yaml_config/get_config_path 的静态字符串名
         逐一验证可解析（MISS 打印 WARN 列表，不 FAIL：docstring 示例与
         动态拼接天然排除，避免误报）
    """
    print(f"\n{BOLD}--- 7/7 配置路由缺口 ---{RESET}")
    import re
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from common.L2_0_tools.config.config_router import (
        _CONFIG_ROUTES,
        _SCAN_EXCLUDED_PREFIXES,
        get_config_path,
    )

    all_ok = True

    # 1. 僵尸路由
    zombie = []
    for name, rel in _CONFIG_ROUTES.items():
        if rel.startswith("configs/") and not (ROOT / rel).exists():
            zombie.append((name, rel))
    if zombie:
        print(f"  {FAIL}僵尸路由（指向文件不存在）{len(zombie)} 个{RESET}")
        for n, r in zombie[:10]:
            print(f"    {n} -> {r}")
        all_ok = False
    else:
        print(f"  {OK}✓{RESET} 无僵尸路由（{len(_CONFIG_ROUTES)} 条注册全部有效）")

    # 2. 覆盖缺口（排除前缀与 config_router._SCAN_EXCLUDED_PREFIXES 口径一致）
    excluded = tuple("configs/" + p for p in _SCAN_EXCLUDED_PREFIXES)
    gap = []
    for dirpath, _, files in os.walk(ROOT / "configs"):
        for fn in files:
            if not fn.endswith((".yaml", ".yml")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), ROOT).replace("\\", "/")
            if rel.startswith(excluded):
                continue
            short = os.path.splitext(fn)[0]
            long_name = rel.replace("configs/", "").replace(".yaml", "").replace(".yml", "").replace("/", "_")
            if short in _CONFIG_ROUTES or long_name in _CONFIG_ROUTES:
                continue
            gap.append(rel)
    if gap:
        print(f"  {FAIL}覆盖缺口 {len(gap)} 个 yaml 无路由{RESET}")
        for g in gap[:10]:
            print(f"    {g}")
        all_ok = False
    else:
        print(f"  {OK}✓{RESET} 配置全覆盖（无缺口）")

    # 3. 代码调用未命中（WARN 列表，不 FAIL）
    call_names = set()
    pat = re.compile(r"(?:load_yaml_config|get_config_path)\(\s*[\"']([^\"']+)[\"']")
    for dirpath, _, files in os.walk(src_dir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            try:
                rel = os.path.relpath(os.path.join(dirpath, fn), ROOT).replace("\\", "/")
                text = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for m in pat.finditer(text):
                name = m.group(1)
                # 排除跨行/注释吸串等噪声（调用名应为单行纯字符串）
                if "\n" in name or name.strip().startswith("#"):
                    continue
                call_names.add(name)
    miss = sorted(n for n in call_names if get_config_path(n, required=False) is None)
    if miss:
        print(f"  {WARN}调用未命中 {len(miss)} 个（WARN，docstring/动态名除外）{RESET}")
        for n in miss[:12]:
            print(f"    {n}")
    else:
        print(f"  {OK}✓{RESET} 代码配置调用全部可解析（{len(call_names)} 个）")

    return all_ok


def check_config_registry_consistency() -> bool:
    """[P363 续 2026-10-07] 配置-代码登记一致性（WARN，不 FAIL）

    复用 scripts/config_sync.py 的比对能力：**全部配置 yaml** 的 python_path 引用
    （module_registry 分片 + brain_regions/engines 等）与 src/ 源码事实比对——
    源代码改动后配置过期会在本检查暴露：
      - 丢失 > 0：登记路径无法定位（源文件被移动/删除，配置未跟随）→ WARN + 列表
      - 可自愈 > 0：class_name 全局唯一可自动修正 → WARN + 提示跑 config_sync --fix
      - 冲突 > 0：class_name 多候选 → WARN + 列表（需人工）
    无可自愈项即 PASS（不 FAIL：存量丢失/并发代理在途可能导致临时不一致）。
    """
    print(f"\n{BOLD}--- 8/8 配置登记一致性 ---{RESET}")
    sys.path.insert(0, str(ROOT / "scripts"))
    import config_sync
    module_facts, class_index = config_sync.collect_source_facts()
    refs = config_sync.load_path_refs()
    fixable, missing, conflicts = config_sync.check(refs, module_facts, class_index)

    total = len(refs)
    if not (fixable or missing or conflicts):
        print(f"  {OK}✓{RESET} {total} 条路径引用与源码事实全部一致")
        return True

    if missing:
        print(f"  {WARN}丢失 {len(missing)} 条（登记路径无法定位，源文件移动/删除未跟随）{RESET}")
        for shard, mid, pp in missing[:10]:
            print(f"    {shard} | {mid}: {pp}")
        if len(missing) > 10:
            print(f"    ... 其余 {len(missing) - 10} 条")
    if fixable:
        print(f"  {WARN}可自愈 {len(fixable)} 条（class_name 全局唯一）→ 运行 python scripts/config_sync.py --fix{RESET}")
        for shard, mid, old, new in fixable[:8]:
            print(f"    {shard} | {mid}: {old} -> {new}")
    if conflicts:
        print(f"  {WARN}冲突 {len(conflicts)} 条（class_name 多候选，需人工）{RESET}")
        for shard, mid, cn, cands in conflicts[:5]:
            print(f"    {shard} | {mid}: {cn} -> {cands}")
    return True


def check_endpoint_wiring() -> bool:
    """[P562 2026-10-08] 端点文件挂载完整性闸门（WARN，不 FAIL）

    api/stream/server 下含 @app.route 的端点模块必须被主 app 挂载
    （dashboard.py / stream_server_core.py import 即注册）。
    文件存在但从未接线 = 能运行无效果=假（路由 404 → 前端空 JSON）——
    治 dashboard_camera.py 从未挂载事故。命中 > 0 → WARN 列表；0 → PASS。
    """
    print(f"\n{BOLD}--- 10/10 端点文件挂载完整性 ---{RESET}")
    server_dir = ROOT / "src" / "common" / "L5_2_services" / "api" / "stream" / "server"
    if not server_dir.exists():
        print(f"  {WARN}server 目录不存在（跳过）{RESET}")
        return True
    # 挂载宿主：主入口 + 所有被引用的挂载文件（import 即注册）
    hosts = []
    for cand in ("dashboard.py", "stream_server_core.py", "dashboard_extended.py"):
        fp = server_dir / cand
        if fp.exists():
            hosts.append(fp.read_text(encoding="utf-8", errors="replace"))
    # api/servers/stream.py 是另一挂载入口（mobile_ws/thoughts/user_api 在此注册）
    _alt = ROOT / "src" / "common" / "L5_2_services" / "api" / "servers" / "stream.py"
    if _alt.exists():
        hosts.append(_alt.read_text(encoding="utf-8", errors="replace"))
    host_text = "\n".join(hosts)
    un_wired = []
    for py in sorted(server_dir.glob("*.py")):
        if py.name in ("__init__.py", "dashboard.py", "stream_server_core.py"):
            continue
        text = py.read_text(encoding="utf-8", errors="replace")
        if "@app.route" not in text and "@bp.route" not in text:
            continue  # 非端点模块（纯函数/工具），不要求挂载
        mod = py.stem
        # 挂载判定：宿主文本含该模块的 import（import dashboard_xxx / from ... import dashboard_xxx）
        if re.search(r"(^|\s)(import|from)\s+[^\n]*\b%s\b" % re.escape(mod), host_text):
            continue
        un_wired.append(py.name)
    if not un_wired:
        print(f"  {OK}✓{RESET} 全部端点模块已挂载（{len([p for p in server_dir.glob('*.py')])} 文件扫描）")
        return True
    print(f"  {WARN}未挂载端点模块 {len(un_wired)} 个（含 @app.route 但无宿主 import → 路由 404，"
          f"需在 dashboard.py 接线 # noqa: F401）{RESET}")
    for u in un_wired:
        print(f"    {u}")
    return True


def check_pytest() -> bool:
    """[P565 2026-10-08，2026-10-10 恢复] 下沉组件 pytest 回归闸门（FAIL 门）

    常驻回归测试覆盖 P565 三个恢复下沉组件（批调度/远端归集/认知再生）
    + P593 装配活性快照埋点。任何"下沉后失活/接口漂移/埋点回归"都会被
    本闸门拦截。收集用例数为 0 或失败即 FAIL。
    """
    print(f"\n{BOLD}--- 11/11 下沉组件与活性埋点 pytest 回归 ---{RESET}")
    test_files = [
        str(ROOT / "tests/common/L4_0_engines/training/loop/test_continuous_batch_scheduler.py"),
        str(ROOT / "tests/common/L4_0_engines/infra/refine/test_remote_ingest.py"),
        str(ROOT / "tests/common/L2_0_tools/modeling/weights/test_cognitive_regeneration.py"),
        str(ROOT / "tests/common/L5_2_services/orchestrators/test_assembly_liveness.py"),
    ]
    missing = [t for t in test_files if not Path(t).exists()]
    if missing:
        print(f"  {FAIL}回归测试文件缺失{RESET}")
        for m in missing:
            print(f"    {m}")
        return False
    rc, stdout, stderr = run([
        sys.executable, "-m", "pytest", "-q", *test_files,
    ], capture=True)
    output = stdout + stderr
    # 收集用例数：pytest 摘要行 "N passed" / "N failed" 等
    if rc == 0 and "passed" in output:
        m = re.search(r"(\d+) passed", output)
        n = int(m.group(1)) if m else 0
        print(f"  {OK}PASS{RESET} pytest {n} 用例全通过")
        return True
    print(f"  {FAIL}FAIL{RESET} pytest 回归未通过（rc={rc}）")
    for line in output.splitlines()[-15:]:
        print(f"    {line}")
    return False


def check_no_fallback_simulation() -> bool:
    """[规则R 2026-10-08] 回退模拟模式扫描（WARN，不 FAIL）

    src/ 全量扫描"回退/降级到模拟"行为描述（降级到模拟数据、自动切模拟后端、
    fallback randn 等）。合规声明行（含 规则R/unavailable/不降级/禁止/拒绝/
    仅显式 等）不计入。命中 > 0 → WARN 列表（防回潮可视）；0 → PASS。
    不 FAIL：并发代理在途改动可能短暂引入描述性措辞，先暴露后治理。
    """
    print(f"\n{BOLD}--- 9/9 规则R回退模拟扫描 ---{RESET}")
    pattern = re.compile(
        r"(降级到模拟|降级为模拟|回退到模拟|回退模拟|自动切换到模拟|"
        r"自动使用模拟|降级.*模拟数据|"
        r"fallback.*simulat|simulat.*fallback)",
        re.IGNORECASE)
    excluded = re.compile(
        r"(规则R|unavailable|不降级|不自动|禁止|拒绝|仅显式|显式|"
        r"无模拟|no_real_input)")
    hits = []
    for py in sorted((ROOT / "src").rglob("*.py")):
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if pattern.search(line) and not excluded.search(line):
                rel = py.relative_to(ROOT)
                hits.append(f"{rel}:{i}: {line.strip()[:90]}")
    if not hits:
        print(f"  {OK}✓{RESET} src/ 无回退模拟行为（规则R 防回潮，0 命中）")
        return True
    print(f"  {WARN}回退模拟命中 {len(hits)} 处（WARN，需按规则R治理：真实功能降级"
          f"→显式报错/unavailable；设计即模拟→标注 mode: simulation）{RESET}")
    for h in hits[:12]:
        print(f"    {h}")
    if len(hits) > 12:
        print(f"    ... 其余 {len(hits) - 12} 处")
    return True


def main() -> int:
    args = sys.argv[1:]

    if "--rebuild" in args:
        print(f"{BOLD}重建基线…{RESET}")
        run([sys.executable, str(ROOT / "scripts/check_import_health.py")])
        save_baseline()
        return 0

    baseline = load_baseline()
    if "--baseline" in args:
        idx = args.index("--baseline")
        if idx + 1 < len(args):
            baseline["min_ok"] = int(args[idx + 1])
            print(f"{WARN}覆盖阈值: min_ok={baseline['min_ok']}{RESET}")

    results = [
        ("导入健康率", check_health(baseline)),
        ("反向依赖", check_wiring(baseline)),
        ("集成验证", check_integration()),
        ("Phase1守护", check_phase1_guard()),
        ("下沉声明", check_sinking_declarations()),
        ("提取模块冒烟", check_extracted_modules()),
        ("配置路由缺口", check_config_routes()),
        ("配置登记一致性", check_config_registry_consistency()),
        ("规则R回退模拟扫描", check_no_fallback_simulation()),
        ("端点文件挂载完整性", check_endpoint_wiring()),
        ("下沉组件pytest回归", check_pytest()),
    ]

    print(f"\n{BOLD}=== CI 汇总 ==={RESET}")
    all_ok = True
    for name, ok in results:
        m = f"{OK}✓{RESET}" if ok else f"{FAIL}✗{RESET}"
        print(f"  {m} {name}")
        if not ok:
            all_ok = False

    if all_ok:
        print(f"\n{OK}{BOLD}CI HEALTH: ALL PASS{RESET}\n")
        return 0
    else:
        print(f"\n{FAIL}{BOLD}CI HEALTH: FAILED{RESET}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
