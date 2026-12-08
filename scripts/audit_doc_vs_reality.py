#!/usr/bin/env python3
"""文档声明 vs 代码实际 全面对比审计

对比维度：
1. 配置文件声明的组件 → 代码文件是否存在
2. 文档声明的脑区/组件数 → 配置文件实际数
3. 架构分层（L1-L6）→ 实际目录结构
4. 配置中的 class_path → 能否成功导入

用法:
    python scripts/audit_doc_vs_reality.py
"""

import sys
import yaml
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIG_PATH = PROJECT_ROOT / "configs" / "model" / "cognitive" / "cognitive_matrix_assembly.yaml"


import logging
_logger = logging.getLogger(__name__)
def resolve_config_path() -> Path:
    """[P327/P2'] 配置驱动：优先路由查询，失败降级现路径（L8）"""
    try:
        if str(SRC_ROOT) not in sys.path:
            sys.path.insert(0, str(SRC_ROOT))
        from common.L2_0_tools.config.config_router import get_config_path
        _routed = get_config_path("cognitive_matrix_assembly", required=False)
        if _routed and Path(_routed).exists():
            return Path(_routed)
    except Exception as e:
        _logger.debug("resolve_config_path 操作失败: %s", e)
    return CONFIG_PATH

META_KEYS = {
    "version", "description",
    "dynamic_activation",
    "task_modes",
    "information_flow",
    "consciousness_space",
    "state_management",
}


def load_config():
    with open(resolve_config_path(), encoding="utf-8") as f:
        return yaml.safe_load(f)


def dot_path_to_filepath(dot_path: str) -> Path:
    """将 Python 点路径转为 src/common/ 下的文件路径"""
    parts = dot_path.split(".")
    if parts[0] == "common":
        parts = parts[1:]
    return SRC_ROOT / "common" / "/".join(parts[:-1]) / (parts[-1] + ".py")


def collect_all_components(config: dict) -> list[dict]:
    """从配置中收集所有组件（含 matrix_core 自身和 brain_fluid 自身）"""
    comps = []
    for region_name, region_data in config.items():
        if region_name in META_KEYS:
            continue
        if not isinstance(region_data, dict):
            continue

        # 自身为组件的脑区（matrix_core, brain_fluid_orchestrator, corpus_callosum）
        if "class_path" in region_data and "components" not in region_data:
            comps.append({
                "region": region_name,
                "name": region_name,
                "class_path": region_data.get("class_path", ""),
                "class_name": region_data.get("class_name", ""),
                "is_region_self": True,
            })

        # components 列表
        for c in region_data.get("components", []):
            comps.append({
                "region": region_name,
                "name": c.get("name", ""),
                "class_path": c.get("class_path", ""),
                "class_name": c.get("class_name", ""),
                "is_region_self": False,
            })
    return comps


def check_file_existence(comps: list[dict]) -> list[dict]:
    """检查每个组件的 class_path 对应文件是否存在"""
    results = []
    for c in comps:
        fp = dot_path_to_filepath(c["class_path"])
        exists = fp.exists()
        results.append({**c, "file_path": str(fp.relative_to(PROJECT_ROOT)), "file_exists": exists})
    return results


def try_import(comps: list[dict]) -> list[dict]:
    """尝试导入每个组件类"""
    sys.path.insert(0, str(SRC_ROOT))
    results = []
    for c in comps:
        importable = False
        error = ""
        file_exists = c.get("file_exists", False)
        try:
            mod = importlib.import_module(c["class_path"])
            if hasattr(mod, c["class_name"]):
                importable = True
            else:
                error = f"类 {c['class_name']} 不存在于模块中"
        except Exception as e:
            error = str(e)[:120]
        results.append({**c, "importable": importable, "import_error": error, "file_exists": file_exists})
    return results


def region_summary(config: dict) -> dict:
    """按脑区统计组件数"""
    regions = {}
    for region_name, region_data in config.items():
        if region_name in META_KEYS:
            continue
        if not isinstance(region_data, dict):
            continue
        count = 0
        if "class_path" in region_data and "components" not in region_data:
            count = 1
        if region_name == "corpus_callosum":
            count = 0
        comps = region_data.get("components", [])
        if isinstance(comps, list):
            count += len(comps)
        regions[region_name] = count
    return regions


def audit_layer_structure() -> dict:
    """审计 L1-L6 分层与实际目录"""
    common = SRC_ROOT / "common"
    layers = sorted([p.name for p in common.iterdir() if p.is_dir() and p.name.startswith("L")])
    layer_sizes = {}
    for layer in layers:
        layer_path = common / layer
        n_files = sum(1 for _ in layer_path.rglob("*.py"))
        n_dirs = sum(1 for _ in layer_path.iterdir() if _.is_dir())
        layer_sizes[layer] = {"py_files": n_files, "subdirs": n_dirs}
    return {"layers": layers, "layer_sizes": layer_sizes}


def main():
    config = load_config()
    comps = collect_all_components(config)

    print("=" * 70)
    print("文档声明 vs 代码实际 — 全面对比审计")
    print("=" * 70)

    # ── 1. 总体统计 ──
    print(f"\n【一、总体统计】")
    print(f"  配置声明组件总数: {len(comps)}")

    file_check = check_file_existence(comps)
    exist_count = sum(1 for c in file_check if c["file_exists"])
    print(f"  文件实际存在: {exist_count} / {len(comps)}  ({exist_count/len(comps)*100:.1f}%)")

    import_check = try_import(comps)
    imp_count = sum(1 for c in import_check if c["importable"])
    print(f"  可成功导入:   {imp_count} / {len(comps)}  ({imp_count/len(comps)*100:.1f}%)")

    # ── 2. 按脑区分布 ──
    regions = region_summary(config)
    total = sum(regions.values())
    print(f"\n【二、脑区组件分布（配置文件实际: {total} 个，共 {len(regions)} 脑区）】")
    print(f"  {'脑区名':30s} {'组件数':>6s}  文件存在率")
    print(f"  {'-'*30} {'-'*6}  {'-'*10}")
    for rname, rcount in regions.items():
        region_comps = [c for c in file_check if c["region"] == rname]
        if region_comps and rcount > 0:
            exist = sum(1 for c in region_comps if c["file_exists"])
            rate = f"{exist}/{rcount} ({exist/rcount*100:.0f}%)"
        elif rcount == 0:
            rate = "(纤维束/不计入)"
        else:
            rate = "-"
        print(f"  {rname:30s} {rcount:6d}  {rate}")

    # ── 3. 文件缺失清单 ──
    missing = [c for c in file_check if not c["file_exists"]]
    if missing:
        print(f"\n【三、文件缺失清单（{len(missing)} 个）】")
        print(f"  {'脑区':25s} {'组件名':30s} {'预期路径'}")
        print(f"  {'-'*25} {'-'*30} {'-'*40}")
        for c in missing:
            print(f"  {c['region']:25s} {c['name']:30s} {c['file_path']}")

    # ── 4. 导入失败清单 ──
    import_fail = [c for c in import_check if not c["importable"] and c["file_exists"]]
    if import_fail:
        print(f"\n【四、文件存在但导入失败（{len(import_fail)} 个）】")
        print(f"  {'组件名':30s} {'错误'}")
        print(f"  {'-'*30} {'-'*50}")
        for c in import_fail:
            print(f"  {c['name']:30s} {c['import_error']}")

    # ── 5. 分层结构审计 ──
    layer_info = audit_layer_structure()
    print(f"\n【五、架构分层审计】")
    print(f"  实际分层目录数: {len(layer_info['layers'])}")
    for layer in layer_info["layers"]:
        info = layer_info["layer_sizes"][layer]
        print(f"    {layer:20s} — {info['subdirs']:2d} 个子目录, {info['py_files']:3d} 个 .py 文件")

    # ── 6. 组件分层分布 ──
    print(f"\n【六、组件按层级分布（来自 class_path）】")
    layer_dist = {}
    for c in comps:
        parts = c["class_path"].split(".")
        layer = parts[1] if len(parts) > 1 and parts[0] == "common" else "unknown"
        layer_dist[layer] = layer_dist.get(layer, 0) + 1
    for layer in sorted(layer_dist.keys()):
        print(f"  {layer:20s} : {layer_dist[layer]:3d} 个组件")

    # ── 7. 可疑/异常项 ──
    print(f"\n【七、可疑异常项】")
    anomalies = []

    # 配置中 enabled=false 的
    disabled = [c for c in comps if c.get("enabled") is False]
    if disabled:
        print(f"  ⚠️  配置中 enabled=false 的组件: {len(disabled)} 个")
        for c in disabled:
            print(f"     - [{c['region']}] {c['name']}")
    else:
        print(f"  ✅ 无 enabled=false 的组件")

    # class_path 为空的
    no_path = [c for c in comps if not c["class_path"]]
    if no_path:
        print(f"  ⚠️  class_path 为空的组件: {len(no_path)} 个")
        for c in no_path:
            print(f"     - [{c['region']}] {c['name']}")

    # 同名类名（可能冲突）
    name_counts = {}
    for c in comps:
        cn = c["class_name"]
        name_counts[cn] = name_counts.get(cn, 0) + 1
    duplicates = {k: v for k, v in name_counts.items() if v > 1}
    if duplicates:
        print(f"  ⚠️  class_name 重复（可能指向同一类）: {len(duplicates)} 个")
        for cn, cnt in duplicates.items():
            comps_with = [f"[{c['region']}]{c['name']}" for c in comps if c["class_name"] == cn]
            print(f"     - {cn}: {cnt} 次 → {', '.join(comps_with)}")

    # 示例/测试类
    example_classes = [c for c in comps if "example" in c["name"].lower() or "demo" in c["name"].lower() or "decorated" in c["name"].lower()]
    if example_classes:
        print(f"  ⚠️  疑似示例/测试类混入正式配置: {len(example_classes)} 个")
        for c in example_classes:
            print(f"     - [{c['region']}] {c['name']} ({c['class_name']})")

    # ── 总结 ──
    print(f"\n{'='*70}")
    print(f"  总结:")
    print(f"    配置声明组件: {len(comps)}")
    print(f"    文件存在:     {exist_count} / {len(comps)} ({exist_count/len(comps)*100:.1f}%)")
    print(f"    可导入:       {imp_count} / {len(comps)} ({imp_count/len(comps)*100:.1f}%)")
    print(f"    文件缺失:     {len(missing)} 个")
    print(f"    导入失败:     {len(import_fail)} 个（文件存在但类导入异常）")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
