import yaml
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
try:
    from common.L2_0_tools.config.config_router import get_config_path as _get_cfg
except Exception:
    _get_cfg = None


import logging
_logger = logging.getLogger(__name__)
def _cfg_path(name, fallback):
    """[P327/P2'] 配置驱动：优先路由查询，失败降级现路径（L8）"""
    if _get_cfg is not None:
        try:
            _routed = _get_cfg(name, required=False)
            if _routed and os.path.exists(_routed):
                return _routed
        except Exception as e:
            _logger.debug("_cfg_path 操作失败: %s", e)
    return fallback

# 定义分组规则
GROUP_RULES = [
    ("attention", ["attention"]),
    ("fusion / matrix", ["fusion", "matrix"]),
    ("encoding / sensory", ["encode", "sensory", "vision", "audio"]),
    ("normalization / norm", ["norm"]),
    ("feed_forward / ffn / mlp", ["ffn", "feedforward", "mlp"]),
    ("scheduling / scheduler", ["schedule"]),
    ("dit", ["dit"]),
    ("distributed", ["distributed"]),
    ("memory / storage / cache", ["memory", "cache", "kg"]),
    ("inference / solver", ["inference", "solver"]),
    ("cognitive / reasoning", ["cognitive", "reasoning"]),
    ("execution", ["execution"]),
]

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def extract_components(data):
    components = []
    # 顶层 class_path (如 matrix_core, brain_fluid_orchestrator, corpus_callosum)
    for key, value in data.items():
        if isinstance(value, dict) and "class_path" in value:
            components.append({
                "name": key,
                "class_path": value["class_path"],
                "source": "top-level"
            })
        # components 列表
        if isinstance(value, dict) and "components" in value and isinstance(value["components"], list):
            for comp in value["components"]:
                if isinstance(comp, dict) and "class_path" in comp:
                    components.append({
                        "name": comp.get("name", "UNKNOWN"),
                        "class_path": comp["class_path"],
                        "source": key
                    })
    return components

def classify(class_path):
    cp_lower = class_path.lower()
    matched = []
    for group_name, keywords in GROUP_RULES:
        for kw in keywords:
            if kw in cp_lower:
                matched.append(group_name)
                break
    if not matched:
        return ["其他"]
    return matched

def main():
    yaml_path = _cfg_path("cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml")
    data = load_yaml(yaml_path)
    components = extract_components(data)

    groups = {name: [] for name, _ in GROUP_RULES}
    groups["其他"] = []

    for comp in components:
        groups_list = classify(comp["class_path"])
        for g in groups_list:
            groups[g].append(comp["name"])

    # 去重并保持顺序
    for g in groups:
        seen = set()
        unique = []
        for name in groups[g]:
            if name not in seen:
                seen.add(name)
                unique.append(name)
        groups[g] = unique

    # 输出
    total = len(components)
    print(f"共提取到 {total} 个组件（含顶层单组件和列表内组件）\n")
    print("=" * 60)
    for group_name, _ in GROUP_RULES + [("其他", [])]:
        names = groups[group_name]
        print(f"\n【{group_name}】 — {len(names)} 个组件")
        if names:
            for n in names:
                print(f"  - {n}")
        else:
            print("  (无)")

if __name__ == "__main__":
    main()
