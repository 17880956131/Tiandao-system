"""
冒烟测试套件 — 快速验证系统核心健康度

覆盖维度:
  1. YAML 配置文件语法正确性（全量）
  2. 配置联动一致性（权重↔模型↔模块）
  3. 核心模块导入（whole_brain / common 等）
  4. 全脑模型实例化（DynamicBrainAssembler）

设计目标: < 10 秒跑完，CI 门禁级别
"""
from __future__ import annotations

import os
import sys
import glob
import yaml
import pytest
from pathlib import Path

ROOT = Path(__file__).parent.parent
CONFIG_DIR = ROOT / "configs"
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(SRC_DIR))


import logging
_logger = logging.getLogger(__name__)
def _config_path(name: str) -> Path:
    """P327: 优先走配置路由；路由未注册时回退 configs 根目录。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(Path(name).stem, required=False)
        if routed:
            return Path(routed)
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return CONFIG_DIR / name


# ============================================================
# 1. YAML 配置语法校验
# ============================================================

def _collect_yaml_files():
    files = []
    for pat in ("**/*.yaml", "**/*.yml"):
        files.extend(glob.glob(str(CONFIG_DIR / pat), recursive=True))
    # configs/rime/ 为 Rime 输入法词库（*.dict.yaml 是 Rime 自定义格式，非标准 YAML），排除
    return sorted(f for f in files if not str(Path(f)).replace("\\", "/").startswith(str(CONFIG_DIR).replace("\\", "/") + "/rime/"))


YAML_FILES = _collect_yaml_files()


@pytest.mark.parametrize("yaml_path", YAML_FILES)
def test_yaml_syntax(yaml_path):
    """每个 YAML 配置文件必须能被正确解析"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, (dict, list, type(None)))


def test_yaml_count_sanity():
    """YAML 配置文件数量应在合理范围内（防止配置目录结构巨变）"""
    # 上限随 P595-P604 配置分片化增长调整（module_registry 99 分片 + wiring 192 + assembly 等，当前 641）
    assert 50 < len(YAML_FILES) < 2000, f"YAML 文件数异常: {len(YAML_FILES)}"


# ============================================================
# 2. 配置联动一致性
# ============================================================

def test_config_linkage():
    """配置联动验证必须通过（0 错误）"""
    sys.path.insert(0, str(ROOT / "scripts"))
    from config_linkage_check import ConfigCoherenceValidator

    validator = ConfigCoherenceValidator(str(CONFIG_DIR))
    result = validator.run_all_checks()

    assert len(result["errors"]) == 0, (
        f"配置联动验证失败 ({len(result['errors'])} 错误):\n"
        + "\n".join(f"  - {e}" for e in result["errors"])
    )


# ============================================================
# 3. 核心模块导入
# ============================================================

def test_import_whole_brain():
    """whole_brain 核心模块必须可导入"""
    from whole_brain import (
        DynamicBrainAssembler,
        BrainSoul,
        CognitiveMatrixCore,
    )
    assert DynamicBrainAssembler is not None
    assert BrainSoul is not None
    assert CognitiveMatrixCore is not None


def test_import_common_layers():
    """common 各层级关键模块必须可导入"""
    from common.L2_0_tools.connectors import (
        encode_instances,
        fuse_mean,
        invoke_component,
    )
    from common.L4_0_engines.cognitive.consciousness.variants.metabolism import (
        MetabolismCoupler,
    )
    assert encode_instances is not None
    assert MetabolismCoupler is not None


# ============================================================
# 4. 全脑模型实例化烟雾测试
# ============================================================

def test_dynamic_brain_assembler_init():
    """DynamicBrainAssembler 必须能成功实例化"""
    from whole_brain.assembler.dynamic import DynamicBrainAssembler
    import time

    t0 = time.time()
    brain = DynamicBrainAssembler()
    elapsed = time.time() - t0

    assert brain is not None
    assert hasattr(brain, "_config")
    assert isinstance(brain._config, dict)
    # 装配耗时基线（P1043 批次七，隔离态 CPU、TIANDAO_NO_GPU/NPU=1）：
    # 修复 register() 每组件重复解析 component_registry.yaml 的冗余后，首装 11.88s
    # （修复前 plain 墙钟 203.31s；cProfile 422.52s 含 profiler 畸变）。120s 保留为
    # 超时保护阈值（约 10× 余量），不再是按 ~80s 低配估计的宽松口径。
    assert elapsed < 120.0, f"初始化耗时过长: {elapsed:.1f}s"


def test_brain_config_sections():
    """脑装配器配置必须包含核心节"""
    from whole_brain.assembler.dynamic import DynamicBrainAssembler

    brain = DynamicBrainAssembler()
    ba_config = brain._config.get("brain_assembler", {})

    required_keys = {
        "dyn_act",
        "auto_mode",
        "metabolism",
        "qualia",
        "awakening",
    }
    missing = required_keys - set(ba_config.keys())
    assert not missing, f"缺少关键配置节: {missing}"


# ============================================================
# 5. 项目结构完整性
# ============================================================

def test_project_structure():
    """核心目录结构必须存在"""
    required_dirs = [
        "src/whole_brain",
        "src/common",
        "configs",
        "tests",
        "scripts",
        "data",
    ]
    for d in required_dirs:
        assert (ROOT / d).is_dir(), f"缺少核心目录: {d}"


def test_key_config_files():
    """关键配置文件必须存在"""
    key_files = [
        "weight_registry.yaml",
        "model_registry.yaml",
        "brain_assembler.yaml",
        "system.yaml",
    ]
    for f in key_files:
        assert _config_path(f).is_file(), f"缺少关键配置: {f}"
    # P17 模块注册表切片：module_registry.yaml 已切为 configs/model/module_registry/ 目录
    # （单文件归档于 _archive/20260804_module_registry.yaml，L8 回退锚点）
    assert (CONFIG_DIR / "model" / "module_registry").is_dir(), "缺少关键配置目录: module_registry/"


# ============================================================
# 6. 权重注册表完整性
# ============================================================

def test_weight_registry_structure():
    """权重注册表结构与当前运行时口径对齐。

    口径依据：WeightRegistry.load()（weight_registry.py:88-111）只消费 models / data /
    components 三段；cross_refs 仅 checkpoint_loading_mixin advisory 读取且外层 except
    全吞，缺失不报错。旧断言要求 weights/components/cross_refs/model_registry 段属
    c4671804 前旧 schema；96f639c3 重写为 generational_stack models schema 后已不适用。
    """
    import yaml
    with open(_config_path("weight_registry.yaml"), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert isinstance(data, dict), "weight_registry.yaml 必须是字典结构"
    assert isinstance(data.get("models"), dict), "models 主段必须存在且为字典"
    for optional in ("data", "components", "cross_refs"):
        if optional in data:
            assert isinstance(data[optional], dict), f"{optional} 段若存在必须为字典"


def test_model_registry_weight_keys():
    """模型注册表条目结构一致性：带 weight_registry_key 的条目须带独立 path 回退。

    口径依据：resolve_model()（weight_registry.py:133-136）缺 WR 键时 warning 后回退
    preferred / MR 自身 path；config_linkage_check.py:96-100 将"模型未在 WR 登记"记为
    info（advisory），非 error。WR.models 当前为世代提交管理记录，不承载全部历史权重键；
    未解析键不在冒烟门硬失败，遗留缺口登记 P1043 待另批对账。
    """
    import yaml
    import logging

    with open(_config_path("model_registry.yaml"), "r", encoding="utf-8") as f:
        model_reg = yaml.safe_load(f)
    with open(_config_path("weight_registry.yaml"), "r", encoding="utf-8") as f:
        weight_reg = yaml.safe_load(f)

    wr_keys = set(weight_reg.get("models", {}).keys())
    comps = weight_reg.get("components", {})
    if isinstance(comps, dict):
        wr_keys |= set(comps.keys())

    models = model_reg.get("models", model_reg)
    assert isinstance(models, dict)

    unresolved = []
    for model_id, model_info in models.items():
        if not isinstance(model_info, dict):
            continue
        w_key = model_info.get("weight_registry_key")
        if not w_key:
            continue
        assert isinstance(w_key, str) and w_key.strip(), (
            f"模型 {model_id} 的 weight_registry_key 必须为非空字符串"
        )
        assert model_info.get("path"), (
            f"模型 {model_id} 带 weight_registry_key='{w_key}' 但缺独立 path 回退字段"
        )
        if w_key not in wr_keys:
            unresolved.append((model_id, w_key))

    # advisory：WR 未登记键不转硬失败（与 linkage 门 info 口径一致），仅记录备查
    if unresolved:
        logging.getLogger(__name__).info(
            "weight_registry 未登记键（advisory，%d）: %s",
            len(unresolved), unresolved)


# ============================================================
# 7. 导入健康度抽样检查
# ============================================================

def test_core_registry_import():
    """中央注册表必须可导入且能获取实例"""
    from common.L3_0_base.base.registry.central_registry import CentralRegistry
    assert hasattr(CentralRegistry, "_instance") or hasattr(CentralRegistry, "get_instance")
    if hasattr(CentralRegistry, "get_instance"):
        reg = CentralRegistry.get_instance()
    else:
        reg = CentralRegistry._instance
    assert reg is not None
    assert hasattr(reg, "get_model_class") or hasattr(reg, "register_model")
