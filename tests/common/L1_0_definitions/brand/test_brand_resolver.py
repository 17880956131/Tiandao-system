# -*- coding: utf-8 -*-
"""BrandConfig / brand_resolver 单元测试 — P0-B

覆盖:
  - BrandConfig 默认值与从 yaml 加载
  - get_logger_name / get_env_var_name / get_env_var (含旧名回退)
  - C4 系统查询: get_c4_brand_name / get_c4_arch_name / get_c4_brand_path /
                 get_c4_arch_name_by_path / get_c4_system_by_role /
                 get_c4_system_info / list_c4_systems / list_unregistered_c4_systems
  - 单例缓存与 reload_brand_config
  - 便捷函数 get_logger / get_env_var / get_c4_brand_name 等
"""
from __future__ import annotations

import os
import sys
import logging
import tempfile
from pathlib import Path

import pytest
import yaml

# 确保 src 在路径中
SRC = Path(__file__).resolve().parents[4] / "src"
sys.path.insert(0, str(SRC))

from common.L1_0_definitions.brand import brand_resolver as br  # noqa: E402


# ═══════════════════════════════════════════════════════════
#  fixtures
# ═══════════════════════════════════════════════════════════


@pytest.fixture
def fresh_singleton():
    """每个测试前重置 BRAND 单例缓存"""
    br._brand_config_singleton = None
    yield
    br._brand_config_singleton = None


@pytest.fixture
def custom_brand_yaml(tmp_path: Path):
    """创建临时品牌配置文件用于测试加载逻辑"""
    config = {
        "brand": {
            "canonical_name": "TestSystem",
            "display_name": "测试",
            "display_name_en": "Test",
            "logger_prefix": "test",
            "cli_prompt": "test> ",
            "env_prefix": "TEST",
            "config_key": "test",
            "module_path": "systems.test",
        },
        "c4_systems": {
            "TestCore": {
                "brand_display": "测试核",
                "brand_path": "systems.test_core",
                "role": "core",
                "description": "测试核心",
            },
            "TestGuard": {
                "brand_display": "测试卫",
                "brand_path": "systems.test_guard",
                "role": "defense",
                "description": "测试防御",
                "registered": False,
            },
        },
    }
    cfg_path = tmp_path / "brand_config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True)
    return cfg_path


# ═══════════════════════════════════════════════════════════
#  BrandConfig 构造与默认值
# ═══════════════════════════════════════════════════════════


class TestBrandConfigDefaults:
    """BrandConfig 默认值与基础属性"""

    def test_empty_config_uses_defaults(self):
        """空配置字典应使用默认值"""
        cfg = br.BrandConfig({})
        assert cfg.canonical_name == "WholeBrainSystem"
        assert cfg.display_name == "天道"
        assert cfg.display_name_en == "Tiandao"
        assert cfg.logger_prefix == "tiandao"
        assert cfg.env_prefix == "TIANDAO"
        assert cfg.config_key == "tiandao"

    def test_config_overrides_defaults(self, custom_brand_yaml):
        """从配置文件加载应覆盖默认值"""
        with open(custom_brand_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        cfg = br.BrandConfig(data)
        assert cfg.canonical_name == "TestSystem"
        assert cfg.display_name == "测试"
        assert cfg.logger_prefix == "test"
        assert cfg.env_prefix == "TEST"

    def test_repr_contains_canonical_name(self):
        """__repr__ 应包含 canonical_name"""
        cfg = br.BrandConfig({})
        r = repr(cfg)
        assert "WholeBrainSystem" in r
        assert "BrandConfig" in r


# ═══════════════════════════════════════════════════════════
#  logger / env var API
# ═══════════════════════════════════════════════════════════


class TestLoggerAndEnvVar:
    """get_logger_name / get_env_var_name / get_env_var"""

    def test_get_logger_name_no_suffix(self):
        cfg = br.BrandConfig({})
        assert cfg.get_logger_name() == "tiandao"
        assert cfg.get_logger_name("") == "tiandao"

    def test_get_logger_name_with_suffix(self):
        cfg = br.BrandConfig({})
        assert cfg.get_logger_name("brain_soul") == "tiandao.brain_soul"
        # 前导点应被去除
        assert cfg.get_logger_name(".brain_soul") == "tiandao.brain_soul"

    def test_get_env_var_name(self):
        cfg = br.BrandConfig({})
        assert cfg.get_env_var_name("ENV") == "TIANDAO_ENV"
        # 前导下划线应被去除
        assert cfg.get_env_var_name("_ENV") == "TIANDAO_ENV"

    def test_get_legacy_env_var_name_always_tiandao(self):
        """旧名回退固定为 TIANDAO_ 前缀"""
        cfg = br.BrandConfig({"brand": {"env_prefix": "WB"}})
        assert cfg.get_env_var_name("ENV") == "WB_ENV"
        # 但旧名回退仍是 TIANDAO_ENV
        assert cfg.get_legacy_env_var_name("ENV") == "TIANDAO_ENV"

    def test_get_env_var_current_priority(self, monkeypatch):
        """当前品牌变量优先于旧名回退"""
        cfg = br.BrandConfig({})
        monkeypatch.setenv("TIANDAO_ENV", "prod")
        assert cfg.get_env_var("ENV") == "prod"

    def test_get_env_var_legacy_fallback(self, monkeypatch):
        """当前品牌变量未设置时回退到旧名"""
        cfg = br.BrandConfig({"brand": {"env_prefix": "WB"}})
        monkeypatch.delenv("WB_ENV", raising=False)
        monkeypatch.setenv("TIANDAO_ENV", "legacy-prod")
        assert cfg.get_env_var("ENV") == "legacy-prod"

    def test_get_env_var_default_when_unset(self, monkeypatch):
        """两者均未设置时返回 default"""
        cfg = br.BrandConfig({})
        monkeypatch.delenv("TIANDAO_ENV", raising=False)
        assert cfg.get_env_var("ENV", default="dev") == "dev"
        assert cfg.get_env_var("ENV") is None


# ═══════════════════════════════════════════════════════════
#  C4 系统查询
# ═══════════════════════════════════════════════════════════


class TestC4SystemQuery:
    """C4 系统品牌↔中性名双向查询"""

    @pytest.fixture
    def cfg_with_c4(self, custom_brand_yaml):
        """加载带 C4 系统的配置"""
        with open(custom_brand_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return br.BrandConfig(data)

    def test_get_c4_brand_name_found(self, cfg_with_c4):
        # TestCore 应映射到 "测试核"
        name = cfg_with_c4.get_c4_brand_name("TestCore")
        assert name == "测试核"

    def test_get_c4_brand_name_not_found_returns_arch(self, cfg_with_c4):
        # 未注册的 arch_name 返回原值
        assert cfg_with_c4.get_c4_brand_name("UnknownSystem") == "UnknownSystem"

    def test_get_c4_arch_name_reverse(self, cfg_with_c4):
        arch = cfg_with_c4.get_c4_arch_name("测试核")
        assert arch == "TestCore"

    def test_get_c4_arch_name_unknown_returns_brand(self, cfg_with_c4):
        assert cfg_with_c4.get_c4_arch_name("未知品牌") == "未知品牌"

    def test_get_c4_brand_path_found(self, cfg_with_c4):
        path = cfg_with_c4.get_c4_brand_path("TestCore")
        assert path == "systems.test_core"

    def test_get_c4_brand_path_not_found_returns_empty(self, cfg_with_c4):
        assert cfg_with_c4.get_c4_brand_path("UnknownSystem") == ""

    def test_get_c4_arch_name_by_path(self, cfg_with_c4):
        assert cfg_with_c4.get_c4_arch_name_by_path("systems.test_core") == "TestCore"
        assert cfg_with_c4.get_c4_arch_name_by_path("systems.unknown") == "systems.unknown"

    def test_get_c4_system_by_role(self, cfg_with_c4):
        sys_info = cfg_with_c4.get_c4_system_by_role("core")
        assert sys_info is not None
        assert sys_info["arch_name"] == "TestCore"

    def test_get_c4_system_by_role_not_found(self, cfg_with_c4):
        assert cfg_with_c4.get_c4_system_by_role("nonexistent") is None

    def test_get_c4_system_info(self, cfg_with_c4):
        info = cfg_with_c4.get_c4_system_info("TestCore")
        assert info is not None
        assert "brand_display" in info
        assert "brand_path" in info
        assert "role" in info

    def test_list_c4_systems(self, cfg_with_c4):
        systems = cfg_with_c4.list_c4_systems()
        assert isinstance(systems, list)
        assert len(systems) == 2  # TestCore + TestGuard
        # 每项应包含 arch_name
        for s in systems:
            assert "arch_name" in s

    def test_list_unregistered_c4_systems(self, cfg_with_c4):
        """未注册系统应被列出"""
        unreg = cfg_with_c4.list_unregistered_c4_systems()
        # TestGuard 标记为 registered: False
        arch_names = [s["arch_name"] for s in unreg]
        assert "TestGuard" in arch_names
        assert "TestCore" not in arch_names

    def test_empty_config_has_no_c4_systems(self):
        """空配置不应有 C4 系统"""
        cfg = br.BrandConfig({})
        assert cfg.list_c4_systems() == []
        assert cfg.list_unregistered_c4_systems() == []


# ═══════════════════════════════════════════════════════════
#  单例缓存与 reload
# ═══════════════════════════════════════════════════════════


class TestSingletonAndReload:
    """单例缓存 / reload_brand_config / BRAND 代理"""

    def test_singleton_caches(self, fresh_singleton, monkeypatch):
        """_get_or_load_brand_config 应缓存结果"""
        cfg1 = br._get_or_load_brand_config()
        cfg2 = br._get_or_load_brand_config()
        assert cfg1 is cfg2

    def test_reload_returns_new_instance(self, fresh_singleton):
        """reload_brand_config 应返回新实例"""
        cfg1 = br._get_or_load_brand_config()
        cfg2 = br.reload_brand_config()
        assert cfg1 is not cfg2

    def test_brand_singleton_proxy(self, fresh_singleton):
        """BRAND 代理对象应延迟加载"""
        # 访问属性应触发加载
        name = br.BRAND.display_name
        assert isinstance(name, str)
        assert len(name) > 0

    def test_brand_singleton_repr(self, fresh_singleton):
        """BRAND 的 __repr__ 应返回 BrandConfig 的 repr"""
        r = repr(br.BRAND)
        assert "BrandConfig" in r


# ═══════════════════════════════════════════════════════════
#  便捷函数
# ═══════════════════════════════════════════════════════════


class TestConvenienceFunctions:
    """模块级便捷函数 get_logger / get_env_var / get_c4_brand_name 等

    便捷函数内部调用 _get_or_load_brand_config() 加载真实配置文件,
    因此 C4 系统相关测试依赖 configs/common/brand/brand_config.yaml 存在 WholeBrainSystem 条目。
    """

    def test_get_logger_returns_logger_instance(self, fresh_singleton):
        logger = br.get_logger("brain_soul")
        assert isinstance(logger, logging.Logger)
        assert "brain_soul" in logger.name

    def test_get_logger_empty_name(self, fresh_singleton):
        logger = br.get_logger("")
        assert isinstance(logger, logging.Logger)

    def test_get_env_var_convenience(self, fresh_singleton, monkeypatch):
        monkeypatch.setenv("TIANDAO_TEST_VAR", "value123")
        assert br.get_env_var("TEST_VAR") == "value123"

    def test_get_c4_brand_name_convenience(self, fresh_singleton):
        # 便捷函数从真实 brand_config.yaml 加载,WholeBrainSystem → 天道
        assert br.get_c4_brand_name("WholeBrainSystem") == "天道"

    def test_get_c4_arch_name_convenience(self, fresh_singleton):
        assert br.get_c4_arch_name("天道") == "WholeBrainSystem"

    def test_get_c4_brand_path_convenience(self, fresh_singleton):
        assert br.get_c4_brand_path("WholeBrainSystem") == "systems.whole_brain_system"

    def test_get_c4_system_by_role_convenience(self, fresh_singleton):
        info = br.get_c4_system_by_role("core")
        assert info is not None

    def test_list_c4_systems_convenience(self, fresh_singleton):
        systems = br.list_c4_systems()
        assert isinstance(systems, list)
        assert len(systems) > 0


# ═══════════════════════════════════════════════════════════
#  路径查找
# ═══════════════════════════════════════════════════════════


class TestFindBrandConfigPath:
    """_find_brand_config_path 环境变量优先级"""

    def test_env_var_priority(self, monkeypatch, tmp_path: Path):
        """BRAND_CONFIG_PATH 环境变量应优先"""
        custom = tmp_path / "custom_brand.yaml"
        custom.write_text("brand:\n  display_name: custom\n", encoding="utf-8")
        monkeypatch.setenv("BRAND_CONFIG_PATH", str(custom))
        path = br._find_brand_config_path()
        assert path == str(custom)
