from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase
import os
import socket
import threading
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

logger = logging.getLogger(__name__)


class PathManager(ToolBase):
    _instance = None
    _lock = threading.Lock()
    _config: Dict[str, str] = {}
    _loaded = False
    
    # 路径注册表映射（与 path_registry.yaml 同步）
    _PATH_REGISTRY = {
        "src_root": {"path": "src", "description": "源代码根目录"},
        "data_root": {"path": "data", "description": "数据文件根目录"},
        "config_root": {"path": "configs", "description": "配置文件目录"},
        "docs_root": {"path": "docs", "description": "文档目录"},
        "logs_root": {"path": "logs", "description": "日志目录"},
        "scripts_root": {"path": "scripts", "description": "工具脚本目录"},
        "tests_root": {"path": "tests", "description": "测试代码目录"},
        "backups_root": {"path": "backups", "description": "备份目录"},
        "services_root": {"path": "services", "description": "第三方服务集成"},
        "examples_root": {"path": "examples", "description": "示例代码"},
        "deployments_root": {"path": "deployments", "description": "部署相关"},
        "tmp_root": {"path": "tmp", "description": "临时文件"},
        "bin_root": {"path": "bin", "description": "编译产物"},
        "requirements_root": {"path": "requirements", "description": "pip依赖配置"},
    }

    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path: Optional[str] = None):
        if self._loaded:
            return
        self._loaded = True
        self._resolve(config_path)

    def _resolve(self, config_path: Optional[str] = None) -> None:
        # 基础路径配置
        defaults = {
            "weight_root": str(self._get_project_root_default() / "data" / "weights"),
            "dataset_root": str(self._get_project_root_default() / "data" / "datasets"),
            "temp_root": str(self._get_project_root_default() / "tmp"),
            "checkpoint_root": str(self._get_project_root_default() / "data" / "checkpoints"),
            "logs_root": str(self._get_project_root_default() / "logs"),
        }
        
        # 加载路径注册表
        self._load_path_registry()

        if config_path is None:
            config_path = str(self.get_configs_dir() / "data_paths.yaml")

        yaml_data: Dict[str, Any] = {}
        try:
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    yaml_data = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("cannot load %s, using defaults: %s", config_path, str(e)[:60])

        default_cfg = yaml_data.get("default", {})
        machine = self._get_machine_name()
        overrides = yaml_data.get("machine_overrides", {}).get(machine, {})

        for key, fallback in defaults.items():
            value = os.environ.get(key.upper())
            if value is None:
                value = overrides.get(key)
            if value is None:
                value = default_cfg.get(key, fallback)
            self._config[key] = os.path.expandvars(str(value))

        for key in self._config:
            target = Path(self._config[key])
            try:
                if target.suffix:
                    # 注册表中的文件条目（*.db/*.json/*.yaml）只创建父目录，不能把文件路径建成目录
                    target.parent.mkdir(parents=True, exist_ok=True)
                else:
                    target.mkdir(parents=True, exist_ok=True)
                self._config[key] = str(target.resolve())
            except (PermissionError, OSError) as e:
                logger.warning("无法创建目录 %s: %s", target, e)
                self._config[key] = str(target)

        logger.info("PathManager[%s]: %s", machine, {k: self._config[k] for k in defaults})

    def _get_project_root_default(self) -> Path:
        """获取项目根目录（结构校验优先；失败时按本文件嵌套层级上溯到项目根）"""
        try:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            return Path(PROJECT_ROOT)
        except ImportError:
            return Path(__file__).resolve().parents[4]

    def _load_path_registry(self) -> None:
        """从 path_registry.yaml 加载路径配置"""
        registry_path = self._get_project_root_default() / "configs" / "path_registry.yaml"  # P327 降级用当前路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("path_registry", required=False)
            if _routed and Path(_routed).exists():
                registry_path = Path(_routed)
        except Exception as e:
            logger.debug("_load_path_registry 操作失败: %s", e)
        if registry_path.exists():
            try:
                with open(registry_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                    paths = data.get("paths", {})
                    for key, info in paths.items():
                        if "path" in info:
                            abs_path = self._get_project_root_default() / info["path"]
                            self._config[key] = str(abs_path)
            except Exception as e:
                logger.warning("无法加载 path_registry.yaml: %s", str(e)[:60])

    @classmethod
    def _get_machine_name(cls) -> str:
        return socket.gethostname()

    @classmethod
    def reload(cls, config_path: Optional[str] = None) -> "PathManager":
        cls._instance = None
        cls._loaded = False
        cls._config = {}
        return cls(config_path)

    # ============ 统一路径获取接口 ============
    
    def get(self, key: str, default: Optional[str] = None) -> Path:
        """统一路径获取接口"""
        value = self._config.get(key)
        if value is None:
            if default is not None:
                return Path(default)
            raise KeyError(f"路径键 '{key}' 不存在于配置中")
        return Path(value)

    def get_or_create(self, key: str) -> Path:
        """获取路径并确保目录存在"""
        path = self.get(key)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ============ 项目根目录 ============

    def get_project_root(self) -> Path:
        try:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            return Path(PROJECT_ROOT)
        except ImportError:
            return self._get_project_root_default()

    # ============ 标准目录（与 path_registry.yaml 同步） ============

    def get_src_dir(self) -> Path:
        return self.get("src_root", str(self.get_project_root() / "src"))

    def get_data_dir(self) -> Path:
        return self.get("data_root", str(self.get_project_root() / "data"))

    def get_configs_dir(self) -> Path:
        return self.get("config_root", str(self.get_project_root() / "configs"))

    def get_docs_dir(self) -> Path:
        return self.get("docs_root", str(self.get_project_root() / "docs"))

    def get_logs_dir(self) -> Path:
        return self.get("logs_root", str(self.get_project_root() / "logs"))

    def get_scripts_dir(self) -> Path:
        return self.get("scripts_root", str(self.get_project_root() / "scripts"))

    def get_tests_dir(self) -> Path:
        return self.get("tests_root", str(self.get_project_root() / "tests"))

    def get_backups_dir(self) -> Path:
        return self.get("backups_root", str(self.get_project_root() / "backups"))

    def get_services_dir(self) -> Path:
        return self.get("services_root", str(self.get_project_root() / "services"))

    def get_examples_dir(self) -> Path:
        return self.get("examples_root", str(self.get_project_root() / "examples"))

    def get_deployments_dir(self) -> Path:
        return self.get("deployments_root", str(self.get_project_root() / "deployments"))

    def get_tmp_dir(self) -> Path:
        return self.get("tmp_root", str(self.get_project_root() / "tmp"))

    def get_bin_dir(self) -> Path:
        return self.get("bin_root", str(self.get_project_root() / "bin"))

    def get_requirements_dir(self) -> Path:
        return self.get("requirements_root", str(self.get_project_root() / "requirements"))

    # ============ 数据/权重相关路径 ============

    def get_weight_root(self) -> Path:
        return Path(self._config.get("weight_root", str(self.get_data_dir() / "weights")))

    def get_weight_current_dir(self) -> Path:
        p = self.get_weight_root() / "current"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_weights_dir(self) -> Path:
        return self.get_weight_root()

    def get_weight_path(self, filename: str) -> Path:
        p = self.get_weights_dir() / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def get_params_dir(self) -> Path:
        return Path(self._config.get("params_root", str(self.get_project_root() / "params")))

    def get_params_path(self, filename: str) -> Path:
        p = self.get_params_dir() / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def get_dataset_root(self) -> Path:
        return Path(self._config.get("dataset_root", str(self.get_data_dir() / "datasets")))

    def get_dataset_path(self, relative: str = "") -> Path:
        p = self.get_dataset_root()
        if relative:
            p = p / relative
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_temp_root(self) -> Path:
        return Path(self._config.get("temp_root", str(self.get_tmp_dir())))

    def get_temp_path(self, filename: str = "") -> Path:
        p = self.get_temp_root()
        if filename:
            p = p / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def get_checkpoint_root(self) -> Path:
        return Path(self._config.get("checkpoint_root", str(self.get_data_dir() / "checkpoints")))

    def get_checkpoint_path(self, name: str = "") -> Path:
        p = self.get_checkpoint_root()
        if name:
            p = p / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_logs_path(self, filename: str = "") -> Path:
        p = self.get_logs_dir()
        if filename:
            p = p / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # ============ 配置验证 ============

    def validate_paths(self) -> Dict[str, Dict[str, Any]]:
        """验证所有路径的存在性和权限"""
        results = {}
        for key, info in self._PATH_REGISTRY.items():
            try:
                path = self.get(key)
                exists = path.exists()
                is_dir = path.is_dir()
                readable = os.access(str(path), os.R_OK) if exists else False
                writable = os.access(str(path), os.W_OK) if exists else False
                
                results[key] = {
                    "path": str(path),
                    "description": info["description"],
                    "exists": exists,
                    "is_dir": is_dir,
                    "readable": readable,
                    "writable": writable,
                    "status": "OK" if exists and readable else "WARNING"
                }
            except Exception as e:
                results[key] = {
                    "path": str(self._config.get(key, "N/A")),
                    "description": info["description"],
                    "exists": False,
                    "is_dir": False,
                    "readable": False,
                    "writable": False,
                    "status": "ERROR",
                    "error": str(e)[:60]
                }
        
        # 检查数据相关路径
        data_paths = ["weight_root", "dataset_root", "checkpoint_root"]
        for key in data_paths:
            try:
                path = Path(self._config.get(key, ""))
                results[key] = {
                    "path": str(path),
                    "description": key.replace("_root", "").replace("_", " "),
                    "exists": path.exists(),
                    "is_dir": path.is_dir(),
                    "readable": os.access(str(path), os.R_OK) if path.exists() else False,
                    "writable": os.access(str(path), os.W_OK) if path.exists() else False,
                    "status": "OK" if path.exists() else "WARNING"
                }
            except Exception as e:
                results[key] = {"status": "ERROR", "error": str(e)[:60]}
        
        return results

    def get_validation_report(self) -> Dict[str, Any]:
        """获取完整的路径验证报告"""
        validation = self.validate_paths()
        summary = {
            "total": len(validation),
            "ok": sum(1 for v in validation.values() if v["status"] == "OK"),
            "warning": sum(1 for v in validation.values() if v["status"] == "WARNING"),
            "error": sum(1 for v in validation.values() if v["status"] == "ERROR")
        }
        return {"summary": summary, "details": validation}

    def check_path_consistency(self) -> List[Tuple[str, str, str]]:
        """检查路径一致性问题"""
        issues = []
        
        # 检查硬编码路径变体
        forbidden_variants = [
            ("configs/", "configs/"),
            ("configs/", "configs/"),
            ("cfg/", "configs/"),
            ("settings/", "configs/"),
            ("datas/", "data/"),
            ("dataset/", "data/datasets/"),
            ("doc/", "docs/"),
            ("documentation/", "docs/"),
            ("logs/", "logs/"),
            ("backups/", "backups/"),
            ("script/", "scripts/"),
            ("tools/", "scripts/"),
            ("test/", "tests/"),
            ("testing/", "tests/"),
        ]
        
        for wrong, correct in forbidden_variants:
            if wrong in str(self.get_project_root()):
                issues.append(("PATH_VARIANT", f"使用了不推荐的路径名 '{wrong}'", f"建议使用 '{correct}'"))
        
        return issues

    # ============ 多路径协同视图 ============

    def get_coordination_summary(self) -> Dict[str, Dict[str, str]]:
        return {
            "machine": self._get_machine_name(),
            "code": {"root": str(self.get_src_dir()), "sync": "cloud_git", "mobile": "yes"},
            "config": {"root": str(self.get_configs_dir()), "sync": "cloud_git", "mobile": "yes"},
            "weights": {"root": str(self.get_weight_root()), "sync": "manual_checkpoint", "mobile": "no"},
            "datasets": {"root": str(self.get_dataset_root()), "sync": "none_on_demand", "mobile": "no"},
            "checkpoints": {"root": str(self.get_checkpoint_root()), "sync": "object_storage", "mobile": "no"},
            "logs": {"root": str(self.get_logs_dir()), "sync": "cloud", "mobile": "yes"},
            "temp": {"root": str(self.get_temp_root()), "sync": "none", "mobile": "no"},
        }

    # ============ 配置导出 ============

    def get_all_paths(self) -> Dict[str, str]:
        return dict(self._config)

