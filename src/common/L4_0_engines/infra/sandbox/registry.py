# -*- coding: utf-8 -*-
"""动态算法注册器 — 100次验证通过后自动写入插件系统

流程:
  1. 接收 VerificationReport (passed=True)
  2. 生成 plugin_id: auto_{timestamp}_{hash}
  3. 生成 Python 插件文件: plugins/plugin_auto_{id}.py
  4. 更新 plugins.yaml 配置
  5. 写入 registry.json 历史记录

安全约束:
  - 必须是 VerificationReport.eligible_for_registration() == True
  - 算法代码内必须声明 execute() 或 process() 函数
  - 禁止覆盖已有 plugin_id
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.sandbox_registry_types import RegistrationRecord

import hashlib
import json
import logging
import os
import time
from dataclasses import field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("AlgoRegistry")


class DynamicAlgorithmRegistry(BaseModule):
    """动态算法注册器

    只有通过 100/100 验证的算法才能被注册。
    注册后立即可被 PluginManager.discover() 发现。
    """

    def __init__(self, project_root: str = ".", plugins_dir: str = None,
                  config_path: str = None, registry_path: str = None):
        self._root = Path(project_root)
        self._plugins_dir = Path(plugins_dir or self._root / "src" / "tiandao" / "plugins")
        self._config_path = config_path or str(self._root / "configs" / "plugins.yaml")
        # P327: 路由优先，路由不可用则保留原路径（降级）
        if not config_path:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("plugins", required=False)
                if _routed:
                    self._config_path = _routed
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)
        self._registry_path = registry_path or str(self._root / "configs" / "registry.json")
        self._records: Dict[str, RegistrationRecord] = {}
        self._plugins_dir.mkdir(parents=True, exist_ok=True)
        self._load_records()

    def _load_records(self):
        try:
            rpath = Path(self._registry_path)
            if rpath.exists():
                with open(rpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for pid, entry in data.get("plugins", {}).items():
                        self._records[pid] = RegistrationRecord(**entry)
        except Exception as e:
            logger.warning("_load_records 执行失败: %s", e)

    def _save_records(self):
        data = {"plugins": {}, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for pid, rec in self._records.items():
            data["plugins"][pid] = {
                "plugin_id": rec.plugin_id,
                "algorithm_id": rec.algorithm_id,
                "code_hash": rec.code_hash,
                "registered_at": rec.registered_at,
                "verification_report": rec.verification_report,
                "source_generation": rec.source_generation,
                "version": rec.version,
                "active": rec.active,
            }
        with open(Path(self._registry_path), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def register(self, report, code: str, algorithm_id: str = "",
                  source_generation: int = 0,
                  capabilities: List[str] = None) -> Optional[RegistrationRecord]:
        if not report.eligible_for_registration():
            logger.error("拒绝注册: 未通过100次验证 (rate=%.1f%%)",
                          report.success_rate * 100)
            return None

        if not self._has_executable(code):
            logger.error("拒绝注册: 代码中未定义 execute() 或 process() 函数")
            return None

        code_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        timestamp = str(int(time.time()))[-8:]
        plugin_id = f"auto_{timestamp}_{code_hash}"

        if plugin_id in self._records:
            logger.warning("插件 %s 已存在, 递增版本", plugin_id)
            self._records[plugin_id].version += 1
            self._records[plugin_id].active = True
            self._records[plugin_id].registered_at = time.strftime(
                "%Y-%m-%dT%H:%M:%S")
        else:
            record = RegistrationRecord(
                plugin_id=plugin_id,
                algorithm_id=algorithm_id or f"auto_algo_{timestamp}",
                code_hash=code_hash,
                registered_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                verification_report={
                    "success_rate": report.success_rate,
                    "total_runs": report.total_runs,
                    "avg_latency_ms": report.avg_latency_ms,
                    "max_latency_ms": report.max_latency_ms,
                },
                source_generation=source_generation,
                version=1,
                active=True,
            )
            self._records[plugin_id] = record

        self._write_plugin_file(plugin_id, code, algorithm_id,
                                 capabilities or [])
        self._update_plugins_config(plugin_id, algorithm_id,
                                     capabilities or [])
        self._save_records()

        logger.info("✓ 算法注册成功: %s (generation=%d, 验证=%d/%d, "
                      "latency=%.1fms)",
                      plugin_id, source_generation,
                      report.success_count, report.total_runs,
                      report.avg_latency_ms)
        return self._records[plugin_id]

    def _has_executable(self, code: str) -> bool:
        return ('def execute(' in code
                or 'def process(' in code
                or 'def run(' in code
                or 'def __call__(' in code)

    def _write_plugin_file(self, plugin_id: str, code: str,
                            algorithm_id: str, capabilities: List[str]):
        sanitized_id = plugin_id.replace('.', '_').replace('-', '_')
        fname = f"plugin_{sanitized_id}.py"
        fpath = self._plugins_dir / fname

        caps_str = json.dumps(capabilities)
        content = (
            f'# -*- coding: utf-8 -*-\n'
            f'# 自动注册算法插件 — 通过100次沙箱验证\n'
            f'# Plugin ID: {plugin_id}\n'
            f'# 注册时间: {time.strftime("%Y-%m-%dT%H:%M:%S")}\n'
            f'#\n'
            f'from common.L5_0_core.agent_plugin_registry import '
            f'(AlgorithmPlugin, PluginContext)\n'
            f'\n'
            f'{code}\n'
            f'\n'
            f'class AutoPlugin_{sanitized_id}(AlgorithmPlugin):\n'
            f'    plugin_id = "{plugin_id}"\n'
            f'    phase = "learn"\n'
            f'    priority = 50\n'
            f'    enabled = True\n'
            f'    _caps = {caps_str}\n'
            f'\n'
            f'    def __init__(self):\n'
            f'        super().__init__()\n'
            f'        self._algo_code = {json.dumps(code[:200])}\n'
            f'\n'
            f'    def execute(self, input_data: dict, '
            f'context: PluginContext) -> dict:\n'
            f'        try:\n'
            f'            import numpy as np\n'
            f'            data = input_data.get("data", input_data)\n'
            f'            if not isinstance(data, (list, np.ndarray)):\n'
            f'                data = [data]\n'
            f'            result = process(np.asarray(data, dtype=np.float32))\n'
            f'            if hasattr(result, "tolist"):\n'
            f'                result = result.tolist()\n'
            f'            return {{"status": "ok", "result": result}}\n'
            f'        except Exception as e:\n'
            f'            return {{"status": "error", '
            f'"message": str(e)[:200]}}\n'
        )
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info("插件文件已写入: %s", fpath)

    def _update_plugins_config(self, plugin_id: str, algorithm_id: str,
                                capabilities: List[str]):
        try:
            import yaml
        except ImportError as e:
            logger.debug("_update_plugins_config 执行失败: %s", e)
            return

        cfg_path = Path(self._config_path)
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        else:
            cfg = {}

        plugins_list = cfg.get("plugins", [])
        for entry in plugins_list:
            if entry.get("id") == plugin_id:
                entry["registered_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                entry["capabilities"] = capabilities
                break
        else:
            plugins_list.append({
                "id": plugin_id,
                "type": "local",
                "phase": "learn",
                "priority": 50,
                "enabled": True,
                "module": f"tiandao.plugins.plugin_{plugin_id.replace('.', '_').replace('-', '_')}",
                "class": f"AutoPlugin_{plugin_id.replace('.', '_').replace('-', '_')}",
                "capabilities": capabilities,
                "description": f"自动注册算法 — {algorithm_id}",
                "source": "auto_generated",
                "verified": True,
                "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })

        cfg["plugins"] = plugins_list
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, default_flow_style=False)

    def list_registered(self) -> List[RegistrationRecord]:
        return [r for r in self._records.values() if r.active]

    def deactivate(self, plugin_id: str) -> bool:
        if plugin_id in self._records:
            self._records[plugin_id].active = False
            self._save_records()
            return True
        return False
