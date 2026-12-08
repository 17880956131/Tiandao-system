# -*- coding: utf-8 -*-
"""
DeltaUpdater — 多渠道增量更新引擎

4 渠道增量打包:
  code:    git diff → 文本补丁 (几KB)
  weights: numpy 差值 → 仅传输变化的权重分片
  kg:      语义级同步 → 增/删/改实体+关系
  configs: YAML diff → 配置变更

更新流程:
  服务端: 检出新版本 → 4渠道分别diff → 生成 delta_package.json + data/
  客户端: 查询版本号 → 下载元数据 → 按需下载各渠道 → 验证哈希 → 应用
          → HotReloadManager 热加载代码 → WeightManager 应用权重 → KG 增量合并

设计原则:
  - 每个模块有独立版本号 (从 module_integration.yaml 读取)
  - 全包可能500MB+ → 增量包通常 <1MB
  - 客户端只需要从"自己当前的版本"到"最新版本"的差异
  - 与现有 HotReloadManager + WeightManager + KnowledgeGraph 无缝集成

用法:
  # 服务端
  updater = DeltaUpdater()
  package = updater.build_package(
      old_version_ref="v2.0.0",
      new_version_ref="HEAD",
      channels=["code", "weights", "kg", "configs"],
      module_names=["continuous_learner", "execution_guard", "*"],
  )
  package.save("updates/delta_v2.0.0_to_v2.1.0")

  # 客户端
  client = DeltaClient()
  client.check_and_apply("updates/")
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.delta_updater_types import DeltaItem

import gzip
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import resolve as _resolve
from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
from common.L2_0_tools.modeling.weights.core.manager import WeightManager
from common.L2_0_tools.hot_reload import HotReloadManager

logger = logging.getLogger("DeltaUpdater")


# ═══════════════════════════════════════════════════════════════
# 包格式
# ═══════════════════════════════════════════════════════════════

@dataclass
class DeltaPackageDeltaUpdater:
    """增量更新包"""
    from_version: str
    to_version: str
    timestamp: float
    total_channels: int
    items: List[DeltaItem]
    manifest: Dict[str, Any] = field(default_factory=dict)

    def size_bytes(self) -> int:
        return sum(it.delta_bytes for it in self.items)

    def save(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        manifest = {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "timestamp": self.timestamp,
            "items": [
                {k: v for k, v in item.__dict__.items()}
                for item in self.items
            ],
            "manifest": self.manifest,
        }
        path = os.path.join(output_dir, "delta_package.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        logger.info("增量包保存: %s (%d项, %d bytes)",
                     path, len(self.items), self.size_bytes())

    @staticmethod
    def load(source_dir: str) -> DeltaPackageDeltaUpdater:
        path = os.path.join(source_dir, "delta_package.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = [DeltaItem(**it) for it in data["items"]]
        return DeltaPackageDeltaUpdater(
            from_version=data["from_version"],
            to_version=data["to_version"],
            timestamp=data["timestamp"],
            total_channels=len(set(it.channel for it in items)),
            items=items,
            manifest=data.get("manifest", {}),
        )


# ═══════════════════════════════════════════════════════════════
# DeltaUpdater — 服务端构建器
# ═══════════════════════════════════════════════════════════════

class DeltaUpdater(BaseModule):
    """增量更新包构建器

    4渠道:
      code    → 比较模块源代码文件 → 生成 unified diff
      weights → 比较 checkpoints/ 下的权重 → numpy 差值数组
      kg      → 比较 KG export → 增/删/改操作列表
      configs → 比较 configs/ 下的 YAML → 文本 diff
    """

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self._root = project_root
        self._module_config = self._load_module_registry()
        self.name = self.__class__.__name__

    def _load_module_registry(self) -> Dict[str, Dict]:
        config_path = os.path.join(self._root, "configs",
                                    "module_integration.yaml")
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                config_path = _routed
        except Exception as e:
            logger.warning("_load_module_registry 执行失败: %s", e)
        if not os.path.exists(config_path):
            return {}

        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            modules = data.get("modules", {})
            return modules or {}
        except Exception as e:
            logger.warning("_load_module_registry 执行失败: %s", e)
            return {}

    def build_package(self,
                       old_version_ref: str = "v2.0.0",
                       new_version_ref: str = "HEAD",
                       channels: List[str] = None,
                       module_names: List[str] = None,
                       ) -> DeltaPackageDeltaUpdater:
        """构建增量包"""
        channels = channels or ["code", "weights", "kg", "configs"]
        module_names = module_names or ["*"]

        items: List[DeltaItem] = []

        for channel in channels:
            channel_items = self._build_channel(channel, module_names)
            items.extend(channel_items)

        return DeltaPackageDeltaUpdater(
            from_version=old_version_ref,
            to_version=new_version_ref,
            timestamp=time.time(),
            total_channels=len(channels),
            items=items,
            manifest={
                "channels": channels,
                "modules": module_names,
                "package_format": "delta_v1",
            },
        )

    def _build_channel(self, channel: str,
                        module_names: List[str]) -> List[DeltaItem]:
        builders = {
            "code": self._build_code_deltas,
            "weights": self._build_weight_deltas,
            "kg": self._build_kg_deltas,
            "configs": self._build_config_deltas,
        }
        builder = builders.get(channel)
        if builder is None:
            return []
        return builder(module_names)

    # ── 渠道1: 代码增量 ─────────────────────────────────────

    def _build_code_deltas(self,
                            module_names: List[str]) -> List[DeltaItem]:
        items: List[DeltaItem] = []

        modules = self._resolve_modules(module_names)
        for mod_name, mod_info in modules.items():
            py_path = self._resolve_python_path(mod_info)
            if not py_path or not os.path.exists(py_path):
                continue

            with open(py_path, "r", encoding="utf-8") as f:
                src_code = f.read()
            old_hash = self._get_stored_hash(mod_name, "code")

            current_hash = hashlib.sha256(
                src_code.encode("utf-8")).hexdigest()
            if current_hash == old_hash:
                continue

            # 生成 unified diff (text patch)
            old_path = self._get_stored_path(mod_name, "code")
            old_code = None
            if old_path and os.path.exists(old_path):
                with open(old_path, "r", encoding="utf-8") as f:
                    old_code = f.read()

            if old_code is None:
                # 全量首次传输
                diff = src_code
                diff_type = "full"
            else:
                diff = self._text_diff(old_code, src_code)
                diff_type = "patch"

            diff_bytes = diff.encode("utf-8")
            sha = hashlib.sha256(diff_bytes).hexdigest()

            # 存储快照到 /tmp 或缓存目录
            self._store_snapshot(mod_name, "code", src_code)

            items.append(DeltaItem(
                channel="code",
                module_name=mod_name,
                old_version=old_hash[:8] if old_hash else "new",
                new_version=current_hash[:8],
                delta_bytes=len(diff_bytes),
                sha256=sha,
                metadata={
                    "diff_type": diff_type,
                    "python_path": mod_info.get("python_path", ""),
                    "source_path": py_path,
                },
            ))

        return items

    # ── 渠道2: 权重增量 ─────────────────────────────────────

    def _build_weight_deltas(self,
                              module_names: List[str]) -> List[DeltaItem]:
        items: List[DeltaItem] = []
        checkpoints_dir = os.path.join(self._root, "checkpoints")
        old_checkpoints_dir = os.path.join(self._root, "checkpoints",
                                            "_previous")

        for mod_name in self._resolve_modules(module_names):
            new_path = os.path.join(checkpoints_dir,
                                     mod_name + ".npz")
            old_path = os.path.join(old_checkpoints_dir,
                                     mod_name + ".npz")

            if not os.path.exists(new_path):
                continue

            new_data = np.load(new_path, allow_pickle=True)
            old_data = (np.load(old_path, allow_pickle=True)
                         if os.path.exists(old_path) else None)

            weight_diffs = {}
            total_bytes = 0

            for key in new_data.files:
                new_w = new_data[key]
                if old_data is not None and key in old_data.files:
                    old_w = old_data[key]
                    diff = (new_w.astype(np.float32) -
                             old_w.astype(np.float32))
                    # 仅传输非零差异（sparse delta）
                    if np.sum(np.abs(diff) > 1e-6) > 0:
                        weight_diffs[key] = {
                            "diff": diff.astype(np.float16).tobytes().hex(),
                            "shape": list(diff.shape),
                            "nonzero_ratio": float(
                                np.sum(np.abs(diff) > 1e-6) / diff.size),
                        }
                        total_bytes += diff.nbytes
                else:
                    weight_diffs[key] = {
                        "full": new_w.astype(np.float16).tobytes().hex(),
                        "shape": list(new_w.shape),
                    }
                    total_bytes += new_w.nbytes

            if not weight_diffs:
                continue

            diff_json = json.dumps(weight_diffs).encode("utf-8")
            compressed = gzip.compress(diff_json)
            sha = hashlib.sha256(compressed).hexdigest()

            stored = self._get_stored_hash(mod_name, "weights")
            items.append(DeltaItem(
                channel="weights",
                module_name=mod_name,
                old_version=(stored or "new")[:8],
                new_version=hashlib.sha256(
                    json.dumps(list(new_data.files)).encode()
                ).hexdigest()[:8],
                delta_bytes=len(compressed),
                sha256=sha,
                metadata={
                    "format": "sparse_delta_v1",
                    "file_count": len(weight_diffs),
                    "uncompressed_bytes": total_bytes,
                    "compression_ratio": round(
                        len(compressed) / max(total_bytes, 1), 3),
                },
            ))

        return items

    # ── 渠道3: 知识图谱增量 ──────────────────────────────────

    def _build_kg_deltas(self,
                          module_names: List[str]) -> List[DeltaItem]:
        items: List[DeltaItem] = []

        kg_base = str(_resolve("data_kg_export"))
        kg_export_path = kg_base
        kg_previous_path = kg_base.replace(".json", "_previous.json")

        new_kg: Dict[str, Any] = {}
        old_kg: Dict[str, Any] = {}

        if os.path.exists(kg_export_path):
            with open(kg_export_path, "r", encoding="utf-8") as f:
                new_kg = json.load(f)
        if os.path.exists(kg_previous_path):
            with open(kg_previous_path, "r", encoding="utf-8") as f:
                old_kg = json.load(f)

        new_nodes = new_kg.get("nodes", {})
        old_nodes = old_kg.get("nodes", {})
        new_edges = new_kg.get("edges", [])
        old_edges = old_kg.get("edges", [])

        operations: Dict[str, List] = {
            "add_nodes": [],
            "update_nodes": [],
            "delete_nodes": [],
            "add_edges": [],
            "delete_edges": [],
        }

        # 节点变更检测
        for node_id, attrs in new_nodes.items():
            if node_id not in old_nodes:
                operations["add_nodes"].append({
                    "id": node_id, "attributes": attrs})
            elif json.dumps(attrs, sort_keys=True) != json.dumps(
                    old_nodes[node_id], sort_keys=True):
                operations["update_nodes"].append({
                    "id": node_id, "attributes": attrs,
                    "old_attributes": old_nodes[node_id]})

        for node_id in old_nodes:
            if node_id not in new_nodes:
                operations["delete_nodes"].append({"id": node_id})

        # 边变更检测
        old_edge_set = {tuple(e) for e in old_edges}
        new_edge_set = {tuple(e) for e in new_edges}
        for edge in new_edge_set:
            if edge not in old_edge_set:
                operations["add_edges"].append(list(edge))
        for edge in old_edge_set:
            if edge not in new_edge_set:
                operations["delete_edges"].append(list(edge))

        total_ops = sum(len(v) for v in operations.values())
        if total_ops == 0:
            return items

        ops_json = json.dumps(operations).encode("utf-8")
        compressed = gzip.compress(ops_json)
        sha = hashlib.sha256(compressed).hexdigest()

        items.append(DeltaItem(
            channel="kg",
            module_name="knowledge_graph",
            old_version="",
            new_version=hashlib.sha256(
                json.dumps(new_nodes, sort_keys=True).encode()
            ).hexdigest()[:16],
            delta_bytes=len(compressed),
            sha256=sha,
            metadata={
                "add_nodes": len(operations["add_nodes"]),
                "update_nodes": len(operations["update_nodes"]),
                "delete_nodes": len(operations["delete_nodes"]),
                "add_edges": len(operations["add_edges"]),
                "delete_edges": len(operations["delete_edges"]),
                "total_ops": total_ops,
            },
        ))

        return items

    # ── 渠道4: 配置增量 ──────────────────────────────────────

    def _build_config_deltas(self,
                              module_names: List[str]) -> List[DeltaItem]:
        items: List[DeltaItem] = []
        configs_dir = os.path.join(self._root, "configs")
        previous_configs_dir = os.path.join(self._root, "configs",
                                             "_previous")

        for fname in sorted(os.listdir(configs_dir)):
            if not fname.endswith((".yaml", ".yml", ".json")):
                continue

            new_path = os.path.join(configs_dir, fname)
            old_path = os.path.join(previous_configs_dir, fname)

            with open(new_path, "r", encoding="utf-8") as f:
                new_content = f.read()
            new_hash = hashlib.sha256(
                new_content.encode("utf-8")).hexdigest()

            old_hash = self._get_stored_hash(fname, "configs")
            if new_hash == old_hash:
                continue

            if os.path.exists(old_path):
                with open(old_path, "r", encoding="utf-8") as f:
                    old_content = f.read()
                diff = self._text_diff(old_content, new_content)
                diff_type = "patch"
            else:
                diff = new_content
                diff_type = "full"

            diff_bytes = diff.encode("utf-8")
            sha = hashlib.sha256(diff_bytes).hexdigest()
            self._store_snapshot(fname, "configs", new_content)

            items.append(DeltaItem(
                channel="configs",
                module_name=fname.replace(".yaml", "").replace(".json", ""),
                old_version=old_hash[:8] if old_hash else "new",
                new_version=new_hash[:8],
                delta_bytes=len(diff_bytes),
                sha256=sha,
                metadata={
                    "diff_type": diff_type,
                    "filename": fname,
                },
            ))

        return items

    # ── 工具方法 ─────────────────────────────────────────────

    def _resolve_modules(self,
                          module_names: List[str]) -> Dict[str, Dict]:
        if "*" in module_names:
            return dict(self._module_config)
        result = {}
        for name in module_names:
            if name in self._module_config:
                result[name] = self._module_config[name]
            else:
                for k, v in self._module_config.items():
                    if name in k:
                        result[k] = v
        return result

    def _resolve_python_path(self,
                              mod_info: Dict) -> Optional[str]:
        pypath = mod_info.get("python_path", "")
        if not pypath:
            return None
        parts = pypath.split(".")
        path = os.path.join(self._root, "src", *parts) + ".py"
        return path if os.path.exists(path) else None

    @staticmethod
    def _text_diff(old: str, new: str) -> str:
        try:
            import difflib
            diff_lines = list(difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile="old", tofile="new", lineterm="",
            ))
            return "".join(diff_lines)
        except Exception as e:
            logger.warning("_text_diff 执行失败: %s", e)
            return new

    def _get_stored_hash(self, name: str, channel: str) -> Optional[str]:
        cache_dir = os.path.join(self._root, ".delta_cache", channel)
        hash_path = os.path.join(cache_dir, name + ".hash")
        if os.path.exists(hash_path):
            return open(hash_path, "r").read().strip()
        return None

    def _store_snapshot(self, name: str, channel: str, content: str):
        cache_dir = os.path.join(self._root, ".delta_cache", channel)
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha256(content.encode("utf-8")).hexdigest()
        hash_path = os.path.join(cache_dir, name + ".hash")
        snapshot_path = os.path.join(cache_dir, name + ".snapshot")
        with open(hash_path, "w") as f:
            f.write(h)
        with open(snapshot_path, "w", encoding="utf-8") as f:
            f.write(content)

    def _get_stored_path(self, name: str,
                          channel: str) -> Optional[str]:
        cache_dir = os.path.join(self._root, ".delta_cache", channel)
        snapshot_path = os.path.join(cache_dir, name + ".snapshot")
        return snapshot_path if os.path.exists(snapshot_path) else None


# ═══════════════════════════════════════════════════════════════
# DeltaClient — 客户端应用器
# ═══════════════════════════════════════════════════════════════

class DeltaClient(BaseModule):
    """增量更新客户端

    check_and_apply() → 下载元数据 → 按需下载各渠道 → 验证哈希 → 应用
    """

    def __init__(self, project_root: str = None, kg: Any = None):
        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self._root = project_root
        self._kg = kg
        self._applied: List[str] = []
        self._hm = None
        self._wm = None

    @property
    def hot_reload(self):
        if self._hm is None:
            self._hm = HotReloadManager()
        return self._hm

    @property
    def weight_manager(self):
        if self._wm is None:
            self._wm = WeightManager()
        return self._wm

    def check_and_apply(self, source_dir: str) -> Dict[str, Any]:
        """检查并应用增量更新包"""
        package = DeltaPackageDeltaUpdater.load(source_dir)
        logger.info("客户端: 发现更新包 v%s → v%s (%d项, %.1fKB)",
                     package.from_version, package.to_version,
                     len(package.items), package.size_bytes() / 1024)

        results: Dict[str, Any] = {"applied": [], "failed": [],
                                     "skipped": []}

        # 按渠道分组
        for item in package.items:
            ok = self._apply_item(item, source_dir)
            if ok is True:
                results["applied"].append(
                    "%s/%s" % (item.channel, item.module_name))
            elif ok is None:
                results["skipped"].append(
                    "%s/%s" % (item.channel, item.module_name))
            else:
                results["failed"].append(
                    "%s/%s" % (item.channel, item.module_name))

        logger.info("应用完成: 成功%d 跳过%d 失败%d",
                     len(results["applied"]), len(results["skipped"]),
                     len(results["failed"]))
        return results

    def _apply_item(self, item: DeltaItem,
                     source_dir: str) -> Optional[bool]:
        try:
            if item.channel == "code":
                return self._apply_code(item, source_dir)
            elif item.channel == "weights":
                return self._apply_weights(item, source_dir)
            elif item.channel == "kg":
                return self._apply_kg(item, source_dir)
            elif item.channel == "configs":
                return self._apply_config(item, source_dir)
            return None
        except Exception as e:
            logger.error("应用失败 %s/%s: %s", item.channel,
                          item.module_name, str(e)[:80])
            return False

    def _apply_code(self, item: DeltaItem, source_dir: str) -> bool:
        py_path = self._resolve_py_path(item)
        if not py_path:
            return None

        data_path = os.path.join(source_dir, "data", item.sha256)
        if not os.path.exists(data_path):
            return None

        with open(data_path, "rb") as f:
            diff_bytes = f.read()

        # 验证哈希
        if hashlib.sha256(diff_bytes).hexdigest() != item.sha256:
            return False

        diff_text = diff_bytes.decode("utf-8")

        if item.metadata.get("diff_type") == "patch":
            # 应用 unified diff
            with open(py_path, "r", encoding="utf-8") as f:
                old_code = f.read()
            new_code = self._apply_text_patch(old_code, diff_text)
            if new_code is None:
                return False
        else:
            new_code = diff_text

        # 备份旧文件
        bak_path = py_path + ".delta_bak"
        if os.path.exists(py_path):
            os.rename(py_path, bak_path)

        with open(py_path, "w", encoding="utf-8") as f:
            f.write(new_code)

        # 触发热重载
        self.hot_reload._check_all_files() if hasattr(
            self.hot_reload, "_check_all_files") else None

        logger.info("  [code] %s 已更新 → 热重载", item.module_name)
        return True

    def _apply_weights(self, item: DeltaItem,
                        source_dir: str) -> bool:
        data_path = os.path.join(source_dir, "data", item.sha256)
        if not os.path.exists(data_path):
            return None

        with open(data_path, "rb") as f:
            compressed = f.read()

        if hashlib.sha256(compressed).hexdigest() != item.sha256:
            return False

        decompressed = gzip.decompress(compressed)
        weight_diffs = json.loads(decompressed.decode("utf-8"))

        # 合并到当前权重
        for key, wd in weight_diffs.items():
            shape = wd["shape"]
            if "diff" in wd:
                diff_bytes = bytes.fromhex(wd["diff"])
                diff = np.frombuffer(diff_bytes,
                                      dtype=np.float16).reshape(shape)
                diff = diff.astype(np.float32)

                current = self.weight_manager.load(
                    "%s_%s" % (item.module_name, key))
                if current is not None:
                    new_w = current + diff
                else:
                    new_w = diff
            else:
                full_bytes = bytes.fromhex(wd["full"])
                new_w = np.frombuffer(full_bytes,
                                       dtype=np.float16).reshape(shape)
                new_w = new_w.astype(np.float32)

            self.weight_manager.save(
                "%s_%s" % (item.module_name, key), new_w)

        logger.info("  [weights] %s 已应用 (%d keys)",
                     item.module_name, len(weight_diffs))
        return True

    def _apply_kg(self, item: DeltaItem, source_dir: str) -> bool:
        kg = self._kg
        if kg is None:
            kg = KnowledgeGraph()
            kg.initialize()

        data_path = os.path.join(source_dir, "data", item.sha256)
        if not os.path.exists(data_path):
            return None

        with open(data_path, "rb") as f:
            compressed = f.read()

        decompressed = gzip.decompress(compressed)
        operations = json.loads(decompressed.decode("utf-8"))

        # 增
        for n in operations.get("add_nodes", []):
            kg.add_entity(n["id"], n.get("attributes", {}))
        # 改
        for n in operations.get("update_nodes", []):
            kg.add_entity(n["id"], n.get("attributes", {}))
        # 删
        for n in operations.get("delete_nodes", []):
            if n["id"] in kg.nodes:
                del kg.nodes[n["id"]]
        # 边增
        for e in operations.get("add_edges", []):
            if len(e) >= 3:
                kg.add_relation(e[0], e[2], e[1])
        # 边删
        for e in operations.get("delete_edges", []):
            if len(e) >= 3:
                key = (e[0], e[1], e[2])
                if key in kg.edges:
                    del kg.edges[key]

        logger.info("  [kg] 已应用 +%d ~%d -%d 节点",
                     len(operations.get("add_nodes", [])),
                     len(operations.get("update_nodes", [])),
                     len(operations.get("delete_nodes", [])))
        return True

    def _apply_config(self, item: DeltaItem, source_dir: str) -> bool:
        data_path = os.path.join(source_dir, "data", item.sha256)
        if not os.path.exists(data_path):
            return None

        with open(data_path, "rb") as f:
            diff_bytes = f.read()

        fname = item.metadata.get("filename", "")
        cfg_path = os.path.join(self._root, "configs", fname)

        diff_text = diff_bytes.decode("utf-8")

        if item.metadata.get("diff_type") == "patch":
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    old_text = f.read()
            else:
                old_text = ""
            new_text = self._apply_text_patch(old_text, diff_text)
            if new_text is None:
                return False
        else:
            new_text = diff_text

        if os.path.exists(cfg_path):
            os.rename(cfg_path, cfg_path + ".delta_bak")

        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(new_text)

        logger.info("  [configs] %s 已更新", fname)
        return True

    def _resolve_py_path(self, item: DeltaItem) -> Optional[str]:
        pypath = item.metadata.get("python_path", "")
        if not pypath:
            return None
        parts = pypath.split(".")
        path = os.path.join(self._root, "src", *parts) + ".py"
        return path if os.path.exists(path) else None

    @staticmethod
    def _apply_text_patch(old_text: str, diff: str) -> Optional[str]:
        try:
            import subprocess
            import tempfile

            with tempfile.NamedTemporaryFile(mode="w",
                                               suffix=".py",
                                               delete=False,
                                               encoding="utf-8") as f_old:
                f_old.write(old_text)
                old_name = f_old.name

            with tempfile.NamedTemporaryFile(mode="w",
                                               suffix=".diff",
                                               delete=False,
                                               encoding="utf-8") as f_diff:
                f_diff.write(diff)
                diff_name = f_diff.name

            result = subprocess.run(
                ["patch", "-u", old_name, "-i", diff_name,
                 "-o", "-"],
                capture_output=True, text=True, timeout=10)

            os.unlink(old_name)
            os.unlink(diff_name)

            if result.returncode == 0:
                return result.stdout
            return None
        except Exception as e:
            logger.debug("_apply_text_patch 执行失败: %s", e)
            # 简易 fallback: 直接替换
            return diff.split("\n@@ ")[-1].split("\n+")[-1] if "+" in diff else diff

    def get_status(self) -> Dict[str, Any]:
        return {"applied_count": len(self._applied),
                "applied": self._applied}


__all__ = ["DeltaUpdater", "DeltaClient", "DeltaItem"]
