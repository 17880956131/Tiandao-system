r"""
StorageLayer — 统一存储层
权重、参数、数据、检查点全分离存储

v2.0 升级:
  - 改用 path_canon 统一路径管理 (data/weights, data/checkpoints, data/params, data/data)
  - 新增 PyTorch state_dict 保存/加载 (save_model_weights / load_model_weights)
  - 新增 safetensors 格式支持 (更安全、跨框架、mmap 快速加载)
  - 新增权重 hash 校验 (sha256)
  - 新增 checkpoints 目录 (含 optimizer/scheduler 状态的完整检查点)
  - 向下兼容原有 numpy .npy / json / pkl API
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.storage_layer_types import WeightMeta

import json
import pickle
import hashlib
import logging
from common.L1_0_definitions.brand import get_logger
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import time

from common.L3_0_base.base.stateful.system_state import SystemState
from common.L2_0_tools.path.canon import path_canon

logger = get_logger("storage_layer")


class StorageLayer(BaseModule):
    """存储层 — 权重/参数/数据/检查点 全分离存储"""

    _instance: Optional["StorageLayer"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, base_path: Optional[str] = None):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        if base_path is not None:
            self.base_path = Path(base_path)
            self._custom_base = True
        else:
            self.base_path = path_canon.project_root
            self._custom_base = False

        self.weights_path = path_canon.get_weights_dir()
        self.params_path = path_canon.get_data_dir("params")
        self.data_path = path_canon.get_data_dir("store")
        self.checkpoints_path = path_canon.get_checkpoints_dir()
        self.snapshots_path = path_canon.get_data_dir("snapshots")

        for p in [self.weights_path, self.params_path, self.data_path,
                  self.checkpoints_path, self.snapshots_path]:
            p.mkdir(parents=True, exist_ok=True)

        self.metadata = self._load_metadata()
        logger.debug("StorageLayer 初始化 | weights=%s", self.weights_path)

    def _meta_file(self) -> Path:
        return self.weights_path / "storage_metadata.json"

    def _load_metadata(self) -> dict:
        meta_file = self._meta_file()
        if meta_file.exists():
            try:
                with open(meta_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("metadata 加载失败: %s", e)
        return {
            'version': '2.0.0',
            'created': time.time(),
            'last_saved': None,
            'weights': {},
            'params': {},
            'data': {},
            'checkpoints': {},
        }

    def _save_metadata(self):
        self.metadata['last_saved'] = time.time()
        meta_file = self._meta_file()
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    # ---------- 权重管理 ----------
    def save_weight(self, name: str, weight: np.ndarray, version: str = None):
        """保存权重"""
        version = version or self.metadata['version']
        weight_file = self.weights_path / f"{name}_v{version}.npy"
        np.save(weight_file, weight)

        # 计算哈希
        weight_hash = hashlib.md5(weight.tobytes()).hexdigest()

        self.metadata['weights'][name] = {
            'version': version,
            'path': str(weight_file),
            'shape': list(weight.shape),
            'dtype': str(weight.dtype),
            'hash': weight_hash,
            'timestamp': time.time()
        }
        self._save_metadata()
        print(f"💾 保存权重: {name}_v{version} | 形状: {weight.shape}")

    def load_weight(self, name: str, version: str = None) -> Optional[np.ndarray]:
        """加载权重"""
        meta = self.metadata['weights'].get(name)
        if meta is None:
            return None

        version = version or meta['version']
        weight_file = self.weights_path / f"{name}_v{version}.npy"
        if weight_file.exists():
            return np.load(weight_file, allow_pickle=True)
        return None

    def list_weights(self) -> Dict[str, dict]:
        """列出所有权重"""
        return self.metadata.get('weights', {})

    # ---------- 参数管理 ----------
    def save_params(self, name: str, params: dict, version: str = None):
        """保存参数"""
        version = version or self.metadata['version']
        param_file = self.params_path / f"{name}_v{version}.json"

        with open(param_file, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)

        self.metadata['params'][name] = {
            'version': version,
            'path': str(param_file),
            'timestamp': time.time()
        }
        self._save_metadata()
        print(f"⚙️ 保存参数: {name}_v{version}")

    def load_params(self, name: str, version: str = None) -> dict:
        """加载参数"""
        meta = self.metadata['params'].get(name)
        if meta is None:
            return {}

        version = version or meta['version']
        param_file = self.params_path / f"{name}_v{version}.json"
        if param_file.exists():
            with open(param_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def list_params(self) -> Dict[str, dict]:
        """列出所有参数"""
        return self.metadata.get('params', {})

    # ---------- 数据管理 ----------
    def save_data(self, name: str, data: Any, version: str = None):
        """保存数据"""
        version = version or self.metadata['version']

        if isinstance(data, (dict, list)):
            data_file = self.data_path / f"{name}_v{version}.json"
            with open(data_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        elif isinstance(data, np.ndarray):
            data_file = self.data_path / f"{name}_v{version}.npy"
            np.save(data_file, data)
        else:
            data_file = self.data_path / f"{name}_v{version}.pkl"
            with open(data_file, 'wb') as f:
                pickle.dump(data, f)

        self.metadata['data'][name] = {
            'version': version,
            'path': str(data_file),
            'type': type(data).__name__,
            'timestamp': time.time()
        }
        self._save_metadata()
        print(f"📁 保存数据: {name}_v{version} | 类型: {type(data).__name__}")

    def load_data(self, name: str, version: str = None) -> Any:
        """加载数据"""
        meta = self.metadata['data'].get(name)
        if meta is None:
            return None

        version = version or meta['version']

        # 尝试多种格式
        for ext, mode in [('.json', 'r'), ('.npy', 'rb'), ('.pkl', 'rb')]:
            data_file = self.data_path / f"{name}_v{version}{ext}"
            if data_file.exists():
                if ext == '.json':
                    with open(data_file, 'r', encoding='utf-8') as f:
                        return json.load(f)
                elif ext == '.npy':
                    return np.load(data_file, allow_pickle=True)
                else:
                    with open(data_file, 'rb') as f:
                        return pickle.load(f)

        return None

    def list_data(self) -> Dict[str, dict]:
        """列出所有数据"""
        return self.metadata.get('data', {})

    # ---------- 快照管理 ----------
    def save_snapshot(self, name: str, data: Dict[str, Any]):
        """保存快照"""
        snapshot_dir = self.snapshots_path / name
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        # 保存快照数据
        snapshot_info = {
            'name': name,
            'timestamp': time.time(),
            'weights': {},
            'params': {},
            'data': {}
        }

        # 保存权重
        weights_dir = snapshot_dir / "weights"
        weights_dir.mkdir(exist_ok=True)
        for w_name, w_data in data.get('weights', {}).items():
            if isinstance(w_data, np.ndarray):
                w_file = weights_dir / f"{w_name}.npy"
                np.save(w_file, w_data)
                snapshot_info['weights'][w_name] = {
                    'path': str(w_file),
                    'shape': list(w_data.shape)
                }

        # 保存参数
        params_dir = snapshot_dir / "params"
        params_dir.mkdir(exist_ok=True)
        for p_name, p_data in data.get('params', {}).items():
            p_file = params_dir / f"{p_name}.json"
            with open(p_file, 'w', encoding='utf-8') as f:
                json.dump(p_data, f, indent=2, ensure_ascii=False)
            snapshot_info['params'][p_name] = str(p_file)

        # 保存数据
        data_dir = snapshot_dir / "data"
        data_dir.mkdir(exist_ok=True)
        for d_name, d_data in data.get('data', {}).items():
            d_file = data_dir / f"{d_name}.json"
            with open(d_file, 'w', encoding='utf-8') as f:
                json.dump(d_data, f, indent=2, ensure_ascii=False)
            snapshot_info['data'][d_name] = str(d_file)

        # 保存快照信息
        with open(snapshot_dir / "info.json", 'w', encoding='utf-8') as f:
            json.dump(snapshot_info, f, indent=2, ensure_ascii=False)

        print(f"📸 快照已保存: {name} | 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        return name

    def load_snapshot(self, name: str) -> Dict[str, Any]:
        """加载快照"""
        snapshot_dir = self.snapshots_path / name
        if not snapshot_dir.exists():
            return {}

        result = {'weights': {}, 'params': {}, 'data': {}}

        # 加载权重
        weights_dir = snapshot_dir / "weights"
        if weights_dir.exists():
            for w_file in weights_dir.glob("*.npy"):
                w_name = w_file.stem
                result['weights'][w_name] = np.load(w_file, allow_pickle=True)

        # 加载参数
        params_dir = snapshot_dir / "params"
        if params_dir.exists():
            for p_file in params_dir.glob("*.json"):
                p_name = p_file.stem
                with open(p_file, 'r', encoding='utf-8') as f:
                    result['params'][p_name] = json.load(f)

        # 加载数据
        data_dir = snapshot_dir / "data"
        if data_dir.exists():
            for d_file in data_dir.glob("*.json"):
                d_name = d_file.stem
                with open(d_file, 'r', encoding='utf-8') as f:
                    result['data'][d_name] = json.load(f)

        print(f"📀 快照已加载: {name}")
        return result

    def list_snapshots(self) -> list:
        """列出所有快照"""
        snapshots = []
        for snapshot_dir in self.snapshots_path.iterdir():
            if snapshot_dir.is_dir():
                info_file = snapshot_dir / "info.json"
                if info_file.exists():
                    with open(info_file, 'r', encoding='utf-8') as f:
                        info = json.load(f)
                        snapshots.append(info)
        return snapshots

    # ---------- PyTorch 模型权重 ----------
    def save_model_weights(self,
                           name: str,
                           state_dict: Dict[str, Any],
                           version: str = None,
                           arch: str = None,
                           step: int = None,
                           loss: float = None,
                           fmt: str = "safetensors") -> Optional[str]:
        """保存 PyTorch 模型权重 (state_dict)

        自动分片: 当总字节 > SHARD_THRESHOLD_MB (500MB) 时，
        自动走 WeightSharder 分片路径，每片 ≤500MB + manifest.json。

        Args:
            name: 模型标识名 (如 "self_assembling_model")
            state_dict: PyTorch state_dict
            version: 版本号，默认用 metadata version
            arch: 模型架构描述
            step: 训练步数
            loss: 当前 loss
            fmt: 格式 - "safetensors"(推荐) 或 "pt"(兼容)

        Returns:
            保存文件的绝对路径，失败返回 None
        """
        import torch

        version = version or self.metadata['version']
        if fmt not in ("safetensors", "pt", "pth"):
            fmt = "safetensors"

        SHARD_THRESHOLD = 500 * 1024 * 1024  # 500MB
        total_bytes = sum(
            v.numel() * v.element_size() if hasattr(v, 'numel') else 0
            for v in state_dict.values()
        )

        if total_bytes > SHARD_THRESHOLD:
            return self._save_sharded(name, state_dict, version, arch,
                                      step, loss, total_bytes)

        if fmt == "safetensors":
            fname = f"{name}_v{version}.safetensors"
            weight_file = self.weights_path / fname
            try:
                from safetensors.torch import save_file
                sd_cpu = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
                save_file(sd_cpu, str(weight_file))
            except ImportError as e:
                logger.debug("save_model_weights 执行失败: %s", e)
                logger.warning("safetensors 不可用，回退到 .pt 格式")
                fmt = "pt"
                fname = f"{name}_v{version}.pt"
                weight_file = self.weights_path / fname
            except Exception as e:
                logger.warning("safetensors 保存失败(%s)，回退到 .pt 格式", e)
                fmt = "pt"
                fname = f"{name}_v{version}.pt"
                weight_file = self.weights_path / fname

        if fmt in ("pt", "pth"):
            fname = f"{name}_v{version}.pt"
            weight_file = self.weights_path / fname
            sd_cpu = {k: v.detach().cpu() for k, v in state_dict.items()}
            torch.save(sd_cpu, str(weight_file))

        weight_hash = self._hash_state_dict(state_dict)

        total_params = 0
        for v in state_dict.values():
            if hasattr(v, 'numel'):
                total_params += v.numel()

        self.metadata['weights'][name] = {
            'version': version,
            'path': str(weight_file),
            'format': fmt,
            'hash': weight_hash,
            'timestamp': time.time(),
            'arch': arch,
            'step': step,
            'loss': loss,
            'total_params': total_params,
            'n_tensors': len(state_dict),
        }
        self._save_metadata()
        logger.info("save_model_weights(%s, %s): %s, %d params", name, fmt, fname, total_params)
        return str(weight_file)

    def _save_sharded(self, name: str, state_dict: Dict[str, Any],
                      version: str, arch: str, step: int, loss: float,
                      total_bytes: int) -> Optional[str]:
        """大权重自动分片保存 (>500MB 时调用)

        委托 WeightSharder 按 500MB 切分，生成:
          data/weights/shards/{name}/
            ├── manifest.json   (分片索引: 每片 hash/shape/dtype)
            ├── chunk_0000.nshard
            ├── chunk_0001.nshard
            └── version.txt
        """
        import numpy as np
        try:
            from common.L4_0_engines.infra.refine.shard import WeightSharder
            sharder = WeightSharder(
                shard_dir=str(self.weights_path / "shards"),
                max_chunk_mb=500,
            )
            np_weights = {}
            for k, v in state_dict.items():
                if hasattr(v, 'numpy'):
                    np_weights[k] = v.detach().cpu().numpy()
                elif isinstance(v, (np.ndarray,)):
                    np_weights[k] = v
            index = sharder.shard(name, np_weights)

            weight_hash = self._hash_state_dict(state_dict)
            total_params = sum(
                v.numel() for v in state_dict.values() if hasattr(v, 'numel')
            )
            shard_dir = self.weights_path / "shards" / name
            self.metadata['weights'][name] = {
                'version': version,
                'path': str(shard_dir),
                'format': 'sharded',
                'hash': weight_hash,
                'timestamp': time.time(),
                'arch': arch,
                'step': step,
                'loss': loss,
                'total_params': total_params,
                'n_tensors': len(state_dict),
                'sharded': True,
                'num_shards': index.total_chunks,
                'total_size_mb': index.total_size_mb,
            }
            self._save_metadata()
            logger.info("save_model_weights(sharded %s): %d chunks, %.1f MB",
                        name, index.total_chunks, index.total_size_mb)
            return str(shard_dir)
        except Exception as e:
            logger.error("分片保存失败 %s: %s，回退到 .pt", name, e)
            return None

    def load_model_weights(self,
                           name: str,
                           version: str = None,
                           verify_hash: bool = True) -> Optional[Dict[str, Any]]:
        """加载 PyTorch 模型权重

        Args:
            name: 模型标识名
            version: 版本号，默认用最新
            verify_hash: 是否校验哈希

        Returns:
            state_dict，失败返回 None
        """
        import torch

        meta = self.metadata['weights'].get(name)
        if meta is None:
            logger.debug("load_model_weights: %s 未注册", name)
            return None

        version = version or meta.get('version', 'latest')
        fmt = meta.get('format', 'safetensors')
        weight_file = Path(meta['path'])

        # 分片权重走 WeightSharder.load_module
        if fmt == 'sharded' or meta.get('sharded'):
            try:
                from common.L4_0_engines.infra.refine.shard import WeightSharder
                sharder = WeightSharder(
                    shard_dir=str(self.weights_path / "shards"),
                    max_chunk_mb=500,
                )
                np_weights = sharder.load_module(name)
                if np_weights is None:
                    logger.error("分片加载失败: %s", name)
                    return None
                import torch as _torch
                state_dict = {k: _torch.from_numpy(v).clone() for k, v in np_weights.items()}
            except Exception as e:
                logger.error("分片加载异常 %s: %s", name, e)
                return None
        else:
            if not weight_file.exists():
                alt_names = [
                    f"{name}_v{version}.safetensors",
                    f"{name}_v{version}.pt",
                    f"{name}_v{version}.pth",
                ]
                found = None
                for alt in alt_names:
                    p = self.weights_path / alt
                    if p.exists():
                        found = p
                        break
                if found is None:
                    logger.warning("权重文件不存在: %s", weight_file)
                    return None
                weight_file = found
                fmt = 'safetensors' if found.suffix == '.safetensors' else 'pt'

            try:
                if fmt == 'safetensors':
                    from safetensors.torch import load_file
                    state_dict = load_file(str(weight_file))
                else:
                    state_dict = torch.load(str(weight_file), map_location='cpu', weights_only=True)
            except Exception as e:
                logger.error("加载权重失败 %s: %s", name, e)
                return None

        if verify_hash and meta.get('hash'):
            loaded_hash = self._hash_state_dict(state_dict)
            if loaded_hash != meta['hash']:
                logger.error("权重哈希校验失败: %s (expected=%s, got=%s)",
                             name, meta['hash'], loaded_hash)
                return None

        logger.info("load_model_weights(%s): ok, %d tensors", name, len(state_dict))
        return state_dict

    def has_weights(self, name: str) -> bool:
        """检查模型是否有权重记录 (支持单文件和分片)"""
        meta = self.metadata['weights'].get(name)
        if meta is None:
            return False
        path = Path(meta['path'])
        if meta.get('sharded') or meta.get('format') == 'sharded':
            return path.is_dir() and (path / "manifest.json").exists()
        return path.exists()

    def get_weight_meta(self, name: str) -> Optional[WeightMeta]:
        """获取权重元数据"""
        meta = self.metadata['weights'].get(name)
        if meta is None:
            return None
        return WeightMeta(
            name=name,
            version=meta.get('version', '1.0.0'),
            path=meta.get('path', ''),
            format=meta.get('format', 'npy'),
            shape=meta.get('shape'),
            dtype=meta.get('dtype'),
            hash=meta.get('hash', ''),
            timestamp=meta.get('timestamp', 0),
            arch=meta.get('arch'),
            step=meta.get('step'),
            loss=meta.get('loss'),
        )

    def _hash_state_dict(self, state_dict: Dict[str, Any]) -> str:
        """计算 state_dict 的 sha256 哈希"""
        import torch
        h = hashlib.sha256()
        for k in sorted(state_dict.keys()):
            v = state_dict[k]
            h.update(k.encode('utf-8'))
            if isinstance(v, torch.Tensor):
                h.update(v.detach().cpu().numpy().tobytes())
            elif hasattr(v, 'tobytes'):
                h.update(v.tobytes())
            else:
                h.update(str(v).encode('utf-8'))
        return h.hexdigest()

    # ---------- 权重存储契约（P1050）：唯一 .nshard 入口，无 500MB 阈值 ----------
    def save_contract_shard(self, name: str,
                            state_dict: Dict[str, Any],
                            step: Optional[int] = None,
                            loss: Optional[float] = None,
                            arch: Optional[str] = None,
                            extra_meta: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
        """训练 state_dict 的唯一保存入口（权重存储契约）。

        无论体积大小，一律走 WeightSharder 落 .nshard + manifest，并在本层
        metadata 登记；组件/引擎不得自行 open/write 权重文件。空 state_dict
        直接拒绝（规则 R：禁止空保存冒充产物）。

        Returns:
            证据字典（shards_dir/num_shards/hash/各 chunk 字节数）。
        """
        import numpy as np
        if not isinstance(state_dict, dict) or not state_dict:
            raise ValueError("save_contract_shard: state_dict 为空，禁止落盘（规则 R）")

        np_weights: Dict[str, np.ndarray] = {}
        skipped: List[str] = []
        for k, v in state_dict.items():
            if hasattr(v, "detach") and hasattr(v, "cpu"):
                np_weights[k] = v.detach().cpu().numpy()
            elif isinstance(v, np.ndarray):
                np_weights[k] = v
            elif hasattr(v, "numpy"):
                np_weights[k] = v.cpu().numpy()
            else:
                skipped.append(k)
        if not np_weights:
            raise ValueError("save_contract_shard: 无有效张量条目，禁止落盘（规则 R）")

        shard_root = self.weights_path / "shards"
        from common.L4_0_engines.infra.refine.shard import WeightSharder
        sharder = WeightSharder(shard_dir=str(shard_root), max_chunk_mb=500)
        index = sharder.shard(name, np_weights)
        shard_dir = shard_root / name

        weight_hash = self._hash_state_dict(state_dict)
        total_params = sum(
            v.numel() for v in state_dict.values() if hasattr(v, "numel")
        )
        chunk_evidence = [
            {
                "file": c.file_name,
                "bytes": (shard_dir / c.file_name).stat().st_size,
                "hash": c.hash,
            }
            for c in index.chunks
            if (shard_dir / c.file_name).exists()
        ]
        self.metadata["weights"][name] = {
            "version": self.metadata["version"],
            "path": str(shard_dir),
            "format": "nshard_contract",
            "sharded": True,
            "hash": weight_hash,
            "timestamp": time.time(),
            "arch": arch,
            "step": step,
            "loss": loss,
            "total_params": total_params,
            "n_tensors": len(np_weights),
            "num_shards": index.total_chunks,
            "total_size_mb": index.total_size_mb,
            "skipped_non_tensor": skipped,
            "extra_meta": extra_meta or {},
        }
        self._save_metadata()
        logger.info("save_contract_shard(%s): %d nshard, %.3f MB, %d tensors",
                    name, index.total_chunks, index.total_size_mb, len(np_weights))
        return {
            "model_key": name,
            "shards_dir": str(shard_dir),
            "num_shards": index.total_chunks,
            "total_size_mb": index.total_size_mb,
            "hash": weight_hash,
            "chunks": chunk_evidence,
            "skipped_non_tensor": skipped,
        }

    def load_contract_shard(self, name: str,
                            as_torch: bool = True) -> Dict[str, Any]:
        """契约唯一加载入口：从 .nshard 还原 state_dict（默认 torch 张量）。"""
        shard_root = self.weights_path / "shards"
        from common.L4_0_engines.infra.refine.shard import WeightSharder
        sharder = WeightSharder(shard_dir=str(shard_root), max_chunk_mb=500)
        np_weights = sharder.load_module(name)
        if not np_weights:
            logger.warning("load_contract_shard: %s 无 .nshard 产物", name)
            return {}
        if not as_torch:
            return dict(np_weights)
        import torch as _torch
        return {k: _torch.from_numpy(v).clone() for k, v in np_weights.items()}

    def verify_contract_shard(self, name: str) -> Tuple[bool, str]:
        """校验契约分片完整性（逐 chunk SHA256）。"""
        shard_root = self.weights_path / "shards"
        from common.L4_0_engines.infra.refine.shard import WeightSharder
        sharder = WeightSharder(shard_dir=str(shard_root), max_chunk_mb=500)
        return sharder.verify(name)

    # ---------- Checkpoints (完整训练检查点) ----------
    def save_checkpoint(self,
                        name: str,
                        state_dict: Dict[str, Any],
                        optimizer_state: Optional[Dict] = None,
                        scheduler_state: Optional[Dict] = None,
                        step: int = 0,
                        loss: Optional[float] = None,
                        extra: Optional[Dict] = None) -> Optional[str]:
        """保存完整训练检查点 (权重+优化器+调度器)

        检查点用于恢复训练，与纯权重 (save_model_weights) 分开管理。
        """
        import torch

        ckpt_dir = self.checkpoints_path / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_dir / f"step_{step:08d}.pt"

        checkpoint = {
            'step': step,
            'loss': loss,
            'timestamp': time.time(),
            'model_state_dict': state_dict,
        }
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        if scheduler_state is not None:
            checkpoint['scheduler_state_dict'] = scheduler_state
        if extra is not None:
            checkpoint['extra'] = extra

        torch.save(checkpoint, str(ckpt_file))

        latest = ckpt_dir / "latest.pt"
        try:
            if latest.exists():
                latest.unlink()
            import shutil
            shutil.copy2(str(ckpt_file), str(latest))
        except Exception as e:
            logger.error("save_checkpoint 执行失败: %s", e)

        ckpts = self.metadata.setdefault('checkpoints', {}).setdefault(name, [])
        ckpts.append({
            'step': step,
            'loss': loss,
            'path': str(ckpt_file),
            'timestamp': checkpoint['timestamp'],
        })
        ckpts.sort(key=lambda x: x['step'], reverse=True)
        self.metadata['checkpoints'][name] = ckpts[:20]
        self._save_metadata()

        # [补丁36] 检查点治理：滚动保留最近 N + 里程碑归档（业界标准；L8 降级不阻塞）
        self._govern_checkpoints(ckpt_dir, name, step, loss, ckpt_file)

        logger.info("save_checkpoint(%s): step=%d, loss=%s", name, step, loss)
        return str(ckpt_file)

    # ---------- [补丁36] 检查点治理（滚动保留 + 里程碑归档） ----------

    def _gov_config(self) -> Dict[str, Any]:
        """检查点治理配置（configs/services/training/unified_training.yaml checkpoint_governance 段，缓存）"""
        if getattr(self, "_gov_cfg_cache", None) is None:
            try:
                # [P595-06] 改走 config_router 路由（P363）：原硬编码 configs/unified_training.yaml
                # 实际不存在（真路径 configs/services/training/unified/），导致配置加载失败、
                # archive_interval/milestone_keep 等走了错误默认值。路由加载后治理策略真正生效。
                from common.L3_0_base.config.config_router import load_yaml_config
                self._gov_cfg_cache = (load_yaml_config("unified_training") or {}).get("checkpoint_governance") or {}
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_gov_config 执行失败: %s", e)
                self._gov_cfg_cache = {}
        return self._gov_cfg_cache

    @staticmethod
    def _ckpt_step(p: Path) -> int:
        """从 step_00000008.pt 解析步数（失败回退 0）"""
        try:
            return int(p.stem.split("_")[1])
        except Exception as e:
            logger.warning("_ckpt_step 执行失败: %s", e)
            return 0

    def _govern_checkpoints(self, ckpt_dir: Path, name: str, step: int,
                            loss: Optional[float], ckpt_file: Path) -> None:
        """业界标准双轨治理：
          1. 滚动保留最近 keep_latest 个 step_*.pt（旧的删除，防累积）
          2. 里程碑归档：loss 创新低 / 每 archive_interval 个检查点 → milestone_*.pt
             （单独保留，滚动删除最旧，防 best 单一化）
        L8：任一环节失败仅 warning，不阻塞检查点保存。
        """
        try:
            gov = self._gov_config()
            if not bool(gov.get("enabled", True)):
                return
            # ── 1. 滚动保留最近 N ──
            keep = max(1, int(gov.get("keep_latest", 10)))
            files = sorted(ckpt_dir.glob("step_*.pt"), key=self._ckpt_step,
                           reverse=True)
            for f in files[keep:]:
                f.unlink(missing_ok=True)
                logger.info("检查点滚动清理: %s (保留最近 %d)", f.name, keep)

            # ── 2. 里程碑归档（best / 周期）──
            mode = gov.get("milestone_mode", "best")
            if mode != "off" and loss is not None:
                hist = self.metadata.setdefault("checkpoints", {}).get(name, [])
                # 历史最低 loss（排除本次记录：save_checkpoint 已先 append 本次）
                prev = [c for c in hist if int(c.get("step", -1)) != step]
                best_loss = min(
                    (float(c.get("loss")) for c in prev
                     if c.get("loss") is not None),
                    default=float("inf"))
                mkeep = max(1, int(gov.get("milestone_keep", 5)))
                aint = max(1, int(gov.get("archive_interval", 10)))
                n_ckpt = sum(1 for c in hist if int(c.get("step", 0)) <= step)
                if float(loss) < best_loss or n_ckpt % aint == 0:
                    mdir = ckpt_dir.parent / f"{name}_milestones"
                    mdir.mkdir(parents=True, exist_ok=True)
                    mfile = mdir / f"milestone_{step:08d}.pt"
                    if not mfile.exists():   # 同一 step 不重复归档
                        import shutil
                        shutil.copy2(str(ckpt_file), str(mfile))
                        logger.info("检查点里程碑归档: %s (loss=%s)",
                                    mfile.name, loss)
                    mfiles = sorted(mdir.glob("milestone_*.pt"),
                                    key=self._ckpt_step, reverse=True)
                    for mf in mfiles[mkeep:]:
                        mf.unlink(missing_ok=True)

            # ── 3. 同步 metadata（过滤已被滚动删除的文件记录）──
            hist = self.metadata.setdefault("checkpoints", {}).get(name, [])
            alive = [c for c in hist if Path(c["path"]).exists()]
            if len(alive) != len(hist):
                self.metadata["checkpoints"][name] = alive
                self._save_metadata()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("检查点治理降级(不阻塞保存): %s", e)

    def load_checkpoint(self, name: str, step: Optional[int] = None) -> Optional[Dict]:
        """加载训练检查点"""
        import torch

        ckpts = self.metadata.get('checkpoints', {}).get(name, [])
        if not ckpts:
            return None

        if step is None:
            ckpt_meta = ckpts[0]
        else:
            ckpt_meta = next((c for c in ckpts if c['step'] == step), None)
            if ckpt_meta is None:
                return None

        ckpt_file = Path(ckpt_meta['path'])
        if not ckpt_file.exists():
            return None

        try:
            ckpt = torch.load(str(ckpt_file), map_location='cpu', weights_only=False)
            logger.info("load_checkpoint(%s): step=%d", name, ckpt.get('step'))
            return ckpt
        except Exception as e:
            logger.error("加载检查点失败 %s: %s", name, e)
            return None

    # ---------- 状态信息 ----------
    def get_storage_info(self) -> dict:
        """获取存储信息"""
        ckpt_count = sum(len(v) for v in self.metadata.get('checkpoints', {}).values())
        return {
            'base_path': str(self.base_path),
            'version': self.metadata['version'],
            'created': self.metadata['created'],
            'last_saved': self.metadata['last_saved'],
            'weights_count': len(self.metadata['weights']),
            'params_count': len(self.metadata['params']),
            'data_count': len(self.metadata['data']),
            'checkpoints_count': ckpt_count,
            'snapshots_count': len(self.list_snapshots()),
            'weights_path': str(self.weights_path),
            'checkpoints_path': str(self.checkpoints_path),
        }
