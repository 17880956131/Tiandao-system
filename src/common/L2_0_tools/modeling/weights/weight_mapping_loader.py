# -*- coding: utf-8 -*-
"""权重映射加载器 — 根据配置文件将第三方模型权重映射到天道模型

功能：
1. 读取参数名映射配置（YAML）
2. 执行参数名替换
3. 处理维度不匹配（调用CrossArchitectureProjection）
4. 验证加载结果
5. 支持部分加载和严格模式

日期: 2026-09-15
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from common.L2_0_tools.modeling.weights.cross_architecture_projection import CrossArchitectureProjection

_logger = logging.getLogger("WeightMappingLoader")


class WeightMappingLoader:
    """权重映射加载器 — 将第三方模型权重映射到天道模型"""

    def __init__(self, mapping_config_path: str, target_dim: int = 1024):
        """初始化权重映射加载器

        Args:
            mapping_config_path: 映射配置文件路径（YAML）
            target_dim: 目标模型hidden_dim，用于CrossArchitectureProjection
        """
        self.config_path = Path(mapping_config_path)
        self.config = self._load_config()
        self.parameter_mapping = self.config.get("parameter_mapping", {})
        self.dimension_projection = self.config.get("dimension_projection", {})
        self.loading_strategy = self.config.get("loading_strategy", {})
        self.validation = self.config.get("validation", {})
        # [P415] 层折叠配置（24层源 → N层目标：sample采样/merge平均合并）
        self.layer_folding = self.config.get("layer_folding", {})
        self._folding_report = None

        # 初始化跨架构投影层
        self.cross_arch_proj = CrossArchitectureProjection(target_dim=target_dim)

        # 统计
        self.stats = {
            "total_source_params": 0,
            "matched_params": 0,
            "missing_params": 0,
            "projected_params": 0,
            "skipped_params": 0,
        }

    def _load_config(self) -> Dict[str, Any]:
        """加载映射配置"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"映射配置文件不存在: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        _logger.info(f"加载映射配置: {self.config_path.name}")
        return config

    def _map_parameter_name(self, source_name: str, layer_idx: Optional[int] = None) -> Optional[str]:
        """将源模型参数名映射到目标模型参数名

        Args:
            source_name: 源模型参数名
            layer_idx: 层索引（如果参数名中包含层索引）

        Returns:
            目标模型参数名，如果无法映射则返回None
        """
        # 尝试直接匹配
        if source_name in self.parameter_mapping:
            target = self.parameter_mapping[source_name]
            if "{i}" in target and layer_idx is not None:
                target = target.replace("{i}", str(layer_idx))
            return target

        # 尝试模式匹配（包含{i}的模式）
        for source_pattern, target_pattern in self.parameter_mapping.items():
            if "{i}" in source_pattern:
                # 构建正则表达式
                regex_pattern = source_pattern.replace("{i}", r"(\d+)")
                regex_pattern = regex_pattern.replace(".", r"\.")
                match = re.match(regex_pattern, source_name)
                if match:
                    layer_idx = int(match.group(1))
                    target = target_pattern.replace("{i}", str(layer_idx))
                    return target

        return None

    def _extract_layer_idx(self, param_name: str) -> Optional[int]:
        """从参数名中提取层索引"""
        match = re.search(r"layers\.(\d+)\.", param_name)
        if match:
            return int(match.group(1))
        return None

    # ══════════════════════════════════════════════════════════════
    # [P415] 层折叠：24层源权重 → N层目标模型（sample/merge/interpolate）
    # 全脑模型是循环+扩层机制，第三方权重先折叠扩散到自适应分配的层数
    # ══════════════════════════════════════════════════════════════

    _SRC_LAYER_RE = re.compile(
        r"(?:model\.layers\.|blk\.|layers\.core_encoder\.|layers\.)(\d+)"
    )

    @staticmethod
    def _replace_layer_idx(name: str, new_idx: int) -> str:
        """替换参数名中的第一个层索引（支持多种前缀格式）"""
        return WeightMappingLoader._SRC_LAYER_RE.sub(
            lambda m: m.group(0)[: m.start(1) - m.start(0)] + str(new_idx),
            name, count=1,
        )

    def _count_source_layers(self, source_sd: Dict[str, torch.Tensor]) -> int:
        """统计源模型层数（从层参数名推断）"""
        max_idx = -1
        for name in source_sd:
            m = self._SRC_LAYER_RE.search(name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1 if max_idx >= 0 else 0

    def _count_target_layers(self, target_sd: Dict[str, torch.Tensor]) -> int:
        """统计目标模型层数"""
        max_idx = -1
        for name in target_sd:
            m = re.search(r"layers\.(\d+)\.", name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1 if max_idx >= 0 else 0

    def _fold_source_layers(
        self,
        source_sd: Dict[str, torch.Tensor],
        target_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """将源模型层权重折叠到目标层数（配置化策略）

        策略（layer_folding.strategy）:
            sample:      均匀采样（保首尾层），tgt_i ← src round(i*(S-1)/(T-1))
            merge:       均分块平均，tgt_i ← mean(src[块))
            interpolate: 块内首尾线性插值（保留过渡信息）

        Args:
            source_sd: 源状态字典
            target_sd: 目标模型状态字典

        Returns:
            折叠后的源状态字典（层索引已重映射）
        """
        src_layers = self._count_source_layers(source_sd)
        tgt_layers = self._count_target_layers(target_sd)

        if src_layers <= tgt_layers or tgt_layers == 0:
            return source_sd  # 无需折叠

        strategy = self.layer_folding.get("strategy", "sample")
        src_layers_real = max(src_layers, 2)
        tgt_layers_real = max(tgt_layers, 1)

        # 1. 构建层映射：tgt_idx -> 源层索引列表
        layer_map: Dict[int, List[int]] = {}
        if strategy == "merge":
            for t in range(tgt_layers_real):
                lo = t * src_layers_real // tgt_layers_real
                hi = max(lo + 1, (t + 1) * src_layers_real // tgt_layers_real)
                layer_map[t] = list(range(lo, min(hi, src_layers_real)))
        elif strategy == "interpolate":
            # 每组取首层+末层，权重线性 t
            for t in range(tgt_layers_real):
                a = t * (src_layers_real - 1) // max(1, tgt_layers_real - 1)
                b = min(a + 1, src_layers_real - 1)
                layer_map[t] = [a, b]
        else:  # sample
            for t in range(tgt_layers_real):
                idx = round(t * (src_layers_real - 1) / max(1, tgt_layers_real - 1))
                layer_map[t] = [min(idx, src_layers_real - 1)]

        # 2. 聚合源张量
        folded_sd: Dict[str, torch.Tensor] = {}
        agg: Dict[str, List[torch.Tensor]] = {}
        # interpolate 辅助：{tgt_idx: {param_key: [tensors...]}}
        interp_buf: Dict[int, Dict[str, List[torch.Tensor]]] = {}
        # 组内 t 权重（interpolate）：按组内位置比例
        interp_t: Dict[int, float] = {}

        for name, tensor in source_sd.items():
            m = self._SRC_LAYER_RE.search(name)
            if not m:
                folded_sd[name] = tensor  # 非层参数（embedding/norm/lm_head）原样
                continue
            src_idx = int(m.group(1))
            # 找该源层映射到的目标层
            tgt_idx = None
            for t, src_idxs in layer_map.items():
                if src_idx in src_idxs:
                    tgt_idx = t
                    break
            if tgt_idx is None:
                continue  # 该源层未被使用
            new_name = self._replace_layer_idx(name, tgt_idx)

            if strategy == "merge":
                # 平均聚合：同一目标层的多个源张量累积
                agg.setdefault(new_name, []).append(tensor)
            elif strategy == "interpolate":
                src_list = layer_map[tgt_idx]
                if len(src_list) >= 2:
                    # 组内层：与首层做线性插值
                    interp_buf.setdefault(tgt_idx, {}).setdefault(
                        new_name, []
                    ).append(tensor)
                    if tgt_idx not in interp_t:
                        a = src_list[0]
                        b = src_list[-1]
                        t_frac = (src_idx - a) / max(1.0, b - a) if b > a else 0.5
                        interp_t[tgt_idx] = t_frac
            else:  # sample
                folded_sd[new_name] = tensor

        # merge 平均
        if strategy == "merge":
            for new_name, tensors in agg.items():
                stacked = torch.stack(tensors)
                folded_sd[new_name] = stacked.mean(dim=0)

        # interpolate：首层（原样放入 folded_sd）→ 与组内其他层插值后覆盖
        if strategy == "interpolate":
            for tgt_idx, param_buf in interp_buf.items():
                src_list = layer_map[tgt_idx]
                a = src_list[0]
                t_frac = interp_t.get(tgt_idx, 0.5)
                for new_name, tensors in param_buf.items():
                    if not tensors:
                        continue
                    second = tensors[0]
                    # 找到首层原参数名（层号 a）再取张量
                    base_name = re.sub(
                        r"(?:model\.layers\.|blk\.|layers\.core_encoder\.|layers\.)(\d+)",
                        lambda mm: mm.group(0)[: mm.start(1) - mm.start(0)] + str(a),
                        new_name, count=1,
                    )
                    if base_name in folded_sd:
                        first = folded_sd[base_name]
                        folded_sd[new_name] = (1.0 - t_frac) * first + t_frac * second
                        del folded_sd[base_name]  # 用插值结果覆盖
                    else:
                        folded_sd[new_name] = second

        self._folding_report = {
            "enabled": True,
            "strategy": strategy,
            "source_layers": src_layers,
            "target_layers": tgt_layers,
            "folded_params": sum(len(v) for v in layer_map.values()),
            "layer_map": layer_map,
        }
        _logger.info(
            "[P415] 层折叠: %d层→%d层 (strategy=%s)",
            src_layers, tgt_layers, strategy,
        )
        return folded_sd

    def get_folding_report(self) -> Optional[Dict[str, Any]]:
        """返回层折叠报告"""
        return self._folding_report

    def load_weights(
        self,
        source_state_dict: Dict[str, torch.Tensor],
        target_model: torch.nn.Module,
        device: str = "cpu",
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """将源模型权重加载到目标模型

        Args:
            source_state_dict: 源模型状态字典
            target_model: 目标模型
            device: 设备

        Returns:
            (更新后的目标模型状态字典, 加载报告)
        """
        target_state_dict = target_model.state_dict()
        report = {
            "matched": [],
            "missing": [],
            "projected": [],
            "skipped": [],
            "shape_mismatch": [],
        }

        # [P415] 层折叠：源层数 > 目标层数时先折叠（配置化策略）
        if self.layer_folding.get("enabled", False):
            source_state_dict = self._fold_source_layers(source_state_dict, target_state_dict)

        self.stats["total_source_params"] = len(source_state_dict)

        # 1. 参数名映射和加载
        for source_name, source_tensor in source_state_dict.items():
            # 优先直接匹配：如果源参数名已在目标模型中，直接使用
            if source_name in target_state_dict:
                target_name = source_name
            else:
                # 否则通过映射配置转换
                layer_idx = self._extract_layer_idx(source_name)
                target_name = self._map_parameter_name(source_name, layer_idx)

            if target_name is None:
                if self.loading_strategy.get("skip_unknown", True):
                    report["skipped"].append(source_name)
                    self.stats["skipped_params"] += 1
                    continue
                else:
                    report["missing"].append(source_name)
                    self.stats["missing_params"] += 1
                    continue

            if target_name not in target_state_dict:
                report["missing"].append(f"{source_name} -> {target_name} (目标不存在)")
                self.stats["missing_params"] += 1
                continue

            target_tensor = target_state_dict[target_name]

            # 2. 形状检查
            if source_tensor.shape == target_tensor.shape:
                # 形状一致，直接复制
                target_state_dict[target_name] = source_tensor.to(device)
                report["matched"].append(f"{source_name} -> {target_name}")
                self.stats["matched_params"] += 1
            else:
                # 形状不一致，尝试维度投影
                if self.dimension_projection.get("enabled", False):
                    projected = self._project_dimension(source_tensor, target_tensor.shape)
                    if projected is not None:
                        target_state_dict[target_name] = projected.to(device)
                        report["projected"].append(
                            f"{source_name} {list(source_tensor.shape)} -> {target_name} {list(target_tensor.shape)}"
                        )
                        self.stats["projected_params"] += 1
                        self.stats["matched_params"] += 1
                    else:
                        report["shape_mismatch"].append(
                            f"{source_name} {list(source_tensor.shape)} != {target_name} {list(target_tensor.shape)}"
                        )
                else:
                    report["shape_mismatch"].append(
                        f"{source_name} {list(source_tensor.shape)} != {target_name} {list(target_tensor.shape)}"
                    )

        # 3. 验证
        if self.validation.get("report_missing", True):
            target_param_names = set(target_state_dict.keys())
            loaded_param_names = set()
            for item in report["matched"] + report["projected"]:
                if "->" in item:
                    loaded_name = item.split("->")[-1].strip().split(" ")[0]
                    loaded_param_names.add(loaded_name)

            missing_in_target = target_param_names - loaded_param_names
            if missing_in_target:
                report["target_not_loaded"] = list(missing_in_target)[:20]  # 只记录前20个

        _logger.info(
            f"权重加载完成: 匹配={self.stats['matched_params']}, "
            f"投影={self.stats['projected_params']}, "
            f"缺失={self.stats['missing_params']}, "
            f"跳过={self.stats['skipped_params']}"
        )

        return target_state_dict, report

    def _project_dimension(
        self, source_tensor: torch.Tensor, target_shape: torch.Size
    ) -> Optional[torch.Tensor]:
        """维度投影 — 使用CrossArchitectureProjection处理形状不匹配的参数

        Args:
            source_tensor: 源张量
            target_shape: 目标形状

        Returns:
            投影后的张量，如果无法投影则返回None
        """
        try:
            # 使用CrossArchitectureProjection进行投影
            projected = self.cross_arch_proj.project_weight(
                source_tensor,
                target_shape,
                param_suffix="weight_mapping",
            )
            if projected is not None:
                return projected.detach()
        except Exception as e:
            _logger.warning(f"CrossArchitectureProjection失败，使用备用投影: {e}")

        # 备用：简单的线性投影
        # 对于权重矩阵 [out_features, in_features]，只投影out_features维度
        if source_tensor.dim() == 2 and target_shape[0] != source_tensor.shape[0]:
            source_out = source_tensor.shape[0]
            target_out = target_shape[0]

            projection = torch.nn.Linear(source_out, target_out, bias=False)
            torch.nn.init.kaiming_uniform_(projection.weight, a=5 ** 0.5)
            projected = projection.weight @ source_tensor
            return projected.detach()

        # 对于1D张量（bias, norm），直接截断或填充
        if source_tensor.dim() == 1:
            if target_shape[0] > source_tensor.shape[0]:
                padded = torch.zeros(target_shape)
                padded[:source_tensor.shape[0]] = source_tensor
                return padded
            else:
                return source_tensor[:target_shape[0]]

        return None

    def _convert_gguf_param_names(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """转换GGUF加载后的参数名为当前FourHeadLanguageModel格式

        GGUF格式(pretrained_inject输出):
          layers.embedding.weight -> embedding.weight
          layers.core_encoder.0.norm1.weight -> layers.0.norm1.weight
          layers.core_encoder.0.fha._inner.W_Q.weight -> layers.0.W_Q.weight
          layers.core_encoder.0.ff1.weight -> layers.0.up_proj.weight
          layers.core_encoder.0.ff2.weight -> layers.0.down_proj.weight

        Args:
            state_dict: 原始state_dict

        Returns:
            转换后的state_dict
        """
        converted = {}
        for name, tensor in state_dict.items():
            new_name = name

            # 移除layers.前缀（embedding）
            if new_name.startswith("layers.embedding."):
                new_name = new_name.replace("layers.embedding.", "embedding.", 1)

            # 移除core_encoder.和fha._inner.中间层
            elif ".core_encoder." in new_name:
                # layers.core_encoder.0.fha._inner.W_Q.weight -> layers.0.W_Q.weight
                new_name = new_name.replace(".core_encoder.", ".")
                new_name = new_name.replace(".fha._inner.", ".")

                # ff1 -> up_proj, ff2 -> down_proj
                new_name = new_name.replace(".ff1.weight", ".up_proj.weight")
                new_name = new_name.replace(".ff2.weight", ".down_proj.weight")

            converted[new_name] = tensor

        return converted

    def load_from_file(
        self,
        weights_path: str,
        target_model: torch.nn.Module,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """从文件加载权重并映射到目标模型（支持GGUF/safetensors/PyTorch）

        Args:
            weights_path: 权重文件路径
            target_model: 目标模型
            device: 设备

        Returns:
            加载报告
        """
        # 1. 检测格式并加载state_dict
        try:
            source_state_dict = load_weights_from_file(weights_path, device)
        except Exception as e:
            return {
                "status": "load_failed",
                "error": str(e),
                "weights_path": weights_path,
            }

        # 1.5 GGUF参数名转换（pretrained_inject输出旧格式，需转为当前模型格式）
        fmt = detect_weight_format(weights_path)
        if fmt == "gguf":
            source_state_dict = self._convert_gguf_param_names(source_state_dict)

        # 2. 参数名映射和加载
        updated_state_dict, report = self.load_weights(
            source_state_dict, target_model, device
        )

        # 3. 应用到模型
        try:
            target_model.load_state_dict(updated_state_dict, strict=False)
            report["status"] = "loaded"
            report["weights_path"] = weights_path
            report["format"] = detect_weight_format(weights_path)
        except Exception as e:
            report["status"] = "apply_failed"
            report["error"] = str(e)

        return report

    def get_stats(self) -> Dict[str, int]:
        """获取加载统计"""
        return self.stats.copy()


def detect_weight_format(weights_path: str) -> str:
    """自动检测权重文件格式

    Args:
        weights_path: 权重文件路径

    Returns:
        格式标识: gguf / safetensors / pytorch / unknown
    """
    path = Path(weights_path)
    suffix = path.suffix.lower()

    if suffix == ".gguf":
        return "gguf"
    elif suffix == ".safetensors":
        return "safetensors"
    elif suffix in (".pt", ".pth", ".bin", ".ckpt"):
        # 进一步检查是否是safetensors伪装
        try:
            with open(path, "rb") as f:
                header = f.read(8)
                if header[:7] == b"\x07\x00\x00\x00\x00\x00\x00":
                    return "safetensors"
        except Exception as e:
            _logger.warning("detect_weight_format 操作失败: %s", e)
        return "pytorch"
    return "unknown"


def load_weights_from_file(weights_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """统一权重文件加载器 — 支持GGUF/safetensors/PyTorch

    Args:
        weights_path: 权重文件路径
        device: 目标设备

    Returns:
        state_dict: 参数名 -> 张量
    """
    fmt = detect_weight_format(weights_path)
    _logger.info(f"检测到权重格式: {fmt}, 文件: {Path(weights_path).name}")

    if fmt == "gguf":
        return _load_gguf_weights(weights_path, device)
    elif fmt == "safetensors":
        return _load_safetensors_weights(weights_path, device)
    elif fmt == "pytorch":
        return _load_pytorch_weights(weights_path, device)
    else:
        raise ValueError(f"不支持的权重格式: {weights_path}")


def _load_gguf_weights(weights_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """加载GGUF格式权重 — 复用pretrained_inject.gguf_to_state_dict

    Args:
        weights_path: GGUF文件路径
        device: 目标设备

    Returns:
        state_dict: 参数名 -> float32张量
    """
    try:
        from common.L2_0_tools.seeds.pretrained_inject import gguf_to_state_dict
    except Exception as _imp_err:
        # [P348-P0C] 放宽异常面：除 ImportError 外，子模块导入期的 NameError/AttributeError
        # 也应降级到回退路径，避免"导入失败即全局不可用"（L8 零回归）。
        _logger.warning(f"pretrained_inject 导入失败，降级回退读取: {_imp_err}")
        return _load_gguf_fallback(weights_path, device)

    state_dict, config, vocab, quant_format, fingerprint = gguf_to_state_dict(weights_path)

    # 移动到目标设备
    result = {}
    for name, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            result[name] = tensor.to(device)
        else:
            result[name] = torch.tensor(tensor, dtype=torch.float32, device=device)

    _logger.info(
        f"GGUF加载完成: {len(result)} 个张量, 量化={quant_format}, "
        f"架构={fingerprint.get('arch_family', '?')}"
    )
    return result


def _load_gguf_fallback(weights_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """GGUF加载回退方案 — 直接读取，不反量化（仅用于调试）"""
    import numpy as np
    try:
        from gguf import GGUFReader
    except ImportError:
        raise ImportError("gguf库未安装，无法加载GGUF格式权重")

    reader = GGUFReader(weights_path)
    state_dict = {}

    for tensor in reader.tensors:
        name = tensor.name
        data = tensor.data

        # 量化类型尝试反量化
        if data.dtype in (np.uint8, np.uint16):
            try:
                from gguf import dequantize
                qtype = tensor.tensor_type
                # [P556] 修复：dequantize 需 ndarray（tensor.data），传 tensor 对象
                # 导致量化张量（Q4_0/Q8_0）反量化全部失败被跳过
                data = dequantize(np.asarray(tensor.data), qtype)
            except Exception:
                _logger.warning(f"无法反量化张量: {name}, dtype={data.dtype}, 跳过")
                continue

        if isinstance(data, np.ndarray):
            state_dict[name] = torch.from_numpy(data.astype(np.float32)).to(device)
        else:
            state_dict[name] = torch.tensor(data, dtype=torch.float32, device=device)

    _logger.info(f"GGUF回退加载完成: {len(state_dict)} 个张量")
    return state_dict


def _load_safetensors_weights(weights_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """加载safetensors格式权重"""
    try:
        from safetensors import safe_open
    except ImportError:
        raise ImportError("safetensors库未安装")

    state_dict = {}
    with safe_open(weights_path, framework="pt", device=device) as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)
    return state_dict


def _load_pytorch_weights(weights_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """加载PyTorch格式权重"""
    data = torch.load(weights_path, map_location=device, weights_only=False)

    # 处理checkpoint格式
    if isinstance(data, dict):
        if "state_dict" in data:
            return data["state_dict"]
        elif "model" in data:
            return data["model"]
    return data


def load_third_party_weights(
    model: torch.nn.Module,
    weights_path: str,
    mapping_config_path: str,
    device: str = "cpu",
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """便捷函数：加载第三方模型权重到天道模型

    支持格式: GGUF / safetensors / PyTorch(.pt/.pth/.bin)

    Args:
        model: 目标模型
        weights_path: 第三方权重文件路径
        mapping_config_path: 映射配置文件路径
        device: 设备

    Returns:
        (加载权重后的模型, 加载报告)
    """
    # 统一加载源权重（自动检测格式）
    source_state_dict = load_weights_from_file(weights_path, device="cpu")

    # 创建映射加载器
    loader = WeightMappingLoader(mapping_config_path)

    # 执行映射和加载
    target_state_dict, report = loader.load_weights(source_state_dict, model, device)

    # 加载到模型
    model.load_state_dict(target_state_dict, strict=False)

    return model, report
