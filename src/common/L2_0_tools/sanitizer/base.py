#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清洗器模块
清洗原始权重,参数和词表
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('Sanitizer')


class L2DataSanitizer(ToolBase):
    """清洗器类
    清洗原始权重,参数和词表
    """

    def __init__(self):
        """初始化清洗器"""
        self.logger = logging.getLogger('Sanitizer')
        self.logger.info("初始化清洗器")

    def sanitize_weights(self, raw_weights_dir: str) -> Dict[str, np.ndarray]:
        """清洗原始权重

        Args:
          raw_weights_dir: 原始权重目录

        Returns:
          清洗后的权重
        """
        self.logger.info("清洗原始权重")

        cleaned_weights = {}
        raw_weights_dir = Path(raw_weights_dir)

        try:
            for weight_file in raw_weights_dir.glob("*.npy"):
                # 加载权重
                weight = np.load(weight_file)

                # 清洗权重
                # 1. 移除NaN和Inf值
                weight = np.nan_to_num(weight)

                # 2. 转换数据类型
                weight = weight.astype(np.float32)

                # 3. 重命名层名
                original_name = weight_file.stem
                new_name = self._rename_layer(original_name)

                # 4. 移除不兼容的层
                if not self._is_compatible_layer(new_name):
                    self.logger.info("移除不兼容的层: %s", new_name)
                    continue

                cleaned_weights[new_name] = weight

            self.logger.info("清洗了 %s 个权重", len(cleaned_weights))
        except Exception as e:
            self.logger.error("清洗权重失败: %s", e)

        return cleaned_weights

    def sanitize_params(self, raw_params_file: str) -> Dict[str, Any]:
        """清洗原始参数

        Args:
          raw_params_file: 原始参数文件

        Returns:
          清洗后的参数
        """
        self.logger.info("清洗原始参数")

        cleaned_params = {}

        try:
            # 加载参数
            with open(raw_params_file, 'r') as f:
                raw_params = json.load(f)

            # 清洗参数
            # 1. 重映射配置项
            cleaned_params = self._remap_params(raw_params)

            self.logger.info("清洗参数完成")
        except Exception as e:
            self.logger.error("清洗参数失败: %s", e)

        return cleaned_params

    def sanitize_vocab(self, raw_vocab_dir: str) -> Dict[str, int]:
        """清洗原始词表

        Args:
          raw_vocab_dir: 原始词表目录

        Returns:
          清洗后的词表
        """
        self.logger.info("清洗原始词表")

        cleaned_vocab = {}
        raw_vocab_dir = Path(raw_vocab_dir)

        try:
            # 查找词表文件
            vocab_files = list(raw_vocab_dir.glob("*vocab*"))
            if vocab_files:
                for vocab_file in vocab_files:
                    if vocab_file.suffix == '.txt':
                        # 读取词表
                        with open(vocab_file, 'r', encoding='utf-8') as f:
                            for i, line in enumerate(f):
                                token = line.strip()
                                if token:
                                    cleaned_vocab[token] = i
                        break

            self.logger.info("清洗了 %s 个词", len(cleaned_vocab))
        except Exception as e:
            self.logger.error("清洗词表失败: %s", e)

        return cleaned_vocab

    def _rename_layer(self, layer_name: str) -> str:
        """重命名层名

        Args:
          layer_name: 原始层名

        Returns:
          新层名
        """
        # 这里实现层名重命名逻辑
        # 例如:transformer_h_0_attn_c_attn -> attention.qkv
        new_name = layer_name

        # 示例重命名规则
        if 'transformer_h' in new_name:
            new_name = new_name.replace('transformer_h_', 'decoder.layers.')
        if 'attn_c_attn' in new_name:
            new_name = new_name.replace('attn_c_attn', 'attn.qkv')
        if 'attn_c_proj' in new_name:
            new_name = new_name.replace('attn_c_proj', 'attn.out_proj')
        if 'mlp_c_fc1' in new_name:
            new_name = new_name.replace('mlp_c_fc1', 'mlp.fc1')
        if 'mlp_c_fc2' in new_name:
            new_name = new_name.replace('mlp_c_fc2', 'mlp.fc2')

        return new_name

    def _is_compatible_layer(self, layer_name: str) -> bool:
        """检查层是否兼容

        Args:
          layer_name: 层名

        Returns:
          是否兼容
        """
        # 移除不兼容的层
        incompatible_prefixes = ['cls_', 'qa_outputs', 'pooler']
        for prefix in incompatible_prefixes:
            if layer_name.startswith(prefix):
                return False
        return True

    def _remap_params(self, raw_params: Dict[str, Any]) -> Dict[str, Any]:
        """重映射参数

        Args:
          raw_params: 原始参数

        Returns:
          重映射后的参数
        """
        # 这里实现参数重映射逻辑
        cleaned_params = {}

        # 保留重要参数
        important_params = ['hidden_size', 'num_hidden_layers',
                            'num_attention_heads', 'vocab_size']
        for param in important_params:
            if param in raw_params:
                cleaned_params[param] = raw_params[param]

        # 添加默认参数
        default_params = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100
        }
        for param, value in default_params.items():
            if param not in cleaned_params:
                cleaned_params[param] = value

        return cleaned_params

    def save_cleaned_weights(self, cleaned_weights: Dict[str, np.ndarray], output_dir: str):
        """保存清洗后的权重

        Args:
          cleaned_weights: 清洗后的权重
          output_dir: 输出目录
        """
        self.logger.info("保存清洗后的权重")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        for name, weight in cleaned_weights.items():
            weight_file = output_dir / f"{name.replace('.', '_')}.npy"
            np.save(weight_file, weight)

        self.logger.info("保存了 %s 个权重", len(cleaned_weights))

    def save_cleaned_params(self, cleaned_params: Dict[str, Any], output_dir: str):
        """保存清洗后的参数

        Args:
          cleaned_params: 清洗后的参数
          output_dir: 输出目录
        """
        self.logger.info("保存清洗后的参数")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        params_file = output_dir / "config.json"
        with open(params_file, 'w') as f:
            json.dump(cleaned_params, f, indent=2)

        self.logger.info("保存参数完成")

    def save_cleaned_vocab(self, cleaned_vocab: Dict[str, int], output_dir: str):
        """保存清洗后的词表

        Args:
          cleaned_vocab: 清洗后的词表
          output_dir: 输出目录
        """
        self.logger.info("保存清洗后的词表")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        vocab_file = output_dir / "vocab.txt"
        with open(vocab_file, 'w', encoding='utf-8') as f:
            for token, idx in cleaned_vocab.items():
                f.write(f"{token}\n")

        self.logger.info("保存了 %s 个词", len(cleaned_vocab))


    # ── P308: .pt格式支持 ──

    def sanitize_weights_from_pt(self, pt_file_path: str) -> Dict[str, np.ndarray]:
        """从.pt文件清洗权重"""
        import torch
        self.logger.info("从.pt文件清洗权重: %s", pt_file_path)
        cleaned_weights = {}
        try:
            ckpt = torch.load(pt_file_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                state_dict = ckpt
            elif hasattr(ckpt, "state_dict"):
                state_dict = ckpt.state_dict()
            else:
                return cleaned_weights
            for name, tensor in state_dict.items():
                if isinstance(tensor, torch.Tensor):
                    arr = tensor.cpu().numpy()
                elif isinstance(tensor, np.ndarray):
                    arr = tensor
                elif isinstance(tensor, list):
                    arr = np.array(tensor)
                else:
                    continue
                arr = self._clean_tensor(arr)
                new_name = self._rename_layer(name)
                if not self._is_compatible_layer(new_name):
                    continue
                cleaned_weights[new_name] = arr
            self.logger.info("从.pt清洗了 %d 个权重", len(cleaned_weights))
        except Exception as e:
            self.logger.error("从.pt清洗权重失败: %s", e)
        return cleaned_weights

    def sanitize_weights_from_pt_dir(self, pt_dir: str) -> Dict[str, np.ndarray]:
        """从目录清洗所有.pt文件（支持分片合并）"""
        self.logger.info("从目录清洗.pt文件: %s", pt_dir)
        pt_dir = Path(pt_dir)
        all_weights = {}
        component_files = {}
        for pt_file in pt_dir.glob("*.pt"):
            name = pt_file.stem.replace("component_", "")
            if "__part" in name:
                base_name = name.split("__part")[0]
                if base_name not in component_files:
                    component_files[base_name] = []
                component_files[base_name].append(pt_file)
            else:
                component_files[name] = [pt_file]
        for comp_name, files in component_files.items():
            for pt_file in sorted(files):
                weights = self.sanitize_weights_from_pt(str(pt_file))
                all_weights.update(weights)
        self.logger.info("从目录清洗合并了 %d 个权重", len(all_weights))
        return all_weights

    def _clean_tensor(self, arr: np.ndarray) -> np.ndarray:
        """清洗单个张量"""
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = arr.astype(np.float32)
        return arr

    def detect_dead_neurons(self, weights: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """检测死神经元"""
        report = {
            "total_layers": len(weights),
            "total_params": 0,
            "dead_params": 0,
            "dead_layers": [],
            "layer_stats": {},
        }
        for name, arr in weights.items():
            total = arr.size
            dead = np.sum(arr == 0)
            dead_ratio = dead / total if total > 0 else 0
            report["total_params"] += total
            report["dead_params"] += dead
            if dead_ratio > 0.5:
                report["dead_layers"].append({"name": name, "shape": list(arr.shape), "dead_ratio": float(dead_ratio)})
            report["layer_stats"][name] = {
                "shape": list(arr.shape),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "dead_ratio": float(dead_ratio),
            }
        report["overall_dead_ratio"] = report["dead_params"] / report["total_params"] if report["total_params"] > 0 else 0
        return report


def create_sanitizer() -> L2DataSanitizer:
    """创建清洗器

    Returns:
      清洗器实例
    """
    return L2DataSanitizer()  # [修复 2026-08-17 代码内部死引用专项] Sanitizer → L2DataSanitizer


if __name__ == "__main__":
    # 测试清洗器
    import argparse

    parser = argparse.ArgumentParser(description='清洗器测试')
    parser.add_argument('--raw_weights_dir', type=str,
                        required=True, help='原始权重目录')
    parser.add_argument('--raw_params_file', type=str,
                        required=True, help='原始参数文件')
    parser.add_argument('--raw_vocab_dir', type=str,
                        required=True, help='原始词表目录')
    parser.add_argument('--output_dir', type=str,
                        default='processed', help='输出目录')

    args = parser.parse_args()

    sanitizer = create_sanitizer()

    # 清洗权重
    cleaned_weights = sanitizer.sanitize_weights(args.raw_weights_dir)
    sanitizer.save_cleaned_weights(
        cleaned_weights, os.path.join(args.output_dir, 'cleaned_weights'))

    # 清洗参数
    cleaned_params = sanitizer.sanitize_params(args.raw_params_file)
    sanitizer.save_cleaned_params(
        cleaned_params, os.path.join(args.output_dir, 'cleaned_params'))

    # 清洗词表
    cleaned_vocab = sanitizer.sanitize_vocab(args.raw_vocab_dir)
    sanitizer.save_cleaned_vocab(
        cleaned_vocab, os.path.join(args.output_dir, 'cleaned_vocab'))

    print("清洗完成!")

