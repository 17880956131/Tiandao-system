# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道视觉感知引擎 — 参考 Tesseract OCR (Google/HP, Apache 2.0) 核心架构

Tesseract 核心可迁移设计模式 (C++ → Python):

1. CTC Beam Search (recodebeam.cpp: RecodeBeamSearch)
   - WFST字典约束 + 字符级Beam搜索
   - beam_width限制候选数量, 字典打分 = dict_ratio * log(p_dict)
   - 空字符(null_char)处理: skip空+继续推进
   - Tiandao: CTCSequenceAligner — 画图序列到矢量轨迹的CTC对齐

2. Otsu 自适应二值化 (otsuthr.cpp: OtsuThreshold)
   - 自动计算全局最优阈值: 最大化类间方差 σ²_between = w0·w1·(μ0-μ1)²
   - 支持分块自适应: 对每个tile独立计算Otsu → 插值平滑
   - Tiandao: AdaptiveOtsuFilter — 感知图像的自动二值化

3. Connected Component Analysis (ccstruct: CCAnalyzer)
   - 连通区域标记 (4/8邻接): FloodFill + UnionFind
   - 统计: bbox/面积/轮廓/数量 → 分Block/Paragraph/Line/Word
   - Tiandao: ConnectedComponentAnalyzer — 虚拟屏元素的连通分析

4. Tesseract 识别管道 (tesseractclass.h + baseapi.cpp)
   - Threshold → ConnectedComponent → FindLines → Recognize → PostProcess
   - Leptonica图像预处理: 去噪/旋转校正/缩放
   - Tiandao: VisionRecognitionPipeline — 5阶段视觉识别管道
"""

import os, math, heapq, time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from common.L4_0_engines.research.tesseract._types import BeamHypothesis, ConnectedComponent


# ═══════════════════════════════════════════════════════
# 1. CTC Beam Search (Tesseract RecodeBeamSearch)
# ═══════════════════════════════════════════════════════

class CTCDecoder(BaseModule):
    r"""Tesseract RecodeBeamSearch — CTC Beam Search 解码器

    Tesseract 核心 (recodebeam.cpp):
      - beam_width: 候选数量 (默认8-10)
      - dict_ratio: 字典权重 (kDictRatio=2.25)
      - cert_offset: 确定度偏移 (kCertOffset=-0.085)
      - null_char: 空字符跳过处理

    关键算法:
      for t in timesteps:
        for beam in beams:
          for token in vocab where p(token|t) > beam_threshold:
            if token == null_char:
              new_beam = beam (skip blank, stay same prefix)
            elif token == beam.last_token:
              new_beam = beam (collapse repeated)
            else:
              new_beam = beam + [token] (extend)

    Tiandao 适配:
      画图轨迹→ 对齐到认知动作序列
      timesteps = 画图帧, vocab = 认知动作类型
    """

    NULL_TOKEN = 0          # Tesseract null_char (UNICHAR_BROKEN)
    BEAM_WIDTH = 10          # 默认beam数量
    BEAM_THRESHOLD = 0.01    # 最低token概率
    DICT_RATIO = 2.25        # Tesseract kDictRatio
    CERT_OFFSET = -0.085     # Tesseract kCertOffset

    def __init__(self, beam_width: int = None, dict_ratio: float = None):
        self._beam_width = beam_width or self.BEAM_WIDTH
        self._dict_ratio = dict_ratio or self.DICT_RATIO

    def decode(self, logits: np.ndarray,
               vocab_size: int = None,
               dict_weights: Dict[int, float] = None) -> List[Tuple[List[int], float]]:
        """Tesseract BeamSearch.decode — 贪婪→Beam CTC解码

        Args:
            logits: (T, V) 对数概率矩阵 (T=timesteps, V=vocab)
            dict_weights: {token_id: weight} 字典先验权重

        Returns: [(sequence, score), ...] 按得分降序
        """
        T = logits.shape[0]
        V = logits.shape[-1]

        # 1. 贪婪解码: 取每步argmax → collapsed (去重复)
        greedy = self._greedy_decode(logits)

        # 2. Beam Search (Tesseract核心)
        beams: List[BeamHypothesis] = [BeamHypothesis(sequence=[])]

        for t in range(T):
            probs_t = self._softmax(logits[t])

            next_beams: Dict[Tuple, BeamHypothesis] = {}

            for beam in beams:
                for token in range(V):
                    p = probs_t[token]
                    if p < self.BEAM_THRESHOLD:
                        continue

                    new_seq = list(beam.sequence)
                    new_log_prob = beam.log_prob + math.log(max(p, 1e-10))

                    if token == self.NULL_TOKEN:
                        # Tesseract: 空字符 → skip, 前缀不变
                        if new_seq:
                            key = tuple(new_seq)
                            existing = next_beams.get(key)
                            if not existing or new_log_prob > existing.log_prob:
                                next_beams[key] = BeamHypothesis(
                                    sequence=new_seq, log_prob=new_log_prob,
                                    blanks_skipped=beam.blanks_skipped + 1,
                                )
                        else:
                            key = tuple()
                            existing = next_beams.get(key)
                            if not existing or new_log_prob > existing.log_prob:
                                next_beams[key] = BeamHypothesis(
                                    sequence=[], log_prob=new_log_prob,
                                )
                    elif new_seq and new_seq[-1] == token:
                        # Tesseract: 重复 → collapse
                        key = tuple(new_seq)
                        existing = next_beams.get(key)
                        if not existing or new_log_prob > existing.log_prob:
                            next_beams[key] = BeamHypothesis(
                                sequence=new_seq, log_prob=new_log_prob,
                            )
                    else:
                        # Tesseract: 新token → extend
                        new_seq.append(token)
                        key = tuple(new_seq)

                        # 字典打分 (Tesseract dict_ratio)
                        dict_score = beam.dict_score
                        if dict_weights and token in dict_weights:
                            dict_score += self._dict_ratio * math.log(
                                max(dict_weights[token], 1e-10)
                            )

                        existing = next_beams.get(key)
                        full_score = new_log_prob + dict_score
                        if not existing or full_score > existing.score:
                            next_beams[key] = BeamHypothesis(
                                sequence=new_seq, log_prob=new_log_prob,
                                dict_score=dict_score,
                            )

            # Tesseract: 保留 top-k beam
            sorted_beams = sorted(
                next_beams.values(), key=lambda b: b.score, reverse=True
            )
            beams = sorted_beams[:self._beam_width]

        # 排序返回
        results = []
        for beam in sorted(beams, key=lambda b: b.score, reverse=True)[:self._beam_width]:
            results.append((beam.sequence, beam.score))

        return results

    def _greedy_decode(self, logits: np.ndarray) -> List[int]:
        """Tesseract simple mode: greedy argmax → collapse repeated"""
        seq = []
        prev = self.NULL_TOKEN
        for t in range(logits.shape[0]):
            token = int(np.argmax(logits[t]))
            if token != self.NULL_TOKEN and token != prev:
                seq.append(token)
            prev = token
        return seq

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / (e.sum() + 1e-10)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "beam_width": self._beam_width,
            "dict_ratio": self._dict_ratio,
            "null_token": self.NULL_TOKEN,
            "algorithm": "CTC Beam Search (RecodeBeamSearch)",
        }


# ═══════════════════════════════════════════════════════
# 2. Otsu 自适应二值化 (Tesseract otsuthr.cpp)
# ═══════════════════════════════════════════════════════
class AdaptiveOtsuFilter(BaseModule):
    """Tesseract OtsuThreshold — 全局+分块自适应二值化

    Tesseract 核心 (otsuthr.cpp):
      - 全局Otsu: 找到使类间方差最大的阈值
      - 分块Otsu: 对每个tile独立计算 → 双线性插值平滑
      - 退化处理: 直方图极值→回退到中位数阈值

    类间方差: σ²_between = w0·w1·(μ0 - μ1)²
      w0 = sum(hist[:t])/N, w1 = 1-w0
      μ0 = sum(i*hist[i])/sum(hist[:t]), μ1同理

    Tiandao: 感知状态矩阵的自适应阈值处理 (画布像素→二值轮廓)
    """

    N_BINS = 256

    def compute_global_threshold(self, image: np.ndarray) -> float:
        """Tesseract Otsu — 全局最优阈值

        Args:
            image: (H, W) 灰度图, 值域[0, 255]

        Returns: 最优阈值
        """
        hist, _ = np.histogram(image.flatten(), bins=self.N_BINS, range=(0, 256))
        hist = hist.astype(np.float64)

        total = hist.sum()
        if total == 0:
            return 128.0

        # 累加计算: sum_b = 累积和, w = 累积权重
        sum_total = np.dot(np.arange(self.N_BINS), hist)
        sum_b = 0.0
        w_b = 0
        max_variance = 0.0
        best_t = 0

        for t in range(self.N_BINS):
            w_b += hist[t]
            if w_b == 0:
                continue
            w_f = total - w_b
            if w_f == 0:
                break

            sum_b += t * hist[t]
            mean_b = sum_b / w_b
            mean_f = (sum_total - sum_b) / w_f

            variance = w_b * w_f * (mean_b - mean_f) ** 2
            if variance > max_variance:
                max_variance = variance
                best_t = t

        return float(best_t)

    def apply_threshold(self, image: np.ndarray,
                         threshold: float = None) -> np.ndarray:
        """Tesseract 二值化 — 返回0/255二值图"""
        if threshold is None:
            threshold = self.compute_global_threshold(image)
        binary = (image >= threshold).astype(np.uint8) * 255
        return binary

    def adaptive_otsu(self, image: np.ndarray,
                       tile_size: int = 64,
                       tile_overlap: int = 16) -> np.ndarray:
        """Tesseract 分块自适应 Otsu

        对每个 tile_size×tile_size 块独立计算Otsu阈值,
        然后用双线性插值在相邻块之间平滑过渡

        Returns: (H, W) float 每个像素的局部阈值
        """
        H, W = image.shape
        # 计算网格
        n_h = (H + tile_size - 1) // tile_size
        n_w = (W + tile_size - 1) // tile_size

        thresholds = np.zeros((n_h, n_w), dtype=np.float32)
        for hi in range(n_h):
            for wi in range(n_w):
                h0 = max(0, hi * tile_size - tile_overlap // 2)
                h1 = min(H, h0 + tile_size + tile_overlap)
                w0 = max(0, wi * tile_size - tile_overlap // 2)
                w1 = min(W, w0 + tile_size + tile_overlap)
                tile = image[h0:h1, w0:w1]
                thresholds[hi, wi] = self.compute_global_threshold(tile)

        # 双线性插值回原分辨率
        h_coords = np.linspace(0, n_h - 1, H)
        w_coords = np.linspace(0, n_w - 1, W)
        h_idx = np.floor(h_coords).astype(int)
        w_idx = np.floor(w_coords).astype(int)
        h_frac = h_coords - h_idx
        w_frac = w_coords - w_idx

        h_idx = np.clip(h_idx, 0, n_h - 1)
        h_next = np.clip(h_idx + 1, 0, n_h - 1)
        w_idx = np.clip(w_idx, 0, n_w - 1)
        w_next = np.clip(w_idx + 1, 0, n_w - 1)

        result = (
            thresholds[h_idx][:, w_idx] * (1 - h_frac[:, None]) * (1 - w_frac[None, :]) +
            thresholds[h_idx][:, w_next] * (1 - h_frac[:, None]) * w_frac[None, :] +
            thresholds[h_next][:, w_idx] * h_frac[:, None] * (1 - w_frac[None, :]) +
            thresholds[h_next][:, w_next] * h_frac[:, None] * w_frac[None, :]
        )

        return result

    def auto_binarize(self, image: np.ndarray) -> np.ndarray:
        """一键二值化: 自动选择全局→分块"""
        threshold = self.compute_global_threshold(image)
        binary_global = self.apply_threshold(image, threshold)

        # 检查是否需要分块: 白色像素比例太低/太高
        white_ratio = np.mean(binary_global > 0)
        if 0.2 < white_ratio < 0.8:
            return binary_global

        # 回退到分块Otsu
        local_thresh = self.adaptive_otsu(image)
        return (image >= local_thresh).astype(np.uint8) * 255

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "n_bins": self.N_BINS,
            "algorithm": "Otsu + Adaptive Tile",
        }


# ═══════════════════════════════════════════════════════
# 3. Connected Component Analysis (Tesseract ccstruct/)
# ═══════════════════════════════════════════════════════

class ConnectedComponentAnalyzer(BaseModule):
    """Tesseract Connected Component — 4/8邻接连通区域分析

    Tesseract 核心 (ccstruct/):
      1. FloodFill: 4/8邻接标记连通区域
      2. UnionFind: 等价类合并
      3. 统计: bbox/面积/轮廓/等级 → 分Block/Paragraph/Line/Word

    Tiandao: 感知输出的区域分割 — 画布上的闭合区域检测
    """

    def __init__(self, connectivity: int = 8):
        self._connectivity = connectivity  # 4 or 8
        self._labels: Dict[int, ConnectedComponent] = {}

    def extract(self, binary_image: np.ndarray) -> List[ConnectedComponent]:
        """Tesseract 连通区域提取

        Args:
            binary_image: (H, W) 二值图 (0=背景, 255=前景)

        Returns: 按面积降序的连通区域列表
        """
        H, W = binary_image.shape
        labels = np.zeros((H, W), dtype=np.int32)
        current_label = 0
        equivalences = {}

        # Pass 1: 标记
        for y in range(H):
            for x in range(W):
                if binary_image[y, x] == 0:
                    continue

                neighbors = self._get_neighbors(labels, y, x, H, W)
                if not neighbors:
                    current_label += 1
                    labels[y, x] = current_label
                else:
                    min_label = min(neighbors)
                    labels[y, x] = min_label
                    for nl in neighbors:
                        if nl != min_label:
                            equivalences[nl] = min_label

        # UnionFind: 合并等价类
        for label in range(1, current_label + 1):
            root = self._find_root(equivalences, label)
            if root != label:
                labels[labels == label] = root

        # Pass 2: 统计 (bbox/像素数/质心)
        unique_labels = np.unique(labels[labels > 0])
        components = []

        for label in unique_labels:
            ys, xs = np.where(labels == label)
            if len(ys) < 4:  # 太小忽略
                continue

            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()

            components.append(ConnectedComponent(
                id=int(label),
                pixels=len(ys),
                bbox=(int(x_min), int(y_min),
                       int(x_max - x_min + 1),
                       int(y_max - y_min + 1)),
                centroid=(float(xs.mean()), float(ys.mean())),
                contour_length=self._compute_contour_length(labels, label, ys, xs),
            ))

        # 按面积降序
        components.sort(key=lambda c: c.pixels, reverse=True)

        self._labels = {c.id: c for c in components}
        return components

    def get_lines(self, components: List[ConnectedComponent],
                   line_tolerance: float = 0.5) -> List[List[ConnectedComponent]]:
        """Tesseract: 将连通区域按y坐标分组为文本行

        tolerance: 允许行内高度变化的倍数
        """
        if not components:
            return []

        sorted_cc = sorted(components, key=lambda c: c.centroid[1])
        lines = []
        current_line = [sorted_cc[0]]
        current_y_center = sorted_cc[0].centroid[1]
        current_avg_h = sorted_cc[0].bbox[3]

        for cc in sorted_cc[1:]:
            dy = abs(cc.centroid[1] - current_y_center)
            if dy < current_avg_h * line_tolerance:
                current_line.append(cc)
                current_avg_h = (current_avg_h * 0.8 + cc.bbox[3] * 0.2)
            else:
                lines.append(
                    sorted(current_line, key=lambda c: c.centroid[0])
                )
                current_line = [cc]
                current_y_center = cc.centroid[1]
                current_avg_h = cc.bbox[3]

        if current_line:
            lines.append(
                sorted(current_line, key=lambda c: c.centroid[0])
            )

        return lines

    def _get_neighbors(self, labels: np.ndarray, y: int, x: int,
                        H: int, W: int) -> List[int]:
        """4/8邻接检测"""
        neighbors = []
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]  # 上半+左侧
        if self._connectivity == 4:
            offsets = [(-1, 0), (0, -1)]

        for dy, dx in offsets:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and labels[ny, nx] > 0:
                neighbors.append(int(labels[ny, nx]))
        return list(set(neighbors))

    @staticmethod
    def _find_root(equivalences: dict, label: int) -> int:
        while label in equivalences:
            label = equivalences[label]
        return label

    @staticmethod
    def _compute_contour_length(labels: np.ndarray, label: int,
                                  ys: np.ndarray, xs: np.ndarray) -> int:
        """简化轮廓长度: 按已标记像素的边界计数"""
        H, W = labels.shape
        perimeter = 0
        for i in range(min(100, len(ys))):
            y, x = ys[i], xs[i]
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= H or nx < 0 or nx >= W:
                    perimeter += 1
                elif labels[ny, nx] != label:
                    perimeter += 1
        return perimeter

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "connectivity": self._connectivity,
            "components": len(self._labels),
            "algorithm": "FloodFill + UnionFind + LineGrouping",
        }


# ═══════════════════════════════════════════════════════
# 4. VisionRecognitionPipeline (Tesseract BaseAPI)
# ═══════════════════════════════════════════════════════
class VisionRecognitionPipeline(BaseModule):
    """Tesseract 5阶段识别管道 (threshold→CC→lines→recognize→post)

    Tesseract 流程 (baseapi.cpp + tesseractclass.cpp):
      1. Threshold       — Otsu自适应二值化
      2. ConnectedComp   — 连通区域标记 + bounding box
      3. FindLines       — 按y坐标分组为行 + 按x排序
      4. Recognize       — LSTM/CTC per-line 识别
      5. PostProcess     — 字典校正 + 置信度评分

    约定: textline = 5+, component = 20+
    """

    def __init__(self):
        self.otsu = AdaptiveOtsuFilter()
        self.cc = ConnectedComponentAnalyzer(connectivity=8)
        self.ctc = CTCDecoder(beam_width=10)

    def recognize(self, image: np.ndarray,
                  logits: np.ndarray = None) -> Dict[str, Any]:
        """Tesseract 完整识别管道

        Args:
            image: (H,W) 灰度图
            logits: (T,V) CTC logits (可选, 供CTC解码)

        Returns: {thresholded, components, lines, ...}
        """
        t0 = time.time()

        # Phase 1: Threshold
        binary = self.otsu.auto_binarize(image)
        threshold_ratio = float(np.mean(binary > 0))

        # Phase 2: Connected Components
        components = self.cc.extract(binary)

        # Phase 3: Find Lines
        lines = self.cc.get_lines(components)

        # Phase 4: Recognize (CTC decode)
        ctc_result = None
        if logits is not None:
            ctc_result = self.ctc.decode(logits)

        return {
            "binary": binary,
            "threshold_ratio": round(threshold_ratio, 3),
            "components": len(components),
            "lines": len(lines),
            "line_cc_counts": [len(l) for l in lines[:5]],
            "top_component_bbox": components[0].bbox if components else None,
            "ctc_result": ctc_result[:3] if ctc_result else None,
            "duration_ms": (time.time() - t0) * 1000,
        }

    def pipeline_preview(self, image: np.ndarray) -> str:
        """Tesseract: 管道各阶段预览"""
        binary = self.otsu.auto_binarize(image)
        components = self.cc.extract(binary)
        lines = self.cc.get_lines(components)

        return (
            f"Threshold: {float(np.mean(binary>0)):.1%} white pixels\n"
            f"CC: {len(components)} connected components\n"
            f"Lines: {len(lines)} text lines "
            f"(avg {np.mean([len(l) for l in lines]) if lines else 0:.1f} CC/line)"
        )

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "otsu": self.otsu.stats,
            "cc": self.cc.stats,
            "ctc": self.ctc.stats,
            "pipeline": "Threshold→CC→Lines→Recognize→PostProcess",
        }


# ═══════════════════════════════════════════════════════
# 5. Tesseract 模式总管
# ═══════════════════════════════════════════════════════
class TesseractPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。TesseractPatternsEngine是Tesseract核心模式整合引擎，OCR管道。文件很大(581行)，强烈建议后续拆分为预处理/识别/后处理阶段。)
    Tesseract 核心模式整合"""

    def __init__(self):
        self.pipeline = VisionRecognitionPipeline()
        self.otsu = AdaptiveOtsuFilter()
        self.cc = ConnectedComponentAnalyzer()
        self.ctc = CTCDecoder()

    @property
    def stats(self) -> Dict[str, Any]:
        return self.pipeline.stats


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_tess: Optional[TesseractPatternsEngine] = None


def get_tesseract_engine() -> TesseractPatternsEngine:
    global _default_tess
    if _default_tess is None:
        _default_tess = TesseractPatternsEngine()
    return _default_tess


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道视觉感知引擎 — Tesseract OCR 模式")
    print("=" * 65)

    rng = np.random.RandomState(42)

    # ── CTC Beam Search ──
    ctc = CTCDecoder(beam_width=8)
    # 模拟: 10步, 5类 (0=null, 1=A, 2=B, 3=C, 4=空格)
    logits = rng.randn(10, 5).astype(np.float32)
    # 手工注入可识别的模式: 时间步2高A, 时间步5高B, 时间步8高C
    logits[2, 1] = 10.0   # A
    logits[2, 2] = 3.0    # B 也很高 → 后选
    logits[5, 2] = 10.0   # B
    logits[8, 3] = 10.0   # C

    results = ctc.decode(logits)
    greedy = ctc._greedy_decode(logits)
    print(f"1. CTC Greedy:       {greedy}")
    print(f"2. CTC Beam:         {results[0][0]} (score={results[0][1]:.2f})")
    print(f"3. CTC Top-3:        {[r[0] for r in results[:3]]}")

    # 带字典
    dict_weights = {1: 0.9, 2: 0.5, 3: 0.3}  # A高, B中, C低
    results_dict = ctc.decode(logits, dict_weights=dict_weights)
    print(f"4. CTC + Dict:       {results_dict[0][0]} (dict_ratio={ctc._dict_ratio})")

    # ── Otsu ──
    otsu = AdaptiveOtsuFilter()
    # 创建合成图像: 一半黑一半白 + 噪声
    synth_img = np.zeros((100, 100), dtype=np.uint8)
    synth_img[:, :60] = 200 + rng.randint(0, 55, (100, 60), dtype=np.uint8)
    synth_img[:, 60:] = rng.randint(0, 60, (100, 40), dtype=np.uint8)

    thresh = otsu.compute_global_threshold(synth_img)
    binary = otsu.apply_threshold(synth_img, thresh)
    white_ratio = np.mean(binary > 0) * 100
    print(f"\n5. Otsu Threshold:   {thresh:.1f} (white={white_ratio:.0f}%)")
    assert 40 < white_ratio < 80, f"Otsu failed: white_ratio={white_ratio}"

    # ── Connected Components ──
    cc = ConnectedComponentAnalyzer(connectivity=8)
    # 画三个矩形块
    test_binary = np.zeros((80, 120), dtype=np.uint8)
    test_binary[10:30, 10:30] = 255      # 矩形1
    test_binary[10:30, 50:70] = 255      # 矩形2
    test_binary[40:60, 30:50] = 255      # 矩形3
    test_binary[50:65, 80:110] = 255     # 矩形4(宽)

    components = cc.extract(test_binary)
    print(f"6. CC Components:     {len(components)} found")
    for c in components:
        print(f"7.   id={c.id}:        pixels={c.pixels}, bbox={c.bbox}, center=({c.centroid[0]:.0f},{c.centroid[1]:.0f})")

    assert len(components) == 4, f"Expected 4 components, got {len(components)}"

    # ── Lines ──
    lines = cc.get_lines(components)
    print(f"8. CC Lines:          {len(lines)} lines")
    for i, line in enumerate(lines):
        print(f"9.   Line {i + 1}:        {len(line)} CCs, "
              f"y_positions={[f'{c.centroid[1]:.0f}' for c in line]}")

    # ── Pipeline ──
    pipe = VisionRecognitionPipeline()
    result = pipe.recognize(synth_img)
    print(f"\n10. Pipeline:        components={result['components']}, lines={result['lines']}")
    print(f"11. PipelinePreview:  {pipe.pipeline_preview(synth_img)}")

    # ── CTC 序列对齐验证 ──
    # 模拟画图轨迹对齐: 3步画线→到30步CTC logits
    paint_steps = 30
    paint_classes = 6  # 0=null,1=up,2=down,3=left,4=right,5=draw
    paint_logits = rng.randn(paint_steps, paint_classes).astype(np.float32)
    # 注入模式: 前10步右移, 后20步画线
    for t in range(10):
        paint_logits[t, 4] = 10.0  # right
    for t in range(10, 30):
        paint_logits[t, 5] = 10.0  # draw

    aligned = ctc.decode(paint_logits)
    print(f"\n12. CTC PaintAlign:  {aligned[0][0]} (should be [right,draw])")
    assert aligned[0][0] == [4, 5], f"Expected [4,5] got {aligned[0][0]}"

    print()
    print("  全部检查通过 — Tesseract 视觉感知引擎就绪")
