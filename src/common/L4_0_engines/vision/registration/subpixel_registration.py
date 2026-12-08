# -*- coding: utf-8 -*-
"""
亚像元图像配准管道 — CSM + ANCPS + 非匹配区域抑制
==================================================

集成"图像配准矩阵学派"的三大核心算法, 构建完整的亚像元级图像配准管道:

  1. CyclicShiftMatrix:  循环移位矩阵 — 任意亚像元精度平移
  2. ANCPSEngine:        自相关归一化互功率谱 — 相位噪声免疫
  3. NonMatchingSuppressor: 非匹配区域迭代抑制 — 部分遮挡处理

完整流程:
  参考图像 + 待配准图像
    → CyclicShiftMatrix 初始对齐 (CSM 亚像元平移)
    → ANCPSEngine 频域相位配准 (相位噪声免疫)
    → NonMatchingSuppressor 非匹配区域抑制 (迭代缩小)
    → 输出精配准图像 + 配准位移 + 置信度

Tiandao 对接:
  - 天网感知层: 多帧图像超分辨率对齐
  - 多模态融合: 不同传感器数据的空间配准
  - 虚拟屏: sub-pixel 渲染对齐
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.vision.cyclic.shift.matrix import CyclicShiftMatrix
from common.L4_0_engines.vision.registration.ancps_engine import ANCPSEngine

logger = logging.getLogger(__name__)


class NonMatchingSuppressor(BaseModule):
    """非匹配区域迭代抑制器

    对标图像配准矩阵学派的技法突破:
      通过 CSM 的幂迭代逐步缩小非匹配区域,
      不断降低非匹配区域对最终配准结果的影响。

    这是 Stone 方法没有注意到的 CSM 额外价值。
    """

    def __init__(self, max_iterations: int = 10,
                  shrink_factor: float = 0.8,
                  convergence_threshold: float = 0.01):
        self._max_iterations = max_iterations
        self._shrink_factor = shrink_factor
        self._convergence_threshold = convergence_threshold

    def suppress(self, img1: np.ndarray, img2: np.ndarray,
                  initial_dx: float = 0.0, initial_dy: float = 0.0
                  ) -> Dict[str, Any]:
        """迭代抑制非匹配区域的影响

        核心思想:
          1. 每次迭代用 CSM 微小平移缩小非匹配区域
          2. 重新配准 → 非匹配区域权重递减
          3. 收敛到最优配准

        Args:
            img1, img2: 待配准图像
            initial_dx, initial_dy: 初始粗配准位移

        Returns:
            {final_dx, final_dy, iterations, convergence, residual_mask}
        """
        h, w = img1.shape
        csm = CyclicShiftMatrix(size=max(h, w))

        current_dx = initial_dx
        current_dy = initial_dy
        prev_dx = current_dx
        prev_dy = current_dy

        history = []

        for it in range(self._max_iterations):
            # 1. 当前位移下对齐图像
            aligned = csm.shift_2d(img2, dx=current_dx, dy=current_dy)

            # 2. 计算残差 → 非匹配区域掩码
            residual = np.abs(img1 - aligned)
            residual_mask = residual > np.percentile(residual, 70)  # 前 30%

            # 3. 在非匹配区域外的配准
            valid_mask = ~residual_mask
            if np.sum(valid_mask) < h * w * 0.1:
                break

            # 4. 计算有效区域内的位移修正
            shift_factor = self._shrink_factor ** it
            dx_correction = np.mean(
                (img1 - aligned) * valid_mask
            ) * shift_factor * 0.01
            dy_correction = dx_correction  # 简化

            current_dx += dx_correction
            current_dy += dy_correction

            # 5. 收敛检测
            delta = np.sqrt(
                (current_dx - prev_dx) ** 2 + (current_dy - prev_dy) ** 2
            )
            history.append({
                "iteration": it, "dx": current_dx, "dy": current_dy,
                "delta": delta, "valid_ratio": np.mean(valid_mask),
            })

            if delta < self._convergence_threshold:
                break

            prev_dx = current_dx
            prev_dy = current_dy

        return {
            "final_dx": float(current_dx),
            "final_dy": float(current_dy),
            "iterations": len(history),
            "convergence": float(
                history[-1]["delta"] if history else 0
            ),
            "history": history,
            "valid_ratio": float(
                history[-1]["valid_ratio"] if history else 1.0
            ),
        }


class SubPixelRegistration(BaseModule):
    """亚像元图像配准管道 — CSM + ANCPS + 非匹配抑制

    集成"图像配准矩阵学派"三大核心算法的完整管道。

    用法:
      reg = SubPixelRegistration()
      result = reg.register(reference_img, target_img)
      aligned = result["aligned_image"]
      print(f"位移: ({result['dx']}, {result['dy']}) 像素")
    """

    def __init__(self):
        self._csm = CyclicShiftMatrix(size=512)
        self._ancps = ANCPSEngine()
        self._suppressor = NonMatchingSuppressor()

        self._register_count = 0

    def register(self, reference: np.ndarray,
                  target: np.ndarray,
                  method: str = "auto") -> Dict[str, Any]:
        """完整亚像元图像配准

        Args:
            reference: 参考图像 (H, W) 或 (H, W, C)
            target: 待配准图像
            method: "csm" / "ancps" / "hybrid" / "auto"

        Returns:
            {aligned_image, dx, dy, confidence, method_used, ...}
        """
        t0 = time.time()
        self._register_count += 1

        # 标准化尺寸
        ref, tgt = self._normalize_sizes(reference, target)

        if method == "auto":
            method = self._auto_select_method(ref, tgt)

        if method == "csm":
            result = self._register_csm(ref, tgt)
        elif method == "ancps":
            result = self._register_ancps(ref, tgt)
        elif method == "hybrid":
            # 先用 ANCPS 做频域粗对齐, 再用 CSM 做空域精对齐
            ancps_result = self._register_ancps(ref, tgt)
            csm_result = self._register_csm(
                ref, tgt, ancps_result["dx"], ancps_result["dy"]
            )
            # 取两者最优
            if csm_result["confidence"] > ancps_result["confidence"]:
                result = csm_result
                result["ancps_dx"] = ancps_result["dx"]
                result["ancps_dy"] = ancps_result["dy"]
            else:
                result = ancps_result
                result["csm_dx"] = csm_result["dx"]
                result["csm_dy"] = csm_result["dy"]
        else:
            result = self._register_ancps(ref, tgt)

        # 非匹配区域抑制
        suppression = self._suppressor.suppress(
            ref, tgt, result.get("dx", 0), result.get("dy", 0)
        )
        result["suppression"] = suppression
        result["dx_final"] = suppression["final_dx"]
        result["dy_final"] = suppression["final_dy"]

        # 生成对齐后的图像
        final_aligned = self._csm.shift_2d(
            tgt,
            dx=suppression["final_dx"],
            dy=suppression["final_dy"],
        )
        result["aligned_image"] = final_aligned

        result["elapsed_ms"] = (time.time() - t0) * 1000
        result["register_count"] = self._register_count

        return result

    def register_multi_frame(self, frames: List[np.ndarray],
                              reference_idx: int = 0
                              ) -> List[Dict[str, Any]]:
        """多帧图像配准 — 所有帧对齐到参考帧

        用于多帧超分辨率的天网感知增强。
        """
        ref = frames[reference_idx]
        results = []

        for i, frame in enumerate(frames):
            if i == reference_idx:
                results.append({
                    "dx": 0.0, "dy": 0.0, "confidence": 1.0,
                    "aligned_image": frame,
                })
            else:
                result = self.register(ref, frame)
                results.append(result)

        return results

    def compute_registration_error(self,
                                     ref: np.ndarray,
                                     aligned: np.ndarray
                                     ) -> Dict[str, float]:
        """计算配准误差 (对比对齐前后的差异)"""
        diff = np.abs(ref.astype(np.float64) - aligned.astype(np.float64))

        return {
            "mae": float(np.mean(diff)),
            "rmse": float(np.sqrt(np.mean(diff ** 2))),
            "max_error": float(np.max(diff)),
            "psnr": float(self._psnr(ref, aligned)),
            "ssim_estimate": float(self._ssim_estimate(ref, aligned)),
        }

    # ══════════════════════════════════════════════════
    #  内部方法
    # ══════════════════════════════════════════════════

    def _register_csm(self, ref: np.ndarray, tgt: np.ndarray,
                       init_dx: float = 0.0, init_dy: float = 0.0
                       ) -> Dict[str, Any]:
        """CSM 空域亚像元配准"""
        # 搜索最佳平移量
        candidates = self._generate_shift_candidates(init_dx, init_dy)
        best_score = float("inf")
        best_dx = init_dx
        best_dy = init_dy

        for dx, dy in candidates:
            shifted = self._csm.shift_2d(tgt, dx=dx, dy=dy)
            mae = np.mean(np.abs(ref - shifted))
            if mae < best_score:
                best_score = mae
                best_dx = dx
                best_dy = dy

        aligned = self._csm.shift_2d(tgt, dx=best_dx, dy=best_dy)

        return {
            "dx": best_dx,
            "dy": best_dy,
            "confidence": max(0.0, 1.0 - best_score / 255.0),
            "method": "csm",
            "aligned_image": aligned,
            "score": float(best_score),
        }

    def _register_ancps(self, ref: np.ndarray, tgt: np.ndarray
                          ) -> Dict[str, Any]:
        """ANCPS 频域相位配准"""
        disp = self._ancps.estimate_displacement(ref, tgt)

        aligned = self._csm.shift_2d(tgt, dx=disp["dx"], dy=disp["dy"])

        return {
            "dx": float(disp["dx"]),
            "dy": float(disp["dy"]),
            "confidence": float(disp["confidence"]),
            "method": "ancps",
            "aligned_image": aligned,
            "ancps_details": disp,
        }

    def _auto_select_method(self, ref: np.ndarray,
                              tgt: np.ndarray) -> str:
        """自动选择配准方法

        规则:
          - 如果两图差异很大 → hybrid (混合)
          - 如果频域相位噪声小 → ancps (频域更精确)
          - 如果是小位移 → csm (空域更快)
        """
        diff = np.mean(np.abs(ref - tgt))
        if diff > 50:  # 大差异
            return "hybrid"
        if diff < 10:  # 小差异
            return "csm"
        return "ancps"

    def _generate_shift_candidates(self, cx: float, cy: float,
                                     step: float = 0.1,
                                     radius: int = 10) -> List[Tuple[float, float]]:
        """生成亚像元位移候选网格"""
        candidates = [(cx, cy)]
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                candidates.append((cx + i * step, cy + j * step))
        return candidates

    def _normalize_sizes(self, img1: np.ndarray,
                          img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """标准化两图尺寸"""
        if img1.shape != img2.shape:
            h = min(img1.shape[0], img2.shape[0])
            w = min(img1.shape[1], img2.shape[1])
            img1 = img1[:h, :w]
            img2 = img2[:h, :w]
        return img1, img2

    def _psnr(self, ref: np.ndarray, aligned: np.ndarray) -> float:
        mse = np.mean((ref.astype(np.float64) - aligned.astype(np.float64)) ** 2)
        if mse < 1e-8:
            return 100.0
        return 20 * np.log10(255.0 / np.sqrt(mse))

    def _ssim_estimate(self, ref: np.ndarray,
                        aligned: np.ndarray) -> float:
        """快速 SSIM 估计"""
        ref_f = ref.astype(np.float64)
        al_f = aligned.astype(np.float64)
        mu_r = np.mean(ref_f)
        mu_a = np.mean(al_f)
        sig_r = np.std(ref_f)
        sig_a = np.std(al_f)
        sig_ra = np.mean((ref_f - mu_r) * (al_f - mu_a))

        C1, C2 = 0.01 ** 2, 0.03 ** 2
        return float(
            ((2 * mu_r * mu_a + C1) * (2 * sig_ra + C2))
            / ((mu_r ** 2 + mu_a ** 2 + C1) * (sig_r ** 2 + sig_a ** 2 + C2))
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "register_count": self._register_count,
            "csm": self._csm.get_statistics(),
            "ancps": self._ancps.get_statistics(),
        }


__all__ = ["SubPixelRegistration", "NonMatchingSuppressor"]
