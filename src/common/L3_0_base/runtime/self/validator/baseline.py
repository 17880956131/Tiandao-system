import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("RuntimeSelfValidator")

PROJECT_ROOT = Path(__file__).resolve().parents[6]


class GoldenBaselineStore:
    """
    黄金基线 = 已知正确输入→预期输出的映射。

    与 IntegrityChecker 的区别:
      IntegrityChecker: SHA256(.py文件) → 检测物理篡改
      GoldenBaseline:  input→expected_output → 检测逻辑退化

    与 RuntimeSelfValidator 的区别:
      RuntimeSelfValidator: 生产 vs 测试 → 检测两条路径不一致
      GoldenBaseline: 实际输出 vs 预期输出 → 检测输出偏离正确答案

    关键设计: 基线文件不 import 任何生产模块。
    它们是纯 JSON/NPY 数据，可以在不运行模块的情况下验证。

    基线生成:
      python -m tiandao.L5_0_core.runtime_self_validator --build-baselines
    """

    BASELINE_DIR = "data/golden_baselines"

    def __init__(self, baseline_dir: Optional[str] = None):
        base = baseline_dir or str(PROJECT_ROOT / self.BASELINE_DIR)
        self._dir = Path(base)
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        module_name: str,
        inputs: list,
        expected_outputs: list,
        metadata: dict = None,
    ):
        outputs_array = self._list_to_array(expected_outputs)
        np.save(self._dir / f"{module_name}_expected.npy", outputs_array)

        with open(
            self._dir / f"{module_name}_inputs.json", "w", encoding="utf-8"
        ) as f:
            json.dump(inputs, f, ensure_ascii=False, default=str, indent=2)

        meta = {
            "module": module_name,
            "n_cases": len(expected_outputs),
            "timestamp": datetime.now().isoformat(),
            "output_shape": str(outputs_array.shape),
            "output_dtype": str(outputs_array.dtype),
        }
        if metadata:
            meta.update(metadata)
        with open(
            self._dir / f"{module_name}_meta.json", "w", encoding="utf-8"
        ) as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        _logger.info(
            "[基线] 已保存 %s: %d 条测试用例",
            module_name,
            len(expected_outputs),
        )

    def load(self, module_name: str) -> Tuple[list, np.ndarray, dict]:
        inputs_path = self._dir / f"{module_name}_inputs.json"
        outputs_path = self._dir / f"{module_name}_expected.npy"
        meta_path = self._dir / f"{module_name}_meta.json"

        if not inputs_path.exists() or not outputs_path.exists():
            raise FileNotFoundError(f"基线不存在: {module_name}")

        with open(inputs_path, "r", encoding="utf-8") as f:
            inputs = json.load(f)
        expected = np.load(outputs_path)

        meta = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        return inputs, expected, meta

    def exists(self, module_name: str) -> bool:
        return (self._dir / f"{module_name}_expected.npy").exists()

    def verify(
        self, module_name: str, actual_outputs: List[Any]
    ) -> Dict[str, Any]:
        inputs, expected, meta = self.load(module_name)

        n = min(len(expected), len(actual_outputs))
        if n == 0:
            return {
                "matched": 0,
                "n_cases": 0,
                "errors": ["无数据"],
                "per_case_cos": [],
            }

        matched = 0
        errors = []
        per_case = []

        for i in range(n):
            actual = actual_outputs[i]
            exp_i = expected[i]
            act_arr = self._to_flat_array(actual)
            exp_arr = self._to_flat_array(exp_i)

            if act_arr is None or exp_arr is None:
                errors.append(
                    f"[{i}] 类型不同: {type(actual)} vs {type(exp_i)}"
                )
                per_case.append(0.0)
                continue

            min_len = min(len(act_arr), len(exp_arr))
            act_arr = act_arr[:min_len]
            exp_arr = exp_arr[:min_len]

            act_nrm = np.linalg.norm(act_arr) or 1e-12
            exp_nrm = np.linalg.norm(exp_arr) or 1e-12
            cos = float(np.dot(act_arr, exp_arr) / (act_nrm * exp_nrm))
            per_case.append(cos)

            if cos >= 0.99:
                matched += 1
            else:
                errors.append(f"[{i}] cos={cos:.4f} < 0.99")

        return {
            "module": module_name,
            "matched": matched,
            "total": n,
            "match_rate": matched / n if n > 0 else 0,
            "per_case_cos": per_case,
            "errors": errors,
            "meta": meta,
        }

    def _to_flat_array(self, x: Any) -> Optional[np.ndarray]:
        if isinstance(x, np.ndarray):
            return x.flatten().astype(np.float64)
        if isinstance(x, (list, tuple)):
            return np.array(x, dtype=np.float64).flatten()
        if isinstance(x, (int, float)):
            return np.array([float(x)], dtype=np.float64)
        if isinstance(x, dict):
            vals = [
                float(v) for v in x.values() if isinstance(v, (int, float))
            ]
            return np.array(vals, dtype=np.float64) if vals else None
        return None

    def _list_to_array(self, items: list) -> np.ndarray:
        arrs = []
        for item in items:
            arr = self._to_flat_array(item)
            if arr is not None:
                arrs.append(arr)
        if not arrs:
            return np.array([])
        max_len = max(len(a) for a in arrs)
        result = np.zeros((len(arrs), max_len), dtype=np.float64)
        for i, a in enumerate(arrs):
            result[i, : len(a)] = a
        return result

    def list_baselines(self) -> List[str]:
        return sorted(
            set(
                p.stem.replace("_expected", "")
                .replace("_inputs", "")
                .replace("_meta", "")
                for p in self._dir.glob("*.json")
                if "_meta" in p.name or "_inputs" in p.name
            )
        )


_golden_store: Optional[GoldenBaselineStore] = None


def get_golden_store() -> GoldenBaselineStore:
    global _golden_store
    if _golden_store is None:
        _golden_store = GoldenBaselineStore()
    return _golden_store
